"""최종 모델(ToolFT v3.1) 경로를 TasteFit 화면에 잇는다. 모델 호출 자체는 tastefit_model.py가 맡는다.

1. 번들 레시피와 목표(맛 하나, 변화율)로 lor/04 계산기 케이스를 만든다. 성분은 번들의 성분표 값이다.
2. 평가 때와 같은 프롬프트(toolft_v3_protocol.messages_for_v3)로 모델을 부른다. 모델은 바꿀 재료만 JSON으로 고른다.
3. 계산기가 그 재료로 양을 정하고 검사한다. 떨어지면 계산기 결과를 돌려주고 두 번 더 고르게 한다(평가의 r1, r2).
4. 그래도 못 맞추면 계산기가 모델의 행동 공간(조정 0~3개, 첨가 0~1개, 제시된 대체 0~1쌍)을 정해진 순서로
   시험해 처음 통과한 답을 쓴다. 시간 상한이 있다.
5. 바꾼 이유는 계산값으로 쓰는 틀 문장(T+, lor/05에서 가장 정확했던 방식)이다.

계산기 모듈은 케이스마다 전역 성분표를 바꿔 끼우므로(activate) 한 번에 한 케이스만 다루도록 잠근다.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "toolft" / "protocol"
if str(PROTOCOL) not in sys.path:
    sys.path.insert(0, str(PROTOCOL))

import calc_loop as C  # noqa: E402
import toolft_v3_protocol as P  # noqa: E402

TASTES = tuple(C.TASTES)  # salty, sweet, umami, sour
KO = dict(C.KO)
ADDITIVES = tuple(C.ADDITIVES.values())
KEYS = ("sodium_mg", "sugars_g", "free_glutamate_mg", "imp_mg", "gmp_mg", "organic_acids_g")
MAX_NEW_TOKENS = 72  # 평가(v3_common.MAX_NEW_TOKENS)와 같다
RETRIES = 2  # 평가의 r1, r2
SEARCH_SECONDS = float(os.environ.get("TASTEFIT_SEARCH_SECONDS", "20"))
LOCK = threading.RLock()

BASE_MIN = dict(C.BASE_MIN)
COMP_INDEX = {"salty": 0, "sweet": 1, "umami": 2, "sour": 5}
COMP_LABEL = {"salty": ("나트륨", "mg"), "sweet": ("당류", "g"), "umami": ("글루탐산", "mg"), "sour": ("유기산", "g")}


# ---------------------------------------------------------------- 케이스
def components(per100: dict, names) -> dict:
    """번들 성분표 → 계산기 성분 (나트륨 mg, 당류 g, 글루탐산 mg, IMP mg, GMP mg, 유기산 g, 알려짐)."""
    out = {}
    for name in names:
        p = per100.get(name)
        if p is None:
            out[name] = [0.0] * 6 + [False]
        else:
            known = p.get("sodium_mg") is not None and p.get("sugars_g") is not None
            out[name] = [float(p.get(k) or 0.0) for k in KEYS] + [known]
    return out


def build_case(per100: dict, recipe_id: str, title: str, items, taste: str, goal: float, request: str) -> dict:
    """items: [(이름, g)]. 평가 케이스와 같은 모양으로 만든다."""
    if taste not in TASTES:
        raise ValueError(f"모델은 {', '.join(KO[t] for t in TASTES)}만 다뤄요.")
    case = {"recipe_id": str(recipe_id), "title": title, "items": [{"name": n, "grams": float(g)} for n, g in items],
            "taste": taste, "goal": float(goal), "request": request}
    names = list(dict.fromkeys([i["name"] for i in case["items"]] + list(ADDITIVES)))
    with LOCK:
        case["components"] = P.with_substitute_components(case, components(per100, names))
    return case


def first_messages(case: dict) -> list[dict]:
    with LOCK:
        return P.messages_for_v3(case)


# ---------------------------------------------------------------- 채점과 재시도(lor/04 v3_common과 같은 규칙)
def passed(res) -> bool:
    return bool(res.error is None and res.passed and res.culinary_ok and not res.dilution and not res.concentration)


def retry_messages(messages: list[dict], text: str, res) -> list[dict]:
    feedback = res.feedback
    if not feedback and res.error is None and res.passed:
        warnings = []
        if res.dilution:
            warnings.append("재료를 희석해서 요청한 맛을 바꾸는 방식은 사용할 수 없습니다.")
        if res.concentration:
            warnings.append("다른 재료의 양을 줄여 요청한 맛을 농축하는 방식은 사용할 수 없습니다.")
        if not res.culinary_ok:
            warnings.append("이 요리에 맞는 재료 조합을 사용하세요.")
        if warnings:
            shown = P.candidates_from_messages(messages, default=None)
            line = P.NEXT_CALL if shown is None else P.next_call_line(shown)
            feedback = "[계산기 결과] " + " ".join(warnings) + "\n" + line
    if not feedback:
        raise ValueError("계산기가 빈 되먹임을 돌려줬어요.")
    return [*messages, {"role": "assistant", "content": text}, {"role": "user", "content": feedback}]


def _finite(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def summary(text: str, res, source: str) -> dict:
    """한 번의 호출 결과(프로세스 사이로 넘길 수 있는 보통 자료)."""
    grade = {k: _finite(v) if isinstance(v, float) else v for k, v in (res.grade or {}).items()
             if isinstance(v, (int, float, bool, str)) or v is None}
    return {"source": source, "text": text, "call": res.call, "error": res.error, "unknown": list(res.unknown or []),
            "passed": passed(res), "feedback": res.feedback, "items": res.items, "grade": grade,
            "used_replace": bool(res.used_replace), "dilution": bool(res.dilution),
            "concentration": bool(res.concentration), "culinary_ok": bool(res.culinary_ok)}


def grade(case: dict, text: str, source: str = "model") -> tuple[dict, object]:
    with LOCK:
        res = P.apply_call(case, text)
        return summary(text, res, source), res


def model_rounds(case: dict, generate, retries: int = RETRIES) -> list[dict]:
    """generate(messages) → 모델 답 글. 통과하거나 재시도를 다 쓸 때까지 부른다."""
    messages = first_messages(case)
    attempts = []
    for round_index in range(retries + 1):
        text = generate(messages)
        attempt, res = grade(case, text, f"r{round_index}")
        attempts.append(attempt)
        if attempt["passed"] or round_index == retries:
            break
        with LOCK:
            P.activate(case)
            messages = retry_messages(messages, text, res)
    return attempts


# ---------------------------------------------------------------- 계산기 전수 탐색(처음 통과한 답)
def calls(case: dict):
    names = list(dict.fromkeys(C.clean(it["name"]) for it in case["items"]))
    addable = [a for a in C.ADDITIVES.values() if a not in names]
    with LOCK:
        P.activate(case)
        pairs = [{"from": f, "to": t} for f, t in sorted(P.shown_pairs(case))]
    for reps in ([None], pairs):
        for k in range(4):
            for adj in itertools.combinations(names, k):
                for add in [None] + addable:
                    for rep in reps:
                        if adj or add is not None or rep is not None:
                            yield {"adjust": list(adj), "add": add, "replace": rep}


def search_first(case: dict, seconds: float = SEARCH_SECONDS) -> dict:
    """대체 없는 답부터, 조정 재료가 적은 답부터, 첨가 없는 답부터 시험한다."""
    start, tried = time.perf_counter(), 0
    for call in calls(case):
        if time.perf_counter() - start > seconds:
            return {"found": None, "tried": tried, "seconds": round(time.perf_counter() - start, 1), "timed_out": True}
        tried += 1
        attempt, _ = grade(case, json.dumps(call, ensure_ascii=False), "search")
        if attempt["passed"]:
            return {"found": attempt, "tried": tried, "seconds": round(time.perf_counter() - start, 1), "timed_out": False}
    return {"found": None, "tried": tried, "seconds": round(time.perf_counter() - start, 1), "timed_out": False}


# ---------------------------------------------------------------- 이유 문장(T+, lor/05 templates.template_rich)
def _num(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _g(x: float) -> str:
    return f"{_num(x)} g"


def _pct(frac: float) -> str:
    v = 100 * frac
    return f"{v:+.1f}%" if abs(v) < 1 else f"{v:+.0f}%"


def _share(frac: float) -> str:
    return f"{100 * frac:.0f}%"


def _batchim(word: str) -> int:
    w = (word or "가").rstrip()
    if w.endswith("mg") or w.endswith("g"):
        return 1
    if w.endswith("%"):
        return 0
    c = w[-1]
    if "가" <= c <= "힣":
        k = (ord(c) - 0xAC00) % 28
        return 0 if k == 0 else 2 if k == 8 else 1
    if c.isdigit():
        return {"0": 1, "1": 2, "2": 0, "3": 1, "4": 0, "5": 0, "6": 1, "7": 2, "8": 2, "9": 0}[c]
    return 0


def _eul(w): return w + ("을" if _batchim(w) else "를")
def _eun(w): return w + ("은" if _batchim(w) else "는")
def _iga(w): return w + ("이" if _batchim(w) else "가")
def _ro(w): return w + ("으로" if _batchim(w) == 1 else "로")


def _moved(frac: float) -> str:
    v = abs(100 * frac)
    amount = f"{v:.1f}%" if v < 1 else f"{v:.0f}%"
    return f"{amount} {'늘어요' if frac > 0 else '줄어요'}"


def _comp_text(x: float, taste: str) -> str:
    unit = COMP_LABEL[taste][1]
    return f"{x:,.0f} {unit}" if unit == "mg" else f"{_num(x)} {unit}"


def _changes(case: dict, items1: list[dict], call: dict) -> list[dict]:
    g0, g1 = C.by_name(case["items"]), C.by_name(items1)
    swap = call.get("replace") or {}
    out = []
    for name in dict.fromkeys([*g0, *g1]):
        a, b = g0.get(name, 0.0), g1.get(name, 0.0)
        if abs(b - a) < 1e-9:
            continue
        clean = C.clean(name)
        role = ("swap_to" if swap and clean == swap["to"] else "swap_from" if swap and clean == swap["from"]
                else "add" if a == 0 else "adjust")
        out.append({"name": name, "clean": clean, "role": role, "g0": a, "g1": b})
    return out


def _apply_unit(items0: list[dict], unit: list[dict]) -> list[dict]:
    new = {c["name"]: c["g1"] for c in unit}
    out = [dict(it) for it in items0 if it["name"] not in new]
    return out + [{"name": n, "grams": x} for n, x in new.items() if x > 0]


def facts(case: dict, attempt: dict) -> dict:
    """lor/05 build_cases.facts_of와 같은 계산값."""
    with LOCK:
        P.activate(case)
        items0, items1, call = case["items"], attempt["items"], attempt["call"]
        v0, v1 = C.vector(items0), C.vector(items1)
        changes = _changes(case, items1, call)
        swap = [c for c in changes if c["role"] in ("swap_from", "swap_to")]
        units = ([swap] if swap else []) + [[c] for c in changes if c["role"] not in ("swap_from", "swap_to")]
        singles = []
        for unit in units:
            eff = C.change(v0, C.vector(_apply_unit(items0, unit)))
            singles.append({"names": [c["name"] for c in unit],
                            "effect": {t: (eff[t] if math.isfinite(eff[t]) else None) for t in TASTES}})
        shares = {n: s for n, s in P.target_shares(case).items() if s > 0}
        names = {c["clean"] for c in changes} | set((call.get("replace") or {}).values())
        comps = {n: [float(v) for v in C.comp(n)[:6]] for n in sorted(names)}
    return {"taste": case["taste"], "goal": float(case["goal"]), "call": call, "changes": changes, "singles": singles,
            "v0": v0, "v1": v1, "shares": shares, "comps": comps, "grade": attempt["grade"]}


def _counter_taste(f, s):
    best = (None, 0.0)
    for o in TASTES:
        e = s["effect"].get(o)
        if o == f["taste"] or f["v0"][o] < BASE_MIN[o] or e is None or abs(e) < 0.005:
            continue
        rest = sum(u["effect"].get(o) or 0.0 for u in f["singles"] if u is not s)
        if e * rest < 0 and abs(rest) >= 0.005 and abs(e) > abs(best[1]):
            best = (o, e)
    return best


def _minor(f, eff):
    t = f["taste"]
    e_t = eff.get(t) or 0.0
    if all(abs(eff.get(o) or 0.0) < 0.015 for o in TASTES if f["v0"][o] >= BASE_MIN[o]):
        return "맛 변화는 거의 없는 미세 조정이에요(맛마다 1% 안팎)."
    if e_t * (1 if f["goal"] > 0 else -1) >= 0.005:
        return f"요청한 맛 쪽으로 조금 더 보태는 조정이에요(이것만으로 {KO[t]} {_pct(e_t)})."
    return "다른 맛과 총량을 기준 안에 맞추는 조정이에요."


def reasons(f: dict) -> dict:
    """T+ 틀 문장: 재료마다 무엇을 왜 바꿨는지와 전체 요약."""
    t, goal = f["taste"], f["goal"]
    sign = 1 if goal > 0 else -1
    d_req = f["grade"].get("d_req") or 0.0
    by_name = {c["name"]: c for c in f["changes"]}
    out = []
    for s in f["singles"]:
        eff = s["effect"]
        e_t = eff.get(t) or 0.0
        primary = e_t * sign > 0 and abs(e_t) >= 0.25 * abs(d_req)
        o, e_o = _counter_taste(f, s)
        unit = [by_name[n] for n in s["names"]]
        roles = {c["role"]: c for c in unit}
        if "swap_to" in roles or "swap_from" in roles:
            src, tgt = f["call"]["replace"]["from"], f["call"]["replace"]["to"]
            fc, tc = roles.get("swap_from"), roles.get("swap_to")
            head = (f"{src} 일부({_g(fc['g0'])} → {_g(fc['g1'])})를 {_ro(tgt + ' ' + _g(tc['g1']))} 바꿨어요."
                    if fc and tc else f"{_eul(src)} {_ro(tgt)} 바꿨어요.")
            k = COMP_INDEX[t]
            a, b = f["comps"].get(src, [0.0] * 6)[k], f["comps"].get(tgt, [0.0] * 6)[k]
            if primary and a != b:
                more = "적어서" if b < a else "많아서"
                body = (f"{_eun(tgt)} 100 g당 {COMP_LABEL[t][0]} {_ro(_comp_text(b, t))} "
                        f"{src}({_comp_text(a, t)})보다 {more} 이 대체만으로 {_iga(KO[t])} {_moved(e_t)}.")
            elif o is not None:
                body = f"다른 재료를 바꾸면서 함께 움직인 {_eul(KO[o])} 맞추려는 대체예요(이 대체만으로 {KO[o]} {_pct(e_o)})."
            else:
                body = _minor(f, eff).replace("조정이에요", "대체예요")
            out.append({"ingredient": f"{src}→{tgt}", "reason": f"{head} {body}"})
            continue
        c = unit[0]
        n = c["name"]
        if c["g0"] == 0:
            head = f"{_eul(n + ' ' + _g(c['g1']))} 새로 넣었어요."
            if primary:
                body = f"{_eul(KO[t])} 내는 보정 재료라 이것만으로 {_iga(KO[t])} {_moved(e_t)}."
            elif o is not None:
                went = "줄어든" if e_o > 0 else "늘어난"
                body = f"다른 재료를 바꾸면서 함께 {went} {_eul(KO[o])} 메우려는 거예요(이것만으로 {KO[o]} {_pct(e_o)})."
            else:
                body = _minor(f, eff)
        else:
            verb = "늘렸어요" if c["g1"] > c["g0"] else "줄였어요" if c["g1"] > 0 else "뺐어요"
            amount = f"{_g(c['g0'])}에서 {_ro(_g(c['g1']))} {verb}." if c["g1"] > 0 else f"{_g(c['g0'])}를 모두 {verb}."
            sh = f["shares"].get(n, f["shares"].get(c["clean"], 0.0))
            if primary:
                lead = f"{_eun(n)} 원래 {KO[t]}의 {_share(sh)}를 내는 재료라 " if sh >= 0.01 else f"{_eul(n)} "
                head = lead + amount
                body = f"이것만으로 {_iga(KO[t])} {_moved(e_t)}."
            else:
                head = f"{_eul(n)} {amount}"
                body = (f"{_iga(KO[o])} 너무 많이 바뀌지 않게 맞추는 조정이에요(이것만으로 {KO[o]} {_pct(e_o)})."
                        if o is not None else _minor(f, eff))
        out.append({"ingredient": n, "reason": f"{head} {body}"})
    gr = f["grade"]
    text = (f"{_eul(KO[t])} {_pct(d_req)} 바꿨어요(목표 {_pct(goal)}). 다른 맛 변화는 "
            f"{100 * (gr.get('other_max') or 0.0):.1f}% 이내, 총량 변화는 {100 * (gr.get('mass') or 0.0):.1f}%예요.")
    return {"reasons": out, "summary": text}


def verdict(case: dict, attempt: dict) -> str:
    """검사 결과를 한 줄로."""
    if attempt["passed"]:
        return "통과"
    if attempt["error"]:
        detail = f" ({', '.join(attempt['unknown'])})" if attempt.get("unknown") else ""
        return "실패: " + P.ERRORS.get(attempt["error"], attempt["error"]) + detail
    g, bits = attempt["grade"], []
    if (g.get("err") is None) or g["err"] > 0.05 or not g.get("dir_ok", True):
        bits.append(f"요청한 {KO[case['taste']]} {_pct(g.get('d_req') or 0.0)}(목표 {_pct(case['goal'])})")
    if (g.get("other_max") or 0.0) > 0.05:
        bits.append(f"다른 맛 {100 * g['other_max']:.0f}% 변화")
    if (g.get("mass") or 0.0) > 0.10:
        bits.append(f"총량 {100 * g['mass']:.0f}% 변화")
    if g.get("n_new"):
        bits.append("없던 맛이 생김")
    if (g.get("n_changed") or 0) > 3:
        bits.append(f"바뀐 재료 {g['n_changed']}개")
    if attempt.get("dilution"):
        bits.append("희석으로 맞춤")
    if attempt.get("concentration"):
        bits.append("농축으로 맞춤")
    if not attempt.get("culinary_ok", True):
        bits.append("요리에 맞지 않는 대체")
    return "실패: " + (", ".join(bits) or "검사 기준 미달")


def call_text(call: dict | None) -> str:
    """모델이 고른 호출을 사람이 읽는 글로."""
    if not call:
        return "읽을 수 없는 답"
    parts = []
    if call.get("adjust"):
        parts.append("조정 " + ", ".join(call["adjust"]))
    if call.get("add"):
        parts.append("첨가 " + call["add"])
    if call.get("replace"):
        parts.append(f"대체 {call['replace']['from']} → {call['replace']['to']}")
    return " · ".join(parts) or "바꿀 재료 없음"
