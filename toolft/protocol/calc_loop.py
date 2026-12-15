"""계산기 피드백 실험용 한식 계산기(GPU 기계에서 돌리는 사본). src/kr_calc·kr_modify·kr_eval과 같은 식이다.

성분은 로컬에서 kr_calc.comp로 뽑은 표(calc_table.json)에서 읽는다. 표에 없는 이름은 kr_calc와 같은 규칙으로 처리한다
(물·기름은 성분 0, '저염'이 붙으면 원래 제품 나트륨 × 0.7, 그 밖은 성분 모름).
쓰는 곳: colab/llm_f2_loop.py(재료별 영향 표와 고칠 점 문장), 로컬 점검(src/loop_check.py에서 kr_eval과 같은지 확인)
"""
from __future__ import annotations

import itertools
import json
import math
import re
from functools import lru_cache
from pathlib import Path

TASTES = ["salty", "sweet", "umami", "sour"]
KO = {"salty": "짠맛", "sweet": "단맛", "umami": "감칠맛", "sour": "신맛"}
BASE_MIN = {"salty": 50.0, "sweet": 0.5, "umami": 0.005, "sour": 0.05}
ADDITIVES = {"salty": "소금", "sweet": "설탕", "sour": "식초", "umami": "표고버섯가루"}
DROP = ["다진", "채썬", "썬", "삶은", "데친", "구운", "말린", "냉동", "손질한", "깐", "볶은", "다져서", "곱게", "약간의"]
OILS = {"식용유", "포도씨유", "카놀라유", "현미유", "해바라기유", "옥수수유", "올리브유", "올리브오일", "콩기름", "튀김기름", "버터"}
WATER = {"물", "얼음", "끓는물", "찬물", "생수", "뜨거운물", "따뜻한물", "육수용물", "얼음물"}
TABLE_PATH = Path(__file__).resolve().parent / "calc_table.json"


def clean(name: str) -> str:
    n = re.sub(r"\(.*?\)|\[.*?\]|<.*?>", "", name)
    n = re.sub(r"[^가-힣a-zA-Z ]", "", n).strip()
    for w in DROP:
        n = n.replace(w, "")
    return n.replace(" ", "")


@lru_cache(maxsize=1)
def table() -> dict:
    return json.loads(TABLE_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=8192)
def comp(name: str) -> tuple:
    """(na_mg, sugar_g, glu_mg, imp_mg, gmp_mg, acid_g, known) per 100 g."""
    n = clean(name)
    t = table()
    if n in t:
        return tuple(t[n])
    if n in WATER or n.endswith("물") and n[:-1] in {"끓는", "찬", "뜨거운", "따뜻한"}:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    if (n.endswith("기름") or n in OILS) and n not in {"우유", "두유"}:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)
    if n.startswith("저염") and n[2:] in t:
        b = list(t[n[2:]])
        b[0] *= 0.7
        return tuple(b)
    return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)


def vector(items: list[dict]) -> dict:
    tot = sum(i["grams"] for i in items)
    s = [0.0] * 6
    unknown = 0.0
    for i in items:
        c = comp(i["name"])
        for k in range(6):
            s[k] += i["grams"] * c[k] / 100
        if not c[6]:
            unknown += i["grams"]
    if tot <= 0:
        return {t: 0.0 for t in TASTES} | {"mass": 0.0, "unknown_share": 1.0}
    na, sugar, glu, imp, gmp, acid = [v / tot * 100 for v in s]
    glu_g, imp_g, gmp_g = glu / 1000, imp / 1000, gmp / 1000
    euc = glu_g + 1218 * glu_g * (imp_g + 2.3 * gmp_g)
    return {"salty": na, "sweet": sugar, "umami": euc, "sour": acid, "mass": tot, "unknown_share": unknown / tot}


def change(before: dict, after: dict) -> dict:
    return {t: (after[t] / before[t] - 1) if before[t] > 1e-9 else float("nan") for t in TASTES}


def is_lever(name: str) -> bool:
    na, sugar, glu, imp, gmp, acid, _ = comp(name)
    return na >= 500 or sugar >= 30 or glu >= 200 or acid >= 0.5 or imp >= 100 or gmp >= 50


def is_changed(a: float, b: float) -> bool:
    return (a == 0 and b > 0) or abs(b - a) > max(0.1, 0.02 * a)


def by_name(items: list[dict]) -> dict:
    """이름별 g 합(src/kr_modify.by_name과 같다)."""
    g = {}
    for i in items:
        g[i["name"]] = g.get(i["name"], 0) + i["grams"]
    return g


def checks(v0: dict, v1: dict, items0: list[dict], items1: list[dict], taste: str, goal: float) -> dict:
    ch = change(v0, v1)
    others = [t for t in TASTES if t != taste and v0[t] >= BASE_MIN[t]]
    new = [t for t in TASTES if t != taste and v0[t] < BASE_MIN[t] <= v1[t]]  # 원래 거의 없던 맛이 새로 생김(kr_modify.checks와 같다)
    g0, g1 = by_name(items0), by_name(items1)
    names = set(g0) | set(g1)
    changed = [n for n in names if is_changed(g0.get(n, 0), g1.get(n, 0))]
    shape = sum(abs(g1.get(n, 0) - g0.get(n, 0)) for n in names) / max(1e-9, sum(g0.values()))
    mass = abs(sum(g1.values()) - sum(g0.values())) / max(1e-9, sum(g0.values()))
    fin = [abs(ch[o]) for o in others if math.isfinite(ch[o])]
    r = {"d_req": ch[taste], "err": abs(ch[taste] - goal) if math.isfinite(ch[taste]) else float("nan"),
         "dir_ok": bool(math.isfinite(ch[taste]) and (ch[taste] > 0) == (goal > 0) and abs(ch[taste]) >= 0.02),
         "other_max": max(fin, default=0.0), "other_mean": (sum(fin) / len(fin)) if fin else 0.0,
         "n_changed": len(changed), "shape": shape, "mass": mass, "others": {o: ch[o] for o in others},
         "n_new": len(new), "new": new}
    r["pass"] = bool(r["dir_ok"] and r["err"] <= 0.05 and r["other_max"] <= 0.05 and r["n_new"] == 0
                     and r["n_changed"] <= 3 and r["mass"] <= 0.10)
    return r


def new_line(r: dict) -> list[str]:
    """고칠 점 문장: 원래 거의 없던 맛이 새로 생겼을 때만 한 줄."""
    return [f"- 원래 거의 없던 맛이 새로 생김: {', '.join(KO[t] for t in r['new'])} → 이 맛을 내는 재료를 더하거나 늘리지 말 것"] if r.get("new") else []


def parse(text: str) -> list[dict] | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    ing = d.get("ingredients") if isinstance(d, dict) else None
    if not isinstance(ing, list):
        return None
    out = []
    for i in ing:
        try:
            n, g = clean(str(i["name"])), float(i["grams"])
        except (KeyError, TypeError, ValueError):
            continue
        if n and g >= 0:
            out.append({"name": n, "grams": g})
    return out or None


def score(case: dict, items1: list[dict] | None) -> dict:
    items0 = case["items"]
    if items1 is None:
        return {"format_ok": False, "dir_ok": False, "pass": False}
    agg = {}
    for i in items1:
        agg[i["name"]] = agg.get(i["name"], 0) + i["grams"]
    items1 = [{"name": n, "grams": g} for n, g in agg.items() if g > 0]
    r = checks(vector(items0), vector(items1), items0, items1, case["taste"], float(case["goal"]))
    r["format_ok"] = True
    return r


def _pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def sensitivity_block(case: dict, step: float = 0.10) -> str:
    """재료별 영향 표: 조절할 수 있는 재료를 step만큼 줄이거나(내리는 요청) 늘렸을 때(올리는 요청) 맛이 몇 % 바뀌나."""
    items, t, goal = case["items"], case["taste"], float(case["goal"])
    v0 = vector(items)
    keep = [o for o in TASTES if v0[o] >= BASE_MIN[o]]
    sign = -1 if goal < 0 else 1
    rows = []
    for k, it in enumerate(items):
        if not is_lever(it["name"]):
            continue
        mod = [dict(x) for x in items]
        mod[k]["grams"] = it["grams"] * (1 + sign * step)
        ch = change(v0, vector(mod))
        eff = ", ".join(f"{KO[o]} {_pct(ch[o])}" for o in [t] + [o for o in keep if o != t] if math.isfinite(ch[o]) and abs(ch[o]) >= 0.001)
        rows.append((abs(ch[t]) if math.isfinite(ch[t]) else 0.0, f"- {it['name']} {it['grams']:g} g을 {int(step * 100)}% {'줄이면' if sign < 0 else '늘리면'}: {eff or '변화 거의 없음'}"))
    rows.sort(key=lambda x: -x[0])
    lines = ["[재료별 영향] (계산기 값. 여러 재료를 함께 바꾸면 효과가 대략 더해진다)"] + [r for _, r in rows[:6]]
    if goal > 0:
        add = ADDITIVES[t]
        g1 = max(0.1, round(0.002 * v0["mass"], 1))
        ch = change(v0, vector(items + [{"name": add, "grams": g1}]))
        eff = ", ".join(f"{KO[o]} {_pct(ch[o])}" for o in [t] + [o for o in keep if o != t] if math.isfinite(ch[o]) and abs(ch[o]) >= 0.001)
        lines.append(f"- {add} {g1:g} g을 더하면: {eff}")
    if len(lines) == 1:
        lines.append("- 이 요청에 쓸 만한 양념 재료가 없다. 더할 수 있는 재료를 쓰거나 양을 크게 바꿔야 한다.")
    return "\n".join(lines)


def rnd(g: float) -> float:
    """kr_modify.rnd와 같다: 5 g 미만은 0.1 g, 그 이상은 0.5 g 단위."""
    return round(g, 1) if g < 5 else round(g * 2) / 2


# 양 조절기 설정(src/kr_modify와 같다, 12/8 추가)
NEW_MARGIN, NEW_WEIGHT = 0.9, 500.0  # 원래 거의 없던 맛이 기준의 90%를 넘으면 목표 함수에 큰 벌점
MAIN_RANGE = (0.7, 1.3)              # only로 받은 재료 중 양념이 아닌 것(주재료)의 배율 범위


def step(g: float) -> float:
    """rnd의 한 칸."""
    return 0.1 if g < 5 else 0.5


def options_block(case: dict, show: int = 4) -> str:
    """계산기 후보 표: 재료 하나만 바꿔 요청한 맛을 목표에 맞추는 양(계산기가 미리 계산). LLM은 고르기만 한다.

    조절할 수 있는 재료마다 배율 0–3배(0.01 간격)에서, 올리는 요청이면 더하기 재료 0–총량 10%에서 목표에 가장 가까운 양을 찾는다.
    반올림한 양으로 검사를 다시 해 통과 여부를 적는다. 통과한 후보를 먼저(다른 맛 변화가 작은 순), 그다음 목표 오차가 작은 순.
    """
    items, t, goal = case["items"], case["taste"], float(case["goal"])
    v0 = vector(items)
    keep = [o for o in TASTES if v0[o] >= BASE_MIN[o]]
    cands = []
    for k, it in enumerate(items):
        if not is_lever(it["name"]):
            continue
        best = None
        for f in [i / 100 for i in range(0, 301)]:
            mod = [dict(x) for x in items]
            mod[k]["grams"] = it["grams"] * f
            d = change(v0, vector(mod))[t]
            if math.isfinite(d) and (best is None or abs(d - goal) < best[0]):
                best = (abs(d - goal), f)
        if best is not None:
            g1 = rnd(it["grams"] * best[1])
            mod = [dict(x) for x in items]
            mod[k]["grams"] = g1
            cands.append((f"{it['name']} {it['grams']:g} g → {g1:g} g", [m for m in mod if m["grams"] > 0]))
    if goal > 0:
        add, tot = ADDITIVES[t], v0["mass"]
        best = None
        for i in range(1, 401):
            g = 0.1 * tot * i / 400
            d = change(v0, vector(items + [{"name": add, "grams": g}]))[t]
            if math.isfinite(d) and (best is None or abs(d - goal) < best[0]):
                best = (abs(d - goal), g)
        if best is not None and rnd(best[1]) > 0:
            cands.append((f"{add} {rnd(best[1]):g} g 더하기", items + [{"name": add, "grams": rnd(best[1])}]))
    rows = []
    for label, items1 in cands:
        r = checks(v0, vector(items1), items, items1, t, goal)
        why = []
        if not r["dir_ok"] or r["err"] > 0.05:
            why.append(f"{KO[t]} 목표에 못 미침" if abs(r["d_req"]) < abs(goal) else f"{KO[t]} 목표를 넘음")
        if r["other_max"] > 0.05:
            why.append("다른 맛 5% 넘게 변함")
        if r["n_new"]:
            why.append("없던 맛이 새로 생김")
        if r["mass"] > 0.10:
            why.append("총량 10% 넘게 변함")
        eff = ", ".join(f"{KO[o]} {_pct(v)}" for o, v in [(t, r["d_req"])] + [(o, r["others"][o]) for o in keep if o != t]
                        if math.isfinite(v) and abs(v) >= 0.001)
        dmass = sum(i["grams"] for i in items1) / v0["mass"] - 1
        verdict = "모든 검사 통과" if r["pass"] else "검사 실패(" + ", ".join(why) + ")"
        rows.append((not r["pass"], r["other_max"] if r["pass"] else r["err"], f"- {label}: {eff}, 총량 {_pct(dmass)} → {verdict}"))
    rows.sort(key=lambda x: (x[0], x[1]))
    lines = ["[계산기 후보] (재료 하나만 바꿨을 때 계산기가 맞춘 양. 하나를 그대로 고르거나, 두 후보를 반씩 섞어도 된다. 요리에 자연스러운 것을 고른다)"]
    lines += [r for _, _, r in rows[:show]] or ["- 한 재료로 맞출 수 있는 후보가 없다. 여러 재료를 함께 바꿔라."]
    return "\n".join(lines)


def feedback(case: dict, text: str) -> tuple[bool, str]:
    """(통과 여부, 고칠 점 문장). 통과하면 문장은 빈 문자열."""
    items1 = parse(text)
    if items1 is None:
        return False, "답에서 JSON 재료 목록을 읽지 못했다. 형식 {\"ingredients\": [{\"name\": \"재료\", \"grams\": 숫자}], \"summary\": \"한 줄 설명\"}로 재료 전체를 다시 답하세요."
    r = score(case, items1)
    if r["pass"]:
        return True, ""
    t, goal = case["taste"], float(case["goal"])
    msg = ["[계산기 검사 결과]"]
    if math.isfinite(r["d_req"]):
        state = "맞음" if abs(r["d_req"] - goal) <= 0.05 else ("더 바꿔야 함" if abs(r["d_req"]) < abs(goal) or (r["d_req"] > 0) != (goal > 0) else "너무 많이 바뀜")
        msg.append(f"- 요청한 {KO[t]}: {_pct(r['d_req'])} (목표 {_pct(goal)}, 허용 ±5%p) → {state}")
    bad = [f"{KO[o]} {_pct(v)}" for o, v in r["others"].items() if math.isfinite(v) and abs(v) > 0.05]
    msg.append(f"- 다른 맛(각각 ±5% 이내로): {', '.join(bad) if bad else '괜찮음'}")
    msg += new_line(r)
    msg.append(f"- 바뀐 재료 {r['n_changed']}개(3개 이하로){' → 너무 많음' if r['n_changed'] > 3 else ''}")
    msg.append(f"- 총량 변화 {100 * r['mass']:.1f}%(10% 이하로){' → 너무 큼' if r['mass'] > 0.10 else ''}")
    msg.append("위 검사를 모두 통과하도록 재료 전체를 같은 JSON 형식으로 다시 답하세요.")
    return False, "\n".join(msg)


def solve(items: list[dict], taste: str, goal: float, add: str | None = "v1",
          only: set[str] | None = None, *, small_seasoning_01: bool = False) -> tuple[list[dict], dict] | None:
    """src/kr_modify.solve와 같다(계산기 양 조절기, 12/8에 고친 것 포함). only를 주면 그 재료만 양을 바꾼다
    (양념은 0–2.5배, 양념이 아닌 재료는 MAIN_RANGE 안). add는 더할 재료 하나(없으면 None)."""
    import numpy as np
    from scipy.optimize import minimize

    v0 = vector(items)
    levers = [k for k, i in enumerate(items) if (i["name"] in only if only is not None else is_lever(i["name"]))]
    if add == "v1":
        add = ADDITIVES[taste] if goal > 0 else None
    if not levers and add is None:
        return None
    tot = v0["mass"]
    others = [t for t in TASTES if t != taste and v0[t] >= BASE_MIN[t]]
    absent = [t for t in TASTES if t != taste and v0[t] < BASE_MIN[t]]

    def build(x):
        out = [dict(i) for i in items]
        for j, k in enumerate(levers):
            out[k]["grams"] = items[k]["grams"] * x[j]
        if add is not None:
            a = x[-1]
            hit = [o for o in out if o["name"] == add]
            if hit:
                hit[0]["grams"] += a
            elif a > 1e-6:
                out.append({"name": add, "grams": a})
        return out

    def obj(x):
        v1 = vector(build(x))
        ch = change(v0, v1)
        j = 50 * (ch[taste] - goal) ** 2 + sum(10 * ch[o] ** 2 for o in others if np.isfinite(ch[o]))
        for a in absent:  # 원래 거의 없던 맛이 기준 가까이 올라오면 벌점
            over = (v1[a] - max(v0[a], NEW_MARGIN * BASE_MIN[a])) / BASE_MIN[a]
            if over > 0:
                j += NEW_WEIGHT * over ** 2
        j += 0.05 * sum(np.sqrt((x[i] - 1) ** 2 + 1e-4) for i in range(len(levers)))
        moved = sum(items[k]["grams"] * np.sqrt((x[i] - 1) ** 2 + 1e-6) for i, k in enumerate(levers))
        if add is not None:
            moved += x[-1]
        j += 1.0 * moved / tot
        if add is not None:
            j += 0.5 * (x[-1] / tot) + 0.05 * np.sqrt(x[-1] ** 2 + 1e-4) / tot
        return j

    lev_bounds = [(0.0, 2.5) if is_lever(items[k]["name"]) else MAIN_RANGE for k in levers]
    bounds = lev_bounds + ([(0.0, 0.1 * tot)] if add is not None else [])
    starts = [[1.0] * len(levers) + ([0.0] if add is not None else [])]
    if add is not None:
        starts += [[1.0] * len(levers) + [f * tot] for f in (0.0005, 0.002, 0.01)]
    starts.append([1.0 + goal] * len(levers) + ([0.0] if add is not None else []))
    runs = []
    for x0 in starts:
        try:
            runs.append(minimize(obj, x0, bounds=bounds, method="L-BFGS-B"))
        except ValueError:
            # SciPy 1.18 can take a finite-difference step from an iterate marginally outside
            # the bounds and raise. Skip that start; results of non-raising starts are unchanged.
            continue
    if not runs:
        return None
    best = min(runs, key=lambda r: r.fun)
    x = np.array(best.x)
    x[: len(levers)] = np.where(np.abs(x[: len(levers)] - 1) < 0.03, 1.0, x[: len(levers)])

    seasonings = {k for k in levers if is_lever(items[k]["name"])} if small_seasoning_01 else set()

    def fine(k, g):
        if k is None:
            return small_seasoning_01 and g <= 5
        return k in seasonings and min(g, items[k]["grams"]) <= 5

    def quantize(k, g):
        return round(g, 1) if fine(k, g) else rnd(g)

    def neighbors(k, g):
        quantum = 0.1 if fine(k, g) else step(g)
        weights = [round(g + d * quantum, 1) for d in (-1, 0, 1)]
        return (v for v in weights if not small_seasoning_01 or quantize(k, v) == v)

    def assemble(lev: dict, addg: float) -> list[dict]:
        """바꾼 재료의 양(재료 번호 → g)과 더한 양으로 답을 만든다. 안 바꾼 재료는 원래 양 그대로 둔다."""
        out = [dict(i) for i in items]
        for k, g in lev.items():
            out[k]["grams"] = g
        if add is not None and addg > 0:
            hit = [(k, o) for k, o in enumerate(out) if o["name"] == add]
            if hit:
                k, item = hit[0]
                item["grams"] = quantize(k, item["grams"] + addg)
            else:
                out.append({"name": add, "grams": addg})
        return [o for o in out if o["grams"] > 0]

    span = {k: (lev_bounds[j][0] * items[k]["grams"], lev_bounds[j][1] * items[k]["grams"]) for j, k in enumerate(levers)}
    inside = lambda k, g: span[k][0] - 1e-9 <= g <= span[k][1] + 1e-9  # noqa: E731
    lev = {}
    for j, k in enumerate(levers):
        if x[j] != 1.0:
            g = quantize(k, items[k]["grams"] * x[j])
            if inside(k, g):  # 반올림으로 범위를 벗어나면 안 바꾼 것으로
                lev[k] = g
    addg = quantize(None, float(x[-1])) if add is not None else 0.0
    out = assemble(lev, addg)
    r = checks(v0, vector(out), items, out, taste, goal)
    if not r["pass"] and 0 < len(lev) + (add is not None) <= 4:
        # 반올림 때문에 떨어졌을 수 있다. 한 칸 위·아래를 시험해 검사를 통과하는 답 중 변화가 가장 작은 것을 쓴다.
        opts = [(k, sorted({v for v in neighbors(k, g) if inside(k, v)})) for k, g in lev.items()]
        if add is not None:
            opts.append((None, sorted({v for v in neighbors(None, addg) if 0 <= v <= 0.1 * tot})))
        for combo in itertools.product(*[o for _, o in opts]):
            pick = {k: g for (k, _), g in zip(opts, combo) if k is not None}
            cand = assemble(pick, next((g for (k, _), g in zip(opts, combo) if k is None), 0.0))
            rc = checks(v0, vector(cand), items, cand, taste, goal)
            if rc["pass"] and (not r["pass"] or rc["shape"] < r["shape"]):
                out, r = cand, rc
    return out, r


def choice(case: dict, items1: list[dict] | None) -> tuple[set[str], str | None] | None:
    """src/hybrid_eval.choice와 같다: LLM 답에서 바꾼 원래 재료와 더한 보정 재료(처음 것)."""
    if items1 is None:
        return None
    g0, g1 = by_name(case["items"]), by_name(items1)
    only = {n for n in g0 if is_changed(g0[n], g1.get(n, 0))}
    add = next((n for n in g1 if n not in g0 and n in ADDITIVES.values() and g1[n] > 0), None)
    return (only, add) if only or add else None


def hybrid(case: dict, text: str) -> tuple[str, bool, str]:
    """LLM이 고른 재료로 계산기가 양을 정한다. (계산기가 정한 답 JSON, 통과 여부, 고칠 점 문장). 고를 재료가 없으면 답은 빈 문자열."""
    items1 = parse(text)
    if items1 is None:
        return "", False, feedback(case, text)[1]
    ch = choice(case, items1)
    if ch is None:
        return "", False, ("[계산기 결과] 답에서 바뀐 재료를 찾지 못했다. 요청한 맛을 바꾸려면 어떤 재료의 양을 바꿀지(꼭 필요하면 소금·설탕·식초·표고버섯가루 중 하나를 더할지) "
                           "골라 재료 전체를 같은 JSON 형식으로 다시 답하세요.")
    only, add = ch
    t, goal = case["taste"], float(case["goal"])
    items = solve(case["items"], t, goal, add=add, only=only)[0]
    r = score(case, items)  # 같은 이름이 여러 번 나오는 레시피도 채점과 같게(이름별 합)
    solved = json.dumps({"ingredients": items, "summary": "LLM이 고른 재료로 계산기가 양을 정함"}, ensure_ascii=False)
    if r["pass"]:
        return solved, True, ""
    g0, g1 = {}, {}
    for i in case["items"]:
        g0[i["name"]] = g0.get(i["name"], 0) + i["grams"]
    for i in items:
        g1[i["name"]] = g1.get(i["name"], 0) + i["grams"]
    moves = [f"{n} {g0[n]:g} g → {g1.get(n, 0):g} g" if n in g0 else f"{n} {g1[n]:g} g 더하기"
             for n in list(g0) + [n for n in g1 if n not in g0] if is_changed(g0.get(n, 0), g1.get(n, 0))]
    picked = ", ".join(sorted(only) + ([f"{add} 더하기"] if add else []))
    msg = [f"[계산기 결과] 네가 고른 재료({picked})만으로 계산기가 양을 맞춰 봤다: {', '.join(moves) or '바꿀 양을 찾지 못함'}."]
    if math.isfinite(r["d_req"]):
        state = "맞음" if abs(r["d_req"] - goal) <= 0.05 else ("목표에 못 미침" if abs(r["d_req"]) < abs(goal) or (r["d_req"] > 0) != (goal > 0) else "너무 많이 바뀜")
        msg.append(f"- 요청한 {KO[t]}: {_pct(r['d_req'])} (목표 {_pct(goal)}, 허용 ±5%p) → {state}")
    bad = [f"{KO[o]} {_pct(v)}" for o, v in r["others"].items() if math.isfinite(v) and abs(v) > 0.05]
    msg.append(f"- 다른 맛(각각 ±5% 이내로): {', '.join(bad) if bad else '괜찮음'}")
    msg += new_line(r)
    msg.append(f"- 바뀐 재료 {r['n_changed']}개(3개 이하로){' → 너무 많음' if r['n_changed'] > 3 else ''}")
    msg.append(f"- 총량 변화 {100 * r['mass']:.1f}%(10% 이하로){' → 너무 큼' if r['mass'] > 0.10 else ''}")
    msg.append("이 재료로는 검사를 통과하지 못한다. 바꿀 재료를 다시 골라라(다른 재료, 함께 바꿀 재료 추가, 꼭 필요하면 소금·설탕·식초·표고버섯가루 중 하나 더하기). "
               "재료 전체를 같은 JSON 형식으로 다시 답하세요.")
    return solved, False, "\n".join(msg)
