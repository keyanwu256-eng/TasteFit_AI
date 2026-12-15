"""ToolFT v2 protocol: v1 call format with three fixes found in stage 1.

1. apply_call has the D2-equivalent parity cap built in: when add is null and adjust holds an allowed
   additive that is already in the recipe, solve(add=None) and solve(add=that additive) are both tried and
   the passing solution with the smallest shape wins (pass already requires n_changed <= 3).
2. messages_for_v2 adds a 10% effect line for every non-seasoning ingredient among the top-3 contributors
   to the requested taste, so the model can see when a main ingredient (0.7-1.3x) is the lever.
3. Feedback separates the calculator's amounts (for reading only) from the next-call instruction and
   says that add takes a bare additive name or null and that the next call must differ.
Also: is_dilution_trick (same definition as the stage-1 audit).
The call parser is v1's parse_call unchanged (no g-suffix repair), so invalid_add stays measurable.
"""
from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field

sys.dont_write_bytecode = True
from toolft_protocol import (ADDITIVES, CALL_INSTRUCTION, ERRORS, SYSTEM, calc_loop, call_from_change,  # noqa: F401
                             call_text, install_components, parse_call)


SYSTEM_V2 = SYSTEM + " 양념이 아닌 주재료는 계산기가 0.7~1.3배 안에서만 바꾼다."
MAIN_NOTE = "(주재료: 0.7~1.3배 제한)"
NEXT_CALL = ('[다음 호출] 직전과 다른 재료 조합을 고르세요. '
             '{"adjust": [레시피에 있는 재료 이름], "add": null 또는 허용 첨가재료} JSON 하나만 답하세요. '
             'add에는 g 없이 재료명(소금·설탕·식초·표고버섯가루) 또는 null만 입력하세요.')
TASTE_OF = {name: taste for taste, name in calc_loop.ADDITIVES.items()}
LEVER_ROW = re.compile(r"^- .+ g을 10% (줄이면|늘리면):")
WATER_LIKE = {"다시마물", "멸치물", "채수", "쌀뜨물", "맹물"}


def target_shares(case: dict) -> dict[str, float]:
    """Share of the requested taste contributed by each ingredient name (rag_build.taste_amounts)."""
    from rag_build import taste_amounts  # local build only; prompts are precomputed for the GPU

    merged = [{"name": n, "grams": g} for n, g in calc_loop.by_name(case["items"]).items()]
    amounts = taste_amounts(merged)
    total = sum(a[case["taste"]] for a in amounts.values())
    return {n: (a[case["taste"]] / total if total > 0 else 0.0) for n, a in amounts.items()}


def is_water_or_broth(name: str) -> bool:
    n = calc_loop.clean(name)
    return n in calc_loop.WATER or "육수" in n or n in WATER_LIKE


def main_effect_lines(case: dict, shares: dict[str, float] | None = None) -> list[str]:
    shares = target_shares(case) if shares is None else shares
    t, goal = case["taste"], float(case["goal"])
    v0 = calc_loop.vector(case["items"])
    keep = [o for o in calc_loop.TASTES if v0[o] >= calc_loop.BASE_MIN[o]]
    sign = -1 if goal < 0 else 1
    grams = calc_loop.by_name(case["items"])
    top = sorted((n for n, s in shares.items() if s > 0), key=lambda n: -shares[n])[:3]
    lines = []
    for name in top:
        if calc_loop.is_lever(name):
            continue
        mod = [dict(i, grams=i["grams"] * (1 + sign * 0.10)) if i["name"] == name else dict(i) for i in case["items"]]
        ch = calc_loop.change(v0, calc_loop.vector(mod))
        eff = ", ".join(f"{calc_loop.KO[o]} {100 * ch[o]:+.1f}%" for o in [t] + [o for o in keep if o != t]
                        if math.isfinite(ch[o]) and abs(ch[o]) >= 0.001)
        lines.append(f"- {name} {grams[name]:g} g을 10% {'줄이면' if sign < 0 else '늘리면'}: "
                     f"{eff or '변화 거의 없음'} {MAIN_NOTE}")
    return lines


def sensitivity_v2(case: dict, shares: dict[str, float] | None = None) -> str:
    lines = calc_loop.sensitivity_block(case).split("\n")
    extra = main_effect_lines(case, shares)
    if extra:
        at = max((k for k, line in enumerate(lines) if LEVER_ROW.match(line)), default=0) + 1
        lines[at:at] = extra
    return "\n".join(lines)


def messages_for_v2(case: dict, calculator_info: str, *, shares: dict[str, float] | None = None) -> list[dict]:
    """toolft_protocol.messages_for with SYSTEM_V2 and the main-ingredient effect lines."""
    ingredients = ", ".join(f"{item['name']} {item['grams']:g}g" for item in case["items"])
    sensitivity = sensitivity_v2(case, shares)
    before = calc_loop.vector(case["items"])
    amount = max(0.1, round(0.002 * before["mass"], 1))
    names = calc_loop.by_name(case["items"])
    compensation = []
    for name in ADDITIVES:
        if name in names:
            continue
        after = calc_loop.vector([*case["items"], {"name": name, "grams": amount}])
        delta = calc_loop.change(before, after)
        tastes = [case["taste"], *(t for t in calc_loop.TASTES if t != case["taste"])]
        effects = [f"{calc_loop.KO[t]} {100 * delta[t]:+.1f}%" for t in tastes
                   if math.isfinite(delta[t]) and abs(delta[t]) >= 0.001]
        effects += [f"{calc_loop.KO[t]} 새로 생김" for t in tastes
                    if t != case["taste"] and before[t] < calc_loop.BASE_MIN[t] <= after[t]]
        compensation.append(f"- {name} {amount:g}g 첨가: {', '.join(effects) or '변화 거의 없음'}")
    if compensation:
        sensitivity += "\n보정 첨가 후보의 영향(각각 따로 더했을 때)\n" + "\n".join(compensation)
    user = (f"레시피: {case['title']}\n재료: {ingredients}\n요청: {case['request']}\n"
            + calculator_info + "\n" + sensitivity + "\n" + CALL_INSTRUCTION)
    return [{"role": "system", "content": SYSTEM_V2}, {"role": "user", "content": user}]


def excess(grade: dict) -> float:
    """Distance to the pass thresholds (0 when passing); picks which failed solution to report."""
    if not grade.get("format_ok") or not math.isfinite(grade["err"]):
        return math.inf
    return (max(0.0, grade["err"] - 0.05) + max(0.0, grade["other_max"] - 0.05)
            + max(0.0, grade["mass"] - 0.10) + 0.05 * grade["n_new"]
            + 0.05 * max(0, grade["n_changed"] - 3) + (0.0 if grade["dir_ok"] else 0.05))


def is_dilution_trick(case: dict, call: dict | None, items: list[dict] | None) -> bool:
    """Lowering request + a new additive actually added, but the adjusted part of the same answer does not
    lower that additive's own taste by 2% or more (so the additive only adds mass)."""
    if call is None or items is None or float(case["goal"]) >= 0 or call.get("add") is None:
        return False
    add = call["add"]
    before, after = calc_loop.by_name(case["items"]), calc_loop.by_name(items)
    if add in before or after.get(add, 0.0) <= 0:
        return False
    rest = [item for item in items if item["name"] != add]
    drop = calc_loop.change(calc_loop.vector(case["items"]), calc_loop.vector(rest))[TASTE_OF[add]]
    return not (math.isfinite(drop) and bool(drop <= -0.02))


def is_concentration_trick(case: dict, items: list[dict] | None) -> bool:
    """Mirror of the dilution trick: a raising request met by cutting a main ingredient whose own level of the
    requested taste is not above the dish's, so the taste rises only because the dish gets smaller."""
    if items is None or float(case["goal"]) <= 0:
        return False
    before, after = calc_loop.by_name(case["items"]), calc_loop.by_name(items)
    level = calc_loop.vector(case["items"])[case["taste"]]
    return any(after.get(n, 0.0) < before[n]
               and calc_loop.vector([{"name": n, "grams": 100.0}])[case["taste"]] <= level
               for n in main_changes(case, items))


def main_changes(case: dict, items: list[dict]) -> list[str]:
    before, after = calc_loop.by_name(case["items"]), calc_loop.by_name(items)
    return [n for n, g in before.items() if calc_loop.is_changed(g, after.get(n, 0.0)) and not calc_loop.is_lever(n)]


def solve_call(case: dict, call: dict) -> tuple[str | None, list[dict], dict] | None:
    """(add actually used, items, grade) for a parsed call under the parity cap, or None when nothing solves."""
    tries = [call["add"]]
    if call["add"] is None:
        tries += [name for name in call["adjust"] if name in ADDITIVES]
    results = []
    for add in tries:
        solution = calc_loop.solve(case["items"], case["taste"], float(case["goal"]), add=add, only=set(call["adjust"]))
        if solution is not None:
            items = solution[0]
            results.append((add, items, calc_loop.score(case, items)))
    if not results:
        return None
    passing = [r for r in results if r[2]["pass"]]
    if passing:
        return min(passing, key=lambda r: r[2]["shape"])
    return min(results, key=lambda r: excess(r[2]))


def failure_feedback_v2(case: dict, call: dict, items: list[dict], grade: dict) -> str:
    before, after = calc_loop.by_name(case["items"]), calc_loop.by_name(items)
    moves = [f"{name} {before.get(name, 0):g}→{after.get(name, 0):g}g"
             for name in dict.fromkeys([*before, *after])
             if calc_loop.is_changed(before.get(name, 0), after.get(name, 0))]
    target = calc_loop.KO[case["taste"]]
    observed = f"{100 * grade['d_req']:+.1f}%" if math.isfinite(grade["d_req"]) else "계산 불가"
    others = [f"{calc_loop.KO[t]} {100 * v:+.1f}%" for t, v in grade["others"].items() if abs(v) > 0.05]
    new = ", ".join(calc_loop.KO[t] for t in grade["new"])
    mass = f"{100 * grade['mass']:.1f}%" + (" (10% 초과)" if grade["mass"] > 0.10 else "")
    return (f"[계산기 결과] 직전 호출 {call_text(call)} 은 검사를 통과하지 못했다.\n"
            f"계산기가 정한 양(읽기만 하고 JSON에 쓰지 말 것): {', '.join(moves) or '변경 없음'}\n"
            f"- {target} {observed}, 목표 {100 * case['goal']:+.0f}% (허용 ±5%p)\n"
            f"- 다른 맛 위반: {', '.join(others) or '없음'}; 새 맛: {new or '없음'}\n"
            f"- 총량 변화 {mass}, 변경 {grade['n_changed']}개\n" + NEXT_CALL)


def error_feedback_v2(error: str, unknown: list[str]) -> str:
    detail = f" ({', '.join(unknown)})" if unknown else ""
    return f"[계산기 결과] {ERRORS[error]}{detail}\n{NEXT_CALL}"


@dataclass(frozen=True)
class V2Result:
    text: str
    call: dict | None
    error: str | None
    unknown: list[str]
    grade: dict
    feedback: str
    items: list[dict] | None = None
    add_used: str | None = None
    parity_used: bool = False
    dilution: bool = False
    main: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.grade["pass"])

    def raw_record(self, index: int, llm_text: str, attempted: bool) -> dict:
        return {"case": index, "text": llm_text, "attempted": attempted, "call": self.call,
                "call_error": self.error, "unknown_adjust": self.unknown, "pass": self.passed,
                "n_changed": self.grade.get("n_changed"), "add_used": self.add_used,
                "parity_used": self.parity_used, "dilution": self.dilution, "main_changed": self.main}


def apply_call(case: dict, text: str) -> V2Result:
    call, error, unknown = parse_call(case, text)
    if call is not None:
        solved = solve_call(case, call)
        if solved is not None:
            add, items, grade = solved
            answer = json.dumps({"ingredients": items, "summary": "계산기가 선택한 재료의 양을 정함"},
                                ensure_ascii=False, allow_nan=False)
            feedback = "" if grade["pass"] else failure_feedback_v2(case, call, items, grade)
            return V2Result(answer, call, None, unknown, grade, feedback, items, add, add != call["add"],
                            is_dilution_trick(case, call, items), main_changes(case, items))
        error = "no_solution"
    return V2Result("", call, error, unknown, calc_loop.score(case, None), error_feedback_v2(error, unknown))


def feedback_for_record(case: dict, record: dict) -> str:
    """v2 feedback for a stage-1 style candidate record (toolft_bon.evaluate output)."""
    if record["items"] is not None:
        return failure_feedback_v2(case, record["call"], record["items"], calc_loop.score(case, record["items"]))
    return error_feedback_v2(record["call_error"], record["unknown_adjust"])


def call_key(call: dict | None) -> str | None:
    if call is None:
        return None
    return json.dumps({"adjust": sorted(call["adjust"]), "add": call["add"]}, ensure_ascii=False)
