"""Shared ToolFT prompts, call validation and calculator feedback."""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True
LOCAL_COLAB = Path(__file__).resolve().parent.parent / "colab"
if LOCAL_COLAB.is_dir():
    sys.path.insert(0, str(LOCAL_COLAB))

import calc_loop


ADDITIVES = tuple(calc_loop.ADDITIVES.values())
SYSTEM = (
    '너는 한식 레시피의 맛을 바꾸기 위해 계산기에 재료를 고르는 도우미다. '
    '답은 {"adjust":["기존 재료"],"add":null} 형식의 JSON 객체 하나만 쓴다. '
    'adjust에는 이 레시피에 있는 이름을 중복 없이 0~3개 넣는다. '
    'add는 null 또는 아직 레시피에 없는 소금·설탕·식초·표고버섯가루 중 하나다. '
    '이미 있는 양념의 양을 바꾸려면 adjust에 넣는다. adjust가 비어 있으면 add가 필요하다. '
    '다른 맛이 함께 바뀌면 재료 조합이나 보정 첨가를 고려한다. '
    '재료의 g과 계산 결과는 계산기가 정한다.'
)
CALL_INSTRUCTION = (
    '위 계산기 정보를 보고 계산기가 g을 풀 재료를 JSON으로만 답하세요: '
    '{"adjust": [...], "add": null 또는 허용 첨가재료}'
)
RETRY_INSTRUCTION = (
    '실패 원인을 보고 바꿀 재료를 다시 고르세요. '
    '{"adjust": [...], "add": null 또는 허용 첨가재료} JSON만 답하세요.'
)


def call_text(call: dict) -> str:
    return json.dumps(call, ensure_ascii=False, separators=(",", ":"))


def install_components(components: dict) -> None:
    """Give the unchanged calculator a split-specific table from kr_calc.comp."""
    calc_loop.table = lambda: components
    calc_loop.comp.cache_clear()


def call_from_change(case: dict, items: list[dict]) -> dict | None:
    before = calc_loop.by_name(case["items"])
    after = calc_loop.by_name(items)
    adjust = [name for name, grams in before.items() if calc_loop.is_changed(grams, after.get(name, 0.0))]
    added = [name for name, grams in after.items() if name not in before and grams > 0]
    if len(added) > 1 or any(name not in ADDITIVES for name in added) or len(adjust) > 3:
        return None
    if not adjust and not added:
        return None
    return {"adjust": adjust, "add": added[0] if added else None}


def messages_for(case: dict, calculator_info: str) -> list[dict]:
    ingredients = ", ".join(f"{item['name']} {item['grams']:g}g" for item in case["items"])
    sensitivity = calc_loop.sensitivity_block(case)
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
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError("JSON has duplicate keys")
    return parsed


def parse_call(case: dict, text: str) -> tuple[dict | None, str | None, list[str]]:
    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except ValueError:
        return None, "json", []
    if not isinstance(value, dict) or set(value) != {"adjust", "add"}:
        return None, "schema", []
    adjust, add = value["adjust"], value["add"]
    if not isinstance(adjust, list) or not all(isinstance(n, str) for n in adjust):
        return None, "schema", []
    if add is not None and not isinstance(add, str):
        return None, "schema", []

    names = {calc_loop.clean(item["name"]): item["name"] for item in case["items"]}
    normalized = [calc_loop.clean(n) for n in adjust]
    unknown = list(dict.fromkeys(raw for raw, clean in zip(adjust, normalized) if clean not in names))
    if unknown:
        return None, "unknown_adjust", unknown
    adjust = list(dict.fromkeys(names[n] for n in normalized))
    if len(adjust) > 3:
        return None, "too_many", []
    if add is not None:
        add = calc_loop.clean(add)
        if add not in ADDITIVES:
            return None, "invalid_add", []
        if add in names:
            return None, "existing_add", []
    if not adjust and add is None:
        return None, "empty", []
    return {"adjust": adjust, "add": add}, None, []


ERRORS = {
    "json": "JSON 객체 하나를 읽지 못했다.",
    "schema": "adjust 이름 목록과 add 문자열 또는 null 두 키가 필요하다.",
    "unknown_adjust": "레시피에 없는 조절 재료가 있다.",
    "too_many": "adjust에 들어갈 기존 재료는 최대 3개다.",
    "invalid_add": "add는 허용 양념 4종 또는 null이어야 한다.",
    "existing_add": "이미 들어 있는 양념은 adjust에서 골라야 한다.",
    "empty": "조절 재료나 보정 첨가 재료를 하나 이상 골라야 한다.",
    "no_solution": "고른 재료로 양을 계산할 수 없었다.",
}


@dataclass(frozen=True)
class ToolResult:
    text: str
    call: dict | None
    error: str | None
    unknown: list[str]
    grade: dict
    feedback: str
    added: bool = False

    @property
    def passed(self) -> bool:
        return self.grade["pass"]

    def raw_record(self, index: int, llm_text: str, attempted: bool) -> dict:
        return {
            "case": index, "text": llm_text, "attempted": attempted, "call": self.call,
            "call_error": self.error, "unknown_adjust": self.unknown, "pass": self.passed,
            "n_changed": self.grade.get("n_changed"), "added": self.added,
        }


def failure_feedback(case: dict, call: dict, items: list[dict], grade: dict) -> str:
    before, after = calc_loop.by_name(case["items"]), calc_loop.by_name(items)
    moves = [f"{name} {before.get(name, 0):g}→{after.get(name, 0):g}g"
             for name in dict.fromkeys([*before, *after])
             if calc_loop.is_changed(before.get(name, 0), after.get(name, 0))]
    target = calc_loop.KO[case["taste"]]
    observed = f"{100 * grade['d_req']:+.1f}%" if math.isfinite(grade["d_req"]) else "계산 불가"
    others = [f"{calc_loop.KO[t]} {100 * v:+.1f}%" for t, v in grade["others"].items() if abs(v) > 0.05]
    new = ", ".join(calc_loop.KO[t] for t in grade["new"])
    mass = f"{100 * grade['mass']:.1f}%" + (" (10% 초과)" if grade["mass"] > 0.10 else "")
    return (f"[계산기 결과] 시도 {call_text(call)}\n"
            f"- 계산한 양: {', '.join(moves) or '변경 없음'}\n"
            f"- {target} {observed}, 목표 {100 * case['goal']:+.0f}% (허용 ±5%p)\n"
            f"- 다른 맛 위반: {', '.join(others) or '없음'}; 새 맛: {new or '없음'}\n"
            f"- 총량 변화 {mass}, 변경 {grade['n_changed']}개\n" + RETRY_INSTRUCTION)


def apply_call(case: dict, text: str) -> ToolResult:
    call, error, unknown = parse_call(case, text)
    if call is not None:
        solution = calc_loop.solve(case["items"], case["taste"], float(case["goal"]),
                                   add=call["add"], only=set(call["adjust"]))
        if solution is not None:
            items, _ = solution
            grade = calc_loop.score(case, items)
            answer = json.dumps({"ingredients": items, "summary": "계산기가 선택한 재료의 양을 정함"},
                                ensure_ascii=False, allow_nan=False)
            feedback = "" if grade["pass"] else failure_feedback(case, call, items, grade)
            added = call["add"] is not None and calc_loop.by_name(items).get(call["add"], 0) > 0
            return ToolResult(answer, call, None, unknown, grade, feedback, added)
        error = "no_solution"
    detail = f" ({', '.join(unknown)})" if unknown else ""
    feedback = f"[계산기 결과] {ERRORS[error]}{detail}\n{RETRY_INSTRUCTION}"
    return ToolResult("", call, error, unknown, calc_loop.score(case, None), feedback)
