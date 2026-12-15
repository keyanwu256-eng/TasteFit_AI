"""ToolFT v3.1 prompt, catalog policy, calculator calls, and v2 compatibility entry point."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import calc_loop as C
import kr_modify_v3 as M
import toolft_v2_protocol as V2
from toolft_protocol import ADDITIVES, call_text, unique_object

ROOT = Path(__file__).resolve().parents[1]
MAX_PROMPT_PAIRS = 8
BASE_TABLE = C.table
MAIN_CAP = {"계란", "달걀", "김치", "배추김치", "신김치", "묵은지", "당근", "양파", "사과", "파인애플",
            "스팸", "햄", "닭고기", "돼지고기", "두부"}

REQUESTS = {f"{t}{d}" for t in C.TASTES for d in "+-"}
# Words in which a one-letter source name ("무") does not name the ingredient.
TITLE_NON_INGREDIENT = ("무침", "무스", "무화과", "무교")
LEVEL_TOL = 1e-9

# v3.1: no quoted placeholder name. v3 showed {"from":"원재료","to":"대체재료"} in the system prompt
# and again right before every retry, and the fine-tuned model copied "대체재료" as a target
# (50 of 95 SFT r1 unknown_replace errors). The pair now points at the shown candidate list.
GRAMMAR = ('{"adjust": [...], "add": null 또는 허용 첨가재료, '
           '"replace": null 또는 {"from": 후보의 화살표 왼쪽 재료, "to": 화살표 오른쪽 재료}}')
CALL_INSTRUCTION = f"계산기에 넘길 JSON 객체 하나만 답하세요. {GRAMMAR}"
SYSTEM_V3 = (
    V2.SYSTEM_V2.replace('{"adjust":["기존 재료"],"add":null}', '{"adjust":["기존 재료"],"add":null,"replace":null}')
    .replace("adjust가 비어 있으면 add가 필요하다.", "adjust, add, replace 중 하나 이상을 선택한다.")
    + " 기존 가감(replace: null)으로 풀리면 대체하지 말고, 꼭 필요할 때만 대체 가능 후보 중 요리에 어울리는 대체 1쌍을 고른다."
    + " replace는 null 또는 대체 가능 후보에 적힌 한 쌍이다(화살표 왼쪽이 from, 오른쪽이 to)."
    + " 대체 가능 후보가 없음이면 replace는 항상 null이다. 대체 쌍의 원재료 양은 계산기가 함께 정한다."
)
CANDIDATE_MARKER = "\n대체 가능 후보: "
# Generic retry line, kept for the v2-compatible (legacy precision) error path only.
NEXT_CALL = f"[다음 호출] 직전과 다른 재료 조합을 고르세요. {CALL_INSTRUCTION}"


def next_call_line(shown: str) -> str:
    """v3.1 retry instruction that restates this request's swap candidates.

    v3 trained every retry as "r0 replace:null fails -> r1 fills replace" and never restated the
    candidates after the first message, so the model filled replace even when none existed.
    """
    if shown:
        hint = f"대체 가능 후보: {shown} (replace는 꼭 필요할 때만 이 중 한 쌍, 아니면 null)"
    else:
        hint = "대체 가능 후보: 없음 (replace는 반드시 null)"
    return f"[다음 호출] 직전과 다른 재료 조합을 고르세요. {hint}. {CALL_INSTRUCTION}"


_REQUIRED = object()


def candidates_from_messages(messages: list[dict], default=_REQUIRED):
    """Candidate text shown in the first user message ("" when it says 없음).

    A conversation without the line (a v2 prompt) raises, or returns `default` when one is given.
    """
    first = messages[1]["content"] if len(messages) > 1 and messages[1]["role"] == "user" else ""
    if CANDIDATE_MARKER not in first:
        if default is not _REQUIRED:
            return default
        raise ValueError("conversation has no '대체 가능 후보' line in its first user message")
    shown = first.rsplit(CANDIDATE_MARKER, 1)[1].strip()
    return "" if shown == "없음" else shown


ERRORS = V2.ERRORS | {
    "schema": f"adjust, add, replace 키의 형식은 {GRAMMAR}입니다. replace 생략은 null과 같습니다.",
    "empty": "조절, 보정 첨가, 대체 중 하나 이상을 골라야 합니다.",
    "unknown_replace": "레시피에 대체할 원재료가 없거나 허용 카탈로그에 없는 대체입니다.",
    "culinary_context": "이 요리(제목·재료) 또는 요청한 맛의 방향과 맞지 않는 대체입니다.",
    "replace_add_collision": "같은 재료를 대체재와 보정 첨가로 함께 고를 수 없습니다.",
    "legacy_replace": "v2 호환 모드에서는 replace가 null이어야 합니다.",
}


@lru_cache(maxsize=1)
def catalog() -> dict:
    spec = json.loads((ROOT / "tables" / "substitute_catalog.json").read_text(encoding="utf-8"))
    assert spec["schema_version"] == 1
    ingredients = spec["ingredients"]
    assert all(n and C.clean(n) == n and len(e["component"]) == 7 and e["component"][-1] is True
               and all(math.isfinite(v) and v >= 0 for v in e["component"][:6]) for n, e in ingredients.items())
    registry = {}
    contexts = set(spec["context_rules"])
    for pair in spec["pairs"]:
        source, target = pair["from"], pair["to"]
        group = spec["function_groups"][pair["function_group"]]
        assert source != target and source in group and target in group and target in ingredients
        assert C.clean(source) == source and (source, target) not in registry
        assert set(pair["allowed_contexts"]) | set(pair["forbidden_contexts"]) <= contexts
        assert 0 < pair["max_alpha"] <= (0.5 if pair["main_ingredient"] or source in MAIN_CAP else 1.0)
        assert type(pair["identity_change"]) is bool and (pair["main_ingredient"] or not pair["identity_change"])
        assert set(pair["blocked_requests"]) <= REQUESTS, pair["blocked_requests"]
        registry[source, target] = pair
    return spec | {"registry": registry}


def canonical_components(components: dict) -> dict:
    clean = {}
    for name, value in components.items():
        key = C.clean(name)
        if not key or len(value) != 7 or (key in clean and clean[key] != value):
            raise ValueError(f"conflicting or malformed composition for {name!r}")
        clean[key] = list(value)
    return clean


def with_substitute_components(case: dict, components: dict) -> dict:
    output = canonical_components(components)
    required = {C.clean(it["name"]) for it in case["items"]} | set(ADDITIVES)
    missing = required - output.keys()
    if missing:
        raise ValueError(f"{case.get('recipe_id')}: missing recipe components {sorted(missing)}")
    spec = catalog()
    for (source, target), pair in spec["registry"].items():
        if source in required:
            # Existing ingredients must retain their original split-specific calibration.
            output.setdefault(target, list(spec["ingredients"][target]["component"]))
    return output


def activate(case: dict, *, legacy: bool = False) -> None:
    components = case.get("legacy_components") if legacy else None
    if components is None:
        components = case.get("components")
    if components is not None:
        V2.install_components(components)
    else:
        C.table = BASE_TABLE
        C.comp.cache_clear()


def _context_text(text: str) -> str:
    return re.sub(r"[^가-힣a-z0-9]", "", text.casefold())


def recipe_contexts(case: dict) -> set[str]:
    title, category = (_context_text(str(case.get(key, ""))) for key in ("title", "category"))
    ingredients = set(M.normalized_grams(case["items"]))
    return {
        name for name, rules in catalog()["context_rules"].items()
        if any(_context_text(word) in title for word in rules.get("title", []))
        or any(_context_text(word) in category for word in rules.get("category", []))
        or any(C.clean(word) in ingredients for word in rules.get("ingredients", []))
    }


def _level(name: str, taste: str) -> float:
    """Requested-taste level of 100 g of one ingredient under the installed component table."""
    return C.vector([{"name": name, "grams": 100.0}])[taste]


def request_compatible(pair: dict, case: dict) -> bool:
    """Sensory validity of using this swap for this request (kept in the unfiltered oracle).

    1. Requests marked as data artifacts in the catalog are blocked (missing sugar or nucleotides).
    2. The swap itself must not move the requested taste against the request (e.g. low-sodium salt
       for a saltier dish). Equal levels are allowed: the swap then only compensates another taste.
    3. Sweetness: lowering needs a flagged, perceptible sugar drop; raising may not use the swap's
       own sugar difference at all (no catalog pair is a designed sweetener upgrade).
    """
    taste, goal = case["taste"], float(case["goal"])
    if f"{taste}{'+' if goal > 0 else '-'}" in pair["blocked_requests"]:
        return False
    source, target = _level(pair["from"], taste), _level(pair["to"], taste)
    tol = LEVEL_TOL * max(1.0, abs(source), abs(target))
    if (goal > 0 and target < source - tol) or (goal < 0 and target > source + tol):
        return False
    if taste == "sweet":
        if goal < 0:
            return bool(pair["sensory_sweet_reduction"] and target < source - tol)
        return abs(target - source) <= tol
    return True


def names_dish(case: dict, source: str) -> bool:
    title = _context_text(str(case.get("title", "")))
    for word in TITLE_NON_INGREDIENT:
        title = title.replace(word, "")
    return C.clean(source) in title


def context_compatible(pair: dict, contexts: set[str], case: dict) -> bool:
    """Dish-level rules only (dropped by the unfiltered oracle)."""
    if pair["identity_change"] and names_dish(case, pair["from"]):
        # "양배추샐러드" stays cabbage salad; do not turn the named ingredient into another food.
        return False
    return (not contexts.intersection(pair["forbidden_contexts"])
            and (not pair["allowed_contexts"] or bool(contexts.intersection(pair["allowed_contexts"]))))


def culinary_compatible(pair: dict, contexts: set[str], case: dict, *, enforce_context: bool = True) -> bool:
    source, target = pair["from"], pair["to"]
    if not (C.comp(source)[-1] and C.comp(target)[-1]):
        return False
    if not request_compatible(pair, case):
        return False
    return not enforce_context or context_compatible(pair, contexts, case)


def eligible_pairs(case: dict, *, enforce_context: bool = True) -> list[dict]:
    """Return all applicable pairs in order of target-taste relevance."""
    grams = M.normalized_grams(case["items"])
    contexts = recipe_contexts(case)
    taste, goal = case["taste"], float(case["goal"])
    before = C.vector(case["items"])[taste]
    pairs = [p for p in catalog()["pairs"] if grams.get(p["from"], 0.0) > 0
             and culinary_compatible(p, contexts, case, enforce_context=enforce_context)]
    names = {C.clean(it["name"]): it["name"] for it in case["items"]}

    def relevance(pair):
        source, target = pair["from"], pair["to"]
        after = [dict(it, grams=it["grams"] * (1 - pair["max_alpha"])) if C.clean(it["name"]) == source else it
                 for it in case["items"]] + [{"name": target, "grams": grams[source] * pair["max_alpha"]}]
        delta = C.vector(after)[taste] - before
        return (-math.copysign(1.0, goal) * delta, names[source], target)

    return sorted(pairs, key=relevance)


def target_shares(case: dict) -> dict[str, float]:
    """Leave-one-out taste contributions at the full, constant recipe mass."""
    items = case["items"]
    taste = case["taste"]
    base = C.vector(items)[taste]
    grams = C.by_name(items)
    weights = {}
    for name, amount in grams.items():
        rest = [item for item in items if item["name"] != name]
        rest.append({"name": "물", "grams": amount})
        weights[name] = max(0.0, base - C.vector(rest)[taste])
    total = sum(weights.values())
    return {n: w / total if total else 0.0 for n, w in weights.items()}


def _calc_info(case: dict, shares: dict) -> str:
    vector, taste, goal = C.vector(case["items"]), case["taste"], case["goal"]
    label, unit = {"salty": ("나트륨", "mg"), "sweet": ("당류", "g"),
                   "umami": ("감칠맛 지수(EUC)", ""), "sour": ("유기산", "g")}[taste]
    top = [(name, p) for name, p in sorted(shares.items(), key=lambda item: -item[1]) if p][:4]
    lines = ["[계산기 정보]",
             f"- 지금 {C.KO[taste]}: 요리 100 g당 {label} {vector[taste]:.3g}{unit} → "
             f"요청대로 {goal:+.0%} 바꾸면 목표 {vector[taste] * (1 + goal):.3g}"]
    if top:
        lines.append(f"- {C.KO[taste]}에 기여하는 재료(비율): " + ", ".join(f"{n} {p:.0%}" for n, p in top))
    lines.append("- 다른 맛(되도록 그대로 둘 것): " + ", ".join(f"{C.KO[t]} {vector[t]:.3g}" for t in C.TASTES if t != taste))
    lines.append(f"- 총량 {vector['mass']:.0f} g(총량 변화는 10% 이내로)")
    return "\n".join(lines)


def shown_pairs(case: dict) -> set[tuple[str, str]]:
    """(source, target) keys of the pairs listed in the prompt. The case's table must be active."""
    return {(pair["from"], pair["to"]) for pair in eligible_pairs(case)[:MAX_PROMPT_PAIRS]}


def candidate_text(case: dict) -> str:
    """Swap candidates shown to the model ("" when none). The case's table must be active."""
    names = {C.clean(it["name"]): it["name"] for it in case["items"]}
    options = {}
    for pair in eligible_pairs(case)[:MAX_PROMPT_PAIRS]:
        options.setdefault(names[pair["from"]], []).append(pair["to"])
    return ", ".join(f"{source}→{'/'.join(targets)}" for source, targets in options.items())


def next_call(case: dict) -> str:
    """Retry instruction for this case under the v3 component table."""
    activate(case)
    return next_call_line(candidate_text(case))


def messages_for_v3(case: dict, legacy_messages: list[dict] | None = None) -> list[dict]:
    activate(case)
    if legacy_messages is None:
        shares = target_shares(case)
        legacy_messages = V2.messages_for_v2(case, _calc_info(case, shares), shares=shares)
    shown = candidate_text(case)
    user = legacy_messages[1]["content"].replace(V2.CALL_INSTRUCTION, CALL_INSTRUCTION)
    return [{"role": "system", "content": SYSTEM_V3},
            {"role": "user", "content": f"{user}{CANDIDATE_MARKER}{shown or '없음'}"}]


def _parse(case: dict, text: str) -> tuple[dict | None, str | None, list[str]]:
    try:
        raw = json.loads(text, object_pairs_hook=unique_object)
    except (TypeError, ValueError):
        return None, "json", []
    if not isinstance(raw, dict) or set(raw) not in ({"adjust", "add"}, {"adjust", "add", "replace"}):
        return None, "schema", []
    replace = raw.get("replace")
    base = {"adjust": raw["adjust"], "add": raw["add"]}
    if replace is None:
        call, error, unknown = V2.parse_call(case, call_text(base))
        return (call | {"replace": None} if call is not None else None), error, unknown
    if (not isinstance(replace, dict) or set(replace) != {"from", "to"}
            or not all(isinstance(name, str) for name in replace.values())):
        return None, "schema", []
    names = {C.clean(it["name"]): it["name"] for it in case["items"] if it["grams"] > 0}
    source, target = C.clean(replace["from"]), C.clean(replace["to"])
    if source not in names or (source, target) not in catalog()["registry"]:
        return None, "unknown_replace", [replace["from"], replace["to"]]
    call, error, unknown = V2.parse_call(case, call_text(base))
    if error == "empty":
        call, error = {"adjust": [], "add": None}, None
    if call is None:
        return None, error, unknown
    if call["add"] == target:
        return None, "replace_add_collision", [target]
    call["adjust"] = [n for n in call["adjust"] if C.clean(n) not in {source, target}]
    return call | {"replace": {"from": names[source], "to": target}}, None, []


def call_key(call: dict | None) -> str | None:
    if call is None:
        return None
    return call_text({"adjust": sorted(call["adjust"]), "add": call["add"], "replace": call.get("replace")})


def excess(grade: dict) -> float:
    return V2.excess(dict(grade, n_changed=grade.get("n_changed_effective", grade.get("n_changed"))))


@dataclass(frozen=True)
class V3Result:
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
    concentration: bool = False
    culinary_ok: bool = True
    used_replace: bool = False
    replaced_grams: float = 0.0
    alpha: float = 0.0
    # False when the same call with the swap removed (source adjustable, same solver) also passes.
    replace_needed: bool = False

    @property
    def passed(self) -> bool:
        return bool(self.grade["pass"])


def _error(case, call, error, unknown, *, culinary_ok=True, legacy=False):
    detail = f" ({', '.join(unknown)})" if unknown else ""
    # The legacy (v2-compatible) path keeps the generic line and its own component table.
    line = NEXT_CALL if legacy else next_call(case)
    feedback = f"[계산기 결과] {ERRORS[error]}{detail}\n{line}"
    return V3Result("", call, error, unknown, C.score(case, None), feedback, culinary_ok=culinary_ok)


def _solve_precision(case, call):
    tries = [call["add"]]
    if call["add"] is None:
        tries.extend(name for name in call["adjust"] if name in ADDITIVES)
    options = []
    for add in tries:
        result = C.solve(case["items"], case["taste"], case["goal"], add=add, only=set(call["adjust"]),
                         small_seasoning_01=True)
        if result is not None:
            items = result[0]
            grade = C.score(case, items)
            grade["n_changed_effective"] = grade["n_changed"]
            options.append((add, items, grade))
    if not options:
        return None
    return min(options, key=lambda x: (not x[2]["pass"], excess(x[2]), x[2]["shape"]))


def apply_call(case: dict, text: str, *, precision: str = "v3", enforce_context: bool = True,
               shown_only: bool | None = None) -> V3Result:
    """Grade one model call. shown_only (default: enforce_context and not legacy) limits swaps to
    the prompt's listed pairs; the context-free CPU oracle passes enforce_context=False to search
    the whole catalog."""
    if precision not in {"v3", "legacy", "0.5g"}:
        raise ValueError(f"unknown precision {precision!r}")
    legacy = precision != "v3"
    activate(case, legacy=legacy)
    if shown_only is None:
        shown_only = enforce_context and not legacy
    call, error, unknown = _parse(case, text)
    if legacy and ((call is None and error in V2.ERRORS) or (call is not None and call["replace"] is None)):
        # Preserve all v2 grades, amounts, errors and feedback for omitted or explicit-null replace.
        original = text
        try:
            value = json.loads(text, object_pairs_hook=unique_object)
            if isinstance(value, dict) and "replace" in value and value["replace"] is None:
                original = call_text({k: v for k, v in value.items() if k != "replace"})
        except (TypeError, ValueError):
            pass
        old = V2.apply_call(case, original)
        concentration = old.items is not None and V2.is_concentration_trick(case, old.items)
        return V3Result(old.text, old.call | {"replace": None} if old.call is not None else None,
                        old.error, old.unknown, old.grade, old.feedback, old.items, old.add_used,
                        old.parity_used, old.dilution, concentration)
    if error:
        return _error(case, call, error, unknown, legacy=legacy)
    assert call is not None
    pair = call["replace"]
    used_grams, alpha, culinary_ok = 0.0, 0.0, True
    if pair is None:
        solved = _solve_precision(case, call)
        if solved is None:
            return _error(case, call, "no_solution", [])
        used_add, items, grade = solved
        dilution, concentration = M.safeguards(case, call, items)
    else:
        if legacy:
            return _error(case, call, "legacy_replace", [], legacy=True)
        rule = catalog()["registry"][C.clean(pair["from"]), C.clean(pair["to"])]
        contexts = recipe_contexts(case)
        if not culinary_compatible(rule, contexts, case, enforce_context=False):
            return _error(case, call, "culinary_context", list(pair.values()), culinary_ok=False)
        culinary_ok = culinary_compatible(rule, contexts, case)
        if enforce_context and not culinary_ok:
            return _error(case, call, "culinary_context", list(pair.values()), culinary_ok=False)
        # v3.1: after the dish/request checks (which keep their culinary_context feedback), a model
        # call may only use pairs listed in the prompt (top MAX_PROMPT_PAIRS). v3 accepted any
        # compatible registered pair, so an unshown 9th candidate could pass and earn GRPO reward.
        if shown_only and (rule["from"], rule["to"]) not in shown_pairs(case):
            return _error(case, call, "unknown_replace", list(pair.values()))
        solved = M.solve_replacement(case, call, rule["max_alpha"], main_ingredient=rule["main_ingredient"])
        if solved is None:
            return _error(case, call, "no_solution", [])
        items, grade, used_grams, alpha, dilution, concentration = solved
        used_add = call["add"]
        if grade["pass"] and not (dilution or concentration):
            plain = M.solve_replacement(case, call, rule["max_alpha"], main_ingredient=rule["main_ingredient"],
                                        no_swap=True)
            needed = not (plain is not None and plain.grade["pass"] and not (plain.dilution or plain.concentration))
        else:
            needed = False

    answer = json.dumps({"ingredients": items, "summary": "계산기가 선택한 재료의 양을 정함"},
                        ensure_ascii=False, allow_nan=False)
    feedback = ""
    if not grade["pass"]:
        effective = dict(grade, n_changed=grade["n_changed_effective"])
        previous = V2.failure_feedback_v2(case, call, items, effective).rsplit("\n", 1)[0]
        # The v3 table for this case is still active here (legacy calls returned above).
        feedback = previous + "\n" + next_call_line(candidate_text(case))
    return V3Result(answer, call, None, [], grade, feedback, items, used_add, used_add != call["add"],
                    dilution, concentration, culinary_ok, used_grams > 0, used_grams, alpha,
                    pair is not None and needed)
