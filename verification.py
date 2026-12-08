"""모델과 화면에 의존하지 않는 식단 지시 이행 검증입니다."""

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from json import JSONDecodeError
from typing import Callable, Mapping

from adapters import items, number, read_json, recipe_from_dict, text
from contracts import RecipeDraft, finite_nonnegative
from sodium import meets_sodium_cap, sodium_cap_for_reduction


class Status(str, Enum):
    PASS = "충족"
    FAIL = "미충족"
    UNKNOWN = "검증 불가"


DIET_RULES = {"forbid_ingredient", "exclude_allergen", "replace_ingredient", "replace_category"}
SODIUM_RULES = {"sodium_max", "sodium_reduction_pct"}
SODIUM_UNITS = {"mg/100g", "mg/serving"}


@dataclass(frozen=True)
class Rule:
    rule_id: str
    kind: str
    subject_id: str | None = None
    replacement_id: str | None = None
    limit: float | None = None
    unit: str | None = None
    basis: str | None = None
    check_cross_contact: bool = True

    def __post_init__(self):
        text(self.rule_id, "rule_id")
        if not isinstance(self.check_cross_contact, bool):
            raise ValueError("check_cross_contact는 참 또는 거짓이어야 합니다.")
        if self.kind in DIET_RULES:
            text(self.subject_id, "subject_id")
            if self.kind.startswith("replace_"):
                text(self.replacement_id, "replacement_id")
        elif self.kind in SODIUM_RULES:
            if self.unit not in SODIUM_UNITS:
                raise ValueError("나트륨 단위는 mg/100g 또는 mg/serving이어야 합니다.")
            number(self.limit, "limit", maximum=100 if self.kind == "sodium_reduction_pct" else float("inf"))
            text(self.basis, "basis")
        else:
            raise ValueError("지원하지 않는 검증 규칙입니다.")


@dataclass(frozen=True)
class InstructionSet:
    rule_version: str
    recipe_id: str
    request_id: str
    rules: tuple[Rule, ...]

    def __post_init__(self):
        for field in ("rule_version", "recipe_id", "request_id"):
            text(getattr(self, field), field)
        if not self.rules or len({rule.rule_id for rule in self.rules}) != len(self.rules):
            raise ValueError("검증 규칙이 비어 있거나 규칙 ID가 중복됩니다.")


def instructions_from_dict(data: Mapping) -> InstructionSet:
    rules = []
    for entry in items(data["rules"], "rules"):
        rule_id = text(entry["rule_id"], "rule_id")
        kind = text(entry["kind"], "kind")
        if kind in DIET_RULES:
            rules.append(Rule(
                rule_id, kind, text(entry["subject_id"], "subject_id"),
                text(entry["replacement_id"], "replacement_id") if kind.startswith("replace_") else None,
                check_cross_contact=entry.get("check_cross_contact", True),
            ))
        elif kind in SODIUM_RULES:
            rules.append(Rule(rule_id, kind, limit=entry["limit"], unit=text(entry["unit"], "unit"),
                              basis=text(entry["basis"], "basis")))
        else:
            raise ValueError("지원하지 않는 검증 규칙입니다.")
    return InstructionSet(
        text(data["rule_version"], "rule_version"), text(data["recipe_id"], "recipe_id"),
        text(data["request_id"], "request_id"), tuple(rules),
    )


@dataclass(frozen=True)
class IngredientEvidence:
    ingredient_id: str
    source: str
    components: tuple[str, ...] | None = None
    categories: frozenset[str] | None = None
    allergens: frozenset[str] = frozenset()
    allergens_complete: bool = False
    cross_contact: frozenset[str] | None = None


@dataclass(frozen=True)
class SodiumEvidence:
    value: float
    unit: str
    basis: str
    source: str


@dataclass(frozen=True)
class RuleResult:
    rule_id: str
    kind: str
    status: Status
    code: str
    reason: str
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationResult:
    instructions: InstructionSet
    status: Status
    rules: tuple[RuleResult, ...]
    output_status: str


def _result(rule, status, code, reason, evidence=()):
    return RuleResult(rule.rule_id, rule.kind, status, code, reason, tuple(evidence))


def _composition(recipe, lookup, reviewed_steps):
    """재료표와 별도 검토한 조리 단계에서 성분을 펼칩니다."""
    found, gaps = [], []

    def walk(name, path, parents):
        trail = (*path, name)
        location = " → ".join(trail)
        profile = lookup(name)
        if not profile or not profile.source.strip():
            gaps.append(f"{location}: 출처를 확인할 수 없음")
            return
        found.append((profile, f"{location} [{profile.source}]"))
        if profile.ingredient_id in parents or profile.components is None:
            gaps.append(f"{location}: 성분을 확인할 수 없음")
            return
        for component in profile.components:
            walk(component, trail, parents | {profile.ingredient_id})

    for item in recipe.ingredients:
        walk(item.name, ("재료표",), set())
    if reviewed_steps is None and recipe.steps:
        gaps.append("조리 단계의 재료를 검토한 기록이 없음")
    for name in reviewed_steps or ():
        walk(name, ("조리 단계",), set())
    return found, gaps


def _absence(rule, candidates, gaps):
    hits = []
    unknown = list(gaps)
    for profile, location in candidates:
        if rule.kind == "exclude_allergen":
            if rule.subject_id in profile.allergens:
                hits.append(location)
            if not profile.allergens_complete:
                unknown.append(f"{location}: 알레르기 유발 성분 정보 부족")
            if rule.check_cross_contact:
                if profile.cross_contact is None:
                    unknown.append(f"{location}: 교차 접촉 정보 부족")
                elif rule.subject_id in profile.cross_contact:
                    hits.append(f"{location}: 교차 접촉 가능성 명시")
        elif rule.subject_id == profile.ingredient_id:
            hits.append(location)
    if hits:
        return _result(rule, Status.FAIL, "forbidden_present", "제외해야 할 재료 또는 성분이 확인되었습니다.", hits)
    if unknown:
        return _result(rule, Status.UNKNOWN, "ingredient_evidence_missing", "확인하지 못한 재료 정보가 있습니다.", unknown)
    evidence = [location for _, location in candidates]
    return _result(rule, Status.PASS, "excluded", "검토한 자료에서 제외 성분이 확인되지 않았습니다. 실제 섭취 안전을 보장하지 않습니다.",
                   evidence)


def _replacement_amounts(recipe, lookup, rule):
    weights = Counter()
    uncertain = []
    for item in recipe.ingredients:
        profile = lookup(item.name)
        if not profile or not profile.source.strip():
            uncertain.append(item.name)
            continue
        if rule.kind == "replace_ingredient":
            matches = profile.ingredient_id == rule.replacement_id
        else:
            if profile.categories is None:
                uncertain.append(item.name)
                continue
            matches = rule.replacement_id in profile.categories
        if matches:
            weights[profile.ingredient_id] += item.grams
    return weights, uncertain


def _replacement(rule, original, final, lookup, baseline_composition, final_composition):
    removal = _absence(rule, *final_composition)
    if removal.status is Status.FAIL:
        return removal
    original_entries, original_gaps = baseline_composition
    sources = [location for profile, location in original_entries if profile.ingredient_id == rule.subject_id]
    if not sources:
        return _result(rule, Status.UNKNOWN, "original_ingredient_unconfirmed",
                       "원본에서 바꿀 재료를 확인할 수 없습니다.", original_gaps)
    before, unknown_before = _replacement_amounts(original, lookup, rule)
    after, unknown_after = _replacement_amounts(final, lookup, rule)
    if not unknown_before and not unknown_after and not any(
        amount > before[name] + 1e-9 for name, amount in after.items()
    ):
        return _result(rule, Status.FAIL, "replacement_not_added", "지정된 대체 재료가 추가되거나 늘어나지 않았습니다.", sources)
    if removal.status is Status.UNKNOWN or unknown_before:
        return _result(rule, Status.UNKNOWN, "replacement_evidence_missing",
                       "기존 재료의 제거 또는 대체 재료의 증가를 확인할 수 없습니다.", (*removal.evidence, *unknown_before))
    increases = [f"{name}: {before[name]:g} g → {amount:g} g" for name, amount in after.items()
                 if amount > before[name] + 1e-9]
    if increases:
        return _result(rule, Status.PASS, "replacement_verified",
                       "기존 재료가 제거되고 지정된 대체 재료가 늘어났습니다.", (*sources, *increases))
    return _result(rule, Status.UNKNOWN, "replacement_evidence_missing", "대체 재료의 종류를 확인할 수 없습니다.", unknown_after)


def _verify_sodium(rule, original, final, calculate_sodium):
    before = calculate_sodium(original) if rule.kind == "sodium_reduction_pct" else None
    after = calculate_sodium(final)
    needed = (before, after) if rule.kind == "sodium_reduction_pct" else (after,)
    if any(entry is None or not entry.source.strip() or finite_nonnegative(entry.value) is None for entry in needed):
        return _result(rule, Status.UNKNOWN, "sodium_evidence_missing", "출처가 확인되는 나트륨 수치가 부족합니다.")
    if any((entry.unit, entry.basis) != (rule.unit, rule.basis) for entry in needed):
        return _result(rule, Status.UNKNOWN, "sodium_basis_mismatch", "나트륨 수치의 단위 또는 비교 기준이 일치하지 않습니다.",
                       (f"요구 기준: {rule.unit} [{rule.basis}]",
                        *(f"{entry.unit} [{entry.basis}] ({entry.source})" for entry in needed)))
    cap = sodium_cap_for_reduction(before.value, rule.limit) if before is not None else rule.limit
    evidence = [f"조정 나트륨: {after.value:g} {after.unit} [{after.source}]",
                f"상한: {cap:g} {rule.unit} [{rule.basis}]"]
    if before is not None:
        evidence.insert(0, f"기존 나트륨: {before.value:g} {before.unit} [{before.source}]")
    if meets_sodium_cap(after.value, cap):
        return _result(rule, Status.PASS, "sodium_within_limit", "나트륨 상한을 충족합니다.", evidence)
    return _result(rule, Status.FAIL, "sodium_over_limit", "나트륨 상한을 초과했습니다.", evidence)


def verify(
    original: RecipeDraft,
    output: str | Mapping | None,
    instructions: InstructionSet,
    *,
    lookup: Callable[[str], IngredientEvidence | None] = lambda _: None,
    calculate_sodium: Callable[[RecipeDraft], SodiumEvidence | None] = lambda _: None,
    original_reviewed_steps: tuple[str, ...] | None = None,
    output_reviewed_steps: tuple[str, ...] | None = None,
    output_step_lookup: Callable[[RecipeDraft], tuple[str, ...] | None] | None = None,
) -> VerificationResult:
    if original.recipe_id != instructions.recipe_id:
        raise ValueError("원본 레시피와 검증 지시의 레시피 ID가 다릅니다.")
    if output is None:
        rules = tuple(_result(rule, Status.UNKNOWN, "output_missing", "모델 출력이 제공되지 않았습니다.")
                      for rule in instructions.rules)
        return VerificationResult(instructions, Status.UNKNOWN, rules, "missing")
    try:
        final = recipe_from_dict(read_json(output) if isinstance(output, str) else output)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as error:
        if isinstance(error, JSONDecodeError):
            evidence = (f"JSON 구문을 읽을 수 없음 · {error.lineno}행 {error.colno}열",)
        elif isinstance(error, KeyError):
            evidence = (f"필수 필드 누락: {error.args[0]}",)
        else:
            evidence = ("재료, 중량 또는 조리 단계가 레시피 형식에 맞지 않음",)
        rules = tuple(_result(rule, Status.UNKNOWN, "output_invalid",
                              "모델 출력 형식이 올바르지 않아 이 규칙을 확인할 수 없습니다.", evidence)
                      for rule in instructions.rules)
        return VerificationResult(instructions, Status.FAIL, rules, "invalid")

    final_composition = None
    if any(rule.kind in DIET_RULES for rule in instructions.rules):
        if output_step_lookup is not None:
            output_reviewed_steps = output_step_lookup(final)
        final_composition = _composition(final, lookup, output_reviewed_steps)
    baseline_composition = _composition(original, lookup, original_reviewed_steps) if any(
        rule.kind.startswith("replace_") for rule in instructions.rules
    ) else None
    results = []
    for rule in instructions.rules:
        if rule.kind in SODIUM_RULES:
            result = _verify_sodium(rule, original, final, calculate_sodium)
        elif rule.kind in {"replace_ingredient", "replace_category"}:
            result = _replacement(rule, original, final, lookup, baseline_composition, final_composition)
        else:
            result = _absence(rule, *final_composition)
        results.append(result)
    statuses = {result.status for result in results}
    overall = Status.FAIL if Status.FAIL in statuses else Status.UNKNOWN if Status.UNKNOWN in statuses else Status.PASS
    return VerificationResult(instructions, overall, tuple(results), "valid")


@dataclass(frozen=True)
class ModelCase:
    condition: str
    data_kind: str
    result: VerificationResult


def rates(statuses) -> dict:
    counts = Counter(statuses)
    passed, failed, unknown = (counts[status] for status in Status)
    evaluated, total = passed + failed, passed + failed + unknown
    return {
        "passed": passed, "failed": failed, "unverifiable": unknown,
        "evaluated": evaluated, "total": total,
        "adherence_pct": 100 * passed / evaluated if evaluated else None,
        "coverage_pct": 100 * evaluated / total if total else None,
    }


def compare_models(cases: list[ModelCase]) -> dict:
    conditions = ("baseline_llm", "fine_tuned_llm")
    versions = {case.result.instructions.rule_version for case in cases}
    data_kinds = {case.data_kind for case in cases}
    if len(versions) > 1 or len(data_kinds) > 1 or data_kinds - {"simulated", "observed"}:
        raise ValueError("한 비교에 규칙 버전과 자료 유형을 섞을 수 없습니다.")

    grouped = {condition: [] for condition in conditions}
    by_pair = {}
    for case in cases:
        if case.condition not in grouped:
            raise ValueError("일반 LLM 또는 파인튜닝 LLM 조건을 사용해 주세요.")
        spec = case.result.instructions
        pair = by_pair.setdefault((spec.recipe_id, spec.request_id), {})
        if case.condition in pair:
            raise ValueError("같은 레시피와 요청, 조건의 결과가 중복되었습니다.")
        if pair and next(iter(pair.values())).instructions != spec:
            raise ValueError("비교할 두 모델의 지시 규칙이나 나트륨 단위·기준이 다릅니다.")
        pair[case.condition] = case.result
        grouped[case.condition].append(case.result)

    matched = [pair for pair in by_pair.values() if len(pair) == 2]
    comparable = [pair for pair in matched if all(result.status is not Status.UNKNOWN for result in pair.values())]
    rule_types = sorted({rule.kind for case in cases for rule in case.result.rules})
    return {
        "data_kind": next(iter(data_kinds), None),
        "rule_version": next(iter(versions), None),
        "matched_pairs": len(matched),
        "comparable_pairs": len(comparable),
        "models": {
            condition: {
                "all_requests": rates(result.status for result in grouped[condition]),
                "paired_requests": rates(pair[condition].status for pair in comparable),
                "by_rule_type": {
                    kind: rates(rule.status for result in grouped[condition] for rule in result.rules if rule.kind == kind)
                    for kind in rule_types
                },
            }
            for condition in conditions
        },
    }
