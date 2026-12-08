"""일반·파인튜닝 LLM의 같은 요청에 대한 결과를 비교합니다."""

from collections import defaultdict
from math import isfinite
from statistics import mean

from adapters import read_json, recipe_from_dict, text
from evaluation import cell_number, data_kind
from sodium import sodium_comparison


FIELDS = (
    "data_kind", "recipe_id", "request_id", "condition", "model",
    "original_sodium_mg_per_serving", "target_reduction_pct",
    "reference_sodium_mg_per_serving", "predicted_sodium_mg_per_serving", "sodium_error_tolerance_mg",
    "substitution_reasonable", "taste_preference_met", "rubric_id", "recipe_draft_json",
    "failure_reason", "improvement_direction",
)
CONDITIONS = {"baseline_llm": "일반 LLM", "fine_tuned_llm": "파인튜닝 LLM"}
FAIL_REASON = "실패 원인"
IMPROVEMENT = "개선 방향"


def assessed_flag(row, field):
    value = row[field].strip()
    if value not in {"", "yes", "no"}:
        raise ValueError(f"{field}에 yes, no 또는 빈칸을 입력해 주세요.")
    if value and not row["rubric_id"].strip():
        raise ValueError("재료 대체와 오미 평가는 합의된 평가 기준 ID가 필요해요.")
    return None if not value else value == "yes"


def benchmark_cases(rows):
    if not rows:
        return []
    kind = data_kind(rows)
    cases, used = [], set()
    models = {}
    inputs = {}
    for row in rows:
        condition = row["condition"]
        model = text(row["model"], "모델")
        if condition not in CONDITIONS:
            raise ValueError("비교 조건은 일반 LLM 또는 파인튜닝 LLM이어야 해요.")
        if models.setdefault(condition, model) != model:
            raise ValueError("한 파일에서 조건별로 모델 한 개만 비교해 주세요.")
        pair = (text(row["recipe_id"], "레시피 ID"), text(row["request_id"], "요청 ID"))
        identity = pair + (condition,)
        if identity in used:
            raise ValueError("같은 레시피·요청·조건의 기록이 중복되었어요.")
        used.add(identity)
        original = cell_number(row, "original_sodium_mg_per_serving", optional=True)
        target = cell_number(row, "target_reduction_pct", high=100, optional=True)
        tolerance = cell_number(row, "sodium_error_tolerance_mg", optional=True)
        rubric = row["rubric_id"].strip()
        previous = inputs.setdefault(pair, (original, target, tolerance, rubric))
        if any(a is not None and b is not None and a != b for a, b in zip(previous[:3], (original, target, tolerance))):
            raise ValueError("같은 요청의 기존 나트륨, 목표 감소율과 허용 오차를 맞춰 주세요.")
        if previous[3] and rubric and previous[3] != rubric:
            raise ValueError("같은 요청은 같은 평가 기준 ID를 사용해 주세요.")
        reference = cell_number(row, "reference_sodium_mg_per_serving", optional=True)
        predicted = cell_number(row, "predicted_sodium_mg_per_serving", optional=True)
        substitution = assessed_flag(row, "substitution_reasonable")
        preference = assessed_flag(row, "taste_preference_met")

        raw = row["recipe_draft_json"].strip()
        valid = None
        if raw:
            try:
                recipe_from_dict(read_json(raw))
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
                valid = False
            else:
                valid = True

        usable = valid is not False
        error = predicted - reference if usable and predicted is not None and reference is not None else None
        _, _, _, reduction, achieved = sodium_comparison(original, reference if usable else None, target)
        failures = []
        if valid is False:
            failures.append("모델 출력 형식 오류")
        if error is not None and tolerance is not None and abs(error) > tolerance:
            failures.append("나트륨 계산 오차 초과")
        if achieved is False:
            failures.append("저나트륨 목표 미달")
        if substitution is False and usable:
            failures.append("부적절한 재료 대체")
        if preference is False and usable:
            failures.append("오미 선호 불충족")

        cases.append({
            "data_kind": kind, "조건": CONDITIONS[condition], "모델": model,
            "레시피 ID": pair[0], "요청 ID": pair[1], "평가 기준 ID": rubric,
            "기존 나트륨 (mg/인분)": original, "목표 감소율 (%)": target,
            "기준 나트륨 (mg/인분)": reference, "모델 나트륨 (mg/인분)": predicted,
            "실제 감소율 (%)": reduction, "나트륨 오차 (mg)": error,
            "저나트륨 목표": achieved, "재료 대체 판단": substitution if usable else None,
            "오미 선호 충족": preference if usable else None, "출력 형식": valid,
            "실패 유형": " · ".join(failures), FAIL_REASON: row["failure_reason"],
            IMPROVEMENT: row["improvement_direction"],
        })
    return cases


METRICS = (
    ("나트륨 오차 (mg)", "나트륨 평균 절대 오차 (mg)", lambda values: mean(map(abs, values))),
    ("저나트륨 목표", "저나트륨 목표 달성률 (%)", lambda values: 100 * mean(values)),
    ("재료 대체 판단", "적절한 재료 대체율 (%)", lambda values: 100 * mean(values)),
    ("오미 선호 충족", "오미 선호 충족률 (%)", lambda values: 100 * mean(values)),
    ("출력 형식", "출력 형식 유효율 (%)", lambda values: 100 * mean(values)),
)


def benchmark_summary(cases):
    pairs = defaultdict(dict)
    for case in cases:
        pairs[case["레시피 ID"], case["요청 ID"]][case["조건"]] = case
    matched = [pair for pair in pairs.values() if len(pair) == len(CONDITIONS)]
    models = {case["조건"]: case["모델"] for case in cases}
    return [
        {"data_kind": cases[0]["data_kind"], "지표": label, "비교 쌍 수": len(eligible),
         **{condition: aggregate([pair[condition][field] for pair in eligible]) if eligible else None
            for condition in CONDITIONS.values()}}
        for field, label, aggregate in METRICS
        for eligible in [[pair for pair in matched
                          if all(case[field] is not None for case in pair.values())]]
    ] if len(models) == len(CONDITIONS) else []
