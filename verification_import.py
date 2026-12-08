"""규칙, 모델 출력, 검토 근거를 연결해 오프라인 검증기에 전달합니다."""

import json
from dataclasses import asdict
from hashlib import sha256

from adapters import items, number, recipe_from_dict, text
from benchmark import CONDITIONS
from evaluation import DATA_LABELS
from verification import IngredientEvidence, ModelCase, SODIUM_UNITS, SodiumEvidence
from verification import Status, compare_models, instructions_from_dict, verify


RULE_LABELS = {
    "forbid_ingredient": "금지 식재료", "exclude_allergen": "알레르기 유발 성분 제외",
    "replace_ingredient": "지정 재료 대체", "replace_category": "지정 분류 재료 대체",
    "sodium_max": "나트륨 상한", "sodium_reduction_pct": "나트륨 감소 목표",
}


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label}은 JSON 객체여야 합니다.")
    return value


def _header(data):
    record = _object(data, "업로드 파일")
    kind = record.get("data_kind")
    if kind not in DATA_LABELS:
        raise ValueError("자료 유형은 simulated 또는 observed로 지정해 주세요.")
    return kind, text(record.get("dataset_id"), "자료 세트 ID"), text(record.get("rule_version"), "규칙 버전")


def _check_header(data, expected):
    if _header(data) != expected:
        raise ValueError("자료 유형, 자료 세트 ID 또는 규칙 버전이 파일 간에 일치하지 않습니다.")


def _pair(record):
    return text(record.get("recipe_id"), "레시피 ID"), text(record.get("request_id"), "요청 ID")


def recipe_fingerprint(recipe) -> str:
    """검토 근거를 파일 이름이 아닌 실제 레시피 내용에 연결합니다."""
    serialized = json.dumps(asdict(recipe), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(serialized.encode("utf-8")).hexdigest()


def _names(value, label, *, optional=False):
    if value is None and optional:
        return None
    return tuple(text(name, label) for name in items(value, label))


def _lookup_key(name):
    return text(name, "재료 이름").casefold()


def _evidence(data):
    ingredients, observations = {}, {}
    for entry in items(data.get("ingredients", []), "재료 근거"):
        entry = _object(entry, "재료 근거")
        identifier = text(entry.get("ingredient_id"), "표준 재료 ID")
        complete = entry.get("allergens_complete", False)
        if not isinstance(complete, bool):
            raise ValueError("알레르기 정보 완전성은 참 또는 거짓이어야 합니다.")
        categories = _names(entry.get("categories"), "재료 분류", optional=True)
        contact = _names(entry.get("cross_contact"), "교차 접촉 성분", optional=True)
        profile = IngredientEvidence(
            identifier, text(entry.get("source"), "재료 자료 출처"),
            _names(entry.get("components"), "복합 성분", optional=True),
            None if categories is None else frozenset(categories),
            frozenset(_names(entry.get("allergens", []), "알레르기 유발 성분")), complete,
            None if contact is None else frozenset(contact),
        )
        for name in dict.fromkeys(map(_lookup_key, (identifier, *_names(entry.get("aliases", []), "재료 별명")))):
            if name in ingredients:
                raise ValueError("재료 ID 또는 별명이 여러 근거에 중복됩니다.")
            ingredients[name] = profile

    for entry in items(data.get("recipe_evidence", []), "레시피 근거"):
        entry = _object(entry, "레시피 근거")
        recipe = recipe_from_dict(_object(entry.get("recipe"), "검토한 레시피"))
        fingerprint = recipe_fingerprint(recipe)
        if fingerprint in observations:
            raise ValueError("같은 레시피 내용에 대한 검토 근거가 중복됩니다.")
        sodium = None
        if entry.get("sodium") is not None:
            value = _object(entry["sodium"], "나트륨 근거")
            unit = text(value.get("unit"), "나트륨 단위")
            if unit not in SODIUM_UNITS:
                raise ValueError("나트륨 단위는 mg/100g 또는 mg/serving이어야 합니다.")
            sodium = SodiumEvidence(
                number(value.get("value"), "나트륨 수치"), unit,
                text(value.get("basis"), "나트륨 비교 기준"), text(value.get("source"), "나트륨 자료 출처"),
            )
        steps = _names(entry.get("reviewed_steps"), "검토한 조리 단계 재료", optional=True)
        if steps is not None:
            text(entry.get("step_source"), "조리 단계 검토 출처")
        observations[fingerprint] = (sodium, steps)
    return ingredients, observations


def run_verification_import(rules, outputs, evidence=None):
    header = _header(rules)
    kind, dataset_id, version = header
    _check_header(outputs, header)
    if evidence is not None:
        _check_header(evidence, header)
    ingredients, observations = _evidence(evidence or {})
    cases = {}
    for entry in items(rules.get("cases"), "검증 대상"):
        entry = _object(entry, "검증 대상")
        pair = _pair(entry)
        if pair in cases:
            raise ValueError("같은 레시피와 요청의 지시 규칙이 중복됩니다.")
        if entry.get("rule_version", version) != version:
            raise ValueError("검증 대상의 규칙 버전이 파일과 다릅니다.")
        spec = instructions_from_dict(entry | {"rule_version": version})
        original = recipe_from_dict(_object(entry.get("original"), "원본 레시피"))
        if original.recipe_id != spec.recipe_id:
            raise ValueError("원본 레시피 ID가 지시 규칙의 레시피 ID와 다릅니다.")
        cases[pair] = (spec, original)
    if not cases:
        raise ValueError("검증할 지시 규칙을 하나 이상 입력해 주세요.")

    records, model_names = {}, {}
    for entry in items(outputs.get("records"), "모델 출력 목록"):
        entry = _object(entry, "모델 출력 기록")
        pair = _pair(entry)
        condition = entry.get("condition")
        if condition not in CONDITIONS:
            raise ValueError("일반 LLM과 파인튜닝 LLM 조건만 사용할 수 있습니다.")
        if entry.get("rule_version", version) != version:
            raise ValueError("모델 출력의 규칙 버전이 파일과 다릅니다.")
        if pair not in cases:
            raise ValueError("모델 출력의 레시피·요청 ID에 해당하는 규칙이 없습니다.")
        model = text(entry.get("model"), "모델 이름")
        if model_names.setdefault(condition, model) != model:
            raise ValueError("조건마다 하나의 모델 이름을 사용해 주세요.")
        if (pair, condition) in records:
            raise ValueError("같은 레시피·요청·모델 조건의 출력이 중복됩니다.")
        if "output" not in entry:
            raise ValueError("모델 출력 필드가 없습니다. 미수집 출력은 null로 표시해 주세요.")
        records[pair, condition] = entry["output"]

    def observation(recipe):
        return observations.get(recipe_fingerprint(recipe), (None, None))

    results, detail = [], []
    for pair, (spec, original) in cases.items():
        for condition in CONDITIONS:
            output = records.get((pair, condition))
            result = verify(
                original, output, spec, lookup=lambda name: ingredients.get(_lookup_key(name)),
                calculate_sodium=lambda recipe: observation(recipe)[0],
                original_reviewed_steps=observation(original)[1],
                output_step_lookup=lambda recipe: observation(recipe)[1],
            )
            results.append(ModelCase(condition, kind, result))
            context = {
                "data_kind": kind, "자료 세트 ID": dataset_id, "규칙 버전": version,
                "레시피 ID": pair[0], "요청 ID": pair[1], "조건": CONDITIONS[condition],
                "모델": model_names.get(condition), "요청 결과": result.status.value,
            }
            if result.output_status == "invalid":
                detail.append(context | {
                    "규칙 ID": "", "검증 항목": "모델 출력 형식", "규칙 결과": Status.FAIL.value,
                    "코드": "output_invalid", "이유": "모델 출력이 레시피 형식과 일치하지 않습니다.",
                    "근거": " / ".join(result.rules[0].evidence),
                })
            for rule in result.rules:
                detail.append(context | {
                    "규칙 ID": rule.rule_id, "검증 항목": RULE_LABELS[rule.kind], "규칙 결과": rule.status.value,
                    "코드": rule.code, "이유": rule.reason, "근거": " / ".join(rule.evidence),
                })
    report = compare_models(results)
    report["dataset_id"] = dataset_id
    report["submitted_pairs"] = sum(all((pair, condition) in records for condition in CONDITIONS) for pair in cases)
    return report, detail
