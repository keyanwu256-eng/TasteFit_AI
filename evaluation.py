"""비교 실험의 입력 검증, 블라인드 자료 생성, 기술 통계입니다."""

import csv
import io
import random
import re
from collections import defaultdict
from hashlib import sha256
from statistics import mean
from uuid import uuid4

from adapters import items, number, read_json, recipe_from_dict, text
from contracts import format_grams


AUDIT_FIELDS = (
    "data_kind", "recipe_id", "request_id", "condition", "model", "lower_sodium_request",
    "original_sodium_mg_per_serving", "adjusted_sodium_mg_per_serving",
    "claimed_change_pct", "recipe_draft_json", "notes",
)
KEY_FIELDS = ("data_kind", "blind_batch_id", "pair_id", "recipe_id", "request_id", "system_side")
CRITERIA = {
    "adherence": "요청 반영",
    "naturalness": "자연스러움",
    "clarity": "설명 이해도",
}
RATING_FIELDS = ("data_kind", "blind_batch_id", "pair_id", "rater_id") + tuple(
    f"{criterion}_{side}" for criterion in CRITERIA for side in ("a", "b")
)
TASTING_FIELDS = (
    "data_kind", "pair_id", "taster_id", "original_cooked_g", "adjusted_cooked_g",
    "original_salinity_pct", "adjusted_salinity_pct", "original_saltiness_1_5",
    "adjusted_saltiness_1_5", "original_acceptability_1_5", "adjusted_acceptability_1_5", "notes",
)
DATA_LABELS = {"simulated": "테스트 데이터 (모의 데이터)", "observed": "실측·실제 평가 기록"}


def csv_bytes(rows, fields) -> bytes:
    def spreadsheet_value(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", value.strip()):
                return value
            return "'" + value
        return value

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows({field: spreadsheet_value(row.get(field)) for field in fields} for row in rows)
    return buffer.getvalue().encode("utf-8-sig")


def read_csv(data: bytes, fields) -> list[dict]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if "blind_batch_id" in fields and "blind_batch_id" not in (reader.fieldnames or ()):
        raise ValueError("블라인드 배치 ID 열이 없습니다. 같은 배치에서 새 점수표와 대응표를 내려받아 주세요.")
    if (reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames)
            or not set(fields).issubset(reader.fieldnames)):
        raise ValueError("기록 양식의 필수 열이 누락되어 있습니다.")
    rows = [row for row in reader if any(value for key, value in row.items() if key is not None)]
    if any(None in row or any(row[field] is None for field in fields) for row in rows):
        raise ValueError("CSV 행과 머리글의 열 개수가 일치하지 않습니다.")
    return rows


def data_kind(rows) -> str:
    kinds = {row["data_kind"] for row in rows}
    if len(kinds) != 1 or next(iter(kinds)) not in DATA_LABELS:
        raise ValueError("한 파일에 simulated 또는 observed 중 하나만 사용해 주세요.")
    return kinds.pop()


def cell_number(row, field, *, low=0, high=float("inf"), optional=False):
    value = row[field]
    if optional and value == "":
        return None
    return number(float(value), field, minimum=low, maximum=high)


def sodium_audit(rows: list[dict]) -> list[dict]:
    kind = data_kind(rows)
    groups = defaultdict(list)
    used = set()
    for row in rows:
        condition, model = row["condition"], text(row["model"], "model")
        if condition not in {"baseline_llm", "tastefit"} or row["lower_sodium_request"] not in {"yes", "no"}:
            raise ValueError("condition 또는 lower_sodium_request 값을 확인해 주세요.")
        identity = (text(row["recipe_id"], "recipe_id"), text(row["request_id"], "request_id"), condition, model)
        if identity in used:
            raise ValueError("동일한 레시피·요청·조건·모델 기록이 중복됩니다.")
        used.add(identity)
        if row["recipe_draft_json"].strip():
            recipe_from_dict(read_json(row["recipe_draft_json"]))
        original = cell_number(row, "original_sodium_mg_per_serving", optional=True)
        adjusted = cell_number(row, "adjusted_sodium_mg_per_serving", optional=True)
        claimed = cell_number(row, "claimed_change_pct", low=-100, optional=True)
        if row["lower_sodium_request"] == "yes":
            groups[condition, model].append((original, adjusted, claimed))
    summaries = []
    for (condition, model), values in sorted(groups.items()):
        comparable = [(a, b, claim) for a, b, claim in values if a is not None and b is not None]
        errors = [100 * ((b - a) / a) - claim for a, b, claim in comparable if a > 0 and claim is not None]
        count = sum(b >= a for a, b, _ in comparable)
        summaries.append({
            "data_kind": kind, "조건": "일반 LLM" if condition == "baseline_llm" else "TasteFit AI",
            "모델": model, "덜 짜게 요청 수": len(values), "계산 가능 수": len(comparable),
            "나트륨 미감소 수": count, "나트륨 미감소율 (%)": 100 * count / len(comparable) if comparable else None,
            "변화량 오차 계산 수": len(errors), "평균 절대 오차 (%p)": mean(map(abs, errors)) if errors else None,
            "평균 부호 오차 (%p)": mean(errors) if errors else None,
        })
    return summaries


def blind_materials(payload: dict, seed: int):
    kind = payload["data_kind"]
    cases = list(items(payload["pairs"], "pairs"))
    if kind not in DATA_LABELS or len(cases) != 30:
        raise ValueError("자료 유형을 지정하고 비교할 레시피를 30쌍 입력해 주세요.")
    rng = random.Random(seed)
    rng.shuffle(cases)
    system_sides = ["A", "B"] * 15
    rng.shuffle(system_sides)
    public = [
        f"# 레시피 블라인드 평가 · {DATA_LABELS[kind]}", "",
        "각 요청에서 A와 B를 따로 읽고 요청 반영, 자연스러움, 설명 이해도를 각각 평가해 주세요.",
        "1점은 매우 낮음, 3점은 보통, 5점은 매우 높음을 뜻합니다.", "",
    ]
    key, rating_rows, used = [], [], set()
    for index, (case, system_side) in enumerate(zip(cases, system_sides), start=1):
        identity = (text(case["recipe_id"], "recipe_id"), text(case["request_id"], "request_id"))
        if identity in used:
            raise ValueError("동일한 레시피와 요청 조합이 중복됩니다.")
        used.add(identity)
        pair_id = f"B{index:02d}"
        public.extend([f"## {pair_id}", "", text(case["request"], "request"), ""])
        for side in ("A", "B"):
            candidate = case["tastefit" if side == system_side else "baseline_llm"]
            recipe = recipe_from_dict(candidate["recipe"])
            public.extend([f"### 레시피 {side}", ""])
            public.extend(f"- {item.name} {format_grams(item.grams)}" for item in recipe.ingredients)
            public.append("")
            public.extend(f"{index}. {step}" for index, step in enumerate(recipe.steps, start=1))
            public.extend(["", "조정 설명", ""])
            public.extend(f"- {text(reason, 'reasons')}" for reason in items(candidate["reasons"], "reasons"))
            public.append("")
        key.append(dict(data_kind=kind, pair_id=pair_id, recipe_id=identity[0],
                        request_id=identity[1], system_side=system_side))
        rating_rows.append({"data_kind": kind, "pair_id": pair_id})
    batch = f"{uuid4().hex}-{blind_key_digest(key)}"
    for row in key + rating_rows:
        row["blind_batch_id"] = batch
    public[2:2] = [f"블라인드 배치 ID: {batch}", ""]
    return "\n".join(public), key, rating_rows


def blind_key_digest(key: list[dict]) -> str:
    fields = tuple(field for field in KEY_FIELDS if field != "blind_batch_id")
    return sha256(csv_bytes(sorted(key, key=lambda row: row["pair_id"]), fields)).hexdigest()


def blind_batch_id(rows: list[dict], label: str) -> str:
    batch_ids = {(row.get("blind_batch_id") or "").strip() for row in rows}
    if not batch_ids or "" in batch_ids:
        raise ValueError(f"{label}에 블라인드 배치 ID가 없는 기록이 있습니다.")
    if len(batch_ids) != 1:
        raise ValueError(f"{label}에 서로 다른 블라인드 배치 ID가 섞여 있습니다.")
    batch = batch_ids.pop()
    if not re.fullmatch(r"[0-9a-f]{32}-[0-9a-f]{64}", batch):
        raise ValueError(f"{label}의 블라인드 배치 ID 형식이 올바르지 않습니다.")
    return batch


def blind_summary(ratings: list[dict], key: list[dict]) -> list[dict]:
    batch = blind_batch_id(ratings, "평가 점수표")
    if blind_batch_id(key, "A/B 대응표") != batch:
        raise ValueError("평가 점수표와 A/B 대응표의 블라인드 배치 ID가 일치하지 않습니다.")
    kind = data_kind(ratings)
    if data_kind(key) != kind:
        raise ValueError("평가 기록과 대응표의 자료 유형이 다릅니다.")
    sides = {text(row["pair_id"], "pair_id"): row["system_side"] for row in key}
    expected_ids = {f"B{index:02d}" for index in range(1, 31)}
    if len(key) != 30 or set(sides) != expected_ids or list(sides.values()).count("A") != 15 or list(sides.values()).count("B") != 15:
        raise ValueError("A/B 대응표에는 B01부터 B30까지의 고유한 쌍과 A/B 각 15개가 필요합니다.")
    if blind_key_digest(key) != batch.split("-", 1)[1]:
        raise ValueError("A/B 대응표의 레시피, 요청 또는 모델 배정이 생성 당시의 배치와 일치하지 않습니다.")
    scores = defaultdict(list)
    used = set()
    for row in ratings:
        pair_id, rater = row["pair_id"], text(row["rater_id"], "rater_id")
        if pair_id not in sides:
            raise ValueError(f"평가 점수표의 쌍 ID({pair_id})가 A/B 대응표에 없습니다.")
        if (pair_id, rater) in used:
            raise ValueError("같은 평가자가 같은 쌍에 입력한 기록이 중복됩니다.")
        used.add((pair_id, rater))
        for criterion in CRITERIA:
            a, b = (cell_number(row, f"{criterion}_{side}", low=1, high=5, optional=True)
                    for side in ("a", "b"))
            if any(value is not None and not value.is_integer() for value in (a, b)):
                raise ValueError("평가 점수는 1에서 5 사이의 정수여야 합니다.")
            if a is not None and b is not None:
                scores[criterion].append((a, b) if sides[pair_id] == "A" else (b, a))
    return [
        {
            "data_kind": kind, "평가 항목": CRITERIA[criterion], "유효 평가 수": len(pairs),
            "TasteFit AI 평균": mean(a for a, _ in pairs), "일반 LLM 평균": mean(b for _, b in pairs),
            "TasteFit AI 우세": sum(a > b for a, b in pairs), "동점": sum(a == b for a, b in pairs),
            "일반 LLM 우세": sum(a < b for a, b in pairs),
        }
        for criterion, pairs in scores.items()
    ]


def tasting_summary(rows: list[dict]) -> list[dict]:
    kind = data_kind(rows)
    fields = {
        "cooked_g": ("완성 중량 (g)", 0, float("inf")),
        "salinity_pct": ("염도 (%)", 0, 100),
        "saltiness_1_5": ("느낀 짠맛 (1–5)", 1, 5),
        "acceptability_1_5": ("기호도 (1–5)", 1, 5),
    }
    used = set()
    for row in rows:
        identity = (text(row["pair_id"], "pair_id"), text(row["taster_id"], "taster_id"))
        if identity in used:
            raise ValueError("동일한 시식 기록이 중복됩니다.")
        used.add(identity)
    summaries = []
    for field, (label, low, high) in fields.items():
        values = [
            tuple(cell_number(row, f"{version}_{field}", low=low, high=high, optional=True)
                  for version in ("original", "adjusted"))
            for row in rows
        ]
        complete = [(a, b) for a, b in values if a is not None and b is not None]
        if complete:
            summaries.append({
                "data_kind": kind, "측정 항목": label, "유효 기록 수": len(complete),
                "기존 평균": mean(a for a, _ in complete), "조정 평균": mean(b for _, b in complete),
                "평균 변화": mean(b - a for a, b in complete),
            })
    return summaries
