"""팀원과 합의할 JSON 초안과 Python 서비스 사이의 변환 계층입니다."""

import json
from dataclasses import asdict
from math import isfinite
from typing import Callable, Mapping

from contracts import Axis, IngredientAmount, IngredientMaster, IngredientProfile, RebalanceResult
from contracts import RecipeDraft, RecipeWriteup, TargetSpec, TasteVector


def read_json(text: str) -> object:
    def invalid(token):
        raise ValueError(f"JSON에 허용되지 않는 수치입니다. ({token})")

    return json.loads(text, parse_constant=invalid)


def to_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)


def number(value, field, *, minimum=0, maximum=float("inf")) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not isfinite(value) or not minimum <= value <= maximum):
        raise ValueError(f"{field} 값의 범위 또는 형식이 올바르지 않습니다.")
    return float(value)


def text(value, field) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 값은 비어 있지 않은 문자열이어야 합니다.")
    return value.strip()


def items(value, field):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} 값은 배열이어야 합니다.")
    return value


def ingredients_from_list(data) -> tuple[IngredientAmount, ...]:
    ingredients = tuple(
        IngredientAmount(
            text(item["name"], "name"), text(item["amount"], "amount"),
            number(item["grams"], "grams"), text(item["amount_source"], "amount_source"),
        )
        for item in items(data, "ingredients")
    )
    if (not ingredients or any(item.grams == 0 for item in ingredients)
            or len({item.name for item in ingredients}) != len(ingredients)):
        raise ValueError("재료는 중복 없이 한 가지 이상 포함해야 하며 중량은 0보다 커야 합니다.")
    return ingredients


def recipe_from_dict(data: Mapping) -> RecipeDraft:
    return RecipeDraft(
        text(data["name"], "name"), ingredients_from_list(data["ingredients"]),
        tuple(text(step, "steps") for step in items(data["steps"], "steps")),
        text(data["recipe_id"], "recipe_id"),
    )


def master_from_dict(data: Mapping) -> IngredientMaster:
    master = {}
    for name, item in data.items():
        low, high = (number(value, "quantity_ratio_bounds") for value in item["quantity_ratio_bounds"])
        if low > high:
            raise ValueError("재료 중량 비율의 하한이 상한보다 큽니다.")
        master[text(name, "ingredient")] = IngredientProfile(
            {key: None if value is None else number(value, key) for key, value in item["per_100g"].items()},
            {key: number(value, key) for key, value in item["unit_grams"].items()},
            (low, high), {key: text(value, key) for key, value in item["sources"].items()},
            None if item.get("sour_grade") is None else number(item["sour_grade"], "sour_grade"),
            None if item.get("bitter_grade") is None else number(item["bitter_grade"], "bitter_grade"),
        )
    return master


def taste_from_dict(data: Mapping) -> TasteVector:
    return TasteVector(
        {Axis(key): value for key, value in data["ratios"].items()},
        {Axis(key): text(value, key) for key, value in data.get("confidence", {}).items()},
        data.get("salinity_pct"), data.get("sugars_g_per_100g"), data.get("missing_mass_fraction"),
        data.get("sodium_mg_per_100g"),
    ).normalized()


def target_from_dict(data: Mapping) -> TargetSpec:
    cap = data.get("max_salinity_pct")
    sodium_cap = data.get("max_sodium_mg_per_100g")
    return TargetSpec(
        {Axis(key): number(value, key, minimum=-1) for key, value in data["changes"].items()},
        tuple(text(name, "fixed_ingredients") for name in items(data.get("fixed_ingredients", []), "fixed_ingredients")),
        tuple(text(name, "excluded_ingredients") for name in items(data.get("excluded_ingredients", []), "excluded_ingredients")),
        None if cap is None else number(cap, "max_salinity_pct"),
        None if sodium_cap is None else number(sodium_cap, "max_sodium_mg_per_100g"),
    )


def result_to_dict(result: RebalanceResult) -> dict:
    return asdict(result)


def result_from_dict(data: Mapping) -> RebalanceResult:
    swaps = []
    for pair in items(data["substitutions"], "substitutions"):
        before, after = items(pair, "substitution")
        swaps.append((text(before, "before"), text(after, "after")))
    return RebalanceResult(
        ingredients_from_list(data["ingredients"]), tuple(swaps),
        {Axis(axis): {name: number(value, name, maximum=1) for name, value in shares.items()}
         for axis, shares in data["contributions"].items()},
        taste_from_dict(data["taste"]),
        tuple(Axis(axis) for axis in items(data["unmet_axes"], "unmet_axes")),
        tuple(Axis(axis) for axis in items(data.get("unavailable_axes", []), "unavailable_axes")),
        {name: text(reason, "대체 이유") for name, reason in data["substitution_reasons"].items()}
        if data.get("substitution_reasons") is not None else None,
    )


class JsonTeammateAdapter:
    """제공받은 함수를 호출하고 반환 형식만 변환합니다."""

    def __init__(self, call: Callable[[str, dict], Mapping]):
        self.call = call

    def parse_recipe(self, text: str) -> RecipeDraft:
        return recipe_from_dict(self.call("parse_recipe", {"text": text}))

    def taste_vector(self, recipe: RecipeDraft) -> TasteVector:
        return taste_from_dict(self.call("taste_vector", {"recipe": asdict(recipe)}))

    def parse_request(self, request: str, recipe: RecipeDraft) -> TargetSpec:
        return target_from_dict(self.call("parse_request", {"request": request, "recipe": asdict(recipe)}))

    def write_recipe(self, original: RecipeDraft, result: RebalanceResult, feedback: tuple[str, ...] = ()) -> RecipeWriteup:
        response = self.call("write_recipe", {
            "original": asdict(original), "result": result_to_dict(result), "feedback": feedback,
        })
        return RecipeWriteup(
            recipe_from_dict(response["recipe"]), tuple(text(reason, "reasons") for reason in items(response["reasons"], "reasons")),
        )

    def check_recipe(self, writeup: RecipeWriteup, result: RebalanceResult) -> tuple[str, ...]:
        response = self.call("check_recipe", {"writeup": asdict(writeup), "result": result_to_dict(result)})
        return tuple(text(issue, "issues") for issue in items(response["issues"], "issues"))
