from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Real
from typing import Mapping, Protocol


class Axis(str, Enum):
    SWEET = "sweet"
    SALTY = "salty"
    SOUR = "sour"
    BITTER = "bitter"
    UMAMI = "umami"


@dataclass(frozen=True)
class IngredientAmount:
    name: str
    amount: str
    grams: float
    amount_source: str


@dataclass(frozen=True)
class IngredientProfile:
    per_100g: Mapping[str, float | None]
    unit_grams: Mapping[str, float]
    quantity_ratio_bounds: tuple[float, float]
    sources: Mapping[str, str]
    sour_grade: float | None = None
    bitter_grade: float | None = None


IngredientMaster = Mapping[str, IngredientProfile]


@dataclass(frozen=True)
class RecipeDraft:
    name: str
    ingredients: tuple[IngredientAmount, ...]
    steps: tuple[str, ...]
    recipe_id: str = ""


@dataclass(frozen=True)
class TasteVector:
    ratios: Mapping[Axis, float | None]
    confidence: Mapping[Axis, str]
    salinity_pct: float | None = None
    sugars_g_per_100g: float | None = None
    missing_mass_fraction: float | None = None
    sodium_mg_per_100g: float | None = None

    def normalized(self) -> "TasteVector":
        """누락되거나 유효하지 않은 맛 수치를 None으로 통일합니다."""
        return TasteVector(
            {axis: finite_nonnegative(self.ratios.get(axis)) for axis in Axis},
            {axis: self.confidence[axis] for axis in Axis if axis in self.confidence},
            finite_nonnegative(self.salinity_pct),
            finite_nonnegative(self.sugars_g_per_100g),
            finite_nonnegative(self.missing_mass_fraction, maximum=1),
            finite_nonnegative(self.sodium_mg_per_100g),
        )


def finite_nonnegative(value: float | None, *, maximum: float = float("inf")) -> float | None:
    if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value) or not 0 <= value <= maximum:
        return None
    return float(value)


def format_grams(grams: float) -> str:
    """계산용 중량은 그대로 유지하고 화면에서 소수점 둘째 자리까지 표시합니다."""
    if 0 < grams < 0.005:
        return "< 0.01 g"
    return f"{grams:.2f}".rstrip("0").rstrip(".") + " g"


@dataclass(frozen=True)
class TargetSpec:
    changes: Mapping[Axis, float]
    fixed_ingredients: tuple[str, ...] = ()
    excluded_ingredients: tuple[str, ...] = ()
    max_salinity_pct: float | None = None
    max_sodium_mg_per_100g: float | None = None


@dataclass(frozen=True)
class RebalanceResult:
    ingredients: tuple[IngredientAmount, ...]
    substitutions: tuple[tuple[str, str], ...]
    contributions: Mapping[Axis, Mapping[str, float]]
    taste: TasteVector
    unmet_axes: tuple[Axis, ...]
    unavailable_axes: tuple[Axis, ...] = ()
    substitution_reasons: Mapping[str, str] | None = None


@dataclass(frozen=True)
class RecipeWriteup:
    recipe: RecipeDraft
    reasons: tuple[str, ...]


class TeammateServices(Protocol):
    """팀원의 최종 데이터 형식에 맞춰 연결할 임시 인터페이스입니다."""

    def parse_recipe(self, text: str) -> RecipeDraft: ...

    def taste_vector(self, recipe: RecipeDraft) -> TasteVector: ...

    def parse_request(self, request: str, recipe: RecipeDraft) -> TargetSpec: ...

    def write_recipe(
        self, original: RecipeDraft, result: RebalanceResult, feedback: tuple[str, ...] = ()
    ) -> RecipeWriteup: ...

    def check_recipe(self, writeup: RecipeWriteup, result: RebalanceResult) -> tuple[str, ...]: ...
