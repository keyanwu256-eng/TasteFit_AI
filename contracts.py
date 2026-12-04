from dataclasses import dataclass
from enum import Enum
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


@dataclass(frozen=True)
class TasteVector:
    ratios: Mapping[Axis, float | None]
    confidence: Mapping[Axis, str]
    salinity_pct: float | None = None
    sugars_g_per_100g: float | None = None
    missing_mass_fraction: float | None = None


@dataclass(frozen=True)
class TargetSpec:
    changes: Mapping[Axis, float]
    fixed_ingredients: tuple[str, ...] = ()
    excluded_ingredients: tuple[str, ...] = ()
    max_salinity_pct: float | None = None


@dataclass(frozen=True)
class RebalanceResult:
    ingredients: tuple[IngredientAmount, ...]
    substitutions: tuple[tuple[str, str], ...]
    contributions: Mapping[Axis, Mapping[str, float]]
    taste: TasteVector
    unmet_axes: tuple[Axis, ...]


@dataclass(frozen=True)
class RecipeWriteup:
    recipe: RecipeDraft
    reasons: tuple[str, ...]


class TeammateServices(Protocol):
    """Provisional adapter boundary. Map the teammate's final schema here."""

    def parse_recipe(self, text: str) -> RecipeDraft: ...

    def taste_vector(self, recipe: RecipeDraft) -> TasteVector: ...

    def parse_request(self, request: str, recipe: RecipeDraft) -> TargetSpec: ...

    def write_recipe(
        self, original: RecipeDraft, result: RebalanceResult, feedback: tuple[str, ...] = ()
    ) -> RecipeWriteup: ...

    def check_recipe(self, writeup: RecipeWriteup, result: RebalanceResult) -> tuple[str, ...]: ...
