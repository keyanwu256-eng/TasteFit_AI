from dataclasses import replace
from math import isfinite, sqrt
from typing import Callable, Mapping

import numpy as np
from scipy.optimize import least_squares, minimize

from contracts import Axis, IngredientAmount, IngredientMaster, RebalanceResult
from contracts import RecipeDraft, TargetSpec, TasteVector, finite_nonnegative, format_grams
from sodium import meets_sodium_cap


class NoFeasibleRecipe(ValueError):
    pass


class SodiumDataUnavailable(ValueError):
    pass


class NoFeasibleLowSodiumRecipe(NoFeasibleRecipe):
    pass


def rebalance(
    recipe: RecipeDraft,
    target: TargetSpec,
    master: IngredientMaster,
    taste_vector: Callable[[RecipeDraft], TasteVector],
    substitutions: Mapping[str, tuple[str, ...]],
    additions: Mapping[str, float],
    contributions: Callable[[RecipeDraft], Mapping[Axis, Mapping[str, float]]],
    *,
    mass_tolerance: float = 0.10,
) -> RebalanceResult:
    """기존 재료 조합과 한 가지 재료를 대체한 각 후보를 비교합니다."""
    original = {item.name: item for item in recipe.ingredients}
    if len(original) != len(recipe.ingredients) or not original:
        raise ValueError("레시피에는 재료가 하나 이상 있어야 하며 재료 이름은 중복될 수 없습니다.")
    if any(not isfinite(item.grams) or item.grams <= 0 for item in original.values()):
        raise ValueError("기존 레시피의 재료 중량은 0보다 큰 유한한 값이어야 합니다.")
    if not 0 <= mass_tolerance < 1:
        raise ValueError("총중량 허용 오차는 0 이상 1 미만이어야 합니다.")
    if any(not isfinite(change) or change < -1 for change in target.changes.values()):
        raise ValueError("목표 변화율은 -1 이상의 유한한 값이어야 합니다.")
    if target.max_salinity_pct is not None and (
        not isfinite(target.max_salinity_pct) or target.max_salinity_pct < 0
    ):
        raise ValueError("염도 상한은 0 이상의 유한한 값이어야 합니다.")
    sodium_cap = target.max_sodium_mg_per_100g
    if sodium_cap is not None and finite_nonnegative(sodium_cap) is None:
        raise ValueError("나트륨 상한은 0 이상의 유한한 값이어야 합니다.")
    missing_sodium = False
    fixed, excluded = set(target.fixed_ingredients), set(target.excluded_ingredients)
    if fixed & excluded:
        raise NoFeasibleRecipe("같은 재료를 고정 재료와 제외 재료로 동시에 지정할 수 없습니다.")
    baseline = taste_vector(recipe).normalized()
    axes = [Axis.SALTY, Axis.SWEET, Axis.UMAMI]
    if target.changes.get(Axis.SOUR):
        axes.append(Axis.SOUR)
    goals = {}
    for axis in axes:
        ratio = baseline.ratios[axis]
        if ratio is not None:
            goal = finite_nonnegative(ratio * (1 + target.changes.get(axis, 0)))
            if goal is not None:
                goals[axis] = goal
    requested = {axis for axis, change in target.changes.items() if change}
    mass = sum(item.grams for item in original.values())
    min_mass, max_mass = mass * (1 - mass_tolerance), mass * (1 + mass_tolerance)
    if not isfinite(max_mass):
        raise ValueError("레시피의 총중량을 계산할 수 없습니다.")
    constraint_tolerance = min(1e-7, min_mass * 1e-6)
    best = None
    best_score = (float("inf"), float("inf"))

    candidates = [None]
    candidates.extend(
        (name, alternative)
        for name in original if name not in fixed
        for alternative in substitutions.get(name, ())
        if alternative not in original and alternative not in excluded
    )
    for swap in candidates:
        names, starting, bounds = [], [], []
        for name, amount in original.items():
            replacement = swap[1] if swap and swap[0] == name else name
            if replacement in excluded:
                continue
            names.append(replacement)
            starting.append(amount.grams)
            profile = master.get(replacement)
            low, high = profile.quantity_ratio_bounds if profile else (1, 1)
            if name in fixed:
                low, high = 1, 1
            bounds.append((low * amount.grams, high * amount.grams))
        for name, limit in additions.items():
            if name not in original and name not in names and name not in excluded and name not in fixed:
                names.append(name)
                starting.append(0.0)
                bounds.append((0.0, limit))
        if not bounds:
            continue
        lower, upper = np.asarray(bounds, dtype=float).T
        if (not np.isfinite(lower).all() or not np.isfinite(upper).all()
                or np.any(lower < 0) or np.any(lower > upper)):
            raise ValueError("재료 중량의 하한과 상한은 0 이상의 유한한 값이어야 하며, 하한은 상한보다 클 수 없습니다.")
        if sum(lower) > max_mass or sum(upper) < min_mass:
            continue
        initial = np.clip(starting, lower, upper)
        if initial.sum() < min_mass:
            room = upper - initial
            initial += room * ((min_mass - initial.sum()) / room.sum())
        elif initial.sum() > max_mass:
            room = initial - lower
            initial -= room * ((initial.sum() - max_mass) / room.sum())
        varied = lower < upper
        starting_values = np.asarray(starting)[varied]
        scale = np.where(starting_values > 0, starting_values, upper[varied])
        if not varied.any() and not min_mass <= sum(initial) <= max_mass:
            continue

        def draft_for(values):
            grams = initial.copy()
            grams[varied] = values
            amounts = []
            for name, quantity in zip(names, grams):
                if quantity <= 0 or (name not in original and quantity <= 1e-8):
                    continue
                prior = original.get(name)
                if prior and prior.grams == quantity:
                    amounts.append(prior)
                else:
                    amounts.append(IngredientAmount(name, format_grams(quantity), float(quantity), "조정 결과"))
            return replace(recipe, ingredients=tuple(amounts), steps=())

        def residual(values):
            draft = draft_for(values)
            taste = taste_vector(draft).normalized() if draft.ingredients else None
            errors = []
            for axis, goal in goals.items():
                ratio = taste.ratios[axis] if taste else None
                if ratio is None:
                    errors.append(10.0 + goal)
                    continue
                weight = 1.0 if axis in requested else 0.1
                if axis == Axis.SOUR:
                    weight *= 0.35
                errors.append(sqrt(weight) * (ratio - goal))
            adjustment = (values - starting_values) / scale
            return np.r_[errors, sqrt(0.005) * adjustment]

        def score(values):
            errors = residual(values)
            return float(errors @ errors)

        def constraints(values):
            nonlocal missing_sodium
            draft = draft_for(values)
            total = sum(item.grams for item in draft.ingredients)
            margins = [total - min_mass, max_mass - total]
            taste = taste_vector(draft).normalized() if draft.ingredients and (
                target.max_salinity_pct is not None or sodium_cap is not None
            ) else None
            if target.max_salinity_pct is not None:
                salinity = taste.salinity_pct if taste else None
                margins.append(target.max_salinity_pct - salinity if salinity is not None else -1e6)
            if sodium_cap is not None:
                sodium = taste.sodium_mg_per_100g if taste else None
                if sodium is None and all(margin >= -constraint_tolerance for margin in margins):
                    missing_sodium = True
                margins.append(sodium_cap - sodium if sodium is not None else -1e6)
            return np.asarray(margins)

        def feasible(values):
            return (np.isfinite(values).all()
                    and np.all(values >= lower[varied])
                    and np.all(values <= upper[varied])
                    and np.all(constraints(values) >= -constraint_tolerance))

        values = initial[varied]
        if sodium_cap is not None:
            constraints(values)
        if varied.any():
            solution = least_squares(residual, values, bounds=(lower[varied], upper[varied]))
            if solution.success and feasible(solution.x):
                values = solution.x
            else:
                constrained = minimize(
                    score, solution.x if sodium_cap is not None and solution.success else values,
                    method="SLSQP", bounds=list(zip(lower[varied], upper[varied])),
                    constraints={"type": "ineq", "fun": constraints}, options={"ftol": 1e-10},
                )
                if not constrained.success:
                    continue
                values = constrained.x
        if not feasible(values):
            continue
        draft = draft_for(values)
        taste = taste_vector(draft).normalized()
        if sodium_cap is not None and not meets_sodium_cap(taste.sodium_mg_per_100g, sodium_cap):
            continue
        missing = sum(taste.ratios[axis] is None for axis in goals)
        candidate_score = (missing, score(values) + (0.002 if swap else 0))
        if best is None or candidate_score < best_score:
            best = draft, swap, taste
            best_score = candidate_score

    if best is None:
        if sodium_cap is not None and missing_sodium:
            raise SodiumDataUnavailable("신뢰할 수 있는 나트륨 데이터가 부족해 목표를 확인할 수 없어요.")
        if sodium_cap is not None:
            raise NoFeasibleLowSodiumRecipe("나트륨 상한과 다른 제약을 모두 만족하는 조합을 찾지 못했어요.")
        raise NoFeasibleRecipe("총중량과 염도 제약을 충족하는 재료 조합이 없습니다.")
    adjusted, swap, taste = best
    unavailable = tuple(
        axis for axis in axes
        if (axis in requested and axis not in goals) or (axis in goals and taste.ratios[axis] is None)
    )
    unmet = tuple(
        axis for axis in Axis if axis in requested and (
            axis not in axes or (axis not in unavailable
            and (taste.ratios[axis] - goals[axis]) * (1 if target.changes[axis] < 0 else -1)
            > abs(goals[axis]) * 0.05
        ))
    )
    swaps = (swap,) if swap and any(item.name == swap[1] for item in adjusted.ingredients) else ()
    shares = {
        axis: {
            name: valid for name, share in by_ingredient.items()
            if (valid := finite_nonnegative(share, maximum=1)) is not None
        }
        for axis, by_ingredient in contributions(adjusted).items()
    }
    reasons = {
        old: "설정한 제약을 충족하는 후보 중 맛 자료의 누락, 목표 맛 오차, 재료 변경량을 함께 고려해 선택했어요."
        for old, _ in swaps
    }
    return RebalanceResult(adjusted.ingredients, swaps, shares, taste, unmet, unavailable, reasons or None)
