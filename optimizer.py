from dataclasses import replace
from math import isfinite, sqrt
from typing import Callable, Mapping

import numpy as np
from scipy.optimize import least_squares, minimize

from contracts import Axis, IngredientAmount, IngredientMaster, RebalanceResult
from contracts import RecipeDraft, TargetSpec, TasteVector


class NoFeasibleRecipe(ValueError):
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
    """Compare the original ingredient list and each single substitution."""
    original = {item.name: item for item in recipe.ingredients}
    if len(original) != len(recipe.ingredients) or not original:
        raise ValueError("Expected a nonempty recipe with unique ingredient names.")
    if any(not isfinite(item.grams) or item.grams <= 0 for item in original.values()):
        raise ValueError("Original ingredient quantities must be positive and finite.")
    if not 0 <= mass_tolerance < 1:
        raise ValueError("Mass tolerance must be in [0, 1).")
    if any(not isfinite(change) or change < -1 for change in target.changes.values()):
        raise ValueError("Target changes must be finite fractions of at least -1.")
    if target.max_salinity_pct is not None and (
        not isfinite(target.max_salinity_pct) or target.max_salinity_pct < 0
    ):
        raise ValueError("Salinity cap must be finite and nonnegative.")
    fixed, excluded = set(target.fixed_ingredients), set(target.excluded_ingredients)
    if fixed & excluded:
        raise NoFeasibleRecipe("An ingredient is both fixed and excluded.")
    baseline = taste_vector(recipe)
    axes = [Axis.SALTY, Axis.SWEET, Axis.UMAMI]
    if target.changes.get(Axis.SOUR):
        axes.append(Axis.SOUR)
    goals = {
        axis: baseline.ratios[axis] * (1 + target.changes.get(axis, 0))
        for axis in axes if baseline.ratios.get(axis) is not None
    }
    requested = {axis for axis, change in target.changes.items() if change}
    mass = sum(item.grams for item in original.values())
    min_mass, max_mass = mass * (1 - mass_tolerance), mass * (1 + mass_tolerance)
    best = None
    best_score = float("inf")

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
            raise ValueError("Ingredient bounds must be finite, nonnegative and ordered.")
        if sum(lower) > max_mass or sum(upper) < min_mass:
            continue
        initial = np.clip(starting, lower, upper)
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
                if quantity <= 1e-8 and name not in fixed:
                    continue
                prior = original.get(name)
                if prior and abs(prior.grams - quantity) <= 1e-9:
                    amounts.append(prior)
                else:
                    amounts.append(IngredientAmount(name, f"{quantity:.2f} g", float(quantity), "조정 결과"))
            return replace(recipe, ingredients=tuple(amounts), steps=())

        def residual(values):
            taste = taste_vector(draft_for(values))
            errors = []
            for axis, goal in goals.items():
                ratio = taste.ratios.get(axis)
                if ratio is None or not isfinite(ratio):
                    errors.append(10.0)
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
            draft = draft_for(values)
            total = sum(item.grams for item in draft.ingredients)
            margins = [total - min_mass, max_mass - total]
            if target.max_salinity_pct is not None:
                salinity = taste_vector(draft).salinity_pct
                margins.append(
                    target.max_salinity_pct - salinity
                    if salinity is not None and isfinite(salinity) else -1e6
                )
            return np.asarray(margins)

        values = initial[varied]
        if varied.any():
            solution = least_squares(residual, values, bounds=(lower[varied], upper[varied]))
            values = solution.x
            if np.any(constraints(values) < -1e-8):
                constrained = minimize(
                    score, values, method="SLSQP", bounds=list(zip(lower[varied], upper[varied])),
                    constraints={"type": "ineq", "fun": constraints}, options={"ftol": 1e-10},
                )
                values = constrained.x
        if np.any(constraints(values) < -1e-7):
            continue
        candidate_score = score(values) + (0.002 if swap else 0)
        if candidate_score < best_score:
            best = draft_for(values), swap
            best_score = candidate_score

    if best is None:
        raise NoFeasibleRecipe("No candidate met the mass and salinity constraints.")
    adjusted, swap = best
    taste = taste_vector(adjusted)
    unmet = tuple(
        axis for axis in Axis if axis in requested and (
            axis not in goals or taste.ratios.get(axis) is None
            or (taste.ratios[axis] - goals[axis]) * (1 if target.changes[axis] < 0 else -1)
            > abs(goals[axis]) * 0.05
        )
    )
    swaps = (swap,) if swap and any(item.name == swap[1] for item in adjusted.ingredients) else ()
    return RebalanceResult(adjusted.ingredients, swaps, contributions(adjusted), taste, unmet)
