"""Optimize a single culinary substitution using the copied calculator and scorer."""
from __future__ import annotations

from itertools import product
from math import ceil, floor, isfinite
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize

import calc_loop as C
import toolft_v2_protocol as V2

# A replacement must exchange a real share of the pair: at least 10% (half of max_alpha for
# pairs capped below 20%), and more of the source than the official "changed" threshold.
# Without this, 0.1-0.5 g token swaps passed by riding the stronger SLSQP lattice search.
MIN_ALPHA = 0.10


def min_alpha(max_alpha: float) -> float:
    return min(MIN_ALPHA, 0.5 * max_alpha)


def material(source0: float, exchanged: float, pair_total: float, max_alpha: float) -> bool:
    return (exchanged >= min_alpha(max_alpha) * pair_total - 1e-9
            and C.is_changed(source0, source0 - exchanged))


# Minimum source cut as a share of the target grams added by the swap. NEXT_V3_1_FIXES.md wrote
# the rule as any "changed" cut (equivalent to 0.0). With 0.0 the optimizer settles on ~2% cuts,
# e.g. 우유 100 g -> 97.5 g + 무가당두유 30 g: 18 of the 27 regraded Exp 02 ADD_ONLY calls still
# passed while cutting the source by under 0.25x the added target (max 0.38). With 0.4 all 21 Hard
# cases that Exp 02 solved with a swap still pass, including the plan's accepted example
# (ood #618 진간장 35.4 -> 24.5 g + 저염간장 23.0 g, ratio 0.47); 5 non-Hard swaps stop passing.
MIN_SOURCE_CUT_SHARE = 0.4


def reduces_source(source0: float, left: float, exchanged: float = 0.0) -> bool:
    """v3.1 [ADD_ONLY] guard: a swap must cut the original ingredient itself by a changed amount.

    v3 only bounded the exchanged share, so a pair factor above 1 could keep the source at its
    original grams and merely add the target (e.g. 우유 100 g -> 우유 100 g + 무가당두유 20 g).
    """
    return (left < source0 - 1e-9 and C.is_changed(source0, left)
            and source0 - left >= MIN_SOURCE_CUT_SHARE * exchanged - 1e-9)


class ReplacementSolution(NamedTuple):
    items: list[dict]
    grade: dict
    replaced_grams: float
    alpha: float
    dilution: bool
    concentration: bool


def normalized_grams(items: list[dict]) -> dict[str, float]:
    return C.by_name([dict(item, name=C.clean(item["name"])) for item in items])


def replacement_grade(case: dict, items: list[dict], source: str, target: str, added: float) -> dict:
    original = [dict(item, name=C.clean(item["name"])) for item in case["items"]]
    final = [dict(item, name=C.clean(item["name"])) for item in items]
    grade = C.score(dict(case, items=original), final)
    count = grade["n_changed"]
    if added > 0:
        old, new = C.by_name(original), C.by_name(final)
        count -= sum(C.is_changed(old.get(n, 0.0), new.get(n, 0.0)) for n in (source, target))
        count += 1
    grade["n_changed_effective"] = count
    grade["pass"] = bool(grade["dir_ok"] and grade["err"] <= 0.05 and grade["other_max"] <= 0.05
                         and grade["n_new"] == 0 and count <= 3 and grade["mass"] <= 0.10)
    return grade


def safeguards(case: dict, call: dict, items: list[dict], replaced_grams: float = 0.0) -> tuple[bool, bool]:
    """Keep the v2 additive check and measure cuts on the combined substitution mass."""
    dilution = V2.is_dilution_trick(case, call, items)
    if not replaced_grams:
        return dilution, V2.is_concentration_trick(case, items)
    pair = call["replace"]
    source, target = C.clean(pair["from"]), C.clean(pair["to"])
    original = normalized_grams(case["items"])
    current = normalized_grams(items)
    restored = current.copy()
    restored[target] -= replaced_grams
    restored[source] = restored.get(source, 0.0) + replaced_grams
    original_case = dict(case, items=[{"name": n, "grams": g} for n, g in original.items()])
    restored_items = [{"name": n, "grams": g} for n, g in restored.items() if g > 0]
    concentration = V2.is_concentration_trick(original_case, restored_items)
    # A broth replacement may change concentration through the exchanged mass.
    # Check whether extra broth outside that exchange accounts for the requested drop.
    excess_broth = min(replaced_grams, max(0.0, restored[source] - original[source]))
    if not dilution and case["goal"] < 0 and excess_broth > 0.1 and V2.is_water_or_broth(target):
        trimmed = [dict(item, grams=item["grams"] - excess_broth) if C.clean(item["name"]) == target
                   else item for item in items]
        delta = C.change(C.vector(case["items"]), C.vector(trimmed))[case["taste"]]
        dilution = not (isfinite(delta) and delta <= -0.02)
    return dilution, concentration


def _rounding_options(amount: float, original: float, bounds: tuple[float, float], fine: bool) -> tuple[float, ...]:
    """Adjacent representable amounts, any valid exact unchanged amount, and in-range endpoints."""
    low, high = bounds
    options = {original} if low <= original <= high else set()
    unit = 0.1 if fine or amount < 5 else 0.5
    pos = amount / unit
    options.update(round(i * unit, 1) for i in range(floor(pos) - 1, ceil(pos) + 2))
    # Handle boundary solutions and the 0.1 g/0.5 g transition.
    for end in (low, high):
        if abs(amount - end) <= 2 * unit:
            end_unit = 0.1 if fine or end < 5 else 0.5
            options.add(round((ceil if end == low else floor)((end / end_unit) + (-1e-9 if end == low else 1e-9))
                              * end_unit, 1))
    return tuple(sorted((g for g in options if low - 1e-9 <= g <= high + 1e-9
                        and (g == original or fine or g < 5 or round(g * 2) == g * 2)),
                        key=lambda g: (abs(g - amount), g)))


def solve_replacement(case: dict, call: dict, max_alpha: float, *, main_ingredient: bool = False,
                      no_swap: bool = False) -> ReplacementSolution | None:
    """SLSQP over alpha, pair total, permitted adjust factors and optional additive mass.

    Check the discrete neighborhood with the unmodified taste vector and exact score gates.
    no_swap=True runs the same solver with alpha fixed at 0 (the source joins the adjusted set):
    if that passes, the replacement was not needed for this call.
    """
    taste, goal = case["taste"], float(case["goal"])
    display = {C.clean(item["name"]): item["name"] for item in case["items"]}
    original = normalized_grams(case["items"])
    source = C.clean(call["replace"]["from"])
    target = C.clean(call["replace"]["to"])
    display.setdefault(target, call["replace"]["to"])
    add = call["add"]
    adjustable = tuple(C.clean(name) for name in call["adjust"])
    if add:
        display.setdefault(add, add)
    source0 = original[source]
    before = C.vector(case["items"])
    total = before["mass"]
    if total <= 0 or source0 <= 0 or before[taste] <= 1e-9:
        return None
    is_seasoning = C.is_lever(source) and not main_ingredient
    pair_bounds = (0.0, 2.5) if is_seasoning else C.MAIN_RANGE
    adjust_bounds = [(0.0, 2.5) if C.is_lever(n) else C.MAIN_RANGE for n in adjustable]
    lowest = min_alpha(max_alpha)
    bounds = ([] if no_swap else [(lowest, max_alpha)]) + [pair_bounds, *adjust_bounds]
    if add:
        bounds.append((0.0, 0.10))
    names = [source, target, *adjustable, *([add] if add else [])]
    starting_g = [source0, 0.0, *(original[n] for n in adjustable), *([0.0] if add else [])]
    fixed = {n: g for n, g in original.items() if n not in names}
    if target in original:
        fixed[target] = original[target]
    variable_bounds = [(0.0, source0 * pair_bounds[1]), (0.0, max_alpha * source0 * pair_bounds[1])]
    variable_bounds += [(lo * original[n], hi * original[n]) for (lo, hi), n in zip(adjust_bounds, adjustable)]
    if add:
        variable_bounds.append((0.0, 0.10 * total))

    def amounts(x):
        if no_swap:
            x = [0.0, *x]
        alpha, factor = x[:2]
        grams = [(1 - alpha) * factor * source0, alpha * factor * source0]
        grams.extend(f * original[n] for n, f in zip(adjustable, x[2:]))
        if add:
            grams.append(x[-1] * total)
        return grams

    def items_for(grams):
        values = dict(fixed)
        for n, g in zip(names, grams):
            values[n] = values.get(n, 0.0) + float(g)
        ordered = dict.fromkeys((*original, target, *([add] if add else [])))
        return [{"name": display[n], "grams": values[n]} for n in ordered if values.get(n, 0.0) > 0]

    others = [t for t in C.TASTES if t != taste and before[t] >= C.BASE_MIN[t]]
    absent = [t for t in C.TASTES if t != taste and before[t] < C.BASE_MIN[t]]
    target_low = max(goal - 0.05, 0.02) if goal > 0 else goal - 0.05
    target_high = min(goal + 0.05, -0.02) if goal < 0 else goal + 0.05

    def constraints(x):
        after = C.vector(items_for(amounts(x)))
        delta = C.change(before, after)
        mass = after["mass"] / total - 1
        margins = [delta[taste] - target_low, target_high - delta[taste], 0.1 - mass, 0.1 + mass]
        if not no_swap:
            exchanged = x[0] * x[1] * source0
            left = (1 - x[0]) * x[1] * source0
            floor_g = max(0.1, 0.02 * source0)
            margins.append((exchanged - floor_g) / max(source0, 1e-9))
            # v3.1 [ADD_ONLY]: the source itself must also go down, not only the exchanged share.
            margins.append((source0 - left - max(floor_g, MIN_SOURCE_CUT_SHARE * exchanged))
                           / max(source0, 1e-9))
        for t in others:
            margins.extend((0.05 - delta[t], 0.05 + delta[t]))
        margins.extend(1 - after[t] / C.BASE_MIN[t] - 1e-8 for t in absent)
        return np.array(margins)

    def objective(x):
        distances = (np.asarray(amounts(x)) - starting_g) / total
        return float(np.hypot(distances, 1e-6).sum())

    x0 = ([] if no_swap else [max(lowest, min(0.5, max_alpha * 0.6))]) + [
        1.0, *([1.0] * len(adjustable)), *([0.0] if add else [])]
    try:
        optimum = minimize(objective, x0, method="SLSQP", bounds=bounds,
                           constraints=[{"type": "ineq", "fun": constraints}],
                           options={"maxiter": 28, "ftol": 2e-7}).x
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        # SciPy's SLSQP can step marginally outside the bounds and then refuse to take a
        # finite-difference gradient there. The lattice search below still runs from x0.
        optimum = np.asarray(x0, dtype=float)
    center = amounts(optimum if np.all(np.isfinite(optimum)) else x0)
    fine_pair = is_seasoning and source0 <= 5
    fine_adjust = [C.is_lever(n) and original[n] <= 5 for n in adjustable]
    fine = [fine_pair, fine_pair or (C.is_lever(target) and center[1] <= 5),
            *fine_adjust, *([True] if add else [])]
    options = [_rounding_options(g, start, span, small)
               for g, start, span, small in zip(center, starting_g, variable_bounds, fine)]
    if no_swap:
        options[1] = (0.0,)
    if any(not option for option in options):
        return None

    candidates = []
    for grams in product(*options):
        left, exchanged = grams[:2]
        pair_total = left + exchanged
        if not pair_bounds[0] * source0 - 1e-9 <= pair_total <= pair_bounds[1] * source0 + 1e-9:
            continue
        if no_swap:
            if exchanged:
                continue
        elif (pair_total > 0 and exchanged > max_alpha * pair_total + 1e-9
              or not material(source0, exchanged, pair_total, max_alpha)
              or not reduces_source(source0, left, exchanged)):
            continue
        candidates.append(grams)
    if not candidates:
        return None
    # Evaluate the nearest lattice points first. A sparse-grid cap controls runtime
    # when a call proposes several variables that the continuous solution barely moves.
    candidates.sort(key=lambda g: sum(abs(a - b) for a, b in zip(g, center)) / total)
    best = None
    best_rank = (2, float("inf"), float("inf"))
    for grams in candidates[:192]:
        items = items_for(grams)
        grade = replacement_grade(case, items, source, target, grams[1])
        effective = dict(grade, n_changed=grade["n_changed_effective"])
        error = V2.excess(effective)
        rank = (1, error, grade["shape"])
        if grade["pass"]:
            dilution, concentration = safeguards(case, call, items, grams[1])
            rank = (0, float(dilution or concentration), grade["shape"])
        else:
            dilution = concentration = False
        if rank < best_rank:
            alpha = grams[1] / (grams[0] + grams[1]) if sum(grams[:2]) else 0.0
            best = ReplacementSolution(items, grade, grams[1], alpha, dilution, concentration)
            best_rank = rank
    if best is not None and not best.grade["pass"]:
        dilution, concentration = safeguards(case, call, best.items, best.replaced_grams)
        return best._replace(dilution=dilution, concentration=concentration)
    return best
