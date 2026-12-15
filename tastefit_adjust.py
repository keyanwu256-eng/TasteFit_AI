"""실제 자료를 쓰는 Gradio 조절 경로. 한 가지 맛은 ToolFT v3.1의 탐색을 그대로 사용한다.

복합 요청은 같은 성분표, 맛 벡터, 중량 단위와 검사를 모든 목표에 동시에 적용한다.
계산 중에는 프로토콜의 성분표가 다른 요청의 것으로 바뀌지 않도록 한다.
"""
from copy import copy
from itertools import product
from math import isfinite

import numpy as np
from scipy.optimize import least_squares

import tastefit_toolft as T
from optimizer import NoFeasibleRecipe, SodiumDataUnavailable
from sodium import meets_sodium_cap
from tastefit_toolft import C, P


def result_bridge(bridge, original, swaps):
    """새로 들어온 대체재만 채점에 쓴 카탈로그로 읽는다. 공용 번들은 수정하지 않는다."""
    if not swaps:
        return bridge
    names = {C.clean(i.name) for i in original.ingredients}
    local = copy(bridge)
    local.per100 = bridge.per100.copy()
    for _, new in swaps:
        if C.clean(new) not in names:
            component = P.catalog()["ingredients"][C.clean(new)]["component"]
            local.per100[new] = dict(zip(T.KEYS, component[:6], strict=True))
    return local


def _goals(target, before):
    changes = {a.value: v for a, v in target.changes.items() if v}
    if any(t not in C.TASTES or before[t] <= 1e-9 or not isfinite(x) for t, x in changes.items()):
        raise NoFeasibleRecipe("기준값이 없거나 계산할 수 없는 맛이 있어요.")
    limits = [target.max_sodium_mg_per_100g]
    if target.max_salinity_pct is not None:
        limits.append(target.max_salinity_pct * 1000 / 2.54)
    cap = min((x for x in limits if x is not None), default=None)
    if cap is not None:
        if not isfinite(cap) or cap < 0:
            raise SodiumDataUnavailable("나트륨 상한을 확인할 수 없어요.")
        if before["salty"] > 0:
            limit = cap / before["salty"] - 1
            if "salty" in changes and (changes["salty"] - 0.05 > limit or changes["salty"] > 0 >= limit):
                raise NoFeasibleRecipe("짠맛 목표와 나트륨 상한을 동시에 지킬 수 없어요.")
            if limit < 0 and "salty" not in changes:
                changes["salty"] = limit
    return changes, cap


def _passes(case, before, items, goals, cap, add):
    """채점은 반올림한 최종 재료로 한다. 다른 요청 맛은 각각 목표 오차를 검사한다."""
    after = C.vector(items)
    if cap is not None and not meets_sodium_cap(after["salty"], cap):
        return False
    delta = C.change(before, after)
    for taste in C.TASTES:
        if taste in goals:
            check = C.checks(before, after, case["items"], items, taste, goals[taste])
            if not check["dir_ok"] or check["err"] > .05:
                return False
            req = dict(case, taste=taste, goal=goals[taste])
            dilution, concentration = P.M.safeguards(req, {"add": add}, items)
            if concentration:
                return False
            if dilution:
                # 다른 목표 맛을 높이는 첨가재도, 그것을 뺐을 때 요청한 감소가 남아야 한다.
                if not any(C.ADDITIVES[t] == add and g > 0 for t, g in goals.items()):
                    return False
                rest = [item for item in items if item["name"] != add]
                if not C.change(before, C.vector(rest))[taste] <= -.02:
                    return False
        elif before[taste] >= C.BASE_MIN[taste]:
            if not isfinite(delta[taste]) or abs(delta[taste]) > .05:
                return False
        elif after[taste] >= C.BASE_MIN[taste]:
            return False
    counts = C.checks(before, after, case["items"], items, case["taste"], case["goal"])
    return counts["n_changed"] <= 3 and counts["mass"] <= .10


def _joint(case, before, goals, cap, fixed, excluded):
    """D3처럼 양념부터 주재료까지 열고, 선택한 재료를 다시 풀어 계량 단위 이웃을 검사한다."""
    original = C.by_name(case["items"])
    keep = {name: g for name, g in original.items() if name not in excluded}
    total = before["mass"]
    slots = 3 - len(original.keys() - keep.keys())
    if slots < 0 or not keep:
        return None
    unchanged = [{"name": n, "grams": g} for n, g in keep.items()]
    if _passes(case, before, unchanged, goals, cap, None):
        return unchanged
    varying = [n for n in keep if n not in fixed and C.comp(n)[-1] and not P.V2.is_water_or_broth(n)]
    levers = [n for n in varying if C.is_lever(n) and C.clean(n) not in P.MAIN_CAP]
    additions = [n for n in C.ADDITIVES.values() if n not in original and n not in fixed | excluded]
    preferred = [C.ADDITIVES[t] for t, g in goals.items() if g > 0]
    additions.sort(key=lambda n: n not in preferred)
    limits = {n: (0., 2.5 * g) if n in levers else tuple(b * g for b in C.MAIN_RANGE) for n, g in keep.items()}
    limits.update({a: (0., .1 * total) for a in additions})

    def make(names, weights):
        amounts = keep | dict(zip(names, weights))
        return [{"name": n, "grams": float(g)} for n, g in amounts.items() if g > 0]

    def fit(names):
        start = np.array([keep.get(n, 0.) for n in names])
        scale = np.where(start > 0, start, total / 100)

        def residual(weights):
            after = C.vector(make(names, weights))
            delta = C.change(before, after)
            errors = []
            for t in C.TASTES:
                if t in goals:
                    errors.append(delta[t] - goals[t])
                elif before[t] >= C.BASE_MIN[t]:
                    errors.append(.5 * delta[t])
                else:
                    errors.append(max(0., after[t] / C.BASE_MIN[t] - 1))
            if cap is not None:
                errors.append(10 * max(0., after["salty"] - cap) / max(1., before["salty"]))
            errors.append(max(0., abs(after["mass"] / total - 1) - .1))
            return np.r_[errors, .02 * (weights - start) / scale]

        bounds = np.array([limits[n] for n in names]).T
        return least_squares(residual, start, bounds=bounds, x_scale=scale, max_nfev=35).x

    def impact(pair):
        name, grams = pair
        single = C.vector(make([name], [grams]))
        return sum(abs(single[t] - before[t]) / max(before[t], C.BASE_MIN[t]) for t in C.TASTES)

    best = None
    for pool in (levers, varying):
        for add in [None, *additions]:
            names = pool + ([add] if add else [])
            if not names or not slots:
                continue
            if len(names) > slots:
                # 1차 연속해가 각 맛에 기여하는 정도로 재료를 고른다. 2차는 최대 세 개만 조정한다.
                fit_all = fit(names)
                names = [n for n, _ in sorted(zip(names, fit_all), key=impact, reverse=True)[:slots]]
            amounts = fit(names)
            choices = [P.M._rounding_options(g, keep.get(n, 0.), limits[n],
                                             C.is_lever(n) and min(keep.get(n, g), g) <= 5)
                       for n, g in zip(names, amounts)]
            for values in product(*choices):
                items = make(names, values)
                if not _passes(case, before, items, goals, cap, add):
                    continue
                change = C.change(before, C.vector(items))
                error = sum((change[t] - g) ** 2 for t, g in goals.items())
                movement = sum(abs(g - keep.get(n, 0.)) for n, g in zip(names, values))
                score = (error, movement)
                if best is None or score < best[0]:
                    best = (score, items)
            if best and best[0][0] <= .0001:
                return best[1]
        if best or levers == varying:
            break
    return best[1] if best else None


def adjust(bridge, original, target):
    """실제 레시피 조절. 실패하면 이전 계산기로 우회하지 않는다."""
    amounts = [(i.name, i.grams) for i in original.ingredients]
    before = bridge.values(amounts)
    goals, cap = _goals(target, before)
    fixed, excluded = set(target.fixed_ingredients), set(target.excluded_ingredients)
    if fixed & excluded:
        raise NoFeasibleRecipe("고정할 재료와 뺄 재료가 겹쳐요.")
    taste = next(iter(goals), "salty")
    case = T.build_case(bridge.per100, original.recipe_id, original.name, amounts, taste, goals.get(taste, 0.), "")
    if len(goals) == 1 and not fixed and not excluded and cap is None:
        search = T.search_first(case)
        if search["found"]:
            return search["found"]
        if search["timed_out"]:
            raise NoFeasibleRecipe("제한 시간 안에 모든 조건을 지키는 조합을 찾지 못했어요.")
    else:
        with T.LOCK:
            P.activate(case)
            items = _joint(case, before, goals, cap, fixed, excluded)
        if items:
            return {"items": items, "call": None}
    raise NoFeasibleRecipe("목표 변화와 다른 맛, 중량 조건을 함께 지키는 조합을 찾지 못했어요.")
