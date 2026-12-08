"""동일한 기준 중량으로 기록한 나트륨 수치를 비교합니다."""

from contracts import finite_nonnegative


def sodium_cap_for_reduction(before, reduction_pct) -> float | None:
    before = finite_nonnegative(before)
    percent = finite_nonnegative(reduction_pct, maximum=100)
    if before is None or percent is None:
        return None
    return before * (1 - percent / 100)


def meets_sodium_cap(value, cap) -> bool:
    value = finite_nonnegative(value)
    # 상한이 0이면 양의 나트륨 수치를 허용하지 않습니다.
    return value is not None and value <= cap + (1e-8 if cap else 0)


def sodium_comparison(before, after, target_reduction_pct=None) -> tuple:
    before, after = finite_nonnegative(before), finite_nonnegative(after)
    target = finite_nonnegative(target_reduction_pct, maximum=100)
    if before is None or after is None:
        return before, after, None, None, None
    reduction = before - after
    reduction_pct = 100 * (reduction / before) if before > 0 else None
    if reduction_pct is not None and not float("-inf") < reduction_pct < float("inf"):
        reduction_pct = None
    achieved = None if target is None or reduction_pct is None else reduction_pct + 1e-9 >= target
    return before, after, reduction, reduction_pct, achieved
