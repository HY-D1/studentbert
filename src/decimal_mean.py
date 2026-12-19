from __future__ import annotations

from collections.abc import Iterable
from decimal import ROUND_HALF_UP, Decimal


def decimal_mean(values: Iterable[str | int | Decimal], places: int) -> Decimal:
    vals = list(values)
    if not vals:
        raise ValueError("decimal_mean of no values")
    if any(isinstance(v, float) for v in vals):
        raise TypeError("pass the values as their recorded strings, not floats")
    mean = sum(Decimal(v) for v in vals) / len(vals)
    return mean.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
