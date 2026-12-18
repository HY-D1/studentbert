from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal


def round_half_up(x: float | int | str | Decimal, places: int = 4) -> Decimal:
    d = x if isinstance(x, Decimal) else Decimal(repr(x) if isinstance(x, float) else str(x))
    return d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
