from __future__ import annotations

import math
import random
from collections import defaultdict

BOOTS = 20000


def equal_tail(xs: list[float], alpha: float = 0.05) -> tuple[float, float]:
    xs = sorted(xs)
    if not xs:
        return float("nan"), float("nan")
    k = int((alpha / 2) * len(xs))
    return xs[k], xs[len(xs) - 1 - k]


def cluster_ci(recs: list[dict], key: str, metric, boots: int = BOOTS,
               seed: int = 0) -> tuple[float, float, int]:
    by = defaultdict(list)
    for r in recs:
        by[r["group"]].append(r)
    groups = sorted(by)
    rng = random.Random(seed)
    vals, dropped = [], 0
    for _ in range(boots):
        sample = [r for g in (rng.choice(groups) for _ in groups) for r in by[g]]
        v = metric(sample, key)
        if v == v:
            vals.append(v)
        else:
            dropped += 1
    lo, hi = equal_tail(vals)
    return lo, hi, dropped


def boot_ci(gaps: list[float], B: int, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(gaps)
    means = [sum(gaps[rng.randrange(n)] for _ in range(n)) / n for _ in range(B)]
    return equal_tail(means, alpha)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)
