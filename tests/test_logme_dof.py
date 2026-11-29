from __future__ import annotations

import math
import sys

import numpy as np

from src.estimators import logme as lm


def reduced_evidence(F: np.ndarray, y: np.ndarray, a: float, b: float) -> float:
    n = F.shape[0]
    w, v = np.linalg.eigh(np.eye(n) - np.ones((n, n)) / n)
    Q = v[:, w > 0.5]
    Fr, yr = Q.T @ F, Q.T @ y
    N, D = Fr.shape
    A = a * np.eye(D) + b * Fr.T @ Fr
    m = b * np.linalg.solve(A, Fr.T @ yr)
    return (0.5 * D * math.log(a) + 0.5 * N * math.log(b) - 0.5 * np.linalg.slogdet(A)[1]
            - 0.5 * b * float(((yr - Fr @ m) ** 2).sum()) - 0.5 * a * float(m @ m)
            - 0.5 * N * math.log(2 * math.pi))


def data(seed: int, n: int = 40, d: int = 5) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    F = rng.normal(size=(n, d)) + 3.0
    return F, F @ rng.normal(size=d) + rng.normal(size=n) + 7.0


def test_centred_dof_is_the_exact_evidence_of_the_centred_data() -> None:
    F, y = data(0)
    for a, b in ((0.5, 2.0), (3.0, 0.7)):
        ev = lm._terms([lm._prepare(F, y, centred_dof=True)], a, b)[0]
        assert abs(ev - reduced_evidence(F, y, a, b)) < 1e-8
        old = lm._terms([lm._prepare(F, y)], a, b)[0]
        assert abs(old - ev - 0.5 * (math.log(b) - math.log(2 * math.pi))) < 1e-8


def test_per_group_sums_the_groups() -> None:
    (F1, y1), (F2, y2) = data(1, 30), data(2, 50)
    F, y = np.vstack([F1, F2]), np.concatenate([y1, y2])
    g = np.array([0] * 30 + [1] * 50)
    parts = [lm._prepare(F[g == k], y[g == k], centred_dof=True) for k in (0, 1)]
    want = reduced_evidence(F1, y1, 1.0, 1.5) + reduced_evidence(F2, y2, 1.0, 1.5)
    assert abs(lm._terms(parts, 1.0, 1.5)[0] - want) < 1e-8
    s_new, _ = lm.logme_per_group(F, y, g, min_group=20, centred_dof=True)
    s_old, _ = lm.logme_per_group(F, y, g, min_group=20)
    assert s_new != s_old and math.isfinite(s_new)


def main() -> None:
    tests = [test_centred_dof_is_the_exact_evidence_of_the_centred_data,
             test_per_group_sums_the_groups]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
