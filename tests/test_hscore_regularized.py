from __future__ import annotations

import sys

import numpy as np
from sklearn.covariance import ledoit_wolf_shrinkage

from src.estimators.hscore import hscore
from src.estimators.hscore_regularized import NAME, hscore_regularized


def test_hand_computed_eq2() -> None:
    rng = np.random.default_rng(11)
    y = rng.integers(0, 3, size=40)
    f = rng.normal(size=(40, 5)) + 0.7 * np.eye(3, 5)[y]
    n, d = f.shape
    xc = f - f.mean(axis=0)
    sigma = xc.T @ xc / n
    alpha = float(ledoit_wolf_shrinkage(xc, assume_centered=True))
    sigma_alpha = (1 - alpha) * sigma + alpha * (np.trace(sigma) / d) * np.eye(d)
    sigma_z = np.zeros((d, d))
    for c in np.unique(y):
        m = xc[y == c].mean(axis=0)
        sigma_z += np.mean(y == c) * np.outer(m, m)
    expected = float(np.trace(np.linalg.solve(sigma_alpha, (1 - alpha) * sigma_z)))
    got, info = hscore_regularized(f, y)
    print(f"  hand H_alpha {expected:.12f}, function {got:.12f}, alpha {alpha:.6f}")
    assert 0.0 < alpha < 1.0
    assert abs(info["shrinkage"] - alpha) < 1e-10
    assert abs(got - expected) < 1e-10 * max(1.0, abs(expected))


def test_identity_with_shrunk_hscore() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=500)
    f = rng.normal(size=(500, 30)) + 0.5 * y[:, None]
    old, old_info = hscore(f, y, shrink=True)
    new, new_info = hscore_regularized(f, y)
    print(f"  old {old:.12f}, new {new:.12f}, shrinkage {old_info['shrinkage']:.6f}")
    assert new_info == old_info
    assert new == (1.0 - old_info["shrinkage"]) * old
    assert NAME == "hscore_regularized"


def test_two_candidate_flip() -> None:
    rng = np.random.default_rng(0)
    n = 60
    y = np.repeat([0, 1], n // 2)
    many = rng.normal(size=(n, 200)) + 0.3 * y[:, None]
    few = rng.normal(size=(n, 2)) + 1.0 * y[:, None]
    old_many, info_many = hscore(many, y, shrink=True)
    old_few, info_few = hscore(few, y, shrink=True)
    new_many, _ = hscore_regularized(many, y)
    new_few, _ = hscore_regularized(few, y)
    print(f"  many features: shrinkage {info_many['shrinkage']:.4f}, old {old_many:.4f}, "
          f"new {new_many:.4f}")
    print(f"  few features:  shrinkage {info_few['shrinkage']:.4f}, old {old_few:.4f}, "
          f"new {new_few:.4f}")
    assert info_many["shrinkage"] > 0.9 and info_few["shrinkage"] < 0.3
    assert old_many > old_few, "old form should rank the many-feature candidate first"
    assert new_many < new_few, "published form should rank the few-feature candidate first"


def main() -> None:
    tests = [test_hand_computed_eq2, test_identity_with_shrunk_hscore, test_two_candidate_flip]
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
