from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

from src.estimators.parc import parc, probe_indices
from src.estimators.parc_scaled import parc_scaled


def uneven(n: int = 800, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, size=n)
    F = rng.normal(size=(n, 12)) * np.array([20.0] * 4 + [1.0] * 8)
    F[:, 6] += 1.5 * y
    return F, y


def reference(F: np.ndarray, y: np.ndarray, n_probe: int, dim: int, seed: int) -> float:
    idx = probe_indices(y, n_probe, seed)
    X = F[idx] - F[idx].mean(axis=0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    Z = StandardScaler().fit_transform(X @ vt[:dim].T)
    onehot = (y[idx][:, None] == np.unique(y)[None, :]).astype(np.float64)
    lt = np.tril_indices(idx.size, k=-1)
    return float(spearmanr((1 - np.corrcoef(Z))[lt], (1 - np.corrcoef(onehot))[lt])[0])


def test_matches_the_reference_recipe() -> None:
    F, y = uneven()
    for dim, seed in ((8, 0), (12, 3)):
        got, info = parc_scaled(F, y, n_probe=300, dim=dim, seed=seed)
        want = reference(F, y, 300, dim, seed)
        assert abs(got - want) < 1e-12, (dim, seed, got, want)
        assert info["dim"] == dim and info["n_probe"] == 300


def test_scaling_changes_the_score() -> None:
    F, y = uneven()
    raw, _ = parc(F, y, n_probe=300, dim=12, seed=0)
    scaled, _ = parc_scaled(F, y, n_probe=300, dim=12, seed=0)
    assert abs(raw - scaled) > 0.01, (raw, scaled)


def test_orientation_and_errors() -> None:
    F, y = uneven()
    good, _ = parc_scaled(F, y, n_probe=300, dim=12, seed=0)
    bad, _ = parc_scaled(np.random.default_rng(9).normal(size=F.shape), y, n_probe=300, dim=12)
    assert good > bad and abs(bad) < 0.05, (good, bad)
    for feats, labels in ((F, np.zeros(len(y))), (np.ones_like(F), y)):
        try:
            parc_scaled(feats, labels, n_probe=300, dim=12)
        except ValueError:
            pass
        else:
            raise AssertionError("degenerate input was not refused")


def main() -> None:
    tests = [test_matches_the_reference_recipe, test_scaling_changes_the_score,
             test_orientation_and_errors]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
