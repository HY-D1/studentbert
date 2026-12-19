from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from src.estimators.parc import DIM, N_PROBE, probe_indices


def parc_scaled(features: np.ndarray, labels: np.ndarray, *, n_probe: int = N_PROBE,
                dim: int = DIM, seed: int = 0) -> tuple[float, dict]:
    F = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels)
    classes = np.unique(y)
    if classes.size < 2:
        raise ValueError("PARC needs at least two label classes")
    idx = probe_indices(y, n_probe, seed)
    X = F[idx] - F[idx].mean(axis=0)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    k = int(min(dim, int(np.sum(s > 1e-10 * s.max())))) if s.size and s.max() > 0 else 0
    if k == 0:
        raise ValueError("probe features have no variance; PARC undefined")
    Z = X @ vt[:k].T
    sd = Z.std(axis=0)
    Z = (Z - Z.mean(axis=0)) / np.where(sd == 0, 1.0, sd)
    if np.any(Z.std(axis=1) == 0):
        raise ValueError("a probe example has constant reduced features; PARC undefined")
    onehot = (y[idx][:, None] == classes[None, :]).astype(np.float64)
    iu = np.triu_indices(idx.size, k=1)
    df = (1.0 - np.corrcoef(Z))[iu]
    dy = (1.0 - np.corrcoef(onehot))[iu]
    score = float(np.corrcoef(rankdata(df), rankdata(dy))[0, 1])
    return score, {"n_probe": int(idx.size), "dim": k, "classes": int(classes.size),
                   "probe_positive_share": float(np.mean(y[idx] == classes[-1]))}
