from __future__ import annotations

import numpy as np


def coding_rate(Z: np.ndarray, eps: float = 1e-4) -> float:
    n, d = Z.shape
    (_, rate) = np.linalg.slogdet(np.eye(d) + 1 / (n * eps) * Z.transpose() @ Z)
    return 0.5 * rate


def transrate(Z: np.ndarray, y: np.ndarray, eps: float = 1e-4) -> float:
    Z = Z - np.mean(Z, axis=0, keepdims=True)
    RZ = coding_rate(Z, eps)
    RZY = 0.0
    K = int(y.max() + 1)
    for i in range(K):
        RZY += coding_rate(Z[(y == i).flatten()], eps)
    return RZ - RZY / K
