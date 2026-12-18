from __future__ import annotations

from itertools import pairwise

import numpy as np
from sklearn.svm import LinearSVC

WIDTHS = (1024, 2048)
SAMPLES = 64
TIME = 1.0
UNIT = 1e6
SEED = 0


def mlp_init(d: int, k: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    sizes = (d, *WIDTHS, k)
    return [(rng.standard_normal((o, i)) * np.sqrt(2.0 / i), np.zeros(o))
            for i, o in pairwise(sizes)]


def ntk_sum_outputs(X: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    acts, pre, a = [X], [], X
    for W, b in layers[:-1]:
        h = a @ W.T + b
        pre.append(h)
        a = np.maximum(h, 0.0)
        acts.append(a)
    delta = np.ones((X.shape[0], layers[-1][0].shape[0]))
    gram = np.zeros((X.shape[0], X.shape[0]))
    for i in range(len(layers) - 1, -1, -1):
        gram += (delta @ delta.T) * (acts[i] @ acts[i].T + 1.0)
        if i:
            delta = (delta @ layers[i][0]) * (pre[i - 1] > 0)
    return gram


def initial_probs(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = LinearSVC(dual=False, random_state=SEED).fit(X, y).decision_function(X)
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def class_coefficients(X: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    layers = mlp_init(X.shape[1], k, rng)
    coef = np.empty(k)
    for c in range(k):
        idx = np.flatnonzero(y == c)
        idx = np.sort(rng.choice(idx, size=min(SAMPLES, idx.size), replace=False))
        lam = np.linalg.eigvalsh(ntk_sum_outputs(X[idx], layers)).mean()
        coef[c] = np.exp(-lam * TIME / UNIT)
    return coef


def lead_parts(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    k = int(y.max()) + 1
    if k < 3:
        raise ValueError("LEAD here needs at least 3 classes (one-vs-rest decision columns)")
    probs = initial_probs(X, y)
    coef = class_coefficients(X, y, k)
    c = coef[y]
    p_true = (1.0 - c) + c * probs[np.arange(y.size), y]
    return float(np.mean(np.log(p_true))), coef


def lead(X: np.ndarray, y: np.ndarray) -> float:
    return lead_parts(X, y)[0]
