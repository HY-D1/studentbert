from __future__ import annotations

import math
import sys
from itertools import pairwise

import numpy as np
import torch

from scripts import c7_score as c7
from src.estimators import lead as L


def small_layers(rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    sizes = (5, 7, 6, 4)
    return [(rng.normal(size=(o, i)), rng.normal(size=o)) for i, o in pairwise(sizes)]


def test_ntk_matches_autograd():
    rng = np.random.default_rng(0)
    layers = small_layers(rng)
    X = rng.normal(size=(9, 5))
    params = [torch.tensor(p, requires_grad=True) for wb in layers for p in wb]
    grads = []
    for x in torch.tensor(X):
        a = x
        for j in range(0, len(params) - 2, 2):
            a = torch.relu(params[j] @ a + params[j + 1])
        out = (params[-2] @ a + params[-1]).sum()
        g = torch.autograd.grad(out, params)
        grads.append(torch.cat([t.reshape(-1) for t in g]).numpy())
    G = np.stack(grads)
    assert np.allclose(L.ntk_sum_outputs(X, layers), G @ G.T, rtol=1e-10, atol=1e-10)


def test_mlp_init_shapes_he_std_zero_bias():
    layers = L.mlp_init(300, 10, np.random.default_rng(1))
    assert [W.shape for W, _ in layers] == [(1024, 300), (2048, 1024), (10, 2048)]
    assert all(not b.any() for _, b in layers)
    for W, _ in layers:
        assert abs(W.std() / math.sqrt(2.0 / W.shape[1]) - 1) < 0.03


def test_initial_probs_rows_are_softmax_of_svm():
    rng = np.random.default_rng(2)
    y = np.repeat(np.arange(4), 30)
    X = rng.normal(size=(120, 6)) + y[:, None]
    P = L.initial_probs(X, y)
    assert P.shape == (120, 4) and np.allclose(P.sum(axis=1), 1)
    z = L.LinearSVC(dual=False, random_state=0).fit(X, y).decision_function(X)
    assert np.array_equal(P.argmax(axis=1), z.argmax(axis=1))


def test_class_coefficients_cap_samples_and_use_mean_eigenvalue():
    rng = np.random.default_rng(3)
    y = np.repeat(np.arange(3), [100, 64, 10])
    X = rng.normal(size=(y.size, 6))
    seen = []
    orig = L.ntk_sum_outputs

    def spy(Xc, layers):
        seen.append(Xc.shape[0])
        return orig(Xc, layers)
    L.ntk_sum_outputs = spy
    try:
        coef = L.class_coefficients(X, y, 3)
    finally:
        L.ntk_sum_outputs = orig
    assert seen == [64, 64, 10]
    assert np.all((coef > 0) & (coef <= 1))
    assert np.array_equal(coef, L.class_coefficients(X, y, 3))
    gen = np.random.default_rng(L.SEED)
    layers = L.mlp_init(6, 3, gen)
    idx = np.sort(gen.choice(np.flatnonzero(y == 0), size=64, replace=False))
    K = L.ntk_sum_outputs(X[idx], layers)
    assert abs(coef[0] - math.exp(-np.trace(K) / 64 / 1e6)) < 1e-12


def test_lead_score_is_minus_cross_entropy_of_interpolation():
    y = np.array([0, 1, 2, 2])
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6], [0.7, 0.2, 0.1]])
    coef = np.array([0.5, 1.0, 0.25])
    orig = L.initial_probs, L.class_coefficients
    L.initial_probs = lambda X, yy: probs
    L.class_coefficients = lambda X, yy, k: coef
    try:
        s, c = L.lead_parts(np.zeros((4, 2)), y)
    finally:
        L.initial_probs, L.class_coefficients = orig
    want = (math.log(0.5 + 0.25) + math.log(0.6) + math.log(0.75 + 0.15)
            + math.log(0.75 + 0.025)) / 4
    assert abs(s - want) < 1e-12 and np.array_equal(c, coef)


def test_lead_needs_three_classes():
    try:
        L.lead(np.zeros((4, 2)), np.array([0, 1, 0, 1]))
    except ValueError:
        return
    raise AssertionError("no error")


def test_scorer_registers_lead():
    assert c7.ESTIMATORS[-1] == "lead"
    fn = c7.scorers(None, ("lead",))["lead"]
    rng = np.random.default_rng(4)
    y = np.repeat(np.arange(3), 20)
    X = rng.normal(size=(60, 5)) + y[:, None]
    X0 = X.copy()
    assert abs(fn(X, y, "eurosat") - L.lead(X0, y)) < 1e-12 and np.array_equal(X, X0)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
