from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("d6kt", REPO / "scripts/d6_readout_kt.py")
d6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d6)
fg = d6.load_module("frozen_gold_kt", "scripts/frozen_gold_kt.py")

from src.estimators.hscore import hscore  # noqa: E402
from src.eval.metrics import auc  # noqa: E402


def aborts(fn, *args, **kw) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an ABORT")


def synth(seed: int, n_learners: int = 40, per: int = 50, d: int = 6):
    rng = np.random.default_rng(seed)
    counts = rng.integers(per // 2, per, n_learners)
    lrn = np.repeat(np.arange(n_learners), counts)
    w = rng.normal(size=d)
    f = rng.normal(size=(lrn.size, d))
    y = (f @ w + np.sin(3 * f[:, 0]) + rng.normal(size=lrn.size) > 0).astype(np.int64)
    fte = rng.normal(size=(600, d))
    yte = (fte @ w + np.sin(3 * fte[:, 0]) + rng.normal(size=600) > 0).astype(np.int64)
    return counts, lrn, f.astype(np.float32), y, fte.astype(np.float32), yte


def test_positions_and_split():
    lrn = d6.positions_to_learners(np.array([2, 0, 3]), 5)
    assert lrn.tolist() == [0, 0, 2, 2, 2]
    assert "sum to 5" in aborts(d6.positions_to_learners, np.array([2, 0, 3]), 6)
    v = d6.val_learners(3000)
    assert v.size == 600 and len(set(v.tolist())) == 600 and v.tolist() == sorted(v.tolist())
    assert v.tolist() == sorted(np.random.default_rng(0).permutation(3000)[:600].tolist())
    assert d6.val_learners(7).size == 1 and np.array_equal(d6.val_learners(3000), v)


def test_choose_rules():
    assert d6.choose_lam({1e-6: 0.7, 1e-4: 0.8, 1e-2: 0.8, 1.0: 0.79}) == 1e-2
    assert d6.choose_lam({1e-6: 0.9, 1e-4: 0.8}) == 1e-6
    assert "nan" in aborts(d6.choose_lam, {1e-6: float("nan"), 1e-4: 0.8})
    curves = {0.0: [0.6, 0.8, 0.8], 1e-5: [0.7, 0.8, 0.75], 1e-4: [0.5, 0.79, 0.8]}
    assert d6.choose_mlp(curves) == (1e-4, 3)
    assert d6.choose_mlp({0.0: [0.6, 0.81, 0.81], 1e-5: [0.7, 0.8, 0.75]}) == (0.0, 2)
    assert d6.choose_mlp({0.0: [0.9, 0.8], 1e-3: [0.9, 0.9]}) == (1e-3, 1)
    assert "nan" in aborts(d6.choose_mlp, {0.0: [0.6, float("nan")]})


def test_fit_readouts():
    _, lrn, f, y, fte, yte = synth(3)
    is_val = np.isin(lrn, d6.val_learners(int(lrn.max()) + 1))
    assert 0 < is_val.sum() < is_val.size
    res = d6.fit_readouts(fg, f, y, is_val, fte, yte, seed=1)
    ref = {(r["readout"], r["lam"]): r for r in fg.readout_records(
        f, y, np.zeros_like(y), fte, yte, np.zeros_like(yte), 1)}
    assert res["r0"]["test_auc"] == ref[("frozen_linear", 1e-4)]["frozen_test_auc"]
    assert res["r0"]["train_auc"] == ref[("frozen_linear", 1e-4)]["train_auc"]

    za, zv = fg.standardize(f[~is_val], f[is_val])
    val = {}
    for lam in d6.LAMS:
        p, _ = fg.fit_logistic(za, y[~is_val], lam=lam)
        val[lam] = auc(y[is_val], fg.predict(p, zv))
    assert res["r1"]["val_auc"] == {f"{k:g}": v for k, v in val.items()}
    assert res["r1"]["lam"] == max(val, key=lambda k: (val[k], k))
    ztr, zte = fg.standardize(f, fte)
    p1, _ = fg.fit_logistic(ztr, y, lam=res["r1"]["lam"])
    assert res["r1"]["test_auc"] == auc(yte, fg.predict(p1, zte))

    r2 = res["r2"]
    assert sorted(r2["val_auc"]) == sorted(f"{w:g}" for w in d6.WDS)
    assert all(len(c) == d6.EPOCHS for c in r2["val_auc"].values())
    curves = {w: r2["val_auc"][f"{w:g}"] for w in d6.WDS}
    assert (r2["weight_decay"], r2["epochs"]) == d6.choose_mlp(curves)
    _, c0 = d6.train_mlp(za, y[~is_val], wd=0.0, epochs=d6.EPOCHS, seed=1, xva=zv, yva=y[is_val])
    assert c0 == curves[0.0]
    net, _ = d6.train_mlp(ztr, y, wd=r2["weight_decay"], epochs=r2["epochs"], seed=1)
    assert r2["test_auc"] == auc(yte, d6.mlp_prob(net, zte))
    again = d6.fit_readouts(fg, f, y, is_val, fte, yte, seed=1)
    assert again["r2"] == r2 and again["r1"] == res["r1"]
    other = d6.fit_readouts(fg, f, y, is_val, fte, yte, seed=2)
    assert other["r2"]["val_auc"] != r2["val_auc"]
    assert r2["test_auc"] > 0.6 and res["r1"]["test_auc"] > 0.6
    one = np.isin(lrn, [0])
    y1 = y.copy()
    y1[one] = 1
    assert "lacks a label class" in aborts(d6.fit_readouts, fg, f, y1, one, fte, yte, 1)


def test_main_with_fake_extractor():
    calls = []

    def make_extractor(a, fgm):
        assert fgm.TEST_SEED == 0

        def extract(c, seed):
            calls.append((Path(c).name, seed))
            counts, lrn, f, y, fte, yte = synth(seed * 10 + len(Path(c).name))
            return {"ftr": f, "ytr": y, "learner": lrn, "n_learners": counts.size, "fte": fte,
                    "yte": yte, "fingerprint": f"fp{seed}", "load": {"source": "x",
                                                                    "in_domain": False},
                    "n_test_learners": 600, "extract_s": 0.1}

        return extract

    real = d6.make_extractor
    d6.make_extractor = make_extractor
    try:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "d6_junyi.jsonl"
            cands = [f"/ck/edubert_{s}_pretrain_full_encoder.pt" for s in ("ednet", "junyi")]
            argv = ["--target_dir", "/data/junyi", "--candidates", *cands, "--seeds", "42", "1",
                    "--n_students", "3000", "--out", str(out), "--no-pin"]
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                assert d6.main(argv) == 0
            rows = [json.loads(ln) for ln in out.read_text().splitlines()]
            assert len(rows) == 4 and len(calls) == 4 and buf.getvalue().count("D6 target=") == 4
            r = rows[0]
            assert (r["target"], r["candidate"], r["seed"]) == (
                "junyi", "edubert_ednet_pretrain_full_encoder.pt", 42)
            assert r["gold_side"] is True and "score" not in r and "estimator" not in r
            assert set(r) == {"target", "candidate", "seed", "gold_side", "r0", "r1", "r2",
                              "details"}
            _, lrn, f, y, _, _ = synth(42 * 10 + len(Path(cands[0]).name))
            dt = r["details"]
            assert dt["hscore_on_train_features"] == float(hscore(f, y)[0])
            assert dt["n_val_learners"] == 40 // 5 and dt["n_train_positions"] == y.size
            assert dt["n_val_positions"] == int(np.isin(lrn, d6.val_learners(40)).sum())
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                d6.main(argv)
            assert len(calls) == 4 and buf.getvalue().count("skip (done)") == 4
            assert len(out.read_text().splitlines()) == 4
            assert "not scratch" in aborts(d6.main, [*argv[:2], "--candidates", "scratch",
                                                     *argv[4:]])
            assert "twice" in aborts(d6.main, [*argv[:2], "--candidates", cands[0], cands[0],
                                               *argv[5:]])
    finally:
        d6.make_extractor = real


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
