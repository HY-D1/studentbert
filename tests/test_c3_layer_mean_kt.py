from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("c3kt", REPO / "scripts/c3_layer_mean_kt.py")
c3kt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3kt)

from src.estimators.hscore import hscore  # noqa: E402
from src.estimators.logme import logme  # noqa: E402


def aborts(fn, *args, **kw) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an ABORT")


def fake_layers(ck: str, seed: int, n: int = 300, d: int = 8):
    rng = np.random.default_rng(abs(hash((Path(ck).name, seed))) % 2**32)
    y = rng.integers(0, 2, n)
    feats = [rng.normal(size=(n, d)) + 0.3 * k * y[:, None] for k in range(7)]
    return [f.astype(np.float32) for f in feats], y


def fake_dl(calls: list):
    state = {}

    def build_backbone(k, seed, d_model, n_layers, max_len):
        assert (d_model, n_layers, max_len) == (256, 6, 512)
        state["seed"] = seed
        return SimpleNamespace(to=lambda device: None)

    def load_candidate(bb, ck, target):
        state["ck"] = ck
        return {"source": Path(ck).name, "in_domain": False, "loaded": 3}

    def layer_features(bb, subset, sel, device):
        calls.append((state["ck"], state["seed"]))
        feats, y = fake_layers(state["ck"], state["seed"])
        return feats, y, np.zeros_like(y)

    return SimpleNamespace(build_backbone=build_backbone, target_num_skills=lambda d: 10,
                           load_candidate=load_candidate,
                           sample_target=lambda d, n, s, m: ([0] * 5, [0] * 5, f"fp{s}"),
                           n_positions=lambda sub: 300, cap_positions=lambda n, m, s: np.arange(n),
                           layer_features=layer_features)


def test_combine():
    rng = np.random.default_rng(0)
    feats = [rng.normal(size=(5, 3)) for _ in range(7)]
    sets = c3kt.combine(feats)
    assert np.array_equal(sets["last"], feats[6])
    assert np.allclose(sets["lmean"], sum(feats[1:]) / 6)
    assert np.allclose(sets["lmean0"], sum(feats) / 7)
    assert not np.allclose(sets["lmean"], sets["lmean0"])
    assert "expected L0 to L6" in aborts(c3kt.combine, feats[:6])


def test_names_and_done_pairs():
    assert len(c3kt.ALL_NAMES) == 9
    assert c3kt.est_name("hscore_shrunk", "lmean0") == "hscore_shrunk_kt_causal_lmean0"
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.jsonl"
        rows = [{"candidate": "a.pt", "seed": 42, "estimator": n} for n in c3kt.ALL_NAMES]
        rows += [{"candidate": "b.pt", "seed": 42, "estimator": c3kt.ALL_NAMES[0]}]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        assert c3kt.done_pairs(p) == {("a.pt", 42)}


def test_main_scores_and_skips():
    calls: list = []
    saved = c3kt.load_module
    c3kt.load_module = lambda name, rel: fake_dl(calls)
    try:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "c3.jsonl"
            cks = ["ck/edubert_junyi_pretrain_full_encoder.pt",
                   "ck/edubert_ednet_pretrain_full_encoder.pt"]
            argv = ["--target_dir", "proc/assist2017", "--candidates", *cks, "--seeds", "42", "1",
                    "--n_students", "3000", "--device", "cpu", "--out", str(out), "--no-pin"]
            with contextlib.redirect_stdout(io.StringIO()):
                c3kt.main(argv)
            recs = [json.loads(ln) for ln in out.read_text().splitlines()]
            assert len(recs) == 2 * 2 * 9 and len(calls) == 4
            r = next(x for x in recs if x["estimator"] == "hscore_kt_causal_lmean"
                     and x["seed"] == 1 and x["candidate"] == Path(cks[0]).name)
            feats, y = fake_layers(cks[0], 1)
            want = hscore(np.mean(np.stack([f.astype(np.float64) for f in feats[1:]]), axis=0),
                          y)[0]
            assert abs(r["score"] - want) < 1e-12 and r["target"] == "assist2017"
            assert r["metadata"]["feature"] == "lmean" and r["metadata"]["positions_used"] == 300
            r6 = next(x for x in recs if x["estimator"] == "logme_kt_causal_last"
                      and x["seed"] == 42 and x["candidate"] == Path(cks[1]).name)
            f6, y6 = fake_layers(cks[1], 42)
            assert abs(r6["score"] - logme(f6[6].astype(np.float64), y6)[0]) < 1e-12
            rs = next(x for x in recs if x["estimator"] == "hscore_shrunk_kt_causal_lmean0")
            assert rs["metadata"]["feature"] == "lmean0"
            before = out.read_text()
            with contextlib.redirect_stdout(io.StringIO()):
                c3kt.main(argv)
            assert out.read_text() == before and len(calls) == 4
            assert "not scratch" in aborts(c3kt.main, [*argv[:3], "scratch", *argv[4:]])
            assert "twice" in aborts(c3kt.main, [*argv[:3], cks[0], *argv[3:]])
    finally:
        c3kt.load_module = saved


TESTS = [test_combine, test_names_and_done_pairs, test_main_scores_and_skips]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
