from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperB_e1_parta as pa
from src.estimators.parc import parc

FAKE_METHODS = """import numpy as np
import scipy.stats
import sklearn.decomposition
import sklearn.preprocessing
import constants
import datasets


class TransferabilityMethod:
    def __call__(self, features, probs, y, source_dataset, target_dataset, architecture,
                 cache_path_fn):
        self.features, self.probs, self.y = features, probs, y
        self.target_dataset = target_dataset
        return self.forward()


def feature_reduce(features, f=None):
    if f is None:
        return features
    if f > features.shape[0]:
        f = features.shape[0]
    return sklearn.decomposition.PCA(n_components=f, svd_solver='randomized', random_state=1919,
                                     iterated_power=1).fit_transform(features)


class LEEP(TransferabilityMethod):
    def __init__(self, n_dims=None, src='probs'):
        self.src = src

    def forward(self):
        theta = getattr(self, self.src)
        y = self.y
        n = theta.shape[0]
        n_y = constants.num_classes[self.target_dataset]
        joint = np.eye(n_y)[y, :].T @ theta
        cond = joint / theta.sum(axis=0)[None, :]
        return np.log((cond[y] * theta).sum(axis=-1)).sum() / n


class PARC(TransferabilityMethod):
    def __init__(self, n_dims=None, fmt=''):
        self.n_dims = n_dims

    def get_parc_correlation(self, feats1, labels2):
        feats1 = sklearn.preprocessing.StandardScaler().fit_transform(feats1)
        rdm1 = 1 - np.corrcoef(feats1)
        rdm2 = 1 - np.corrcoef(labels2)
        iu = np.triu_indices(rdm1.shape[0], 1)
        return scipy.stats.spearmanr(rdm1[iu], rdm2[iu])[0] * 100
"""


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def aborts(fn, *a) -> str:
    try:
        quiet(fn, *a)
    except SystemExit as e:
        return str(e)
    return ""


def reset() -> None:
    for name in ("methods", "constants", "datasets", "utils"):
        sys.modules.pop(name, None)


def fake_repo(root: Path) -> Path:
    ref = root / "parc"
    ref.mkdir()
    (ref / "methods.py").write_text(FAKE_METHODS)
    (ref / "constants.py").write_text("num_classes = {}\n")
    return ref


def load(root: Path):
    reset()
    ref = fake_repo(root)
    return ref, pa.load_reference(ref, False)


def nlp_fixture(root: Path, shift: float = 0.0, drop: bool = False, extra: bool = False,
                dup: bool = False) -> tuple[Path, Path]:
    feats = root / "features"
    (feats / "task").mkdir(parents=True)
    rng = np.random.default_rng(5)
    recs = []
    for name, seed in (("a", 3), ("b", 4)):
        y = rng.integers(0, 3, 120)
        z = {"cls": rng.normal(size=(120, 40)) + y[:, None], "mean": rng.normal(size=(120, 40)),
             "labels": y}
        np.savez(feats / "task" / f"{name}.npz", **z)
        (feats / "task" / f"{name}.json").write_text(json.dumps({"seed": seed}))
        for pooling in ("cls", "mean"):
            s, _ = parc(z[pooling], y, seed=seed)
            recs.append({"file": f"task/{name}.npz", "pooling": pooling, "score": s})
    recs[0]["score"] += shift
    if drop:
        recs.pop()
    if extra:
        recs.append({"file": "task/c.npz", "pooling": "cls", "score": 0.0})
    if dup:
        recs.append(dict(recs[1]))
    scores = root / "scores.jsonl"
    scores.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return feats, scores


def test_synthetic_spec() -> None:
    x, y = pa.synthetic(0)
    assert x.shape == (400, 64) and sorted(np.bincount(y)) == [200, 200]
    x7, y7 = pa.synthetic(7)
    assert np.unique(y7).size == 5 and set(np.bincount(y7)) == {80}
    xa, ya = pa.synthetic(23)
    xb, yb = pa.synthetic(23)
    assert np.array_equal(xa, xb) and np.array_equal(ya, yb)
    rng = np.random.default_rng(45)
    lab = rng.permutation(np.arange(400) % 3)
    means = rng.normal(0, 1, (3, 64)) * 1.25
    want = means[lab] + rng.normal(0, 1, (400, 64))
    x45, y45 = pa.synthetic(45)
    assert np.array_equal(y45, lab) and np.array_equal(x45, want)


def test_reference_pins_and_stub() -> None:
    with tempfile.TemporaryDirectory() as d:
        ref, (methods, constants, stubbed) = load(Path(d))
        assert "datasets" in stubbed and hasattr(methods, "PARC")
        assert constants.num_classes == {}
        reset()
        sys.path.remove(str(ref))
        assert "md5" in aborts(pa.load_reference, ref, True)
        reset()
        sys.modules["constants"] = object()
        assert "already imported" in aborts(pa.load_reference, ref, False)
        reset()


def test_parc_p1_exact_and_parts() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, (methods, _, _) = load(Path(d))
        rng = np.random.default_rng(1)
        y = rng.integers(0, 3, 700)
        f = rng.normal(size=(700, 48)) + 0.5 * y[:, None]
        pc = pa.parc_case(methods, f, y, 7)
        assert pc["n_probe"] == 500 and pc["pca_dim"] == 32
        assert abs(pc["parc_scaled"] - pc["after"]) <= 1e-12
        p2 = abs(pc["parc"] - pc["official"])
        assert p2 <= abs(pc["parc"] - pc["parc_scaled"]) + abs(pc["parc_scaled"] - pc["official"])
        assert p2 > 1e-6
        reset()


def test_leep_step_exact() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, (methods, constants, _) = load(Path(d))
        x, y = pa.synthetic(6)
        out = pa.nleep_case(methods, constants, x, y, 6, "s6")
        assert set(out) == set(pa.KS) and constants.num_classes["s6"] == 4
        for v in out.values():
            assert abs(v["step"] - v["ref_step"]) <= 1e-9
            assert abs(v["step"] - v["nleep"]) <= 1e-12
            assert v["reference"] <= 0.0
        reset()


def test_nlp_inputs() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, (methods, constants, _) = load(Path(d))
        for kw, msg in (({"shift": 1e-3}, "differs from the recorded"),
                        ({"drop": True}, "has no recorded score"),
                        ({"extra": True}, "have no feature file"),
                        ({"dup": True}, "twice")):
            with tempfile.TemporaryDirectory() as e:
                feats, scores = nlp_fixture(Path(e), **kw)
                assert msg in aborts(pa.run, methods, constants, ["nlp"], 0,
                                     (feats, scores, False)), kw
        with tempfile.TemporaryDirectory() as e:
            feats, scores = nlp_fixture(Path(e))
            rows, info = quiet(pa.run, methods, constants, ["nlp"], 0, (feats, scores, False))
            assert info["recorded_n"] == 4 and info["recorded_max"] <= 1e-6
            assert {r[2] for r in rows} == {"recorded", "P1", "P2", "P2_standardization",
                                            "P2_pca"}
            assert "md5" in aborts(pa.run, methods, constants, ["nlp"], 0, (feats, scores, True))
        reset()


def test_verdicts() -> None:
    def summ(p1=(5, 5), p2=(5, 5), p3=0.99, l1=(5, 5), l2=0.99) -> dict:
        s = {("P1", ""): (*p1, 0.0), ("P2", ""): (*p2, 0.0), ("P3", "parc"): p3}
        for k in pa.KS:
            s[("L1", k)] = (*l1, 0.0)
            s[("L2", k)] = l2
        return {"synthetic": s}

    ok = pa.verdicts(summ())
    assert "PARC passes Part A1." in ok and "NLEEP passes Part A1." in ok
    low = pa.verdicts(summ(p3=0.9499, l2=0.9499))
    assert "PARC does not pass Part A1." in low and "NLEEP does not pass Part A1." in low
    p2 = pa.verdicts(summ(p2=(0, 5)))
    assert any("two parts" in ln for ln in p2)
    p1 = pa.verdicts(summ(p1=(4, 5), p2=(0, 5)))
    assert any("difference after the PCA" in ln for ln in p1)
    assert not any("two parts" in ln for ln in p1)
    l1 = pa.verdicts(summ(l1=(4, 5)))
    assert any("differs from the PARC" in ln for ln in l1)


def test_main_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        reset()
        ref = fake_repo(root)
        feats, scores = nlp_fixture(root / "nlp")
        out = root / "out" / "r"
        args = ["--parc-repo", str(ref), "--nlp-features", str(feats), "--nlp-scores",
                str(scores), "--synthetic", "3", "--out", str(out), "--no-pin"]
        quiet(pa.main, args)
        md = Path(f"{out}.md").read_text()
        assert "| synthetic | 3 | 400 | 3 of 3 |" in md and "| nlp | 4 | 120 | 4 of 4 |" in md
        assert "Recomputed NLP parc equals the recorded score within 1e-6 on 4 records" in md
        assert chr(0x2014) not in md
        lines = Path(f"{out}.tsv").read_text().splitlines()
        assert lines[0].split("\t") == list(pa.COLS)
        assert len(lines) == 1 + 3 * (4 + 2 * len(pa.KS)) + 4 * 5
        reset()
        sys.path.remove(str(ref))
        assert "exists" in aborts(pa.main, args)
        assert "fixes 50" in aborts(pa.main, [*args[:-1], "--out", str(root / "o2")])
        reset()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
