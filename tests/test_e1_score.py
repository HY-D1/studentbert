from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from scripts import e1_score as e1
from scripts.c6_extract import STANDARD
from src.estimators.nleep import nleep
from src.estimators.parc import parc


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def fixture(d: Path, targets=("cifar100", "pets"), n=60, dim=12) -> tuple[Path, Path]:
    feats, rng = d / "feats", np.random.default_rng(5)
    labels = np.array([0, 1, 2] * (n // 3))
    log = []
    for t in targets:
        (feats / t).mkdir(parents=True)
        for name in STANDARD:
            f = feats / t / f"{name}.npz"
            X = rng.normal(size=(n, dim)) + labels[:, None] * rng.normal(size=dim)
            np.savez(f, train_features=X.astype(np.float32), train_labels=labels)
            log.append(json.dumps({"target": t, "model": name,
                                   "md5": hashlib.md5(f.read_bytes()).hexdigest()}))
    (feats / "extract_log.jsonl").write_text("\n".join(log) + "\n")
    splits = d / "splits.tsv"
    with splits.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["target", "split", "label"])
        for t in targets:
            w.writerows([t, "train", int(v)] for v in labels)
    return feats, splits


def args(d: Path, feats: Path, splits: Path, out: str, *extra: str) -> list[str]:
    return ["--features", str(feats), "--splits", str(splits), "--repos", str(d),
            "--out", str(d / out), "--no-pin", *extra]


def rows(p: Path) -> list[dict]:
    with p.open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def fake_repo(repos, names, info):
    real = e1.scorers(repos, tuple(n for n in names if "repo" not in n), info)
    real.update({"nleep_repo": lambda X, y, t: float(X[:, 0].mean()),
                 "parc_repo": lambda X, y, t: 1 / 0})
    return {n: real[n] for n in names}


def test_ratio_and_published_settings():
    assert (e1.ratio("cifar100"), e1.ratio("pets")) == (5, 1)
    X = np.random.default_rng(1).normal(size=(50, 9))
    assert e1.pub_dim(X) == PCA(n_components=0.8).fit(X).n_components_


def test_ours_variants_call_the_recorded_functions():
    with tempfile.TemporaryDirectory() as dd:
        d = Path(dd)
        feats, splits = fixture(d, targets=("pets",))
        e1.main(args(d, feats, splits, "r1", "--targets", "pets", "--models", "resnet50"),
                scorers_fn=fake_repo)
        got = {r["variant"]: r for r in rows(d / "r1.tsv")}
        assert set(got) == set(e1.VARIANTS)
        with np.load(feats / "pets" / "resnet50.npz") as z:
            X, y = z["train_features"], z["train_labels"]
        for k in e1.KT_KS:
            want, _ = nleep(X, y, k=k, dim=32, seed=42)
            assert float(got[f"nleep_ours_k{k}"]["score"]) == want
        want, meta = nleep(X, y, k=3, dim=e1.pub_dim(X), seed=42)
        assert float(got["nleep_ours_pub"]["score"]) == want
        assert json.loads(got["nleep_ours_pub"]["info"])["k"] == 3
        assert float(got["parc_ours"]["score"]) == parc(X, y, seed=42)[0]
        assert got["parc_repo"]["status"].startswith("error")
        assert got["nleep_repo"]["status"] == "ok"


def test_cifar100_published_k_is_five_per_class():
    with tempfile.TemporaryDirectory() as dd:
        d = Path(dd)
        feats, splits = fixture(d, targets=("cifar100",))
        e1.main(args(d, feats, splits, "r2", "--targets", "cifar100", "--models", "resnet34",
                     "--variants", "nleep_ours_pub"), scorers_fn=fake_repo)
        r = rows(d / "r2.tsv")
        assert len(r) == 1 and json.loads(r[0]["info"])["k"] == 15


def test_overwrite_tamper_and_mutation_stop():
    with tempfile.TemporaryDirectory() as dd:
        d = Path(dd)
        feats, splits = fixture(d, targets=("pets",))
        a = args(d, feats, splits, "r3", "--targets", "pets", "--variants", "parc_ours")
        e1.main(a, scorers_fn=fake_repo)
        assert len(rows(d / "r3.tsv")) == 11
        assert "exists" in aborts(e1.main, a, scorers_fn=fake_repo)

        def bad(repos, names, info):
            def f(X, y, t):
                X[0, 0] = 9.0
                return 1.0
            return dict.fromkeys(names, f)
        assert "changed the shared feature array" in aborts(
            e1.main, args(d, feats, splits, "r4", "--targets", "pets"), scorers_fn=bad)
        np.savez(feats / "pets" / "resnet34.npz", train_features=np.zeros((60, 12), np.float32),
                 train_labels=np.array([0, 1, 2] * 20))
        assert "extract_log says" in aborts(
            e1.main, args(d, feats, splits, "r5", "--targets", "pets"), scorers_fn=fake_repo)


def test_repo_nleep_is_seeded():
    calls = []

    class M:
        @staticmethod
        def NLEEP(X, y, component_ratio):
            calls.append((component_ratio, np.random.random()))
            return 0.0

        @staticmethod
        def PARC_Score(X, y, ratio):
            return float(ratio)
    loaded = []
    orig = e1.load_metrics
    e1.load_metrics = lambda p: loaded.append(p.name) or M
    try:
        info: dict = {}
        fns = e1.scorers(Path("."), ("nleep_repo", "parc_repo"), info)
        X, y = np.zeros((6, 2)), np.array([0, 1] * 3)
        fns["nleep_repo"](X, y, "pets")
        fns["nleep_repo"](X, y, "cifar100")
        assert fns["parc_repo"](X, y, "pets") == 2.0
        assert sum(1 for _ in loaded) == 2 and set(loaded) == {"SFDA", "PED"}
    finally:
        e1.load_metrics = orig
    np.random.seed(42)
    first = np.random.random()
    assert calls == [(1, first), (5, first)]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
