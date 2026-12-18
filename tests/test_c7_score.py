from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from scripts import c7_score as c7
from scripts.c6_extract import STANDARD
from src.estimators.gbc import gbc_score, pca_reduction
from src.estimators.transrate import coding_rate, transrate


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def test_coding_rate_is_half_logdet():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(7, 3))
    ev = np.linalg.eigvalsh(np.eye(3) + Z.T @ Z / (7 * 1e-4))
    assert abs(coding_rate(Z) - 0.5 * float(np.sum(np.log(ev)))) < 1e-9


def test_transrate_is_rate_minus_mean_class_rate():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(12, 4))
    y = np.array([0, 1, 2] * 4)
    Zc = Z - Z.mean(axis=0)
    want = coding_rate(Zc) - sum(coding_rate(Zc[y == k]) for k in range(3)) / 3
    assert abs(transrate(Z, y) - want) < 1e-9
    shifted = Z.copy()
    shifted[y == 0] += 3.0
    Sc = shifted - shifted.mean(axis=0)
    assert abs(transrate(shifted, y) - (coding_rate(Sc) - sum(
        coding_rate(Sc[y == k]) for k in range(3)) / 3)) < 1e-9


def test_gbc_spherical_hand_computed():
    X = np.array([[0, 0], [2, 0], [4, 1], [4, 3]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    s0 = (1.0 + 1e-4) / 2
    s1 = (1e-4 + 1.0) / 2
    avg = (s0 + s1) / 2
    d = ((1 - 4) ** 2 + (0 - 2) ** 2) / avg / 8 + 0.5 * (
        math.log(avg) - 0.5 * math.log(s0) - 0.5 * math.log(s1))
    assert abs(gbc_score(X, y) - (-2 * math.exp(-d))) < 1e-5


def test_gbc_diagonal_hand_computed():
    X = np.array([[0, 0], [2, 0], [4, 1], [4, 3]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    v0, v1 = np.array([1.0, 1e-4]), np.array([1e-4, 1.0])
    avg = (v0 + v1) / 2
    d = float(np.sum((np.array([1, 0]) - np.array([4, 2])) ** 2 / avg) / 8 + 0.5 * (
        np.sum(np.log(avg)) - 0.5 * np.sum(np.log(v0)) - 0.5 * np.sum(np.log(v1))))
    assert abs(gbc_score(X, y, "diagonal") - (-2 * math.exp(-d))) < 1e-4


def test_pca_reduction_float32_64():
    Z = pca_reduction(np.random.default_rng(2).normal(size=(80, 100)))
    assert Z.shape == (80, 64) and Z.dtype == np.float32


def test_load_metrics_beats_a_shadowing_models_package():
    with tempfile.TemporaryDirectory() as d:
        shadow = Path(d) / "shadow" / "models"
        shadow.mkdir(parents=True)
        (shadow / "__init__.py").write_text("TAG = 'shadow'\n")
        for tag in ("A", "B"):
            r = Path(d) / tag
            (r / "models" / "group1").mkdir(parents=True)
            (r / "models" / "group1" / "__init__.py").write_text(f"TAG = '{tag}'\n")
            (r / "utils.py").write_text("import models.group1 as models\nTAG = models.TAG\n")
            (r / "metrics.py").write_text("from utils import TAG\n")
        sys.path.append(str(shadow.parent))
        try:
            a, b = c7.load_metrics(Path(d) / "A"), c7.load_metrics(Path(d) / "B")
        finally:
            sys.path.remove(str(shadow.parent))
        assert (a.TAG, b.TAG) == ("A", "B")
        assert not {"metrics", "utils", "models"} & set(sys.modules)


def test_check_labels_needs_0_to_k_minus_1():
    c7.check_labels(np.array([1, 0, 2]))
    assert "0 to K-1" in aborts(c7.check_labels, np.array([0, 2]))


def fixture(d: Path) -> tuple[Path, Path]:
    feats, rng = d / "feats", np.random.default_rng(3)
    (feats / "cifar100").mkdir(parents=True)
    labels = np.array([0, 1, 2] * 6)
    log = []
    for name in STANDARD:
        f = feats / "cifar100" / f"{name}.npz"
        np.savez(f, train_features=rng.normal(size=(18, 5)).astype(np.float32),
                 train_labels=labels)
        log.append(json.dumps({"target": "cifar100", "model": name,
                               "md5": hashlib.md5(f.read_bytes()).hexdigest()}))
    (feats / "extract_log.jsonl").write_text("\n".join(log) + "\n")
    splits = d / "splits.tsv"
    with splits.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["target", "split", "label"])
        w.writerows(["cifar100", "train", int(v)] for v in labels)
    return feats, splits


def args(d: Path, feats: Path, splits: Path, out: str) -> list[str]:
    return ["--features", str(feats), "--splits", str(splits), "--repos", str(d),
            "--out", str(d / out), "--zoo", "standard", "--targets", "cifar100", "--no-pin"]


def test_main_rows_errors_and_overwrite():
    with tempfile.TemporaryDirectory() as dd:
        d = Path(dd)
        feats, splits = fixture(d)

        def fake(repos, names):
            return {"sfda": lambda X, y, t: float(X.sum()),
                    "ped": lambda X, y, t: 1 / 0,
                    "transrate": lambda X, y, t: transrate(X.copy(), y),
                    "gbc": lambda X, y, t: float("nan"),
                    "lead": lambda X, y, t: 2.0}
        c7.main(args(d, feats, splits, "run1"), scorers_fn=fake)
        with (d / "run1.tsv").open() as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        assert len(rows) == 11 * 5
        st = {e: {r["status"].split(":")[0] for r in rows if r["estimator"] == e}
              for e in c7.ESTIMATORS}
        assert st == {"sfda": {"ok"}, "ped": {"error"}, "transrate": {"ok"},
                      "gbc": {"non-finite"}, "lead": {"ok"}}
        assert "exists" in aborts(c7.main, args(d, feats, splits, "run1"), scorers_fn=fake)
        assert "sfda: 11 of 11 scored" in (d / "run1_report.md").read_text()


def test_main_stops_when_an_estimator_changes_the_features():
    with tempfile.TemporaryDirectory() as dd:
        d = Path(dd)
        feats, splits = fixture(d)

        def bad(X, y, t):
            X[0, 0] = 99.0
            return 1.0
        msg = aborts(c7.main, args(d, feats, splits, "run2"),
                     scorers_fn=lambda r, n: dict.fromkeys(n, bad))
        assert "changed the shared feature array" in msg


def test_main_stops_on_tampered_features():
    with tempfile.TemporaryDirectory() as dd:
        d = Path(dd)
        feats, splits = fixture(d)
        np.savez(feats / "cifar100" / f"{STANDARD[0]}.npz",
                 train_features=np.zeros((18, 5), np.float32),
                 train_labels=np.array([0, 1, 2] * 6))
        assert "extract_log says" in aborts(c7.main, args(d, feats, splits, "run3"),
                                            scorers_fn=lambda r, n: {})


def test_ped_settings_are_the_driver_defaults():
    assert c7.PED_SETTINGS == {"exit_ratio": 0.5, "time_step": 0.1, "type": "SFDA",
                               "nsigma": 0.6, "constant": 1.0}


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
