from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperE_leakage_check as pl

REPO = Path(__file__).resolve().parents[1]


def make_dir(d: Path, totals: list[int], splits: dict, labels: dict | None = None,
             build: bool = False) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    ids = np.arange(100, 100 + len(totals), dtype=np.int64)
    off = np.concatenate([[0], np.cumsum(totals)]).astype(np.int64)
    np.savez(d / "sequences.npz", student_ids=ids, offsets=off)
    (d / "splits.json").write_text(json.dumps({k: [int(ids[i]) for i in v] for k, v in splits.items()}))
    if build:
        subprocess.run([sys.executable, str(REPO / "scripts" / "build_dropout_labels_npz.py"),
                        "--processed_dir", str(d), "--min_interactions", "5"],
                       check=True, capture_output=True)
    else:
        (d / "dropout_labels.json").write_text(json.dumps(labels))
    return d


def even_splits(n: int) -> dict:
    return {"train": list(range(0, n, 3)), "val": list(range(1, n, 3)), "test": list(range(2, n, 3))}


def test_length_counts_use_strictly_below_k() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = make_dir(Path(tmp) / "a", [10, 19, 20, 50, 12, 30],
                     {"train": [0, 1], "val": [2, 3], "test": [4, 5]},
                     {str(100 + i): lab for i, lab in enumerate([1, 1, 1, 0, 1, 0])})
        c = pl.length_counts(pl.load_dataset(d), 20)
    assert c["train"] == {"learners": 2, "below_k": 2, "below_k_label1": 2}, c
    assert c["val"]["below_k"] == 0, "total equal to K is a full window"
    assert c["test"] == {"learners": 2, "below_k": 1, "below_k_label1": 1}, c
    assert not pl.length_clean(c)
    assert pl.length_clean({s: {"below_k": 0} for s in pl.SPLITS})


def test_label_coverage_flags_missing_meta_and_unlabeled() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = make_dir(Path(tmp) / "a", [10, 11, 12], even_splits(3), {"100": 1, "101": 0, "999": 1})
        cov = pl.label_coverage(pl.load_dataset(d))
    assert cov == {"has_meta": False, "unlabeled": 1, "labels_not_in_npz": 1}, cov


def test_split_integrity_detects_overlap_and_missing_learners() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        good = make_dir(Path(tmp) / "g", [10] * 6, even_splits(6), {})
        bad = make_dir(Path(tmp) / "b", [10] * 6, {"train": [0, 1, 2], "val": [2, 3], "test": [4]}, {})
        g, b = pl.split_integrity(pl.load_dataset(good)), pl.split_integrity(pl.load_dataset(bad))
    assert g["ids_unique"] and g["disjoint"] and g["union_equals_npz"], g
    assert not b["disjoint"] and b["overlaps"]["train&val"] == 1, b
    assert not b["union_equals_npz"], "learner 5 is in no split"


def test_provenance_rule_needs_older_splits_and_the_same_folder() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "processed" / "x").mkdir(parents=True)
        (root / "code").mkdir()
        ds = root / "processed" / "x"
        assert pl.provenance_consistent(1.0, 2.0, "../processed/x", root / "code", ds)
        assert not pl.provenance_consistent(3.0, 2.0, "../processed/x", root / "code", ds)
        assert not pl.provenance_consistent(1.0, 2.0, "../processed/y", root / "code", ds)
        assert not pl.provenance_consistent(1.0, 2.0, None, root / "code", ds)


def test_train_only_threshold_reproduces_the_builder_then_counts_flips() -> None:
    totals = [10, 12, 14, 16, 18, 20, 40, 60, 80, 100, 11, 13]
    splits = {"train": [6, 7, 8, 9], "val": [0, 1, 10], "test": [2, 3, 11, 4, 5]}
    with tempfile.TemporaryDirectory() as tmp:
        data = pl.load_dataset(make_dir(Path(tmp) / "a", totals, splits, build=True))
    r = pl.train_only_flips(data)
    assert r["computed"], r
    assert r["thr_all"] == float(np.quantile(np.array(totals), 0.25)), r
    assert r["thr_train"] == float(np.quantile(np.array([40, 60, 80, 100]), 0.25)), r
    assert r["flips"]["val"] == (0, 3) and r["flips"]["test"] == (5, 5), r


def test_train_only_threshold_refuses_labels_not_built_from_the_npz() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        meta = {"definition": "bottom-25% total interactions among >= 20-interaction cohort",
                "min_interactions": 20, "threshold_interactions": 30.0}
        d = make_dir(Path(tmp) / "a", [25, 30, 40], even_splits(3),
                     {"100": 1, "101": 1, "102": 0, "_meta": meta})
        r = pl.train_only_flips(pl.load_dataset(d))
    assert not r["computed"] and "sequences.npz" in r["why"], r


def test_train_only_threshold_refuses_labels_it_cannot_rebuild() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = make_dir(Path(tmp) / "a", [10, 12, 14, 16, 18, 20], even_splits(6), build=True)
        lab = json.loads((d / "dropout_labels.json").read_text())
        lab["105"] = 1 - lab["105"]
        (d / "dropout_labels.json").write_text(json.dumps(lab))
        r = pl.train_only_flips(pl.load_dataset(d))
    assert not r["computed"] and "1 label mismatches" in r["why"], r


def test_leak_share_matches_the_recorded_check_script() -> None:
    totals = [90, 120, 150, 250, 300, 400, 500, 600, 700, 800, 900, 1000]
    with tempfile.TemporaryDirectory() as tmp:
        d = make_dir(Path(tmp) / "a", totals, even_splits(len(totals)), build=True)
        out = subprocess.run([sys.executable, str(REPO / "scripts" / "check_dropout_leak.py"), str(d)],
                             check=True, capture_output=True, text=True).stdout
        data = pl.load_dataset(d)
    for k in (100, 200):
        line = next(x for x in out.splitlines() if x.startswith(f"K={k}:"))
        assert line.endswith(f"= {pl.leak_panel_share(data, k)}% reveal"), (line, k)
    assert pl.leak_panel_share(data, 100) == "33" and pl.leak_panel_share(data, 200) == "100"


def test_report_end_to_end_and_refuses_overwrite() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        totals = [10, 15, 25, 30, 60, 90, 120, 200, 300, 400, 12, 40]
        for ds in pl.GRID:
            make_dir(root / "processed" / ds, totals, even_splits(len(totals)), build=True)
            (root / "ck").mkdir(exist_ok=True)
            (root / "ck" / f"edubert_{ds}_pretrain_full_encoder.pt").write_bytes(b"x")
        data = pl.load_dataset(root / "processed" / "assist2017")
        saved = (pl.LEAK_PANEL, pl.ckpt_config)
        pl.LEAK_PANEL = {k: pl.leak_panel_share(data, k) for k in (100, 200)}
        pl.ckpt_config = lambda p: (None, "stub")
        try:
            out = root / "o" / "r.md"
            argv = ["--processed_root", str(root / "processed"), "--ckpt_dir", str(root / "ck"),
                    "--code_root", str(root), "--out", str(out)]
            with contextlib.redirect_stdout(io.StringIO()):
                pl.main(argv)
            text = out.read_text()
            try:
                pl.main(argv)
                raise AssertionError("second run overwrote the report")
            except SystemExit as e:
                assert "exists" in str(e)
            pl.LEAK_PANEL = {100: "0", 200: "0"}
            try:
                pl.main(argv[:-1] + [str(root / "o" / "r2.md")])
                raise AssertionError("a wrong leak share did not stop the run")
            except SystemExit as e:
                assert "RESULTS.md 8.1 records" in str(e)
        finally:
            pl.LEAK_PANEL, pl.ckpt_config = saved
    assert "- L1 assist2017 K=20: NOT length-clean" in text, text
    assert "- L1 ednet K=10: length-clean" in text, text
    assert "- L1 summary: 6 of 8 cells length-clean" in text, text
    assert "- L3 summary: pass (3 of 3 datasets)" in text, text
    assert "not consistent" in text and "stub" in text, text
    assert text.count("- L5 ") == 3 and "labels change" in text, text


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e!r}")
            failed += 1
    print(f"{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
