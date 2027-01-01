from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperC_saved_run_checks as sc


def run_row(seed: int, metric: str, **over) -> dict:
    return {"track": "B", "task": "kt", "valid_for_primary_analysis": "yes", "config_epochs": "20",
            "budget": "n3000", "elapsed": "01:00:00", "target_dataset": "k", "candidate": "c",
            "finetune_seed": str(seed), "slurm_job_id": f"j{seed}", "run_id": f"r{seed}",
            "metric": metric, "campaign": "TG1", "duplicate_copies": "1", **over}


def kt_rows() -> list[dict]:
    rows = [run_row(s, m) for s in (1, 2, 3) for m in ("test_auc", "test_ece")]
    for r in rows[:2]:
        r["duplicate_copies"] = "2"
    return [*rows, run_row(1, "test_auc", valid_for_primary_analysis="no", campaign="W6",
                           slurm_job_id="old", duplicate_copies="2")]


def aborts(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def test_runs_models_and_hours() -> None:
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        (d / "r1_best.pt").write_bytes(b"x")
        (d / "r2_best.pt").write_bytes(b"")
        text = "\n".join(sc.part_a(kt_rows(), [{"target": "k", "total_gpu_hours": "3.0"}], d))
        assert "Jobs per run: 1 (3 runs)." in text, text
        assert "test_auc and test_ece (3 runs)" in text
        assert "under the same name: 1 (campaign W6 1)" in text
        assert "not empty: 1 of 3" in text and "total 3.0" in text
        assert "recorded 6.0" in aborts(sc.part_a, kt_rows(),
                                        [{"target": "k", "total_gpu_hours": "6.0"}], d)


def test_one_class_uses_every_class() -> None:
    assert sc.one_class(0.52, (48, 52)) == (1,) and sc.one_class(0.48, (48, 52)) == (0,)
    assert sc.one_class(0.5, (48, 52)) == () and sc.one_class(0.25, (25, 25, 50)) == (0, 1)


def write_run(root: Path, model: str, accs: list[float], labels: np.ndarray) -> None:
    rows = sc.tf.val_indices(len(labels), None, 42)
    p = root / "rte" / f"{model}_cls_s42.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "n_train": 10, "val_idx_md5": sc.hashlib.md5(rows.tobytes()).hexdigest(),
        "val_majority": 0.6, "epochs": [{"val_acc": a} for a in accs]}))


def test_pairs_and_report() -> None:
    labels = np.array([0] * 4 + [1] * 6)
    old_pool, old_top = sc.pool, sc.N_TOP
    sc.pool, sc.N_TOP = (lambda task: (labels, None)), 1
    sc.class_counts.cache_clear()
    try:
        with tempfile.TemporaryDirectory() as t:
            new, old = Path(t) / "new", Path(t) / "old"
            runs = {"a": ([0.5, 0.4, 0.5], [0.5, 0.9, 0.5]), "b": ([0.6] * 3, [0.6, 0.6, 0.6])}
            gap = []
            for m, (o, n) in runs.items():
                write_run(old, m, o, labels)
                write_run(new, m, n, labels)
                gap.append({"group": "new", "model": m, "task": "rte", "pooling": "cls",
                            "seed": "42", **{f"gap{i + 1}": repr(abs(x - y))
                                             for i, (x, y) in enumerate(zip(o, n, strict=True))}})
            dirs = {"new": (new, old)}
            first = sc.manifest(new)
            assert first.startswith("new 2 files "), first
            text = "\n".join(sc.part_b(gap, dirs))
            assert "| 1 | rte | a | cls | 42 | 2 | 50.00 | 40.00 | 90.00 | 4, 6 | entailment " \
                   "(smaller) | no |" in text, text
            assert "one-class in 1 of 1, both in 0. Of these runs, 0 match the largest class and " \
                   "1 a smaller one." in text
            assert "| the 1 largest | 1 | 0 | 1 | 0 |" in text
            assert "| the others | 1 | 0 | 0 | 1 |" in text and "| rte | 2 | 0 | 1 | 1 |" in text
            (new / "rte" / "a_cls_s42.json").write_text("{}")
            assert sc.manifest(new) != first
            write_run(new, "a", runs["a"][1], labels)
            assert sc.manifest(new) == first
            gap[0]["gap2"] = "0.51"
            assert "not the recorded one" in aborts(sc.part_b, gap, dirs)
            sc.class_counts.cache_clear()
            labels[:] = labels[::-1]
            labels[0] = 0
            assert "validation rows" in aborts(sc.part_b, gap, dirs)
    finally:
        sc.pool, sc.N_TOP = old_pool, old_top
        sc.class_counts.cache_clear()


def test_pins_hold() -> None:
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "gap.tsv"
        p.write_text("a\n1\n")
        sc.PINS["gap.tsv"] = "0" * 32
        try:
            assert "expected 000" in aborts(sc.read, p, False)
            with contextlib.redirect_stdout(io.StringIO()):
                assert sc.read(p, True)[0] == [{"a": "1"}]
        finally:
            del sc.PINS["gap.tsv"]


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (Exception, SystemExit) as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
