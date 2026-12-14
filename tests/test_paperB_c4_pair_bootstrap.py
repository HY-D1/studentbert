from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
spec = importlib.util.spec_from_file_location("c4b", REPO / "scripts/paperB_c4_pair_bootstrap.py")
c4b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c4b)

EXEC_COLS = ["track", "target_dataset", "budget", "metric", "candidate", "finetune_seed", "value",
             "valid_for_primary_analysis", "run_id", "log_file"]
PAIR = {"target": "assist2017", "best": "src:ednet", "best_rate": "3e-3",
        "pick": "src:assist2017", "pick_rate": "1e-3", "seeds": "42 1 2", "wins": "3"}


def write_files(root: Path, pairs: list[dict]) -> dict:
    ex = root / "executions.tsv"
    with ex.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EXEC_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for s in (42, 1, 2, 3):
            w.writerow({"track": "B", "target_dataset": "assist2017", "budget": "n3000",
                        "metric": "test_auc", "candidate": "src:assist2017", "finetune_seed": s,
                        "value": repr(0.75), "valid_for_primary_analysis": "yes",
                        "run_id": f"edubert_assist2017_tgb_assist2017_indomain_n3000_seed{s}",
                        "log_file": "x.log"})
    vals = root / "c4_values.tsv"
    with vals.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["target", "source", "rate", "seed", "test_auc", "best_val_auc", "tuned_rate",
                    "log", "log_md5"])
        for s in (42, 1, 2):
            w.writerow(["assist2017", "ednet", "3e-3", s, "1.0000", "0.9", 1, "l.log", "m"])
    pr = root / "c4_pairs.tsv"
    with pr.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=c4b.PAIR_COLS, delimiter="\t", lineterminator="\n",
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(pairs)
    return {"executions": str(ex), "values": str(vals), "pairs": str(pr)}


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_label_rule() -> None:
    assert c4b.label(0.001, 0.01, 3)[0] == "robust failure"
    assert c4b.label(-0.001, 0.01, 3) == ("near-tie", "interval includes zero")
    assert c4b.label(0.001, 0.01, 2) == ("near-tie", "best ahead on only 2/3 seeds")
    assert c4b.label(-0.01, 0.01, 1) == ("near-tie", "interval includes zero, best ahead on "
                                                     "only 1/3 seeds")


def test_run_lookup() -> None:
    with tempfile.TemporaryDirectory() as d:
        f = write_files(Path(d), [PAIR])
        pair = c4b.read_pairs(f["pairs"])[0]
        assert pair["wins"] == 3
        best = c4b.side_runs(pair, "best", f["executions"], f["values"])
        pick = c4b.side_runs(pair, "pick", f["executions"], f["values"])
        assert best[42] == ("edubert_assist2017_c4_assist2017_fromednet_lr3e-3_n3000_seed42", 1.0)
        assert pick[2] == ("edubert_assist2017_tgb_assist2017_indomain_n3000_seed2", 0.75)
        bad = {**pair, "pick": "src:junyi"}
        assert "expected (42, 1, 2)" in aborts(c4b.side_runs, bad, "pick", f["executions"],
                                               f["values"])
        bad = {**pair, "best_rate": "3e-4"}
        assert "expected (42, 1, 2)" in aborts(c4b.side_runs, bad, "best", f["executions"],
                                               f["values"])
        sub = Path(d) / "short_seeds"
        sub.mkdir()
        f2 = write_files(sub, [{**PAIR, "seeds": "42 1"}])
        assert "expected (42, 1, 2)" in aborts(c4b.read_pairs, f2["pairs"])


def test_main_without_pairs() -> None:
    with tempfile.TemporaryDirectory() as d:
        f = write_files(Path(d), [])
        out = str(Path(d) / "boot")
        argv = ["--pairs", f["pairs"], "--values", f["values"], "--executions", f["executions"],
                "--out", out]
        with contextlib.redirect_stdout(io.StringIO()):
            c4b.main(argv)
        text = Path(out + "_report.md").read_text()
        assert "No pair:" in text and chr(0x2014) not in text
        assert not Path(out + "_summary.tsv").exists()
        assert "exists" in aborts(c4b.main, argv)


def fake_modules(y: np.ndarray, preds: dict) -> dict:
    owner = np.repeat(np.arange(len(y) // 2), 2)

    class Model:
        def __init__(self, **_kw) -> None:
            self.run = None

        def to(self, _device):
            return self

        def load_state_dict(self, state) -> None:
            self.run = state

    def predict(model, _ds, _device):
        return y, preds[model.run], owner, len(y) // 2

    real = c4b.load_module("split_bootstrap_kt", "scripts/split_bootstrap_kt.py")
    sb = SimpleNamespace(predict=predict, auc=real.auc, bootstrap=real.bootstrap)
    return {"sb": sb, "fte": SimpleNamespace(EduBERTForKT=Model)}


def test_score_pair_with_fake_checkpoints() -> None:
    import torch

    import src.data.dataset as dsmod

    rng = np.random.default_rng(1)
    y = np.tile([0.0, 1.0], 100)
    runs = {"best": {s: (f"b{s}", 0.0) for s in c4b.SEEDS},
            "pick": {s: (f"p{s}", 0.0) for s in c4b.SEEDS}}
    preds = {}
    for side, shift in (("best", 0.8), ("pick", 0.3)):
        for s in c4b.SEEDS:
            preds[f"{side[0]}{s}"] = np.clip(y * shift + rng.uniform(0, 0.6, y.size), 0, 1)
    fakes = fake_modules(y, preds)
    real_auc = fakes["sb"].auc
    for side in runs:
        for s in c4b.SEEDS:
            run = runs[side][s][0]
            runs[side][s] = (run, real_auc(y, preds[run]))
    saved = (c4b.load_module, torch.load, dsmod.InteractionDataset)
    try:
        c4b.load_module = lambda name, _rel: fakes["sb"] if "split" in name else fakes["fte"]
        torch.load = lambda path, **_kw: {"config": {}, "num_skills": 3,
                                          "model_state": Path(path).name.removesuffix("_best.pt")}
        dsmod.InteractionDataset = lambda *_a: None
        pair = {**PAIR, "wins": 3}
        with contextlib.redirect_stdout(io.StringIO()):
            row, checks = c4b.score_pair(pair, runs, "proc", "ck", 200, 0, "cpu")
        assert len(checks) == 6 and max(c[3] for c in checks) == 0.0
        assert row["label"] == "robust failure" and row["ci_low"] > 0
        assert row["learners"] == 100 and row["seeds_positive_recomputed"] == 3
        runs["pick"][1] = (runs["pick"][1][0], runs["pick"][1][1] + 1e-4)
        assert "does not reproduce" in aborts(c4b.score_pair, pair, runs, "proc", "ck", 200, 0,
                                              "cpu")
    finally:
        c4b.load_module, torch.load, dsmod.InteractionDataset = saved


TESTS = [test_label_rule, test_run_lookup, test_main_without_pairs,
         test_score_pair_with_fake_checkpoints]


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
