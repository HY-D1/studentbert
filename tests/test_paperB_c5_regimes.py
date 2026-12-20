from __future__ import annotations

import contextlib
import csv
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

from analysis import paperB_c5_regimes as c5
from analysis import paperB_stats as pb
from tools import c5_pilot_gate as g

SRC = list(c5.SOURCES)
IDX = {c: i for i, c in enumerate(SRC)}
ALL_SEEDS = (42, 1, 2, 3, 4, 5)
POS = {"probe": (0, 1, 2, 3, 4, 5, 6), "block": (1, 0, 2, 3, 4, 5, 6),
       "lpft": (1, 0, 3, 2, 4, 5, 6), "full": (1, 0, 3, 2, 4, 6, 5)}
OFFSET = {"probe": 0.0, "block": 0.01, "lpft": 0.015, "full": 0.02}
SHIFT = {"probe": 1.0, "block": 27 / 28, "lpft": 26 / 28, "full3": 25 / 28, "full6": 25 / 28}
RHO_FROZEN = {"hscore": 0.9, "logme": 0.8}
EXEC_COLS = ["track", "target_dataset", "budget", "metric", "candidate", "finetune_seed", "value",
             "valid_for_primary_analysis", "run_id", "log_file"]
CELL_COLS = ["target", "readout", "lam", "oracle_rho", "hscore_rho_frozen", "hscore_rho_tuned",
             "logme_rho_frozen", "logme_rho_tuned"]


def ck_name(c: str) -> str:
    return f"edubert_{c.removeprefix('src:')}_pretrain_full_encoder.pt"


def auc(regime: str, c: str, s: int) -> float:
    return round(0.6 + OFFSET[regime] + 0.01 * POS[regime][IDX[c]] + 0.0001 * ALL_SEEDS.index(s), 4)


def score(e: str, c: str, s: int) -> float:
    return (IDX[c] if e == "hscore" else -IDX[c]) + 0.001 * s


def write_jsonl(p: Path, rows: list[dict]) -> str:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def write_log(logdir: Path, r: str, t: str, c: str, s: int, job: int, value=None) -> Path:
    src = c.removeprefix("src:")
    rt = g.run_type(r, t, src, s)
    cfg = {**g.RECIPE, "seed": s, "regime": r, "run_type": rt,
           "encoder_ckpt": f"../checkpoints/{ck_name(c)}", "processed_dir": f"../processed/{t}"}
    v = auc(r, c, s) if value is None else value
    res = {"run": g.run_name(r, t, src, s), "regime": r, "test_auc": v, "test_ece": 0.01,
           "val": 0.7, "best_epoch": 4, "trained": 12 if r == "block" else 4,
           "frozen_checked": 0 if r == "lpft" else 40, "wall_seconds": 60.0}
    if r == "lpft":
        res |= {"lp_trained": 4, "lp_val": 0.69, "lp_best_epoch": 5, "lp_frozen_checked": 40}
    lines = [f"device=cpu  run=edubert_{t}_{rt}  init=pretrained  seed={s}  regime={r}",
             "c5 settings: " + json.dumps(cfg, sort_keys=True)]
    if r == "lpft":
        lines += [f"lp_epoch {e:3d}  train_loss=0.5000  val_AUC=0.6900"
                  for e in range(1, g.LP_EPOCHS + 1)]
    lines += [f"epoch {e:3d}  train_loss=0.5000  val_AUC=0.7000" for e in range(1, g.EPOCHS + 1)]
    lines += [f"test AUC       : {v:.4f}", "c5 result: " + json.dumps(res, sort_keys=True)]
    p = logdir / f"{rt}_{job}.log"
    p.write_text("\n".join(lines) + "\n")
    return p


def write_inputs(root: Path, oracle=None) -> list[str]:
    ex = root / "executions.tsv"
    with ex.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EXEC_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for t in c5.TARGETS:
            for c in SRC:
                for s in ALL_SEEDS:
                    w.writerow({"track": "B", "target_dataset": t, "budget": "n3000",
                                "metric": "test_auc", "candidate": c, "finetune_seed": s,
                                "value": repr(auc("full", c, s)),
                                "valid_for_primary_analysis": "yes", "run_id": f"{t}{c}{s}",
                                "log_file": "x.log"})
    cells = root / "frozen_gold_cells.tsv"
    with cells.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CELL_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for t in c5.TARGETS:
            for lam in (0.0001, 0.01):
                rho = SHIFT["full6"] if lam == 0.0001 else -1.0
                w.writerow({"target": t, "readout": "frozen_linear", "lam": lam,
                            "oracle_rho": repr((oracle or {}).get(t, rho)),
                            "hscore_rho_frozen": RHO_FROZEN["hscore"],
                            "hscore_rho_tuned": repr(SHIFT["full6"]),
                            "logme_rho_frozen": RHO_FROZEN["logme"],
                            "logme_rho_tuned": repr(-SHIFT["full6"])})
    frozen, layers = [], []
    for t in c5.TARGETS:
        frows, lrows = [], []
        for s in c5.SEEDS:
            for c in SRC:
                frows.append({"target": t, "candidate": ck_name(c), "seed": s,
                              "readout": "frozen_linear", "lam": 1e-4,
                              "frozen_test_auc": 0.6 + 0.01 * IDX[c] + 0.0001 * s,
                              "details": {"hscore_on_train_features": 1.0}})
                for e, est in (("hscore", "hscore_kt_causal"), ("logme", "logme_kt_causal")):
                    lrows.append({"estimator": f"{est}_L6", "candidate": ck_name(c), "target": t,
                                  "seed": s, "score": score(e, c, s),
                                  "metadata": {"skill_table_randomized": False}})
                    if c == f"src:{t}":
                        lrows.append({"estimator": f"{est}_L6_skillrand", "candidate": ck_name(c),
                                      "target": t, "seed": s, "score": -50.0,
                                      "metadata": {"skill_table_randomized": True}})
        frozen.append(write_jsonl(root / f"frozen_gold_kt_{t}.jsonl", frows))
        layers.append(write_jsonl(root / f"tg1_layerdiag7_kt_{t}.jsonl", lrows))
    logdir = root / "logs"
    logdir.mkdir()
    job = 1000
    for r in c5.RUN_REGIMES:
        for t in c5.TARGETS:
            for c in SRC:
                for s in c5.SEEDS:
                    job += 1
                    write_log(logdir, r, t, c, s, job)
    (logdir / "c5_pilot_gate_999.log").write_text("GATE PASS\n")
    return ["--c5-logdir", str(logdir), "--executions", str(ex), "--frozen-cells", str(cells),
            "--frozen-kt", *frozen, "--layers", *layers, "--out", str(root / "run1"), "--no-pin"]


def aborts(fn, *args) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an ABORT")


def read_tsv(p: Path) -> list[dict]:
    return list(csv.DictReader(p.read_text().splitlines(), delimiter="\t"))


def close(a, b) -> bool:
    return abs(float(a) - b) < 1e-12


def test_outcomes_direction_and_report():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        argv = write_inputs(root)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            c5.main(argv)
        printed = buf.getvalue()
        for k in c5.OUTS:
            p = root / f"run1{k}"
            assert f"wrote {p.name} md5 {c5.md5(p)}" in printed, k
        tg = {(r["regime"], r["target"]): r for r in read_tsv(root / "run1_targets.tsv")}
        assert len(tg) == len(c5.REGIMES) * len(c5.TARGETS)
        mean_auc = {"probe": 0.6301, "block": 0.6401, "lpft": 0.6451, "full3": 0.6501,
                    "full6": 0.65025}
        for (r, _t), row in tg.items():
            assert close(row["shift_rho"], SHIFT[r]), (r, row["shift_rho"])
            assert close(row["hscore_rho_tuned"], SHIFT[r])
            assert close(row["logme_rho_tuned"], -SHIFT[r])
            assert close(row["hscore_gap"], RHO_FROZEN["hscore"] - SHIFT[r])
            assert close(row["logme_gap"], RHO_FROZEN["logme"] + SHIFT[r])
            assert abs(float(row["mean_auc"]) - mean_auc[r]) < 1e-9
            full = r.startswith("full")
            assert row["best"] == SRC[5 if full else 6].removeprefix("src:")
            assert row["best_differs_from_F"] == ("0" if full else "1")
            assert row["hscore_top1"] == ("0" if full else "3")
            assert abs(float(row["hscore_regret"]) - (0.01 if full else 0.0)) < 1e-9
            assert abs(float(row["logme_regret"]) - (0.06 if r == "probe" else 0.05)) < 1e-9
        sm = {(r["section"], r["regime_or_comparison"], r["quantity"]): r
              for r in read_tsv(root / "run1_summary.tsv")}
        steps = {"B minus P": -1 / 28, "F minus B": -2 / 28, "F minus LP-FT": -1 / 28,
                 "LP-FT minus P": -2 / 28}
        for lab, d in steps.items():
            for q, want in (("shift", d), ("gap_hscore", -d), ("gap_logme", d)):
                row = sm[("outcome3", lab, q)]
                for k in ("value", "lo", "hi", "loo_lo", "loo_hi"):
                    assert close(row[k], want), (lab, q, k, row[k], want)
                assert row["units"] == "7" and row["dropped"] == "0"
        want_v = {"shift": "Supported", "gap_hscore": "Supported", "gap_logme": "Not supported"}
        for q, v in want_v.items():
            assert sm[("outcome3", "B minus P", q)]["verdict"] == v
            assert sm[("outcome3", "F minus LP-FT", q)]["verdict"] == ""
        assert sm[("outcome2", "full3", "hscore_top1")]["value"] == "0/21"
        assert sm[("outcome2", "probe", "hscore_top1")]["value"] == "21/21"
        assert sm[("outcome4", "probe", "best_differs_from_F")]["value"] == "7/7"
        assert sm[("outcome4", "full6", "best_differs_from_F")]["value"] == "0/7"
        runs = read_tsv(root / "run1_runs.tsv")
        assert len(runs) == c5.N_RUNS + 7 * 7 * 6
        assert sum(r["regime"] == "lpft" for r in runs) == 147
        text = (root / "run1_report.md").read_text()
        assert "TEST MODE" in text and chr(0x2014) not in text
        assert "- shift: Supported (B minus P -0.0357 [-0.0357, -0.0357]" in text
        assert "- gap_hscore: Supported (B minus P +0.0357" in text
        assert "- gap_logme: Not supported (B minus P -0.0357" in text
        assert "| F, six seeds (12.3) | +0.8929 |" in text
        assert "exists" in aborts(c5.main, argv)


def test_reading_rule():
    def d(v, lo, hi):
        return {"value": v, "lo": lo, "hi": hi}

    assert c5.verdict([d(0.1, 0.02, 0.2), d(0.2, 0.01, 0.3)], 1) == "Supported"
    assert c5.verdict([d(0.1, -0.02, 0.2), d(0.2, 0.01, 0.3)], 1) == "Partly supported"
    assert c5.verdict([d(0.1, 0.0, 0.2), d(0.2, 0.01, 0.3)], 1) == "Partly supported"
    assert c5.verdict([d(0.1, 0.02, 0.2), d(-0.01, -0.1, 0.05)], 1) == "Not supported"
    assert c5.verdict([d(0.0, -0.1, 0.1), d(0.2, 0.01, 0.3)], 1) == "Not supported"
    assert c5.verdict([d(0.1, 0.02, 0.2), d(7.93e-18, -0.1, 0.1)], 1) == "Not supported"
    assert c5.verdict([d(0.1, 1e-17, 0.2), d(0.2, 0.01, 0.3)], 1) == "Partly supported"
    assert c5.verdict([d(-0.1, -0.2, -0.02), d(-0.2, -0.3, -0.01)], -1) == "Supported"
    assert c5.verdict([d(-0.1, -0.2, 0.01), d(-0.2, -0.3, -0.01)], -1) == "Partly supported"
    assert c5.verdict([d(-0.1, -0.2, -0.02), d(0.2, 0.01, 0.3)], -1) == "Not supported"
    assert c5.verdict([d(0.1, 0.02, 0.2), d(0.2, 0.01, 0.3)], -1) == "Not supported"


def test_summary_uses_equal_tail_ends():
    recs = [{"group": f"t{i}", "d": float(i)} for i in range(7)]
    s = c5.summarize(recs, "d")
    lo, hi, dropped = c5.iv.cluster_ci(recs, "d", pb.m_mean)
    assert (s["lo"], s["hi"], s["dropped"]) == (lo, hi, dropped) and dropped == 0
    assert s["value"] == 3.0 and s["loo_lo"] == 2.5 and s["loo_hi"] == 3.5
    assert s["units"] == 7 and s["n"] == 7


def test_completeness_aborts():
    def missing(logdir: Path) -> None:
        next(logdir.glob("c5_block_ednet_fromjunyi_n3000_seed2_*.log")).unlink()

    def duplicate(logdir: Path) -> None:
        p = next(logdir.glob("c5_probe_junyi_fromednet_n3000_seed1_*.log"))
        shutil.copy(p, logdir / "c5_probe_junyi_fromednet_n3000_seed1_99999.log")

    def extra(logdir: Path) -> None:
        write_log(logdir, "probe", "junyi", "src:ednet", 3, 99998)

    def nan_auc(logdir: Path) -> None:
        next(logdir.glob("c5_lpft_assist2009_fromassist2017_n3000_seed42_*.log")).unlink()
        write_log(logdir, "lpft", "assist2009", "src:assist2017", 42, 99997, float("nan"))

    def wrong_lr(logdir: Path) -> None:
        p = next(logdir.glob("c5_probe_ednet_fromednet_n3000_seed2_*.log"))
        p.write_text(p.read_text().replace('"lr": 0.001', '"lr": 0.003'))

    def no_result(logdir: Path) -> None:
        p = next(logdir.glob("c5_block_algebra2006_fromjunyi_n3000_seed1_*.log"))
        p.write_text("\n".join(x for x in p.read_text().splitlines()
                               if not x.startswith("c5 result:")) + "\n")

    cases = [(missing, "c5_block_ednet_fromjunyi_n3000_seed2: 0 logs, expected 1"),
             (duplicate, "c5_probe_junyi_fromednet_n3000_seed1: 2 logs, expected 1"),
             (extra, "outside the design's grid"),
             (nan_auc, "is not finite"),
             (wrong_lr, "setting lr 0.003, expected 0.001"),
             (no_result, "not exactly one c5 settings line and one c5 result line")]
    for tweak, msg in cases:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            argv = write_inputs(root)
            tweak(root / "logs")
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    c5.main(argv)
            except SystemExit as e:
                got = str(e)
            else:
                raise AssertionError(f"no ABORT for {tweak.__name__}")
            assert "ABORT" in got and "C5 runs complete" in got, (tweak.__name__, got)
            assert msg in buf.getvalue(), (tweak.__name__, buf.getvalue()[:400])
            assert not list(root.glob("run1_*")), tweak.__name__


def test_reference_check_aborts():
    with tempfile.TemporaryDirectory() as td:
        got = aborts(c5.main, write_inputs(Path(td), oracle={"junyi": 0.5}))
        assert "12.10 oracle rho" in got and "junyi" in got, got


def test_recorded_checks_run_when_pinned():
    with tempfile.TemporaryDirectory() as td:
        argv = [x for x in write_inputs(Path(td)) if x != "--no-pin"]
        assert "md5" in aborts(c5.main, argv)
        orig = (c5.check_code, c5.md5, c5.c1.load_scores, c5.d6.load_frozen)
        pins = {"executions.tsv": pb.PINNED["executions"],
                "frozen_gold_cells.tsv": pb.PINNED["frozen_cells"]}
        c5.check_code = lambda: None
        c5.md5 = lambda p: pins.get(Path(p).name, "x")
        c5.c1.load_scores = lambda paths, pinned: orig[2](paths, False)
        c5.d6.load_frozen = lambda paths, pinned: orig[3](paths, False)
        try:
            got = aborts(c5.main, argv)
        finally:
            c5.check_code, c5.md5, c5.c1.load_scores, c5.d6.load_frozen = orig
        assert "12.3 records" in got, got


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
