from __future__ import annotations

import contextlib
import csv
import io
import json
import statistics as st
import sys
import tempfile
from pathlib import Path

from scipy.stats import spearmanr

from analysis import paperB_d6_readout as d6

SRC = list(d6.SOURCES)
IDX = {c: i for i, c in enumerate(SRC)}
TIDX = {t: i for i, t in enumerate(d6.TARGETS)}
ALL_SEEDS = (42, 1, 2, 3, 4, 5)
EXEC_COLS = ["track", "target_dataset", "budget", "metric", "candidate", "finetune_seed", "value",
             "valid_for_primary_analysis", "run_id", "log_file"]


def ck_name(c: str) -> str:
    return "scratch" if c == "scratch" else f"edubert_{c.removeprefix('src:')}_pretrain_full_encoder.pt"


def gold_value(c: str, s: int) -> float:
    return round(0.70 + 0.002 * IDX[c] + 0.0001 * ALL_SEEDS.index(s), 4)


def gold_mean(c: str) -> float:
    return st.mean(gold_value(c, s) for s in ALL_SEEDS)


def r0_auc(t: str, c: str, s: int) -> float:
    return 0.6 + 0.01 * ((IDX[c] * 5 + TIDX[t]) % 7) + 0.0001 * s


def readout_auc(ro: str, t: str, c: str, s: int) -> float:
    if ro == "r0":
        return r0_auc(t, c, s)
    if ro == "r1":
        return r0_auc(t, c, s) + 0.002
    return 0.6 + 0.01 * IDX[c] + 0.0001 * s


def d6_auc(ro: str, t: str, c: str, s: int) -> float:
    return readout_auc(ro, t, c, s) + (5e-7 if ro == "r0" else 0.0)


def kt_score(t: str, c: str, s: int) -> float:
    i = IDX[c]
    return ((i * 5 + TIDX[t]) % 7) + 0.6 * ((i * 3 + s) % 7) / 7


def hs_value(t: str, c: str, s: int) -> float:
    return 1.0 + IDX[c] + 0.1 * TIDX[t] + 0.01 * s


def write_jsonl(p: Path, rows: list[dict]) -> str:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def write_inputs(root: Path, tweak=None) -> list[str]:
    tweak = tweak or (lambda kind, row: row)
    ex = root / "executions.tsv"
    with ex.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EXEC_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for t in d6.TARGETS:
            for c in [*SRC, "scratch"]:
                for s in ALL_SEEDS:
                    w.writerow({"track": "B", "target_dataset": t, "budget": "n3000",
                                "metric": "test_auc", "candidate": c, "finetune_seed": s,
                                "value": repr(gold_value(c, s) if c != "scratch" else 0.6),
                                "valid_for_primary_analysis": "yes", "run_id": f"{t}{c}{s}",
                                "log_file": "x.log"})
    frozen, layers, d6f = [], [], []
    for t in d6.TARGETS:
        frows, lrows, drows = [], [], []
        for s in d6.SEEDS:
            for c in [*SRC, "scratch"]:
                for lam in (1e-4, 1e-2):
                    frows.append({"target": t, "candidate": ck_name(c), "seed": s,
                                  "readout": "frozen_linear", "lam": lam,
                                  "frozen_test_auc": 0.5 if c == "scratch" or lam == 1e-2
                                  else r0_auc(t, c, s),
                                  "details": {"hscore_on_train_features":
                                              0.0 if c == "scratch" else hs_value(t, c, s)}})
                if c == "scratch":
                    continue
                for est in ("hscore_kt_causal", "logme_kt_causal"):
                    lrows.append({"estimator": f"{est}_L6", "candidate": ck_name(c), "target": t,
                                  "seed": s, "score": kt_score(t, c, s) + (est[0] == "l"),
                                  "metadata": {"skill_table_randomized": False}})
                    if c == f"src:{t}":
                        lrows.append({"estimator": f"{est}_L6_skillrand", "candidate": ck_name(c),
                                      "target": t, "seed": s, "score": -50.0,
                                      "metadata": {"skill_table_randomized": True}})
                row = {"target": t, "candidate": ck_name(c), "seed": s, "gold_side": True,
                       "r0": {"lam": 1e-4, "test_auc": d6_auc("r0", t, c, s)},
                       "r1": {"lam": [1e-6, 1e-2, 1.0][s % 3],
                              "test_auc": readout_auc("r1", t, c, s)},
                       "r2": {"weight_decay": [0.0, 1e-4][s % 2], "epochs": 3 + s,
                              "test_auc": readout_auc("r2", t, c, s)},
                       "details": {"hscore_on_train_features": hs_value(t, c, s) * (1 + 5e-7)}}
                row = tweak("d6", row)
                if row is not None:
                    drows.append(row)
        frozen.append(write_jsonl(root / f"frozen_gold_kt_{t}.jsonl", frows))
        layers.append(write_jsonl(root / f"tg1_layerdiag7_kt_{t}.jsonl", lrows))
        d6f.append(write_jsonl(root / f"d6_{t}.jsonl", drows))
    return ["--executions", str(ex), "--frozen-kt", *frozen, "--layers", *layers, "--d6", *d6f,
            "--out", str(root / "run1"), "--no-pin"]


def aborts(fn, *args) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an ABORT")


def summary(root: Path) -> dict:
    rows = list(csv.DictReader((root / "run1_summary.tsv").read_text().splitlines(),
                               delimiter="\t"))
    return {(r["section"], r["readout"], r["estimator"], r["quantity"]): float(r["value"])
            for r in rows}


def test_definitions_and_report():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        argv = write_inputs(root)
        with contextlib.redirect_stdout(io.StringIO()):
            d6.main(argv)
        sm = summary(root)
        g = {c: gold_mean(c) for c in SRC}
        best = max(g, key=g.get)
        rand = max(g.values()) - st.mean(g.values())
        for ro in d6.READOUTS:
            per = [spearmanr([readout_auc(ro, t, c, s) for c in SRC], [g[c] for c in SRC])[0]
                   for t in d6.TARGETS for s in d6.SEEDS]
            assert abs(sm[("reference", ro, "per_seed", "rho")] - st.mean(per)) < 1e-12
            picks = [max(SRC, key=lambda c: readout_auc(ro, t, c, s)) for t in d6.TARGETS
                     for s in d6.SEEDS]
            reg = [g[best] - g[p] for p in picks]
            assert abs(sm[("reference", ro, "per_seed", "regret")] - st.mean(reg)) < 1e-12
            assert abs(sm[("reference", ro, "per_seed", "top1")]
                       - st.mean(int(p == best) for p in picks)) < 1e-12
            m = {t: [st.mean(readout_auc(ro, t, c, s) for s in d6.SEEDS) for c in SRC]
                 for t in d6.TARGETS}
            mean_rho = st.mean(spearmanr(m[t], [g[c] for c in SRC])[0] for t in d6.TARGETS)
            assert abs(sm[("reference", ro, "seed_mean", "rho")] - mean_rho) < 1e-12
            est_picks = [max(SRC, key=lambda c: kt_score(t, c, s)) for t in d6.TARGETS
                         for s in d6.SEEDS]
            tot = st.mean(g[best] - g[p] for p in est_picks)
            for e in d6.EST:
                rf = st.mean(st.mean(spearmanr([kt_score(t, c, s) for c in SRC], m[t])[0]
                                     for s in d6.SEEDS) for t in d6.TARGETS)
                rt = st.mean(spearmanr([kt_score(t, c, s) for c in SRC], [g[c] for c in SRC])[0]
                             for t in d6.TARGETS for s in d6.SEEDS)
                assert abs(sm[("side", ro, e, "rho_frozen")] - rf) < 1e-12
                assert abs(sm[("side", ro, e, "gap")] - (rf - rt)) < 1e-12
                assert abs(sm[("f1", ro, e, "total")] - tot) < 1e-12
                assert abs(sm[("f1", ro, e, "shift")] - st.mean(reg)) < 1e-12
                assert abs(sm[("f1", ro, e, "est")] - (tot - st.mean(reg))) < 1e-12
                assert abs(sm[("f1", ro, e, "shift_normalized")] - st.mean(reg) / rand) < 1e-12
            units = [st.mean(d6_auc(ro, t, c, s) - d6_auc("r0", t, c, s) for c in SRC
                             for s in d6.SEEDS) for t in d6.TARGETS]
            assert abs(sm[("strength", ro, "", "d_auc")] - st.mean(units)) < 1e-12
        assert abs(sm[("strength", "r1", "", "d_auc")] - (0.002 - 5e-7)) < 1e-12
        assert sm[("reference", "r2", "per_seed", "top1")] == 1.0
        assert sm[("reference", "r0", "per_seed", "top1")] < 1.0
        text = (root / "run1_report.md").read_text()
        assert "TEST MODE" in text and chr(0x2014) not in text
        assert "- R1 tuned logistic: gap, shift share and robust failure all hold." in text
        assert "- R2 MLP: fails gap, shift share, robust failure." in text
        assert "do not depend on the weak-probe choice" not in text
        assert "R1 penalties chosen (of 147): 0.01 x49, 1 x49, 1e-06 x49." in text
        assert "R2 weight decays chosen: 0 x98, 0.0001 x49; epochs chosen: median 5, range 4 to 45." in text
        assert "| KT | R2 MLP, seed mean | +1.0000 | 7/7 | 0.0000 AUC |" in text
        assert "| NLP | published frozen result (14.2, 14.9; not recomputed) | +0.5036 | 4/10 | 1.85" in text
        assert "R0 against 12.10: largest test AUC difference 5.00e-07" in text
        assert "Algebra 2006 picks" in text
        ranks = (root / "run1_rankings.tsv").read_text().splitlines()
        assert len(ranks) == 1 + 3 * (21 + 7)
        assert "exists" in aborts(d6.main, argv)


def test_reading_rule():
    def res(gap_lo, shift, total, robust_top1):
        f = {"shift": (None, {"value": shift}), "total": (None, {"value": total})}
        return {"side": {"r1": {e: {"gap": {"lo": gap_lo}} for e in d6.EST}},
                "f1": {"r1": {e: f for e in d6.EST}},
                "ref": {"r1": ([{"group": d6.ROBUST, "top1": x} for x in robust_top1]
                               + [{"group": "junyi", "top1": 1}], [])}}

    assert d6.reading(res(0.01, 0.5, 1.0, [0, 0, 0]), "r1") == []
    assert d6.reading(res(0.0, 0.5, 1.0, [0, 0, 0]), "r1") == ["gap"]
    assert d6.reading(res(0.01, 0.49, 1.0, [0, 0, 0]), "r1") == ["shift share"]
    assert d6.reading(res(0.01, 0.5, 1.0, [0, 1, 0]), "r1") == ["robust failure"]
    assert d6.reading(res(-0.1, 0.1, 1.0, [1, 1, 1]), "r1") == ["gap", "shift share",
                                                                 "robust failure"]


def test_input_aborts():
    cases = [
        (lambda k, r: {**r, "r0": {**r["r0"], "test_auc": r["r0"]["test_auc"] + 6e-5}}
         if k == "d6" and r["seed"] == 2 and "junyi" in r["candidate"] else r,
         "R0 test AUC differs"),
        (lambda k, r: {**r, "details": {"hscore_on_train_features":
                                        r["details"]["hscore_on_train_features"] * (1 + 2e-4)}}
         if k == "d6" and r["seed"] == 1 else r, "relative"),
        (lambda k, r: None if k == "d6" and r["seed"] == 42 and "ednet" in r["candidate"]
         else r, "not the 7 sources"),
    ]
    for tweak, msg in cases:
        with tempfile.TemporaryDirectory() as td:
            got = aborts(d6.main, write_inputs(Path(td), tweak))
            assert msg in got, (msg, got)
    with tempfile.TemporaryDirectory() as td:
        argv = write_inputs(Path(td))
        k = argv.index("--d6")
        argv[k + 2] = argv[k + 1]
        assert "given twice" in aborts(d6.main, argv)


def test_recorded_checks_can_fail():
    with tempfile.TemporaryDirectory() as td:
        argv = write_inputs(Path(td))
        argv.remove("--no-pin")
        assert "md5" in aborts(d6.main, argv)
        real = d6.check_code
        d6.check_code = lambda: None
        try:
            got = aborts(d6.main, argv)
        finally:
            d6.check_code = real
        assert "executions" in got and "md5" in got


def test_check_recorded_compares_values():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        argv = write_inputs(root)
        captured = {}
        real = d6.check_recorded

        def spy(res, est):
            captured["res"], captured["est"] = res, est
            return []

        d6.check_recorded = spy
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                d6.main(argv)
        finally:
            d6.check_recorded = real
        assert captured == {}
        argv2 = [x for x in argv if x != "--no-pin"]
        argv2[argv2.index("--out") + 1] = str(root / "run2")
        orig = (d6.check_code, d6.md5, d6.c1.load_scores, d6.load_frozen)
        d6.check_code = lambda: None
        d6.md5 = lambda p: d6.c1.EXECUTIONS_MD5 if str(p).endswith("executions.tsv") else "x"
        d6.c1.load_scores = lambda paths, pinned: orig[2](paths, False)
        d6.load_frozen = lambda paths, pinned: orig[3](paths, False)
        try:
            got = aborts(d6.main, argv2)
        finally:
            d6.check_code, d6.md5, d6.c1.load_scores, d6.load_frozen = orig
        assert "12.3 records" in got, got


def test_amended_tolerance_passes_and_counts():
    def tweak(k, r):
        if k == "d6" and r["seed"] == 2 and "junyi" in r["candidate"] and r["target"] == "ednet":
            return {**r, "r0": {**r["r0"], "test_auc": r["r0"]["test_auc"] + 2e-5}}
        return r

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        with contextlib.redirect_stdout(io.StringIO()):
            d6.main(write_inputs(root, tweak))
        rep = (root / "run1_report.md").read_text()
        assert "1 of 147 records above 1e-06; largest relative H-score" in rep, rep[:800]
        assert "0 of 147 records above 1e-06." in rep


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
