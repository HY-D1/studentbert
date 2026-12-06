from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

from analysis import paperB_c1_skill_table as c1

SRC = sorted(f"src:{t}" for t in c1.TARGETS)
IDX = {c: i for i, c in enumerate(SRC)}
EXEC_COLS = ["track", "target_dataset", "budget", "metric", "candidate", "finetune_seed", "value",
             "valid_for_primary_analysis", "run_id", "log_file"]


def gold_value(c: str, s: int) -> float:
    return round(0.70 + 0.002 * IDX[c] + 0.0001 * c1.FT_SEEDS.index(s), 4)


def foreign_val(c: str, e: int) -> str:
    return f"{0.60 + 0.001 * IDX[c] + 0.0005 * e:.4f}"


def score(t: str, c: str) -> float:
    if c == f"src:{t}":
        return 100.0
    return -IDX[c] if t == "algebra2006" else float(IDX[c])


def write_inputs(root: Path, skip_log: tuple | None = None, bad_run: bool = False) -> dict:
    ex = root / "executions.tsv"
    with ex.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EXEC_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for t in c1.TARGETS:
            for c in [*SRC, "scratch"]:
                for s in c1.FT_SEEDS:
                    v = gold_value(c, s) if c != "scratch" else 0.6
                    w.writerow({"track": "B", "target_dataset": t, "budget": "n3000",
                                "metric": "test_auc", "candidate": c, "finetune_seed": s,
                                "value": repr(v), "valid_for_primary_analysis": "yes",
                                "run_id": f"{t}{c}{s}", "log_file": "x.log"})
    early = root / "early.tsv"
    with early.open("w") as fh:
        fh.write("target\tcandidate\tfinetune_seed\tepoch\tval_auc\ttest_auc_reference\n")
        for t in c1.TARGETS:
            for c in [*SRC, "scratch"]:
                for s in c1.FT_SEEDS:
                    for e in range(1, c1.EPOCHS + 1):
                        v = "0.7000" if (c == f"src:{t}" and e == 1) else (
                            foreign_val(c, e) if c != "scratch" else "0.5000")
                        ref = repr(gold_value(c, s)) if c != "scratch" else "0.6"
                        fh.write(f"{t}\t{c}\t{s}\t{e}\t{v}\t{ref}\n")
    layers = []
    for t in c1.TARGETS:
        p = root / f"tg1_layerdiag7_kt_{t}.jsonl"
        rows = []
        for s in c1.EST_SEEDS:
            for c in [*SRC, "scratch"]:
                name = "scratch" if c == "scratch" else \
                    f"edubert_{c.removeprefix('src:')}_pretrain_full_encoder.pt"
                sc = 0.0 if c == "scratch" else score(t, c)
                for est in ("hscore_kt_causal", "logme_kt_causal", "logme_kt_causal_per_skill"):
                    for layer in (3, 6):
                        rows.append({"estimator": f"{est}_L{layer}", "candidate": name,
                                     "target": t, "seed": s, "score": sc + layer,
                                     "metadata": {"skill_table_randomized": False}})
                        if c == f"src:{t}":
                            rows.append({"estimator": f"{est}_L{layer}_skillrand",
                                         "candidate": name, "target": t, "seed": s,
                                         "score": -50.0,
                                         "metadata": {"skill_table_randomized": True}})
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        layers.append(str(p))
    logs = root / "logs"
    logs.mkdir()
    for t in c1.TARGETS:
        for s in c1.FT_SEEDS:
            if skip_log == (t, s):
                continue
            run = f"edubert_{t}_c1_{t}_ownreset_n3000_seed{s}" + ("x" if bad_run else "")
            lines = [f"device=cpu  num_skills=5  run={run}  init=pretrained  seed={s}"]
            for e in range(1, c1.EPOCHS + 1):
                v = 0.7100 if e == 1 else (0.8000 if s == 5 else 0.5000)
                lines.append(f"epoch {e:2d}  train_loss=0.5000  val_AUC={v:.4f}")
            lines.append(f"test AUC       : {gold_value(f'src:{t}', s) - 0.003:.4f}")
            (logs / f"c1_{t}_ownreset_n3000_seed{s}_123.log").write_text("\n".join(lines) + "\n")
    return {"executions": str(ex), "early": str(early), "layers": layers, "logs": str(logs)}


def args(inp: dict, out: Path, pin: bool = False) -> list[str]:
    a = ["--executions", inp["executions"], "--early", inp["early"], "--layers", *inp["layers"],
         "--c1-logdir", inp["logs"], "--out", str(out)]
    return a if pin else [*a, "--no-pin"]


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_judge_pick_top1_regret_rho() -> None:
    gold = {"a": 0.70, "b": 0.72, "c": 0.71}
    j = c1.judge({"a": 3.0, "b": 2.0, "c": 1.0}, gold)
    assert (j["pick"], j["top1"]) == ("a", 0) and abs(j["regret"] - 0.02) < 1e-12
    assert abs(j["rho"] - (-0.5)) < 1e-12
    j = c1.judge({"a": 1.0, "b": 3.0, "c": 2.0}, gold)
    assert (j["pick"], j["top1"], j["regret"], j["rho"]) == ("b", 1, 0.0, 1.0)


def test_main_smoke_outcomes_and_survival() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        inp = write_inputs(root)
        out = root / "c1"
        with contextlib.redirect_stdout(io.StringIO()):
            c1.main(args(inp, out))
        text = (root / "c1_report.md").read_text()
        assert "UNPINNED TEST RUN" in text and chr(0x2014) not in text
        assert "| assist2017 | -0.0030 | -0.0030 to -0.0030 | 0/6 | 5 (4) |" in text
        assert "| assist2017 | ednet | " not in text
        assert "| assist2017 | junyi | +0.0090 | +0.0090 to +0.0090 | 6/6 |" in text
        assert "| assist2017 | 5/6 | 6/6 |" in text and "| junyi | 5/6 | 0/6 |" in text
        assert "| assist2017 | hscore | junyi, junyi, junyi | 0.0000 0.0000 0.0000 | 0.0000 |" \
            in text
        assert "| algebra2006 | hscore | algebra2005, algebra2005, algebra2005 | " \
               "0.0120 0.0120 0.0120 | 0.0120 |" in text
        assert "- assist2017: failure mode does not survive" in text
        assert "early-lead pattern survives (5/6 seeds, needs 5)" in text
        assert "- algebra2006 (near tie" in text and \
               "failure mode survives (mean regret above 0.001 for hscore, logme)" in text
        rk = (root / "c1_rankings.tsv").read_text().splitlines()
        sd = (root / "c1_seeds.tsv").read_text().splitlines()
        assert len(rk) == 1 + 2 * 21 and len(sd) == 1 + 42
        assert "exists" in aborts(c1.main, args(inp, out))


def test_checks_pass_on_own_values_and_fail_on_others() -> None:
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d))
        cells, _ = c1.ee.load_gold(inp["executions"])
        gold, per_seed = c1.pb.kt_gold(cells, list(c1.TARGETS))
        scores, reset = c1.load_scores(inp["layers"], False)
        val = c1.load_early(inp["early"], per_seed)
        recs = c1.rankings(scores, reset, gold, gold)
        hs = [r for r in recs if r["estimator"] == "hscore"]
        want = {(e, k): v for e in c1.EST for k, v in
                (("rho_tuned", c1.pb.q(c1.st.mean(r["rho_orig"] for r in hs), sign=True)),
                 ("top1", f"{sum(r['top1_orig'] for r in hs)}/21"),
                 ("regret", c1.pb.q(c1.st.mean(r["regret_orig"] for r in hs))))}
        c1.check_123(recs, want)
        assert "12.3 records" in aborts(c1.check_123, recs, {**want, ("hscore", "top1"): "11/21"})
        w129 = {"trained": ("algebra2006, algebra2006, algebra2006", "0.0100", "-0.9643"),
                "reset": ("algebra2005, algebra2005, algebra2005", "0.0120", "-0.4643")}
        c1.check_129(scores, reset, gold, w129)
        assert "12.9 L6" in aborts(c1.check_129, scores, reset, gold,
                                   {**w129, "reset": ("junyi, junyi, algebra2006", "0.0006",
                                                      "+0.5952")})
        best = {"assist2017": "src:junyi"}
        c1.check_128(val, best, {"assist2017": {1: ("-0.0935", 0), 3: ("+0.0030", 6)}})
        assert "12.8" in aborts(c1.check_128, val, best, {"assist2017": {1: ("-0.0103", 1)}})


def test_inputs_abort() -> None:
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d), skip_log=("junyi", 3))
        assert "0 C1 logs for junyi seed 3" in aborts(c1.load_c1, inp["logs"])
        Path(inp["logs"], "c1_ednet_ownreset_n3000_seed1_999.log").write_text("x\n")
        assert "2 C1 logs for ednet seed 1" in aborts(c1.load_c1, inp["logs"])
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d), bad_run=True)
        assert "ran edubert_assist2017" in aborts(c1.load_c1, inp["logs"])
        p = Path(inp["layers"][0])
        p.write_text("".join(ln + "\n" for ln in p.read_text().splitlines()
                             if "_L6_skillrand" not in ln or "hscore" not in ln))
        assert "lacks the 7 sources or the reset score" in aborts(c1.load_scores,
                                                                  inp["layers"], False)
        assert "expected the 7 targets" in aborts(c1.load_scores, inp["layers"][1:], False)


def test_main_aborts_on_unpinned_inputs() -> None:
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d))
        assert "md5" in aborts(c1.main, args(inp, Path(d) / "o", pin=True))


TESTS = [test_judge_pick_top1_regret_rho, test_main_smoke_outcomes_and_survival,
         test_checks_pass_on_own_values_and_fail_on_others, test_inputs_abort,
         test_main_aborts_on_unpinned_inputs]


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
