from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

from analysis import paperB_c4_lr_sweep as c4

SRC = list(c4.SOURCES)
IDX = {c: i for i, c in enumerate(SRC)}
ALL_SEEDS = (42, 1, 2, 3, 4, 5)
EXEC_COLS = ["track", "target_dataset", "budget", "metric", "candidate", "finetune_seed", "value",
             "valid_for_primary_analysis", "run_id", "log_file"]
FROZEN_COLS = ["target", "readout", "lam", "hscore_rho_frozen", "hscore_rho_tuned",
               "logme_rho_frozen", "logme_rho_tuned"]
FLIP = {("assist2017", "src:algebra2005"): ("0.9000", "0.8000"),
        ("algebra2006", "src:algebra2006"): ("0.9000", "0.8500")}


def gold_value(c: str, s: int) -> float:
    return round(0.70 + 0.002 * IDX[c] + 0.0001 * ALL_SEEDS.index(s), 4)


def rec_val(c: str, e: int) -> str:
    return f"{0.60 + 0.001 * IDX[c] + 0.0005 * e:.4f}"


def score(t: str, c: str) -> float:
    if c == f"src:{t}":
        return 100.0
    return -IDX[c] if t == "algebra2006" else float(IDX[c])


def c4_values(t: str, c: str, rate: str, s: int) -> tuple[str, str]:
    if rate == "3e-3" and (t, c) in FLIP:
        return FLIP[(t, c)]
    if (t, c) == ("junyi", "src:ednet") and rate == "3e-4":
        return rec_val(c, c4.EPOCHS), f"{gold_value(c, s):.4f}"
    if (t, c) == ("ednet", "src:bridge2006"):
        return "0.9500", f"{gold_value(c, s):.4f}"
    return "0.5000", f"{gold_value(c, s):.4f}"


def write_log(path: Path, run: str, s: int, val: str, test: str | None) -> None:
    lines = [f"device=cpu  num_skills=5  run={run}  init=pretrained  seed={s}"]
    lines += [f"epoch {e:2d}  train_loss=0.5000  val_AUC={val}" for e in range(1, c4.EPOCHS + 1)]
    if test is not None:
        lines.append(f"test AUC       : {test}")
    path.write_text("\n".join(lines) + "\n")


def write_inputs(root: Path, no_test: set | None = None) -> dict:
    no_test = no_test or set()
    ex = root / "executions.tsv"
    with ex.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EXEC_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for t in c4.TARGETS:
            for c in [*SRC, "scratch"]:
                for s in ALL_SEEDS:
                    w.writerow({"track": "B", "target_dataset": t, "budget": "n3000",
                                "metric": "test_auc", "candidate": c, "finetune_seed": s,
                                "value": repr(gold_value(c, s) if c != "scratch" else 0.6),
                                "valid_for_primary_analysis": "yes", "run_id": f"{t}{c}{s}",
                                "log_file": "x.log"})
    early = root / "early.tsv"
    with early.open("w") as fh:
        fh.write("target\tcandidate\tfinetune_seed\tepoch\tval_auc\ttest_auc_reference\n")
        for t in c4.TARGETS:
            for c in SRC:
                for s in ALL_SEEDS:
                    for e in range(1, c4.EPOCHS + 1):
                        fh.write(f"{t}\t{c}\t{s}\t{e}\t{rec_val(c, e)}\t{gold_value(c, s)!r}\n")
    frozen = root / "frozen_gold_cells.tsv"
    with frozen.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FROZEN_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for t in c4.TARGETS:
            for lam in ("0.0001", "0.01"):
                w.writerow({"target": t, "readout": "frozen_linear", "lam": lam,
                            "hscore_rho_frozen": "0.9", "hscore_rho_tuned": "0.5",
                            "logme_rho_frozen": "0.8", "logme_rho_tuned": "0.4"})
    layers = []
    for t in c4.TARGETS:
        rows = []
        for s in c4.SEEDS:
            for c in [*SRC, "scratch"]:
                name = "scratch" if c == "scratch" else \
                    f"edubert_{c.removeprefix('src:')}_pretrain_full_encoder.pt"
                sc = 0.0 if c == "scratch" else score(t, c)
                for est in ("hscore_kt_causal", "logme_kt_causal"):
                    rows.append({"estimator": f"{est}_L6", "candidate": name, "target": t,
                                 "seed": s, "score": sc,
                                 "metadata": {"skill_table_randomized": False}})
                    if c == f"src:{t}":
                        rows.append({"estimator": f"{est}_L6_skillrand", "candidate": name,
                                     "target": t, "seed": s, "score": -50.0,
                                     "metadata": {"skill_table_randomized": True}})
        p = root / f"tg1_layerdiag7_kt_{t}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        layers.append(str(p))
    logs = root / "logs"
    logs.mkdir()
    for t in c4.TARGETS:
        for c in SRC:
            for rate in c4.NEW_RATES:
                for s in c4.SEEDS:
                    val, test = c4_values(t, c, rate, s)
                    stem = f"c4_{t}_from{c4.short(c)}_lr{rate}_n3000_seed{s}"
                    write_log(logs / f"{stem}_100.log", c4.run_name(t, c, rate, s), s, val,
                              None if (t, c, rate, s) in no_test else test)
    return {"executions": str(ex), "early": str(early), "frozen": str(frozen), "layers": layers,
            "logs": str(logs)}


def args(inp: dict, out: Path, pin: bool = False) -> list[str]:
    a = ["--executions", inp["executions"], "--early", inp["early"], "--frozen-cells",
         inp["frozen"], "--layers", *inp["layers"], "--c4-logdir", inp["logs"], "--out", str(out)]
    return a if pin else [*a, "--no-pin"]


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_pick_rate_tie_rules() -> None:
    def cell(v3: str, v1: str, v33: str) -> dict:
        return {r: {"test": {s: Decimal("0.7") for s in c4.SEEDS},
                    "val": {s: Decimal(v) for s in c4.SEEDS}}
                for r, v in zip(c4.RATES, (v3, v1, v33), strict=True)}
    assert c4.pick_rate(cell("0.70", "0.60", "0.50")) == ("3e-4", ["3e-4"])
    assert c4.pick_rate(cell("0.70", "0.70", "0.50")) == ("1e-3", ["3e-4", "1e-3"])
    assert c4.pick_rate(cell("0.70", "0.70", "0.70"))[0] == "1e-3"
    assert c4.pick_rate(cell("0.70", "0.60", "0.70")) == ("3e-4", ["3e-4", "3e-3"])
    partial = cell("0.90", "0.60", "0.50")
    partial["3e-4"]["test"].pop(42)
    assert c4.pick_rate(partial) == ("1e-3", ["1e-3"])


def test_compare_ties_and_values() -> None:
    b = {"a": 3, "b": 2, "c": 1}
    m = c4.compare({"a": 1, "b": 2, "c": 3}, b)
    assert (m["tau"], m["rho"], m["same_top1"]) == (-1.0, -1.0, 0)
    m = c4.compare({"a": 3, "b": 3, "c": 1}, b)
    assert m["top_a"] == ["a", "b"] and m["same_top1"] == 0
    assert abs(m["tau"] - 2 / (6 ** 0.5)) < 1e-12


def test_main_smoke_outcomes() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        inp = write_inputs(root)
        out = root / "c4"
        with contextlib.redirect_stdout(io.StringIO()):
            c4.main(args(inp, out))
        text = (root / "c4_report.md").read_text()
        assert "UNPINNED TEST RUN" in text and chr(0x2014) not in text
        assert "executions.tsv records no GPU type" in text
        assert "| assist2017 | 3e-4 | junyi | junyi | +1.0000 | +1.0000 | yes | +1.0000 | no |" \
            in text
        assert "| assist2017 | 3e-3 | algebra2005 | junyi | +0.4286 | +0.2500 | no | +1.0000 | " \
               "yes |" in text
        assert "| algebra2006 | 3e-3 | algebra2006 | junyi | +0.5238 | +0.4643 | no | +1.0000 " \
               "| yes |" in text
        assert "- Ranking changes at 3e-4: 0 of 7 targets." in text
        assert "- Ranking changes at 3e-3: 2 of 7 targets (assist2017, algebra2006)." in text
        assert "| assist2017 | 0 / 6 / 1 | algebra2005 | junyi | +0.4286 | +0.2500 | no | " \
               "+1.0000 | yes |" in text
        assert "| ednet | 1 / 6 / 0 |" in text
        assert "- Sources per rate chosen, all 49: 3e-4 1, 1e-3 46, 3e-3 2." in text
        assert "- Tuned ranking changes: 2 of 7 targets (assist2017, algebra2006)." in text
        assert "junyi ednet: validation tie between 3e-4, 1e-3, 1e-3 by" in text
        assert "ednet bridge2006: validation tie between 3e-4, 3e-3, 3e-4 by" in text
        assert "| hscore | gap |" in text and "- Reading rule: " in text
        assert "| assist2017 | assist2017, assist2017, assist2017 | algebra2005 (3e-3) | pick " \
               "differs; learner bootstrap pending |" in text
        assert "| assist2017 | algebra2005 (3e-3) | assist2017 (1e-3) | +0.0939 | +0.0940 " \
               "+0.0939 +0.0938 | 3/3 | open:" in text
        assert "| algebra2006 | algebra2006, algebra2006, algebra2006 | algebra2006 (3e-3) | " \
               "not a failure under the tuned gold |" in text
        assert "No C4 run failed" in text
        vals = (root / "c4_values.tsv").read_text().splitlines()
        rk = (root / "c4_rankings.tsv").read_text().splitlines()
        pr = (root / "c4_pairs.tsv").read_text().splitlines()
        assert (len(vals), len(rk), len(pr)) == (1 + 441, 1 + 84, 1 + 1)
        assert "exists" in aborts(c4.main, args(inp, out))


def test_recorded_gold_reproduces_own_values_and_fails_on_others() -> None:
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d))
        cells, _ = c4.ee.load_gold(inp["executions"])
        gold, _ = c4.pb.kt_gold(cells, list(c4.TARGETS))
        scores, _ = c4.c1.load_scores(inp["layers"], False)
        frozen = c4.frozen_rhos(inp["frozen"])
        recs = c4.rank_recs(scores, gold)
        head = c4.headline(recs, frozen)
        hs = head["hscore"]["per_t"]
        assert abs(hs["assist2017"] - (1 - 6 * 12 / 336)) < 1e-12
        assert abs(hs["algebra2006"] - (1 - 6 * 110 / 336)) < 1e-12
        assert "12.3 records" in aborts(c4.check_recorded, recs, head, frozen)


def test_failed_runs() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        inp = write_inputs(root, no_test={("junyi", "src:ednet", "3e-4", 1)})
        assert "some but not all seeds" in aborts(c4.main, args(inp, root / "o"))
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        gone = {("junyi", "src:ednet", "3e-4", s) for s in c4.SEEDS}
        inp = write_inputs(root, no_test=gone)
        with contextlib.redirect_stdout(io.StringIO()):
            c4.main(args(inp, root / "o"))
        text = (root / "o_report.md").read_text()
        assert "| junyi | 3e-4 | not computed: a source failed at every seed |" in text
        assert "3 C4 runs failed (listed below)." in text and "## Failed runs" in text
        assert "junyi ednet: validation tie" not in text


def test_log_aborts_and_pins() -> None:
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d))
        logs = Path(inp["logs"])
        assert "md5" in aborts(c4.main, args(inp, Path(d) / "p", pin=True))
        write_log(logs / "c4_ednet_fromjunyi_lr3e-2_n3000_seed42_9.log", "x", 42, "0.5", "0.5")
        assert "outside the design's grid" in aborts(c4.load_c4, str(logs))
        (logs / "c4_ednet_fromjunyi_lr3e-2_n3000_seed42_9.log").unlink()
        p = logs / "c4_ednet_fromjunyi_lr3e-4_n3000_seed1_100.log"
        write_log(p, "edubert_ednet_wrong", 1, "0.5", "0.7")
        assert "ran edubert_ednet_wrong" in aborts(c4.load_c4, str(logs))
        p.unlink()
        assert "0 logs for c4_ednet_fromjunyi_lr3e-4_n3000_seed1" in aborts(c4.load_c4, str(logs))


TESTS = [test_pick_rate_tie_rules, test_compare_ties_and_values, test_main_smoke_outcomes,
         test_recorded_gold_reproduces_own_values_and_fails_on_others, test_failed_runs,
         test_log_aborts_and_pins]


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
