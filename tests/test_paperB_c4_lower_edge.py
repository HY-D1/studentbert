from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import torch

from analysis import paperB_c4_lower_edge as le
from tests import test_paperB_c4_lr_sweep as c4t
from tests import test_paperB_stats_b9 as d1t
from tests.test_paperB_b9_pilot_gate import DET_LINE, N_VAL, NAN_LINE, det_record, put, run_tests

b9, c4, d1, gx, iv, kt, pg, sn, wm = le.b9, le.c4, le.d1, le.gx, le.iv, le.kt, le.pg, le.sn, le.wm
REPO = Path(__file__).resolve().parents[1]
STALE = "OSError: [Errno 116] Stale file handle"
OLD_TAIL = wm.cluster_ci
NEW = gx.KT_NEW


@contextlib.contextmanager
def patched(*changes: tuple):
    saved = [(o, k, getattr(o, k)) for o, k, _ in changes]
    try:
        for o, k, v in changes:
            setattr(o, k, v)
        yield
    finally:
        for o, k, v in saved:
            setattr(o, k, v)


def quick():
    return patched((wm, "BOOTS", 200), (wm, "cluster_ci", OLD_TAIL), (b9, "BOOTS", 200), (b9, "RATES", pg.RATES),
                   (iv.cluster_ci, "__defaults__", (200, 0)))


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def aborts(fn, *a) -> str:
    try:
        quiet(fn, *a)
    except SystemExit as e:
        assert str(e.code).startswith("ABORT"), e.code
        return str(e.code)
    raise AssertionError("expected an abort")


def results_file(path: Path, sections: dict[str, list[str]]) -> dict[str, str]:
    sections = {n: [f"###{y}" if y.startswith("#") else y for y in x] for n, x in sections.items()}
    path.write_text("x\n" + "".join(f"\n### {n} T\n" + "\n".join(x) + "\n" for n, x in sections.items()) + "\n## 16. E\n")
    return {n: hashlib.md5(("T\n" + "\n".join(x)).rstrip().encode()).hexdigest() for n, x in sections.items()}


def gate_file(path: Path) -> str:
    path.write_text("# x\n\n- Rerun minus recorded, test AUC: mean +0.00010 over 7 sources, within 0.001.\n\nGATE: pass (x)\n")
    return str(path)


def kt_new(t: str, c: str, s: int) -> tuple[str, str]:
    if t == "ednet":
        return "0.9500", f"{0.80 - 0.002 * c4t.IDX[c] + 0.0001 * s % 0.001:.4f}"
    if (t, c) == ("junyi", "src:junyi"):
        return c4t.rec_val(c, c4.EPOCHS), "0.9000"
    return "0.4000", f"{c4t.gold_value(c, s):.4f}"


def put_kt(root: Path, t: str, c: str, s: int, *, val: str = "0.4000", test: str | None = "0.7000", rate: str = NEW,
           job: int = 7, gpu: str = "Tesla V100-SXM2-32GB") -> None:
    run_type = gx.kt_run_type(t, c4.short(c), s)
    name = f"edubert_{t}_{run_type}"
    text = [f"node=d1 gpu={gpu}", f"device=cuda  num_skills=5  run={name}  init=pretrained",
            *(f"epoch {e:3d}  train_loss=0.5000  val_AUC={val}" for e in range(1, kt.EPOCHS + 1)),
            *([f"test AUC       : {test}"] if test else []), "run_seconds=360", "run_exit=0"]
    (root / "logs" / f"{run_type}_{job}.log").write_text("\n".join(text) + "\n")
    torch.save({"config": {**kt.RECIPE, "seed": s, "processed_dir": f"../processed/{t}", "lr": float(rate),
                           "encoder_ckpt": f"../checkpoints/edubert_{c4.short(c)}_pretrain_full_encoder.pt"}},
               root / "ck" / f"{name}_best.pt")


def kt_campaign(root: Path) -> None:
    (root / "logs").mkdir()
    (root / "ck").mkdir()
    for t in c4.TARGETS:
        for c in c4.SOURCES:
            for s in c4.SEEDS:
                val, test = kt_new(t, c, s)
                put_kt(root, t, c, s, val=val, test=test)


def flat_tab() -> dict:
    def cell(val: str) -> dict:
        return {"test": {s: Decimal("0.7") for s in c4.SEEDS}, "val": {s: Decimal(val) for s in c4.SEEDS}, "log": {}}
    empty = {"test": {}, "val": {}, "log": {}}
    return {t: {c: {NEW: {k: {} for k in empty}, "3e-4": cell("0.6"), "1e-3": cell("0.7"), "3e-3": cell("0.5")}
                for c in c4.SOURCES} for t in c4.TARGETS}


def test_kt_choice_and_ties() -> None:
    def pick(*values: str | None) -> str:
        return le.kt_choose({r: Decimal(v) for r, v in zip(le.KT_RATES, values, strict=True) if v})[0]

    assert le.KT_RATES == ("1e-4", "3e-4", "1e-3", "3e-3")
    assert pick("0.8", "0.7", "0.7", "0.7") == "1e-4"
    assert pick("0.7", "0.7", "0.6", "0.7") == "1e-4"
    assert pick("0.7", "0.6", "0.7", "0.6") == "1e-3"
    assert pick("0.6", "0.7", "0.6", "0.7") == "3e-4"
    assert pick(None, "0.7", "0.6", "0.5") == "3e-4"
    assert le.kt_choose({"1e-4": Decimal(1), "3e-3": Decimal(1)}) == ("1e-4", ["1e-4", "3e-3"])


def test_kt_choice_without_the_new_rate_is_the_recorded_one() -> None:
    tab = flat_tab()
    tab["junyi"]["src:ednet"]["3e-4"]["val"] = dict.fromkeys(c4.SEEDS, Decimal("0.7"))
    tab["ednet"]["src:ednet"]["3e-3"]["val"] = dict.fromkeys(c4.SEEDS, Decimal("0.9"))
    assert le.kt_tune(tab)[:2] == c4.tuned_gold(tab)[:2]
    for s in c4.SEEDS[:2]:
        tab["bridge2006"]["src:ednet"][NEW]["val"][s] = tab["bridge2006"]["src:ednet"][NEW]["test"][s] = Decimal("0.99")
    assert le.kt_tune(tab)[1]["bridge2006"]["src:ednet"] == "1e-3"
    tab["bridge2006"]["src:ednet"][NEW]["val"][2] = tab["bridge2006"]["src:ednet"][NEW]["test"][2] = Decimal("0.99")
    gold, rate_of, _ = le.kt_tune(tab)
    assert (rate_of["bridge2006"]["src:ednet"], gold["bridge2006"]["src:ednet"]) == (NEW, Decimal("0.99"))


def test_nlp_choice_and_ties() -> None:
    def runs(**rates: tuple) -> dict:
        return {r: dict(zip(pg.SEEDS, map(Fraction, v), strict=False)) for r, v in rates.items()}

    low, mid, ref, top = le.NLP_RATES
    assert (low, mid, ref, top) == ("5e-6", "1.5e-5", "5e-5", "1.5e-4")
    with patched((b9, "RATES", le.NLP_RATES)):
        assert b9.choose({low: Fraction(1), mid: Fraction(1), ref: Fraction(0)}) == low
        assert b9.choose({low: Fraction(1), mid: Fraction(1), ref: Fraction(1)}) == ref
        got = b9.tune(runs(**{low: (90, 60, 60), mid: (70, 70, 70), ref: (0, 0, 0), top: (0, 0, 0)}))
        assert got == b9.Tuned(Fraction(70 + 60 + 60, 3), (mid, low, low), low), got
        failed = b9.tune(runs(**{low: (99, 99), mid: (70, 70, 70), ref: (0, 0, 0), top: (0, 0, 0)}))
        assert failed.picks == (mid,) * 3 and failed.value == 70


def test_edge_rule() -> None:
    for at_edge, total, inside in ((24, 49, True), (25, 49, False), (104, 210, True), (105, 210, False), (0, 49, True)):
        text = le.edge_reading(at_edge, total, "1e-4")
        assert f"{at_edge} of {total} choices are at 1e-4" in text
        assert ("most choices lie inside the grid" in text) is inside, text
        assert ("may still lie below the grid" in text) is not inside, text
    assert "only for the 24 at the edge" in le.edge_reading(24, 49, "1e-4")


def test_kt_gap_rule() -> None:
    def s(lo: float, hi: float) -> dict:
        return {"lo": lo, "hi": hi}

    holds, depends, open_ = ("does not drive the gap on the longer grid either", "the gap depends on the rate", "not settled")
    cases = [(s(0.1, 0.3), s(0.1, 0.2), holds), (s(-0.1, 0.3), s(-0.3, -0.1), depends), (s(-0.1, 0.3), s(0.1, 0.2), depends),
             (s(-0.1, 0.3), s(-0.1, 0.2), open_), (s(0.0, 0.3), s(0.0, 0.2), open_)]
    for four, change, want in cases:
        got = le.kt_gap_reading(four, change)
        assert want in got and "reversed" not in got, got
    for change, want in ((s(-0.5, -0.1), depends), (s(-0.1, 0.1), open_)):
        assert le.kt_gap_reading(s(-0.3, -0.1), change) == f"{want}; reversed gap (interval wholly below zero)."


def test_kt_headline_reads_the_four_rate_h_score_gap() -> None:
    frozen = {t: {e: {"frozen": 0.5} for e in b9.EST} for t in c4.TARGETS}

    def head(hscore: float, logme: float) -> dict:
        rho = dict(zip(("hscore", "logme"), (hscore, logme), strict=True))
        return c4.headline([{"group": t, "estimator": e, "seed": s, "pick": "x", "top1": 1, "regret": 0.0, "rho": rho[e]}
                            for e in b9.EST for t in c4.TARGETS for s in c4.SEEDS], frozen)

    with quick():
        lines = le.kt_outcome3(head(0.1, 0.1), head(0.1, 0.1), head(0.9, 0.1), frozen)
        swapped = le.kt_outcome3(head(0.1, 0.1), head(0.1, 0.1), head(0.1, 0.9), frozen)
    assert "- Gap rule (H-score): the gap depends on the rate; reversed gap (interval wholly below zero)." in lines
    assert "- Reversed gaps on the four-rate gold (interval wholly below zero): hscore." in lines
    assert "- Gap rule (H-score): the fixed recipe does not drive the gap on the longer grid either." in swapped
    assert "- Reversed gaps on the four-rate gold (interval wholly below zero): logme." in swapped


def test_an_exact_tie_at_the_top_is_no_kt_d1_failure() -> None:
    tab = flat_tab()
    one, two = c4.SOURCES[:2]
    for t in c4.TARGETS:
        for c, values in ((one, ("0.7052", "0.6998", "0.6981")), (two, ("0.7061", "0.6989", "0.6981"))):
            tab[t][c][c4.REC]["test"] = {s: Decimal(v) for s, v in zip(c4.SEEDS, values, strict=True)}
        for c in c4.SOURCES[2:]:
            tab[t][c][c4.REC]["test"] = {s: Decimal("0.6000") for s in c4.SEEDS}
    rate_of = {t: dict.fromkeys(c4.SOURCES, c4.REC) for t in c4.TARGETS}
    for pick in (one, two):
        recs = [{"group": t, "estimator": e, "seed": s, "pick": pick, "top1": 1, "regret": 0.0, "rho": 0.0}
                for e in b9.EST for t in c4.TARGETS for s in c4.SEEDS]
        lines = le.kt_d1("four-rate tuned gold", tab, rate_of, recs)
        rows = [x for x in lines if x.startswith("| C4 | four-rate tuned gold | ")]
        assert len(rows) == 2 and all("| 21 | 0 |" in x for x in rows), rows


def test_gap_change_is_per_ranking() -> None:
    def recs(gaps: tuple) -> list[dict]:
        return [{"estimator": e, "setting": g, "seed": 0, "group": g, b9.GAP: x} for e in b9.EST
                for g, x in zip("abc", gaps, strict=True)]

    got = le.gap_change(recs((0.1, 0.2, 0.7)), recs((0.4, 0.2, 0.7))[::-1])
    assert abs(got["hscore"]["value"] - 0.1) < 1e-12 and got["hscore"]["lo"] == 0 and not c4.excludes_zero(got["hscore"])
    same = le.gap_change(recs((0.1, 0.2, 0.7)), recs((0.1, 0.2, 0.7)))["logme"]
    assert (same["value"], same["lo"], same["hi"]) == (0, 0, 0)


def test_failure_target_labels() -> None:
    def label(best: str, best_rate: str, best_tests: tuple, picks: tuple = ("src:algebra2006",) * 3,
              pick_rate: str = "3e-4", target: str = "algebra2006") -> str:
        tab, gold = flat_tab(), {t: dict.fromkeys(c4.SOURCES, Decimal("0.5")) for t in c4.FAILS}
        rate_of = {t: dict.fromkeys(c4.SOURCES, "1e-3") for t in c4.FAILS}
        tab[target][best][best_rate] = {"test": dict(zip(c4.SEEDS, map(Decimal, best_tests), strict=True))}
        rate_of[target][best], gold[target][best] = best_rate, Decimal("0.8")
        for p in set(picks) - {best}:
            rate_of[target][p] = pick_rate
            tab[target][p][pick_rate] = {"test": dict.fromkeys(c4.SEEDS, Decimal("0.7"))}
        recs = [{"estimator": "hscore", "group": t, "seed": s, "pick": p} for t in c4.FAILS
                for s, p in zip(c4.SEEDS, picks if t == target else ("src:ednet",) * 3, strict=True)]
        return next(x for x in le.kt_outcome5(recs, gold, rate_of, tab) if x.startswith(f"| {target} "))

    ahead, two = ("0.71", "0.72", "0.73"), ("0.71", "0.72", "0.69")
    assert "| 3/3 | near-tie, the label of 14.11 " in label("src:junyi", "3e-4", ahead)
    assert "| junyi (3e-4) | algebra2006 (3e-4) | +0.0200 | +0.0100 +0.0200 +0.0300 | 3/3 |" in label("src:junyi", "3e-4", ahead)
    for changed in (label("src:junyi", NEW, ahead), label("src:junyi", "3e-4", ahead, pick_rate=NEW),
                    label("src:ednet", "3e-4", ahead), label("src:junyi", "3e-4", ahead, target="assist2017")):
        assert "| 3/3 | open: a learner bootstrap would be needed" in changed, changed
    assert "| 2/3 | near-tie |" in label("src:junyi", NEW, two)
    row = label("src:junyi", NEW, ahead, picks=("src:junyi",) * 3)
    assert row == ("| algebra2006 | junyi, junyi, junyi | junyi (1e-4) | | | | | not a failure: every pick equals the "
                   "tuned best |"), row
    assert "| 3/3 | open" in label("src:junyi", NEW, ahead, picks=("src:junyi", "src:junyi", "src:ednet"))


def test_kt_settings_are_checked() -> None:
    good = {**kt.RECIPE, "seed": 1, "processed_dir": "../processed/ednet", "lr": 1e-4,
            "encoder_ckpt": "x/edubert_junyi_pretrain_full_encoder.pt"}
    text = "\n".join(["gpu=Tesla V100-SXM2-32GB", "run=n ", *(f"epoch {e}  train_loss=0.5  val_AUC=0.6" for e in range(1, 21)),
                      "test AUC : 0.7"])

    def problems(config: dict | None = None, log: str = text) -> list[str]:
        return le.kt_problems(log, "n", good | (config or {}), "ednet", "junyi", 1)

    assert problems() == []
    for new in ({"seed": 42}, {"processed_dir": "../processed/assist2017"}, {"lr": 3e-4}, {"epochs": 10}, {"init": "scratch"},
                {"n_students": 300}, {"encoder_ckpt": "x/edubert_ednet_pretrain_full_encoder.pt"}):
        assert len(problems(new)) == 1, new
    for old, new in (("run=n ", "run=m "), ("V100-SXM2", "P100"), ("epoch 20 ", "epoch 21 "), ("val_AUC=0.6\nepoch 3 ", "val_AUC=nan\nepoch 3 ")):
        assert len(problems(log=text.replace(old, new))) == 1, old


def test_kt_runs_failed_missing_and_resubmitted() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        kt_campaign(root)
        run_type = gx.kt_run_type("ednet", "junyi", 1)
        log = root / "logs" / f"{run_type}_7.log"

        def load() -> tuple[dict, tuple]:
            tab = flat_tab()
            return tab, le.load_kt(root / "logs", root / "ck", tab)

        def error(message: str, job: int, code: int = 1) -> Path:
            p = root / "logs" / f"{run_type}_{job}.log"
            p.write_text(f"node=d1\nTraceback\n{message}\nrun_seconds=9\nrun_exit={code}\n")
            return p

        tab, (failed, notes, seconds) = load()
        assert (failed, notes, seconds) == ([], [], 147 * 360)
        assert tab["ednet"]["src:junyi"][NEW]["log"][1] == (log.name, pg.md5(log))
        assert tab["junyi"]["src:junyi"][NEW]["test"][1] == Decimal("0.9000")

        first = error(STALE, 5)
        assert load()[1][1] == [f"- finished on its one resubmission after an OSError before training: {run_type} ({first.name})"]
        error("ValueError: x", 6)
        assert "finished after a script error that allows no rerun" in aborts(load)
        log.rename(root / "kept")
        tab, (failed, notes, seconds) = load()
        assert len(failed) == 1 and failed[0].startswith(f"{run_type} (OSError before training") and "ValueError: x" in failed[0]
        assert seconds == 146 * 360 and 1 not in tab["ednet"]["src:junyi"][NEW]["test"]
        assert le.kt_tune(tab)[1]["ednet"]["src:junyi"] == "1e-3" and le.kt_tune(tab)[1]["ednet"]["src:ednet"] == NEW
        noise = dict.fromkeys(c4.TARGETS, {"tau": 1.0})
        text = "\n".join(le.kt_outcome1(tab, noise))
        assert "| ednet | not computed, a failed seed |" in text and "| junyi | not computed" not in text
        assert " of 6 targets (" in text, text

        (root / "logs" / f"{run_type}_6.log").unlink()
        assert "with RETRY" in aborts(load)
        first.unlink()
        assert "resubmit its job" in aborts(load)
        put_kt(root, "ednet", "src:junyi", 1, test=None)
        assert load()[1][0] == [f"{run_type} (no test AUC)"]
        put_kt(root, "ednet", "src:junyi", 1, rate="3e-4")
        assert "expected 0.0001" in aborts(load)
        (root / "kept").replace(log)
        put_kt(root, "ednet", "src:junyi", 1)
        (root / "logs" / "c4x_rerun_assist2017_fromednet_lr3e-4_n3000_seed42_3.log").write_text("x")
        assert load()[1][0] == []
        (root / "logs" / "c4x_ednet_fromednet_lr3e-5_n3000_seed42_3.log").write_text("x")
        assert "1 logs outside the grid" in aborts(load)


def kt_fixture(root: Path) -> tuple[list[str], list[tuple]]:
    inp = c4t.write_inputs(root)
    (root / "logs").rename(root / "c4_logs")
    inp["logs"] = str(root / "c4_logs")
    quiet(c4.main, c4t.args(inp, root / "c4"))
    with patched((wm, "cluster_ci", lambda recs, key, metric: iv.cluster_ci(recs, key, metric, wm.BOOTS)[:2])):
        quiet(c4.main, c4t.args(inp, root / "v2"))
    old, new = ((root / f"{k}_report.md").read_text().splitlines() for k in ("c4", "v2"))
    changed = [x for x in new if x.startswith("| ") and x not in old]
    assert changed
    picks = sn.kt_picks(sn.tsv(root / "c4_rankings.tsv"))
    per_seed = sn.c4_per_seed(sn.tsv(root / "c4_values.tsv"))
    rows = sn.kt_d1("C4", "tuned gold", per_seed, picks)
    kt_campaign(root)
    pins = results_file(root / "recorded.md", {
        "14.11": old, "14.20": sn.report(rows, sn.d1_summary(rows, {("C4", "tuned gold"): per_seed}), [], []).splitlines(),
        "15.9": [f"{le.CORRECTED}{x}`" for x in changed]})
    layers = {json.loads(Path(p).read_text().splitlines()[0])["target"]: pg.md5(Path(p)) for p in inp["layers"]}
    args = ["kt", "--values", str(root / "c4_values.tsv"), "--logs", str(root / "logs"), "--ckpt_dir", str(root / "ck"),
            "--executions", inp["executions"], "--frozen_cells", inp["frozen"], "--layers", *inp["layers"],
            "--results", str(root / "recorded.md"), "--gate", gate_file(root / "gate.md"), "--out", str(root / "r.md"),
            "--code_root", str(REPO)]
    return args, [(le, "SECTIONS", le.SECTIONS | pins), (gx, "KT_VALUES_MD5", pg.md5(root / "c4_values.tsv")),
                  (le.c1, "EXECUTIONS_MD5", pg.md5(Path(inp["executions"]))), (c4, "FROZEN_MD5", pg.md5(Path(inp["frozen"]))),
                  (le.c1, "LAYERS_MD5_PREFIX", layers)]


def test_kt_report() -> None:
    with tempfile.TemporaryDirectory() as td, quick():
        root = Path(td)
        args, pins = kt_fixture(root)
        with patched(*pins):
            quiet(le.main, args)
            assert "exists; write to a new --out" in aborts(le.main, args)
            other = [*args[:-3], str(root / "r2.md"), *args[-2:]]
            rows = (root / "c4_values.tsv").read_text()
            (root / "c4_values.tsv").write_text(rows.replace("\t1e-3\t42\t0.7", "\t1e-3\t42\t0.6", 1))
            assert "c4_values.tsv md5" in aborts(le.main, other)
            with patched((gx, "KT_VALUES_MD5", pg.md5(root / "c4_values.tsv"))):
                assert "test AUCs of" in aborts(le.main, other)
            (root / "c4_values.tsv").write_text(rows)
            with patched((c4, "excludes_zero", lambda s: False)):
                assert "three-rate lines are not in RESULTS.md 14.11" in aborts(le.main, other)
            assert not (root / "r2.md").exists()
        text = (root / "r.md").read_text()
        with (root / "r_values.tsv").open(newline="") as fh:
            table = list(csv.DictReader(fh, delimiter="\t"))
    assert chr(0x2014) not in text and "GATE: pass (x)" in text and "- Rerun minus recorded, test AUC" in text
    assert "| ednet | algebra2005 | junyi | -1.0000 | -1.0000 | no | +1.0000 | yes |" in text, text
    assert "| bridge2006 | junyi | junyi | +1.0000 | +1.0000 | yes | +1.0000 | no |" in text
    assert "- Ranking changes at 1e-4: 1 of 7 targets (ednet)." in text
    assert "| ednet | 7 / 0 / 0 / 0 | algebra2005 | junyi | -1.0000 | -1.0000 | no | +1.0000 | yes |" in text
    assert "| assist2017 | 0 / 0 / 6 / 1 | algebra2005 | junyi |" in text
    assert "- Choices, all 49: 1e-4 7, 3e-4 0, 1e-3 40, 3e-3 2." in text
    assert "junyi junyi: 1e-4, 1e-3, 1e-3 chosen" in text and "ednet bridge2006: 1e-4, 3e-4, 3e-3, 1e-4 chosen" in text
    assert "7 of 49 choices are at 1e-4, the new lowest rate, below one half" in text
    assert "| ednet | algebra2005 | junyi | -1.0000 | -1.0000 | no |\n" in text
    assert "| hscore | +0.2755 [" in text and "| assist2009 | junyi | junyi | +1.0000 | +1.0000 | yes |\n" in text
    assert "- Gap rule (H-score): the fixed recipe does not drive the gap on the longer grid either." in text
    assert "- What the C4 design's rule gives: the H-score gap on the tuned gold" in text
    assert "- Reversed gaps on the four-rate gold (interval wholly below zero): none." in text
    assert "| C4 | four-rate tuned gold | hscore | ednet | 42 | ednet | algebra2005 | 0.0100 |" in text
    assert "| C4 | three-rate | hscore | 21 |" in text and "| C4 | four-rate tuned gold | hscore | 21 |" in text
    assert "| assist2017 | assist2017, assist2017, assist2017 | algebra2005 (3e-3) | assist2017 (1e-3) | +0.0939 |" in text
    assert "| algebra2006 (3e-3) | | | | | not a failure" in text
    assert "- Failed runs at 1e-4: 0." in text and "at 1e-4: 14.70 hours." in text
    assert len(table) == 7 * 7 * 4 * 3 and sum(int(r["four_rate_choice"]) for r in table) == 147
    new = next(r for r in table if (r["target"], r["source"], r["rate"], r["seed"]) == ("ednet", "junyi", "1e-4", "1"))
    assert (new["four_rate_choice"], new["three_rate_choice"], new["log"]) == ("1", "0", "c4x_ednet_fromjunyi_lr1e-4_n3000_seed1_7.log")


def nlp_correct(c: pg.Cell) -> int:
    n, i = N_VAL[c.task], pg.MODELS.index(c.model)
    if (c.task, c.pooling, c.model, c.seed) == ("mnli", "cls", "roberta-base", 1):
        return 100
    return n - 20 * i if c.task == "qnli" else n // 2 + i


def nlp_campaign(t4: Path) -> None:
    for name, c in gx.NLP_GRID.items():
        put(t4 / name, det_record(c, nlp_correct(c)))
        put(t4 / pg.run_id(c._replace(rate=gx.NLP_RERUN)), det_record(c._replace(rate=gx.NLP_RERUN), 200))


def test_nlp_runs_failed_missing_and_resubmitted() -> None:
    with tempfile.TemporaryDirectory() as td:
        t4 = Path(td)
        nlp_campaign(t4)
        name, c = next((k, c) for k, c in gx.NLP_GRID.items() if (c.task, c.seed) == ("rte", 1))
        logs = t4 / name.split("/")[0] / "logs"
        logs.mkdir()

        def error(message: str, job: int, code: int = 1) -> Path:
            (logs / f"job_{job}.log").write_text(f"Traceback\n{message}\nc4x_exit={code} run={name}\n")
            return logs / f"job_{job}.log"

        done, failed, notes = le.load_nlp(t4)
        assert len(done) == 210 and failed == notes == []
        first = error(STALE, 1)
        assert "after an OSError before training" in le.load_nlp(t4)[2][0] and le.load_nlp(t4)[1] == []
        second = error(NAN_LINE, 2)
        assert "allows no rerun" in aborts(le.load_nlp, t4)
        saved = (t4 / name).read_text()
        (t4 / name).unlink()
        done, failed, _ = le.load_nlp(t4)
        assert len(done) == 209 and c not in done and failed[0].startswith(f"{name} (OSError before training"), failed
        second.unlink()
        assert "with RETRY" in aborts(le.load_nlp, t4)
        first.unlink()
        assert "resubmit their jobs" in aborts(le.load_nlp, t4)
        (t4 / name).write_text(saved)
        only = error(DET_LINE, 3)
        assert "determinism error; the campaign needs an amendment" in aborts(le.load_nlp, t4)
        only.unlink()
        for key, new in {"lr": 1.5e-5, "gpu": "Tesla P100", "train_fingerprint": "g", "val_idx_md5": "x"}.items():
            put(t4 / name, json.loads(saved) | {key: new})
            assert f"{name}: {key} " in aborts(le.load_nlp, t4), key
        put(t4 / name, json.loads(saved))
        put(t4 / name.replace("_s1.json", "_s7.json"), json.loads(saved))
        assert "1 runs outside the grid" in aborts(le.load_nlp, t4)


def nlp_fixture(root: Path) -> tuple[list[str], list[tuple]]:
    nlp_campaign(root)
    d1t.write_values(root / "v.tsv")
    order = [pg.MODELS[2], *(m for m in pg.MODELS if m != pg.MODELS[2])]
    (root / "s.jsonl").write_text("\n".join(json.dumps(
        {"estimator": e, "task": s[0], "pooling": s[1], "seed": k, "model": m, "score": v,
         "score_direction": "higher_is_better"}) for (e, *s), by in d1t.scores(order).items()
        for k, x in by.items() for m, v in x.items()))
    values, collapsed = d1.load_values(root / "v.tsv")
    sc, published = le.t4e.load_scores(str(root / "s.jsonl")), le.t4e.load_gold()
    fixed = b9.at_rate(values, b9.REF, b9.SEEDS)
    noise = b9.compare_all(fixed, b9.at_rate(values, b9.REF, b9.NOISE_SEEDS))
    tuned = {s: {m: b9.tune(values[s][m]) for m in b9.MODELS} for s in b9.SETTINGS}
    gold = b9.tuned_gold(tuned)
    recs = b9.rankings(sc, published, {s: {m: published[s][m]["tuned"] for m in b9.MODELS} for s in b9.SETTINGS})
    cells, _ = d1.golds(values)
    rows = [r for g in d1.GOLDS for r in d1.d1_rows(g, cells[g], sc, collapsed)]
    pins = results_file(root / "recorded.md", {
        "14.1": d1t.ROWS, "14.25": b9.outcome2(values, tuned, gold, fixed, noise) + b9.outcome3(sc, published, recs, fixed, gold),
        "14.26": d1.report(rows, d1.summaries(rows, cells), d1t.ROWS)})
    args = ["nlp", "--values", str(root / "v.tsv"), "--t4", str(root), "--scores", str(root / "s.jsonl"), "--results",
            str(root / "recorded.md"), "--gate", gate_file(root / "gate.md"), "--out", str(root / "r.md"), "--code_root", str(REPO)]
    return args, [(le, "SECTIONS", le.SECTIONS | pins), (d1, "VALUES_MD5", pg.md5(root / "v.tsv")),
                  (b9, "SCORES_MD5", pg.md5(root / "s.jsonl")),
                  (d1, "ROWS_MD5", hashlib.md5("\n".join(d1t.ROWS).encode()).hexdigest())]


def test_nlp_report() -> None:
    with tempfile.TemporaryDirectory() as td, quick():
        root = Path(td)
        args, pins = nlp_fixture(root)
        with patched(*pins):
            quiet(le.main, args)
            other = [x.replace("r.md", "r2.md") for x in args]
            with patched((sn, "MARGIN", {"KT": 0.001, "vision": 5.0})):
                assert "three-rate lines are not in RESULTS.md 14.26" in aborts(le.main, other)
            (root / "recorded.md").write_text((root / "recorded.md").read_text().replace("##### Outcome 2", "##### Outcome 9", 1))
            assert "RESULTS.md 14.25 has md5" in aborts(le.main, other)
        text = (root / "r.md").read_text()
        rows = (root / "r_values.tsv").read_text().splitlines()
    assert chr(0x2014) not in text and "GATE: pass (x)" in text
    assert "- Ranking changes at 5e-6: 3 of 10 settings (mnli cls, qnli cls, qnli mean)" in text
    assert "- Leave-one-seed-out choices: 5e-6 42, 1.5e-5 168, 5e-5 0, 1.5e-4 0 (of 210)." in text
    assert "| hscore | -0.3571 [" in text and "| (c) tuned | hscore | gap_frozen_minus_tuned |  | +0.2893 [" in text
    assert "| qnli | 5e-6 42, 1.5e-5 0, 5e-5 0, 1.5e-4 0 (of 42) | 5e-6 14, 1.5e-5 0, 5e-5 0, 1.5e-4 0 (of 14) |" in text
    assert "42 of 210 choices are at 5e-6, the new lowest rate, below one half" in text
    first, last = (pg.MODELS[i].split("/")[-1] for i in (0, -1))
    assert f"| qnli cls | {first} | {last} | -1.0000 | -1.0000 | no |\n" in text
    assert "| three-rate | hscore | gap_frozen_minus_tuned |" in text and "| (c) tuned | hscore | gap_frozen_minus_tuned |" in text
    assert "- Gap rule (H-score): " in text and "Change caused by the new rate" in text
    assert "- Reversed gaps on the four-rate gold (interval wholly below zero): none." in text
    assert "## Outcome 6: run health" in text and "## Outcome 5" not in text
    assert "| three-rate | hscore | 30 |" in text and "| (c) tuned | hscore | 30 |" in text
    assert "| mnli cls | 1 of 21 |" in text and "| all | 1 of 210 |" in text and "undertrained rather than collapsed" in text
    assert "- Failed runs at 5e-6: 0." in text and f"at 5e-6: {210 * 102.05 / 3600:.2f} hours." in text
    assert len(rows) == 211 and rows[0].split("\t")[:5] == list(pg.Cell._fields)


def test_recorded_text_is_pinned_and_replaced_by_the_correction() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "recorded.md"
        pins = results_file(path, {"14.11": ["| logme | gap | old |", "| hscore | gap | same |", "- x."],
                                   "15.9": [f"{le.CORRECTED}| logme | gap | new |`"]})
        text = path.read_text()
        with patched((le, "SECTIONS", pins)):
            have = le.corrected(le.section(text, "14.11"), le.section(text, "15.9"))
            assert "has md5" in aborts(le.section, text.replace("same", "other"), "14.11")
    assert le.reproduce(["| logme | gap | new |", "| hscore | gap | same |", "- x.", "text"], have, "14.11").startswith("3 ")
    for bad in (["| logme | gap | old |"], ["- y."], ["text"]):
        assert "are not in RESULTS.md 14.11" in aborts(le.reproduce, bad, have, "14.11")
    assert "no corrected" in aborts(le.corrected, have, ["x"])
    results = (REPO / "RESULTS.md").read_text()
    assert all(le.section(results, n) for n in le.SECTIONS)
    fixed = le.corrected(le.section(results, "14.11"), le.section(results, "15.9"))
    assert sum(x.startswith("| logme | gap | +0.2806 [+0.1412, +0.4371]") for x in fixed) == 1
    assert not any("+0.2806 [+0.1412, +0.4388]" in x for x in fixed if x.startswith("| logme | gap |"))


def test_gate_report_must_pass() -> None:
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "gate.md"
        gate_file(path)
        assert le.gate_lines(path)[2:] == ["- Rerun minus recorded, test AUC: mean +0.00010 over 7 sources, within 0.001.",
                                           "- GATE: pass (x)"]
        path.write_text("GATE: FAIL (x)\n")
        assert "no line" in aborts(le.gate_lines, path)


def test_every_imported_module_is_pinned() -> None:
    script = ("import sys; from pathlib import Path; import analysis.paperB_c4_lower_edge; root = Path.cwd(); "
              "files = [Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None)]; "
              "print(*[f.relative_to(root).as_posix() for f in files if root in f.parents and f.stat().st_size], "
              "sep='\\n')")
    loaded = subprocess.run([sys.executable, "-c", script], cwd=REPO, env={**os.environ, "PYTHONPATH": "."},
                            capture_output=True, text=True, check=True).stdout.split()
    assert set(loaded) - set(le.PINNED) == {"analysis/paperB_c4_lower_edge.py"}, loaded
    pg.check_pins({REPO / k: v for k, v in le.PINNED.items()})


if __name__ == "__main__":
    run_tests(globals())
