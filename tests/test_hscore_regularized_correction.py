from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import random
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from analysis import evaluate_estimators as ee
from analysis import hscore_regularized_correction as hrc
from analysis import regret_compute as rc
from analysis import selective_trust as stl
from src.estimators.hscore import hscore
from src.estimators.hscore_regularized import hscore_regularized

SOURCES = ("algebra2005", "algebra2006", "assist2009", "bridge2006")
SEEDS = (42, 1, 2)
BOOTS = 200


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        assert str(e).startswith("ABORT"), e
        return str(e)
    raise AssertionError("no abort")


def write_tsv(p: Path, rows: list[dict]) -> Path:
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return p


def kt_record(t: str, seed: int, cand: str, est: str, score: float, alpha: float) -> dict:
    name = cand if cand == "scratch" else f"edubert_{cand[4:]}_pretrain_full_encoder.pt"
    return {"estimator": est, "target": t, "seed": seed, "candidate": name, "score": score,
            "metadata": {"target_budget": "n3000"}, "feature_extraction_time": 1.5,
            "scoring_time": 0.25, "peak_memory_mb": 100.0,
            "uncertainty_signals": {"shrinkage": alpha}}


def kt_fixture(d: Path) -> tuple[Path, Path, list[Path]]:
    rng = random.Random(7)
    cands = ("scratch", *(f"src:{s}" for s in SOURCES))
    ex, gold, paths = [], [], []
    for t in hrc.TARGETS:
        for c in cands:
            base = rng.uniform(0.70, 0.80)
            for s in SEEDS:
                ex.append({"run_id": f"{t}_{c}_{s}", "log_file": "x.log", "track": "B",
                           "metric": "test_auc", "target_dataset": t, "budget": "n3000",
                           "candidate": c, "finetune_seed": s,
                           "value": f"{base + rng.uniform(-0.01, 0.01):.6f}",
                           "valid_for_primary_analysis": "yes"})
            gold.append({"track": "B", "target": t, "budget": "n3000", "candidate": c,
                         "transfer_sign": "negative" if c == "src:bridge2006" else "spans zero"})
        lines = []
        for s in SEEDS:
            for c in cands:
                score, alpha = rng.uniform(0.0, 10.0), rng.uniform(0.0, 1.0)
                lines += [kt_record(t, s, c, hrc.KT_PLAIN, score, 0.0),
                          kt_record(t, s, c, hrc.KT_SHRUNK, score, alpha)]
        p = d / f"tg1_task2_kt_{t}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in lines))
        paths.append(p)
    return write_tsv(d / "executions.tsv", ex), write_tsv(d / "gold_cells.tsv", gold), paths


@contextlib.contextmanager
def small_boots():
    was = hrc.BOOTS
    hrc.BOOTS = BOOTS
    try:
        yield
    finally:
        hrc.BOOTS = was


def test_conversion_equals_regularized_estimator() -> None:
    rng = np.random.default_rng(5)
    y = rng.integers(0, 3, size=80)
    f = rng.normal(size=(80, 12)) + 0.6 * np.eye(3, 12)[y]
    old, info = hscore(f, y, shrink=True)
    new, _ = hscore_regularized(f, y)
    assert 0.0 < info["shrinkage"] < 1.0
    assert hrc.regularize(old, info["shrinkage"]) == new
    assert hrc.regularize(3.0, 1.0) == 0.0 and hrc.regularize(3.0, 0.0) == 3.0


def test_convert_changes_only_shrunk_scores() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        recs = [{"task": "t", "seed": 42, "model": "m", "estimator": "hscore_shrunk", "score": 2.0,
                 "n": 10, "dim": 5, "seconds": 0.1, "info": {"rank": 5, "shrinkage": 0.25}},
                {"task": "t", "seed": 42, "model": "m", "estimator": "logme", "score": 7.0}]
        other = json.dumps(recs[1], separators=(",", ":"))
        src = d / "qt_scores.jsonl"
        src.write_text(json.dumps(recs[0]) + "\n" + other + "\n")
        dst = d / "conv" / "qt_scores_regularized.jsonl"
        assert hrc.convert(src, dst, "hscore_shrunk") == 1
        got = dst.read_text().splitlines()
        assert json.loads(got[0]) == {**recs[0], "score": 1.5}
        assert got[1] == other
        assert "refusing to overwrite" in aborts(lambda: hrc.convert(src, dst, "hscore_shrunk"))
        bad = d / "bad.jsonl"
        bad.write_text(json.dumps(recs[0], separators=(",", ":")) + "\n")
        assert "re-serialize" in aborts(lambda: hrc.convert(bad, d / "x.jsonl", "hscore_shrunk"))


def test_alpha_checks() -> None:
    def rec(alpha, score=1.0) -> dict:
        return {"task": "t", "seed": 1, "model": "m", "estimator": "hscore_shrunk", "score": score,
                "info": {"shrinkage": alpha}}
    assert hrc.check_alpha([rec(0.0), rec(0.5), rec(1.0), rec(1)], 4) == 2
    kt = kt_record("junyi", 42, "scratch", hrc.KT_SHRUNK, 2.0, 1.0)
    assert hrc.check_alpha([kt], 1) == 1
    for bad in (math.nan, -0.1, 1.1, math.inf, True, "0.5", None):
        assert "shrinkage" in aborts(lambda bad=bad: hrc.check_alpha([rec(bad)], 1))
    assert "score" in aborts(lambda: hrc.check_alpha([rec(0.5, math.inf)], 1))
    assert "no stored shrinkage" in aborts(lambda: hrc.check_alpha([{"estimator": "x",
                                                                       "score": 1.0}], 1))
    assert "no stored shrinkage" in aborts(lambda: hrc.check_alpha(
        [{"score": 1.0, "uncertainty_signals": {}}], 1))


def test_wrong_count_aborts() -> None:
    recs = [{"score": 1.0, "info": {"shrinkage": 0.1}}] * 3
    assert "3 shrunk records, expected 4" in aborts(lambda: hrc.check_alpha(recs, 4))


def test_wrong_md5_aborts() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "f.txt"
        p.write_text("x\n")
        h = hashlib.md5(b"x\n").hexdigest()
        assert hrc.pin(p, h, "input") == f"{p} {h}"
        assert "expected" in aborts(lambda: hrc.pin(p, "0" * 32, "input"))
        assert "does not exist" in aborts(lambda: hrc.pin(Path(td) / "no", h, "input"))


def test_code_pins_hold() -> None:
    code = hrc.check_code()
    assert len(code) == len(hrc.MODULES) + 1 and code[-1].endswith("(this script)")


def test_main_wrong_input_md5_aborts() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _, _, paths = kt_fixture(d)
        msg = aborts(lambda: hrc.main(["--out-dir", str(d / "out"), "--kt-scores",
                                       *map(str, paths)]))
        assert "input" in msg and "expected" in msg, msg
        assert not (d / "out").exists()


def test_main_refuses_existing_out_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        assert "refusing to overwrite" in aborts(lambda: hrc.main(["--out-dir", td]))


def test_top1_ties_to_name() -> None:
    assert hrc.top1({"b": 1.0, "a": 1.0, "c": 0.5}) == "a"
    assert hrc.top1({"b": 2.0, "a": 1.0}) == "b"
    assert hrc.top1({"z": 0.0, "y": 0.0}) == "y"


def test_order_stats() -> None:
    flip = {"a": (10.0, 0.5), "b": (8.0, 0.0)}
    same = {"a": (10.0, 0.1), "b": (1.0, 0.1), "c": (5.0, 0.1)}
    tie = {"a": (2.0, 0.5), "b": (1.0, 0.0), "c": (3.0, 0.0)}
    zero = {"a": (1.0, 1.0), "b": (2.0, 1.0)}
    s = hrc.order_stats([flip, same, tie, zero])
    assert s["n"] == 4
    assert s["top1_changes"] == 2
    assert s["undefined"] == 1 and s["below_1"] == 2
    assert abs(s["rho_min"] - -1.0) < 1e-12
    assert abs(s["rho_mean"] - (-1.0 + 1.0 + math.sqrt(3) / 2) / 3) < 1e-12
    assert s["spread_median"] == 0.25 and s["spread_max"] == 0.5


def test_spearman_between_forms_uses_average_ranks() -> None:
    a = {"a": 2.0, "b": 1.0, "c": 3.0}
    b = {c: hrc.regularize(*v) for c, v in {"a": (2.0, 0.5), "b": (1.0, 0.0),
                                             "c": (3.0, 0.0)}.items()}
    assert abs(ee.spearman(a, b) - math.sqrt(3) / 2) < 1e-12


def test_alpha_spread() -> None:
    s = hrc.order_stats([{"a": (1.0, 0.2), "b": (2.0, 0.9)}, {"a": (1.0, 0.3), "b": (2.0, 0.3)},
                         {"a": (1.0, 0.0), "b": (2.0, 0.1), "c": (3.0, 0.4)}])
    assert abs(s["spread_max"] - 0.7) < 1e-12 and abs(s["spread_median"] - 0.4) < 1e-12


def test_kt_rankings_views() -> None:
    with tempfile.TemporaryDirectory() as td:
        _, _, paths = kt_fixture(Path(td))
        r = hrc.kt_rankings(paths)
        assert [len(r[k]) for k in ("KT pretrained", "KT practical", "KT foreign")] == [21] * 3
        assert all("scratch" in rk for rk in r["KT practical"])
        assert not any("scratch" in rk for rk in r["KT pretrained"] + r["KT foreign"])
        assert sorted(r["KT foreign"][0]) == ["src:algebra2006", "src:assist2009",
                                              "src:bridge2006"]
        assert len(r["KT foreign"][-1]) == 4
        p = Path(td) / "odd.jsonl"
        p.write_text(json.dumps(kt_record("junyi", 1, "scratch", hrc.KT_SHRUNK, 1.0, 0.1)
                                | {"candidate": "other.pt"}) + "\n")
        assert "unknown candidate" in aborts(lambda: hrc.kt_rankings([p]))


def test_kt_eval_reproduces_evaluate_estimators() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        ex, _, paths = kt_fixture(d)
        for s in SOURCES:
            (d / "processed" / s).mkdir(parents=True)
            (d / "processed" / s / "splits.json").write_text(json.dumps({"train": [1, 2, 3]}))
        argv = sys.argv
        sys.argv = ["evaluate_estimators.py", "--executions", str(ex), "--scores",
                    *map(str, paths), "--boots", str(BOOTS), "--out-prefix", str(d / "ee"),
                    "--processed-root", str(d / "processed")]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ee.main()
        finally:
            sys.argv = argv
        hrc.kt_eval(ex, paths, d / "mine", hrc.MARGIN, BOOTS)
        ests = (hrc.KT_PLAIN, hrc.KT_SHRUNK)
        assert hrc.same_rows(d / "mine_summary.tsv", d / "ee_summary.tsv",
                             ("estimator", "track", "view"), ests, "summary") == 4
        assert hrc.same_rows(d / "mine_cells.tsv", d / "ee_cells.tsv",
                             ("estimator", "track", "target", "budget", "seed", "view"), ests,
                             "cells") == 84


def test_same_rows_aborts_on_failed_reproduction() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        rows = [{"estimator": "e", "view": "v", "rho": "0.5"}, {"estimator": "f", "view": "v",
                                                                 "rho": "0.1"}]
        a = write_tsv(d / "a.tsv", rows)
        assert hrc.same_rows(a, write_tsv(d / "b.tsv", [rows[0], {**rows[1], "rho": "9"}]),
                             ("estimator", "view"), ("e",), "x") == 1
        msg = aborts(lambda: hrc.same_rows(a, write_tsv(d / "c.tsv", [{**rows[0], "rho": "0.6"}]),
                                           ("estimator", "view"), ("e",), "x"))
        assert msg.startswith("ABORT: reproduction failed: x"), msg
        assert "reproduction failed" in aborts(lambda: hrc.same_rows(
            a, write_tsv(d / "e.tsv", [rows[1]]), ("estimator", "view"), ("e",), "x"))
        assert "reproduction failed" in aborts(lambda: hrc.same_rows(
            a, write_tsv(d / "f.tsv", [rows[0], {**rows[0], "view": "w"}]),
            ("estimator", "view"), ("e",), "x"))


def test_run_kt_end_to_end_on_both_forms() -> None:
    with tempfile.TemporaryDirectory() as td, small_boots():
        d = Path(td)
        ex, gold, paths = kt_fixture(d)
        a = argparse.Namespace(executions=str(ex), gold_cells=str(gold))
        for sub in ("rep", "reg"):
            (d / sub / "logs").mkdir(parents=True)
        rep = hrc.run_kt(a, paths, d / "rep")
        assert rep["12.3"][0].startswith("pretrained view: same pick as hscore_kt_causal 21/21;")
        assert rep["12.3"][1].startswith("practical view: same pick as hscore_kt_causal 21/21;")
        assert rep["12.7"][0].startswith(f"| {hrc.KT_SHRUNK} | 21 | ")
        assert rep["12.7"][1].startswith("foreign-view maximum regret ")
        assert [x.split(" | ")[2] for x in rep["15.1"]] == ["practical", "pretrained", "foreign"]
        conv = [d / "conv" / f"{p.stem}_regularized.jsonl" for p in paths]
        assert sum(hrc.convert(p, q, hrc.KT_SHRUNK) for p, q in zip(paths, conv,
                                                                    strict=True)) == 105
        reg = hrc.run_kt(a, conv, d / "reg")
        s = hrc.order_stats(hrc.kt_rankings(paths)["KT pretrained"])
        assert s["top1_changes"] > 0
        assert f"same pick as hscore_kt_causal {21 - s['top1_changes']}/21;" in reg["12.3"][0]
        recs = {(r["target"], r["seed"], r["candidate"]): (r["score"], hrc.alpha_of(r))
                for r in hrc.shrunk(paths, hrc.KT_SHRUNK)}
        for r in hrc.tsv(d / "reg" / "estimators_cells.tsv"):
            if r["estimator"] != hrc.KT_SHRUNK or r["view"] != "pretrained":
                continue
            sc = {f"src:{s}": hrc.regularize(*recs[(r["target"], int(r["seed"]),
                                                    f"edubert_{s}_pretrain_full_encoder.pt")])
                  for s in SOURCES}
            assert r["choice"] == hrc.top1(sc), r


def test_signs_abort_without_gold_row() -> None:
    stats = {("B", t, "n3000"): {"scratch": {"transfer_sign": ""}} for t in hrc.TARGETS}
    with tempfile.TemporaryDirectory() as td:
        g = write_tsv(Path(td) / "g.tsv", [{"track": "B", "target": "junyi", "budget": "n3000",
                                            "candidate": "scratch", "transfer_sign": ""}])
        assert "gold_cells.tsv has no row" in aborts(lambda: hrc.signs(stats, g))
        assert "no Track B n3000 cell" in aborts(lambda: hrc.signs({}, g))


def test_converted_pins_restore_state() -> None:
    pins, t0 = dict(stl.PINS), dict(stl.EXPECTED_T0["quicktune"])
    new = {1: (2, "nan")}
    with hrc.converted_pins("qt_scores_regularized.jsonl", "a" * 32, new):
        assert "qt_scores.jsonl" not in stl.PINS
        assert stl.PINS["qt_scores_regularized.jsonl"] == "a" * 32
        assert stl.EXPECTED_T0["quicktune"] == new
    assert stl.PINS == pins and stl.EXPECTED_T0["quicktune"] == t0
    try:
        with hrc.converted_pins("q.jsonl", "b" * 32, new):
            raise SystemExit("ABORT: inner")
    except SystemExit:
        pass
    assert stl.PINS == pins and stl.EXPECTED_T0["quicktune"] == t0


def test_abstain_rows() -> None:
    rows = [{"benchmark": "quicktune", "method": "warning, abstain", "param": f"epoch {k}",
             "chosen": str(k % 4), "regret": "nan" if k == 2 else str(k / 3)}
            for k in rc.BUDGETS["quicktune"]]
    rows.append({"benchmark": "studentbert", "method": "warning, abstain", "param": "epoch 99",
                 "chosen": "1", "regret": "0.1"})
    with tempfile.TemporaryDirectory() as td:
        got = hrc.abstain_rows(write_tsv(Path(td) / "r.tsv", rows))
        assert got[1] == (1, "0.33") and got[2] == (2, "nan") and got[50] == (2, "16.67")
        assert sorted(got) == sorted(rc.BUDGETS["quicktune"])
        assert "abstention rows" in aborts(lambda: hrc.abstain_rows(
            write_tsv(Path(td) / "s.tsv", rows[1:])))


def test_check_qt_repro() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        rep = d / "rep"
        rep.mkdir()
        (rep / "t.tsv").write_text("a\n")
        (rep / "qt_diagnostics.txt").write_text("diag\n")
        (d / "diag.log").write_text("diag\n\n")
        (d / "qml.tsv").write_text("variant\testimator\nraw\tA\nother\tB\n")
        (rep / "qt_model_level_raw.tsv").write_text("variant\testimator\nraw\tA\n")
        a = argparse.Namespace(qt_diagnostics_log=str(d / "diag.log"),
                               qt_model_level=str(d / "qml.tsv"))
        cells = [(c, float(s), x) for c, (s, x) in hrc.PC5.items()]
        was = hrc.REPRO
        try:
            hrc.REPRO = {"t.tsv": hashlib.md5(b"a\n").hexdigest()}
            assert len(hrc.check_qt_repro(a, rep, cells)) == 4
            bad = [*cells[:-1], ("C10", 0.62, Fraction(1, 2))]
            assert "PC-5 C10" in aborts(lambda: hrc.check_qt_repro(a, rep, bad))
            assert "PC-5 C4" in aborts(lambda: hrc.check_qt_repro(a, rep, [("C4", None, None)]))
            (rep / "qt_model_level_raw.tsv").write_text("variant\testimator\nraw\tZ\n")
            assert "raw rows differ" in aborts(lambda: hrc.check_qt_repro(a, rep, cells))
            (rep / "qt_diagnostics.txt").write_text("other\n")
            assert "qt_diagnostics" in aborts(lambda: hrc.check_qt_repro(a, rep, cells))
            hrc.REPRO = {"t.tsv": "0" * 32}
            msg = aborts(lambda: hrc.check_qt_repro(a, rep, cells))
            assert msg.startswith("ABORT: reproduction failed: t.tsv"), msg
        finally:
            hrc.REPRO = was


def test_changed_values_and_zero_changes() -> None:
    pairs = [("rho +0.5238; top-1 11/21; n 7; CI [-0.10, +0.20]",
              "rho +0.4000; top-1 10/21; n 8; CI [+0.05, +0.20]")]
    assert hrc.changed_values(pairs) == {"+0.5238", "11/21", "-0.10", "7"}
    assert hrc.changed_values([("(90 recommendations, 85 overtaken)",
                                "(90 recommendations, 84 overtaken)")]) == {"85"}
    assert hrc.changed_values([("a 1.25 b", "a 1.25 b 3.5")]) == set()
    assert hrc.changed_values([("a 1.25 b 3.75", "a 1.25")]) == {"3.75"}
    z = hrc.zero_changes(pairs)
    assert len(z) == 1 and z[0].startswith("interval includes zero [True] -> [False]")
    assert hrc.zero_changes([("[0.10, 0.20]", "[0.05, 0.30]")]) == []


def test_line_pairs() -> None:
    assert hrc.line_pairs(["a", "b", "c"], ["a", "x", "c"]) == [("b", "x")]
    assert hrc.line_pairs(["a", "b"], ["a", "b", "c"]) == [("", "c")]
    assert hrc.line_pairs(["a", "b"], ["a", "b"]) == []


def test_section_and_quoted() -> None:
    lines = ["# Top", "### 12.3 Title", "rho was +0.5238 here", "| +0.5238 | table |",
             "about 0.524 overall", "11 of 21 rankings", "value 10.5238 and 0.52381 not",
             "#### sub", "-0.5238 counts too? no, sign differs", "### 12.4 next", "+0.5238 outside"]
    sec = hrc.section(lines, "### 12.3 ")
    assert sec[0] == (2, "### 12.3 Title") and sec[-1][0] == 9
    hits = hrc.quoted(lines, ("### 12.3 ",), {"+0.5238", "11/21"})
    assert sorted(hits) == [3, 5, 6], hits
    assert hits[6][1] == ["11/21"]
    assert "0.5238" in hrc.variants("+0.5238") and "0.524" in hrc.variants("+0.5238")
    assert "-0.524" in hrc.variants("-0.5238")
    assert {"0.5238", "0.524"} <= hrc.variants("-0.5238")
    assert {"21 of 21", "all 21"} <= hrc.variants("21/21")
    assert "all 21" not in hrc.variants("11/21")
    more = ["### 12.3 T", "overtaken on 85 of 90", "rho 5.2 only", "in all 21 rankings",
            "drop -0.10 here", "drop 0.10 there", "### 12.4 n"]
    hits = hrc.quoted(more, ("### 12.3 ",), {"85", "5", "21/21", "-0.10"})
    assert sorted(hits) == [2, 4, 5, 6], hits
    assert "expected 1" in aborts(lambda: hrc.section(lines + ["### 12.3 again"], "### 12.3 "))
    assert "has 0 headings" in aborts(lambda: hrc.section(lines, "### 12.9 "))


def test_table_heads_and_listed() -> None:
    for name, sets, heads in hrc.TABLES:
        extra = hrc.KT_X if sets[0].startswith("KT") else hrc.QT_X
        assert set(extra) <= set(heads), name
    assert "### 15.2 " in dict((n, h) for n, _, h in hrc.TABLES)[
        "15.2 PC-5 cells C4 to C6, C8 to C10"]
    listed = [n for n, _, _ in hrc.TABLES if n.split()[0] in hrc.LISTED]
    assert listed == ["12.3 (pretrained and practical views)", "12.7 foreign-source view",
                      "15.1 PB-1 negative picks", "12.26 raw rows"], listed


def test_check_123() -> None:
    res = ["### 12.3 T", "| hscore | 21 | +0.5221 |",
           "hscore_shrunk makes the same pick as hscore in all 21 rankings (top-1 11/21, tied with",
           "best 14/21, regret 0.0012 / 0.0103) at rho +0.5238; more.", "### 12.4 n"]
    rec = ("pretrained view: same pick as hscore_kt_causal 21/21; rho +0.5238; top-1 11/21; "
           "tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0")
    assert "pretrained-view values equal" in hrc.check_123(rec, res)
    for bad in (rec.replace("top-1 11/21", "top-1 10/21"), rec.replace("21/21", "20/21")):
        assert "12.3 text lacks" in aborts(lambda bad=bad: hrc.check_123(bad, res))
    assert "12.3 text lacks" in aborts(lambda: hrc.check_123(rec, res[:2] + res[3:]))


def test_pin_prefix() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "R.md"
        p.write_bytes(b"recorded\nappended later\n")
        h = hashlib.md5(b"recorded\n").hexdigest()
        assert f"first 9 bytes {h}" in hrc.pin_prefix(p, 9, h)
        p.write_bytes(b"Recorded\nappended later\n")
        assert "first 9 bytes md5" in aborts(lambda: hrc.pin_prefix(p, 9, h))


def test_reading_rules() -> None:
    flip = {"top1_changes": 1, "below_1": 1}
    order = {"top1_changes": 0, "below_1": 2}
    none = {"top1_changes": 0, "below_1": 0}
    assert hrc.reading([none, flip], 3) == "picks change"
    assert hrc.reading([order, none], 3) == "order changes, picks do not"
    assert hrc.reading([none], 0) == "unchanged"
    assert hrc.reading([none], 2).startswith("UNCLASSIFIED")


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
