from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import math
import tempfile
from fractions import Fraction
from pathlib import Path

from analysis import paperB_b9_nlp_lr_sweep as b9
from analysis import paperB_b9_pilot_gate as pg
from analysis import paperB_stats as pb
from analysis import paperB_stats_b9 as d1
from tests.test_paperB_b9_pilot_gate import run_tests

REPO = Path(__file__).resolve().parents[1]
LOW, REF, TOP = pg.RATES
FIXED, TUNED = d1.GOLDS
RTE = ("rte", "cls")
A, B, C = pg.MODELS[:3]
F = Fraction
ROWS = ["| NLP | hscore | 30 | 20 | 0 | 8 | x | y | 0.1 |", "| NLP | hscore, without copied-SD rows | | 18 | 0 | 6 | | | |",
        "| NLP | logme | 30 | 17 | 3 | 8 | x | y | 0.1 |", "| NLP | logme, without copied-SD rows | | 14 | 3 | 5 | | | |"]


def count(c: pg.Cell) -> int:
    i = pg.MODELS.index(c.model)
    if c.task == "rte" and c.model == A:
        return {LOW: 900, REF: 100 if c.seed == 42 else 880, TOP: 90}[c.rate]
    return 800 + 10 * i + c.seed % 5 * (i % 3) + {LOW: 5, REF: 0, TOP: -300}[c.rate]


def write_values(path: Path, change=None) -> None:
    rows = [{**c._asdict(), "correct": count(c), "n_val": 1000, "val_majority": 0.5,
             "collapsed": int(count(c) <= 500), "status": "finished"} for c in pg.GRID.values()]
    if change:
        change(rows)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(order: list[str]) -> dict:
    return {(e, *s): {k: {m: -order.index(m) for m in pg.MODELS} for k in pg.SEEDS} for e in b9.EST for s in b9.SETTINGS}


def cells(rte: dict[str, tuple], rate: str = REF) -> dict:
    flat = {m: {k: (F(50), rate) for k in pg.SEEDS} for m in pg.MODELS}
    top = {**flat, A: {k: (F(60), rate) for k in pg.SEEDS}}
    out = {s: top for s in b9.SETTINGS}
    out[RTE] = flat | {m: {k: (F(v), rate) for k, v in zip(pg.SEEDS, x, strict=True)} for m, x in rte.items()}
    return out


def rte_rows(rte: dict[str, tuple], collapsed: set | None = None) -> list[dict]:
    by = cells(rte)
    rows = d1.d1_rows(FIXED, by, scores([A, *pg.MODELS[1:]]), collapsed or set())
    assert len(rows) == 60 and all(r["regret"] == 0 for r in rows if r["setting"] != RTE)
    return [r for r in rows if r["setting"] == RTE and r["estimator"] == "hscore"]


@contextlib.contextmanager
def patched(**new: object):
    saved = {k: getattr(d1, k) for k in new}
    for k, v in new.items():
        setattr(d1, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(d1, k, v)


def expected(td: Path) -> dict:
    values, collapsed = d1.load_values(td / "v.tsv")
    by, choices = d1.golds(values)
    sc = d1.t4e.load_scores(str(td / "s.jsonl"))
    summ = d1.summaries([r for g in d1.GOLDS for r in d1.d1_rows(g, by[g], sc, collapsed)], by)
    recorded = {}
    for g in d1.GOLDS:
        gold = {s: {m: (d1.mean(c), F(0)) for m, c in x.items()} for s, x in by[g].items()}
        recs = b9.rankings(sc, b9.t4e.load_gold(), gold)
        for e in b9.EST:
            recorded[(g, e)] = pb.cell(b9.summarize(b9.of(recs, e), "regret"), "0.01")
    assert recorded == {(x["unit"], x["estimator"]): pb.cell(x["regret"], "0.01") for x in summ}
    return {"RECORDED": recorded, "CHOICES": b9.rate_counts(choices)}


def run(change=None, rows=None, **new: object) -> tuple[str, str, list[dict]]:
    with tempfile.TemporaryDirectory() as t:
        td = Path(t)
        write_values(td / "v.tsv")
        order = [pg.MODELS[2], *(m for m in pg.MODELS if m != pg.MODELS[2])]
        (td / "s.jsonl").write_text("\n".join(json.dumps(
            {"estimator": e, "task": s[0], "pooling": s[1], "seed": k, "model": m, "score": v,
             "score_direction": "higher_is_better"}) for (e, *s), by in scores(order).items()
            for k, x in by.items() for m, v in x.items()))
        (td / "recorded.md").write_text("x\n### 14.1 D1\n" + "\n".join(ROWS) + "\n### 14.2 D2\n" + ROWS[0] + "\n")
        pins = expected(td)
        write_values(td / "v.tsv", rows)
        pins["ROWS_MD5"] = hashlib.md5("\n".join(ROWS).encode()).hexdigest()
        pins |= {"VALUES_MD5": pg.md5(td / "v.tsv"), "SCORES_MD5": pg.md5(td / "s.jsonl")}
        if change:
            change(td)
        code = ""
        with patched(**(pins | new)), contextlib.redirect_stdout(io.StringIO()):
            try:
                d1.main(["--values", str(td / "v.tsv"), "--scores", str(td / "s.jsonl"), "--results", str(td / "recorded.md"),
                         "--out", str(td / "r.md"), "--code_root", str(REPO)])
            except SystemExit as e:
                code = str(e)
                assert code.startswith("ABORT"), code
        text = (td / "r.md").read_text() if (td / "r.md").exists() else ""
        table = []
        if not code:
            with (td / "r_failures.tsv").open() as fh:
                table = list(csv.DictReader(fh, delimiter="\t"))
        return text, code, table


def test_row_math() -> None:
    rows = rte_rows({A: (60, 62, 64), B: (65, 63, 73)})
    assert [r["seed"] for r in rows] == list(pg.SEEDS)
    for r in rows:
        assert (r["pick"], r["best"], r["regret"], r["wins"], r["seeds"], r["tied"]) == (A, B, 5.0, 3, 3, 0)
        assert math.isclose(r["sd"], math.sqrt((4 + 28) / 2)) and math.isclose(r["ratio"], 5 / 4)
        assert math.isclose(r["sd_diff"], 4.0) and math.isclose(r["ratio_diff"], 5 / 4)
    assert rte_rows({A: (60, 62, 64), B: (59, 63, 73)})[0]["wins"] == 2


def test_equal_row_lead_has_no_paired_ratio() -> None:
    row = rte_rows({A: [F(100 * k, 277) for k in (213, 207, 154)], B: [F(100 * k, 277) for k in (237, 231, 178)]})[0]
    assert row["sd_diff"] == 0 and math.isnan(row["ratio_diff"]) and 0.7 < row["ratio"] < 0.8 and row["wins"] == 3


def by_hand(spread: int, best: dict[tuple, tuple]) -> dict:
    def seeds(x: tuple) -> dict:
        return {k: (F(v), REF) for k, v in zip(pg.SEEDS, x, strict=True)}

    flat = {m: seeds((40, 40 + spread, 40 + 2 * spread)) for m in pg.MODELS}
    out = {s: {**flat, A: seeds((70, 70 + spread, 70 + 2 * spread))} for s in b9.SETTINGS}
    return out | {s: {**flat, A: seeds(a), B: seeds(b)} for s, (a, b) in best.items()}


def test_report_lines() -> None:
    share = tuple(F(100 * k, 277) for k in (213, 207, 217, 225, 219, 229))
    tied = ((60, 62, 64), (60, 62, F(643, 10)))
    by = {FIXED: by_hand(1, {RTE: ((60, 62, 64), (65, 63, 76)), ("qnli", "cls"): ((60, 60, 60), (61, 61, 61)),
                             ("qnli", "mean"): tied, ("mnli", "cls"): tied, ("airline", "cls"): (share[:3], share[3:])}),
          TUNED: by_hand(3, {RTE: ((60, 62, 64), (59, 63, 73))})}
    rows = [r for g in d1.GOLDS for r in d1.d1_rows(g, by[g], scores(list(pg.MODELS)), {pg.Cell(REF, B, *RTE, 1)})]
    lines = d1.report(rows, d1.summaries(rows, by), ROWS)
    names = "bert-base-uncased | roberta-base"
    for want in (f"| (b) 5e-5 | hscore | rte cls | 1 | {names} | 6.00 | 5.15 | 1.17 | 5.57 | 1.08 | 3/3 | collapsed |",
                 f"| (b) 5e-5 | logme | mnli cls | 2 | {names} | 0.10 | 2.08 | 0.05 | 0.17 | 0.58 | 1/3 | tied |",
                 f"| (b) 5e-5 | hscore | qnli cls | 42 | {names} | 1.00 | 0.00 | nan | 0.00 | nan | 3/3 |  |",
                 f"| (b) 5e-5 | hscore | airline cls | 42 | {names} | 4.33 | 1.82 | 2.38 | 0.00 | nan | 3/3 |  |",
                 "| (b) 5e-5 | hscore | 30 | 15 | 6 | 9 | 3 | 12, 6, 6 | 1.15 [0.13, 2.23]; 0.69 to 1.44 | "
                 "1.13 [0.10, 2.23]; 0.67 to 1.42 | 1.00 (70) |",
                 "| (c) tuned | logme | 30 | 3 | 3 | 3 | 0 | 0, 0, 0 | 0.30 [0.00, 0.90]; 0.00 to 0.38 | "
                 "0.30 [0.00, 0.90]; 0.00 to 0.38 | 3.00 (70) |", *ROWS):
        assert lines.count(want) == 1, want
    assert sum(x.startswith("| (") for x in lines) == 36 + 4


def test_tie_margin_is_inclusive() -> None:
    near = rte_rows({A: (60, 62, 64), B: (60, 62, F(643, 10))})
    assert near[0]["regret"] == 0.1 and near[0]["tied"] == 1
    assert rte_rows({A: (60, 62, 64), B: (60, 62, F(6431, 100))})[0]["tied"] == 0


def summary(rte: dict[str, tuple], collapsed: set) -> dict:
    by = {g: cells(rte) for g in d1.GOLDS}
    rows = [r for g in d1.GOLDS for r in d1.d1_rows(g, by[g], scores(list(pg.MODELS)), collapsed)]
    return next(x for x in d1.summaries(rows, by) if (x["unit"], x["estimator"]) == (FIXED, "hscore"))


def test_zero_sd_is_undefined_and_not_counted() -> None:
    x = summary({A: (60, 60, 60), B: (61, 61, 61)}, set())
    assert (x["failures"], x["below1"], x["below2"], x["undefined"], x["kept"]) == (3, 0, 0, 3, [3, 0, 0]), x


def test_counts_with_and_without_collapsed_rows() -> None:
    values = {A: (60, 62, 64), B: (65, 63, 73)}
    x = summary(values, {pg.Cell(REF, B, *RTE, 1)})
    assert (x["failures"], x["below1"], x["below2"], x["kept"]) == (3, 0, 3, [0, 0, 0]), x
    for other in (pg.Cell(REF, C, *RTE, 1), pg.Cell(LOW, B, *RTE, 1), pg.Cell(REF, B, *RTE, 3)):
        assert summary(values, {other})["kept"] == [3, 0, 3], other
    assert x["cells"] == 70 and x["median_sd"] == 0


def test_tuned_gold_uses_the_left_out_seed_at_its_rate() -> None:
    values = {s: {m: {r: {k: F(0) for k in pg.SEEDS + pg.NOISE_SEEDS} for r in pg.RATES} for m in pg.MODELS}
              for s in b9.SETTINGS}
    values[RTE][A] = {LOW: {42: F(9), 1: F(0), 2: F(0)}, REF: {42: F(1), 1: F(2), 2: F(3)},
                      TOP: {42: F(2), 1: F(0), 2: F(0)}}
    by, choices = d1.golds(values)
    assert by[TUNED][RTE][A] == {42: (F(1), REF), 1: (F(0), LOW), 2: (F(0), LOW)}
    assert d1.mean(by[TUNED][RTE][A]) == b9.tune(values[RTE][A]).value == F(1, 3)
    assert by[FIXED][RTE][A] == {42: (F(1), REF), 1: (F(2), REF), 2: (F(3), REF)}
    assert len(choices) == 210 and choices.count(LOW) == 2


def test_full_report() -> None:
    text, code, table = run()
    assert code == "", code
    assert "; leave-one-task-out range" in text and all(x in text for x in ROWS) and text.count(ROWS[0]) == 1
    assert {r["gold"] for r in table} == {FIXED, TUNED} and len(table) == text.count("/3 | ")
    assert {(r["gold"], r["task"], r["pooling"]) for r in table if r["collapsed"] == "1"} == set()
    assert "120 rankings: 2 golds x 2 estimators x 10 settings" in text


def test_collapsed_run_behind_the_fixed_gold_is_flagged() -> None:
    def swap(rows: list[dict]) -> None:
        for r in rows:
            if (r["rate"], r["model"], r["task"], r["seed"]) == (REF, pg.MODELS[2], "rte", 1):
                r["collapsed"] = 1

    text, code, table = run(rows=swap)
    assert code == "", code
    flagged = {(r["gold"], r["task"]) for r in table if r["collapsed"] == "1"}
    assert flagged == {(FIXED, "rte")} and "| collapsed |" in text, flagged


def test_aborts() -> None:
    def put(field: str, value: object):
        def change(rows: list[dict]) -> None:
            rows[0][field] = value
        return change

    cases = [({"rows": lambda r: r.pop()}, "holds 839 runs"),
             ({"rows": lambda r: r.append(dict(r[0]))}, "repeats"),
             ({"rows": put("status", "NaN training loss")}, "is NaN training loss"),
             ({"rows": put("collapsed", "")}, "with collapsed ''"),
             ({"rows": put("seed", 6)}, "of the grid"),
             ({"CHOICES": "x"}, "the choices are"),
             ({"RECORDED": {}}, "mean regrets"),
             ({"VALUES_MD5": "0"}, "v.tsv md5"),
             ({"SCORES_MD5": "0"}, "s.jsonl md5"),
             ({"PINNED": {**d1.PINNED, "analysis/paperB_stats_new.py": "0"}}, "paperB_stats_new.py md5"),
             ({"change": lambda td: (td / "recorded.md").write_text("### 14.1 x\n")}, "the 0 NLP summary rows"),
             ({"ROWS_MD5": "0"}, "the 4 NLP summary rows"),
             ({"change": lambda td: (td / "r.md").write_text("")}, "exists; write to a new --out"),
             ({"change": lambda td: (td / "r_failures.tsv").write_text("")}, "exists; write to a new --out")]
    for kw, want in cases:
        text, code, _ = run(**kw)
        assert want in code and text == "", (want, code)


def test_pins_match_the_repo_and_the_record() -> None:
    pg.check_pins({REPO / k: v for k, v in d1.PINNED.items()})
    assert len(d1.rows_141(REPO / "RESULTS.md")) == 4
    text = (REPO / "RESULTS.md").read_text().partition("\n### 14.25 ")[2].partition("\n## 15. ")[0]
    for (g, e), x in d1.RECORDED.items():
        assert text.count(f"| {g} | {e} | regret |  | {x} |") == 1, (g, e)
    assert f"Leave-one-seed-out choices: {d1.CHOICES}." in text


if __name__ == "__main__":
    run_tests(globals())
