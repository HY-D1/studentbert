from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from fractions import Fraction
from pathlib import Path

from analysis import paperB_b9_nlp_lr_sweep as b9
from analysis import paperB_b9_pilot_gate as pg
from analysis import paperB_stats as pb
from analysis import paperB_stats_new as sn
from analysis import task4_evaluate as t4e

PINNED = b9.PINNED | {
    "docs/paperB_stats_design.md": "276931c150d5bd18d560a5a5dbaa6cc9",
    "docs/paperB_stats_amendment_b5.md": "2922c7778dbafd46abbd4652ceafbd1b",
    "docs/paperB_stats_amendment_b9.md": "dd8652729f7474a0eedfda0563bf4206",
    "analysis/paperB_b9_nlp_lr_sweep.py": "d121f2228f6481774051c6a1d8ab4819",
    "analysis/paperB_stats_new.py": "996127d97961d2065f16060c79bf3772"}
VALUES_MD5 = "5378abdb25a8c498b45492f9e25b5e51"
SCORES_MD5 = b9.SCORES_MD5
GOLDS = ("(b) 5e-5", "(c) tuned")
RECORDED = {("(b) 5e-5", "hscore"): "3.72 [0.67, 6.89]; 2.30 to 4.65",
            ("(b) 5e-5", "logme"): "2.57 [0.60, 5.10]; 1.33 to 3.21",
            ("(c) tuned", "hscore"): "3.17 [0.60, 5.74]; 2.25 to 3.96",
            ("(c) tuned", "logme"): "3.56 [0.78, 6.35]; 2.40 to 4.45"}
CHOICES = "1.5e-5 178, 5e-5 32, 1.5e-4 0 (of 210)"
ROWS_141 = re.compile(r"\| NLP \| (?:hscore|logme)(?:, without copied-SD rows)? \| (?:30)? ?\| .*")
ROWS_MD5 = "fb61fa8002ae0fc424abfc82ddda16e3"
UNITS = "vision"
PLACES = sn.PLACES[UNITS]
COLS = ("gold", "estimator", "task", "pooling", "seed", "pick", "best", "regret", "sd", "ratio", "sd_diff",
        "ratio_diff", "wins", "seeds", "tied", "collapsed")
TITLE = "# Paper B D1 on the NLP learning-rate sweep (docs/paperB_stats_amendment_b9.md)"


def load_values(path: Path) -> tuple[dict, set]:
    values: dict = {s: {m: {r: {} for r in b9.RATES} for m in b9.MODELS} for s in b9.SETTINGS}
    collapsed, seen = set(), set()
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            c = pg.Cell(r["rate"], r["model"], r["task"], r["pooling"], int(r["seed"]))
            if r["status"] != "finished" or r["collapsed"] not in ("0", "1"):
                sys.exit(f"ABORT: {c} is {r['status']} with collapsed {r['collapsed']!r}")
            if c in seen:
                sys.exit(f"ABORT: {path} repeats {c}")
            seen.add(c)
            values[(c.task, c.pooling)][c.model][c.rate][c.seed] = Fraction(100 * int(r["correct"]), int(r["n_val"]))
            if r["collapsed"] == "1":
                collapsed.add(c)
    if seen != set(pg.GRID.values()):
        sys.exit(f"ABORT: {path} holds {len(seen)} runs, not the {len(pg.GRID)} of the grid")
    return values, collapsed


def golds(values: dict) -> tuple[dict, list[str]]:
    rates: dict = {g: {} for g in GOLDS}
    for s in b9.SETTINGS:
        for m in b9.MODELS:
            rates[GOLDS[0]][(s, m)] = dict.fromkeys(b9.SEEDS, b9.REF)
            rates[GOLDS[1]][(s, m)] = dict(zip(b9.SEEDS, b9.tune(values[s][m]).picks, strict=True))
    out = {}
    for g in GOLDS:
        out[g] = {s: {m: {k: (values[s][m][r][k], r) for k, r in rates[g][(s, m)].items()} for m in b9.MODELS}
                  for s in b9.SETTINGS}
    return out, [r for x in rates[GOLDS[1]].values() for r in x.values()]


def mean(cell: dict) -> Fraction:
    return sum(v for v, _ in cell.values()) / len(cell)


def d1_rows(gold: str, cells: dict, scores: dict, collapsed: set) -> list[dict]:
    out = []
    for e in b9.EST:
        for s in b9.SETTINGS:
            by_seed = scores[(e, *s)]
            if set(by_seed) != set(b9.SEEDS) or any(set(x) != set(b9.MODELS) for x in by_seed.values()):
                sys.exit(f"ABORT: {e} {b9.label(s)} is not scored at seeds {b9.SEEDS} for the 7 encoders")
            perf = {m: (mean(cells[s][m]), Fraction(0)) for m in b9.MODELS}
            per_seed = {m: {str(k): v for k, (v, _) in cells[s][m].items()} for m in b9.MODELS}
            for seed in b9.SEEDS:
                j = t4e.judge(by_seed[seed], perf)
                pick, best = j["choice"], j["best"]
                row = sn.d1_row({"result": "C4 NLP", "unit": gold, "group": s[0], "setting": s, "estimator": e,
                                 "seed": seed}, pick, best, float(j["regret"]), per_seed, UNITS)
                row["collapsed"] = int(any(pg.Cell(r, m, *s, k) in collapsed for m in (pick, best)
                                           for k, (_, r) in cells[s][m].items()))
                out.append(row)
    return out


def summaries(rows: list[dict], cells: dict) -> list[dict]:
    per_seed = {("C4 NLP", g): {s: {m: {k: float(v) for k, (v, _) in c.items()} for m, c in by.items()}
                                for s, by in cells[g].items()} for g in GOLDS}
    out = sn.d1_summary(rows, per_seed)
    for x in out:
        fails = [r for r in rows if (r["unit"], r["estimator"]) == (x["unit"], x["estimator"]) and r["regret"] > 0]
        kept = [r for r in fails if not r["collapsed"]]
        x["undefined"] = sum(r["ratio"] != r["ratio"] for r in fails)
        x["kept"] = [len(kept), sum(r["ratio"] < 1 for r in kept), sum(r["ratio"] < 2 for r in kept)]
    return out


def check_recorded(summ: list[dict], choices: list[str]) -> None:
    if b9.rate_counts(choices) != CHOICES:
        sys.exit(f"ABORT: the choices are {b9.rate_counts(choices)}, 14.25 has {CHOICES}")
    got = {(x["unit"], x["estimator"]): pb.cell(x["regret"], PLACES) for x in summ}
    if got != RECORDED:
        sys.exit(f"ABORT: mean regrets {got}, 14.25 has {RECORDED}")


def rows_141(results: Path) -> list[str]:
    section = results.read_text().partition("\n### 14.1 ")[2].partition("\n### ")[0].splitlines()
    rows = [x for x in section if ROWS_141.fullmatch(x)]
    got = hashlib.md5("\n".join(rows).encode()).hexdigest()
    if got != ROWS_MD5:
        sys.exit(f"ABORT: the {len(rows)} NLP summary rows of RESULTS.md 14.1 have md5 {got}, pinned {ROWS_MD5}")
    return rows


def report(rows: list[dict], summ: list[dict], published: list[str]) -> list[str]:
    out = ["## D1. Practical significance of each failure (NLP, run-based golds)", "",
           "Ratio: regret over the pooled seed SD of the pick and the best (3 seeds, accuracy points); also the SD "
           "of the per-seed paired differences and the seeds on which the best beats the pick. tied: regret at most "
           "0.1 points. collapsed: a run behind the pick or the best ends at or below its majority class.", "",
           "| gold | estimator | setting | seed | pick | best | regret | seed SD | ratio | paired SD | ratio | "
           "best ahead | note |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["regret"] <= 0:
            continue
        note = ", ".join(k for k in ("tied", "collapsed") if r[k])
        out.append(f"| {r['unit']} | {r['estimator']} | {b9.label(r['setting'])} | {r['seed']} | "
                   f"{b9.names([r['pick']])} | {b9.names([r['best']])} | {sn.q(r['regret'], PLACES)} | "
                   f"{sn.q(r['sd'], PLACES)} | {sn.q(r['ratio'], '0.01')} | {sn.q(r['sd_diff'], PLACES)} | "
                   f"{sn.q(r['ratio_diff'], '0.01')} | {r['wins']}/{r['seeds']} | {note} |")
    out += ["", "| gold | estimator | rankings | failures | below 1 SD | below 2 SD | ratio undefined | "
            "failures, below 1 SD, below 2 SD without collapsed rows | mean regret [interval]; "
            "leave-one-task-out range | the same, ties as zero | median seed SD (cells) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {x['unit']} | {x['estimator']} | {x['rankings']} | {x['failures']} | {x['below1']} | {x['below2']} | "
            f"{x['undefined']} | {', '.join(map(str, x['kept']))} | {pb.cell(x['regret'], PLACES)} | "
            f"{pb.cell(x['regret0'], PLACES)} | {sn.q(x['median_sd'], PLACES)} ({x['cells']}) |" for x in summ]
    return out + ["", "Copied from RESULTS.md 14.1, not recomputed (published gold, published SD of 5 seeds; its ties "
                  "also use the published intervals):", "",
                  "| domain | estimator | rankings | failures | below 1 SD | below 2 SD | mean regret | mean regret, "
                  "ties as zero | tie margin |", "|---|---|---|---|---|---|---|---|---|", *published, ""]


def write_rows(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(COLS)
        for r in rows:
            if r["regret"] > 0:
                w.writerow([r["unit"], r["estimator"], *r["setting"], *(
                    repr(r[k]) if isinstance(r[k], float) else r[k] for k in COLS[4:])])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="D1 on the golds of 14.25 (docs/paperB_stats_amendment_b9.md)")
    ap.add_argument("--values", default="benchmark_final/paperB_b9/nlp_lr_sweep_values.tsv")
    ap.add_argument("--scores", default=f"{pg.T4}/task4_scores.jsonl")
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--out", default="benchmark_final/paperB_b9/nlp_lr_sweep_d1.md")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out)
    tsv = out.with_name(out.stem + "_failures.tsv")
    for p in (out, tsv):
        if p.exists():
            sys.exit(f"ABORT: {p} exists; write to a new --out")
    inputs = {Path(a.values): VALUES_MD5, Path(a.scores): SCORES_MD5}
    pg.check_pins({Path(a.code_root) / k: v for k, v in PINNED.items()} | inputs)
    values, collapsed = load_values(Path(a.values))
    cells, choices = golds(values)
    scores = t4e.load_scores(a.scores)
    rows = [r for g in GOLDS for r in d1_rows(g, cells[g], scores, collapsed)]
    summ = summaries(rows, cells)
    check_recorded(summ, choices)
    published = rows_141(Path(a.results))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_rows(rows, tsv)
    pins = {p.name: v for p, v in inputs.items()} | PINNED
    text = "\n".join([
        TITLE, "", f"{len(rows)} rankings: 2 golds x {len(b9.EST)} estimators x {len(b9.SETTINGS)} settings x "
        f"estimator seeds {', '.join(map(str, b9.SEEDS))}. Values: validation accuracy after epoch {pg.EPOCHS} in "
        f"points. Intervals: {sn.iv.BOOTS} resamples of the {len(pg.TASKS)} tasks, random.Random(0), equal-tail 95%. "
        "Descriptive: every number derives from recorded results.", "",
        "Inputs and code (md5): " + ", ".join(f"{k} {v}" for k, v in pins.items()) + ".", "",
        f"Checks passed: {len(pg.GRID)} finished runs, one per run of the grid; the leave-one-seed-out choices are "
        f"those of 14.25 ({CHOICES}); the four mean regrets with interval and range equal 14.25.", "",
        *report(rows, summ, published), f"Files: {tsv.name} {pg.md5(tsv)}", ""])
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {pg.md5(out)}")


if __name__ == "__main__":
    main()
