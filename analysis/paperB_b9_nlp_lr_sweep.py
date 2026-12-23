from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

from analysis import nlp_budget_extension as nb
from analysis import paperB_b9_pilot_gate as pg
from analysis import paperB_c4_lr_sweep as c4
from analysis import paperB_stats as pb
from analysis import task4_evaluate as t4e
from analysis.intervals import cluster_ci
from scripts import task4_early_ft as ft
from tools.ft_rerun_gap_s2 import correct, q

PINNED = pg.PINNED | {
    "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314",
    "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
    "analysis/finetune_trajectories.py": "07ecf82208ecfe8296952b8fd186b8e2",
    "analysis/intervals.py": "967f98569941d0c66223244dd6698543",
    "analysis/inventory_runs.py": "f8db80af74487c9aafe8890bdf2149fc",
    "analysis/lodo_regime.py": "0ad19e0fe300e5abf29e205df9d529bf",
    "analysis/nlp_budget_extension.py": "39d08a0959e4f99f5c01510912b2b840",
    "analysis/paired_bootstrap_objective.py": "c5949e51867c7a6f0450bc52f46a1338",
    "analysis/paperB_b9_pilot_gate.py": "75177c820d9771bd72544721280d6895",
    "analysis/paperB_c1_skill_table.py": "8d97cfa3f70ff8be48a2cb68b0410224",
    "analysis/paperB_c4_lr_sweep.py": "9ad747fb86114845430d3eaa5eac25e7",
    "analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
    "analysis/regret_compute.py": "fd4288700ffd9af74fe92911371935ae",
    "analysis/reversal_table.py": "6f56ff64bd2bc6b86637c4a8eb464b51",
    "analysis/selective_trust.py": "561f9d471f9df4686c35bf6f5c7129a0",
    "analysis/task4_ceiling.py": "b6c823404ae81070a38f398e326753ca",
    "analysis/task4_evaluate.py": "bcb74e0ded1b80212dba8e2a3b9d71b5",
    "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb"}
MANIFEST = "b9301dfc082b1e045459546c26521f56"
SCORES_MD5 = pb.PINNED["scores"]
GOLD_MD5 = pb.PINNED["gold"]
OLD_FOLDERS = {"early_ft10": pg.SEEDS, "early_ft10_fresh": pg.NOISE_SEEDS, "early_ft10_p3": (6, 7, 8)}
OLD_RUNS = 210
REF, RATES, MODELS, SEEDS, NOISE_SEEDS = pg.REF, pg.RATES, pg.MODELS, pg.SEEDS, pg.NOISE_SEEDS
SETTINGS = tuple((t, p) for t in pg.TASKS for p in pg.POOLINGS)
SAME_ROWS = ("rte", "airline")
EST = pb.NLP_EST
BOOTS = 20000
ZERO_PLACES = 12
QUANTITIES = {"rho_tuned": ("0.0001", True), "top1": ("0.0001", False), "tied": ("0.0001", False),
              "regret": ("0.01", False), "rho_frozen": ("0.0001", True), "top1_frozen": ("0.0001", False),
              "regret_frozen": ("0.01", False), "gap_frozen_minus_tuned": ("0.0001", True)}
COUNTED = ("top1", "tied", "top1_frozen")
GAP = "gap_frozen_minus_tuned"
HEADLINE = ("rho_tuned", "top1", "regret", GAP)
UNDEFINED = {"tau": float("nan")}
TITLE = "# Paper B B9: C4 learning-rate sweep on the NLP benchmark (docs/paperB_b9_c4_nlp_design.md)"


class Tuned(NamedTuple):
    value: Fraction
    picks: tuple[str, ...]
    in_sample: str


def label(setting: tuple[str, str]) -> str:
    return f"{setting[0]} {setting[1]}"


def names(models: list[str]) -> str:
    return ", ".join(m.split("/")[-1] for m in models)


def yes(x: object) -> str:
    return "yes" if x else "no"


def value(record: dict, name: str) -> Fraction:
    try:
        return Fraction(100 * correct(record, record["epochs"][pg.EPOCHS - 1]), record["n_val"])
    except ValueError as e:
        sys.exit(f"ABORT: {name}: {e}")


def collapsed(record: dict) -> bool:
    return record["epochs"][pg.EPOCHS - 1]["val_acc"] <= record["val_majority"]


def load_old(t4: Path) -> dict:
    values: dict = {s: {m: {} for m in MODELS} for s in SETTINGS}
    used = set()
    for folder, seeds in OLD_FOLDERS.items():
        for task, pooling in SETTINGS:
            for m in MODELS:
                for s in seeds:
                    path = ft.out_path(str(t4 / folder), task, m, pooling, s)
                    used.add(path)
    got = nb.manifest([t4 / f for f in OLD_FOLDERS], used, OLD_RUNS)
    if got != MANIFEST:
        sys.exit(f"ABORT: the 12.29 runs have manifest md5 {got}, pinned {MANIFEST}")
    for c in pg.GRID.values():
        if c.rate == REF:
            values[(c.task, c.pooling)][c.model][c.seed] = value(pg.reference(t4, c), f"12.29 run of {c}")
    return values


def load_campaign(t4: Path) -> tuple[dict, dict]:
    extra = sorted(p.relative_to(t4).as_posix() for p in t4.glob("b9_lr*/*/*.json"))
    extra = [p for p in extra if p not in pg.GRID]
    if extra:
        sys.exit(f"ABORT: {len(extra)} runs outside the grid, e.g. {extra[0]}")
    stops = pg.read_stops(t4)
    for name, found in stops.items():
        for x in found:
            if x.kind == "determinism error":
                sys.exit(f"ABORT: {name} ({x.log}): determinism error; the campaign needs an amendment")
    runs = pg.load_runs(t4, pg.GRID, stops)
    for name, c in pg.GRID.items():
        if isinstance(runs[name], dict):
            bad = pg.problems(runs[name], pg.reference(t4, c), c)
            if bad:
                sys.exit(f"ABORT: {name}: {'; '.join(bad)}")
    return runs, stops


def tabulate(runs: dict) -> dict:
    values: dict = {s: {m: {r: {} for r in RATES} for m in MODELS} for s in SETTINGS}
    for name, c in pg.GRID.items():
        if isinstance(runs[name], dict):
            values[(c.task, c.pooling)][c.model][c.rate][c.seed] = value(runs[name], name)
    return values


def means(by_model: dict, seeds: tuple[int, ...]) -> dict[str, Fraction] | None:
    if any(s not in by_model[m] for m in MODELS for s in seeds):
        return None
    return {m: sum(by_model[m][s] for s in seeds) / len(seeds) for m in MODELS}


def at_rate(values: dict, rate: str, seeds: tuple[int, ...]) -> dict:
    return {s: means({m: values[s][m][rate] for m in MODELS}, seeds) for s in SETTINGS}


def compare(a: dict | None, b: dict | None) -> dict | None:
    return None if a is None or b is None else c4.compare(a, b)


def compare_all(a: dict, b: dict) -> dict:
    return {s: compare(a[s], b[s]) for s in SETTINGS}


def change(found: dict | None, noise: dict | None) -> str:
    if found is None:
        return "not computed"
    noise = noise or UNDEFINED
    defined = found["tau"] == found["tau"] and noise["tau"] == noise["tau"]
    if found["same_top1"] and not defined:
        return "undetermined"
    return yes(c4.changes(found, noise))


def choose(score: dict[str, Fraction]) -> str:
    top = [r for r in RATES if r in score and score[r] == max(score.values())]
    return REF if REF in top else top[0]


def tune(by_rate: dict[str, dict[int, Fraction]]) -> Tuned | None:
    full = {r: v for r, v in by_rate.items() if all(s in v for s in SEEDS)}
    if not full:
        return None
    picks = tuple(choose({r: sum(v[o] for o in SEEDS if o != s) for r, v in full.items()}) for s in SEEDS)
    return Tuned(sum(full[r][s] for r, s in zip(picks, SEEDS, strict=True)) / len(SEEDS), picks,
                 choose({r: sum(v[s] for s in SEEDS) for r, v in full.items()}))


def tuned_gold(tuned: dict) -> dict:
    return {s: None if None in tuned[s].values() else {m: x.value for m, x in tuned[s].items()}
            for s in SETTINGS}


def stats_cells(found: dict | None) -> str:
    if found is None:
        return "not computed | | "
    return f"{pb.q(found['tau'], sign=True)} | {pb.q(found['rho'], sign=True)} | {yes(found['same_top1'])}"


def change_rows(what: str, found: dict, noise: dict) -> list[str]:
    out = []
    for s in SETTINGS:
        x = found[s]
        tops = f"{names(x['top_a'])} | {names(x['top_b'])}" if x else " | "
        tau = pb.q(noise[s]["tau"], sign=True) if noise[s] else "not computed"
        out.append(f"| {label(s)} | {what} | {tops} | {stats_cells(x)} | {tau} | {change(x, noise[s])} |")
    return out


def change_count(what: str, found: dict, noise: dict) -> str:
    state = {s: change(found[s], noise[s]) for s in SETTINGS}

    def listed(word: str) -> str:
        return ", ".join(label(s) for s in SETTINGS if state[s] == word) or "none"

    def share(settings: list) -> str:
        return (f"{sum(state[s] == 'yes' for s in settings)} of "
                f"{sum(state[s] in ('yes', 'no') for s in settings)}")

    by_task = ", ".join(f"{t} {share([s for s in SETTINGS if s[0] == t])}" for t in pg.TASKS)
    halves = [x for x in noise.values() if x]
    return (f"- Ranking changes {what}: {share(list(SETTINGS))} settings ({listed('yes')}); undetermined: "
            f"{listed('undetermined')}; not computed: {listed('not computed')}. By task: {by_task}. The two "
            f"halves of the seed-noise reference have a different top-1 in "
            f"{sum(not x['same_top1'] for x in halves)} of {len(halves)} settings.")


CHANGE_HEAD = ["| setting | gold | top-1 | top-1 at 5e-5 | Kendall tau-b | Spearman | same top-1 | "
               "seed-noise tau-b | ranking changes |", "|---|---|---|---|---|---|---|---|---|"]


def outcome1(values: dict, old: dict, fixed: dict, noise: dict) -> list[str]:
    out = ["## Outcome 1: rankings at each rate against 5e-5 (three-seed means, seeds 42, 1, 2)", "",
           *CHANGE_HEAD]
    counts = []
    for r in RATES:
        if r != REF:
            found = compare_all(at_rate(values, r, SEEDS), fixed)
            out += change_rows(r, found, noise)
            counts.append(change_count(f"at {r}", found, noise))
    old_a, old_b = ({s: means(old[s], seeds) for s in SETTINGS} for seeds in (SEEDS, NOISE_SEEDS))
    old_noise, rerun = compare_all(old_a, old_b), compare_all(old_a, fixed)
    out += ["", *counts, "", "References at 5e-5. Seed noise: seeds 42, 1, 2 against 3, 4, 5. The two 12.29 "
            "columns are descriptive; the last compares seeds 42, 1, 2 of 12.29 with those of this campaign.",
            "", "| setting | seed noise: tau-b | Spearman | same top-1 | 12.29 seed noise: tau-b | Spearman | "
            "same top-1 | 12.29 against this campaign: tau-b | Spearman | same top-1 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    return out + [f"| {label(s)} | {stats_cells(noise[s])} | {stats_cells(old_noise[s])} | "
                  f"{stats_cells(rerun[s])} |" for s in SETTINGS] + [""]


def rate_counts(rates: list[str]) -> str:
    n = Counter(rates)
    return ", ".join(f"{r} {n[r]}" for r in RATES) + f" (of {len(rates)})"


def outcome2(values: dict, tuned: dict, gold: dict, fixed: dict, noise: dict) -> list[str]:
    found = compare_all(gold, fixed)
    done = [x for s in SETTINGS for x in tuned[s].values() if x]
    out = ["## Outcome 2: tuned gold (rate chosen leave-one-seed-out) against 5e-5, seeds 42, 1, 2", "",
           *CHANGE_HEAD, *change_rows("tuned", found, noise), "",
           change_count("for the tuned gold", found, noise),
           f"- Leave-one-seed-out choices: {rate_counts([r for x in done for r in x.picks])}.",
           f"- In-sample choices (highest three-seed mean): {rate_counts([x.in_sample for x in done])}.", "",
           "Means in points. The choices are for held-out seeds 42, 1, 2. On rte and airline every seed scores "
           "the same validation rows, so there the choice is in-sample with respect to rows.", "",
           "| setting | encoder | " + " | ".join(RATES) + " | 5e-5, seeds 3, 4, 5 | tuned | choices | "
           "in-sample choice | choice rows |", "|---|---|" + "---|" * (len(RATES) + 5)]
    for s in SETTINGS:
        for m in MODELS:
            v, x = values[s][m], tuned[s][m]
            cells = [(v[r], SEEDS) for r in RATES] + [(v[REF], NOISE_SEEDS)]
            shown = [str(q(sum(d[k] for k in seeds) / len(seeds))) if all(k in d for k in seeds) else "failed seed"
                     for d, seeds in cells]
            shown += [str(q(x.value)), ", ".join(x.picks), x.in_sample] if x else ["no rate left", "", ""]
            out.append(f"| {label(s)} | {names([m])} | {' | '.join(shown)} | "
                       f"{'in-sample' if s[0] in SAME_ROWS else 'drawn per seed'} |")
    return out + [""]


def rankings(scores: dict, published: dict, gold: dict) -> list[dict]:
    out = []
    for e in EST:
        for s in SETTINGS:
            by_seed = scores[(e, *s)]
            if set(by_seed) != set(SEEDS) or any(set(x) != set(MODELS) for x in by_seed.values()):
                sys.exit(f"ABORT: {e} {label(s)} is not scored at seeds {SEEDS} for the 7 encoders")
            if gold[s] is None:
                continue
            for seed in SEEDS:
                tuned = t4e.judge(by_seed[seed], gold[s])
                frozen = t4e.judge(by_seed[seed], {m: published[s][m]["frozen"] for m in MODELS})
                out.append({"group": s[0], "setting": s, "estimator": e, "seed": seed,
                            "rho_tuned": tuned["rho"], "top1": int(tuned["top1"]),
                            "tied": int(tuned["tied_with_best"]), "regret": tuned["regret"],
                            "rho_frozen": frozen["rho"], "top1_frozen": int(frozen["top1"]),
                            "regret_frozen": frozen["regret"], GAP: frozen["rho"] - tuned["rho"]})
    return out


def metric(recs: list[dict], key: str) -> float:
    return float(pb.m_mean(recs, key))


def summarize(recs: list[dict], key: str) -> dict:
    lo, hi, _ = cluster_ci(recs, key, metric, BOOTS)
    groups = sorted({r["group"] for r in recs})
    loo = [metric([r for r in recs if r["group"] != g], key) for g in groups]
    loo = [x for x in loo if x == x] or [pb.NAN]
    return {"value": metric(recs, key), "lo": round(lo, ZERO_PLACES), "hi": round(hi, ZERO_PLACES),
            "loo_lo": min(loo), "loo_hi": max(loo), "units": len(groups), "n": len(recs)}


def of(recs: list[dict], estimator: str) -> list[dict]:
    return [r for r in recs if r["estimator"] == estimator]


def rows_142(recs: list[dict]) -> list[str]:
    out = []
    for e in EST:
        rs = of(recs, e)
        for k, (places, sign) in QUANTITIES.items():
            s = summarize(rs, k)
            out.append(f"| NLP | {e} | {k} | {pb.frac(rs, k) if k in COUNTED else ''} | "
                       f"{pb.cell(s, places, sign)} | {s['units']} | {s['n']} |")
    return out


def check_142(rows: list[str], results: Path) -> None:
    section = results.read_text().partition("\n### 14.2 ")[2].partition("\n### ")[0].splitlines()
    for row in rows:
        if section.count(row) != 1:
            sys.exit(f"ABORT: the published gold gives {row!r}, not a row of RESULTS.md 14.2")


def spans(s: dict) -> str:
    if s["lo"] != s["lo"]:
        return "not computed"
    if s["hi"] < 0:
        return "excludes zero, wholly below"
    return "excludes zero" if c4.excludes_zero(s) else "spans zero: inconclusive"


def gap_reading(fixed: dict, tuned: dict, difference: dict) -> str:
    if "not computed" in (spans(fixed), spans(tuned)):
        return "not computed, no setting is complete under both golds."
    if fixed["lo"] <= 0:
        text = ("our own fixed-rate fine-tunes do not reproduce the published-gold gap, so this sweep cannot "
                "test it; (c) and the difference are reported without a conclusion about it")
    elif tuned["lo"] > 0:
        text = "the gap holds on our fine-tunes at the fixed and at the tuned rate"
    else:
        text = "the gap depends on the rate" if c4.excludes_zero(difference) else "not settled"
    reversed_in = [k for k, s in (("(b)", fixed), ("(c)", tuned)) if s["hi"] < 0]
    if reversed_in:
        text += f"; reversed gap (interval wholly below zero) on {' and '.join(reversed_in)}"
    return text + ". The published gold's own recipe stays untested."


def run_gold(gold: dict) -> dict:
    tied = [label(s) for s, g in gold.items() if g and len(set(g.values())) == 1]
    if tied:
        sys.exit(f"ABORT: all encoders are tied on {tied}, so a rank correlation is undefined there")
    return {s: None if g is None else {m: (v, Fraction(0)) for m, v in g.items()} for s, g in gold.items()}


def gap_rule(recs_b: list[dict], recs_c: list[dict]) -> list[str]:
    fixed = {(r["estimator"], r["setting"], r["seed"]): r for r in recs_b}
    both = [(fixed[k], r) for r in recs_c if (k := (r["estimator"], r["setting"], r["seed"])) in fixed]
    out = ["Gap rule, over the settings complete under both (b) and (c). Difference: (c) minus (b) per ranking.",
           "", "| estimator | settings | gap (b) | interval | gap (c) | interval | (c) minus (b) | interval |",
           "|---|---|---|---|---|---|---|---|"]
    for e in EST:
        pairs = [(b, c) for b, c in both if c["estimator"] == e]
        sums = [summarize([b for b, _ in pairs], GAP), summarize([c for _, c in pairs], GAP),
                summarize([{"group": c["group"], GAP: c[GAP] - b[GAP]} for b, c in pairs], GAP)]
        out.append(f"| {e} | {len({c['setting'] for _, c in pairs})} of {len(SETTINGS)} | "
                   + " | ".join(f"{pb.cell(s, '0.0001', True)} | {spans(s)}" for s in sums) + " |")
        if e == "hscore":
            reading = gap_reading(*sums)
    return out + ["", f"- Gap rule (H-score): {reading}", ""]


def outcome3(scores: dict, published: dict, recs_a: list[dict], fixed: dict, tuned: dict) -> list[str]:
    golds = {"(a) published": recs_a, "(b) 5e-5": rankings(scores, published, run_gold(fixed)),
             "(c) tuned": rankings(scores, published, run_gold(tuned))}
    out = ["## Outcome 3: Paper B NLP headline numbers with the gold replaced", "",
           "Each cell: value [95% equal-tail cluster-bootstrap interval over tasks]; leave-one-task-out range. "
           "Regret in points. (c) against (b) isolates the rate; (b) against (a) is the protocol difference "
           "(sample size, epochs, schedule, validation rows, seeds), not the rate.", "",
           "| gold | estimator | quantity | count | value | interval | settings | rankings |",
           "|---|---|---|---|---|---|---|---|"]
    for g, recs in golds.items():
        for e in EST:
            rs = of(recs, e)
            for k in HEADLINE:
                places, sign = QUANTITIES[k]
                s = summarize(rs, k)
                out.append(f"| {g} | {e} | {k} | {pb.frac(rs, k) if k in COUNTED else ''} | "
                           f"{pb.cell(s, places, sign)} | {spans(s) if sign else ''} | "
                           f"{len({r['setting'] for r in rs})} of {len(SETTINGS)} | "
                           f"{len(rs)} of {len(SETTINGS) * len(SEEDS)} |")
    out += ["", *gap_rule(golds["(b) 5e-5"], golds["(c) tuned"])]
    for g, gold in (("(b)", fixed), ("(c)", tuned)):
        ties = [f"{label(s)}: {names(c4.tops(gold[s]))}" for s in SETTINGS
                if gold[s] and len(c4.tops(gold[s])) > 1]
        out.append(f"- Exact ties at the top of {g} (judge() breaks them by model name): "
                   f"{'; '.join(ties) or 'none'}.")
    out += ["", "Bridge: run-based rankings against the published fine-tuned ranking.", "",
            "| setting | (b): tau-b | Spearman | same top-1 | (c): tau-b | Spearman | same top-1 |",
            "|---|---|---|---|---|---|---|"]
    paper = {s: {m: published[s][m]["tuned"][0] for m in MODELS} for s in SETTINGS}
    b, c = compare_all(fixed, paper), compare_all(tuned, paper)
    return out + [f"| {label(s)} | {stats_cells(b[s])} | {stats_cells(c[s])} |" for s in SETTINGS] + [""]


def outcome4(runs: dict, stops: dict) -> list[str]:
    columns = [(r, SEEDS) for r in RATES] + [(REF, NOISE_SEEDS)]
    out = ["## Outcome 4: run health", "",
           "Collapsed runs (validation accuracy after epoch 10 at or below val_majority) of the finished runs. "
           "They stay in every outcome.", "",
           "| setting | " + " | ".join(f"{r}, seeds {', '.join(map(str, k))}" for r, k in columns) + " |",
           "|---|" + "---|" * len(columns)]
    done = {k: x for k, x in runs.items() if isinstance(x, dict)}

    def share(rate: str, seeds: tuple[int, ...], settings: tuple) -> str:
        hit = [collapsed(x) for k, x in done.items() if (c := pg.GRID[k]).rate == rate and c.seed in seeds
               and (c.task, c.pooling) in settings]
        return f"{sum(hit)} of {len(hit)}"

    for s in SETTINGS:
        out.append(f"| {label(s)} | " + " | ".join(share(*k, (s,)) for k in columns) + " |")
    out += ["| all | " + " | ".join(share(*k, SETTINGS) for k in columns) + " |", ""]
    for r in RATES:
        failed = [f"{k} ({x.kind}, {x.log}: {x.text})" for k, x in runs.items()
                  if isinstance(x, pg.Stop) and pg.GRID[k].rate == r]
        out.append(f"- Failed runs at {r}: {len(failed)}{': ' + '; '.join(failed) if failed else ''}.")
    retried = [f"{k} ({x.log}: {x.text})" for k in done for x in stops.get(k, [])]
    return out + [f"- Finished runs with an earlier script error: {'; '.join(retried) or 'none'}.",
                  f"- GPU time of the finished runs: {q(sum(x['total_s'] for x in done.values()) / 3600, 2)} "
                  "hours.", ""]


def write_values(runs: dict, path: Path) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow([*pg.Cell._fields, "correct", "n_val", "val_majority", "collapsed", "status"])
        for name, c in pg.GRID.items():
            x = runs[name]
            if isinstance(x, pg.Stop):
                w.writerow([*c, "", "", "", "", x.kind])
            else:
                w.writerow([*c, correct(x, x["epochs"][pg.EPOCHS - 1]), x["n_val"], x["val_majority"],
                            int(collapsed(x)), "finished"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="B9 report (docs/paperB_b9_c4_nlp_design.md)")
    ap.add_argument("--t4", default=pg.T4)
    ap.add_argument("--scores", default=f"{pg.T4}/task4_scores.jsonl")
    ap.add_argument("--gold", default=str(t4e.GOLD))
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--out", default="benchmark_final/paperB_b9/nlp_lr_sweep.md")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out)
    tsv = out.with_name(out.stem + "_values.tsv")
    for p in (out, tsv):
        if p.exists():
            sys.exit(f"ABORT: {p} exists; write to a new --out")
    inputs = {Path(a.scores): SCORES_MD5, Path(a.gold): GOLD_MD5}
    pg.check_pins({Path(a.code_root) / k: v for k, v in PINNED.items()} | inputs)
    scores, published = t4e.load_scores(a.scores), t4e.load_gold(Path(a.gold))
    recs_a = rankings(scores, published, {s: {m: published[s][m]["tuned"] for m in MODELS} for s in SETTINGS})
    reproduced = rows_142(recs_a)
    check_142(reproduced, Path(a.results))
    t4 = Path(a.t4)
    old = load_old(t4)
    runs, stops = load_campaign(t4)
    values = tabulate(runs)
    fixed = at_rate(values, REF, SEEDS)
    noise = compare_all(fixed, at_rate(values, REF, NOISE_SEEDS))
    tuned = {s: {m: tune(values[s][m]) for m in MODELS} for s in SETTINGS}
    gold = tuned_gold(tuned)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_values(runs, tsv)
    pins = {p.name: v for p, v in inputs.items()} | {"12.29 manifest": MANIFEST} | PINNED
    lines = [TITLE, "", f"{len(pg.GRID)} runs, value: validation accuracy after epoch {pg.EPOCHS} in points. "
             f"Intervals: {BOOTS} resamples of the {len(pg.TASKS)} tasks, random.Random(0), equal-tail 95%.", "",
             "Inputs and code (md5): " + ", ".join(f"{k} {v}" for k, v in pins.items()) + ".", "",
             f"Checks passed: the published gold reproduces the {len(reproduced)} NLP H-score and LogME rows of "
             "RESULTS.md 14.2; the 12.29 runs have the pinned manifest; every finished run has its rate, the "
             "determinism settings, the GPU type, library versions, 10 epochs and the data md5s of its 12.29 "
             "run.", "",
             *outcome1(values, old, fixed, noise), *outcome2(values, tuned, gold, fixed, noise),
             *outcome3(scores, published, recs_a, fixed, gold), *outcome4(runs, stops),
             f"Files: {tsv.name} {pg.md5(tsv)}", ""]
    text = "\n".join(lines)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {pg.md5(out)}")


if __name__ == "__main__":
    main()
