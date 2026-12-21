from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics as st
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from analysis import intervals as iv

ROOT = Path(__file__).resolve().parents[1]
DESIGN = {"docs/paperB_stats_design.md": "276931c150d5bd18d560a5a5dbaa6cc9",
          "docs/paperB_stats_amendment_b5.md": "2922c7778dbafd46abbd4652ceafbd1b",
          "analysis/intervals.py": "967f98569941d0c66223244dd6698543"}
PINNED = {"c6_gold": "b5bdd82cc27c71dd81628bf9d213e63d",
          "c6_table": "3428cf54656de1aa72feeb2f663dfbcf",
          "c4_values": "65b306fe583090d1ee44b51dddacf2db",
          "c4_rankings": "d6063f00aa8b2e056a9a70e396158a79",
          "c5_runs": "e55d2043b94e98bc3f867908a12ee7c9",
          "c5_targets": "52fb5e5c7cbc1143381e7d0b97a2ac63"}
EST = ("hscore", "logme")
SEEDS = ("42", "1", "2")
ZOOS = ("standard", "hetero")
KT_TARGETS = ("assist2017", "ednet", "junyi", "algebra2005", "bridge2006", "assist2009",
              "algebra2006")
REGIMES = {"probe": "probe", "block": "block", "lpft": "lpft", "full3": "full"}
MARGIN = {"KT": 0.001, "vision": 0.1}
PLACES = {"KT": "0.0001", "vision": "0.01"}
FAILS = ("assist2017", "algebra2006")
TOL = {"KT": 1e-12, "vision": 1e-9}
NAN = float("nan")
COLS = ("task", "result", "unit", "estimator", "quantity", "value", "lo", "hi", "loo_lo",
        "loo_hi", "units", "rankings")


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def q(x: float, places: str, sign: bool = False) -> str:
    if x != x:
        return "nan"
    d = Decimal(repr(x)).quantize(Decimal(places), rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    return f"+{d}" if sign and d >= 0 else str(d)


def tsv(p: str | Path) -> list[dict]:
    lines = [x for x in Path(p).read_text().splitlines() if not x.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def as_bool(x: str) -> int:
    if x not in ("True", "False"):
        sys.exit(f"ABORT: expected True or False, got {x!r}")
    return int(x == "True")


def src(c: str) -> str:
    return c[4:] if c.startswith("src:") else c


def best_of(gold: dict) -> str:
    keys = sorted(gold)
    return max(keys, key=lambda c: gold[c])


def d1_row(base: dict, pick: str, best: str, regret: float, per_seed: dict, domain: str) -> dict:
    a, b = per_seed[pick], per_seed[best]
    if sorted(a) != sorted(b):
        sys.exit(f"ABORT: {base} pick and best have different seeds")
    row = {**base, "domain": domain, "pick": pick, "best": best, "regret": regret,
           "tied": int(regret <= MARGIN[domain])}
    if regret <= 0:
        return row
    pooled = math.sqrt((st.stdev(a.values()) ** 2 + st.stdev(b.values()) ** 2) / 2)
    diffs = [b[s] - a[s] for s in SEEDS if s in a]
    sd_d = st.stdev(diffs)
    return {**row, "sd": pooled, "ratio": regret / pooled if pooled else NAN, "sd_diff": sd_d,
            "ratio_diff": regret / sd_d if sd_d else NAN, "wins": sum(d > 0 for d in diffs),
            "seeds": len(diffs)}


def c6_d1(table: list[dict], gold_rows: list[dict]) -> tuple[list[dict], dict]:
    per_seed, gold = {}, {}
    for r in gold_rows:
        key = (r["zoo"], r["target"])
        if r["model"] in per_seed.setdefault(key, {}):
            sys.exit(f"ABORT: C6 gold repeats {key} {r['model']}")
        per_seed[key][r["model"]] = {s: float(r[f"gold_seed{s}"]) for s in SEEDS}
        gold.setdefault(key, {})[r["model"]] = float(r["gold_mean"])
    rows = [r for r in table if r["gold"] == "mean"]
    if sorted((r["zoo"], r["target"]) for r in rows) != sorted(gold) or len(gold) != 8:
        sys.exit("ABORT: the C6 table's mean-gold rows differ from the gold file's zoo and targets")
    out = []
    for r in rows:
        key = (r["zoo"], r["target"])
        g = gold[key]
        best = best_of(g)
        for e, col in (*((e, e) for e in EST), ("reference", "ref")):
            pick = r[f"{col}_pick"]
            regret = g[best] - g[pick]
            if abs(regret - float(r[f"{col}_regret"])) > TOL["vision"]:
                sys.exit(f"ABORT: C6 {key} {e} regret {r[col + '_regret']} not reproduced")
            out.append(d1_row({"result": "C6", "unit": r["zoo"], "group": r["target"],
                               "estimator": e, "seed": ""}, pick, best, regret,
                              per_seed[key], "vision"))
    return out, {k: per_seed[k] for k in per_seed}


def kt_picks(rankings: list[dict]) -> dict:
    picks = {}
    for r in rankings:
        key = (r["group"], r["estimator"], r["seed"])
        if picks.setdefault(key, r["pick"]) != r["pick"]:
            sys.exit(f"ABORT: C4 rankings give {key} two picks")
    want = {(t, e, s) for t in KT_TARGETS for e in EST for s in SEEDS}
    if set(picks) != want:
        sys.exit(f"ABORT: C4 rankings cover {len(picks)} rankings, expected {len(want)}")
    return {k: src(v) for k, v in picks.items()}


def kt_d1(result: str, unit: str, per_seed: dict, picks: dict) -> list[dict]:
    out = []
    for t in KT_TARGETS:
        g = {c: st.mean(per_seed[t][c][s] for s in SEEDS) for c in per_seed[t]}
        best = best_of(g)
        for e in EST:
            for s in SEEDS:
                pick = picks[(t, e, s)]
                out.append(d1_row({"result": result, "unit": unit, "group": t, "estimator": e,
                                   "seed": s}, pick, best, g[best] - g[pick], per_seed[t], "KT"))
    return out


def c4_per_seed(values: list[dict]) -> dict:
    per_seed = {}
    for r in values:
        if r["tuned_rate"] not in ("0", "1"):
            sys.exit(f"ABORT: C4 tuned_rate flag {r['tuned_rate']!r} is not 0 or 1")
        if r["tuned_rate"] == "0":
            continue
        cell = per_seed.setdefault(r["target"], {}).setdefault(r["source"], {})
        if r["seed"] in cell:
            sys.exit(f"ABORT: C4 values repeat {r['target']} {r['source']} {r['seed']}")
        cell[r["seed"]] = float(r["test_auc"])
    check_grid(per_seed, "C4 tuned values")
    return per_seed


def check_grid(per_seed: dict, what: str) -> None:
    if sorted(per_seed) != sorted(KT_TARGETS) or any(
            len(per_seed[t]) != 7 or any(sorted(v) != sorted(SEEDS) for v in per_seed[t].values())
            for t in per_seed):
        sys.exit(f"ABORT: {what} are not 7 targets x 7 sources x seeds {SEEDS}")


def c4_check(rows: list[dict], rankings: list[dict]) -> None:
    rec = {(r["group"], r["estimator"], r["seed"]): float(r["regret"]) for r in rankings
           if r["gold"] == "tuned"}
    for r in rows:
        if abs(r["regret"] - rec[(r["group"], r["estimator"], r["seed"])]) > TOL["KT"]:
            sys.exit(f"ABORT: C4 tuned regret of {r['group']} {r['estimator']} {r['seed']} "
                     "not reproduced")


def c5_per_seed(runs: list[dict]) -> dict:
    out = {}
    for name, regime in REGIMES.items():
        ps = {}
        for r in runs:
            if r["regime"] != regime or r["seed"] not in SEEDS:
                continue
            cell = ps.setdefault(r["target"], {}).setdefault(r["source"], {})
            if r["seed"] in cell:
                sys.exit(f"ABORT: C5 runs repeat {regime} {r['target']} {r['source']} {r['seed']}")
            cell[r["seed"]] = float(r["test_auc"])
        check_grid(ps, f"C5 {regime} runs")
        out[name] = ps
    return out


def c5_check(rows: list[dict], targets: list[dict]) -> None:
    rec = {(r["regime"], r["target"]): r for r in targets}
    for name in REGIMES:
        for t in KT_TARGETS:
            for e in EST:
                got = st.mean(r["regret"] for s in SEEDS for r in rows
                              if (r["unit"], r["group"], r["estimator"], r["seed"])
                              == (name, t, e, s))
                if abs(got - float(rec[(name, t)][f"{e}_regret"])) > TOL["KT"]:
                    sys.exit(f"ABORT: C5 {name} {t} {e} mean regret not reproduced")


def summarize(recs: list[dict], key: str) -> dict:
    def metric(rs: list[dict], k: str) -> float:
        v = [r[k] for r in rs]
        return st.mean(v) if v else NAN
    groups = sorted({r["group"] for r in recs})
    lo, hi, dropped = iv.cluster_ci(recs, key, metric)
    loo = [metric([r for r in recs if r["group"] != g], key) for g in groups]
    return {"value": metric(recs, key), "lo": lo, "hi": hi, "loo_lo": min(loo),
            "loo_hi": max(loo), "units": len(groups), "n": len(recs), "dropped": dropped}


def d1_summary(rows: list[dict], cells: dict) -> list[dict]:
    out = []
    keys = sorted({(r["result"], r["unit"], r["estimator"]) for r in rows},
                  key=lambda k: (k[0], k[1], EST.index(k[2]) if k[2] in EST else 9))
    for res, unit, e in keys:
        rs = [r for r in rows if (r["result"], r["unit"], r["estimator"]) == (res, unit, e)]
        fails = [r for r in rs if r["regret"] > 0]
        zero = [{**r, "regret0": 0.0 if r["tied"] else r["regret"]} for r in rs]
        sds = [st.stdev(v.values()) for c in cells[(res, unit)].values() for v in c.values()]
        out.append({"result": res, "unit": unit, "estimator": e, "domain": rs[0]["domain"],
                    "rankings": len(rs), "failures": len(fails),
                    "below1": sum(r["ratio"] < 1 for r in fails),
                    "below2": sum(r["ratio"] < 2 for r in fails),
                    "regret": summarize(rs, "regret"), "regret0": summarize(zero, "regret0"),
                    "median_sd": st.median(sds), "cells": len(sds)})
    return out


def c6_d2(table: list[dict]) -> list[dict]:
    rows = [r for r in table if r["gold"] == "mean"]
    out = []
    for z in ZOOS:
        rz = [r for r in rows if r["zoo"] == z]
        sides = [(e, {"rho_tuned": f"{e}_rho_tuned", "top1": f"{e}_top1",
                      "regret": f"{e}_regret", "rho_frozen": f"{e}_rho_frozen",
                      "gap": f"{e}_gap"}) for e in EST]
        sides.append(("reference", {"rho_tuned": "rho_ref", "top1": "ref_top1",
                                    "regret": "ref_regret"}))
        for e, cols in sides:
            for qty, col in cols.items():
                recs = [{"group": r["target"],
                         "x": as_bool(r[col]) if qty == "top1" else float(r[col])} for r in rz]
                out.append({"zoo": z, "estimator": e, "quantity": qty, **summarize(recs, "x")})
    return out


def interval(s: dict, places: str, sign: bool = False) -> str:
    return (f"{q(s['value'], places, sign)} [{q(s['lo'], places, sign)}, "
            f"{q(s['hi'], places, sign)}]; {q(s['loo_lo'], places, sign)} to "
            f"{q(s['loo_hi'], places, sign)}")


def report(d1: list[dict], summ: list[dict], d2: list[dict], head: list[str]) -> str:
    L = [*head, "", "## D1. Practical significance of each failure (new results)", "",
         "Ratio: regret over the pooled seed SD of the pick and the best (3 seeds); also the SD of "
         "the per-seed paired differences and the seeds on which the best beats the pick. Tied: "
         "regret at most the margin (0.001 AUC on KT, 0.1 points on vision). With 3 seeds the best "
         "can beat the pick on at most 3.", "",
         "| result | zoo or regime | estimator | target | seed | pick | best | regret | seed SD | "
         "ratio | paired SD | ratio | best ahead | note |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d1:
        if r["regret"] <= 0:
            continue
        p = PLACES[r["domain"]]
        L.append(f"| {r['result']} | {r['unit']} | {r['estimator']} | {r['group']} | {r['seed']} "
                 f"| {r['pick']} | {r['best']} | {q(r['regret'], p)} | {q(r['sd'], p)} | "
                 f"{q(r['ratio'], '0.01')} | {q(r['sd_diff'], p)} | {q(r['ratio_diff'], '0.01')} "
                 f"| {r['wins']}/{r['seeds']} | {'tied' if r['tied'] else ''} |")
    L += ["", "| result | zoo or regime | estimator | rankings | failures | below 1 SD | "
          "below 2 SD | mean regret [interval]; leave-one-target-out range | the same, ties as "
          "zero | median seed SD (cells) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in summ:
        p = PLACES[s["domain"]]
        L.append(f"| {s['result']} | {s['unit']} | {s['estimator']} | {s['rankings']} | "
                 f"{s['failures']} | {s['below1']} | {s['below2']} | {interval(s['regret'], p)} | "
                 f"{interval(s['regret0'], p)} | {q(s['median_sd'], p)} ({s['cells']}) |")
    L += ["", "### D3 context: the two KT failure targets under the C4 tuned gold", "",
          "D1 rows of the C4 tuned gold (the D3 labels are in RESULTS.md 14.11 Outcome 4):", ""]
    for t in FAILS:
        for e in EST:
            rs = [r for r in d1 if (r["result"], r["group"], r["estimator"]) == ("C4", t, e)]
            fl = [r for r in rs if r["regret"] > 0]
            L.append(f"- {t} {e}: " + ("; ".join(
                f"seed {r['seed']} pick {r['pick']}, regret {q(r['regret'], '0.0001')}, ratio "
                f"{q(r['ratio'], '0.01')}, best ahead {r['wins']}/{r['seeds']}" for r in fl)
                if fl else f"no failure on {len(rs)} rankings (regret 0)"))
    L += ["", "## D2 on C6: target-level intervals for the headline numbers (mean gold)", "",
          "Cluster bootstrap over the 4 targets of a zoo (analysis/intervals.py cluster_ci, "
          "20,000 resamples, random.Random(0), equal-tail 95%), then the leave-one-target-out "
          "range. With 4 targets there are 35 distinct resamples, so the intervals are coarse; an "
          "interval that spans zero is inconclusive. Regret in accuracy points.", "",
          "| zoo | estimator | quantity | value [interval]; leave-one-target-out range | targets |"
          " dropped resamples |", "|---|---|---|---|---|---|"]
    for s in d2:
        places = "0.01" if s["quantity"] == "regret" else "0.0001"
        sign = s["quantity"] in ("rho_tuned", "rho_frozen", "gap")
        L.append(f"| {s['zoo']} | {s['estimator']} | {s['quantity']} | "
                 f"{interval(s, places, sign)} | {s['units']} | {s['dropped']} |")
    return "\n".join(L) + "\n"


def tsv_rows(summ: list[dict], d2: list[dict]) -> list[dict]:
    out = []
    for s in summ:
        for qty in ("regret", "regret0"):
            x = s[qty]
            out.append({"task": "D1", "result": s["result"], "unit": s["unit"],
                        "estimator": s["estimator"], "quantity": f"mean_{qty}",
                        **{k: repr(x[k]) for k in ("value", "lo", "hi", "loo_lo", "loo_hi")},
                        "units": x["units"], "rankings": x["n"]})
        for qty in ("failures", "below1", "below2"):
            out.append({"task": "D1", "result": s["result"], "unit": s["unit"],
                        "estimator": s["estimator"], "quantity": qty, "value": s[qty], "lo": "",
                        "hi": "", "loo_lo": "", "loo_hi": "", "units": "",
                        "rankings": s["rankings"]})
    for s in d2:
        out.append({"task": "D2", "result": "C6", "unit": s["zoo"], "estimator": s["estimator"],
                    "quantity": s["quantity"],
                    **{k: repr(s[k]) for k in ("value", "lo", "hi", "loo_lo", "loo_hi")},
                    "units": s["units"], "rankings": s["n"]})
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c6-gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
    ap.add_argument("--c6-table", required=True, help="benchmark_final/paperB_c6_vision.tsv")
    ap.add_argument("--c4-values", required=True, help="c4_lr_sweep_values.tsv")
    ap.add_argument("--c4-rankings", required=True, help="c4_lr_sweep_rankings.tsv")
    ap.add_argument("--c5-runs", required=True, help="paperB_c5_regimes_runs.tsv")
    ap.add_argument("--c5-targets", required=True, help="paperB_c5_regimes_targets.tsv")
    ap.add_argument("--out", required=True, help="stem: <stem>_report.md and <stem>.tsv")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    paths = {"c6_gold": a.c6_gold, "c6_table": a.c6_table, "c4_values": a.c4_values,
             "c4_rankings": a.c4_rankings, "c5_runs": a.c5_runs, "c5_targets": a.c5_targets}
    md_out, tsv_out = Path(f"{a.out}_report.md"), Path(f"{a.out}.tsv")
    if md_out.exists() or tsv_out.exists():
        sys.exit(f"ABORT: {md_out} or {tsv_out} exists; give a new --out")
    if not a.no_pin:
        for rel, want in DESIGN.items():
            if md5(ROOT / rel) != want:
                sys.exit(f"ABORT: {rel} md5 {md5(ROOT / rel)}, expected {want}")
        for k, p in paths.items():
            if md5(p) != PINNED[k]:
                sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {PINNED[k]}")
    table, rankings = tsv(a.c6_table), tsv(a.c4_rankings)
    c6_rows, c6_cells = c6_d1(table, tsv(a.c6_gold))
    picks = kt_picks(rankings)
    c4ps = c4_per_seed(tsv(a.c4_values))
    c4_rows = kt_d1("C4", "tuned gold", c4ps, picks)
    c4_check(c4_rows, rankings)
    c5ps = c5_per_seed(tsv(a.c5_runs))
    c5_rows = [r for name in REGIMES for r in kt_d1("C5", name, c5ps[name], picks)]
    c5_check(c5_rows, tsv(a.c5_targets))
    cells = {**{("C6", z): {t: c6_cells[(z, t)] for zz, t in c6_cells if zz == z} for z in ZOOS},
             ("C4", "tuned gold"): c4ps, **{("C5", n): c5ps[n] for n in REGIMES}}
    d1 = c6_rows + c4_rows + c5_rows
    summ = d1_summary(d1, cells)
    d2 = c6_d2(table)
    head = ["# Paper B statistics D1 and D2 on the new results (C6, C4 tuned gold, C5 on KT)", "",
            "Design: docs/paperB_stats_design.md and docs/paperB_stats_amendment_b5.md (committed "
            "before this script). Descriptive: every number derives from recorded results "
            "(RESULTS.md 14.11, 14.14, 14.16). " + ("Inputs and code pinned; recorded regrets "
                                                   "reproduced (C6 within 1e-9 points, C4 and C5 "
                                                   "within 1e-12 AUC)." if not a.no_pin else
                                                   "TEST MODE (--no-pin): no pins."),
            "Inputs: " + ", ".join(f"{Path(p).name} {md5(p)}" for p in paths.values()) + ".",
            "Code: " + ", ".join(f"{Path(r).name} {md5(ROOT / r)}" for r in
                                 (*DESIGN, "analysis/paperB_stats_new.py")) + "."]
    print(f"settings: seeds {SEEDS}, margins {MARGIN}, regimes {list(REGIMES)}, zoos {ZOOS}, "
          f"boots {iv.BOOTS}; inputs " + ", ".join(f"{k} {md5(p)}" for k, p in paths.items()),
          flush=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(report(d1, summ, d2, head))
    with tsv_out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(tsv_rows(summ, d2))
    print(f"wrote {md_out} md5 {md5(md_out)}")
    print(f"wrote {tsv_out} md5 {md5(tsv_out)}")


if __name__ == "__main__":
    main()
