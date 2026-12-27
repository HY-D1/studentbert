from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from analysis import paperB_c6_posthoc as ph
from analysis import paperB_c6_vision as cv
from analysis import paperB_stats as pb
from analysis import paperB_stats_new as ps
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx

DESIGN = "docs/paperB_vision_extension_design.md"
CODE = {**fx.CODE, **cv.CODE, "analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
        "analysis/paperB_c6_vision.py": "78e40705383c134c0124ff3aef0dcf02",
        "analysis/paperB_c6_posthoc.py": "d258ffae6ac0d66e91ee71e32465dc2e",
        "analysis/paperB_stats_new.py": "996127d97961d2065f16060c79bf3772",
        "analysis/intervals.py": "967f98569941d0c66223244dd6698543",
        "scripts/c6x_cases.py": "4644c03f9ce14225544b25ee5c70be0a",
        "scripts/c6x_finetune.py": "7e7957c7f1d72d13a67fb0884c47fa5e"}
TABLE_MD5 = "3428cf54656de1aa72feeb2f663dfbcf"
OLD, NEW = fx.TARGETS["old"], fx.TARGETS["new"]
MAIN, OTHERS, SIDE = ("hscore", "logme"), ("sfda", "transrate", "gbc"), ("dtd", "standard")
KEYS = ("rho_frozen", "rho_tuned", "gap", "top1", "regret")
RHO, POINTS, TIE = "0.0001", "0.01", 1e-9


def rate(x: float) -> str:
    return f"{x:g}"


def hits(points: float, n: int, what: str) -> int:
    k = points * n / 100
    if abs(k - round(k)) > 1e-6:
        sys.exit(f"ABORT: {what} accuracy {points!r} is not a whole number of {n} images")
    return round(k)


def add_runs(runs: dict, root: Path, targets: tuple[str, ...], labels: dict) -> dict:
    bad = [p for t in targets for pat in ("*.part.*", "*.error.txt") for p in (root / t).rglob(pat)]
    if bad:
        sys.exit(f"ABORT: {len(bad)} unfinished or failed run files, first {sorted(bad)[0]}")
    out, models = dict(runs), {m for ms in cv.ZOOS.values() for m in ms}
    for key, r in cs.load_records(root, targets).items():
        if key[1] not in models:
            sys.exit(f"ABORT: {key} is of a model outside both zoos")
        if key in out:
            sys.exit(f"ABORT: {key} is in the recorded and in the new runs")
        if r["labels"] != labels[key[0]]:
            sys.exit(f"ABORT: {key} labels differ from those of its target")
        out[key] = {"val": r["val_acc_pts"], "test": r["test_acc_pts"], "n_val": r["n_val"],
                    "n_test": r["n_test"], "steps": r["steps"]}
    return out


def case(runs: dict, t: str, m: str, z: str, finished: bool) -> dict:
    have: dict[float, dict[int, dict]] = {}
    for (tt, mm, lr, s), r in runs.items():
        if (tt, mm) == (t, m):
            have.setdefault(lr, {})[s] = r
    grid = fx.GRIDS[fx.family(t)][z]
    if any(set(rs) != set(cv.SEEDS) for rs in have.values()) or set(grid) - set(have):
        sys.exit(f"ABORT: {t} {m} lacks a seed or a rate of its grid; it has "
                 f"{ {rate(k): sorted(v) for k, v in sorted(have.items())} }")
    if len({(r["n_val"], r["n_test"]) for rs in have.values() for r in rs.values()}) != 1:
        sys.exit(f"ABORT: {t} {m} runs differ in the number of images")
    n_val, n_test = (have[grid[0]][cv.SEEDS[0]][f"n_{s}"] for s in ("val", "test"))
    total = {lr: {s: sum(hits(r[s], n, f"{t} {m} {s}") for r in rs.values())
                  for s, n in (("val", n_val), ("test", n_test))} for lr, rs in have.items()}

    def gold(lrs: list[float]) -> dict:
        lr = min(lrs, key=lambda x: (-total[x]["val"], x))
        k = len(cv.SEEDS)
        return {"lr": lr, "edge": lr in (min(lrs), max(lrs)), "rates": sorted(lrs),
                "val": 100 * total[lr]["val"] / (k * n_val),
                "mean": 100 * total[lr]["test"] / (k * n_test), "hits": total[lr]["test"],
                **{s: have[lr][s]["test"] for s in cv.SEEDS}}

    seen = list(grid)
    while finished and (todo := fx.next_rates(t, z, {
            lr: 100 * total[lr]["val"] / (len(cv.SEEDS) * n_val) for lr in seen})):
        if todo[0] not in have:
            sys.exit(f"ABORT: {t} {m} still needs rate {rate(todo[0])}")
        seen += todo
    if set(seen) != set(have):
        sys.exit(f"ABORT: {t} {m} has runs at {sorted(set(have) - set(seen))} that the edge rule "
                 "does not ask for")
    return {"before": gold(list(grid)), "after": gold(seen), "n": (n_val, n_test),
            "steps": {r.get("steps") for rs in have.values() for r in rs.values()} - {None}}


def below(c: dict, ref: float, what: str) -> bool:
    return c["after"]["hits"] < len(cv.SEEDS) * hits(ref, c["n"][1], f"{what} reference")


def new_frozen(folder: Path, z: str, t: str) -> dict:
    p, out = folder / f"c6x_frozen_{z}_{t}.tsv", {}
    for r in pb.read_tsv(str(p)):
        if (r["zoo"], r["target"]) != (z, t) or r["model"] in out:
            sys.exit(f"ABORT: {p} row {r['model']} is repeated or of another cell")
        out[r["model"]] = {"ref": float(r["ref_test_acc_pts"]), "n_val": int(r["n_val"]),
                           "n_test": int(r["n_test"]), "readout_md5": r["readout_md5"], **{
            e: float(r[e]) if r[f"{e}_status"] == "ok" else math.nan
            for e in (*MAIN, *OTHERS, *(f"{x}_trainval" for x in MAIN))}}
    if set(out) != set(cv.ZOOS[z]):
        sys.exit(f"ABORT: {p} models differ from the {z} zoo")
    return out


def judge(scores: dict, ref: dict, gold: dict, what: str) -> dict | None:
    if not all(map(math.isfinite, scores.values())):
        return None
    best, high = max(gold.values()), max(scores.values())
    picks = [m for m in scores if scores[m] == high]
    rf, rt = cv.rho(scores, ref, what), cv.rho(scores, gold, what)
    return {"rho_frozen": rf, "rho_tuned": rt, "gap": rf - rt,
            "top1": st.mean(float(gold[m] == best) for m in picks),
            "regret": st.mean(best - gold[m] for m in picks), "pick": " = ".join(sorted(picks))}


def judge_all(cell: dict, golds: dict, names: tuple[str, ...], what: str) -> dict:
    ref = {m: c["ref"] for m, c in cell.items()}
    out = {}
    for g in cv.GOLDS:
        gold = {m: golds[m][g] for m in cell}
        out[g] = {"ref": judge(ref, ref, gold, f"{what} reference"),
                  **{e: judge({m: c[e] for m, c in cell.items()}, ref, gold, f"{what} {e}")
                     for e in names}}
    return out


def check_1414(runs: dict, frozen: dict, gold: str, table: str) -> None:
    rows = {(r["zoo"], r["target"], r["model"]): r for r in pb.read_tsv(gold)}
    want = {(r["zoo"], r["target"], r["gold"]): r for r in pb.read_tsv(table)}
    for z, ms in cv.ZOOS.items():
        for t in OLD:
            cells = {m: cv.gold_cell(runs, t, m, z) for m in ms}
            for m, c in cells.items():
                r = rows[(z, t, m)]
                if float(r["lr"]) != c["lr"] or float(r["gold_mean"]) != c["mean"]:
                    sys.exit(f"ABORT: {z} {t} {m} gold differs from the recorded table")
            for g, res in judge_all(frozen[(z, t)], cells, MAIN, f"{z} {t}").items():
                w = want[(z, t, str(g))]
                got = {"rho_ref": res["ref"]["rho_tuned"], "ref_regret": res["ref"]["regret"], **{
                    f"{e}_{k}": res[e][k] for e in MAIN for k in KEYS if k != "top1"}}
                for k, x in got.items():
                    if abs(float(w[k]) - x) > TIE:
                        sys.exit(f"ABORT: {z} {t} gold {g} {k} is {x!r}, 14.14 has {w[k]}")


def seeds(res: dict, name: str, key: str, places: str = RHO, sign: bool = True) -> str:
    v = [res[s][name][key] for s in cv.SEEDS]
    return (f"{pb.q(res['mean'][name][key], places, sign)} ({pb.q(min(v), places, sign)} to "
            f"{pb.q(max(v), places, sign)})")


def share(x: float) -> str:
    return {1.0: "yes", 0.0: "no"}.get(x) or pb.q(x, POINTS)


def shares(res: dict, name: str) -> str:
    v = [res[s][name]["top1"] for s in cv.SEEDS]
    return f"{share(res['mean'][name]['top1'])} ({share(min(v))} to {share(max(v))})"


def beside(before: str, recorded: str) -> str:
    return before if before == recorded else f"{before} (recorded {recorded})"


def mean_rows(res: dict, z: str, targets: list[str], e: str, g: object = "mean") -> list[dict]:
    return [{"group": t, "gap": res[(z, t)][g][e]["gap"]} for t in targets
            if res[(z, t)][g][e] is not None]


def verdict(s: dict) -> str:
    return "above zero" if s["lo"] > 0 else "below zero" if s["hi"] < 0 else "inconclusive"


def versus(old: list[dict], new: list[dict]) -> tuple[str, str]:
    return (str(sum(x["lr"] != y["lr"] for x, y in zip(old, new, strict=True))),
            pb.q(cv.kendall_tau_b(*([c["mean"] for c in v] for v in (old, new))), RHO, True))


def tops(z: str, golds: list[dict]) -> str:
    high = max(c["mean"] for c in golds)
    return " = ".join(m for m, c in zip(cv.ZOOS[z], golds, strict=True) if c["mean"] == high)


def experiment_1(cases: dict, frozen: dict, done: list[str], recorded: dict) -> list[str]:
    golds = {v: {k: c[v] for k, c in cases.items() if k[1] in OLD} for v in ("before", "after")}
    golds["recorded"] = {k: b if (r := recorded[k])["lr"] == b["lr"] else {**r, "val": r["val"][r["lr"]]}
                         for k, b in golds["before"].items()}
    old, before, after = ({k: judge_all(frozen[k], {m: golds[v][(*k, m)] for m in cv.ZOOS[k[0]]}, MAIN,
                                        " ".join(k)) for k in frozen if k[1] in OLD}
                          for v in ("recorded", "before", "after"))
    left = [t for t in OLD if t not in done]
    L = ["## Experiment 1: rates beyond the edge", "",
         f"Finished targets: {', '.join(t for t in OLD if t in done) or 'none'}. Not finished, so with "
         f"the 3 recorded rates: {', '.join(left) or 'none'}. \"Before\" is the gold of the 3 recorded "
         "rates with exact ties at the smaller rate (amendment 1); \"recorded\" is 14.14, printed where it "
         "differs from \"before\".", "",
         "### Cases with an added rate", "",
         "| zoo | target | model | added rates | best rate, before | after | validation, before | after "
         "| test, before | after | still at an edge |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (z, t, m), b in golds["before"].items():
        r, a = (golds[v][(z, t, m)] for v in ("recorded", "after"))
        if new := [x for x in a["rates"] if x not in b["rates"]]:
            L.append(f"| {z} | {t} | {m} | {', '.join(map(rate, new))} | "
                     f"{beside(rate(b['lr']), rate(r['lr']))} | {rate(a['lr'])} | "
                     + " | ".join(f"{beside(pb.q(b[k], POINTS), pb.q(r[k], POINTS))} | "
                                  f"{pb.q(a[k], POINTS)}" for k in ("val", "mean"))
                     + f" | {'yes' if a['edge'] else 'no'} |")
    L += ["", "### Cases at an edge and change of the gold", "",
          "| zoo | target | at an edge, before | after | best rate changed | tau-b, old and new gold | "
          "best model, before | after |", "|---|---|---|---|---|---|---|---|"]
    for z, t in before:
        r, b, a = ([golds[v][(z, t, m)] for m in cv.ZOOS[z]] for v in ("recorded", "before", "after"))
        edges = [str(sum(c["edge"] for c in x)) for x in (r, b, a)]
        L.append(f"| {z} | {t} | {beside(edges[1], edges[0])} of {len(b)} | {edges[2]} | "
                 + " | ".join(map(beside, versus(b, a), versus(r, a)))
                 + f" | {beside(tops(z, b), tops(z, r))} | {tops(z, a)} |")
    L += ["", "### Correlations and picks, mean gold (single-seed range)", "",
          "| zoo | target | gold | rho_ref | estimator | rho_tuned | gap | top-1 | regret |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in before:
        for name, res in (("recorded", old[k]), ("before", before[k]), ("after", after[k])):
            if name == "recorded" and res == before[k]:
                continue
            for e in MAIN:
                L.append(f"| {' | '.join(k)} | {name} | {seeds(res, 'ref', 'rho_tuned')} | {e} | "
                         f"{seeds(res, e, 'rho_tuned')} | {seeds(res, e, 'gap')} | "
                         f"{shares(res, e)} | {seeds(res, e, 'regret', POINTS, False)} |")
    L += ["", "### Mean gap per zoo", "",
          "95% cluster bootstrap over the targets (20,000 resamples, random.Random(0)), then the "
          "leave-one-target-out range. An interval that spans zero is inconclusive.", "",
          "| zoo | estimator | targets | before | after | after minus before | interval, after | "
          "interval, difference |", "|---|---|---|---|---|---|---|---|"]
    for z in cv.ZOOS:
        for e in MAIN:
            for ts in (list(OLD), [t for t in OLD if t != "bloodmnist"]):
                r, b, a = (mean_rows(x, z, ts, e) for x in (old, before, after))
                d = [{"group": x["group"], "gap": y["gap"] - x["gap"]}
                     for x, y in zip(b, a, strict=True)]
                s = [ps.summarize(x, "gap") for x in (r, b, a, d)]
                was, *now = (ps.interval(x, RHO, True) for x in s)
                L.append(f"| {z} | {e} | {len(ts)}{'' if len(ts) == 4 else ', without BloodMNIST'} | "
                         + " | ".join([beside(now[0], was), *now[1:], *map(verdict, s[2:])]) + " |")
    return L


def balanced(pred: np.ndarray, y: np.ndarray) -> Fraction:
    ks = np.unique(y).tolist()
    return sum(Fraction(int((pred[y == k] == k).sum()), int((y == k).sum())) for k in ks) / len(ks)


def balanced_cell(cell: dict, cases: dict, z: str, t: str, runs: Path, frozen: Path
                  ) -> tuple[dict, dict]:
    refs, golds = {}, {}
    for m, c in cell.items():
        p = frozen / "readouts" / t / f"{m}.npz"
        if pb.md5(p) != c["readout_md5"]:
            sys.exit(f"ABORT: {p} md5 differs from its frozen table")
        with np.load(p) as f:
            refs[m] = {**c, "ref": 100 * float(balanced(f["test_preds"], f["test_labels"]))}
        by = {}
        for s in cv.SEEDS:
            with np.load(runs / t / m / f"lr{rate(cases[(z, t, m)]['after']['lr'])}_seed{s}.npz") as f:
                by[s] = balanced(f["test_preds"], f["test_labels"])
        golds[m] = {"mean": 100 * float(sum(by.values()) / len(by)),
                    **{s: 100 * float(v) for s, v in by.items()}}
    return refs, golds


def outcome_rows(z: str, t: str, res: dict, names: tuple[str, ...], ref: str) -> list[str]:
    L = []
    for e in names:
        head = f"| {z} | {t} | {ref} | {e} | "
        if res["mean"][e] is None:
            L.append(head + "not defined | | | | | |")
            continue
        r = res["mean"][e]
        L.append(head + f"{pb.q(r['rho_frozen'], RHO, True)} | {seeds(res, e, 'rho_tuned')} | "
                 f"{seeds(res, e, 'gap')} | {r['pick']} | {shares(res, e)} | "
                 f"{seeds(res, e, 'regret', POINTS, False)} |")
    return L


def final_outcomes(cases: dict, frozen: dict) -> dict:
    return {(z, t): judge_all(cell, {m: cases[(z, t, m)]["after"] for m in cell},
                              MAIN if t in OLD else (*MAIN, *OTHERS), f"{z} {t}")
            for (z, t), cell in frozen.items()}


def experiment_2(cases: dict, frozen: dict, res: dict, new: list[str], a: argparse.Namespace
                 ) -> list[str]:
    golds = {k: c["after"] for k, c in cases.items()}
    cols = ["| zoo | target | rho_ref | estimator | rho_frozen | rho_tuned | gap | pick | top-1 | "
            "regret |", "|---|---|---|---|---|---|---|---|---|---|"]
    L = ["## Experiment 2: harder targets", "", f"Finished new targets: {', '.join(new)}.", "",
         "### Rates, steps, edges and cases below the frozen reference", "",
         "| zoo | target | best rates | steps per run | at an edge | below the reference |",
         "|---|---|---|---|---|---|"]
    for z, ms in cv.ZOOS.items():
        for t in new:
            c = [cases[(z, t, m)] for m in ms]
            lrs = Counter(x["after"]["lr"] for x in c)
            steps = sorted(set().union(*(x["steps"] for x in c)))
            low = sum(below(cases[(z, t, m)], frozen[(z, t)][m]["ref"], f"{t} {m}") for m in ms)
            L.append(f"| {z} | {t} | {', '.join(f'{rate(k)} x{v}' for k, v in sorted(lrs.items()))} | "
                     f"{', '.join(f'{s:,}' for s in steps)} | {sum(x['after']['edge'] for x in c)} of "
                     f"{len(ms)} | {low} of {len(ms)} |")
    L += ["", "### Outcomes per target, mean gold (single-seed range)", "",
          "Models tied at rank 1 of a score share its top-1 and regret.", "", *cols]
    for z in cv.ZOOS:
        for t in new:
            L += outcome_rows(z, t, res[(z, t)], (*MAIN, *OTHERS), seeds(res[(z, t)], "ref", "rho_tuned"))
    if SIDE[0] in new:
        t, z = SIDE
        cell = {m: {**c, **{e: c[f"{e}_trainval"] for e in MAIN}} for m, c in frozen[(z, t)].items()}
        side = judge_all(cell, {m: golds[(z, t, m)] for m in cell}, MAIN, f"{z} {t} train and val")
        L += ["", "Secondary, in no mean: the standard zoo on DTD scored on training plus validation "
              "images (3,760).", "", *cols, *outcome_rows(z, t, side, MAIN,
                                                          seeds(side, "ref", "rho_tuned"))]
    L += ["", "### Seed spread against model spread (test points)", "",
          "| zoo | target | lowest | highest | range | SD across models | mean seed SD | ratio |",
          "|---|---|---|---|---|---|---|---|"]
    for z in cv.ZOOS:
        for t in new:
            s = ph.spread(golds, z, t)
            L.append(f"| {z} | {t} | " + " | ".join(pb.q(s[k], POINTS) for k in (
                "low", "high", "range", "across", "seed_sd", "ratio")) + " |")
    if NEW[0] in new:
        L += ["", "### DermaMNIST-C with balanced accuracy (secondary)", "",
              "Mean recall over the classes for the reference and the gold, at the rate chosen by "
              "accuracy.", "", *cols]
        for z in cv.ZOOS:
            cell, g = balanced_cell(frozen[(z, NEW[0])], cases, z, NEW[0], Path(a.runs), Path(a.frozen))
            r = judge_all(cell, g, (*MAIN, *OTHERS), f"{z} balanced")
            L += outcome_rows(z, NEW[0], r, (*MAIN, *OTHERS), seeds(r, "ref", "rho_tuned"))
    every = [*OLD, *new]
    L += ["", "### Mean gap over the old and the finished new targets", "",
          "A target on which a score is not defined enters no mean of that score. Intervals as in "
          "Experiment 1.", "", "| zoo | estimator | targets | mean gap | interval |",
          "|---|---|---|---|---|"]
    for z in cv.ZOOS:
        for e in MAIN:
            for ts, what in ((every, ""), ([t for t in every if t != "bloodmnist"],
                                           ", without BloodMNIST")):
                s = ps.summarize(mean_rows(res, z, ts, e), "gap")
                L.append(f"| {z} | {e} | {s['units']}{what} | {ps.interval(s, RHO, True)} | "
                         f"{verdict(s)} |")
    if set(NEW[:2]) <= set(new):
        L += ["", "### DermaMNIST-C and Aircraft side by side", "",
              "Descriptive: the two targets differ in more than domain shift, so this supports no "
              "statement on what causes a gap.", "",
              f"| zoo | quantity | {NEW[0]} | {NEW[1]} |", "|---|---|---|---|"]
        for z in cv.ZOOS:
            for name, key, label in (("ref", "rho_tuned", "rho_ref"), ("hscore", "gap", "H-score gap"),
                                     ("logme", "gap", "LogME gap")):
                L.append(f"| {z} | {label} | " + " | ".join(
                    seeds(res[(z, t)], name, key) if res[(z, t)]["mean"][name] else "not defined"
                    for t in NEW[:2]) + " |")
    return L


def reading(res: dict, new: list[str], open_old: list[str]) -> list[str]:
    z, e = "hetero", "hscore"
    k = {t: sum(res[(z, t)][s][e]["gap"] > 0 for s in cv.SEEDS) for t in new}
    gaps = {t: res[(z, t)]["mean"][e]["gap"] for t in new}
    n = sum(g > 0 for g in gaps.values())
    ts = [t for t in (*OLD, *new) if t != "bloodmnist"]
    s = ps.summarize(mean_rows(res, z, ts, e), "gap")
    pos = sum(res[(z, t)]["mean"][e]["gap"] > 0 for t in ts)
    ks = sum(st.mean(r["gap"] for r in mean_rows(res, z, ts, e, g)) > 0 for g in cv.SEEDS)
    a_met, b_met = len(new) >= 2 and n >= 2, s["lo"] > 0
    return ["", "## Reading rule (H-score, heterogeneous zoo, mean gold)", "",
            f"- (a) gap positive on at least 2 of the 3 new targets: {'met' if a_met else 'not met'}. "
            f"Finished {len(new)} of 3, positive on {n}: "
            + (", ".join(f"{t} {pb.q(gaps[t], RHO, True)} ({k[t]} of 3 seeds)" for t in new) or "none")
            + ".",
            f"- (b) interval of the mean gap without BloodMNIST above zero: "
            f"{'met' if b_met else 'not met'}. {len(ts)} targets, {ps.interval(s, RHO, True)}.",
            f"- Beside the rule: gap positive on {pos} of {len(ts)} targets; mean gap positive on {ks} "
            "of 3 single-seed golds. When every target's gap is positive, a bootstrap over targets "
            "cannot reach zero.",
            f"- Old targets with their recorded rates only: {', '.join(open_old) or 'none'}."]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--finished", nargs="+", required=True, choices=(*OLD, *NEW))
    ap.add_argument("--c6-runs", required=True, help="the recorded C6 runs (828 records)")
    ap.add_argument("--c6-gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
    ap.add_argument("--c6-table", required=True, help="benchmark_final/paperB_c6_vision.tsv")
    ap.add_argument("--c6-frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--runs", required=True, help="the c6x_finetune.py --out folder")
    ap.add_argument("--frozen", required=True, help="the c6x_frozen.py --out folder")
    ap.add_argument("--out", required=True, help="stem: <stem>.md and <stem>_gold.tsv")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out = Path(a.out)
    md, tsv = (out.with_name(out.name + s) for s in (".md", "_gold.tsv"))
    if md.exists() or tsv.exists() or len(set(a.finished)) != len(a.finished):
        sys.exit(f"ABORT: an output of {out} exists, or --finished repeats a target")
    if not a.no_pin:
        for p, want in [*((cv.REPO / r, h) for r, h in CODE.items()), (Path(a.c6_table), TABLE_MD5),
                        (Path(a.c6_gold), cs.GOLD_MD5)]:
            if pb.md5(p) != want:
                sys.exit(f"ABORT: {p} md5 {pb.md5(p)}, expected {want}")
    done = [t for t in cs.ORDER if t in a.finished]
    new = [t for t in done if t in NEW]
    frozen = cv.load_frozen(Path(a.c6_frozen), not a.no_pin)
    runs = cv.load_runs(Path(a.c6_runs))
    check_1414(runs, frozen, a.c6_gold, a.c6_table)
    recorded = {(z, t, m): cv.gold_cell(runs, t, m, z) for z, ms in cv.ZOOS.items() for t in OLD
                for m in ms}
    labels = {}
    for t in done:
        m = cv.STANDARD[0]
        if t in OLD:
            p = Path(a.c6_runs) / t / m / f"lr{rate(cv.LRS['standard'][0])}_seed{cv.SEEDS[1]}.npz"
        else:
            frozen |= {(z, t): new_frozen(Path(a.frozen), z, t) for z in cv.ZOOS}
            p = Path(a.frozen) / "readouts" / t / f"{m}.npz"
        with np.load(p) as f:
            labels[t] = {s: f[f"{s}_labels"].tolist() for s in ("val", "test")}
    runs = add_runs(runs, Path(a.runs), tuple(done), labels)
    cases = {(z, t, m): case(runs, t, m, z, t in done) for z, ms in cv.ZOOS.items()
             for t in (*OLD, *new) for m in ms}
    for (z, t, m), c in cases.items():
        if c["n"] != (frozen[(z, t)][m]["n_val"], frozen[(z, t)][m]["n_test"]):
            sys.exit(f"ABORT: {t} {m} image counts differ between the runs and the frozen table")
    res = final_outcomes(cases, frozen)
    body = [*experiment_1(cases, frozen, done, recorded),
            *(["", *experiment_2(cases, frozen, res, new, a)] if new else []),
            *reading(res, new, [t for t in OLD if t not in done])]
    out.parent.mkdir(parents=True, exist_ok=True)
    gold_md5 = write_gold(tsv, cases, frozen)
    inputs = {Path(p).name: pb.md5(p) for p in (a.c6_gold, a.c6_table, *(
        Path(a.frozen) / f"c6x_frozen_{z}_{t}.tsv" for z in cv.ZOOS for t in new))}
    added = sum(len(c["after"]["rates"]) for c in cases.values()) * len(cv.SEEDS) - 828
    L = ["# Paper B experiments 1 and 2: wider rates and harder vision targets", "",
         f"Design {DESIGN} {fx.CODE[DESIGN]}, amendment 1 "
         f"{fx.CODE['docs/paperB_vision_extension_amendment1.md']}. Script md5 {pb.md5(__file__)}. "
         "Evidence class: pre-specified.", "",
         f"Inputs: {', '.join(f'{k} {v}' for k, v in inputs.items())}. Runs: 828 recorded, {added} new; "
         "every accuracy recomputed from the saved predictions. Reproduced first: the gold and the "
         "outcomes of 14.14.", "", f"Final gold: {tsv.name} {gold_md5}.", "",
         *body]
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L) + f"\nwrote {md} md5 {pb.md5(md)}")


def write_gold(path: Path, cases: dict, frozen: dict) -> str:
    cols = ("zoo", "target", "model", "lr", "edge", "rates", "val_mean", "gold_mean",
            *(f"gold_seed{s}" for s in cv.SEEDS), "ref_test", "below_ref")
    with path.open("w") as fh:
        fh.write("\t".join(cols) + "\n")
        for (z, t, m), c in cases.items():
            g, ref = c["after"], frozen[(z, t)][m]["ref"]
            fh.write("\t".join([z, t, m, rate(g["lr"]), str(int(g["edge"])),
                                ",".join(map(rate, g["rates"])), repr(g["val"]), repr(g["mean"]),
                                *(repr(g[s]) for s in cv.SEEDS), repr(ref),
                                str(int(below(c, ref, f"{t} {m}")))]) + "\n")
    return pb.md5(path)


if __name__ == "__main__":
    main()
