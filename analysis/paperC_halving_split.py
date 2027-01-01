from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import statistics as st
import sys
from fractions import Fraction
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CODE = {_HERE / "paperC_split_eval.py": "46d5f8e472b6b21dd22d31235100d748",
         _HERE / "prior_informed_halving.py": "9e8f31704210e0ef6bf2e8fe6c171200"}
for _p, _m in _CODE.items():
    if hashlib.md5(_p.read_bytes()).hexdigest() != _m:
        sys.exit(f"ABORT: {_p} md5 differs from {_m}")

from analysis import paperC_split_eval as pse  # noqa: E402
from analysis import prior_informed_halving as pih  # noqa: E402
from analysis import regret_compute as rc  # noqa: E402
from analysis import selective_trust as stl  # noqa: E402

PINS = {**stl.PINS, **pse.PINS,
        "paperC_split_eval.tsv": "78b4227f395fb46f5e1f28f9c836d798",
        "prior_informed_halving_r3.tsv": "5a9ce3dccc911e96524e3c2cc692d9c9"}
ORDERS, SPLIT_ORDERS = 1000, 100
SCORES = {"shrunk": "shrunk H-score", "plain": "plain H-score",
          "regularized": "regularized H-score"}
SIDES = ("below zero", "includes zero", "above zero")
TITLES = {"studentbert": "studentbert, plain H-score (test AUC)",
          **{s: f"quicktune, {n} (top-1 points)" for s, n in SCORES.items()}}


def pin(paths: list[Path], skip: bool) -> list[str]:
    out = []
    for p in paths:
        h = rc.md5(p)
        if p.name in PINS and h != PINS[p.name] and not skip:
            sys.exit(f"ABORT: {p} md5 {h}, expected {PINS[p.name]}")
        out.append(f"{p.name} {h}")
    return out


def configs(ds: list[rc.Decision], n_orders: int) -> list[dict]:
    zero = {d.key: Fraction(0) for d in ds}
    return pih.configs(ds, pih.random_orders(ds, n_orders), zero, stl.normalizer(ds))


def name(r: dict) -> tuple[str, int, str]:
    return r["variant"], r["eta"], r["param"]


def read(p: Path, **want: str) -> list[dict]:
    rows = csv.DictReader(p.read_text().splitlines(), delimiter="\t")
    return [r for r in rows if all(r[k] == v for k, v in want.items())]


def check_recorded(bench: str, rows: list[dict], path: Path) -> dict:
    rec = {(r["variant"], int(r["factor"]), r["rungs"]): r for r in read(path, benchmark=bench)}
    got = {name(r): r for r in rows}
    if set(rec) != set(got):
        sys.exit(f"ABORT: {bench}: configurations differ from {path.name}")
    for k, r in rec.items():
        for f in ("regret", "compute_gpu_h"):
            if not abs(float(r[f]) - got[k][f]) <= 1e-9:
                sys.exit(f"ABORT: {bench} {k} {f}: {got[k][f]}, recorded {r[f]}")
    return {k: float(r["regret"]) for k, r in rec.items()}


def gap_to_corrected(bench: str, rows: list[dict], path: Path) -> dict[str, float]:
    eta = {"successive halving": 2, "successive halving (factor 3)": 3}
    rec = {("U", eta[r["method"]], r["param"]): r
           for r in read(path, benchmark=bench, variant="main") if r["method"] in eta}
    got = {name(r): r for r in rows if r["variant"] == "U"}
    if set(rec) != set(got):
        sys.exit(f"ABORT: {bench}: halving rows differ from {path.name}")
    return {f: max(abs(got[k][f] - float(r[f])) for k, r in rec.items())
            for f in ("regret", "compute_gpu_h")}


def at_ratio(ds: list[rc.Decision], rows: list[dict], ratio: float) -> list[dict]:
    out = []
    for r in rows:
        if r["variant"] != "U":
            per = [s + (ratio - 1.0) * d.static_s for d, s in zip(ds, r["per_s"], strict=True)]
            r = {**r, "per_s": per, "compute_gpu_h": st.mean(per) / 3600}
        out.append(r)
    return out


def side(ci: tuple[float, float]) -> str:
    return SIDES[0] if ci[1] < 0 else SIDES[2] if ci[0] > 0 else SIDES[1]


def cfg(r: dict) -> str:
    return f"factor {r['eta']}, {r['param']}"


def part(ds: list[rc.Decision], rows: list[dict], before: dict, nd: int) -> list[str]:
    front = rc.frontier(rows, exclude_static_compute=False)
    L = [f"{len(ds)} decisions, {len({d.cluster for d in ds})} tasks. Variants: "
         + "; ".join(f"{v} {pih.LABELS[v]}" for v in pih.VARIANTS) + ".", "",
         "| variant | schedule | compute (GPU-h) | regret [95% CI] | regret in 12.34 | on the "
         "frontier |", "|---" * 6 + "|"]
    for i, r in enumerate(rows):
        old = pse.num(before[name(r)], nd) if before else ""
        L.append(f"| {r['variant']} | {cfg(r)} | {pse.num(r['compute_gpu_h'], 3)} | "
                 f"{pih.txt(r['exact'], r['ci'], nd)} | {old} | {'yes' if i in front else ''} |")
    L += ["", "Regret at matched compute (informed minus the U configuration at the nearest "
          "compute):", "", "| variant | schedule | compute | nearest U | its compute | difference "
          "[95% CI] |", "|---" * 6 + "|"]
    for m in pih.matched_compute(ds, rows):
        r, u = m["row"], m["u"]
        L.append(f"| {r['variant']} | {cfg(r)} | {pse.num(r['compute_gpu_h'], 3)} | {cfg(u)} | "
                 f"{pse.num(u['compute_gpu_h'], 3)} | {pih.txt(m['diff'], m['ci'], nd)} |")
    L += ["", "Compute saved at matched regret (the cheapest configuration of a variant with a mean "
          f"regret at most U's; the match is redone in each of the {rc.BOOT:,} resamples):", "",
          "| U | its compute | its regret | variant | cheapest match | its compute | saving (GPU-h) "
          "[95% CI] | resamples without a match |", "|---" * 8 + "|"]
    boot = pih.boot_matched(ds, rows)
    for m in pih.matched_regret(rows):
        u, best = m["u"], m["best"]
        b = boot["pairs"][(u["eta"], u["param"], m["variant"])]
        found = ["none", "n/a", "n/a"] if best is None else [
            cfg(best), pse.num(best["compute_gpu_h"], 3),
            pse.num(u["compute_gpu_h"] - best["compute_gpu_h"], 3)]
        found[2] += " " + pih.ci_txt(b["save_ci"], ".3f")
        L.append(f"| {cfg(u)} | {pse.num(u['compute_gpu_h'], 3)} | {stl.dec(u['exact'], nd)} | "
                 f"{m['variant']} | " + " | ".join(found) + f" | {b['no_match']} |")
    s = pih.static_replaced(ds, rows)
    b = s["best"]
    return [*L, "", f"The score alone has a mean regret of {stl.dec(s['static'], nd)} at "
            f"{pse.num(st.mean(d.static_s for d in ds) / 3600, 3)} GPU-h. " + (
                "No U configuration reaches it." if b is None else
                f"The cheapest U configuration that reaches it is {cfg(b)} "
                f"({stl.dec(b['exact'], nd)}) at {pse.num(b['compute_gpu_h'], 3)} GPU-h.")
            + f" Interval of that compute {pih.ci_txt(boot['static_ci'], '.3f')}, no match in "
            f"{boot['static_no_match']} resamples.", ""]


def ratio_part(ds: dict, rows: dict) -> list[str]:
    L = ["## quicktune: scoring cost ratios", "", "Seconds on Quick-Tune's hardware for one second "
         "on the H200. Counts of configurations by the interval of the regret difference at "
         "matched compute.", "",
         "| score | ratio | variant | " + " | ".join(SIDES) + " |", "|---" * 6 + "|"]
    for s, label in SCORES.items():
        for q in pse.RATIOS:
            n = collections.Counter((m["row"]["variant"], side(m["ci"])) for m in
                                    pih.matched_compute(ds[s], at_ratio(ds[s], rows[s], q)))
            L += [f"| {label} | {q:g} | {v} | " + " | ".join(str(n[(v, x)]) for x in SIDES) + " |"
                  for v in pih.INFORMED]
    return [*L, ""]


def split_part(qt: pse.QuickTune, models: dict, n_orders: int) -> list[str]:
    diff = collections.defaultdict(list)
    for s in pse.SPLITS:
        built = qt.corrected(models, s)
        for score, label in SCORES.items():
            ds = qt.decisions(models, score, built)
            for m in pih.matched_compute(ds, configs(ds, n_orders)):
                diff[(label, *name(m["row"]))].append(float(m["diff"]))
    L = [f"## quicktune: {len(pse.SPLITS)} more random splits", "",
         "Regret difference at matched compute.", "",
         "| score | variant | schedule | lowest | median | highest | splits below zero |",
         "|---" * 7 + "|"]
    for (label, v, eta, param), x in diff.items():
        L.append(f"| {label} | {v} | factor {eta}, {param} | {pse.num(min(x), 2)} | "
                 f"{pse.num(st.median(x), 2)} | {pse.num(max(x), 2)} | {sum(y < 0 for y in x)}/"
                 f"{len(x)} |")
    return [*L, ""]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    for n in ("out", "trajectories", "pairs", "early", "recorded-split", "recorded-halving",
              "quicktune", "qt-scores", "qt-extract-log"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--task2", nargs="+", type=Path, required=True)
    ap.add_argument("--orders", type=int, default=ORDERS, help="tests only")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    return ap


def run(a: argparse.Namespace) -> None:
    tsv, rp = (a.out.with_name(a.out.name + x) for x in (".tsv", "_report.md"))
    if tsv.exists() or rp.exists():
        sys.exit(f"ABORT: {tsv} or {rp} exists")
    micro = a.quicktune / "micro" / "micro"
    inputs = pin([a.trajectories, a.pairs, a.early, *a.task2, a.recorded_split, a.recorded_halving,
                  a.qt_scores, a.qt_extract_log, *(micro / n for n in list(pse.PINS)[2:])],
                 a.no_pin)
    sb = rc.studentbert(a.trajectories, a.pairs, a.task2)
    old, _ = rc.quicktune(a.quicktune, a.qt_scores, a.qt_extract_log)
    before = {b: check_recorded(b, configs(ds, a.orders), a.recorded_halving)
              for b, ds in (("studentbert", sb), ("quicktune", old))}
    qt = pse.QuickTune(a.quicktune, a.qt_scores, a.qt_extract_log)
    models = qt.eligible(pse.MIN_RUNS)
    built = qt.corrected(models, pse.MAIN_SPLIT)
    ds = {"studentbert": pse.held_out(sb, a.early),
          **{s: qt.decisions(models, s, built) for s in SCORES}}
    rows = {k: configs(v, a.orders) for k, v in ds.items()}
    gap = gap_to_corrected("studentbert", rows["studentbert"], a.recorded_split)
    if max(gap.values()) > 1e-9:
        sys.exit(f"ABORT: studentbert U rows differ from the corrected 12.27 by {gap}")
    qt_gap = gap_to_corrected("quicktune", rows["shrunk"], a.recorded_split)["regret"]
    L = ["# 12.34 with separate selection and reference runs and every cost counted", "",
         "Design: docs/paperC_halving_split_design.md. Checks passed: the same code gives every "
         "StudentBERT and Quick-Tune row of 12.34 on the recorded decisions, and the U rows of "
         "StudentBERT are the halving rows of the corrected 12.27. On Quick-Tune the largest "
         f"difference from those rows is {pse.num(qt_gap, 2)} points, from other random orders. "
         f"Random orders: {a.orders}. Inputs: " + ", ".join(inputs) + ".", "",
         "Negative differences favor the score.", ""]
    for k, v in ds.items():
        bench = "studentbert" if k == "studentbert" else "quicktune"
        L += [f"## {TITLES[k]}", "", *part(v, rows[k], before[bench] if k in (
            "studentbert", "shrunk") else {}, pse.ND[bench])]
        print(f"{k}: done", flush=True)
    L += ratio_part(ds, rows)
    L += split_part(qt, models, min(SPLIT_ORDERS, a.orders))
    with tsv.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["benchmark", "score", "variant", "factor", "schedule", "compute_gpu_h",
                    "regret", "ci_low", "ci_high"])
        for k, rs in rows.items():
            b, s = ("studentbert", "plain") if k == "studentbert" else ("quicktune", k)
            for r in rs:
                w.writerow([b, s, *name(r), *(repr(float(x)) for x in (
                    r["compute_gpu_h"], r["regret"], *r["ci"]))])
    L.append(f"Files: {tsv.name} {rc.md5(tsv)}")
    rp.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {tsv.name} and {rp.name} md5 {rc.md5(rp)}")


if __name__ == "__main__":
    run(parser().parse_args())
