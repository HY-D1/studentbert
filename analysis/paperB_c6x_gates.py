from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx
from src.rounding import round_half_up

LIMITS = {"test": 0.5, "val": 1.0}


def show(x: float) -> str:
    s = str(round_half_up(x, 4))
    return s if s.startswith("-") else "+" + s


def rerun(runs: Path, c6_runs: Path, gold: dict) -> tuple[list[str], bool]:
    want = {(t, m, gold[(t, m)]["lr"], cs.PILOT_SEED)
            for t in cs.RERUN_TARGETS for m in cs.PILOT_MODELS}
    recs = cs.load_records(runs, cs.RERUN_TARGETS)
    if set(recs) != want:
        sys.exit(f"ABORT: {len(recs)} rerun records, expected {len(want)}; missing "
                 f"{sorted(want - set(recs))}, unexpected {sorted(set(recs) - want)}")
    L = ["| target | model | rate | validation, recorded | rerun | difference | test, recorded | "
         "rerun | difference |", "|---|---|---|---|---|---|---|---|---|"]
    diffs = {"val": [], "test": []}
    for t, m, lr, s in sorted(want, key=lambda k: (k[0], cs.PILOT_MODELS.index(k[1]))):
        old = cs.read_record(c6_runs / t / m / f"lr{lr:g}_seed{s}.json", kept_pilot=True)
        new = recs[(t, m, lr, s)]
        if old["test_acc_pts"] != gold[(t, m)]["test_seed42"]:
            sys.exit(f"ABORT: {t} {m} recorded test accuracy differs from the gold table")
        if old["labels"] != new["labels"]:
            sys.exit(f"ABORT: {t} {m} labels differ between the record and the rerun")
        cells = []
        for p in ("val", "test"):
            a, b = old[f"{p}_acc_pts"], new[f"{p}_acc_pts"]
            diffs[p].append(b - a)
            cells += [str(round_half_up(a, 4)), str(round_half_up(b, 4)), show(b - a)]
        L.append(f"| {t} | {m} | {lr:g} | {' | '.join(cells)} |")
    ok = True
    for p, limit in LIMITS.items():
        mean = math.fsum(diffs[p]) / len(diffs[p])
        good = abs(mean) <= limit
        ok = ok and good
        L.append(f"\nMean {p} difference {show(mean)} points over {len(diffs[p])} runs, limit "
                 f"{limit}: {'pass' if good else 'FAIL'}.")
    return L, ok


def pilot(runs: Path, target: str, splits: Path) -> tuple[list[str], bool]:
    rows = ex.read_splits(splits)[target]
    steps = ft.EPOCHS * (len(rows["train"]) // ft.BATCH)
    labels = {s: [r[2] for r in rows[s]] for s in ("val", "test")}
    recs = cs.load_records(runs, (target,))
    problems, seconds = [], []
    for m in cs.PILOT_MODELS:
        for lr in fx.GRIDS["new"][ex.zoo(m)]:
            r = recs.get((target, m, lr, cs.PILOT_SEED))
            what = f"{m} rate {lr:g}"
            if r is None:
                problems.append(f"{what}: no finished run")
                continue
            seconds.append(r["seconds"])
            if r["nonfinite_losses"] or not all(map(math.isfinite, r["train_loss"])):
                problems.append(f"{what}: {r['nonfinite_losses']} non-finite losses")
            if r["steps"] != steps or len(r["train_loss"]) != ft.EPOCHS:
                problems.append(f"{what}: {r['steps']} steps, expected {steps}")
            if r["labels"] != labels:
                problems.append(f"{what}: labels differ from the splits file")
    n = sum(len(fx.GRIDS["new"][ex.zoo(m)]) for m in cs.PILOT_MODELS)
    L = [f"- Finished runs: {len(seconds)} of {n}; expected steps per run: {steps:,}.",
         f"- Seconds per run: {min(seconds, default=0):.0f} to {max(seconds, default=0):.0f}.",
         f"- Problems: {len(problems)}.", *(f"  - {p}" for p in problems),
         "- No accuracy is printed, by design."]
    return L, not problems


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="gate", required=True)
    r = sub.add_parser("rerun")
    r.add_argument("--c6-runs", required=True, help="the recorded C6 runs")
    r.add_argument("--gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
    p = sub.add_parser("pilot")
    p.add_argument("--target", required=True, choices=fx.TARGETS["new"])
    p.add_argument("--splits", required=True, help="c6x_splits.tsv")
    for q in (r, p):
        q.add_argument("--runs", required=True, help="the c6x_finetune.py --out folder")
        q.add_argument("--out", required=True, help="output report (.md)")
        q.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; choose a new --out")
    if not a.no_pin:
        fx.check_code()
    if a.gate == "rerun":
        gold = cs.read_gold(Path(a.gold), not a.no_pin)
        body, ok = rerun(Path(a.runs), Path(a.c6_runs), gold)
        title = "Rerun check: new campaign against the recorded C6 runs"
    else:
        if not a.no_pin and ex.md5(a.splits) != fx.SPLITS_MD5["new"]:
            sys.exit(f"ABORT: {a.splits} md5 {ex.md5(a.splits)}")
        body, ok = pilot(Path(a.runs), a.target, Path(a.splits))
        title = f"Pilot gate: {a.target}"
    design = "docs/paperB_vision_extension_design.md"
    L = [f"# {title}", "", f"Design {design} ({fx.CODE[design]}), Gates, failures and jobs.", "",
         *body, "", f"GATE {'PASS' if ok else 'FAIL'}: {a.gate}"
         + (f" {a.target}" if a.gate == "pilot" else ""), ""]
    out.write_text("\n".join(L))
    print("\n".join(L) + f"wrote {out} md5 {ex.md5(out)}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
