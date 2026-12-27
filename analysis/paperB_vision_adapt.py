from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis import paperB_c5_vision as c5a
from analysis import paperB_c6_vision as cv
from analysis import paperB_stats as pb
from analysis import paperB_vision_extension as ve
from scripts import c5_vision as c5
from scripts import c6x_adapt as ad
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx

DESIGN = "docs/paperB_vision_extension_design.md"
CODE = {**ad.CODE, **cv.CODE, **c5a.CODE,
        "analysis/paperB_c5_vision.py": "ee6c71a2d4e48d1d9ce9b75c58d01a3a",
        "analysis/paperB_vision_extension.py": "e6b141ebfc2bf217226416789b08c83d",
        "scripts/c6x_adapt.py": "e84eb59d3cf870967cfec7203cdb0837"}
TABLE_1418 = "fce72b34a21d94d983a19a297bf84d47"
TOL = 1e-9


def gold_table(path: Path) -> dict[tuple[str, str], dict]:
    return {(r["target"], r["model"]): {"lr": float(r["lr"]), "mean": float(r["gold_mean"]),
                                        **{s: float(r[f"gold_seed{s}"]) for s in cv.SEEDS}}
            for r in pb.read_tsv(str(path))}


def read_run(p: Path, want: dict) -> dict:
    r = json.loads(p.read_text())
    got = {k: r.get(k) for k in want}
    if got != want:
        sys.exit(f"ABORT: {p} holds {got}, expected {want}")
    npz = p.with_suffix(".npz")
    if pb.md5(npz) != r["preds_md5"]:
        sys.exit(f"ABORT: {npz} md5 differs from its record")
    with np.load(npz) as z:
        for s in ("val", "test"):
            y = z[f"{s}_labels"]
            if len(y) != r[f"n_{s}"] or r[f"{s}_acc_pts"] != 100.0 * float((z[f"{s}_preds"] == y).mean()):
                sys.exit(f"ABORT: {p} {s} accuracy or count differs from its predictions")
    if (r["trainable_params"] < r["total_params"]) != (r["regime"] == "block"):
        sys.exit(f"ABORT: {p} trains {r['trainable_params']} of {r['total_params']} parameters")
    return r


def new_runs(a: argparse.Namespace, cases: list[tuple]) -> dict[tuple, dict]:
    root, out = Path(a.runs), {}
    for _, source, g, t, m, lr, _ in cases:
        if source != "new":
            continue
        head = {"readout_md5": ad.readout(a, ad.ex.zoo(m), t, m)[1]} if g == "lpft" else {}
        for s in cv.SEEDS:
            out[(g, t, m, s)] = read_run(root / g / t / m / f"seed{s}.json", {
                "regime": g, "target": t, "model": m, "seed": s, "lr": float(lr),
                "script_md5": CODE["scripts/c5_vision.py"], **head})
    have = {p for p in root.rglob("*") if p.is_file()}
    want = {root / g / t / m / f"seed{s}{e}" for g, t, m, s in out for e in (".json", ".npz")}
    if have != want:
        sys.exit(f"ABORT: {root} holds {len(have - want)} files that no case asks for, first "
                 f"{sorted(have - want)[:1]}")
    return out


def adaptation(frozen: dict, gold: dict, runs: dict) -> tuple[dict, dict]:
    full = {k: v for k, v in gold.items() if k[0] in c5a.TARGETS and k[1] in c5a.HETERO}
    g = c5a.golds(frozen, full, runs)
    return g, c5a.outcomes(frozen, g)


def check_1418(res: dict, table: Path) -> None:
    old = {(r["target"], r["regime"], r["gold"]): r for r in pb.read_tsv(str(table))}
    rows = c5a.tsv_rows(res)
    bad = [(r["target"], r["regime"], r["gold"], k) for r in rows for k, v in r.items()
           if k not in ("target", "regime", "gold")
           and abs(float(v) - float(old[(r["target"], r["regime"], str(r["gold"]))][k])) > TOL]
    if bad or len(old) != len(rows):
        sys.exit(f"ABORT: {len(bad)} values of 14.18 are not reproduced, first {bad[:1]}")


def check_references(path: Path, frozen: dict) -> None:
    for r in pb.read_tsv(str(path)):
        ref = frozen[(r["zoo"], r["target"])][r["model"]]["ref"]
        below = ref - float(r["gold_mean"]) > TOL
        if abs(float(r["ref_test"]) - ref) > TOL or below != (r["below_ref"] == "1"):
            sys.exit(f"ABORT: {path} {r['target']} {r['model']} has reference {r['ref_test']}, below_ref "
                     f"{r['below_ref']}; the frozen table has {ref!r}")


def lpft_check(cases: list[tuple], final: dict, frozen: dict, runs: dict) -> list[dict]:
    out = []
    for part, source, _, t, m, lr, _ in cases:
        if part != "3a":
            continue
        z = ad.ex.zoo(m)
        ref, n = frozen[(z, t)][m]["ref"], frozen[(z, t)][m]["n_test"]
        row = {"zoo": z, "target": t, "model": m, "lr": lr, "runs": source, "reference": ref,
               "fine_tuned": final[(t, m)]["mean"], "lpft": math.nan, "reached": ""}
        if source != "not run":
            hits = sum(ve.hits(runs[("lpft", t, m, s)]["test_acc_pts"], n, f"{t} {m}") for s in cv.SEEDS)
            row |= {"lpft": 100 * hits / (len(cv.SEEDS) * n),
                    "reached": "yes" if hits >= len(cv.SEEDS) * ve.hits(ref, n, f"{t} {m}") else "no"}
        out.append(row)
    return out


def replaced_gaps(rows: list[dict], final: dict, frozen: dict) -> list[dict]:
    out = []
    for z, ms in cv.ZOOS.items():
        for t in cs.ORDER:
            new = {r["model"]: r["lpft"] for r in rows
                   if (r["zoo"], r["target"]) == (z, t) and r["reached"]}
            if not new:
                continue
            cell = frozen[(z, t)]
            gold = {m: final[(t, m)]["mean"] for m in ms}
            ref = {m: cell[m]["ref"] for m in ms}
            for e in ve.MAIN:
                before, after = (ve.judge({m: cell[m][e] for m in ms}, ref, g, f"{z} {t} {e}")
                                 for g in (gold, {**gold, **new}))
                out.append({"zoo": z, "target": t, "estimator": e, "cases": len(new),
                            "gap": before["gap"] if before else math.nan,
                            "gap_lpft": after["gap"] if after else math.nan})
    return out


def report_3a(rows: list[dict], gaps: list[dict]) -> list[str]:
    q, p = functools.partial(pb.q, places="0.0001", sign=True), functools.partial(pb.q, places="0.01")
    ran = [r for r in rows if r["reached"]]
    L = ["## Experiment 3a: LP-FT for models below their frozen reference", "",
         f"Cases with a mean gold below the frozen reference: {len(rows)}; with LP-FT runs: {len(ran)}; "
         f"beyond the cap, not run: {len(rows) - len(ran)}. LP-FT reaches the reference or more on "
         f"{sum(r['reached'] == 'yes' for r in ran)} of {len(ran)}, compared as numbers of correct "
         "images over the 3 seeds. Test accuracy in points; 'runs' says where the LP-FT runs come from.",
         "", "| zoo | target | model | rate | runs | reference | fine-tuned | LP-FT | reaches the "
         "reference |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['zoo']} | {r['target']} | {r['model']} | {r['lr']} | {r['runs']} | {p(r['reference'])} | "
          f"{p(r['fine_tuned'])} | {p(r['lpft']) if r['reached'] else ''} | {r['reached']} |" for r in rows]
    L += ["", "Check only: the gaps with the LP-FT value in place of the gold for the cases that were "
          "run. Normal fine-tuning stays the main result.", "",
          "| zoo | target | estimator | cases replaced | gap | gap with LP-FT |", "|---|---|---|---|---|---|"]
    return L + [f"| {g['zoo']} | {g['target']} | {g['estimator']} | {g['cases']} | "
                + ("not defined | not defined |" if math.isnan(g["gap"]) else
                   f"{q(g['gap'])} | {q(g['gap_lpft'])} |") for g in gaps]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-gold", required=True, help="the paperB_vision_extension.py gold table")
    ap.add_argument("--gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
    ap.add_argument("--c6-frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--frozen", required=True, help="the c6x_frozen.py score --out folder")
    ap.add_argument("--c5-runs", required=True, help="the runs folder of 14.18")
    ap.add_argument("--c5-readouts", required=True, help="the readouts folder of 14.18")
    ap.add_argument("--c5-table", required=True, help="benchmark_final/paperB_c5_vision.tsv")
    ap.add_argument("--refits", required=True, help="the paperB_vision_resample.py refit --out folder")
    ap.add_argument("--runs", required=True, help="the c6x_adapt.py train --out folder")
    ap.add_argument("--out", required=True, help="stem: <stem>.md, <stem>_3a.tsv and <stem>_3b.tsv")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    md, t3a, t3b = (Path(a.out + s) for s in (".md", "_3a.tsv", "_3b.tsv"))
    if any(p.exists() for p in (md, t3a, t3b)):
        sys.exit(f"ABORT: an output of {a.out} exists; choose a new --out")
    if not a.no_pin:
        for p, want in [*((cv.REPO / r, h) for r, h in CODE.items()), (Path(a.c5_table), TABLE_1418)]:
            c5.check_md5(p, want)
    final = ad.read_final(Path(a.final_gold))
    recorded = c5.read_gold_rates(Path(a.gold), not a.no_pin)
    cases = ad.adaptation_cases(final, recorded)
    new = [t for t in fx.TARGETS["new"] if any(k[0] == t for k in final)]
    frozen = cv.load_frozen(Path(a.c6_frozen), not a.no_pin)
    frozen |= {(z, t): ve.new_frozen(Path(a.frozen), z, t) for z in cv.ZOOS for t in new}
    check_references(Path(a.final_gold), frozen)
    log = Path(a.c5_readouts) / "readout_log.jsonl"
    if not a.no_pin:
        c5.check_md5(log, ad.READOUTS_MD5)
    old = c5a.load_c5(Path(a.c5_runs), recorded, c5.readout_md5s(log.parent), CODE["scripts/c5_vision.py"])
    check_1418(adaptation(frozen, gold_table(Path(a.gold)), old)[1], Path(a.c5_table))
    added, gold = new_runs(a, cases), gold_table(Path(a.final_gold))
    changed = {(t, m) for part, *_, t, m, _, _ in cases if part == "3b"}
    runs = {k: v for k, v in old.items() if (k[1], k[2]) not in changed} | added
    core = {k: v for k, v in runs.items() if (k[1], k[2]) in recorded}
    g, res = adaptation(frozen, gold, core)
    checked = lpft_check(cases, gold, frozen, runs)
    gaps = replaced_gaps(checked, gold, frozen)
    for p, rows in ((t3a, checked), (t3b, c5a.tsv_rows(res))):
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["none"], delimiter="\t",
                               lineterminator="\n")
            w.writeheader()
            w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    kept = sum(k in old and old[k] is v for k, v in core.items())
    broken = [f"{' '.join(map(str, k))} ({r['nonfinite_losses']})" for k, r in sorted(added.items())
              if r["nonfinite_losses"]]
    moved = [f"{t} {m} {recorded[(t, m)]:g} to {final[(t, m)]['lr']:g}" for t, m in sorted(changed)]
    inputs = {"final gold": a.final_gold, "recorded gold": a.gold, "table of 14.18": a.c5_table}
    L = ["# Paper B experiment 3: LP-FT check and adaptation runs at changed rates", "",
         f"Design {DESIGN} {fx.CODE[DESIGN]}. Script md5 {pb.md5(__file__)}. Evidence class: "
         "pre-specified.", "",
         f"Inputs: {', '.join(f'{k} {pb.md5(v)}' for k, v in inputs.items())}. New runs: {len(added)}, with "
         f"a non-finite loss: {len(broken)}{' (' + ', '.join(broken) + ')' if broken else ''}; "
         f"runs of 14.18 read: {len(old)}, kept at an unchanged rate: {kept}. "
         "Every accuracy recomputed from the saved predictions. Reproduced first: every value of the "
         "table of 14.18, from the recorded gold.", "", *report_3a(checked, gaps), "",
         "## Experiment 3b: adaptation regimes on the final gold", "",
         f"Heterogeneous cases on {' and '.join(c5a.TARGETS)} with a changed rate: {len(changed)}"
         + (f" ({', '.join(moved)})" if moved else "")
         + ". F is the final gold here, not the gold of 14.14. Definitions and direction counts as in 14.18."]
    L = c5a.report(res, g, c5a.directions(res), core, L)
    L += ["", f"Tables: {t3a.name} {pb.md5(t3a)}, {t3b.name} {pb.md5(t3b)}."]
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L) + f"\nwrote {md} md5 {pb.md5(md)}")


if __name__ == "__main__":
    main()
