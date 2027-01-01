from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from analysis import paperB_stats as pb
from analysis import paperB_vision_adapt as va
from analysis import paperB_vision_extension as vx
from analysis import paperB_vision_five_seeds as v5
from scripts import c5_vision as c5
from scripts import c6x_adapt as ad
from scripts import c6x_adapt_dtd as dtd

DESIGN = "docs/paperB_final_tasks_design.md"
CODE = {**va.CODE, **v5.CODE, **dtd.CODE, "analysis/paperB_vision_adapt.py": "4487b961033c3143bb9cc76265afb9d4",
        "analysis/paperB_vision_five_seeds.py": "0e94efb52de07ed6f80ff6ff2d7c5bf8"}
TABLE_3A, FIVE_GOLD = "50815e1a34bb386f9c0a609df4d222d0", "5c3deec2eef0897abb8af9b0529a954c"
NEED = len(cv.SEEDS)


def cases_of(a: argparse.Namespace, left: set) -> list[tuple]:
    with patch.object(ad, "MAX_CHECK", dtd.CAP):
        cases = [c for c in ad.case_list(a) if c[:2] == ("3a", "new") and c[3] == dtd.TARGET]
    if {c[3:5] for c in cases} != left:
        sys.exit(f"ABORT: the cap of {dtd.CAP} gives {len(cases)} {dtd.TARGET} cases, {a.table_3a} left out {len(left)}")
    return cases


def precision(runs: dict, t: str, m: str) -> str:
    got = {runs[("lpft", t, m, s)].get("precision", "16-bit") for s in cv.SEEDS}
    if len(got) != 1:
        sys.exit(f"ABORT: {t} {m} mixes precisions {sorted(got)}")
    return got.pop()


def below(path: str) -> set:
    return {(r["zoo"], r["target"], r["model"]) for r in pb.read_tsv(path) if r["below_ref"] == "1"}


def listed(keys: set, ran: set) -> str:
    return "; ".join(f"{z} {t} {m} ({'has' if (z, t, m) in ran else 'no'} LP-FT runs)" for z, t, m in sorted(keys)) or "none"


def report(rows: list[dict], old: list[dict], three: set, five: set) -> list[str]:
    def p(x: float) -> str:
        return pb.q(x, "0.01")

    before = [r for r in old if r["reached"]]
    now = sum(r["reached"] == "yes" for r in rows)
    then = sum(r["reached"] == "yes" for r in before)
    ran = {(r["zoo"], r["target"], r["model"]) for r in (*before, *rows)}
    counts = [f"| {z} | {t} | {sum(k[:2] == (z, t) for k in three)} | {sum(k[:2] == (z, t) for k in five)} |"
              for z, t in sorted({k[:2] for k in three | five})]
    return ["## LP-FT on the 8 remaining DTD cases", "",
            f"LP-FT reaches the reference on {now} of {len(rows)} DTD cases, on {then} of the {len(before)} earlier "
            f"cases, and on {now + then} of all {len(rows) + len(before)}. Compared as numbers of correct images over "
            f"{NEED} seeds. Test accuracy in points. Normal fine-tuning stays the main result.", "",
            "| zoo | target | model | rate | reference | fine-tuned | LP-FT | reaches the reference | precision | "
            "non-finite losses |", "|---|---|---|---|---|---|---|---|---|---|",
            *(f"| {r['zoo']} | {r['target']} | {r['model']} | {r['lr']} | {p(r['reference'])} | {p(r['fine_tuned'])} | "
              f"{p(r['lpft'])} | {r['reached']} | {r['precision']} | {r['nonfinite']} |" for r in rows), "",
            "## Cases below the frozen reference", "",
            f"Three seeds: {len(three)}. Five seeds: {len(five)}.", "",
            "| zoo | target | three seeds | five seeds |", "|---|---|---|---|", *counts, "",
            f"Below with three seeds only: {listed(three - five, ran)}.",
            f"Below with five seeds only: {listed(five - three, ran)}."]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-gold", required=True, help="benchmark_final/paperB_additional/vision_extension_gold.tsv")
    ap.add_argument("--gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
    ap.add_argument("--table-3a", required=True, help="benchmark_final/paperB_additional/3_adaptation_3a.tsv")
    ap.add_argument("--five-gold", required=True, help="6_vision_five_seeds_gold.tsv")
    ap.add_argument("--frozen", required=True, help="the c6x_frozen.py score --out folder")
    ap.add_argument("--runs", required=True, help="the c6x_adapt_dtd.py --out folder")
    ap.add_argument("--out", required=True, help="output stem; existing outputs are refused")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    md, tsv = sn.new_file(a.out, ".md"), sn.new_file(a.out, ".tsv")
    tables = {z: Path(a.frozen) / f"c6x_frozen_{z}_{dtd.TARGET}.tsv" for z in cv.ZOOS}
    pins = [*((cv.REPO / rel, want) for rel, want in CODE.items()),
            (Path(a.final_gold), v5.RECORD["gold"][1]), (Path(a.table_3a), TABLE_3A), (Path(a.five_gold), FIVE_GOLD),
            *((p, v5.FROZEN_MD5[(z, dtd.TARGET)]) for z, p in tables.items())]
    for p, want in [] if a.no_pin else pins:
        c5.check_md5(p, want)
    old = pb.read_tsv(a.table_3a)
    left = {(r["target"], r["model"]): r for r in old if not r["reached"]}
    cases = cases_of(a, set(left))
    runs = va.new_runs(a, cases)
    frozen = {(z, dtd.TARGET): vx.new_frozen(Path(a.frozen), z, dtd.TARGET) for z in cv.ZOOS}
    rows = va.lpft_check(cases, va.gold_table(Path(a.final_gold)), frozen, runs)
    for r in rows:
        was = left[(r["target"], r["model"])]
        if any(abs(r[k] - float(was[k])) > va.TOL for k in ("reference", "fine_tuned")) or float(was["lr"]) != float(r["lr"]):
            sys.exit(f"ABORT: {r['target']} {r['model']} differs from its row in {a.table_3a}")
        r |= {"precision": precision(runs, r["target"], r["model"]),
              "nonfinite": sum(runs[("lpft", r["target"], r["model"], s)]["nonfinite_losses"] for s in cv.SEEDS)}
    three, five = below(a.final_gold), below(a.five_gold)
    if three != {(r["zoo"], r["target"], r["model"]) for r in old}:
        sys.exit(f"ABORT: {a.final_gold} and {a.table_3a} list different cases below the reference")
    inputs = {p.name: pb.md5(p) for p in map(Path, (a.final_gold, a.gold, a.table_3a, a.five_gold, *tables.values()))}
    L = ["# Paper B final tasks: LP-FT on the remaining DTD cases", "",
         f"Design {DESIGN} {CODE[DESIGN]}. Script md5 {pb.md5(__file__)}. Evidence class: pre-specified follow-up, fixed "
         "after the fine-tuned results and the 11 earlier LP-FT cases were read.", "",
         f"Inputs: {', '.join(f'{k} {v}' for k, v in inputs.items())}. New runs: {len(runs)}; every accuracy recomputed "
         "from the saved predictions.", "", *report(rows, old, three, five), "",
         f"Table (md5): {tsv.name} {sn.write_tsv(tsv, rows)}."]
    md.write_text("\n".join(L) + "\n")
    print(md.read_text() + f"wrote {md} md5 {pb.md5(md)}")


if __name__ == "__main__":
    main()
