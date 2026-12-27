from __future__ import annotations

import argparse
import csv
import difflib
import re
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from analysis import paperB_c6_posthoc as ph
from analysis import paperB_c6_vision as cv
from analysis import paperB_c7_estimators as c7
from analysis import paperB_stats_new as sn

AMENDMENT = "docs/paperB_vision_extension_amendment1.md"
CODE = {AMENDMENT: "41d69a735d3b86f02c1aa14f9e315c2b",
        "analysis/paperB_c6_vision.py": "78e40705383c134c0124ff3aef0dcf02",
        "analysis/paperB_c6_posthoc.py": "d258ffae6ac0d66e91ee71e32465dc2e",
        "analysis/paperB_c7_estimators.py": "929c4aebe7ba7121c994350821a6ae82",
        "analysis/paperB_stats_new.py": "996127d97961d2065f16060c79bf3772"}
GOLD = ("paperB_c6_vision_gold.tsv", "b5bdd82cc27c71dd81628bf9d213e63d")
REPORTS = {"14.14": ("paperB_c6_vision_report.md", "2d7515b799b4b4e83690275a2e8f8cd1"),
           "14.14, post hoc": ("paperB_c6_posthoc_report.md", "b6c8aec11f284ba00d302a341a9e0fe3"),
           "14.15": ("paperB_c7_estimators_report.md", "557e2a1055ac6257160bbe8e6212bf09"),
           "14.20": ("paperB_stats_new_report.md", "2cf6a2582c28a5d96961d2a1c9fa22c2")}
CASES = {("hetero", "bloodmnist", "vit_base_patch16_clip_224.laion2b"): ("3e-05", "1e-05"),
         ("hetero", "bloodmnist", "convnext_base.clip_laion2b"): ("3e-05", "1e-05")}
SKIP = re.compile(r"\b[0-9a-f]{32}\b|Command: ")
RECORDED_CELL = cv.gold_cell


def count(points: float, n: int, what: str) -> int:
    k = points * n / 100
    if abs(k - round(k)) > 1e-6:
        sys.exit(f"ABORT: {what} accuracy {points!r} is not a whole number of {n} images")
    return round(k)


def gold_cell(runs: dict, t: str, m: str, z: str) -> dict:
    keys = [(t, m, lr, s) for lr in cv.LRS[z] for s in cv.SEEDS]
    if len({runs[k]["n_val"] for k in keys}) != 1:
        sys.exit(f"ABORT: {t} {m} runs differ in the number of validation images")
    counts = {k: {**runs[k], "val": count(runs[k]["val"], runs[k]["n_val"], f"{k} validation")}
              for k in keys}
    return {**RECORDED_CELL(counts, t, m, z), "val": RECORDED_CELL(runs, t, m, z)["val"]}


def read_gold(p: Path) -> dict:
    return {(r["zoo"], r["target"], r["model"]): r
            for r in csv.DictReader(p.read_text().splitlines(), delimiter="\t")}


def check_gold(old: dict, new: dict, frozen: dict) -> dict:
    got = {k: (old[k]["lr"], new[k]["lr"]) for k in old if old[k] != new[k]}
    if set(old) != set(new) or got != CASES:
        sys.exit(f"ABORT: the corrected gold changes {got}, expected {CASES}")
    totals, means = defaultdict(dict), {}
    for (z, t, m), r in new.items():
        n = frozen[(z, t)][m]["n_test"]
        k = sum(count(float(r[f"gold_seed{s}"]), n, f"{t} {m} test") for s in cv.SEEDS)
        if totals[(z, t)].setdefault(k, r["gold_mean"]) != r["gold_mean"]:
            sys.exit(f"ABORT: {z} {t} has equal test totals {k} with different means")
        means[(z, t, m)] = (k, n * len(cv.SEEDS))
    return means


def changes(old: list[str], new: list[str]) -> tuple[list[tuple[str, str, str, str]], int]:
    a, b = ([x for x in ls if not SKIP.search(x)] for ls in (old, new))
    where, heading, header = [], "", ""
    for i, x in enumerate(a):
        if x.startswith("#"):
            heading, header = x.lstrip("# "), ""
        elif x.startswith("|---"):
            header = a[i - 1]
        elif not x.startswith("|"):
            header = ""
        where.append((heading, header))
    out = []
    for op, i, j, p, q in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if j - i != q - p:
            sys.exit(f"ABORT: the corrected report has other lines near {a[i:j] or b[p:q]}")
        out += [(*where[r], a[r], b[p + r - i]) for r in range(i, j)]
    return out, len(a)


def show(rows: list[tuple[str, str, str, str]]) -> list[str]:
    L, last = [], None
    for heading, header, old, new in rows:
        if (heading, header) != last:
            L += ["", f"{heading}:", ""]
            if header:
                L += ["| version " + header, "|---" + re.sub(r"[^|]+", "---", header)]
        elif not header:
            L.append("")
        L += [f"| {v} {x}" if header else f"- {v}: {x.removeprefix('- ')}"
              for v, x in (("recorded", old), ("corrected", new))]
        last = (heading, header)
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="the c6_finetune.py output folder")
    ap.add_argument("--frozen", required=True, help="folder with the 8 c6_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--published", required=True, help="pinned TSV of published accuracies")
    ap.add_argument("--c7-scores", required=True, help="folder with the 10 C7 score files")
    ap.add_argument("--lead-logs", required=True, help="folder with the two LEAD job logs")
    for k in ("c4-values", "c4-rankings", "c5-runs", "c5-targets"):
        ap.add_argument(f"--{k}", required=True, help="input of analysis/paperB_stats_new.py")
    ap.add_argument("--recorded", required=True, help="folder of the recorded gold and reports")
    ap.add_argument("--out", required=True, help="new folder for the corrected files")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out, rec, off = Path(a.out), Path(a.recorded), ["--no-pin"] if a.no_pin else []
    if out.exists():
        sys.exit(f"ABORT: {out} exists; give a new --out")
    if not a.no_pin:
        for p, want in [*((cv.REPO / r, h) for r, h in CODE.items()),
                        *((rec / n, h) for n, h in (GOLD, *REPORTS.values()))]:
            if cv.md5(p) != want:
                sys.exit(f"ABORT: {p} md5 {cv.md5(p)}, expected {want}")
    out.mkdir(parents=True)
    stem, gold, table = out / "paperB_c6_vision", out / GOLD[0], out / "paperB_c6_vision.tsv"
    with patch.object(cv, "gold_cell", gold_cell):
        cv.main(["--runs", a.runs, "--frozen", a.frozen, "--published", a.published,
                 "--out", str(stem), *off])
    old, new = read_gold(rec / GOLD[0]), read_gold(gold)
    totals = check_gold(old, new, cv.load_frozen(Path(a.frozen), not a.no_pin))
    g, t = cv.md5(gold), cv.md5(table)
    with (patch.object(ph, "GOLD_MD5", g), patch.object(c7, "C6_GOLD_MD5", g),
          patch.object(c7, "C6_TABLE_MD5", t),
          patch.dict(sn.PINNED, {"c6_gold": g, "c6_table": t})):
        ph.main(["--gold", str(gold), "--frozen", a.frozen,
                 "--out", str(out / REPORTS["14.14, post hoc"][0]), *off])
        c7.main(["--frozen", a.frozen, "--c6-table", str(table), "--gold", str(gold), "--scores",
                 a.c7_scores, "--lead-logs", a.lead_logs, "--out",
                 str(out / "paperB_c7_estimators"), *off])
        sn.main(["--c6-gold", str(gold), "--c6-table", str(table), "--c4-values", a.c4_values,
                 "--c4-rankings", a.c4_rankings, "--c5-runs", a.c5_runs, "--c5-targets",
                 a.c5_targets, "--out", str(out / "paperB_stats_new"), *off])
    L = ["# Correction of two BloodMNIST rates in the C6 gold", "",
         f"Rule: {AMENDMENT} ({CODE[AMENDMENT]}). Validation accuracies are compared as numbers of "
         "correct images, the smaller rate wins a tie. The recorded scripts are rerun unchanged "
         "with the corrected gold; every other row of the gold table is equal to the recorded one.",
         "", "| zoo | target | model | recorded rate | rate by the rule | recorded gold | "
         "corrected gold | correct test images over 3 seeds |", "|---|---|---|---|---|---|---|---|"]
    for k, (lr0, lr1) in CASES.items():
        L.append(f"| {' | '.join(k)} | {lr0} | {lr1} | {cv.q(float(old[k]['gold_mean']), 4)} | "
                 f"{cv.q(float(new[k]['gold_mean']), 4)} | {totals[k][0]:,} of {totals[k][1]:,} |")
    for sec, (name, _) in REPORTS.items():
        rows, n = changes((rec / name).read_text().splitlines(), (out / name).read_text().splitlines())
        L += ["", f"## Section {sec}: {len(rows)} of {n} lines change", *show(rows)]
        print(f"{sec}: {len(rows)} of {n} lines change")
    L += ["", "Corrected files (md5):", "",
          *(f"- {p.name} {cv.md5(p)}" for p in sorted(out.iterdir()))]
    dest = out / "correction.md"
    dest.write_text("\n".join(L) + "\n")
    print(f"wrote {dest} md5 {cv.md5(dest)}")


if __name__ == "__main__":
    main()
