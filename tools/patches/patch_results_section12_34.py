from __future__ import annotations

import argparse
import collections
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "bd6bc561cde1307ab01d4d9f6cb0c708"
HEAD = ("### 12.34 Prior-informed successive halving: compute saved at matched regret and regret "
        "at matched compute")
ANCHOR = "\n\n## 13. Cross-domain check"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
BF = Path("benchmark_final")
T4 = Path("/projects/algl/dai.hany/task4")
QT = Path("/projects/algl/dai.hany/quicktune")
PINNED = {
    Path("analysis/prior_informed_halving.py"): "9e8f31704210e0ef6bf2e8fe6c171200",
    Path("tests/test_prior_informed_halving.py"): "f1631d368b632887fdc4abcd836e8a8a",
    Path("analysis/noise_floor.py"): "fcc5c16b485fc061a04ff43599851224",
    Path("analysis/selective_trust.py"): "561f9d471f9df4686c35bf6f5c7129a0",
    Path("analysis/regret_compute.py"): "fd4288700ffd9af74fe92911371935ae",
    Path("analysis/nlp_budget_extension.py"): "39d08a0959e4f99f5c01510912b2b840",
    BF / "trajectories.tsv": "e93329cbc69ae8a3af843c544d43793b",
    BF / "reversal_pairs.tsv": "8f57558d142869b3e34a35ad18d095f7",
    Path("tg1_task2_kt_algebra2005.jsonl"): "268ff75c4c59a23b2fa4d9bcc85b60aa",
    Path("tg1_task2_kt_algebra2006.jsonl"): "d0f758940ee42bfdd8275e00ff12fe49",
    Path("tg1_task2_kt_assist2009.jsonl"): "5823dd2999f96921409b9cce5272d924",
    Path("tg1_task2_kt_assist2017.jsonl"): "f8a29e8c85e022e3306350ee159e31ff",
    Path("tg1_task2_kt_bridge2006.jsonl"): "38235d16b5d18d72d97bb9d8b9a9a0e0",
    Path("tg1_task2_kt_ednet.jsonl"): "59096f8a8941896c18ca60515ffdd9f2",
    Path("tg1_task2_kt_junyi.jsonl"): "bc1af53d5d042f25d57057952795dad0",
    BF / "nlp_head_pairs.tsv": "d023dd9346eb1020afa11d1dacbaf579",
    BF / "p2_head_pairs.tsv": "9123ad27c17496af7f5f51cdb1987bc1",
    BF / "p3_head_pairs.tsv": "9bad0afce43c426c8105473a6b8f918c",
    T4 / "task4_scores.jsonl": "9dfe5d930681ec04d79cb52c149bbc4e",
    T4 / "task4_scores_fresh.jsonl": "20c403eb43ade91bac987af41538299e",
    T4 / "task4_scores_p3.jsonl": "34ef47d06f1e7d155c585547a51f9220",
    QT / "qt_scores.jsonl": "b7f48f2f5c6ee9c45ce17201a6d2f9ea",
    QT / "features" / "extract_log.jsonl": "50ea8a9ba8fd20713c25211fd30c6f8e",
}
OUTPUTS = [
    ("prior_informed_halving_r3_report.md", "58c6ea7833538d026259e1f9b4d1f1d9"),
    ("prior_informed_halving_r3.tsv", "5a9ce3dccc911e96524e3c2cc692d9c9"),
    ("pih_r3_12739841.log", "6f0e52c567e0d7b7d91565cbd4facb4a"),
]
DESIGNS = [
    ("context/designs/prior_informed_halving_design.md", "15972f6a2577988f30f2ea51ad74252d"),
    ("context/designs/prior_informed_halving_amendment_1.md",
     "58b7f385228052ccc8ead06b8c8197c5"),
    ("context/designs/prior_informed_halving_note_2026-12-01.md",
     "572dab6ab7811ee609789d7ec640c878"),
]
CHECKS = [
    ("checks: 12.27 rows reproduced, halving reproduced, 10-epoch runs match their recorded runs, "
     "Quick-Tune medians reproduced"),
    ("wrote prior_informed_halving_r3.tsv and prior_informed_halving_r3_report.md md5 "
     "58c6ea7833538d026259e1f9b4d1f1d9"),
]
REPORT_CHECKS = [
    ("The static H-score choice (0.0012): the cheapest U configuration with mean regret at most "
     "this is factor 3, start 1 at 0.068 GPU-h per decision (0.0008; 95% CI of that compute with "
     "the match redone in each resample [0.019, 0.144], no match in 65 of 10,000 resamples)."),
    ("The static H-score choice (2.59): the cheapest U configuration with mean regret at most "
     "this is factor 3, rungs 1,2 (of 1,2,3) at 0.122 GPU-h per decision (1.56; 95% CI of that "
     "compute with the match redone in each resample [0.100, 0.354], no match in 4 of 10,000 "
     "resamples)."),
    ("The static H-score choice (40.56): the cheapest U configuration with mean regret at most "
     "this is factor 3, start 1 at 0.279 GPU-h per decision (11.81; 95% CI of that compute with "
     "the match redone in each resample [0.254, 0.306], no match in 0 of 10,000 resamples)."),
    ("| U | 2 | start 1 | 0.078 | 0.0007 [0.0002, 0.0013] "
     "| 0.091 | 13.0 | 0.0004 [-0.0002, 0.0011] |  |"),
    ("| U | 2 | start 5 | 0.394 | 0.0013 [0.0004, 0.0024] | 0.174 | 9.0 "
     "| 0.0011 [0.0002, 0.0022] |  |"),
    "| I1a | 2 | start 1 | 0.037 | factor 3, start 1 | 0.068 | 0.0005 [0.0001, 0.0010] |",
    "| I2 | 2 | start 1 | 0.086 | factor 2, start 1 | 0.078 | 0.0006 [0.0001, 0.0011] |",
    ("| factor 2, start 1 | 0.078 | 0.0007 | I1b | factor 2, start 5 | 0.056 | 0.021 [0.004, "
     "0.114] | 0.274 [0.156, 0.684] | 4190 | -0.0000 [-0.0005, 0.0007] |"),
    ("| factor 2, start 5 | 0.394 | 0.0013 | I0 | factor 3, start 1 | 0.076 | 0.319 [0.010, "
     "0.681] | 0.808 [0.088, 0.815] | 0 | -0.0005 [-0.0021, 0.0011] |"),
    ("| factor 2, start 5 | 0.394 | 0.0013 | I1b | factor 2, start 2 | 0.027 | 0.367 [0.112, "
     "0.815] | 0.931 [0.834, 0.962] | 2095 | -0.0000 [-0.0021, 0.0026] |"),
    ("| factor 2, start 5 | 0.394 | 0.0013 | I2 | factor 3, start 1 | 0.076 | 0.318 [0.105, "
     "0.690] | 0.807 [0.784, 0.815] | 2147 | -0.0006 [-0.0020, 0.0006] |"),
    ("| factor 3, start 1 | 0.068 | 0.0008 | I0 | factor 3, start 1 | 0.076 | -0.008 [-0.011, "
     "-0.005] | -0.113 [-0.254, -0.074] | 0 | -0.0000 [-0.0000, 0.0000] |"),
    ("| I1b | 2 | rungs 1,2,3 | 0.054 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.98 [0.05, "
     "2.02] |"),
    "| I2 | 2 | start 3 | 0.527 | factor 2, start 3 | 0.498 | 1.61 [0.19, 3.07] |",
    "| I2 | 3 | start 1 | 0.187 | factor 2, start 1 | 0.183 | 1.10 [0.27, 2.17] |",
    "| I3 | 3 | start 3 | 0.528 | factor 2, start 3 | 0.498 | -0.22 [-0.36, -0.04] |",
    ("| factor 2, rungs 1,2,3 | 0.158 | 1.37 | I0 | factor 2, rungs 1,2,3 | 0.188 | -0.029 "
     "[-0.038, -0.020] | -0.185 [-0.190, -0.181] | 0 | -0.02 [-0.03, -0.01] |"),
    "| I1a | 2 | start 2 | 0.485 | factor 2, start 1 | 0.402 | -3.63 [-7.07, -0.66] |",
    "| I1a | 3 | start 2 | 0.502 | factor 2, start 1 | 0.402 | -5.38 [-10.79, -0.86] |",
    "| I1b | 2 | start 1 | 0.090 | factor 3, start 1 | 0.279 | 18.49 [9.88, 28.06] |",
    "| I1b | 3 | start 1 | 0.066 | factor 3, start 1 | 0.279 | 21.14 [12.11, 31.02] |",
    "| I2 | 3 | start 1 | 0.335 | factor 3, start 1 | 0.279 | 16.55 [6.29, 27.69] |",
    "| I2 | 2 | start 3 | 1.546 | factor 2, start 3 | 1.441 | 37.20 [27.09, 47.66] |",
    ("| factor 2, start 1 | 0.402 | 11.15 | I1b | factor 2, start 2 | 0.182 | 0.220 [0.113, "
     "0.270] | 0.548 [0.291, 0.660] | 1265 | -0.69 [-6.65, 5.24] |"),
    ("| factor 3, start 1 | 0.279 | 11.81 | I1b | factor 2, start 2 | 0.182 | 0.098 [0.012, "
     "0.141] | 0.350 [0.041, 0.506] | 623 | -1.35 [-6.45, 3.97] |"),
]
OWN = {"12.34", "12.27", "13", "2026", "11", "24", "25", "26", "12", "01", "19", "14", "15",
       "100"}

TASK = (
    "Task: Prof. Hazra (2026-11-24, after a prior-work check and before drafting Paper C) asked "
    "for a prior-informed successive-halving test at matched regret and compute, that is, how much "
    "fine-tuning compute the transferability score saves; on 2026-11-25 she asked for compute "
    "saved at matched regret and regret at matched compute, both with paired confidence intervals "
    "(her wording paraphrased). Design: context/designs/prior_informed_halving_design.md (written "
    "2026-11-24, md5 15972f6a2577988f30f2ea51ad74252d; the variants U, I0, I1a, I1b, I2 and I3, "
    "rungs, accounting and read-outs) and its amendment 1 (written 2026-11-26, md5 "
    "58b7f385228052ccc8ead06b8c8197c5; the intervals for compute saved at matched regret, with the "
    "match redone in each resample), both written before any real-data run and kept outside the "
    "repository at Harry's request (2026-11-24), so no commit documents their dates: the analysis "
    "is designed before the run, not pre-specified; the design's docs/noise_floor_design.md means "
    "context/designs/noise_floor_design.md. Runs: the first real-data job (12285002, code 47b36cc) "
    "aborted at the reproduction check before any result, and commit 45fdb7f made the script sum "
    "the fine-tune cost in candidate order, as regret_compute does. The first completed run (job "
    "12286693, code 45fdb7f, report af4c9d421b7aa016e511037fbb99c74c) ranked H-score among all "
    "candidates in I2, not among the survivors as the design reads; a code audit found this before "
    "that report was downloaded (note of 2026-12-01), and commit bc69195 fixed it and made U's "
    "zero-regret count an expected count over the random orders "
    "(context/designs/prior_informed_halving_note_2026-12-01.md, md5 "
    "572dab6ab7811ee609789d7ec640c878). Its rerun r2 (job 12292893, report "
    "c91e701a0a59d759daf3a9d73503b689, table 5a9ce3dccc911e96524e3c2cc692d9c9) differs from the "
    "first completed run only in the I2 rows, the zero-regret column (U's values; one decimal "
    "throughout), a note defining that column and the Files line. The 2026-12-18 code audit found "
    "that the percentile's upper index is off by one when resamples drop; commit 76ae079 changed "
    "pct in analysis/prior_informed_halving.py (lines 183 to 188) to the equal-tail index xs[n - 1 "
    "- int(0.025 n)], the formula of analysis/intervals.py equal_tail. A 2026-12-19 check found "
    "that r2 dropped resamples in 132 of its 203 percentile calls (none kept in 8), and in 116 of "
    "them the kept count is not a multiple of 40, where the old index int(0.975 n) - 1 is one "
    "below the equal-tail index. The run recorded here, r3 (job 12739841, commit 1c3446e, "
    "prior_informed_halving.py 9e8f31704210e0ef6bf2e8fe6c171200, the r2 arguments with a new "
    "--out; d42f28f, an output guard, and 76ae079 are the script's only changes since r2), writes "
    "the same table as r2; its report differs from r2's in 13 lines: the Inputs line (adds "
    "selective_trust.py), the Files line and 16 interval upper ends in 11 table rows, all higher; "
    "no point value, lower end or exclusion of zero changes. The r3 interval index is a post hoc "
    "correction made after r2's results were known; it moves only upper ends. The report's "
    "sentence that the script was not run on real data before this run is fixed text in the script "
    "and is true of none of the three reports. Offline replay of recorded curves; descriptive.")

READ = (
    "_Read: the score's compute value differs by domain and by variant. The static H-score pick's "
    "regret (0.0012 test AUC on StudentBERT, 2.59 points on NLP, 40.56 top-1 points on Quick-Tune) "
    "is reached, with a mean regret at or below it (no interval for that difference), by the "
    "cheapest uninformed (U) configuration tested in each domain: 0.068 GPU-h per decision on "
    "StudentBERT (regret 0.0008; [0.019, 0.144], no match in 65 of 10,000 resamples), 0.122 on NLP "
    "(1.56; [0.100, 0.354], 4 without a match) and 0.279 on Quick-Tune (11.81; [0.254, 0.306]); no "
    "cheaper schedule was tested, so these are upper bounds on the compute needed. At matched "
    "compute (the U configuration at the nearest compute, not an equal one), no informed "
    "configuration on StudentBERT has a lower regret than U with an interval that excludes zero (0 "
    "of 30), and two have a higher one (I1a and I2 at factor 2, start 1: 0.0005 [0.0001, 0.0010] "
    "and 0.0006 [0.0001, 0.0011]). On NLP 15 of 40 have a higher regret (I1b at 8 of 8, 0.95 to "
    "0.98, for example 0.98 [0.05, 2.02]; I2 at 5 of 8, 1.10 [0.27, 2.17] to 1.61 [0.19, 3.07]; I0 "
    "and I3 at factor 3, rungs 1,2: 0.19 [0.02, 0.42] and 0.23 [0.04, 0.49]) and 1 has a lower one "
    "(I3 at factor 3, start 3: -0.22 [-0.36, -0.04], at 0.528 against U's 0.498 GPU-h). On "
    "Quick-Tune 9 of 30 have a higher regret (I2 at 6 of 6, 16.55 [6.29, 27.69] to 37.20 [27.09, "
    "47.66]; I1b at start 1, 18.49 [9.88, 28.06] and 21.14 [12.11, 31.02]; I1a at factor 3, start "
    "1, 3.12 [0.19, 6.45]) and 2 a lower one (I1a at start 2: -3.63 [-7.07, -0.66] and -5.38 "
    "[-10.79, -0.86], at 0.485 and 0.502 against U's 0.402 GPU-h). At matched regret, each saving "
    "interval covers only the resamples with a match. On StudentBERT, against factor 2, start 5 "
    "(0.394 GPU-h, regret 0.0013) every informed variant saves 0.318 to 0.367 GPU-h (5 of 5; for "
    "example I1b 0.367 [0.112, 0.815]), but U's own factor 3, start 1 (0.068 GPU-h, 0.0008) also "
    "has a lower regret, and I0 (the score as a tie-break only) saves 0.319, so changing U's "
    "schedule alone reaches a lower regret at less compute than I0, I2 and I3 (0.068 against 0.076 "
    "GPU-h); against U's cheapest configuration (factor 3, start 1) only I1b saves with an "
    "interval above zero (0.011 [0.001, 0.086], no match in 216 of 10,000 resamples), and I0, I2 "
    "and I3 cost more (-0.008 each, about the scoring time; for example I0 -0.008 [-0.011, "
    "-0.005]). On NLP none of the 18 of 40 pairs with a full-data match saves compute with an "
    "interval above zero; the 14 intervals above zero belong to pairs without a full-data match, "
    "with 4987 to 9976 of 10,000 resamples without a match; where I0 matches (7 of 8), it costs "
    "more at 5 (interval below zero at 3, for example -0.029 [-0.038, -0.020]). On Quick-Tune only "
    "I1b saves compute with a full-data match and an interval above zero (0.220 [0.113, 0.270], "
    "1265 without a match; 0.098 [0.012, 0.141], 623). 100 matched-compute and 100 matched-regret "
    "pairs are compared without a multiplicity correction, StudentBERT has 7 targets and NLP 5 "
    "tasks, and on Quick-Tune the outcome comes from the same curves as the signal and the scoring "
    "is off the axis._")

COUNTS = {
    ("studentbert", "mc", "rows"): 30, ("studentbert", "mc", "higher"): 2,
    ("studentbert", "mc", "lower"): 0,
    ("nlp", "mc", "rows"): 40, ("nlp", "mc", "higher"): 15, ("nlp", "mc", "lower"): 1,
    ("nlp", "mc", "I1b"): 8, ("nlp", "mc", "I1b", "higher"): 8, ("nlp", "mc", "I2"): 8,
    ("nlp", "mc", "I2", "higher"): 5,
    ("quicktune", "mc", "rows"): 30, ("quicktune", "mc", "higher"): 9,
    ("quicktune", "mc", "lower"): 2, ("quicktune", "mc", "I2"): 6,
    ("quicktune", "mc", "I2", "higher"): 6,
    ("studentbert", "mr", "rows"): 30, ("studentbert", "mr", "factor 2, start 5"): 5,
    ("studentbert", "mr", "factor 2, start 5", "save"): 5,
    ("studentbert", "mr", "factor 3, start 1", "save"): 1,
    ("studentbert", "mr", "factor 3, start 1", "I1b", "save"): 1,
    ("studentbert", "mr", "factor 3, start 1", "cost"): 3,
    ("nlp", "mr", "rows"): 40, ("nlp", "mr", "full"): 18, ("nlp", "mr", "full", "save"): 0,
    ("nlp", "mr", "nomatch", "save"): 14, ("nlp", "mr", "I0", "full"): 7,
    ("nlp", "mr", "I0", "full", "neg"): 5, ("nlp", "mr", "I0", "full", "cost"): 3,
    ("quicktune", "mr", "rows"): 30, ("quicktune", "mr", "full", "save"): 2,
    ("quicktune", "mr", "I1b", "full", "save"): 2,
}
IV = re.compile(r"(n/a|[+-]?\d+\.\d+) \[([+-]?\d+\.\d+), ([+-]?\d+\.\d+)\]")


def tally(report: str) -> collections.Counter:
    dom = kind = None
    t: collections.Counter = collections.Counter()
    for ln in report.split("\n"):
        if ln.startswith("## "):
            dom, kind = ln[3:].split()[0], None
        elif ln.startswith("| variant | factor | rungs | compute | U at"):
            kind = "mc"
        elif ln.startswith("| U configuration "):
            kind = "mr"
        elif not ln.startswith("|"):
            kind = kind if not ln.strip() else None
        elif kind and not ln.startswith("|---"):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            m = IV.fullmatch(c[6])
            lo, hi = (float(m.group(2)), float(m.group(3))) if m else (0.0, 0.0)
            pos, neg = ("higher", "lower") if kind == "mc" else ("save", "cost")
            tag = "none" if m is None else pos if lo > 0 else neg if hi < 0 else "zero"
            if kind == "mc":
                t.update([(dom, kind, "rows"), (dom, kind, tag), (dom, kind, c[0]),
                          (dom, kind, c[0], tag)])
                continue
            full = "nomatch" if c[4] == "none" else "full"
            t.update([(dom, kind, "rows"), (dom, kind, full), (dom, kind, full, tag),
                      (dom, kind, c[3], full), (dom, kind, c[3], full, tag), (dom, kind, c[0]),
                      (dom, kind, c[0], tag), (dom, kind, c[0], c[3], tag)])
            if full == "full" and c[6].startswith("-"):
                t[(dom, kind, c[3], full, "neg")] += 1
    return t


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def build(reports: Path) -> str:
    for p, m in PINNED.items():
        pinned(p, m)
    for name, m in OUTPUTS:
        pinned(reports / name, m)
    report = (reports / OUTPUTS[0][0]).read_text(encoding="utf-8")
    log = (reports / OUTPUTS[2][0]).read_text(encoding="utf-8")
    if re.search(r"ABORT|Traceback", log):
        sys.exit("ABORT: the run log holds an abort or a traceback; nothing written")
    lines = report.split("\n")
    missing = [c for c in REPORT_CHECKS if c not in lines]
    missing += [c for c in CHECKS if c not in log.split("\n")]
    for p, m in PINNED.items():
        if p.suffix in {".tsv", ".jsonl"} and f"{p.name} {m}" not in report:
            missing.append(f"input {p.name} {m} in the report's Inputs line")
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    t = tally(report)
    bad = {k: (t[k], v) for k, v in COUNTS.items() if t[k] != v}
    if bad:
        sys.exit(f"ABORT: table counts differ from the reading (got, expected): {bad}")
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(report)) - OWN)
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    L = [f"{HEAD} (analysis/prior_informed_halving.py, commit 1c3446e, job 12739841)", ""]
    L += wrap(TASK)
    files = [f"{p.name} {m}" for p, m in PINNED.items()] + [f"{n} {m}" for n, m in OUTPUTS]
    L += [""] + wrap("Files (md5): " + ", ".join(files) + ". The design files are outside the "
                     "repository and are cited, not pinned: " + ", ".join(
                         f"{n} {m}" for n, m in DESIGNS) + ".")
    L += ["", "Check lines, verbatim from the run log:", ""]
    L += [f"- `{c}`" for c in CHECKS]
    L += ["", "Report as written by analysis/prior_informed_halving.py (headings lowered two "
          "levels):", ""]
    for ln in report.splitlines():
        if ln.startswith("# "):
            continue
        L.append("##" + ln if ln.startswith("## ") else ln)
    while L[-1] == "":
        L.pop()
    L += [""] + wrap(READ)
    return "\n" + "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="/projects/algl/dai.hany/ci_r3_20261219",
                    help="folder holding the unpacked ci_r3_2026-12-19.zip")
    a = ap.parse_args()
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        for name, m in OUTPUTS:
            pinned(Path(a.reports) / name, m)
        print("skip (already applied): 12.34")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    if src.count(ANCHOR) != 1:
        sys.exit("ABORT: the section 13 anchor does not match exactly once; nothing written")
    out = src.replace(ANCHOR, build(Path(a.reports)) + ANCHOR, 1)
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: section 12.34")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
