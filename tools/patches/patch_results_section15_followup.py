from __future__ import annotations

import argparse
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "467a06198d78b0296bbb8f6486c9363b"
LAST = "### 15.4 Other papers' corrections (sections 1 to 11.1, 12.2, EXPERIMENTS.md)"
NUM = re.compile(r"\d+(?:\.\d+)?")
HEADING = re.compile(r"^(#+) ")
CODE = (Path("analysis/crosscheck_20261208_followup.py"), "16fab9bb52b8936c37a0e93841ce64c6")
TESTS = (Path("tests/test_crosscheck_20261208_followup.py"), "f9685abf0b12b3a9161c66b2124cd4d7")
REPORT = ("crosscheck_20261208_followup_report.md", "77073e607aca31fc100b4611a67eec01",
          "# Follow-up to the results cross-check (2026-12-08)")
SUB = {
    "S": "### 15.5 Follow-up: shared items and the follow-up report (section 0)",
    "B": "### 15.6 Follow-up: Paper B (section 14.10)",
    "C": "### 15.7 Follow-up: Paper C (sections 12.30, 12.31; 15.2)",
    "O": "### 15.8 Follow-up: other papers (section 11; 15.4)",
}
OWN = {"0", "15", "15.1", "15.2", "15.3", "15.4", "15.5", "15.6", "15.7", "15.8"}

CHECKS = [
    "check: F1 StudentBERT fine-tuning seeds 1, 2, 3, 4, 5, 6, 7, 42; outside the six: "
    "W7 C-drop dropout "
    "seed 6 6 executions; W7 C-drop dropout seed 7 7 executions; NLP estimator seeds 1, 2, 3, 4, "
    "5, 6, 7, 8, 42; Quick-Tune estimator seeds 1, 2, 42; StudentBERT estimator seeds 1, 2, 42; "
    "outside the primary analysis 1651 rows, seeds outside the six in 16 executions",
    "| task4_scores.jsonl | 1, 2, 42 | 630 |",
    "| task4_scores_fresh.jsonl | 3, 4, 5 | 630 |",
    "| task4_scores_p3.jsonl | 6, 7, 8 | 630 |",
    "check: F2 3 decisions tied at 4 dp, 21 of 21 with a single maximum at full precision; "
    "full-precision pick equals rule F in 21 and rule N in 18 of 21; floor 0.0003 (0.000252089), "
    "zero regret 15 of 21; spread cells tied at 4 dp 3 of 42, picks changed 3; spread range "
    "recorded rule 0.0001 to 0.0009, full precision 0.0001 to 0.0004",
    "| assist2009/2 | src:algebra2006, src:assist2009 | src:algebra2006 0.8898129580291839; "
    "src:assist2009 0.8898185717070637 | src:assist2009 | 5.6e-06 | src:assist2009 | "
    "src:algebra2006 |",
    "| assist2009/42 | src:ednet, src:junyi | src:ednet 0.8900517360885482; src:junyi "
    "0.890141957458791 | src:junyi | 9e-05 | src:junyi | src:ednet |",
    "| bridge2006/2 | src:algebra2006, src:bridge2006 | src:algebra2006 0.7881806954865563; "
    "src:bridge2006 0.7881895089572664 | src:bridge2006 | 8.8e-06 | src:bridge2006 | "
    "src:algebra2006 |",
    "| 2 | 0.0009 | 0.000321901 | 0.0003 |",
    "| 42 | 0.0003 | 0.000056233 | 0.0001 |",
    "check: F3 duplicate medians, banners 0.0199 to 0.0423 (max 0.0700); W&B full precision "
    "0.0199 to 0.0422 (max 0.0699); assist2017 d2 0.042239397 at full precision",
    "| assist2017 d1 | 0.01985 | 0.0199 | 0.019897558 | 0.0199 | 0.0700 | 0.069925 |",
    "check: F4 7 Quick-Tune cells, 7 equal on the stored and the snapped values, 7 exact ties at "
    "2 places on the snapped values; largest deviation of a value read 3.61e-06 (tolerance 1e-05, "
    "smallest spacing 0.0177); runs off their task's grid 0; C3 0.08; C4 25.63; C5 25.63; C6 "
    "25.63; C8 23.63; C9 0.63; C10 0.63",
]

TASK_S = (
    "Task: Harry (2026-12-08) asked that the open items of section 15 be checked against the "
    "cluster's logs and data before any fix: section 0's seed and provenance lines, and four "
    "soundness questions (the 4 dp ties behind PC-1, PB-12 as one comparison among several, "
    "whether the Quick-Tune ties of PC-5 are ties of the true accuracies, and the section 11 "
    "duplicate medians at full precision). Evidence class: post hoc, descriptive. "
    "analysis/crosscheck_20261208_followup.py recomputes from pinned inputs and changes no rule "
    "and no result. It aborts unless F2 reproduces the floor 0.0003 and the 12.30 seed spread by "
    "the recorded rule, F3 the section 11 values as printed (0.0198 and 0.0423 for assist2017, "
    "largest difference 0.0700), and F4 the stored-value cells of the cross-check. It was run on "
    "md5-verified copies of the cluster inputs while it was written. After the first runs the F4 "
    "statistics were restricted to the runs the cells read and the seed spread was added to F2. "
    "After an independent review of the first report, on the same data: the F4 tolerance was "
    "lowered from 1e-4 to 1e-5 (at 1e-4 the first fitting n was too small for some runs with "
    "large evaluation sets, which inflated the reported deviation), a check that each inferred n "
    "divides the largest n of its task and a count of constant runs were added, F2 gained the "
    "gaps between the tied "
    "candidates, F2 and F3 gained the reproduction checks above, and F1 now counts executions, "
    "lists the rows outside the primary analysis and says StudentBERT instead of KT (its rows "
    "include the dropout, next-skill and probe tasks, not only knowledge tracing). No cell value "
    "changed. This patcher pins the "
    "report, and on the cluster it checks the report the script writes there against the same "
    "md5. Rounding: the exact value, rounded once, ties half away from zero.")
TASK_B = (
    "Task: the PB-12 question of 15.5. Evidence class: post hoc, read from RESULTS.md 14.10, "
    "docs/paperB_c2_racing_design.md and docs/paperB_c2_racing_amendment1.md; nothing is "
    "recomputed.")
TASK_C = (
    "Task: the PC-1 and PC-5 questions of 15.5. Evidence class: post hoc; the values are in parts "
    "F2 and F4 of the report in 15.5.")
TASK_O = (
    "Task: the section 11 question of 15.5. Evidence class: post hoc; the values are in part F3 "
    "of the report in 15.5.")

ITEMS_S = [
    ("PS-3 (0). \"up to 6 (42, 1, 2, 3, 4, 5)\": in the primary analysis of executions.tsv the "
     "StudentBERT fine-tunes (all tasks) use seeds 42 and 1 to 7; seeds 6 and 7 appear only in "
     "the W7 dropout runs of the 8.2 grid (6 and 7 executions, 24 and 28 rows; report part F1), "
     "rows outside the primary analysis also carry them (16 executions), and 3 executions have "
     "no fine-tuning seed. The NLP estimator scores and short fine-tunes use "
     "42 and 1 to 8 (task4_scores.jsonl 1, 2, 42; task4_scores_fresh.jsonl 3, 4, 5; "
     "task4_scores_p3.jsonl 6, 7, 8); the estimator scores on StudentBERT (the tg1_task2_kt "
     "files) and on Quick-Tune use 42, 1, 2. Read: StudentBERT fine-tuning seeds up to 6 (42 and "
     "1 to 5; some sections use 42, 1, 2 only), except the 8.2 dropout grid (and the section 8 "
     "summary and 15.4, which quote it), which uses 42 and 1 to 7; NLP seeds 42 and 1 to 8; "
     "estimator seeds 42, 1, 2 on "
     "StudentBERT and Quick-Tune.",
     ["up to 6 (42, 1, 2, 3, 4, 5)",
      "### 8.2 EdNet dropout at n3000: corrected full 8-seed grid"]),
    ("PS-4 (0). \"each number traces to a W&B run + committed config\": not every value does. "
     "Section 12 records 4 log-only executions among its 1,767 (\"1,763 W&B-verified, 4 "
     "log-only\"); the NLP gold is the published means of the paper's Table 2 "
     "(configs/task4/bassignana2022_table2.tsv), and the NLP scripts (scripts/task4_*.py) log "
     "nothing to W&B; the Quick-Tune values come from the Quick-Tune meta-dataset; PO-3 (15.4) "
     "read the cells of 3.3, 8.2 and 11 on 4 dp log banners (section 11 itself names no basis; "
     "15.8, PO-11); and the values of 15.4, PO-8 have no surviving source. Read: the StudentBERT "
     "fine-tunes trace to W&B runs and committed configs, with these exceptions.",
     ["each number traces to a W&B run + committed config",
      "1,763 W&B-verified, 4 log-only",
      "4 dp log banners for 3.3, 8.2 and 11"]),
]
READ_S = (
    "_Read: section 0's seed line understates the seeds used (StudentBERT fine-tunes 42 and 1 to "
    "7, NLP 42 and 1 to 8), and its provenance line holds for the StudentBERT fine-tunes, with the "
    "exceptions listed in PS-4._")

ITEMS_B = [
    ("PB-14 (14.10; 15.1, PB-12). PB-12 is one of 7 paired comparisons in the StudentBERT "
     "matched-compute table of 14.10 (6 on NLP), each with a 95% cluster-bootstrap interval for "
     "that comparison alone. Neither 14.10, docs/paperB_c2_racing_design.md nor its amendment 1 "
     "adjusts for multiple comparisons; the design (lines 88 to 90) notes that several "
     "comparators are checked and only says that a single dominating comparator whose interval "
     "spans zero is reported as such, not as a clear loss. PB-12's upper end, -0.000025, is close "
     "to zero, and whether it excludes zero after an adjustment was not computed. Read PB-12's "
     "\"the interval excludes zero\" as unadjusted.",
     ["##### Matched compute: override rule at epoch 3 against racing",
      "The interval excludes zero: yes (upper end -0.000025)."]),
]
READ_B = (
    "_Read: PB-12 is an unadjusted interval, one of 7 StudentBERT comparisons in 14.10; no "
    "adjusted interval was computed._")

ITEMS_C = [
    ("PC-6 (15.2, PC-1; 12.30). At full precision (the W&B best validation AUC; report part F2) "
     "the 3 decisions tied at 4 dp are not tied: assist2009/2 src:assist2009 0.8898185717070637 "
     "against src:algebra2006 0.8898129580291839 (gap 5.6e-06); assist2009/42 src:junyi "
     "0.890141957458791 against src:ednet 0.8900517360885482 (gap 9e-05); bridge2006/2 "
     "src:bridge2006 0.7881895089572664 against src:algebra2006 0.7881806954865563 (gap "
     "8.8e-06). In each the higher one is the pick of the floor's rule (H-score order), so at "
     "full precision no decision is tied, the pick is that of the floor's rule in 21 of 21, and "
     "the floor is 0.0003 (0.000252089, zero regret on 15 of 21). PC-1's candidate-name value "
     "0.0005 comes only from the 4 dp values; the gaps are small, so the full-precision order "
     "itself is a difference of a few millionths of AUC in two of the three.",
     ["By candidate name the floor is 0.0005 (0.000521290) with zero regret on 14 of 21;"]),
    ("PC-7 (12.30, 12.30 Read). The spread over the 6 fine-tuning seeds, \"seed 1 0.0004, seed 2 "
     "0.0009, seed 3 0.0001, seed 4 0.0001, seed 5 0.0004, seed 42 0.0003; range 0.0001 to "
     "0.0009\", rests on the same 3 ties (3 of the 42 target-seed cells tie at 4 dp, and the "
     "candidate name picks the source with the lower full-precision AUC in each). At full "
     "precision no cell ties and the spread is seed 1 0.0004, seed 2 0.0003, seed 3 0.0001, seed "
     "4 0.0001, seed 5 0.0004, seed 42 0.0001; range 0.0001 to 0.0004. Both readings are in the "
     "report; the 12.30 Read's \"0.0001 to 0.0009 over the 6 seeds\" is the recorded rule's, and "
     "at full precision it is 0.0001 to 0.0004.",
     ["seed 1 0.0004, seed 2 0.0009, seed 3 0.0001, seed 4 0.0001, seed 5 0.0004, seed 42 0.0003; "
      "range 0.0001 to 0.0009.",
      "0.0001 to 0.0009 over the 6 seeds"]),
    ("PC-8 (15.2, PC-5). Each stored Quick-Tune accuracy the PC-5 cells read lies within "
     "3.61e-06 of 100 k / n, with n the smallest evaluation-set size (up to 20000) at which all "
     "50 stored values of the run lie within 1e-05 of such a multiple (report part F4). n is "
     "inferred from the values, not read from Quick-Tune's split code. A run whose values are all "
     "equal (11, 18 and 152 runs in the three sets) fits a coarser grid, so for it n is not an "
     "evaluation-set size; every other run has n of at least 76. Every inferred n divides the "
     "largest n of its task, and the largest deviation is far below the smallest grid "
     "spacing (0.0177). On these snapped values every Quick-Tune cell of PC-5 (C3, C4 to C6, C8 "
     "to C10) has the same exact value as on the stored binary values, with no change of leader, "
     "choice or followed set, so the 7 ties hold on both readings. The snapped values remain an "
     "inference, not a measurement.",
     []),
]
READ_C = (
    "_Read: at full precision the 3 ties behind the StudentBERT floor resolve to the floor's own "
    "picks, so the floor is 0.0003 with no ties; the seed spread is 0.0001 to 0.0004 at full "
    "precision against 0.0001 to 0.0009 by the recorded rule; the 7 Quick-Tune ties of PC-5 hold "
    "on the snapped accuracies._")

ITEMS_O = [
    ("PO-11 (11; 15.4, PO-3). \"differ by up to 0.0700 AUC, median 0.0198 to 0.0423 depending on "
     "the cell\" describes the 24 duplicated runs of the 1,366 row (48 executions); section 11 "
     "names no basis. On the 4 dp log banners (report part F3) the medians are 0.0199 "
     "(assist2017 d1, exact 0.01985, printed toward zero as 0.0198; PO-3), 0.0423 (assist2017 "
     "d2, exact 0.04225), 0.0403 (junyi d1) and 0.0209 (junyi d2), largest difference 0.0700; on "
     "the full-precision W&B values they are 0.0199, 0.0422, 0.0404 and 0.0209, largest "
     "difference 0.0699. PO-3's \"the 3.3 and 11 cells were not recomputed at full precision\" "
     "no longer holds for section 11. Read: differ by up to 0.0699 AUC, median 0.0199 to 0.0422 "
     "depending on the cell (W&B full precision).",
     ["0.0700 AUC, median 0.0198 to 0.0423 depending on the cell",
      "24 runs were executed TWICE",
      "the 3.3 and 11 cells were not recomputed at full precision"]),
]
READ_O = (
    "_Read: at full precision the 24 duplicated runs of the 1,366 row (48 executions) differ by "
    "up to 0.0699 AUC, with medians 0.0199 to 0.0422 by cell._")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")


def wrap(text: str, first: str = "", rest: str = "") -> list[str]:
    return textwrap.wrap(text, width=100, initial_indent=first, subsequent_indent=rest,
                         break_long_words=False, break_on_hyphens=False)


def flat(s: str) -> str:
    return " ".join(s.split())


def lower(ln: str) -> str:
    m = HEADING.match(ln)
    if not m:
        return ln
    if len(m.group(1)) not in (2, 3):
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def check_all(reports: Path) -> str:
    pinned(*CODE)
    pinned(*TESTS)
    pinned(reports / REPORT[0], REPORT[1])
    report = (reports / REPORT[0]).read_text(encoding="utf-8")
    lines = set(report.split("\n"))
    for c in CHECKS:
        if c not in lines:
            sys.exit(f"ABORT: check line not in the report: {c!r}; nothing written")
    return report


def body(report: str) -> list[str]:
    lines = report.rstrip("\n").split("\n")
    if lines[0] != REPORT[2] or lines[1] != "":
        sys.exit("ABORT: the report does not start with its title; nothing written")
    for part in ("F1", "F2", "F3", "F4"):
        if not any(ln.startswith(f"check: {part} ") for ln in lines):
            sys.exit(f"ABORT: the report has no {part} check line; nothing written")
    return [lower(ln) for ln in lines[2:]]


def items_block(items: list, src_flat: str, known: set[str]) -> list[str]:
    L: list[str] = []
    for text, quotes in items:
        for q in quotes:
            if flat(q) not in src_flat:
                sys.exit(f"ABORT: quoted text not in RESULTS.md: {q!r}; nothing written")
        extra = sorted(set(NUM.findall(text)) - known)
        if extra:
            sys.exit(f"ABORT: numbers in an item that neither the report nor RESULTS.md holds: "
                     f"{extra}; nothing written")
        L += wrap(text, "- ", "  ")
    return L


def sub(key: str, task: str, items: list, read: str, src: str, report: str,
        embed: bool) -> list[str]:
    known = set(NUM.findall(src)) | set(NUM.findall(report)) | OWN
    L = ["", SUB[key], ""] + wrap(task)
    if embed:
        files = [CODE, TESTS, (Path(REPORT[0]), REPORT[1])]
        L += [""] + wrap("Files (md5): " + ", ".join(f"{p.as_posix()} {m}" for p, m in files)
                         + "; the report is written to benchmark_final/ on the cluster.")
    L += ["", "Corrections:", ""] + items_block(items, flat(src), known)
    if embed:
        L += [""] + wrap(f"Report as written by {CODE[0].as_posix()}, its title replaced by this "
                         "heading and its headings lowered two levels:")
        L += [""] + body(report)
    basis = report if key != "B" else src
    extra = sorted(set(NUM.findall(read)) - set(NUM.findall(basis)) - OWN)
    if extra:
        sys.exit(f"ABORT: the {key} reading has numbers not in its basis: {extra}; nothing "
                 "written")
    return L + [""] + wrap(read)


def build(src: str, report: str) -> str:
    L = sub("S", TASK_S, ITEMS_S, READ_S, src, report, True)
    L += sub("B", TASK_B, ITEMS_B, READ_B, src, report, False)
    L += sub("C", TASK_C, ITEMS_C, READ_C, src, report, False)
    L += sub("O", TASK_O, ITEMS_O, READ_O, src, report, False)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final",
                    help="folder holding crosscheck_20261208_followup_report.md")
    a = ap.parse_args()
    report = check_all(Path(a.reports))
    src = TARGET.read_text(encoding="utf-8")
    if SUB["S"] in src:
        print("skip (already applied): 15.5 to 15.8")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.4; nothing written")
    out = src + build(src, report)
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 15.5 to 15.8")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
