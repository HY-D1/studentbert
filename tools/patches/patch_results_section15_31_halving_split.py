from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "1e3f97cca01527cda0283be38a7e8f19"
LAST = "### 15.30 Paper C: a score combined with early results, with a weight learned from other tasks"
HEAD = "### 15.31 Paper C: 12.34 with separate selection and reference runs and every cost counted"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b")
SCRIPT = "analysis/paperC_halving_split.py"
CODE = {
    "docs/paperC_halving_split_design.md": "7b6c4e0892ceefd94fac4be45a2c8ccb",
    SCRIPT: "5519a7ed717fa1b62c42ee7303e18c71",
    "tests/test_paperC_halving_split.py": "e2e7229eb8050e2765101b7e22a5e7ae",
    "analysis/paperC_split_eval.py": "46d5f8e472b6b21dd22d31235100d748",
    "analysis/prior_informed_halving.py": "9e8f31704210e0ef6bf2e8fe6c171200",
}
REPORT = (Path("benchmark_final/paperC_halving_split_report.md"), "2e4f1ce7becb35eeffcc2328e79c7f93",
          "# 12.34 with separate selection and reference runs and every cost counted")
CHECKS = [
    "| I2 | factor 2, start 1 | 0.086 | factor 2, start 1 | 0.078 | 0.0006 [0.0000, 0.0014] |",
    "| I1a | factor 2, start 1 | 0.037 | factor 3, start 1 | 0.068 | 0.0005 [-0.0000, 0.0011] |",
    "| factor 3, start 1 | 0.068 | 0.0008 | I1b | factor 2, start 5 | 0.056 | 0.011 [0.001, 0.091] | 2772 |",
    "| U | factor 2, start 3 | 2.364 | 21.02 [14.39, 28.37] | 2.88 |  |",
    "| U | factor 3, start 1 | 0.501 | 22.54 [15.94, 29.76] | 11.81 |  |",
    "| I1a | factor 2, start 2 | 0.846 | factor 2, start 1 | 0.697 | 4.56 [-4.78, 15.02] |",
    "| I1a | factor 3, start 2 | 0.845 | factor 2, start 1 | 0.697 | 2.92 [-7.49, 14.11] |",
    "| factor 3, start 1 | 0.501 | 22.54 | I0 | factor 3, start 1 | 0.541 | -0.040 [-0.045, -0.036] | 0 |",
    "| factor 3, start 1 | 0.501 | 22.54 | I1a | factor 3, start 1 | 0.435 | 0.066 [-0.861, 0.091] | 345 |",
    "| factor 3, start 2 | 1.131 | 19.88 | I1a | factor 3, start 1 | 0.435 | 0.696 [-0.286, 0.768] | 2059 |",
    "| plain H-score | 1 | I2 | 0 | 5 | 1 |",
    "| regularized H-score | 1 | I2 | 0 | 0 | 6 |",
    "| shrunk H-score | I1a | factor 2, start 2 | -8.65 | -3.83 | 2.36 | 18/20 |",
    "| regularized H-score | I1a | factor 3, start 1 | -7.38 | -1.15 | 2.47 | 12/20 |",
]
QUOTES = [
    "excludes zero (0 of 30), and two have a higher one (I1a and I2 at factor 2, start 1: 0.0005 [0.0001,",
    "interval above zero (0.011 [0.001, 0.086], no match in 216 of 10,000 resamples), and I0, I2 and I3",
    "one (I1a at start 2: -3.63 [-7.07, -0.66] and -5.38 [-10.79, -0.86], at 0.485 and 0.502 against U's",
    "30 a lower one (I1a at start 2, -2.87 [-6.16, -0.10] and -4.89 [-9.96, -0.86], at 0.497 and 0.513",
    "and 0.279 on Quick-Tune (11.81; [0.254, 0.306]); no cheaper schedule was tested, so these are upper",
]
OWN = [
    "Task: Prof. Hazra (document \"Paper C: First Four Tasks\", received 2027-01-01), Task 2 step 4: after 12.27 (15.28), do "
    "the same for 12.34. StudentBERT uses the other five seeds as the outcome. Quick-Tune uses 2 selection runs, all counted in "
    "the cost, the other complete runs as the outcome, and counts scoring. Plain and regularized H-score are added on "
    "Quick-Tune. NLP is not repeated: its outcome in 12.34 is the published result, which shares no run with the early "
    "results, and its scoring time was already counted.",
    "Design: docs/paperC_halving_split_design.md (commit 8ea6f08), one commit before the script and its test (6fe70f3), which were "
    "already written by then, and before the run, all on 2027-01-01. Evidence class: pre-specified repeat of a known analysis; "
    "the results of 12.34 and 15.28, with the uninformed rows, were known, no informed variant with the split was.",
    "Run: cluster job 13191398 (the job of 15.30), once, after its 3 tests passed. The script first reproduces every StudentBERT and "
    "Quick-Tune row of 12.34 and stops if one differs. On the Mac every regret, interval and frontier mark was compared with "
    "paperC_halving_split.tsv and every difference at matched compute was computed again from it; they agree.",
]
NOTE = (
    "Definitions: the variants, the match at the nearest compute matched_compute() (line 146), the match at equal regret "
    "matched_regret() (line 160) and its resamples boot_matched() (line 191) are those of analysis/prior_informed_halving.py. "
    "In analysis/paperC_halving_split.py: the tables part() (line {part}), the cost ratios at_ratio() (line {at_ratio}), the other splits "
    "split_part() (line {split_part}). At full precision the largest change of a StudentBERT mean regret from 12.34 is 0.00012 AUC (I3, factor 3, start 1).")
READ = (
    "_Read: with separate runs no score-informed halving is shown to be better than the uninformed configuration (U) at the nearest compute. StudentBERT hardly changes: no mean regret moves by more than about 0.0001 AUC, and again none of the 30 informed "
    "configurations has a lower regret than the nearest U with an interval that excludes zero. Of the two that were higher in "
    "12.34, I1a at factor 2, start 1 now includes zero (0.0005 [-0.0000, 0.0011]) and I2 starts at 0.0000 as printed (0.0006 "
    "[0.0000, 0.0014]). Against U's cheapest configuration, the saving of I1b is 0.011 GPU-h [0.001, 0.091], but this interval covers only the resamples with a match, and 2772 of 10,000 now have none (216 in 12.34), so a saving is not shown. Quick-Tune changes a lot: U has 2.88 to 11.81 points in 12.34 "
    "and 19.88 to 24.60 here. At cost ratio 1 none of the 90 informed configurations (3 scores) has a regret below the nearest U "
    "with an interval that excludes zero. I2, which ranks by score and early result together, is worse in 13 of 18 (6 of 6 with "
    "shrunk, 6 of 6 with regularized and 1 of 6 with plain H-score); all other intervals include zero. The two gains of 12.34 on "
    "Quick-Tune (I1a at start 2, -3.63 and -5.38) are not shown on the main split: they are now 4.56 [-4.78, 15.02] and 2.92 [-7.49, 14.11]. Over the 20 other splits the medians of the same two are -3.83 and -2.87 (18 and 15 of 20 below zero), and 4.56 is above the highest value of the first (2.36), so the main split is unusual for it. With "
    "regularized H-score the same two (-2.87 and -4.89 in 15.20) are now 2.00 [-6.12, 11.03] and 0.35 [-9.00, 9.97], with medians of -3.20 and -2.44. The intervals of I1b at start 1 and of I1a at factor 3, start 1, above zero in 12.34, now include zero too. "
    "Intervals below zero appear only at cost ratios 4 and 8, in 6 cases of I0 and I3. There the added scoring cost pairs some "
    "of them with another U configuration; for example, U at factor 2, start 2 costs more than U at factor 3, start 2 and has "
    "the higher regret (24.52 against 19.88). So this is not evidence for the score. Compute at matched regret: many savings "
    "against U's other schedules are above zero, but U itself reaches those regrets at less compute with factor 3, start 1 or 2. Against U's "
    "cheapest configuration (factor 3, start 1, 0.501 GPU-h) no saving with a match on the full data is above zero: I0 and I3 "
    "cost more with every score (intervals below zero; I0 -0.042, -0.040 and -0.042) and I1a includes zero (for example plain H-score, 0.066 "
    "[-0.861, 0.091]). Against U's lowest regret (factor 3, start 2, 19.88), pruning to half by plain H-score (I1a, factor 3, "
    "start 1) has 19.40 at 0.435 instead of 1.131 GPU-h, a saving of 0.696 [-0.286, 0.768] with 2059 resamples without a match, so it is inconclusive. Its regret against the nearest U is -3.14 [-9.40, 2.96]. The score alone has 41.01 (shrunk), 28.10 (plain) and 39.75 (regularized) at 0.037 GPU-h; the cheapest U "
    "that reaches these needs 0.501 GPU-h (0.279 in 12.34, where one run per model was counted). Over 20 more splits the median "
    "difference of I1a is below zero in all 18 rows (-1.15 to -3.83, 12 to 19 of 20 splits below zero), while on the main split 13 "
    "of these 18 differences are above zero; the splits share tasks and runs and have no interval, so this is a direction and not a "
    "test. The median of I2 is above zero in all 18 rows (1.87 to 18.87). Limits: the nearest U can be cheaper or dearer; "
    "several variants, scores and schedules are compared without a multiplicity correction; StudentBERT has 7 tasks; 2 "
    "selection runs are noisy, and the best model is picked from noisy reference results (15.28)._")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> str:
    if not p.is_file() or md5b(p.read_bytes()) != want:
        sys.exit(f"ABORT: {p} is missing or not {want}; nothing written")
    return p.read_text(encoding="utf-8")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def lines_of(code: str, text: str) -> str:
    def line(m: re.Match) -> str:
        at = [i for i, ln in enumerate(code.split("\n"), 1)
              if ln.lstrip().startswith(f"def {m[1]}(")]
        if len(at) != 1:
            sys.exit(f"ABORT: {m[1]}() is not once in {SCRIPT}; nothing written")
        return str(at[0])
    return re.sub(r"\{(\w+)\}", line, text)


def numbers(text: str) -> set[str]:
    return set(NUM.findall(REFERENCES.sub("", text)))


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 15.31")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    if [ln for ln in src.split("\n") if ln.startswith("### ")][-1] != LAST or src[-1] != "\n":
        sys.exit("ABORT: RESULTS.md does not end with 15.30; nothing written")
    code = {p: pinned(Path(p), m) for p, m in CODE.items()}
    path, want, title = REPORT
    report = pinned(path, want)
    if not report.startswith(title + "\n"):
        sys.exit("ABORT: unexpected report title; nothing written")
    for c in CHECKS:
        if report.split("\n").count(c) != 1:
            sys.exit(f"ABORT: check line not once in the report: {c!r}; nothing written")
    for q in QUOTES:
        if src.split("\n").count(q) != 1:
            sys.exit(f"ABORT: quoted line not once in RESULTS.md: {q!r}; nothing written")
    if extra := sorted(numbers(READ) - numbers("\n".join([report, *QUOTES]))):
        sys.exit(f"ABORT: numbers in the reading not in the report: {extra}; nothing written")
    body = re.sub(r"(?m)^##", "####", report.split("\n", 1)[1]).strip("\n")
    files = "Files (md5): " + ", ".join(f"{p} {m}" for p, m in CODE.items())
    files += f", {path.name} {want}. The data files are listed in the report."
    out = ["", HEAD]
    for part in (*OWN, files):
        out += ["", *wrap(part)]
    out += ["", f"Report as written by {SCRIPT} (headings lowered two levels):", "", body, "",
            *wrap(lines_of(code[SCRIPT], NOTE)), "", *wrap(READ)]
    new = "\n".join(out) + "\n"
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.31")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
