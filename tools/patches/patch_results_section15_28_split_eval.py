from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "8bb02c631d5f34040bc63e8a1ebb1ff1"
LAST = "### 15.27 Paper B: two BloodMNIST rates of the C6 gold (14.14, 14.15, 14.20)"
HEAD = "### 15.28 Paper C: 12.27 with separate selection and reference runs and every cost counted"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b")
SCRIPT = "analysis/paperC_split_eval.py"
CODE = {
    "docs/paperC_evaluation_split_design.md": "da3b8505857d65ccb7dec07f32a90c2a",
    SCRIPT: "46d5f8e472b6b21dd22d31235100d748",
    "tests/test_paperC_split_eval.py": "2b6b7e5bfc6b8e614d82077e89394539",
    "analysis/regret_compute.py": "fd4288700ffd9af74fe92911371935ae",
    "analysis/prior_informed_halving.py": "9e8f31704210e0ef6bf2e8fe6c171200",
}
REPORT = (Path("benchmark_final/paperC_split_eval_report.md"), "20d19dd60869a9c43569288a4e7783f3",
          "# 12.27 with separate selection and reference runs and every cost counted")
CHECKS = [
    "| static H-score |  | 0.008 | 21/21 | 0.0013 [0.0003, 0.0025] | 11.0 | yes | 0.0012 |",
    "| early leader | epoch 3 | 0.118 | 21/21 | 0.0007 [0.0000, 0.0019] | 17.5 |  | 0.0006 |",
    "| successive halving | start 1 | 0.078 | 21/21 | 0.0007 [0.0002, 0.0013] | 13.0 | yes | 0.0007 |",
    "| full fine-tuning | best validation | 0.784 | 21/21 | 0.0004 [0.0001, 0.0008] | 14.5 | yes | 0.0003 |",
    "| static H-score |  | 0.037 | 90/90 | 41.01 [31.57, 50.41] | 3.0 |  | 40.56 | 39.35 |",
    "| static plain H-score |  | 0.037 | 90/90 | 28.10 [21.16, 35.63] | 8.0 | yes | 26.23 | 26.33 |",
    "| static regularized H-score |  | 0.037 | 90/90 | 39.75 [29.99, 49.76] | 6.0 |  | none | none |",
    "| early leader | epoch 1 | 0.184 | 30/30 | 33.42 [22.84, 44.16] | 4.0 |  | 33.58 | 33.19 |",
    "| early leader | epoch 2 | 0.369 | 30/30 | 26.48 [17.39, 36.06] | 4.0 | yes | 15.18 | 12.26 |",
    "| early leader | epoch 10 | 1.859 | 30/30 | 20.88 [14.03, 28.26] | 5.0 |  | 1.06 | 0.74 |",
    "| early leader | epoch 20 | 3.729 | 30/30 | 18.08 [11.01, 25.88] | 8.0 | yes | 1.08 | 1.03 |",
    "| early leader | epoch 50 | 9.720 | 30/30 | 22.24 [13.93, 31.17] | 8.5 |  | 0.00 | 0.00 |",
    "| successive halving (factor 3) | start 2 | 1.131 | 30/30 | 19.88 [13.28, 27.19] | 4.5 | yes | 4.28 | 3.26 |",
    "| early leader | epoch 10 | 4.033 | 30/30 | 18.75 [10.68, 27.85] | 9.5 | yes | 20.88 |",
    "| static plain H-score |  | 28.10 | 21.77 | 26.94 | 29.70 |",
    "| early leader | epoch 2 | 26.48 | 14.48 | 27.75 | 33.00 |",
    "| early leader | epoch 20 | 18.08 | 15.26 | 21.37 | 26.19 |",
    "| successive halving (factor 3) | start 2 | 19.88 | 13.83 | 21.75 | 28.69 |",
]
OWN = [
    "Task: Prof. Hazra (document \"Paper C: First Four Tasks\", received 2027-01-01), Task 2: split each Quick-Tune "
    "model's complete runs into selection and reference sets, count every selection run and the scoring time, use "
    "the other five seeds as the outcome on StudentBERT, and repeat 12.27. For 12.27 it addresses the shared runs and the "
    "one-run cost named in 12.31 (items 5 and 6) and the selection seed in the outcome (raised for 12.30 in item 7). "
    "Design: docs/paperC_evaluation_split_design.md (commit d1acf67), one commit before the script and its test "
    "(f1527be), which were already written by then, and before the run, all on 2027-01-01. Evidence class: pre-specified follow-up of a known analysis; "
    "the results of 12.27 were known, no regret with a split was. The NLP rows of 12.27 are not repeated: their "
    "outcome is the published fine-tuned mean and shares no run with the curves. They keep the tie rule of 12.27, in "
    "which H-score's order breaks ties without being paid for. 12.34 is not repeated here.",
    "Run: cluster job 13189010 (CPU, 2027-01-01, COMPLETED 0:0, 3 min 36 s), once, after its 7 tests passed. The "
    "script first reproduces every StudentBERT and Quick-Tune row of 12.27 and stops if one differs. On the Mac the "
    "report was rebuilt from the printed output with the same md5, and its column \"12.27\" compared with 12.27 "
    "(no difference).",
]
NOTE = (
    "Definitions, functions of analysis/paperC_split_eval.py: the StudentBERT outcome held_out() (line {held_out}), the "
    "split of the runs split() (line {split}), curve, cost and outcome of a model model() (line {model}), ties in the "
    "early leader tied() (line {tied}), halving over random orders halving() (line {halving}), the cost ratios "
    "at_ratio() (line {at_ratio}).")
READ = (
    "_Read: on StudentBERT the correction changes the regrets little. H-score alone has a mean regret of 0.0013 "
    "AUC (0.0012 in 12.27), the early leader at epoch 3 has 0.0007 (0.0006), halving from epoch 1 has 0.0007 "
    "(0.0007) and full fine-tuning 0.0004 (0.0003). On Quick-Tune it changes them a lot. 586 of 614 model and "
    "task pairs and all 30 tasks remain. The early leader goes from 1.06 to 20.88 points at epoch 10 and from "
    "0.00 to 22.24 at epoch 50, and halving with factor 3 from epoch 2 goes from 4.28 to 19.88. Dropping the "
    "models is not the reason: under the rules of 12.27 the remaining models give 0.74, 0.00 and 3.26. So the low "
    "Quick-Tune regrets in the reading of 12.27 (1.06 and 2.51) do not hold once the runs are separated; at epoch "
    "50 zero was automatic there. That the warning follows few decisions still holds (0 to 9 of 90). The split "
    "also leaves 2 selection runs per model and fewer reference runs, which adds noise, and the tie rule changed; "
    "these effects are not separated. With half of the runs for selection the early leader has 18.75 at epoch 10 "
    "and 25.09 at epoch 50; it is lower than on the main split at 3 of its 9 budgets and higher at 6. Plain "
    "H-score, which reads no curve, has 28.10 [21.16, 35.63] (26.23 in 12.27). It is on the frontier at all six "
    "cost ratios tested; scoring would cost as much as the early leader at epoch 2, which has a lower regret, at "
    "a ratio of 10.1. The lowest regret of a method that chooses on every task is 18.08 [11.01, 25.88], for the "
    "early leader and the override rule at epoch 20; the early leader needs 3.729 GPU-hours there against 0.037 "
    "for scoring at ratio 1. It is the lowest of many rows on one split. Over 20 more splits the early leader at "
    "epoch 20 has a median of 21.37 (15.26 to 26.19), halving with factor 3 from epoch 2 has 21.75 (13.83 to "
    "28.69) and plain H-score 26.94 (21.77 to 29.70). The intervals of these methods overlap and no paired "
    "difference was computed, so none is shown to be better than plain H-score. The early leader at epoch 2 is "
    "below it on the main split (26.48) and above it in the median of the other splits (27.75); at epoch 3 it is "
    "below it in both (24.43 and 24.96). Shrunk and regularized H-score have higher mean regret on the main "
    "split, 41.01 and 39.75. Limits: the best model of a task is picked from noisy reference medians, some from 2 "
    "runs, so every Quick-Tune regret here probably includes noise that no method can remove; its size was not "
    "measured. Curves and outcome use the same validation images, which the estimators may also have seen. "
    "StudentBERT has 7 targets. Quick-Tune's hardware is not recorded, so ratio 1 is an assumption._")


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
        print("skip (already applied): 15.28")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    if [ln for ln in src.split("\n") if ln.startswith("### ")][-1] != LAST or src[-1] != "\n":
        sys.exit("ABORT: RESULTS.md does not end with 15.27; nothing written")
    code = {p: pinned(Path(p), m) for p, m in CODE.items()}
    path, want, title = REPORT
    report = pinned(path, want)
    if not report.startswith(title + "\n"):
        sys.exit("ABORT: unexpected report title; nothing written")
    for c in CHECKS:
        if report.split("\n").count(c) != 1:
            sys.exit(f"ABORT: check line not once in the report: {c!r}; nothing written")
    if extra := sorted(numbers(READ) - numbers(report)):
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
    print("ok: 15.28")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
