from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "761010a44950ab3c831123ecc20cbf16"
LAST = ("### 15.29 Papers B and C: saved models, one-class runs among the NLP reruns (12.33), and a "
        "correction of 12.22")
HEAD = "### 15.30 Paper C: a score combined with early results, with a weight learned from other tasks"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b")
SCRIPT = "analysis/paperC_learned_weight.py"
CODE = {
    "docs/paperC_learned_weight_design.md": "768377892eebe8149ab27d4d1c0172d7",
    SCRIPT: "5f166a968af63e169c06545323e977fe",
    "analysis/paperC_pca_logme.py": "166e5f7dc72d48d7387c2455498a76f2",
    "tests/test_paperC_learned_weight.py": "ca26b65468c13aecf9c9ae6231c2a137",
    "tests/test_paperC_pca_logme.py": "d0aa5dcceb65cfa7e6a4b31a96a608c3",
    "analysis/paperC_split_eval.py": "46d5f8e472b6b21dd22d31235100d748",
    "analysis/prior_informed_halving.py": "9e8f31704210e0ef6bf2e8fe6c171200",
    "analysis/nlp_budget_extension.py": "39d08a0959e4f99f5c01510912b2b840",
}
REPORT = (Path("benchmark_final/paperC_learned_weight_report.md"), "28488cba34476483c52e40ad85527fe1",
          "# A score combined with early results, with a weight learned from other tasks")
CHECKS = [
    "| nlp | useless | 0.026 | 0.000 to 0.073 |",
    "| quicktune | useless | 0.001 | 0.000 to 0.003 |",
    "| 50% | 1.86 | 0.252 (30.3%) | 1.32 | 0.364 (43.3%) | 1.87 | 0.188 (22.3%) | 0.55 [0.11, 1.03] | -0.00 [-0.37, 0.45] | 1.67 | 0.187 (22.3%) | 0.19 [-0.13, 0.56] |",
    "| 20% | 2.01 | 0.199 (18.5%) | 1.26 | 0.155 (14.4%) | 2.30 | 0.199 (18.4%) | 0.74 [0.00, 2.12] | -0.29 [-0.67, -0.02] | 2.19 | 0.199 (18.4%) | -0.18 [-0.39, 0.04] |",
    "| 10% | 17.52 | 0.651 (6.7%) | 19.87 | 0.501 (5.1%) | 18.29 | 0.608 (6.3%) | -2.34 [-5.89, 0.77] | -0.77 [-2.12, 0.00] | 18.12 | 0.620 (6.4%) | -0.59 [-1.58, 0.00] |",
    "| 15% | 17.52 | 0.651 (6.7%) | 22.74 | 0.590 (6.1%) | 20.50 | 0.675 (6.9%) | -5.22 [-9.63, -1.29] | -2.98 [-6.24, -0.57] | 18.12 | 0.620 (6.4%) | -0.59 [-1.58, 0.00] |",
    "| 20% | 18.10 | 0.692 (7.2%) | 19.18 | 1.637 (16.9%) | 20.50 | 0.675 (6.9%) | -1.08 [-5.26, 2.80] | -2.40 [-5.56, -0.20] | 18.12 | 0.620 (6.4%) | -0.02 [-0.59, 0.54] |",
    "| 15% | 18.20 | 0.890 (9.3%) | 22.74 | 0.590 (6.1%) | 20.11 | 0.983 (10.2%) | -4.54 [-9.36, -0.17] | -1.91 [-6.45, 2.10] | 20.81 | 1.174 (12.0%) | -2.61 [-7.56, 1.35] |",
    "| 5 | 5 | 0.279 | 0.178 | 0.380 | 0/7 |  | 0/21 |",
    "| 5 | 10 | 0.806 | 0.681 | 0.925 | 0/7 |  | 0/21 |",
    "| regularized H-score | 10% | learned - V alone | 20 | -6.55 | -1.33 | 4.51 | 17 |",
    "| LogME on 128 principal components | 50% | learned - V alone | 20 | -6.99 | -3.96 | 1.54 | 18 |",
    "| plain H-score | 20% | learned - fixed 0.5 | 20 | -1.24 | 0.84 | 2.63 | 4 |",
    "| regularized H-score | 10% | learned - fixed 0.5 | 20 | -5.55 | -0.99 | 4.03 | 13 |",
]
OWN = [
    "Task: Prof. Hazra (document \"Paper C: First Four Tasks\", received 2027-01-01), Task 3: does a score help when it is "
    "combined with early results using a weight learned from other tasks? Halving on w S + (1 - w) V is compared with halving "
    "on the early result V alone and with a fixed weight of 0.5.",
    "Design: docs/paperC_learned_weight_design.md (commit 8ea6f08), one commit before the scripts and tests (6fe70f3), which were "
    "already written by then and had been tried on simulated data only, and before the run, all on 2027-01-01. Evidence class: "
    "pre-specified analysis of known data: every curve, outcome and score was recorded before, and so were the results of "
    "12.27, 12.34 and 15.28. No model was trained. NLP is provisional (12.29).",
    "Run: cluster job 13191398 (CPU, 2027-01-01, COMPLETED 0:0, 1 h 47 min, shared with 15.31), once, after its 14 tests and "
    "the one test of analysis/paperC_pca_logme.py passed. That script computed the 1,842 LogME values on 128 principal "
    "components (file paperC_qt_logme_pca128.jsonl, md5 d574700b0d36e26e1432b9685e5bb370) and they reproduce the three pca128 "
    "LogME rows of 12.26. On the Mac the means, shares and differences of every budget row were computed again from "
    "paperC_learned_weight.tsv with separate code, and the intervals with other random resamples; they agree.",
]
NOTE = (
    "Definitions, functions of analysis/paperC_learned_weight.py: products over pairs of models moments() (line {moments}), the "
    "weight solve() (line {solve}), the combined value fuse() (line {fuse}), the schedule choice per left-out task evaluate() (line "
    "{evaluate}), the simulated check simulated_check() (line {simulated_check}). From the table: the mean share of a method is "
    "within the budget in every row, but on single left-out decisions it can be above it, as the design allows, for the three methods at most in 40 of "
    "90 in the main rows (learned weight, regularized H-score, Quick-Tune, budget 30%). On Quick-Tune, V alone changes its schedule between the 10% and 15% budgets on 5 of the 30 tasks (factor 3, start 1 to start 2) and has a higher regret on each of them.")
READ = (
    "_Read: in these data a score with a learned weight is not shown to help over the early result alone. "
    "StudentBERT: in all 10 rows the interval of learned minus V alone includes zero; the differences are -0.0005 to 0.0001 "
    "AUC. NLP (provisional): the learned weight has the higher mean regret in all 8 main rows, by 0.03 to 0.55 points, and 7 "
    "of the 8 intervals include zero. The other one, plain H-score at 50% (0.55 [0.11, 1.03]), compares 30.3% of the full "
    "training time with 43.3% for V alone. Without RTE and Airline it is higher in all 8 rows too (0.21 to 0.74); 5 of these "
    "intervals include zero, and the 3 LogME intervals printed from 0.00 start just above zero, because the learned weight is "
    "worse on each of the 3 tasks. Quick-Tune: 2 of the 18 main intervals are below zero, both at the 15% budget: plain "
    "H-score -5.22 [-9.63, -1.29] and LogME on 128 principal components -4.54 [-9.36, -0.17]; 16 include zero. Both depend on the schedules chosen for V alone, which is worse at 15% (22.74) than at 10% (19.87). For plain H-score the learned rows are the same at both budgets, so the change from -2.34 [-5.89, 0.77] at 10% comes from V alone only. LogME has -3.08 [-6.96, 0.59] at 10%. In both gains the learned weight uses more compute than V alone (6.7% and 9.3% of the full time against 6.1%). For regularized H-score all 6 "
    "intervals include zero. Plain LogME, on the models that have it, is higher in all 6 rows (1.40 to 2.12), all inconclusive. "
    "Over 20 more splits the median difference is below zero in all 18 rows (-1.33 to -3.96), and 12 to 18 of the 20 splits "
    "are below zero. These splits reuse the same tasks and runs and have no interval, so they show a direction and are not a "
    "test. Learned against fixed 0.5: no main interval excludes zero on StudentBERT (the learned weight has the higher mean in every row) or NLP, and 2 of 18 do on Quick-Tune "
    "(plain H-score, 15%: -2.98 [-6.24, -0.57]; 20%: -2.40 [-5.56, -0.20]); over the 20 splits the medians are -0.99 to 0.84. With the fixed weight on the scale of step 2 these two differences are -0.59 [-1.58, 0.00] and -0.02 [-0.59, 0.54], and 6 of the 18 main Quick-Tune intervals exclude zero in opposite directions, each at 30%, 40% and 50%: plain H-score -0.68 [-1.55, -0.04] and regularized H-score 2.96 [0.21, 7.42]. So whether learning the weight is better than a fixed one depends on the score and the scale, and no general gain is shown. In a side row with 3 tasks (NLP LogME without RTE and Airline) the learned weight is below fixed 0.5 in 4 of 4 rows but above V alone. Weights: w was never 0, every "
    "scale was defined and every first round had spread. The means over the left-out tasks are 0.128 to 0.806 on StudentBERT, "
    "0.230 to 0.466 in the main NLP rows and 0.316 to 0.879 in the main Quick-Tune rows, against 0.001 to 0.026 for a useless "
    "score in the simulated data. So the mean weight is above that level without a clear gain in regret; single weights can be small (0.047 on StudentBERT), and with 4 training tasks a small weight on NLP says little. On Quick-Tune w is highest at epoch "
    "1. On StudentBERT it does not fall steadily: with start epoch 5 and H-score it is 0.279 at epoch 5 and 0.806 at epoch "
    "10. Compute: a budget is an upper limit, and the methods use different shares of it. With plain H-score at 20% to 50% "
    "on Quick-Tune the learned weight uses 7.2% to 7.6% and V alone 16.9%, with differences of -1.08 to 0.21 that include zero; "
    "this is not a saving from the score, because V alone has 19.87 at 5.1% under the 10% budget. In other rows the learned weight uses more, for example regularized H-score at 30% to 50% (28.4% against 16.9%). Neighboring budgets "
    "often give the same schedules, so the rows are not independent. Limits: StudentBERT has 7 tasks and NLP 5; the "
    "intervals keep weights and schedules fixed; several scores and budgets are compared without a multiplicity correction; "
    "on NLP both V and the final result are validation accuracy, which favors V; on Quick-Tune the best model is picked from "
    "noisy reference results (15.28) and the hardware is not recorded._")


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
        print("skip (already applied): 15.30")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    if [ln for ln in src.split("\n") if ln.startswith("### ")][-1] != LAST or src[-1] != "\n":
        sys.exit("ABORT: RESULTS.md does not end with 15.29; nothing written")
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
    print("ok: 15.30")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
