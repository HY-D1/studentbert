from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "3700313c02db18d4488df1ae282c023e"
BF = Path("benchmark_final")
T4 = Path("/projects/algl/dai.hany/task4")
PINNED = {
    Path("docs/paperB_stats_design.md"): "276931c150d5bd18d560a5a5dbaa6cc9",
    Path("analysis/paperB_stats.py"): "ac3eefdebfc1b37130fc8a3374f6fe49",
    Path("tests/test_paperB_stats.py"): "555e5fde216fc62f5a449b690091688d",
    Path("analysis/warning_metrics.py"): "fb52474862374e4eadc13f2890ac21cb",
    Path("analysis/task4_evaluate.py"): "bcb74e0ded1b80212dba8e2a3b9d71b5",
    Path("analysis/task4_ceiling.py"): "b6c823404ae81070a38f398e326753ca",
    Path("analysis/evaluate_estimators.py"): "932d47edb25ee618c9af0b241e77eb22",
    BF / "paperB_stats_report.md": "babdaed8397279d59af785c86fc0bcd5",
    BF / "paperB_stats.tsv": "a83e299473e9e669297debd62cca2885",
    BF / "paperB_stats_f1.pdf": "4df048f75337b2ad89d350393ce11c3f",
    BF / "paperB_stats_f1.png": "61e2451c507d29aa644d15b252d81eab",
    BF / "executions.tsv": "92a3e5250b50727f911fe6f09d4b225b",
    BF / "estimators_cells.tsv": "3a69311ffa9b0d90befdb7287f4ce632",
    BF / "frozen_gold_cells.tsv": "46008bbac2b0e3fba6b62b7f52359d73",
    BF / "reversal_pairs.tsv": "8f57558d142869b3e34a35ad18d095f7",
    BF / "trajectories.tsv": "e93329cbc69ae8a3af843c544d43793b",
    BF / "warning_metrics.tsv": "e0f40b73114194830b854e155a47c4b7",
    BF / "warning_metrics_coverage.tsv": "4865675cb63b56d50ed18ccb719bb505",
    T4 / "task4_scores.jsonl": "9dfe5d930681ec04d79cb52c149bbc4e",
    Path("configs/task4/bassignana2022_table2.tsv"): "62dee49cdd471e280430885e28d6dd9d",
}
REPORT = BF / "paperB_stats_report.md"
HEAD = "## 14. Paper B tasks (Prof. Hazra and Dr. Dinesh, 2026-11-30)"
END = "\n_End of consolidated results._\n\n"
PARTS = ["D1.", "D2.", "D3.", "D4.", "D5.", "E3.", "F1."]
CHECKS = [
    ("| KT | hscore | 21 | 10 | 3 | 9 | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.0012 "
     "[0.0002, 0.0023]; 0.0008 to 0.0014 | 0.001 |"),
    "| NLP | hscore | 30 | 20 | 0 | 8 | 2.70 [1.04, 4.15]; 2.16 to 3.37 |",
    ("| KT | hscore | gap_frozen_minus_tuned |  | +0.2806 [+0.1412, +0.4388]; +0.2143 to "
     "+0.3313 | 7 | 7 |"),
    ("| NLP | hscore | gap_frozen_minus_tuned |  | +0.4583 [+0.2429, +0.6655]; +0.3720 to "
     "+0.5551 | 5 | 30 |"),
    ("| 42,1,2 | 18/20 | 0.70 to 0.97 | 0.90 [0.73, 1.00]; 0.86 to 1.00 | 4/10 | 0.17 to 0.69 "
     "| 0.40 [0.00, 1.00]; 0.14 to 0.75 |"),
    "robust failure (interval excludes zero, best ahead on 6/6 seeds) |",
    "| Junyi +0.0017 [-0.0001, +0.0035] | near-tie (interval includes zero) |",
    "| NLP, all three seed sets | epoch 3 | 0.64 | 0.77 | 0.68 [0.26, 0.93] |",
    ("| NLP, all three seed sets | 3 | 23/90 | 2.59 | 0.49 | 3.47 | -2.09 [-3.93, -0.49]; -2.89 "
     "to -1.57 | -2.97 [-6.90, -0.50]; -5.66 to -2.41 |"),
    ("| validation, epoch 3 | +0.6885 [+0.5318, +0.8113]; +0.6565 to +0.7557 | 18/21 | 0.0006 "
     "[0.0000, 0.0016]; 0.0001 to 0.0007 |"),
    ("| KT | hscore | est | +0.0006 [+0.0000, +0.0016]; +0.0001 to +0.0007 | +0.09 [+0.00, "
     "+0.28]; +0.01 to +0.13 |"),
    ("| KT | logme | est | +0.0010 [+0.0001, +0.0022]; +0.0006 to +0.0012 | +0.15 [+0.01, "
     "+0.36]; +0.09 to +0.22 |"),
    ("| NLP | hscore | est | +0.85 [+0.00, +1.78]; +0.47 to +1.06 | +0.25 [+0.00, +0.41]; "
     "+0.17 to +0.33 |"),
    "Random-pick regret: KT 0.0067 AUC, NLP 3.36 points (10 settings).",
    "12.16 Wilson, epoch 3: 18/20 [70%, 97%]",
]
INTRO = (
    "Task: Prof. Hazra with Dr. Dinesh (task list of 2026-11-30, Paper B): experiments C1 to C7, "
    "statistics D1 to D6 on the existing results, written as reusable scripts and rerun on new "
    "results as they arrive, checks E1 to E3 and a summary figure F1, recorded under the task "
    "identifiers. 14.1 to 14.7 record D1 to D5, E3 and F1 from one run of "
    "analysis/paperB_stats.py; C1 to C7, D6, E1 and E2 follow as further subsections, and reruns "
    "on new results as new subsections that name the task again. Design: "
    "docs/paperB_stats_design.md (commit 5c09bde) fixed every quantity, interval and wording rule "
    "before analysis/paperB_stats.py existed (commit 0542df5); the inputs exist only on the "
    "cluster, so the script was not run on real data before job 12270247 (its tests, 14 passed "
    "and 0 failed, ran in the same job). Evidence class: descriptive. Every number derives from "
    "results recorded in 12.3, 12.7, 12.10 to 12.12, 12.15 to 12.20, 13 and 13.1, of which the "
    "script reproduced 35 (it stops otherwise), so the new intervals add uncertainty to "
    "retrospective and post hoc results and do not make them confirmatory. Deviation from the "
    "design, stated in the report: on KT, agreement with frozen performance is rank correlation "
    "only. Limitation of the script for reruns: its E3 quotes must occur once in RESULTS.md, and "
    "this section repeats them, so the rerun version must count them before section 14. Placed "
    "after the end marker of the consolidated results so that no earlier section's text, and no "
    "md5 that pins one, changes.")
READ = {
    "D1.": (
        "_Read: on KT, 10 of H-score's 21 rankings carry regret. 3 are within one seed SD (Bridge "
        "2006, where the pick is tied with the best) and 9 within two; the one failure above two "
        "SDs is Algebra 2005 at seed 42 (4.12 seed SDs, 2.59 on the paired differences). The two "
        "failure targets sit between one and two seed SDs: Algebra 2006 1.51 (1.23 paired) and "
        "ASSISTments 2017 1.39 (2.06 paired), the best ahead on 6/6 seeds in both. H-score's mean "
        "regret, 0.0012 [0.0003, 0.0023], exceeds the 0.001 tie margin in point estimate only, "
        "and the median seed SD of a candidate is 0.0011 AUC. LogME adds one larger failure, "
        "EdNet at seed 42 (6.44). On NLP every H-score failure exceeds one published seed SD (20 "
        "failures, 8 within two; without the two MNLI mean-pooled rows whose published SDs repeat "
        "SciERC's, 18 and 6); LogME has 3 failures within one SD, all RTE with [CLS] pooling, "
        "where the pick is tied with the best. The NLP SDs are the published ones over 5 seeds, "
        "not ours._"),
    "D2.": (
        "_Read: the effective sample is 7 KT targets and 5 NLP tasks (4 in the 8-setting set), so "
        "the intervals are wide (H-score's KT top-1 share 0.5238 [0.1429, 0.8571]), and counts "
        "over 21 or 30 rankings are not independent, since the three estimator seeds of a target "
        "share one gold. The paper's central gap holds with these intervals: H-score's rank "
        "correlation with frozen performance exceeds that with the fine-tuned gold by +0.2806 "
        "[+0.1412, +0.4388] on KT and +0.4583 [+0.2429, +0.6655] on NLP (LogME +0.2806 on KT and "
        "+0.4440 [+0.2524, +0.5643] on NLP; the equal KT values come from different per-target "
        "gaps with the same sum, checked against the per-target table of 12.10). The frozen "
        "reference selector's regret is 0.0007 [0.0000, 0.0015] on KT and 1.85 [0.72, 3.10] on "
        "NLP. The warning rule's epoch-3 catch rate on seeds 42, 1, 2 is 0.90 [0.73, 1.00] by "
        "task cluster (Wilson 0.70 to 0.97), while its false-alarm rate on the same set spans "
        "0.00 to 1.00._"),
    "D3.": (
        "_Read: by the design's rule, ASSISTments 2017 is the robust failure and Algebra 2006 a "
        "near-tie, as D3 asks; the suggested sentence above applies the rule. Two qualifiers "
        "belong with it: on Algebra 2006 Junyi beats the own encoder on 6 of 6 fine-tuning seeds "
        "and the regret (0.0017) exceeds the 0.001 tie margin, so it is a near-tie across "
        "resampled test learners, not across seeds; and ASSISTments 2017's lower bound (+0.0003) "
        "lies below that margin. The frozen reference selector picks the own encoder on both "
        "targets, so its second miss is the same near-tie. The skill-table control (C1) may "
        "change this reading._"),
    "D4.": (
        "_Read: post hoc and exploratory (12.20, 12.32). As a detector the early signal is not "
        "shown to be better than chance: every NLP AUROC interval includes 0.5 (pooled after "
        "three epochs 0.68 [0.26, 0.93]), and its precision after three epochs (0.67 to 0.86) "
        "sits close to the share overtaken (0.60 to 0.67). The decision it supports holds with "
        "paired intervals: after three epochs the recommendations the rule follows have lower "
        "regret than following every recommendation on all three NLP seed sets (-2.16 [-4.15, "
        "-0.21], -1.66 [-3.56, -0.09], -2.39 [-4.15, -0.83]; pooled -2.09 [-3.93, -0.49]) and "
        "lower than the same number with the largest frozen margins (pooled -2.97 [-6.90, "
        "-0.50]). Following every recommendation is the chance comparison; the frozen-margin set "
        "does worse than it (3.47 against 2.59 points, pooled), so it is a weak comparator. After "
        "two epochs seeds 42, 1, 2 show no difference (+0.06 [-3.74, +4.13]), and on StudentBERT "
        "only the two-epoch difference excludes zero (-0.0010 [-0.0019, -0.0001]). Every interval "
        "rests on 5 task clusters (7 targets on StudentBERT), and the seed sets are not "
        "independent replications: seeds 6, 7, 8 repeat the H-score picks and labels of seeds "
        "42, 1, 2 in all 10 settings (12.19). This narrows the 12.16 reading of the fixed rule as "
        "a strong detector._"),
    "D5.": (
        "_Read: descriptive, StudentBERT only. The early validation ranking agrees with the "
        "fine-tuned gold far better than the short proxy: rho +0.4610 after one epoch, +0.5153 "
        "after two and +0.6885 after three (18/21 top-1, regret 0.0006), against +0.3027 and "
        "+0.2211 for the proxy on 200 and 50 learners (5/21 and 3/21 top-1) and +0.5221 for "
        "H-score (D2). A short fine-tune is therefore informative when it is the start of the real "
        "run on the full training data; how the proxy is run (fewer learners, its own short "
        "schedule, scoring on 100 training learners by its best epoch) is what differs, and this "
        "comparison cannot say which of these matters. The early-ranking agreement is "
        "optimistic: each decision's validation scores come from the fine-tune whose seed is one "
        "of the six averaged into the gold, so the two share a run (as for the StudentBERT floor, "
        "12.31); this was not stated in the design or the report. The rule asks a narrower "
        "question, whether H-score's pick still leads: it catches 1 of 7 overtaken picks after "
        "one epoch and 6 of 7 after two and three, with 3 of 14 false alarms throughout._"),
    "E3.": (
        "_Read: of the 24 rows, 5 are pre-specified by a design or rule committed before their "
        "results: 12.15, the primary tests of 12.18 and 12.19, the epoch-3 flags of 12.20 on "
        "seeds 42, 1, 2 (through 12.15) and 12.21. Four rest on rules fixed before the run "
        "without a design file in docs/ (12.6, 12.13, 12.14 and section 13). The failure review "
        "(12.4, 12.5, 12.8 to 12.12) and the analyses added after results (12.16, the 12.18 "
        "supplement, the 12.20 detector and coverage analysis) are post hoc, 12.17 is "
        "retrospective, and 12.3, 12.7, 12.32 and 13.1 are descriptive. The classes follow what "
        "RESULTS.md states; where it states nothing about timing (12.3, 12.7, 13.1) the row says "
        "descriptive._"),
    "F1.": (
        "_Read: provisional, since sections A1 and A2 of the task list were not received. On KT, "
        "H-score's regret of 0.0012 AUC splits into 0.0007 from the frozen-to-fine-tuned shift and "
        "+0.0006 from estimation (normalized by the random-pick regret of 0.0067 AUC, 0.19 = "
        "0.10 + 0.09; parts are rounded separately). The estimation part comes from two targets, "
        "Algebra 2005 (one estimator seed) and Bridge 2006 (a tied pick), and the shift part from "
        "ASSISTments 2017 and Algebra 2006, the near-tie of D3. For LogME on KT the shift is the "
        "smaller part (0.0007 against +0.0010; 0.10 against +0.15 normalized), so most of the "
        "error comes from the shift for H-score, narrowly on KT, but not for LogME on KT. On NLP, "
        "H-score's 2.70 points split into 1.85 shift and +0.85 estimation (0.80 = 0.55 + 0.25 of "
        "the random-pick regret of 3.36 points), and LogME's 2.46 into 1.85 and +0.61, whose "
        "interval spans zero (-0.27 to +1.74). The KT shift interval reaches zero (0.0000 to "
        "0.0015), and every interval rests on 7 targets or 5 tasks. The frozen references differ "
        "between domains (logistic readout on KT, published frozen results on NLP; E2)._"),
}
NUM = re.compile(r"\d+(?:\.\d+)?")


def pinned(p: Path) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = hashlib.md5(p.read_bytes()).hexdigest()
    if got != PINNED[p]:
        sys.exit(f"ABORT: {p} md5 {got}, expected {PINNED[p]}; nothing written")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def split_report(report: str) -> tuple[list[str], list[tuple[str, list[str]]]]:
    lines = report.split("\n")
    if not lines[0].startswith("# "):
        sys.exit("ABORT: the report does not start with its title; nothing written")
    header, parts = [], []
    for ln in lines[1:]:
        if ln.startswith("## "):
            parts.append((ln[3:], []))
        elif parts:
            parts[-1][1].append(ln)
        else:
            header.append(ln)
    if [t.split(" ", 1)[0] for t, _ in parts] != PARTS:
        sys.exit(f"ABORT: report parts {[t for t, _ in parts]}; nothing written")
    rebuilt = "\n".join([lines[0]] + header + [x for t, b in parts for x in ["## " + t] + b])
    if rebuilt != report:
        sys.exit("ABORT: the report does not reassemble from its parts; nothing written")
    return header, parts


def build() -> str:
    for p in PINNED:
        pinned(p)
    report = REPORT.read_text()
    flat = " ".join(report.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    have = set(NUM.findall(report))
    for key, text in READ.items():
        extra = sorted(set(NUM.findall(text)) - have)
        if extra:
            sys.exit(f"ABORT: the {key} reading has numbers not in the report: {extra}")
    header, parts = split_report(report)
    L = [HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p.name} {m}" for p, m in PINNED.items())
                     + ".")
    L += [""] + wrap("Report as written by analysis/paperB_stats.py, split at its parts into "
                     "14.1 to 14.7, each part's heading becoming the subsection title; its "
                     "closing file list and reproduction checks end 14.7. Its header:")
    L += header
    for i, (title, body) in enumerate(parts, 1):
        while body and body[-1] == "":
            body = body[:-1]
        L += [f"### 14.{i} {title}"] + body + [""] + wrap(READ[title.split(" ", 1)[0]]) + [""]
    while L[-1] == "":
        L.pop()
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14")
        print("md5", hashlib.md5(TARGET.read_bytes()).hexdigest(), TARGET)
        return
    if hashlib.md5(src.encode()).hexdigest() != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    if src.count(END.strip()) != 1 or not src.endswith(END):
        sys.exit("ABORT: RESULTS.md does not end with its end marker exactly once; nothing written")
    out = src + build()
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    print("ok: section 14 (14.1 to 14.7)")
    TARGET.write_text(out, encoding="utf-8")
    print("md5", hashlib.md5(TARGET.read_bytes()).hexdigest(), TARGET)


if __name__ == "__main__":
    main()
