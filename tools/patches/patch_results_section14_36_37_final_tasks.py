from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "70526198ff06b9ed24bdbda7d974490a"
LAST = "### 14.35 Vision with five seeds (additional experiment 6)"
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b|\bCIFAR-100\b")
ADD = Path("benchmark_final/paperB_additional")
NLP, DTD = ADD / "7_final_tasks.md", ADD / "8_lpft_dtd.md"
REPORTS = {NLP: "d78d9962b56d730bb515d00d0213a78b", DTD: "33cd4c489ebc607e72e32a25c6fbb8dd"}
MODULES = {"fi": "analysis/paperB_final_tasks.py", "sn": "analysis/paperB_seed_noise.py",
           "va": "analysis/paperB_vision_adapt.py", "ld": "analysis/paperB_lpft_dtd.py"}
CODE = {
    "docs/paperB_final_tasks_design.md": "f1b5433bd120f5895931d41fbf847d29",
    "docs/paperB_seed_noise_and_checks_design.md": "9315bc2d3355d072827d152c3278a0af",
    "docs/paperB_vision_extension_design.md": "bec1021f6dab82bc4758ef137861b6a3",
    "docs/paperB_vision_extension_amendment2.md": "4e53398e420c6a846115c07cad39c7d5",
    "docs/paperB_b9_c4_nlp_design.md": "35ca007b1b544d3b98ec78fb042f857d",
    "analysis/paperB_final_tasks.py": "3bd793e8da5d8ecbfd2bbfdd80863d95",
    "analysis/paperB_seed_noise.py": "a9f254f845608d488ff4c9b55748032f",
    "analysis/paperB_lpft_dtd.py": "b1cbd87091266e2cfae80ac2f89e926d",
    "analysis/paperB_vision_adapt.py": "4487b961033c3143bb9cc76265afb9d4",
    "scripts/c6x_adapt_dtd.py": "575bf9aab2305b64a48cf5a5dcc46f34",
    "scripts/c6x_adapt.py": "e84eb59d3cf870967cfec7203cdb0837",
    "scripts/c6x_adapt_fp32.py": "56038d937e6a5664bbe21ba57ceae6de",
    "tests/test_paperB_final_tasks.py": "90b2841c107c66350512cbb53528836c",
    "tests/test_paperB_lpft_dtd.py": "3edd729fd3489f0aea2697cf69cd6002",
    "tests/test_c6x_adapt_dtd.py": "f8be8e1b684bed67450516a8fcfaf745",
}
TABLES = [
    (NLP, "7_final_tasks_tests.tsv", "8ae3a28c435e7951e5f2dba1326b15d7"),
    (NLP, "7_final_tasks_settings.tsv", "d16824bd0c4cf95f978064155711c23f"),
    (NLP, "7_final_tasks_intervals.tsv", "66a941bdc3619f3f96f80e333c3a1d31"),
    (NLP, "7_final_tasks_reliability.tsv", "89c219cfb00871809631fb95da9e5c1c"),
    (NLP, "7_final_tasks_simulation.tsv", "678b7f56c31be05ffefeea2c311b67e0"),
    (DTD, "8_lpft_dtd.tsv", "4e5a9dc961c7d1023ea1de2e409bf5e0"),
]
CHECKS = [
    (NLP, "Simulated check: pass (at most 7% without a shift, at least 80% at correlation 0.5 and R 0.9)."),
    (NLP, "| NLP, own runs at the tuned rate | reliable settings only | hscore | 10 | +0.2702 | +0.0431 | +0.0929 | 0.0005 | -0.0238 |"),
    (NLP, "| NLP, own runs at 5e-5 | seeds 42, 1, 2 only | hscore | 10 | +0.2988 | +0.1069 | +0.1905 | 0.0005 | -0.0262 |"),
    (NLP, "| NLP, own runs at 5e-5 | seeds 42, 1, 2 only | logme | 10 | +0.2500 | +0.1002 | +0.1810 | 0.0025 | -0.0274 |"),
    (NLP, "| NLP, own runs at 5e-5 | without collapsed runs | hscore | 10 | +0.2095 | +0.0612 | +0.1190 | 0.0005 | -0.0286 |"),
    (NLP, "| NLP, own runs at 5e-5 | without collapsed runs | logme | 10 | +0.2583 | +0.0563 | +0.1107 | 0.0005 | -0.0369 |"),
    (NLP, "Rule (H-score, tuned rate, all 10 settings, p below 0.05): p = 0.0005, so the NLP claim also covers our own runs. The gap is larger than seed noise alone would give."),
    (NLP, "Chosen rates (setting, encoder, held-out seed): 5e-6 47, 1.5e-5 134, 5e-5 29, 1.5e-4 0 (of 210)."),
    (NLP, "| mean | +0.4583 | +0.4440 | +0.1560 | +0.1512 | +0.2702 | +0.2786 | +0.6036 | +0.6857 | 8 of 420 | 0 of 210 |"),
    (NLP, "| NLP, own runs at the tuned rate | all targets | gap | hscore | 10 | +0.2702 [+0.1214, +0.4190]; +0.2098 to +0.3244 |"),
    (NLP, "| NLP, own runs at 5e-5 | all targets | gap | logme | 10 | +0.1512 [-0.0202, +0.3774]; +0.0461 to +0.2202 |"),
    (NLP, "| heterogeneous zoo | without BloodMNIST and EuroSAT | gap | hscore | 5 | -0.0154 [-0.0727, +0.0322]; -0.0315 to +0.0122 |"),
    (NLP, "The gap is above the 95% point exactly when p is below 0.05: 22 of 22 rows."),
    (DTD, "LP-FT reaches the reference on 2 of 8 DTD cases, on 5 of the 11 earlier cases, and on 7 of all 19. Compared as numbers of correct images over 3 seeds. Test accuracy in points. Normal fine-tuning stays the main result."),
    (DTD, "Three seeds: 19. Five seeds: 19."),
]
COUNTS = [
    (NLP, r"^\| NLP, own runs at the tuned rate \| \w+ (?:cls|mean) \| 7 \| 3 \| [^|]+ \| yes \|", 10),
    (NLP, r"^\| NLP, own runs at 5e-5 \| \w+ (?:cls|mean) \| 7 \| 6 \| [^|]+ \| no \|", 3),
    (DTD, r"^\| (?:hetero|standard) \| dtd \| [^|]+ \| [^|]+ \| [^|]+ \| [^|]+ \| [^|]+ \| (?:yes|no) \| (?:16-bit|float32) \| 0 \|$", 8),
]
TASK_36 = (
    "Task: Prof. Hazra (document \"Paper B: Final Experiment Tasks Before Writing\", received 2026-12-31), Tasks 1, 3, "
    "4 and 5: the seed-noise test of 14.28 on our own NLP runs at the tuned learning rate, with a table per setting, "
    "the rule for collapsed runs and the frozen ranking; why the standard zoo leaves out DTD; numbers that were "
    "missing or still on three seeds; and the values of the main figure. Her rule, fixed before the run: \"if H-score "
    "has p below 0.05 at the tuned rate, the NLP claim also covers our own runs. If not, it covers only the published "
    "results. In both cases the paper reports the 5e-5 result.\" Design: docs/paperB_final_tasks_design.md (commit "
    "f808afd), committed before the scripts and tests (f596c0f), both on 2026-12-31, and before the run. Evidence "
    "class: the tests at the tuned rate, on seeds 42, 1, 2 and without collapsed runs are pre-specified follow-ups. "
    "Their runs and most of their gaps had been read (14.25 to 14.28), their p-values had not been computed. The "
    "other tests repeat 14.28 and 14.35. The values of 4a and 4d are descriptive. The row without BloodMNIST and "
    "EuroSAT was chosen after the results were read and is descriptive. Before the design was committed the script's "
    "comparison with the record was tried on the recorded files, and the test on simulated data; the design says so.")
RUNS_36 = (
    "Runs: no new training. The tuned gold is the four-rate gold of 14.27 (5e-6, 1.5e-5, 5e-5, 1.5e-4): for each "
    "setting, encoder and held-out seed the rate with the best mean validation accuracy on the two other seeds, 3 seeds "
    "(42, 1, 2) in each of the 10 settings. Cluster job 13176613 (CPU, c0614, 2027-01-01, COMPLETED 0:0, 9 min 35 s) ran "
    "the three test files (14 passed) and then the analysis, once. It first reproduces the recorded lines and stops if "
    "one differs; none did. 1c: a run is collapsed if its validation accuracy after epoch 10 is at or below that of "
    "always predicting the largest class of its validation rows. The rule was written in docs/paperB_b9_c4_nlp_design.md "
    "(outcome 4, commit da06606, 2026-12-23) before the runs of that campaign. 1d: the frozen ranking is the published "
    "one (Bassignana et al. 2022, table 2); we have no frozen readout of our own on this benchmark.")
TASK3_36 = (
    "Task 3, DTD in the standard zoo (no new analysis). DTD has 1,880 training images, fewer than the 2,048 features of "
    "resnet50, resnet101, resnet152 and inception_v3. Their H-score is then at its largest possible value (the number of "
    "classes minus one, 46) whatever the model, and LogME has no finite value for these four and for densenet201. A "
    "target on which a score is not defined for one model is left out of the means of that score in that zoo. This rule "
    "was written on 2026-12-27 (docs/paperB_vision_extension_design.md, commit 5cfe1e3), before any run on DTD. Its "
    "condition missed the four H-scores, because the measured rank was slightly lower than expected. Amendment 2 "
    "(2026-12-28, commit 2a7ee9b) therefore named the largest value itself. It was written after the estimator scores of "
    "the new targets had been seen, and before any fine-tuned accuracy or gap of them. The heterogeneous zoo has 768 or "
    "1,024 features and keeps DTD. With both scores computed on training plus validation images (3,760), DTD can be "
    "included: the five-seed mean gap over 7 targets is then -0.1960 (H-score) and -0.2018 (LogME), p 1.0000 for both "
    "(14.35), against -0.1423 and -0.1552 without DTD.")
NOTE_36 = (
    "Definitions: the rate choice is picks(), the collapse rule load_runs(), the means without collapsed runs "
    "unbalanced(), the lowest fake gap fake_gaps() and the comparison with the record reproduce() of "
    "analysis/paperB_final_tasks.py (lines {fi.picks}, {fi.load_runs}, {fi.unbalanced}, {fi.fake_gaps} and "
    "{fi.reproduce}); the fake accuracies are fake_means() and the p-value is in noise_test() of "
    "analysis/paperB_seed_noise.py (lines {sn.fake_means} and {sn.noise_test}). p is (1 + the number of fake gaps at or "
    "above the real one) / 2,001. Recomputed with separate code: the 12 gaps of our own runs (equal), their fake means, "
    "95% points and p-values with another random seed and 20,000 draws (each p on the same side of 0.05), the number of "
    "collapsed runs per rate (equal), and the 18 values of the interval table with their leave-one-group-out ranges "
    "(equal; interval ends within 0.012, with zero inside or outside as reported). Not recomputed: the simulated check "
    "and R per target. How the result enters Paper B is Prof. Hazra's decision.")
READ_36 = (
    "_Read: her rule is met. On our own NLP runs at the tuned rate the mean H-score gap over the 10 settings is "
    "+0.2702; seed noise alone gives +0.0431 on average and +0.0929 at the 95% point, p 0.0005. For LogME the gap is "
    "+0.2786 against +0.0356 and +0.0833, p 0.0005. This is the smallest p-value the test can give. All 10 settings "
    "are reliable at the tuned rate (R from 0.9059 to 0.9936), so the second check, reliable settings only, is the "
    "same row. The test passed its check on simulated data: without a shift p is below 0.05 in at most 2.0% of "
    "repeats, and at correlation 0.5 and R 0.9 in 97.2% with 3 seeds; that simulation has no rate choice in it. The "
    "5e-5 result stands beside it: +0.1560 against +0.2064 with 6 seeds, p 0.7651. Why the two differ. At 5e-5 the "
    "result depends on which seeds are used and on the collapsed runs. On the three seeds of the tuned gold (42, 1, "
    "2) the H-score gap is +0.2988 against +0.1069, p 0.0005 (LogME p 0.0025). With all 6 seeds but without the 8 "
    "collapsed runs of 420 it is +0.2095 against +0.0612, p 0.0005 for both scores. These 8 runs are 5 of "
    "roberta-base and 3 of twitter-roberta-base; the first of these two side rows still holds 2 of them. They lie in "
    "mnli cls, rte cls and rte mean, the 3 settings that are not reliable at 5e-5 (R -2.8471, 0.4980 and 0.1838); "
    "without them R is 0.9879, 0.9134 and 0.8806. Both are side checks: leaving out runs after training changes what "
    "is measured, and the recorded row with all runs stays the 5e-5 result. Collapsed runs also break the assumption "
    "of the test that the noise is equal for every encoder. At the tuned rate no run used is collapsed. No run "
    "collapsed at the two lower rates, and the two encoders with collapsed runs never get 5e-5 in the tuned gold "
    "(14.27). So collapse is itself linked to the rate, and these checks do not separate the two. At 5e-5 the nearest "
    "other run is 2.89 points above the line, so a slightly looser rule gives the same 8 runs; at 1.5e-4, a rate "
    "never chosen, 144 of 210 runs collapsed. Per setting (1b). The mean at the tuned rate comes from a few settings. "
    "For H-score it is large in 4 of 10 (rte mean +0.7857, mnli cls +0.7143, qnli mean +0.6310, qnli cls +0.3929) and "
    "between -0.0714 and +0.0952 in the other 6. For LogME the 4 large ones are mnli cls +0.7857, qnli mean +0.7381, "
    "rte cls +0.5714 and qnli cls +0.4286, so on rte the two scores disagree about the pooling. Our fine-tuned "
    "ranking agrees with the published one at +0.6857 on average at the tuned rate and +0.6036 at 5e-5, but at "
    "-0.1429 in both agnews settings at the tuned rate. The large published gaps there (H-score +0.8214 and +0.7857) "
    "are +0.0833 and +0.0952 in our runs at the tuned rate. Intervals over the 5 tasks (4a). At the tuned rate both "
    "are above zero: +0.2702 [+0.1214, +0.4190] for H-score and +0.2786 [+0.1226, +0.4405] for LogME. At 5e-5 H-score "
    "is above zero (+0.1560 [+0.0298, +0.3393]) and LogME inconclusive (+0.1512 [-0.0202, +0.3774]). An interval "
    "above zero does not contradict p 0.7651: the interval is about variation between tasks, while seed noise alone "
    "already moves the mean gap above zero, which only the test takes into account. Vision with five seeds (4b to "
    "4e). Mean correlation with the frozen and with the fine-tuned ranking: standard zoo, H-score +0.4693 and "
    "+0.6116, LogME +0.3738 and +0.5290; heterogeneous zoo, H-score +0.8152 and +0.6142, LogME +0.8541 and +0.6260. "
    "Without BloodMNIST and EuroSAT the heterogeneous gap is -0.0154 [-0.0727, +0.0322] for H-score and +0.0182 "
    "[-0.0503, +0.1049] for LogME, both inconclusive. Figure (5). In 22 of 22 rows the gap is above the 95% point "
    "exactly when p is below 0.05. Limits. The 10 settings come from 5 tasks, the cls and mean settings of a task "
    "share their data, and the test treats them as independent. On rte and airline every seed scores the same "
    "validation rows, so in these 4 of the 10 settings, among them the one with the largest H-score gap (rte mean), "
    "the rate is chosen and scored on the same rows. The tuned row has 3 seeds and the 5e-5 row 6. Choosing the rate "
    "adds noise that the test sees only through the residuals; with one rate per encoder for all seeds, chosen in "
    "sample, p is also 0.0005. The frozen ranking is the published one, so a difference between the published setup "
    "and ours is part of the gap._")
TASK_37 = (
    "Task: Prof. Hazra (document \"Paper B: Final Experiment Tasks Before Writing\", received 2026-12-31), Task 2: "
    "LP-FT, fine-tuning that starts from the trained linear head, for the 8 DTD cases below their frozen reference "
    "that 14.34 left out because of its cap of 30 runs, with the same recipe and 3 seeds; the count over these 8 and "
    "over all 19; and the number of cases below the reference with five seeds. Design: "
    "docs/paperB_final_tasks_design.md (commit f808afd), committed before the scripts (f596c0f), both on 2026-12-31, "
    "and before the runs. Evidence class: pre-specified follow-up, after the fine-tuned results and the 11 earlier "
    "cases had been read.")
RUNS_37 = (
    "Runs: 24 (8 models, seeds 42, 1, 2) in two GPU jobs on d1017, each sent once: 13176614 (5 models of the "
    "heterogeneous zoo, 24 min 47 s) and 13176615 (3 densenets of the standard zoo, 17 min 21 s). Report: 13177825. All "
    "three COMPLETED 0:0 on 2027-01-01, no non-finite loss. The three densenets failed the start check in 16-bit "
    "precision, before any training step: start accuracy 2.13 on the validation images, which is chance level for 47 "
    "classes, against references of 67.98 (densenet121), 69.57 (densenet201) and 70.85 (densenet169). As the design says, "
    "all their seeds then ran in float32 and started at exactly these references. In 14.34 the same failure of "
    "densenet121 on Pets came from weights of the frozen readout above the largest float16 value; whether this is the "
    "cause here was not checked.")
NOTE_37 = (
    "Definitions: the comparison with the reference is lpft_check() of analysis/paperB_vision_adapt.py (line "
    "{va.lpft_check}); the cases are cases_of() and below() of analysis/paperB_lpft_dtd.py (lines {ld.cases_of} and "
    "{ld.below}). Recomputed with separate code from the accuracies in the two job logs: the number of correct test "
    "images per seed, the LP-FT mean and the decision, equal for all 8 cases.")
READ_37 = (
    "_Read: LP-FT reaches the frozen reference on 2 of the 8 DTD cases, and on 7 of all 19 with the 5 of 11 in 14.34. "
    "The two are vit_base_patch16_224.augreg_in21k_ft_in1k (79.31 against 78.94) and "
    "vit_base_patch16_clip_224.laion2b (82.91 against 81.91). The closest of the other 6 is convnext_base.clip_laiona "
    "(80.99 against 81.22), the furthest densenet201 (68.74 against 72.13). Against normal fine-tuning LP-FT is "
    "higher on 5 of 8 and lower on 3 (densenet201, densenet169, convnext_base.clip_laion2b); the cases were selected "
    "for a low fine-tuned mean, so part of such a gain is expected from chance alone. So starting from the trained "
    "head does not remove most of the cases in which the fine-tuned model is below its own frozen reference; why they "
    "stay below is not shown by this check. The counts are descriptive: each case compares a mean of 3 seeds with one "
    "frozen readout, without an interval. For the 3 densenets LP-FT ran in float32 and normal fine-tuning in 16-bit, "
    "so there the difference between the two is not only the starting point. With five seeds 19 cases are below the "
    "reference too, but not the same 19: convnextv2_base.fcmae on CIFAR-100 (heterogeneous zoo) is no longer below, "
    "and googlenet on Pets (standard zoo) is new and has no LP-FT run. Normal fine-tuning stays the main result._")
HOW = "Report, its title replaced by this heading and its headings lowered two levels; otherwise verbatim:"
SECTIONS = [
    {"sec": "14.36", "head": "### 14.36 Our own NLP runs at the tuned rate, missing numbers and figure values "
                             "(final tasks 1, 3, 4 and 5)",
     "own": [TASK_36, RUNS_36, TASK3_36], "note": NOTE_36, "read": READ_36, "report": NLP,
     "files": [p for p in CODE if "lpft" not in p and "adapt" not in p],
     "quotes": [
         ("14.28", "| NLP | own runs at 5e-5 (14.25), 6 seeds | hscore | 10 | +0.1560 | +0.2064 | +0.3190 | 0.7651 |"),
         ("14.28", "| NLP | own runs at 5e-5 (14.25), 6 seeds | logme | 10 | +0.1512 | +0.1999 | +0.3131 | 0.7631 |"),
         ("14.35", "| 5 | standard zoo | DTD scored on training and validation images | hscore | 7 | -0.1960 | +0.0537 | "
                   "+0.1218 | 1.0000 |"),
         ("14.35", "| 5 | standard zoo | DTD scored on training and validation images | logme | 7 | -0.2018 | +0.0341 | "
                   "+0.1035 | 1.0000 |")],
     "e3": [("tests at the tuned rate, on seeds 42, 1, 2 and without collapsed runs",
             "pre-specified follow-up (design committed before the code and the run; after the runs and most gaps were read)", "yes",
             "and without collapsed runs are pre-specified"),
            ("heterogeneous gap without BloodMNIST and EuroSAT", "descriptive (row chosen after the results were read)",
             "no", "chosen after the results were read and is descriptive. Before")]},
    {"sec": "14.37", "head": "### 14.37 LP-FT on the remaining DTD cases (final task 2)",
     "own": [TASK_37, RUNS_37], "note": NOTE_37, "read": READ_37, "report": DTD,
     "files": [p for p in CODE if "lpft" in p or "adapt" in p or "final_tasks_design" in p],
     "quotes": [],
     "e3": [("LP-FT on 8 DTD cases", "pre-specified follow-up (design committed before the code and the runs; after the "
             "fine-tuned results were read)", "yes", "runs. Evidence class: pre-specified follow-up, after")]},
]


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> str:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")
    return p.read_text(encoding="utf-8")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def note(text: str) -> str:
    def line(m: re.Match) -> str:
        code = Path(MODULES[m[1]]).read_text(encoding="utf-8").split("\n")
        at = [i for i, ln in enumerate(code, 1) if ln.startswith(f"def {m[2]}(")]
        if len(at) != 1:
            sys.exit(f"ABORT: {m[2]}() is not once in {MODULES[m[1]]}; nothing written")
        return str(at[0])
    return re.sub(r"\{(\w+)\.(\w+)\}", line, text)


def body(src: str, text: str) -> list[str]:
    out = [f"##{ln}" if ln.startswith("## ") else ln for ln in text.rstrip("\n").split("\n")[2:]]
    for ln in out:
        if ln.startswith("#") and f"\n{ln}\n" in src:
            sys.exit(f"ABORT: the heading {ln!r} is already in RESULTS.md; nothing written")
    return out


def numbers(text: str) -> set[str]:
    return set(NUM.findall(REFERENCES.sub("", MD5.sub("", text))))


def e3_rows(src: str, s: dict, own: list[str]) -> list[str]:
    for *_, quote in s["e3"]:
        if "\n".join(own).count(quote) != 1 or quote in src:
            sys.exit(f"ABORT: E3 quote not once in section {s['sec']}: {quote!r}; nothing written")
    return wrap("E3 rows (columns and quote rule of 14.24) for this section:") + [
        "", "| section | part | class | pre-specified | evidence in RESULTS.md |", "|---|---|---|---|---|",
        *(f'| {s["sec"]} | {part} | {cls} | {pre} | "{quote}" |' for part, cls, pre, quote in s["e3"])]


def build(src: str, s: dict, text: dict[Path, str]) -> str:
    for sec, q in s["quotes"]:
        if section(src, sec).count(q) != 1:
            sys.exit(f"ABORT: quote not once in section {sec}: {q!r}; nothing written")
    rep = s["report"]
    known = numbers("\n".join([text[rep], *(q for _, q in s["quotes"])]))
    known |= {str(n) for p, _, n in COUNTS if p == rep}
    if extra := sorted(numbers(s["read"]) - known):
        sys.exit(f"ABORT: numbers in the {s['sec']} reading not in its report: {extra}; nothing written")
    files = [f"{p} {CODE[p]}" for p in s["files"]] + [f"{rep.name} {REPORTS[rep]}"]
    files += [f"{n} {m}" for p, n, m in TABLES if p == rep]
    out = ["", s["head"]]
    for part in s["own"]:
        out += ["", *wrap(part)]
    out += ["", *wrap("Files (md5): " + ", ".join(files) + ". The data files are listed in the report.")]
    if s["quotes"]:
        out += ["", "Recorded lines this concerns, quoted (section in brackets):", ""]
        out += [f'- ({sec}) "{q}"' for sec, q in s["quotes"]]
    out += ["", *wrap(HOW), "", *body(src, text[rep]), "", *wrap(note(s["note"]))]
    read = wrap(s["read"])
    return "\n".join([*out, "", *e3_rows(src, s, out + read), "", *read])


def main() -> None:
    for p, m in CODE.items():
        pinned(Path(p), m)
    text = {p: pinned(p, m) for p, m in REPORTS.items()}
    for p, name, m in TABLES:
        pinned(p.parent / name, m)
        if m not in text[p]:
            sys.exit(f"ABORT: {p} names another {name}; nothing written")
    for p, line in CHECKS:
        if text[p].split("\n").count(line) != 1:
            sys.exit(f"ABORT: check line not once in {p}: {line!r}; nothing written")
    for p, pattern, n in COUNTS:
        if (got := len(re.findall(pattern, text[p], re.M))) != n:
            sys.exit(f"ABORT: {got} lines of {p} match {pattern!r}, expected {n}; nothing written")
    src = TARGET.read_text(encoding="utf-8")
    if all(s["head"] in src for s in SECTIONS):
        print("skip (already applied): 14.36, 14.37")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.35; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.35; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + "\n".join(build(src, s, text) for s in SECTIONS)
    if "PENDING" in new or "@@" in new:
        sys.exit("ABORT: the new text has an open placeholder; nothing written")
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.36, 14.37")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
