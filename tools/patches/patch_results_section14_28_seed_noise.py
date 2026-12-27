from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "ff57939864657386b0a81a6fde8d6e38"
HEAD = "### 14.28 Seed noise. Is the gap larger than seed noise alone would give? Knowledge tracing and NLP"
LAST = "### 14.27 C4. One lower learning rate on knowledge tracing and NLP"
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
OUT = Path("benchmark_final/paperB_seed_noise")
SIM, KTN = OUT / "simulation.md", OUT / "kt_nlp.md"
OUTPUTS = [(SIM, "a39f5562d7e9decba51c78f072266e95"), (KTN, "1f153d00a611a1ae7a7952841c7320b0")]
TABLES = [
    ("simulation.tsv", "cadfc4c7c268504a16619eaf39dab47a", SIM),
    ("kt_nlp_reliability.tsv", "b86ae3c10a48f99a383fb51c5d4c66e7", KTN),
    ("kt_nlp_tests.tsv", "4222f0a63b06efe2783ce3178eced817", KTN),
    ("kt_nlp_corrected.tsv", "336429e2282c28869d38d66d03e5dfac", KTN),
]
CODE = [
    ("docs/paperB_seed_noise_and_checks_design.md", "9315bc2d3355d072827d152c3278a0af"),
    ("analysis/paperB_seed_noise.py", "a9f254f845608d488ff4c9b55748032f"),
    ("tests/test_paperB_seed_noise.py", "b55903bfe1a499fd457d44f501c4ac7e"),
    ("analysis/paperB_c3_layer_mean.py", "57d9c6ff99f8941d0fd286dde38c7085"),
    ("analysis/paperB_c1_skill_table.py", "8d97cfa3f70ff8be48a2cb68b0410224"),
    ("analysis/paperB_stats.py", "ac3eefdebfc1b37130fc8a3374f6fe49"),
    ("analysis/task4_evaluate.py", "bcb74e0ded1b80212dba8e2a3b9d71b5"),
    ("analysis/evaluate_estimators.py", "932d47edb25ee618c9af0b241e77eb22"),
]
CHECKS = [
    (SIM, "SIMULATION PASS"),
    (SIM, "Part 1 (without a shift, at most 7% in each of 12 cases): pass."),
    (SIM, "Part 2 (correlation 0.5, R 0.9, at least 80% in each of 4 sizes): pass."),
    (SIM, "| knowledge tracing | 7 | 6 | 7 | 1.0 | 0.6 | 0.2% | 485 | 6.2% |"),
    (SIM, "| heterogeneous zoo | 12 | 3 | 7 | 1.0 | 0.9 | 2.8% | 500 | 2.4% |"),
    (SIM, "| standard zoo | 11 | 3 | 7 | 1.0 | 0.3 | 1.6% | 276 | 27.9% |"),
    (SIM, "| NLP | 7 | 5 | 5 | 0.5 | 0.9 | 87.6% | 500 | 88.4% |"),
    (SIM, "| NLP | 7 | 5 | 5 | 0.8 | 0.6 | 11.0% | 431 | 22.0% |"),
    (SIM, "| 2 | 0.5 | 94.4% | 500 | 98.8% |"),
    (KTN, "| knowledge tracing | assist2009 | 7 | 6 | 0.8251 [0.4985, 0.9655] | yes | +0.2976 | +0.3214 |"),
    (KTN, "| NLP | rte cls | 7 | 5 | 0.6198 [-0.1037, 0.9252] | no | +0.0714 | +0.7857 |"),
    (KTN, "| knowledge tracing | all targets | hscore | 7 | +0.2806 | +0.0697 | +0.1241 | 0.0005 |"),
    (KTN, "| knowledge tracing | all targets | logme | 7 | +0.2806 | +0.0708 | +0.1293 | 0.0005 |"),
    (KTN, "| NLP | all targets | hscore | 10 | +0.4583 | +0.0469 | +0.1083 | 0.0005 |"),
    (KTN, "| NLP | all targets | logme | 10 | +0.4440 | +0.0649 | +0.1345 | 0.0005 |"),
    (KTN, "| NLP | own runs at 5e-5 (14.25), 6 seeds | hscore | 10 | +0.1560 | +0.2064 | +0.3190 | 0.7651 |"),
    (KTN, "| NLP | own runs at 5e-5 (14.25), 6 seeds | logme | 10 | +0.1512 | +0.1999 | +0.3131 | 0.7631 |"),
    (KTN, "| knowledge tracing | hscore | 7 | +0.2806 | +0.2692 | +0.2785 |"),
    (KTN, "| NLP | logme | 9 | +0.4061 | +0.3841 | +0.4021 |"),
]
QUOTES = [
    ("14.25", "tuned rate. Both intervals exclude zero, so by the gap rule the gap holds on our fine-tunes at the"),
    ("14.25", "reach: seeds 3, 4, 5 hold 6 more collapsed runs, 2 each on mnli cls, rte cls and rte mean, the three"),
    ("14.25", "+0.4286). roberta-base is last there at 5e-5 (56.3177 points; its seeds 42 and 1 are the 2 collapsed"),
    ("14.27", "+0.4262] at 5e-5. By the gap rule the gap holds on our fine-tunes at the fixed and at the tuned"),
]
TASK = (
    "Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 5): the fine-tuned ranking "
    "changes with the seed, and this alone can create a gap, so test whether the gap between frozen and "
    "fine-tuned rankings is larger than seed noise alone would give. This section holds the reliability of each "
    "fine-tuned ranking (5a), the test (5b) and the corrected gap for an appendix (5c) on knowledge tracing and "
    "NLP, and the check of the test on simulated data (5d). They are 4 of the 8 main tests; the 4 on the two "
    "vision zoos wait for the final vision gold of Experiments 1 and 2, and so does the resampling of the "
    "vision test images (5e). Design: docs/paperB_seed_noise_and_checks_design.md (commit 5cfe1e3, 2026-12-27), "
    "committed before the script and its tests (commit fd0b54a, 2026-12-27). Evidence class: pre-specified "
    "(data, formulas, the reliability rule and the readings fixed in the design), on golds whose gaps were "
    "already recorded, except the six-seed gap of our own NLP runs, which is new. The steps were tried on "
    "synthetic data before the design with other code, and 5d was tried with the script's own functions before "
    "its commit and gave the same rates, so the result of 5d was known. Before the commit the script's gap "
    "functions were also run on recorded data, only to reproduce recorded gaps; no R was read and no p-value "
    "was computed on these two benchmarks before the run below.")
RUNS = (
    "Run: one CPU job on the cluster (13029066, 2026-12-27, code fd0b54a, COMPLETED with exit code 0:0): the "
    "11 tests of the script, then 5d, whose report was saved first, then 5a to 5c, which stop unless they find "
    "that report. The script stops unless it reproduces the recorded mean gaps of 14.2, 14.25 and 14.27 "
    "and the per-target gaps of 12.10; it did.")
NOTE = (
    "Definitions in analysis/paperB_seed_noise.py: the gap of a target is an estimator's Spearman correlation "
    "with the frozen ranking minus that with the fine-tuned ranking, averaged over the 3 estimator seeds "
    "(target(), line {target}). R = 1 - MSE / MSB, where MSB is S times the variance of the model means and S "
    "the number of seeds, with its limits from the F distribution (reliability(), line {reliability}); MSE is "
    "what is left after removing model and seed means (from_seeds(), line {from_seeds}), or, for the published "
    "NLP gold, the mean of the squared published SDs (from_sds(), line {from_sds}). A fake draw gives the "
    "sorted fine-tuned means to the models in frozen order, shrinks them by sqrt(R), with R below 0 set to 0, "
    "and adds noise of SD sqrt(MSE / S) (fake_means(), line {fake_means}). p is 1 plus the number of fake mean "
    "gaps at least as large as the real one, over the number of draws plus 1 (noise_test(), line {noise_test}), "
    "so 0.0005 is the smallest value that 2000 draws can give. The corrected gap is corrected(), line "
    "{corrected}, and the pass rule of 5d is sim_verdict(), line {sim_verdict}. An NLP target is a setting "
    "(task and input). Our own NLP runs are the 5e-5 runs of 14.25 with seeds 42, 1, 2, 3, 4, 5 (own_nlp(), "
    "line {own_nlp}); 14.25 and 14.27 use the first three. Limits: equal seed noise for every model of a target "
    "is assumed; the frozen ranking is treated as free of noise; settings that share a task are treated as "
    "independent in the fake draws, so the NLP p-values can be too small; four published SDs of MNLI with mean "
    "pooling repeat the SciERC values (section 13), hence the row without that setting. The test covers seed "
    "noise only, not the choice of targets (intervals in 14.2) or of test examples; on our own NLP runs the "
    "seeds also change the training sample (except on rte) and the validation rows (except on rte and airline), "
    "so there the seed noise includes these draws. The collapsed runs are in the values file of 14.25 "
    "(nlp_lr_sweep_values.tsv, 5378abdb25a8c498b45492f9e25b5e51). Reliability and correlations rest on 7 models "
    "per target. How the result enters Paper B is Prof. Hazra's decision.")
WHERE = ("target", "reliability", "from_seeds", "from_sds", "fake_means", "noise_test", "corrected",
         "sim_verdict", "own_nlp")
E3 = [
    ("14.28", "5a, 5b (main and side rows) and 5c on knowledge tracing and NLP",
     "pre-specified (gaps already recorded, except the six-seed gap of our own NLP runs)", "yes",
     "Evidence class: pre-specified (data, formulas,"),
    ("14.28", "5d, the test on simulated data", "pre-specified (after trials on simulated data)", "yes",
     "before its commit and gave the same rates, so the result of 5d was known."),
    ("14.28", "the remark on collapsed runs in our own NLP runs", "post hoc", "no",
     "They are the only 3 with collapsed runs:"),
]
READ = (
    "_Read: on knowledge tracing and on the published NLP gold the mean gap is larger than seed noise alone "
    "would give, for both estimators (four main tests; the four on vision are not run yet). The gap on our own "
    "NLP runs at 5e-5 (6 seeds) does not pass the same test. The test on simulated data (5d). Without a shift, "
    "p is below 0.05 in 0.2% to 2.8% of repeats over the 12 cases (limit 7%); with correlation 0.5 and R 0.9 it "
    "is in 87.6% to 99.8% (at least 80% asked). Both parts pass, so the test may be used. It often misses "
    "moderate shifts: at correlation 0.8 only 11.0% to 26.6% of repeats give p below 0.05 at R 0.6, and 48.6% "
    "to 80.2% at R 0.9. With reliable targets only, false alarms reach 27.9% (R 0.3), so that version stays a "
    "side row. Reliability (5a). 7 of 7 knowledge tracing targets are reliable, R from 0.8251 to 0.9977. 9 of "
    "10 published NLP settings are; rte cls is not (R 0.6198, lower limit -0.1037). Main tests (5b). The mean "
    "knowledge tracing gap is +0.2806 for both estimators; the fake gaps average +0.0697 (H-score) and +0.0708 "
    "(LogME), with 95th percentiles of +0.1241 and +0.1293. The mean NLP gap is +0.4583 (H-score) and +0.4440 "
    "(LogME), against +0.0469 and +0.0649 on average and +0.1083 and +0.1345 at the 95th percentile. p is "
    "0.0005 in the 4 tests, the smallest value 2000 draws can give. It is also 0.0005 in the side rows with "
    "reliable targets only, without MNLI mean pooling, and on the four-rate knowledge tracing gold of 14.27 "
    "(gaps +0.2942 and +0.2925). The side row that differs. On our own NLP runs at 5e-5 with 6 seeds the gap is "
    "+0.1560 (H-score) and +0.1512 (LogME), below the average fake gap of +0.2064 and +0.1999; p is 0.7651 and "
    "0.7631. That gap could be seed noise, which is not evidence that there is no gap; no case of 5d has the "
    "size of this row (10 settings, 6 seeds). On the first three of these seeds, the gold of 14.25, the gaps "
    "are +0.2988 and +0.2500. 14.25 and 14.27 read the H-score gap as holding on our fine-tunes at the fixed "
    "and at the tuned rate because its interval over tasks excludes zero; that interval does not test for seed "
    "noise. The three-seed gold and the tuned NLP golds of 14.25 and 14.27 were not tested here. In the six-seed row 3 of the 10 "
    "settings are not reliable (mnli cls, R -2.8471; rte cls, 0.4980; rte mean, 0.1838). They are the "
    "only 3 with collapsed runs: seeds 3, 4, 5 hold 6, and seeds 42 and 1 hold two more on rte cls, from two "
    "encoders in each setting (post hoc, from the values file of 14.25). A few collapsed runs break the "
    "equal-noise assumption of the test, and in 5d (12 models, 3 seeds) one noisy model on 2 of 7 targets "
    "lowers the share of p below 0.05 from 99.8% to 94.4% at correlation 0.5; two such models on 3 of 10 "
    "settings were not simulated. The design has no version of this row with reliable settings only, and none "
    "was computed. Corrected gap (5c, for an appendix, no test). On reliable targets, dividing by sqrt(R) moves "
    "the knowledge tracing gap from +0.2806 to +0.2692 (H-score) and +0.2699 (LogME), and the NLP gap from "
    "+0.5013 to +0.4857 and from +0.4061 to +0.3841; by the upper limit of R the values are +0.2785, +0.2787, "
    "+0.4985 and +0.4021._")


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


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def note() -> str:
    code = Path("analysis/paperB_seed_noise.py").read_text(encoding="utf-8").split("\n")
    return NOTE.format(**{n: 1 + next(i for i, ln in enumerate(code) if ln.startswith(f"def {n}("))
                          for n in WHERE})


def body(lines: list[str]) -> list[str]:
    return ["#### " + lines[0].removeprefix("# "),
            *("###" + ln if ln.startswith("## ") else ln for ln in lines[1:])]


def e3_rows(src: str, own: list[str]) -> list[str]:
    for sec, _, _, _, quote in E3:
        if sum(quote in ln for ln in own) != 1 or "\n".join(own).count(quote) != 1 or quote in src:
            sys.exit(f"ABORT: E3 quote not once in section {sec}: {quote!r}; nothing written")
    return wrap("E3 rows (columns and quote rule of 14.24) for this section:") + [
        "", "| section | part | class | pre-specified | evidence in RESULTS.md |", "|---|---|---|---|---|",
        *(f'| {sec} | {part} | {cls} | {pre} | "{quote}" |' for sec, part, cls, pre, quote in E3)]


def build(src: str) -> str:
    report = {p: p.read_text(encoding="utf-8").rstrip("\n").split("\n") for p in (SIM, KTN)}
    for p, line in CHECKS:
        if line not in report[p]:
            sys.exit(f"ABORT: check line not in {p}: {line!r}; nothing written")
    for name, md5, p in TABLES:
        if (md5 if p == SIM else f"{name} {md5}") not in "\n".join(report[p]):
            sys.exit(f"ABORT: {p} names another {name}; nothing written")
    for sec, q in QUOTES:
        if section(src, sec).count(q) != 1:
            sys.exit(f"ABORT: quote not once in section {sec}: {q!r}; nothing written")
    known = set(NUM.findall(MD5.sub("", "\n".join([*report[SIM], *report[KTN], *(q for _, q in QUOTES)]))))
    if extra := sorted(set(NUM.findall(READ)) - known):
        sys.exit(f"ABORT: numbers in the reading not in the reports: {extra}; nothing written")
    files = [f"{p} {m}" for p, m in CODE] + [f"{p.name} {m}" for p, m in OUTPUTS] + [f"{n} {m}" for n, m, _ in TABLES]
    read = wrap(READ)
    out = ["", HEAD, ""] + wrap(TASK) + [""] + wrap(RUNS)
    out += [""] + wrap("Files (md5): " + ", ".join(files) + ". The data files are listed in the second report.")
    out += ["", "Recorded lines this concerns, quoted (section in brackets):", ""]
    out += [f'- ({sec}) "{q}"' for sec, q in QUOTES]
    out += [""] + wrap("Reports by analysis/paperB_seed_noise.py, verbatim, titles lowered to #### and headings to "
                       "#####.")
    out += [""] + body(report[SIM]) + [""] + body(report[KTN]) + [""] + wrap(note())
    return "\n".join(out + [""] + e3_rows(src, out + read) + [""] + read)


def main() -> None:
    for p, m in [*CODE, *OUTPUTS]:
        pinned(Path(p), m)
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.28")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.27; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.27; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + build(src)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.28")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
