from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "b405ee24d9f60af30d03dec2ac56b7e2"
HEAD = "### 14.27 C4. One lower learning rate on knowledge tracing and NLP"
LAST = "### 14.26 D1. Practical significance on the run-based NLP golds of 14.25"
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
OUT = Path("benchmark_final/paperB_c4x")
KT, NLP = OUT / "lower_edge_kt.md", OUT / "lower_edge_nlp.md"
OUTPUTS = [
    (OUT / "pilot_gate_kt.md", "735eabe9d9dfb3cc042f6a04d4fbe703"),
    (OUT / "pilot_gate_nlp.md", "84937b077092de3832a76ddfc4574342"),
    (OUT / "lower_edge_kt_values.tsv", "ecbbd013a7cfff0a9f72cb0bca6dcf5c"),
    (OUT / "lower_edge_nlp_values.tsv", "28c8d312896ecf3838ab0b83b9d7f0b4"),
    (KT, "b28161261b3b4f6138d1c04610d8ef24"),
    (NLP, "b3adb7b5fdcedba7b15980f7975aecff"),
]
INPUTS = [
    ("c4_lr_sweep_values.tsv", "65b306fe583090d1ee44b51dddacf2db", KT),
    ("nlp_lr_sweep_values.tsv", "5378abdb25a8c498b45492f9e25b5e51", NLP),
    ("task4_scores.jsonl", "9dfe5d930681ec04d79cb52c149bbc4e", NLP),
]
CODE = [
    ("docs/paperB_c4_lower_edge_design.md", "38ebe04ca534a85ce39c36bd130ea239"),
    ("analysis/paperB_c4x_pilot_gate.py", "c0191ed83f5c9796035b5937e314d0ed"),
    ("tests/test_paperB_c4x_pilot_gate.py", "b80214914e9caf5db16e21786c996ac6"),
    ("slurm/generators/gen_c4x_kt_jobs.sh", "ceb73c8086c8d4d0af7e5faee817503b"),
    ("slurm/generators/gen_c4x_nlp_jobs.sh", "d958c0104976e177c4047f1fb798d597"),
    ("analysis/paperB_c4_lower_edge.py", "caf931177cbb5b9a94d800a5ae2a5911"),
    ("tests/test_paperB_c4_lower_edge.py", "92df52ca62e0a059b5c47f585e584273"),
    ("scripts/finetune_edubert.py", "6e2f70315b430e873c2e94f032309aed"),
    ("scripts/task4_early_ft.py", "9c87a401c955fc90aca772e5c17cbf08"),
    ("scripts/task4_early_ft_det.py", "9a6487a5ec294ea2b50b77b6d471fa73"),
    ("analysis/paperB_c4_lr_sweep.py", "9ad747fb86114845430d3eaa5eac25e7"),
    ("analysis/paperB_b9_nlp_lr_sweep.py", "d121f2228f6481774051c6a1d8ab4819"),
    ("analysis/paperB_stats_b9.py", "97d489dc473349c5d55e04ed43124160"),
    ("analysis/paperB_stats_new.py", "996127d97961d2065f16060c79bf3772"),
    ("analysis/intervals.py", "967f98569941d0c66223244dd6698543"),
]
CHECKS = [
    (KT, "- Ranking changes at 1e-4: 5 of 7 targets (assist2017, ednet, algebra2005, assist2009, algebra2006)."),
    (KT, "| ednet | 6 / 1 / 0 / 0 | ednet | ednet | +0.3333 | +0.4286 | yes | +0.2381 | no |"),
    (KT, "- Choices, all 49: 1e-4 6, 3e-4 24, 1e-3 19, 3e-3 0."),
    (KT, "- Ranking changes for the four-rate tuned gold: 1 of 7 targets (assist2017)."),
    (KT, "| ednet | ednet | ednet | +0.6190 | +0.7500 | yes |"),
    (KT, "| hscore | -0.0221 [-0.0663, +0.0000]; -0.0258 to +0.0000 | spans zero: inconclusive |"),
    (KT, "| logme | -0.0136 [-0.0408, +0.0000]; -0.0159 to +0.0000 | spans zero: inconclusive |"),
    (KT, "- Gap rule (H-score): the fixed recipe does not drive the gap on the longer grid either."),
    (KT, ("- What the C4 design's rule gives: the H-score gap on the tuned gold keeps an interval that excludes "
          "zero, so the fixed recipe is not driving the Paper B result.")),
    (KT, "- Failed runs at 1e-4: 0."),
    (NLP, "- Leave-one-seed-out choices: 5e-6 47, 1.5e-5 134, 5e-5 29, 1.5e-4 0 (of 210)."),
    (NLP, ("- Edge rule: 47 of 210 choices are at 5e-6, the new lowest rate, below one half: most choices lie "
           "inside the grid; the best rate may lie below it only for the 47 at the edge.")),
    (NLP, ("- Gap rule (H-score): the gap holds on our fine-tunes at the fixed and at the tuned rate. The "
           "published gold's own recipe stays untested.")),
    (NLP, "| hscore | -0.0298 [-0.0821, +0.0131]; -0.0461 to -0.0060 | spans zero: inconclusive |"),
    (NLP, "| logme | -0.0286 [-0.0905, +0.0286]; -0.0536 to -0.0030 | spans zero: inconclusive |"),
    (NLP, "| all | 0 of 210 |"),
    (NLP, "- Failed runs at 5e-6: 0."),
]
REPEATED = ("| (a) published |", "| (b) 5e-5 |")
QUOTES = [
    ("14.11", "chosen for 30 of 49 sources, so the best rate may lie below the grid; the rate is chosen on the"),
    ("14.25", "leave-one-seed-out choice is 1.5e-5 in 178 of 210 cases, 5e-5 in 32 and 1.5e-4 in 0; the lower edge"),
]
TASK = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B, C4): a learning-rate sweep over all "
    "source-target pairs, and whether the fine-tuned gold ranking changes. 14.11 (knowledge tracing) and "
    "14.25 (NLP) answer it on three rates each; in both, the lowest rate was chosen most, so the best "
    "rate could lie below the grid. This section adds the next lower rate to each: 1e-4 on knowledge "
    "tracing (49 pairs, seeds 42, 1, 2: 147 runs) and 5e-6 on NLP (7 encoders, 5 tasks, 2 inputs, seeds "
    "42, 1, 2: 210 runs). Harry approved more GPU runs on 2026-12-25, and these were chosen under that. "
    "14.11 and 14.25 stay as recorded. Design: docs/paperB_c4_lower_edge_design.md (commit 7566963, "
    "2026-12-25), committed before the pilot gate, the generators and their tests (commit 94e43f2, "
    "2026-12-25) and before the analysis and its tests (commit 373e3a9, 2026-12-25). The first 7 pilot "
    "jobs were submitted before the analysis was committed and the other 21 after it; the pilot gate "
    "prints no accuracy and no AUC of a run at a new rate. The other 343 runs were submitted after that "
    "commit, and the analysis first ran on real data in job 12974557. Evidence class: pre-specified "
    "(outcomes, rules and wording fixed in the design); the decision to extend the grid, downward only, "
    "was taken after the results of 14.11 and 14.25 were read.")
RUNS = (
    "Runs: a pilot of 28 (the first 14 new runs and 14 reruns of recorded ones), then 343 more; 371 runs "
    "in 147 jobs, 2026-12-25 to 2026-12-26, one v100-sxm2 per job, every job COMPLETED in sacct. No run "
    "failed and none was resubmitted, so the design's rule for a run stopped by an OSError was not "
    "needed. Both pilot gates pass: on NLP, 7 of 7 reruns repeat the recorded accuracy in all 10 epochs; "
    "on knowledge tracing, which sets no determinism flags, the mean rerun differences are within the "
    "0.001 margin. Two details differ from the design's text. The design (Runs) gives finetune_edubert.py "
    "6e2f70315b430e873c2e94f032309aed as the version of the 294 runs of 14.11, and the file list of 14.11 "
    "names the same md5; those runs had finished by 2026-12-07, when the file was "
    "a4730c5aa87af6a8ada6bbb186d49f71 (commit 406d383, 2026-12-08, then changed punctuation in the "
    "docstring and in one comment, no code). The knowledge-tracing jobs exclude node c0615 besides d1020, "
    "although the design keeps the recorded #SBATCH settings, which exclude d1020 only.")
NOTE = (
    "Definitions: a ranking changes when its top-1 set differs from the reference one or Kendall tau-b "
    "falls below the seed-noise tau-b (changes(), analysis/paperB_c4_lr_sweep.py line {changes}, on both "
    "benchmarks). Tuned rate, knowledge tracing: the highest three-seed mean best-epoch validation AUC, "
    "with the three-seed mean test AUC as the value (kt_choose() and kt_tune(), "
    "analysis/paperB_c4_lower_edge.py lines {kt_choose} and {kt_tune}); NLP: the best rate on the other "
    "two seeds (choose() and tune(), analysis/paperB_b9_nlp_lr_sweep.py lines {choose} and {tune}); a "
    "tie goes to the reference rate if it is in it, otherwise to the lowest tied rate. The edge rule is "
    "edge_reading(), line {edge_reading}, and the four-rate minus three-rate gap is gap_change(), line "
    "{gap_change}, of analysis/paperB_c4_lower_edge.py. The gap rules are kt_gap_reading(), line "
    "{kt_gap_reading} there, and gap_reading(), analysis/paperB_b9_nlp_lr_sweep.py line {gap_reading}. "
    "Failure sizes are d1_row(), analysis/paperB_stats_new.py line {d1_row}, as in 14.20 and 14.26: "
    "regret over the pooled sample SD of the pick's and the best's three per-seed values. Limits: one "
    "step down only, and no further rate is run under this design; epochs stay fixed, so a tuned rate is "
    "the best one for that number of epochs, and a lower rate can lose by undertraining; one grid and "
    "one optimizer per benchmark, three seeds per rate, 7 target and 5 task clusters. Knowledge tracing "
    "chooses the rate on the validation split that also picks the epoch and scores on test data; its "
    "comparison with the six-seed gold mixes the rate with the seed count. NLP chooses and scores on "
    "validation rows, on rte and airline the same rows for every seed, so there the choice is in-sample "
    "with respect to rows. The grids join runs of different weeks, and the rerun check covers one "
    "target, or one setting, at one seed and one rate. The failure rows repeat across estimator seeds "
    "and between the two estimators, so their counts are not independent, and the best is the highest of "
    "7 means from the runs that give the SDs, so a regret tends to overstate the gap. How the result "
    "enters Paper B is Prof. Hazra's decision.")
WHERE = {
    "changes": "analysis/paperB_c4_lr_sweep.py",
    "kt_choose": "analysis/paperB_c4_lower_edge.py", "kt_tune": "analysis/paperB_c4_lower_edge.py",
    "edge_reading": "analysis/paperB_c4_lower_edge.py", "gap_change": "analysis/paperB_c4_lower_edge.py",
    "kt_gap_reading": "analysis/paperB_c4_lower_edge.py",
    "choose": "analysis/paperB_b9_nlp_lr_sweep.py", "tune": "analysis/paperB_b9_nlp_lr_sweep.py",
    "gap_reading": "analysis/paperB_b9_nlp_lr_sweep.py", "d1_row": "analysis/paperB_stats_new.py",
}
E3 = [
    ("14.27", "outcomes 1 to 6, the edge rule and the gap rules at the new rates",
     "pre-specified (the grid extended after the results of 14.11 and 14.25 were read)", "yes",
     "(outcomes, rules and wording fixed in the design)"),
    ("14.27", "three-rate numbers, recomputed", "descriptive", "no",
     "The three-rate rows of the headline table, recomputed:"),
    ("14.27", "the remark on the rate chosen for roberta-base", "post hoc", "no", "(post hoc, read from the tables)"),
]
READ = (
    "_Read: on both benchmarks the gap readings of 14.11 and 14.25 hold on the longer grid, and most "
    "choices now lie inside it. Knowledge tracing. At 1e-4 the ranking changes against 1e-3 on 5 of 7 "
    "targets. Validation chooses 1e-4 for 6 of 49 sources, 3e-4 for 24, 1e-3 for 19 and 3e-3 for none. "
    "The 6 are all on ednet (6 of its 7 sources), so the limit of 14.11, a best rate that may lie below "
    "the grid, stays for ednet only. Against the three-rate tuned gold only the ednet ranking moves "
    "(tau-b +0.6190, same top-1); against the recorded gold the tuned ranking changes on assist2017 only, "
    "as in 14.11 (ednet, at +0.3333, stays just above its low reference of +0.2381, so no change there is "
    "weak evidence). The H-score gap (frozen minus fine-tuned rank correlation) is +0.2942 [+0.1241, "
    "+0.4745], beside +0.3163 [+0.1259, +0.5272] on three rates and +0.2806 [+0.1412, +0.4388] on the "
    "recorded gold. Its interval lies above zero, so the fixed recipe does not drive the gap on the "
    "longer grid either, and the C4 design's rule gives the same. The LogME gap is +0.2925 [+0.1276, "
    "+0.4711]. Four-rate minus three-rate is -0.0221 [-0.0663, +0.0000] for H-score and -0.0136 [-0.0408, "
    "+0.0000] for LogME: both intervals reach zero, inconclusive, which is not evidence of no effect. The "
    "difference comes from ednet alone (+0.0000 without it). Top-1 is 14/21 and 13/21, as on three rates. "
    "H-score fails on 7 of 21 rankings and LogME on 8, none below 1 pooled seed SD and 6 of each below 2, "
    "also as on three rates. assist2017 is not a failure (every pick is the tuned best), and algebra2006 "
    "keeps the near-tie label of 14.11 (+0.0019). NLP. At 5e-6 the ranking changes against 5e-5 on 4 of "
    "10 settings (agnews cls, agnews mean, qnli cls, rte cls). With each encoder's rate tuned over four "
    "rates it also changes on 4 (agnews mean, qnli cls, rte cls, airline mean); on three rates it did on "
    "2 (qnli cls, rte cls). The top-1 changes in all 4, on airline mean by 0.02 points, a tie by the "
    "0.1-point margin of D1. The two halves of the seed reference also differ in top-1 in 4 of 10 "
    "settings, not the same ones, so a new top-1 alone is weak evidence. In the 4 changed tuned rankings "
    "tau-b is below its reference too, by the smallest possible step in 3 of them (all but rte cls). The "
    "leave-one-seed-out choice is 5e-6 in 47 of 210 cases, 1.5e-5 in 134, 5e-5 in 29 and 1.5e-4 in 0 "
    "(in-sample with respect to rows on rte and airline). The 47 fall on all 5 tasks (agnews 14, qnli 13, "
    "airline 9, rte 6, mnli 5), and for them the best rate may still lie below the grid. roberta-base, "
    "the tuned top-1 in every setting but airline cls, is chosen at 5e-6 for all seeds on agnews, qnli "
    "and airline (post hoc, read from the tables). The H-score gap is +0.2702 [+0.1214, +0.4190] on the "
    "four-rate tuned gold, beside +0.3000 [+0.1369, +0.4726] on three rates and +0.2988 [+0.1774, "
    "+0.4262] at 5e-5. By the gap rule the gap holds on our fine-tunes at the fixed and at the tuned "
    "rate. The LogME gap, which the rule does not cover, is +0.2786 [+0.1226, +0.4405]. Four-rate minus "
    "three-rate is -0.0298 [-0.0821, +0.0131] and -0.0286 [-0.0905, +0.0286], and four-rate minus 5e-5 is "
    "-0.0286 [-0.0679, +0.0238] and +0.0286 [-0.0619, +0.1702], H-score first: all four are inconclusive, "
    "which is not evidence of no effect. Top-1 is 10/30 by H-score and 8/30 by LogME, on three rates "
    "10/30 and 9/30; regret is 3.41 [0.91, 5.90] and 3.79 [1.08, 6.51] points, on three rates 3.17 [0.60, "
    "5.74] and 3.56 [0.78, 6.35]; no interval was computed for these differences. H-score fails on 20 "
    "rankings, 3 below 1 pooled seed SD and 6 below 2, and LogME on 22, 3 and 3; the 3 below 1 are the "
    "airline mean tie in both. The largest regrets are on rte, 12.39 points (H-score, rte mean, ratio "
    "7.65) and 12.76 (LogME, rte cls, ratio 9.68), the same values as on the tuned gold of 14.26. No run "
    "at 5e-6 ends at or below its majority class (0 of 210). The published gold's own recipe stays "
    "untested._")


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
    lines = {}
    for name, path in WHERE.items():
        code = Path(path).read_text(encoding="utf-8").split("\n")
        lines[name] = 1 + next(i for i, ln in enumerate(code) if ln.startswith(f"def {name}("))
    return NOTE.format(**lines)


def body(lines: list[str]) -> list[str]:
    return ["#### " + lines[0].removeprefix("# "),
            *("###" + ln if ln.startswith("## ") else ln for ln in lines[1:])]


def trim(lines: list[str], src: str) -> tuple[list[str], int]:
    recorded = {*section(src, "14.25").split("\n"), *section(src, "14.26").split("\n")}
    gone = [ln for ln in lines if ln.startswith(REPEATED)]
    if new := [ln for ln in gone if ln not in recorded]:
        sys.exit(f"ABORT: {len(new)} (a) or (b) rows are not in 14.25 or 14.26: {new[0]!r}; nothing written")
    return [ln for ln in lines if ln not in gone], len(gone)


def e3_rows(src: str, own: list[str]) -> list[str]:
    for sec, _, _, _, quote in E3:
        if sum(quote in ln for ln in own) != 1 or "\n".join(own).count(quote) != 1 or quote in src:
            sys.exit(f"ABORT: E3 quote not once in section {sec}: {quote!r}; nothing written")
    return wrap("E3 rows (columns and quote rule of 14.24) for this section:") + [
        "", "| section | part | class | pre-specified | evidence in RESULTS.md |", "|---|---|---|---|---|",
        *(f'| {sec} | {part} | {cls} | {pre} | "{quote}" |' for sec, part, cls, pre, quote in E3)]


def build(src: str) -> str:
    report = {p: p.read_text(encoding="utf-8").rstrip("\n").split("\n") for p in (KT, NLP)}
    for p, line in CHECKS:
        if line not in report[p]:
            sys.exit(f"ABORT: check line not in {p}: {line!r}; nothing written")
    for name, md5, p in INPUTS:
        if f"{name} {md5}" not in "\n".join(report[p]):
            sys.exit(f"ABORT: {p} names another {name}; nothing written")
    for sec, q in QUOTES:
        if section(src, sec).count(q) != 1:
            sys.exit(f"ABORT: quote not once in section {sec}: {q!r}; nothing written")
    nlp, repeated = trim(report[NLP], src)
    known = set(NUM.findall(MD5.sub("", "\n".join([*report[KT], *nlp]))))
    if extra := sorted(set(NUM.findall(READ)) - known):
        sys.exit(f"ABORT: numbers in the reading not in the reports: {extra}; nothing written")
    files = [f"{p} {m}" for p, m in CODE] + [f"{n} {m}" for n, m, _ in INPUTS] + [f"{p.name} {m}" for p, m in OUTPUTS]
    read = wrap(READ)
    out = ["", HEAD, ""] + wrap(TASK) + [""] + wrap(RUNS)
    out += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    out += ["", "Recorded lines this concerns, quoted (section in brackets):", ""]
    out += [f'- ({sec}) "{q}"' for sec, q in QUOTES]
    out += [""] + wrap("Reports by analysis/paperB_c4_lower_edge.py, titles lowered to #### and headings to #####. The "
                       f"NLP report's {repeated} rows for the golds (a) published and (b) 5e-5 repeat rows of 14.25 and "
                       "14.26 word for word (checked by this patcher) and are left out here; everything else is "
                       "verbatim.")
    out += [""] + body(report[KT]) + [""] + body(nlp) + [""] + wrap(note())
    return "\n".join(out + [""] + e3_rows(src, out + read) + [""] + read)


def main() -> None:
    for p, m in [*CODE, *OUTPUTS]:
        pinned(Path(p), m)
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.27")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.26; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.26; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + build(src)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.27")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
