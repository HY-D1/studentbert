from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "d03aed0c0ff86e96aa0145d94fd483ee"
HEAD = "### 14.25 C4. Learning-rate sweep on the NLP benchmark (run-based fine-tuned gold)"
LAST = ("### 14.24 E3. Pre-specified against exploratory analyses, addendum 2 (sections 14.22 and "
        "14.23)")
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
REPORT = Path("benchmark_final/paperB_b9/nlp_lr_sweep.md")
VALUES = Path("benchmark_final/paperB_b9/nlp_lr_sweep_values.tsv")
GATE = Path("benchmark_final/paperB_b9/pilot_gate.md")
GATE_MD5 = "52b3b627878cba47f3f0af17d4e453ed"

JOB = "12923053"
REPORT_MD5 = "94cf8aa4151b62a0ab2e3b68c755cc4b"
VALUES_MD5 = "5378abdb25a8c498b45492f9e25b5e51"
RUNS = (
    "Runs: 840 GPU runs in 303 jobs (301 planned and 2 resubmitted), 2026-12-23 to 2026-12-25, "
    "one v100-sxm2 per job, every job COMPLETED in sacct; no run is a listed failure. 2 runs "
    "stopped once in load_dataset() with OSError: [Errno 116] Stale file handle, before the first "
    "epoch, and were resubmitted once under Amendment 1, before the report was written; both "
    "finished. They are twitter-roberta-base on rte mean at 1.5e-5, seed 42 (job 12900972, then "
    "12919316), found before the amendment, and biobert-v1.1 on rte cls at 5e-5, seed 2 (job "
    "12921274, then 12922070), found after it.")
CHECKS = [
    ("- Ranking changes at 1.5e-5: 2 of 10 settings (qnli cls, rte cls); undetermined: none; "
     "not computed: none. By task: agnews 0 of 2, mnli 0 of 2, qnli 1 of 2, rte 1 of 2, "
     "airline 0 of 2. The two halves of the seed-noise reference have a different top-1 in 4 "
     "of 10 settings."),
    ("- Ranking changes at 1.5e-4: 10 of 10 settings (agnews cls, agnews mean, mnli cls, mnli "
     "mean, qnli cls, qnli mean, rte cls, rte mean, airline cls, airline mean); undetermined: "
     "none; not computed: none. By task: agnews 2 of 2, mnli 2 of 2, qnli 2 of 2, rte 2 of 2, "
     "airline 2 of 2. The two halves of the seed-noise reference have a different top-1 in 4 "
     "of 10 settings."),
    ("- Ranking changes for the tuned gold: 2 of 10 settings (qnli cls, rte cls); "
     "undetermined: none; not computed: none. By task: agnews 0 of 2, mnli 0 of 2, qnli 1 of "
     "2, rte 1 of 2, airline 0 of 2. The two halves of the seed-noise reference have a "
     "different top-1 in 4 of 10 settings."),
    "- Leave-one-seed-out choices: 1.5e-5 178, 5e-5 32, 1.5e-4 0 (of 210).",
    "- In-sample choices (highest three-seed mean): 1.5e-5 61, 5e-5 9, 1.5e-4 0 (of 70).",
    ("- Gap rule (H-score): the gap holds on our fine-tunes at the fixed and at the tuned "
     "rate. The published gold's own recipe stays untested."),
    "| all | 0 of 210 | 2 of 210 | 144 of 210 | 6 of 210 |",
    ("| hscore | 10 of 10 | +0.2988 [+0.1774, +0.4262]; +0.2381 to +0.3378 | excludes zero | "
     "+0.3000 [+0.1369, +0.4726]; +0.2158 to +0.3571 | excludes zero | +0.0012 [-0.0464, "
     "+0.0500]; -0.0223 to +0.0193 | spans zero: inconclusive |"),
    ("| logme | 10 of 10 | +0.2500 [+0.0714, +0.4667]; +0.1592 to +0.3125 | excludes zero | "
     "+0.3071 [+0.1417, +0.5131]; +0.2054 to +0.3661 | excludes zero | +0.0571 [-0.0310, "
     "+0.1524]; +0.0134 to +0.0893 | spans zero: inconclusive |"),
    ("| qnli cls | 1.5e-5 | roberta-base | twitter-roberta-base | +0.8095 | +0.8929 | no | "
     "+0.7143 | yes |"),
    ("| rte cls | 1.5e-5 | roberta-base | bert-base-uncased | -0.0476 | -0.1429 | no | +0.4286 "
     "| yes |"),
    ("| qnli cls | tuned | roberta-base | twitter-roberta-base | +0.8095 | +0.8929 | no | "
     "+0.7143 | yes |"),
    ("| rte cls | tuned | roberta-base | bert-base-uncased | +0.1429 | +0.0357 | no | +0.4286 "
     "| yes |"),
    ("| rte cls | roberta-base | 76.7750 | 56.3177 | 52.7076 | 66.9073 | 76.7750 | 1.5e-5, "
     "1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |"),
    ("| (b) 5e-5 | hscore | top1 | 7/30 | 0.2333 [0.0000, 0.6333]; 0.0417 to 0.2917 |  | 10 of "
     "10 | 30 of 30 |"),
    ("| (b) 5e-5 | hscore | regret |  | 3.72 [0.67, 6.89]; 2.30 to 4.65 |  | 10 of 10 | 30 of "
     "30 |"),
    ("| (c) tuned | hscore | top1 | 10/30 | 0.3333 [0.0333, 0.7000]; 0.1667 to 0.4167 |  | 10 "
     "of 10 | 30 of 30 |"),
    ("| (c) tuned | hscore | regret |  | 3.17 [0.60, 5.74]; 2.25 to 3.96 |  | 10 of 10 | 30 of "
     "30 |"),
    ("| (a) published | hscore | gap_frozen_minus_tuned |  | +0.4583 [+0.2429, +0.6655]; "
     "+0.3720 to +0.5551 | excludes zero | 10 of 10 | 30 of 30 |"),
    ("- Finished runs with an earlier script error: "
     "b9_lr1.5e-5/rte/cardiffnlp__twitter-roberta-base_mean_s42.json "
     "(b9_lr1.5e-5_rte_cardiffnlp__twitter-roberta-base_mean_s42-1-2.sbatch_12900972.log: "
     "OSError: [Errno 116] Stale file handle); "
     "b9_lr5e-5/rte/dmis-lab__biobert-v1.1_cls_s2.json "
     "(b9_lr5e-5_rte_dmis-lab__biobert-v1.1_cls_s42-1-2.sbatch_12921274.log: OSError: [Errno "
     "116] Stale file handle)."),
]
READ = (
    "_Read: by the design's rule the fine-tuned ranking changes on 2 of 10 settings at 1.5e-5 "
    "(qnli cls, rte cls), on 10 of 10 at 1.5e-4, and on the same 2 of 10 when each encoder's rate "
    "is tuned. In both of those settings the top-1 encoder changes. On qnli cls only the top-1 "
    "part of the rule fires (tau-b +0.8095 at 1.5e-5 and tuned, against +0.7143 for the seed "
    "reference), and the two halves of the 5e-5 runs differ in top-1 there too, as they do in 4 "
    "of 10 settings; so by top-1 and tau-b this change is no larger than the one between the two "
    "halves, which also differ in training sample and validation rows. On rte cls both parts fire "
    "(tau-b -0.0476 at 1.5e-5 and +0.1429 tuned, against +0.4286). roberta-base is last there at "
    "5e-5 (56.3177 points; its seeds 42 and 1 are the 2 collapsed runs of the 5e-5 column, by the "
    "collapsed column of the values file) and first at 1.5e-5 (76.7750); this describes one "
    "encoder, not the whole change. The seed reference makes 'no change' easy to reach: seeds 3, "
    "4, 5 hold 6 more collapsed runs, 2 each on mnli cls, rte cls and rte mean, the three "
    "settings with the lowest references (-0.0476, +0.4286, +0.2381). On mnli cls the ranking is "
    "identical at 1.5e-5 and tuned (+1.0000), so nothing rests on the reference there; on rte "
    "mean (+0.4286 at 1.5e-5, +0.5238 tuned) no change is weak evidence. At 1.5e-4, 144 of 210 "
    "runs end at or below their majority-class accuracy, against 0 of 210 at 1.5e-5 and 2 of 210 "
    "at 5e-5 on the same seeds, so the rankings at 1.5e-4 reflect in large part which encoders "
    "still train at that rate. The leave-one-seed-out choice is 1.5e-5 in 178 of 210 cases, 5e-5 "
    "in 32 and 1.5e-4 in 0; the lower edge of the grid is chosen most, so the best rate may lie "
    "below it. On rte and airline, rte cls included, that choice is in-sample with respect to "
    "rows. The H-score gap (frozen minus fine-tuned rank correlation) is +0.2988 [+0.1774, "
    "+0.4262] on our 5e-5 runs and +0.3000 [+0.1369, +0.4726] at the tuned rate. Both intervals "
    "exclude zero, so by the gap rule the gap holds on our fine-tunes at the fixed and at the "
    "tuned rate. Tuned minus fixed is +0.0012 [-0.0464, +0.0500]: the interval spans zero, "
    "inconclusive, which is not evidence that the rate has no effect. For LogME, which the gap "
    "rule does not cover, the gaps are +0.2500 [+0.0714, +0.4667] and +0.3071 [+0.1417, +0.5131], "
    "and the difference is +0.0571 [-0.0310, +0.1524], also inconclusive. The best encoder is "
    "picked in 7/30 rankings at 5e-5 and 10/30 tuned by H-score and in 9/30 and 9/30 by LogME; "
    "regret is 3.72 [0.67, 6.89] and 3.17 [0.60, 5.74] points for H-score and 2.57 [0.60, 5.10] "
    "and 3.56 [0.78, 6.35] for LogME; no interval was computed for these differences. Both "
    "H-score gaps are below the +0.4583 [+0.2429, +0.6655] on the published gold in value. The "
    "5e-5 runs differ from that gold in protocol (sample size, epochs, schedule, validation rows, "
    "seeds) and the tuned gold in protocol and rate; no interval was computed for either "
    "difference. Descriptively, the top-1 encoder is the published one in 6 of 10 settings at "
    "5e-5 and in all but 2 of 10 (agnews cls, agnews mean) when tuned. The published gold's own "
    "recipe stays untested._")

CODE = [
    ("docs/paperB_b9_c4_nlp_design.md", "35ca007b1b544d3b98ec78fb042f857d"),
    ("docs/paperB_b9_c4_nlp_amendment1.md", "7a6ee0ff17ec81f325da75fcd0402f2f"),
    ("analysis/paperB_b9_pilot_gate.py", "75177c820d9771bd72544721280d6895"),
    ("tests/test_paperB_b9_pilot_gate.py", "1376930c36d51c5540d2b4b1f9d1d2da"),
    ("analysis/paperB_b9_nlp_lr_sweep.py", "d121f2228f6481774051c6a1d8ab4819"),
    ("tests/test_paperB_b9_nlp_lr_sweep.py", "f8798b477d928912f5e5010c3822f01d"),
    ("slurm/generators/gen_b9_nlp_lr_jobs.sh", "9475e745965abe4546eb10ab0c2c7ec7"),
    ("tools/run_finish_all.sh", "6acc6567cba53a2b9599fdd2684d1ca7"),
    ("scripts/task4_early_ft.py", "9c87a401c955fc90aca772e5c17cbf08"),
    ("scripts/task4_early_ft_det.py", "9a6487a5ec294ea2b50b77b6d471fa73"),
    ("analysis/task4_evaluate.py", "bcb74e0ded1b80212dba8e2a3b9d71b5"),
    ("analysis/paperB_c4_lr_sweep.py", "9ad747fb86114845430d3eaa5eac25e7"),
    ("analysis/intervals.py", "967f98569941d0c66223244dd6698543"),
    ("analysis/paperB_stats.py", "ac3eefdebfc1b37130fc8a3374f6fe49"),
]
TASK = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B, C4): a learning-rate sweep for all "
    "source-target pairs with 3 learning rates, and whether the fine-tuned gold ranking changes. "
    "14.11 covers knowledge tracing only; this section covers the NLP benchmark. Harry decided on "
    "2026-12-23 to run it. Design: docs/paperB_b9_c4_nlp_design.md (commit da06606, 2026-12-23), "
    "committed before the pilot gate, the generator, the analysis and their tests (commit e943b3e, "
    "2026-12-23). Evidence class: pre-specified; the references built from the 12.29 runs are "
    "descriptive. The published NLP gold cannot be rerun, so the golds here are our own "
    "deterministic fine-tunes at 1.5e-5, 5e-5 and 1.5e-4: 7 encoders, 5 tasks, 2 inputs, seeds 42, "
    "1, 2, and seeds 3, 4, 5 at 5e-5 as the seed-noise reference (840 runs). The 21 pilot runs "
    "passed the gate (pilot_gate.md); the gate prints no accuracy and no ranking. Amendment 1 "
    "(docs/paperB_b9_c4_nlp_amendment1.md, commit 0d3c157, 2026-12-25), committed after the campaign "
    "had started and before any of its results was read, lets a run that stopped on a storage error "
    "before training be resubmitted once.")
QUOTES = [
    ("14.2", "| NLP | hscore | gap_frozen_minus_tuned |  | +0.4583 [+0.2429, +0.6655]; +0.3720 to "
             "+0.5551 | 5 | 30 |"),
    ("14.2", "| NLP | logme | gap_frozen_minus_tuned |  | +0.4440 [+0.2524, +0.5643]; +0.4092 to "
             "+0.5372 | 5 | 30 |"),
    ("14.11", "(label()). Limits: knowledge tracing only (NLP is out of the design's scope); the "
              "tuned gold is a"),
]
NOTE = (
    "Definitions in analysis/paperB_b9_nlp_lr_sweep.py: the value of a run is its validation "
    "accuracy after epoch 10 in points, an exact fraction of its validation rows (value(), line "
    "{value}); a ranking changes when the top-1 set differs from the 5e-5 one or Kendall tau-b falls "
    "below the setting's seed-noise tau-b (change(), line {change}; changes(), "
    "analysis/paperB_c4_lr_sweep.py line 163); the tuned rate of a seed is the best on the other two "
    "seeds, ties to 5e-5, then 1.5e-5 (tune(), line {tune}; choose(), line {choose}); the gap rule is "
    "gap_reading(), line {gap_reading}; a run is collapsed at or below its majority-class accuracy "
    "(collapsed(), line {collapsed}) and stays in every outcome. Limits: a run-based gold "
    "(10,000-example sample, all 2,490 examples on rte, 10 epochs, a constant rate, no warmup, 3 "
    "seeds), not the published one, whose own recipe stays untested; validation rows only, and on "
    "rte and airline every seed scores the same rows, so there the rate choice is in-sample with "
    "respect to rows, while on the other tasks the validation draws of the seeds overlap in part; "
    "the seed-noise reference changes samples and validation rows that the rate comparison shares "
    "(rte keeps its sample, rte and airline their rows), which makes 'no change' easier, and the "
    "top-1 part of the rule has no noise allowance, which makes 'change' easier; the fine-tunes and "
    "the estimator scores share training samples at seeds 42, 1, 2; one grid and one optimizer; 5 "
    "task clusters. How the result enters Paper B is Prof. Hazra's decision.")
B9_CLASS = "class: pre-specified; the references built from the 12.29 runs are descriptive."
E3 = [
    ("14.25", "outcomes 1 to 4 on the new runs",
     "pre-specified (amendment 1 after the campaign started, before any of its results was read)",
     "yes", B9_CLASS),
    ("14.25", "references built from the 12.29 runs", "descriptive", "no", B9_CLASS),
    ("15.18", "O1 and O2", "pre-specified", "yes",
     "Evidence class: pre-specified (O3 to O5 descriptive)."),
    ("15.18", "O3 to O5", "descriptive", "no",
     "#### O3 (descriptive): paired difference on the other view and gold"),
    ("15.19", "recomputed numbers and the reading per table", "pre-specified (read-outs descriptive)",
     "yes", "##### Against 12.3 (pretrained and practical views)"),
    ("15.19", "order change per ranking", "descriptive", "no",
     "The top candidate is the same in 21"),
]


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
    code = Path("analysis/paperB_b9_nlp_lr_sweep.py").read_text(encoding="utf-8").split("\n")
    lines = {n: 1 + next(i for i, ln in enumerate(code) if ln.startswith(f"def {n}("))
             for n in re.findall(r"\{(\w+)\}", NOTE)}
    return NOTE.format(**lines)


def e3_rows(src: str, own: list[str]) -> list[str]:
    for sec, _, _, _, quote in E3:
        text = "\n".join(own) if sec == "14.25" else section(src, sec)
        if text.count(quote) != 1 or src.count(quote) != (sec != "14.25"):
            sys.exit(f"ABORT: E3 quote not once in section {sec}: {quote!r}; nothing written")
    head = ("E3 rows (columns and quote rule of 14.24: each quote is one line, once in RESULTS.md "
            "outside the E3 tables and inside its section) for this section and for the two Paper B "
            "follow-ups recorded since 14.24:")
    rows = [f'| {s} | {part} | {cls} | {pre} | "{q}" |' for s, part, cls, pre, q in E3]
    return wrap(head) + ["", "| section | part | class | pre-specified | evidence in RESULTS.md |",
                         "|---|---|---|---|---|", *rows]


def build(src: str) -> str:
    report = REPORT.read_text(encoding="utf-8")
    lines = report.rstrip("\n").split("\n")
    for line in CHECKS:
        if line not in lines:
            sys.exit(f"ABORT: check line not in the report: {line!r}; nothing written")
    for sec, q in QUOTES:
        if section(src, sec).count(q) != 1:
            sys.exit(f"ABORT: quote not once in section {sec}: {q!r}; nothing written")
    known = set(NUM.findall(MD5.sub("", report)))
    if extra := sorted(set(NUM.findall(READ)) - known):
        sys.exit(f"ABORT: numbers in the reading not in the report: {extra}; nothing written")
    if f"Files: {VALUES.name} {VALUES_MD5}" not in lines:
        sys.exit("ABORT: the report names another values file; nothing written")
    files = [f"{p} {m}" for p, m in CODE]
    files += [f"{GATE.name} {GATE_MD5}", f"{VALUES.name} {VALUES_MD5}",
              f"report {REPORT.name} {REPORT_MD5}"]
    body = ["#### " + lines[0].lstrip("# ")]
    body += ["##" + ln if ln.startswith("## ") else ln for ln in lines[1:]]
    out = ["", HEAD, ""] + wrap(f"{TASK} {RUNS} Report: job {JOB}.")
    out += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    out += ["", "Recorded lines this concerns, quoted (section in brackets):", ""]
    out += [f'- ({sec}) "{q}"' for sec, q in QUOTES]
    out += ["", "Report by analysis/paperB_b9_nlp_lr_sweep.py, headings lowered, the title to ####:",
            ""] + body
    return "\n".join(out + [""] + wrap(note()) + [""] + e3_rows(src, out) + [""] + wrap(READ))


def main() -> None:
    names = ("JOB", "REPORT_MD5", "VALUES_MD5", "RUNS", "CHECKS", "READ")
    if empty := [n for n in names if not globals()[n]]:
        sys.exit(f"ABORT: skeleton not filled: {', '.join(empty)}; nothing written")
    for p, m in [*CODE, (GATE, GATE_MD5), (VALUES, VALUES_MD5), (REPORT, REPORT_MD5)]:
        pinned(Path(p), m)
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.25")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.24; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.24; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + build(src)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.25")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
