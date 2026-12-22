from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "9d2e932fc1412e2c49095679b507542f"
LAST = "### 15.12 Paper D: SAINT+ with the response-time stream shifted (ASSIST2017, Algebra2006)"
HEAD = "### 15.13 Paper E: dropout reproducibility under deterministic GPU settings (8.1, 8.2)"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
RERUN = "job 12779048 on node d1007, COMPLETED 0:0 after 1:09:10"
REPORT = (Path("benchmark_final/paperE_dropout_det/paperE_dropout_det.md"),
          "fcf4104704c76621d0587da795f9d5fb")
CODE = [
    (Path("docs/paperE_dropout_reproducibility_design.md"), "914a386aac4d50f0b02f00a51443e349"),
    (Path("analysis/paperE_dropout_det.py"), "ab37637a65812a0a25e8ac907dfa756c"),
    (Path("tests/test_paperE_dropout_det.py"), "d1ebda4dc577c7cb1866cb62b5bd8ab5"),
    (Path("scripts/downstream_edubert_det.py"), "a3590ea0f75a23b797d81b51b6ba4f37"),
    (Path("tests/test_downstream_edubert_det.py"), "5dea827d4e26cb9220d5ee43c66c98d1"),
    (Path("scripts/downstream_edubert.py"), "c0c5e229037a045ae1e056510f204923"),
    (Path("analysis/intervals.py"), "967f98569941d0c66223244dd6698543"),
    (Path("slurm/generators/gen_paperE_dropout_det.sh"), "f20321c8b63b7b511fa5ce5275f1c2c4"),
    (Path("benchmark_final/paperE_dropout_det/stageA.md"), "fdd8c70861320b145350607ef4976f37"),
]
CHECKS = [
    "Logs det_*_<job>.log in dropdet_logs: 84 runs, one completed log each, every log with the "
    "line `deterministic=True cublas=:4096:8`. Per-seed values are the 4 dp log banners.",
    "Settings: stage all; metric test AUC; 20000 bootstrap resamples, seed 0; collapse at or below "
    "0.5200; recorded same-seed spread 0.0435. Inputs: RESULTS.md 9d2e932fc1412e2c49095679b507542f,"
    " analysis/intervals.py 967f98569941d0c66223244dd6698543.",
    "| 8.1 indomain K=50 seed 42 | 0.7638 | 0.7638 | 30 of 30 | identical |",
    "| 8.2 fromassist k5 seed 6 | 0.5364 | 0.5364 | 15 of 15 | identical |",
    "- Outcome 1: pass, both cells identical.",
    "| scratch | 5 | 0.6623 | 0.5238 | 0.6342 | 0.5285 | 0.5275 | 0.5185 | 0.5196 | 0.7029 | 0.5772 |",
    "| 8.1 | indomain - scratch | 5 | -0.0376 | [-0.0541, -0.0264] | wholly below zero | 0 of 3 | "
    "-0.0376 [-0.0541, -0.0264] | holds |",
    "| 8.1 | indomain - scratch | 10 | -0.0456 | [-0.0597, -0.0350] | wholly below zero | 0 of 3 | "
    "-0.0456 [-0.0597, -0.0350] | holds |",
    "| 8.1 | indomain - scratch | 20 | -0.0390 | [-0.0748, -0.0190] | wholly below zero | 0 of 3 | "
    "-0.0390 [-0.0748, -0.0190] | holds |",
    "| 8.1 | indomain - scratch | 50 | -0.0372 | [-0.0651, +0.0007] | spans zero (inconclusive) | "
    "1 of 3 | -0.0373 [-0.0651, +0.0007] | holds |",
    "| 8.1 | junyi - scratch | 50 | +0.0045 | [+0.0005, +0.0072] | wholly above zero | 3 of 3 | "
    "none | reported as found |",
    "| 8.2 | indomain - scratch | 5 | +0.0898 | [+0.0215, +0.1590] | wholly above zero | 5 of 8 | "
    "+0.0902 [+0.0153, +0.1601] | holds |",
    "| 8.2 | fromjunyi - scratch | 10 | +0.0952 | [+0.0566, +0.1317] | wholly above zero | 8 of 8 | "
    "+0.0952 [+0.0569, +0.1315] | holds |",
    "Intervals: 20000 resamples over seeds, seed 0, equal-tail 95%.",
    "| 8.2 | scratch | 5 | 0.5772 | 0.5701 | +0.0071 | yes |",
    "- Outcome 3: 20 of 20 cell means within 0.0435 of the recorded mean.",
    "- Stage A: 0 of 4 runs collapsed.",
    "- Stage B1: 0 of 48 runs collapsed.",
    "- Stage B2: 5 of 32 runs collapsed.",
]
LINES = [
    ("scripts/downstream_edubert.py",
     '            print("[dropout] WARNING: --n_students=%d is IGNORED by the "'),
    ("analysis/paperE_dropout_det.py", '    return f"+{v}" if v >= 0 else f"{v}"'),
]
QUOTES = [
    ("8", "EdNet dropout at n3000: corrected full 8-seed grid"),
    ("8", "Per-seed AUC read from the W&B run summaries at 5 dp, not from the 4 dp log banners"),
    ("8", "scratch k5 s4 (0.4995 / 0.5285) and s5 (0.5000 / 0.5275)"),
    ("8", "s6 (0.5364 / 0.7159)"),
    ("8", "mean +0.0902 [+0.0153, +0.1601], 4/6 seeds positive, seeds 4 and 5 dropped"),
    ("8", "all nodes gpu:v100-sxm2"),
]
TASK = (
    "Task: Prof. Hazra's plan (2026-11-25) lists for Paper E (pretraining transfer across "
    "educational prediction tasks) \"verify dropout reproducibility and leakage-safe "
    "evaluation\"; Harry's 2026-12-21 instruction to keep going with the items that wait on no "
    "decision of Prof. Hazra was read as his yes to this item (decisions_log). Design: "
    "docs/paperE_dropout_reproducibility_design.md (commit 6d6a852, 2026-12-21), committed before "
    "the deterministic wrapper and the analysis script existed; the wrapper, the script, their "
    "tests and the generator were committed together (commit 70b7836); the wrapper and the script "
    "were tested on synthetic fixtures only before the runs (tests/test_downstream_edubert_det.py, "
    "tests/test_paperE_dropout_det.py; the report tests read the real RESULTS.md), and the "
    "generator has no test. Evidence class: pre-specified (outcomes 3 "
    "and 4 descriptive). Runs: 84 runs (85 jobs; one stage B run was submitted twice, below) "
    "through scripts/downstream_edubert_det.py, which sets "
    "CUBLAS_WORKSPACE_CONFIG=:4096:8, torch.use_deterministic_algorithms(True) without warn_only, "
    "cudnn deterministic and benchmark off, then runs scripts/downstream_edubert.py unchanged; the "
    "recorded command lines with the run_type prefixed det_, no W&B, one run per job, v100-sxm2 "
    "(the sbatch GRES): stage A 4 (two cells, each twice), stage B1 48 (the 8.1 grid, ASSIST2017, "
    "30 epochs), stage B2 32 (the 8.2 cells, EdNet, 15 epochs). sacct: the 4 stage A jobs "
    "COMPLETED 0:0 (12770658 to 12770661); of the 81 stage B jobs, 80 COMPLETED and 1 FAILED (the "
    "job below); 84 completed logs, one per run, each with one test AUC banner and the wrapper's "
    "line. Per-seed values are the 4 dp log banners. Reports: analysis/paperE_dropout_det.py, "
    "stage A (job 12775185, 2026-12-21, stageA.md) and all stages (job 12812077, 2026-12-22).")
COHORT = (
    "Cohort (design, known from the code before the runs): scripts/downstream_edubert.py lines 492 "
    "to 497 ignore --n_students for the dropout task and print that a run name containing nNNNN "
    "does not describe the cohort. The 8.2 runs and their det_ reruns pass --n_students 3000, so "
    "the 8.2 heading \"EdNet dropout at n3000\" does not describe the training cohort, which is the"
    " full eligible training split. Section 8.2 itself is unchanged.")
OPS = (
    "Operations (no definition changed): job 12775409 (det_drop_ednet_fromjunyi_k10_n3000_seed4) "
    "on node d1020 ended FAILED 0:9 after 3:37, its batch step CANCELLED at MaxRSS 2846416K of a "
    "48G request with no traceback in the log; who cancelled it is unverified. Its log was moved "
    "to failed_logs/ (tools/move_failed_logs.sh) and the run was submitted again (" + RERUN + "). "
    "Then the 70 stage B sbatch files still in the drip queue (69 plus the rerun) were edited to "
    "exclude node d1020 as well as c0615; the 11 stage B jobs already submitted (3 of them still "
    "pending) kept c0615 only, and slurm/generators/gen_paperE_dropout_det.sh was not changed. The "
    "report reads one completed log per run.")
NOTE = (
    "Reading rules (design, outcome 2): a recorded interval holds if the deterministic interval "
    "excludes zero on the same side, is not reproduced if the new interval spans zero, and is "
    "reversed if it excludes zero on the other side; the 8.1 indomain K = 50 interval, which spans "
    "zero as recorded, holds if the new one also spans zero. The ednet and junyi rows of 8.1 have "
    "no recorded interval and no reading rule, so no direction is read from them here. Outcomes 3 "
    "and 4 are descriptive, and stage B is read only because outcome 1 passed. Seeds: the 8.1 "
    "intervals rest on three seeds, so the percentile bootstrap has at most 10 distinct resample "
    "means, as in the recorded intervals. The recorded 8.2 indomain k5 interval dropped seeds 4 and "
    "5, whose scratch k5 copies disagree (section 8.2, 4 of 6 positive); the deterministic runs have "
    "one value per seed, so the design's contrast uses all 8 seeds. Rounding and display: the 8.1 "
    "recorded means were formed from 5 dp W&B values (section 8.1 source note) and the "
    "deterministic means from 4 dp banners, so the 8.1 outcome 3 differences of 0.0001 are within "
    "that rounding. Six outcome 3 rows print the difference as \"+-0.0000\": a negative difference "
    "smaller than 0.00005 rounds to -0.0000, and signed() (analysis/paperE_dropout_det.py line 59) "
    "prefixes \"+\" because -0.0000 does not compare below zero; read it as zero at 4 dp. The "
    "within test uses the unrounded difference. Outcome 4 counts test AUC only: the stage A audit "
    "of the two fromassist k5 seed 6 logs (cluster logs, not a pinned file) found that neither run "
    "learned on validation, yet both end above 0.5200, so a run that fails to learn is not always "
    "counted. Post hoc (not a design outcome; descriptive): stage A fromassist k5 seed 6 gives "
    "0.5364 twice, the first of its two recorded copies (section 8.2 correction note, 0.5364 / "
    "0.7159). Compared seed by seed with the section 8.2 table, 30 of "
    "the 32 stage B2 values are equal; scratch k5 seeds 4 and 5 give 0.5285 and 0.5275, the second "
    "copies in the section 8.2 correction note (0.4995 / 0.5285, 0.5000 / 0.5275), and these two "
    "make the whole +0.0071 of that cell in outcome 3; the eight indomain k5 values equal the table, "
    "so its +0.0001 is the rounding of the recorded mean. RESULTS.md holds no 8.1 per-seed test AUC "
    "values, so 8.1 is not compared seed by seed. This experiment does not show why earlier copies of the same "
    "runs disagreed (job 7853281 against the w6 jobs in 8.1, the 8.2 duplicates). Scope and limits "
    "(design): determinism makes a rerun repeatable; it does not make one seed's value "
    "representative, so seed variance and collapse still decide the intervals. Deterministic "
    "kernels can differ numerically from the default ones, so outcome 3 is descriptive. GPU type: "
    "the 8.1 recorded runs ran on v100-sxm2 (section 8.1 reproduction note); the recorded 8.2 runs "
    "requested any GPU (slurm/w7_de_*.sbatch, --gres=gpu:1) and section 8.2 names other node "
    "types among them, while every deterministic run requested v100-sxm2 (GRES); the GPU type of "
    "the recorded "
    "runs of the four rerun 8.2 cells is unverified. Junyi dropout and "
    "the next-skill grids are not rerun, and leakage-safe evaluation for dropout (the K-censoring "
    "of 8.1) is taken as recorded. Claims and framing for Paper E are Prof. Hazra's.")
READ = (
    "_Read: under the deterministic settings both stage A cells repeat exactly (0.7638 and 0.5364 "
    "twice; 30 of 30 and 15 of 15 epoch val_AUC lines identical), so outcome 1 passes. By the "
    "design's rule all six recorded readings hold. On ASSIST2017 (8.1), indomain minus scratch is "
    "wholly below zero at K = 5, 10 and 20 (-0.0376 [-0.0541, -0.0264], -0.0456 [-0.0597, "
    "-0.0350], -0.0390 [-0.0748, -0.0190], 0 of 3 seeds positive each) and spans zero at K = 50 as "
    "recorded (-0.0372 [-0.0651, +0.0007], 1 of 3). On EdNet (8.2), indomain k5 minus scratch is "
    "+0.0898 [+0.0215, +0.1590] with 5 of 8 seeds positive and fromjunyi k10 minus scratch +0.0952 "
    "[+0.0566, +0.1317] with 8 of 8, both wholly above zero. The ednet and junyi rows of 8.1 are "
    "reported as found, on three seeds each, with no reading. Descriptively, 20 of 20 cell means "
    "are within 0.0435 of the recorded means, and by test AUC 5 of the 32 stage B2 runs end at or "
    "below 0.5200 against none of the 4 stage A and 48 stage B1 runs. This answers whether the six "
    "recorded section 8 dropout intervals re-derived here hold under deterministic GPU kernels "
    "(they do, by the design's rule); the other section 8 dropout readings were not rerun, and it "
    "does not explain why earlier copies of the same runs disagreed._")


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


def check_all(src: str) -> str:
    if not CHECKS or "PENDING" in TASK + OPS + NOTE + READ:
        sys.exit("ABORT: a PENDING field is not filled; nothing written")
    for p, m in CODE:
        pinned(p, m)
    pinned(*REPORT)
    for name, line in LINES:
        if Path(name).read_text(encoding="utf-8").split("\n").count(line) != 1:
            sys.exit(f"ABORT: line not once in {name}: {line!r}; nothing written")
    report = REPORT[0].read_text(encoding="utf-8")
    for line in CHECKS:
        if line not in report.split("\n"):
            sys.exit(f"ABORT: check line not in the report: {line!r}; nothing written")
    for sec, q in QUOTES:
        start = src.index(f"\n## {sec}. ")
        part = src[start:src.index("\n## ", start + 1)]
        if src.count(q) != 1 or q not in part:
            sys.exit(f"ABORT: quote not once in RESULTS.md section {sec}: {q!r}; nothing written")
    return report


def build(report: str) -> str:
    title, *body = report.rstrip("\n").split("\n")
    body = ["#### " + ln[3:] if ln.startswith("## ") else ln for ln in body]
    L = ["", HEAD, ""] + wrap(TASK)
    files = [f"{p.as_posix()} {m}" for p, m in CODE] + [f"report {REPORT[0].name} {REPORT[1]}"]
    L += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    L += ["", "Reading this concerns, quoted (section in brackets):", ""]
    L += [f'- ({sec}) "{q}"' for sec, q in QUOTES]
    L += ["", "Report by analysis/paperE_dropout_det.py, title replaced by this heading, headings "
          "lowered:", "", "#### " + title.lstrip("# ")] + body
    L += [""] + wrap(COHORT) + [""] + wrap(OPS) + [""] + wrap(NOTE)
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(report)))
    if extra:
        sys.exit(f"ABORT: numbers in the reading not in the report: {extra}; nothing written")
    return "\n".join(L + [""] + wrap(READ)) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        for p, m in CODE:
            pinned(p, m)
        pinned(*REPORT)
        print("skip (already applied): 15.13")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.12; nothing written")
    new = build(check_all(src))
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.13")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
