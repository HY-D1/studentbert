from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "a29df431fed5bc80cda9cea0c10e9df3"
LAST = "### 15.13 Paper E: dropout reproducibility under deterministic GPU settings (8.1, 8.2)"
HEAD = ("### 15.14 Paper D: SAINT+ time shift, stage 2 (EdNet, Junyi, Algebra2005, Bridge2006, "
        "ASSIST2009)")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
REPORT = (Path("benchmark_final/paperD_saint_shift/paperD_saint_shift_stage2.md"),
          "f246ee1245dbd8c601bac422a494eead")
CODE = [
    (Path("docs/paperD_saint_time_shift_design.md"), "5d4ce512eae8afff03d564c3847383b7"),
    (Path("docs/paperD_saint_time_shift_amendment1_stage2.md"), "78cf37b3933dba7409bcc8c20cbed46d"),
    (Path("analysis/paperD_saint_shift_stage2.py"), "eaa8dc14e02641b6bec7121a1fc10802"),
    (Path("tests/test_paperD_saint_shift_stage2.py"), "7e5c42846a9b43b822b5f66af5148b6d"),
    (Path("analysis/paperD_saint_shift.py"), "6d0dc4790bb4caa1997ecd9b441da575"),
    (Path("analysis/intervals.py"), "967f98569941d0c66223244dd6698543"),
    (Path("slurm/generators/gen_paperd_saint_shift_stage2.sh"), "080e0feae8ea059b6f01d39ea876a56c"),
    (Path("scripts/train_baseline.py"), "fe2d682310bb437f1c9d6a47246f12fa"),
    (Path("src/models/saint_plus.py"), "cd2a660d10cc03762a78930c1127ceb1"),
    (Path("src/models/saint_plus_shifted.py"), "15055afec2f1aef4bd99df7161171bcf"),
]
CHECKS = [
    "Settings: metric test AUC; 20000 bootstrap resamples, seed 0; reproduction tolerance 0.005. "
    "Inputs: RESULTS.md a29df431fed5bc80cda9cea0c10e9df3, analysis/intervals.py "
    "967f98569941d0c66223244dd6698543, analysis/paperD_saint_shift.py "
    "6d0dc4790bb4caa1997ecd9b441da575, stage 1 report paperD_saint_shift.md "
    "b8f798bdcc85fd7ef09da0985d2c28cd.",
    "Stage 1 check: the ASSIST2017 and Algebra2006 blocks recomputed from saintshift_logs equal the "
    "stage 1 report.",
    "- Outcome 1: mean B - A -0.0143, 95% bootstrap interval [-0.0148, -0.0139] (20000 resamples "
    "over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.",
    "- Outcome 1: mean B - A -0.0447, 95% bootstrap interval [-0.0450, -0.0445] (20000 resamples "
    "over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.",
    "- Outcome 1: mean B - A -0.1877, 95% bootstrap interval [-0.2016, -0.1674] (20000 resamples "
    "over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.",
    "- Outcome 1: mean B - A -0.1695, 95% bootstrap interval [-0.1715, -0.1682] (20000 resamples "
    "over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.",
    "- Outcome 1: mean B - A -0.0053, 95% bootstrap interval [-0.0070, -0.0037] (20000 resamples "
    "over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.",
    "- Outcome 2: SAINT+ shifted mean 0.6713; section 1 row: DKT 0.6799, AKT 0.6721, SAINT+ 0.6860; "
    "the shifted mean ranks 4 of 4.",
    "- Outcome 2: SAINT+ shifted mean 0.7538; section 1 row: DKT 0.7586, AKT 0.7534, SAINT+ 0.7985; "
    "the shifted mean ranks 3 of 4.",
    "- Outcome 2: SAINT+ shifted mean 0.6402; section 1 row: DKT 0.7985, AKT 0.7756, SAINT+ 0.8265; "
    "the shifted mean ranks 4 of 4.",
    "- Outcome 2: SAINT+ shifted mean 0.6842; section 1 row: DKT 0.7946, AKT 0.7731, SAINT+ 0.8534; "
    "the shifted mean ranks 4 of 4.",
    "- Outcome 2: SAINT+ shifted mean 0.8337; section 1 row: DKT 0.8762, AKT 0.8625, SAINT+ 0.8406; "
    "the shifted mean ranks 4 of 4.",
    "- Outcome 3: SAINT+ rerun mean 0.8280 against recorded 0.8265, mean difference +0.0015, largest "
    "absolute difference 0.0058; does NOT reproduce within 0.005 (current code or hardware).",
    "| 4 | 0.7782 | 0.6366 | -0.1416 | 0.7800 | -0.0018 |",
    "| 5 | 0.8398 | 0.6412 | -0.1986 | 0.8340 | +0.0058 |",
    "| ASSIST2017 | 1 | +0.0072 | [+0.0051, +0.0087] | wholly above zero |",
    "| Algebra2006 | 1 | -0.1987 | [-0.2032, -0.1936] | wholly below zero |",
    "Datasets by reading (of 7): wholly below zero 6, spans zero 0, wholly above zero 1. No pooled "
    "mean over datasets.",
]
LINES = [
    ("src/models/saint_plus.py",
     "        enc_in = self.skill_emb(skill) + self.pos_emb(pos) + self.time_emb(time_bin)"),
]
QUOTES = [
    ("1", "SAINT+ is highest on 5 of 7, DKT on 2, EduBERT-pretrained on 0."),
    ("1", "The response-time bin is added to the encoder input unshifted (line 74) and the causal "
          "mask admits the diagonal, so the timing of the response being predicted is in scope for "
          "its own prediction."),
]
TASK = (
    "Task: Prof. Hazra's plan (2026-11-25) lists for Paper D (temporal leakage in knowledge "
    "tracing) \"complete leakage-safe experiments\"; 15.12 ran two of the seven section 1 "
    "datasets and named the other five as needing an amendment and Harry's yes, which he gave on "
    "2026-12-21 (decisions_log). Design: docs/paperD_saint_time_shift_design.md (commit 933a462) "
    "and docs/paperD_saint_time_shift_amendment1_stage2.md (commit 1cdb1a5, 2026-12-21), drafted "
    "before any stage 1 result was seen and committed after 15.12 was recorded and before any stage "
    "2 run; its outcomes are the design's, unchanged, and the edits made after the stage 1 result "
    "was known are the logs folder and queue, the node exclusion, the stage 1 check in the report "
    "script and the closing table (amendment, lines 6 to 8). The report script, its tests and the "
    "generator (commit d41d2d3, a child of 1cdb1a5) were written with the amendment and tested on "
    "synthetic logs only before the runs (the tests read the real RESULTS.md). Evidence class: "
    "pre-specified for stage 2 (outcomes 2 and 3 descriptive), with the stage 1 result known when "
    "the amendment was committed. Runs: 60 jobs (base3_<model>_<dataset>_seed<S>, seeds 42, 1, 2, "
    "3, 4, 5, 30 epochs, v100-sxm2, base2 budgets: EdNet 20000 and Junyi 40000 students, the other "
    "three 100000; no W&B; nodes c0615 and d1020 excluded), all 60 COMPLETED in sacct, a test AUC "
    "in every log, and one completed log per model, dataset and seed (the report script's "
    "completeness check). The script computes the outcomes with the stage 1 function "
    "dataset_block and, before writing, checks the two stage 1 blocks recomputed from the stage 1 "
    "logs against the stage 1 report (md5 pinned in the script and printed in the report's "
    "settings). Report: benchmark_final/paperD_saint_shift/paperD_saint_shift_stage2.md, written by "
    "analysis/paperD_saint_shift_stage2.py (job 12841880, 2026-12-22) and rebuilt byte for byte on "
    "the Mac from the job's printed output (md5 equal to the md5 the job printed).")
NOTE = (
    "Reading rule (design, outcome 1): an interval wholly below zero reads that the recorded SAINT+ "
    "result on that dataset depends on the time stream as recorded (shift and placement together); "
    "an interval spanning zero is inconclusive; an interval wholly above zero is reported as found. "
    "Outcome 2 is descriptive: the section 1 means come from other runs. The report's closing table "
    "repeats the two stage 1 rows of 15.12, so all seven section 1 datasets are now measured. The "
    "amendment named Algebra2005 seed 4 (section 1.1: 0.7800) as a possible cause of a "
    "non-reproduction and a wide interval there. Limits (design): the one-step shift and the move "
    "from encoder to decoder are not separated, so the part due to the step-t time alone, which the "
    "section 1 caveat names, is not measured; per-seed values are 4 dp banners; AUC only. Claims "
    "and framing for Paper D are Prof. Hazra's.")
READ = (
    "_Read: on each of the five stage 2 datasets the shifted model is below the rerun of the "
    "recorded model (A) on 6 of 6 seeds and the interval is wholly below zero: EdNet -0.0143 "
    "[-0.0148, -0.0139], Junyi -0.0447 [-0.0450, -0.0445], Algebra2005 -0.1877 [-0.2016, -0.1674], "
    "Bridge2006 -0.1695 [-0.1715, -0.1682] and ASSIST2009 -0.0053 [-0.0070, -0.0037]. By the "
    "design's rule, the recorded SAINT+ result on each of these five datasets depends on the time "
    "stream as recorded (shift and placement together, not separated). With the two stage 1 "
    "datasets, 6 of 7 read wholly below zero, 0 span zero and 1 (ASSIST2017, +0.0072 [+0.0051, "
    "+0.0087]) reads wholly above zero, reported as found; among the six below zero the mean "
    "ranges from -0.0053 (ASSIST2009) to -0.1987 (Algebra2006), and no mean over datasets is "
    "formed. Descriptively (other runs), the shifted mean would rank 4 of 4 with the three section "
    "1 baselines on EdNet (0.6713, below AKT 0.6721 and DKT 0.6799), Algebra2005 (0.6402), "
    "Bridge2006 (0.6842) and ASSIST2009 (0.8337), and 3 of 4 on Junyi (0.7538, below DKT 0.7586 "
    "and above AKT 0.7534). Algebra2005 has the widest interval: its seed 4 gives -0.1416, the "
    "other five seeds -0.1819 to -0.2076. The rerun A reproduces the section 1.1 per-seed values "
    "within 0.005 per seed on EdNet, Junyi, Bridge2006 and ASSIST2009 (largest absolute "
    "differences 0.0006, 0.0003, 0.0014 and 0.0040); on Algebra2005 it does not: seed 5 differs by "
    "+0.0058, while seed 4, the low recorded seed, differs by -0.0018 (A mean 0.8280 against 0.8265 "
    "recorded). The primary outcome uses the new runs only, so this does not change its numbers._")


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
    if not CHECKS or READ == "PENDING" or PRE == "PENDING":
        sys.exit("ABORT: draft skeleton, PRE, checks and reading not filled; nothing written")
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
    L += ["", "Report by analysis/paperD_saint_shift_stage2.py, headings lowered, the title "
          "to ####:", "", "#### " + title.lstrip("# ")] + body
    L += [""] + wrap(NOTE)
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
        print("skip (already applied): 15.14")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.13; nothing written")
    new = build(check_all(src))
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.14")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
