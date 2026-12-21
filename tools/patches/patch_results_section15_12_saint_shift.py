from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "fe4b5475437de7d11b1318b3bd6ebab1"
LAST = ("### 15.11 Correction: section 5 truncation below K = 512 lost the pretrained positional "
        "table")
HEAD = "### 15.12 Paper D: SAINT+ with the response-time stream shifted (ASSIST2017, Algebra2006)"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
REPORT = (Path("benchmark_final/paperD_saint_shift/paperD_saint_shift.md"),
          "b8f798bdcc85fd7ef09da0985d2c28cd")
CODE = [
    (Path("docs/paperD_saint_time_shift_design.md"), "5d4ce512eae8afff03d564c3847383b7"),
    (Path("analysis/paperD_saint_shift.py"), "6d0dc4790bb4caa1997ecd9b441da575"),
    (Path("tests/test_paperD_saint_shift.py"), "81175ecbf777db984bb0d2d3f10b7955"),
    (Path("analysis/intervals.py"), "967f98569941d0c66223244dd6698543"),
    (Path("slurm/generators/gen_paperd_saint_shift.sh"), "a15b337b0de8fee4288870fb774128dd"),
    (Path("scripts/train_baseline.py"), "fe2d682310bb437f1c9d6a47246f12fa"),
    (Path("src/models/saint_plus.py"), "cd2a660d10cc03762a78930c1127ceb1"),
    (Path("src/models/saint_plus_shifted.py"), "15055afec2f1aef4bd99df7161171bcf"),
    (Path("tests/test_kt_baseline_leakage.py"), "dc8905f487dba9d99e778176b5eabc2b"),
]
CHECKS = [
    "Settings: metric test AUC; 20000 bootstrap resamples, seed 0; reproduction tolerance 0.005. "
    "Inputs: RESULTS.md fe4b5475437de7d11b1318b3bd6ebab1, analysis/intervals.py "
    "967f98569941d0c66223244dd6698543.",
    "| 42 | 0.6286 | 0.6374 | +0.0088 | 0.6286 | +0.0000 |",
    "| 3 | 0.6340 | 0.6363 | +0.0023 | 0.6322 | +0.0018 |",
    "- Outcome 1: mean B - A +0.0072, 95% bootstrap interval [+0.0051, +0.0087] (20000 resamples "
    "over 6 seeds), wholly above zero; B below A in 0 of 6 seeds.",
    "- Outcome 2: SAINT+ shifted mean 0.6365; section 1 row: DKT 0.6974, AKT 0.6519, SAINT+ "
    "0.6290; the shifted mean ranks 3 of 4.",
    "- Outcome 3: SAINT+ rerun mean 0.6294 against recorded 0.6290, mean difference +0.0004, "
    "largest absolute difference 0.0018; reproduces within 0.005.",
    "| 42 | 0.8762 | 0.6743 | -0.2019 | 0.8762 | +0.0000 |",
    "| 1 | 0.8747 | 0.6875 | -0.1872 | 0.8741 | +0.0006 |",
    "| 5 | 0.8742 | 0.6669 | -0.2073 | 0.8734 | +0.0008 |",
    "- Outcome 1: mean B - A -0.1987, 95% bootstrap interval [-0.2032, -0.1936] (20000 resamples "
    "over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.",
    "- Outcome 2: SAINT+ shifted mean 0.6762; section 1 row: DKT 0.8028, AKT 0.7741, SAINT+ "
    "0.8748; the shifted mean ranks 4 of 4.",
    "- Outcome 3: SAINT+ rerun mean 0.8749 against recorded 0.8748, mean difference +0.0001, "
    "largest absolute difference 0.0015; reproduces within 0.005.",
]
LINES = [
    ("src/models/saint_plus.py",
     "        enc_in = self.skill_emb(skill) + self.pos_emb(pos) + self.time_emb(time_bin)"),
]
QUOTES = [("1", "The size of the effect on the SAINT+ cells has not been measured.")]
TASK = (
    "Task: Prof. Hazra's plan (2026-11-25) lists for Paper D (temporal leakage in knowledge "
    "tracing) \"complete leakage-safe experiments\"; Harry's 2026-12-21 instruction to keep going "
    "with the items that wait on no decision of Prof. Hazra was read as his yes to this item "
    "(decisions_log). Design: docs/paperD_saint_time_shift_design.md (commit 933a462, "
    "2026-12-21), committed before any run of the shifted model; the analysis script, its tests "
    "and the generator (commit 3b4cf3f) were tested on synthetic logs only before the runs (the "
    "tests read the real RESULTS.md). Commit 8f41bb8, after the runs and before the report, added"
    " to the script a pin of analysis/intervals.py and a printed settings line; it changes no "
    "definition. Evidence class: pre-specified (outcomes 2 and 3 descriptive). Runs: 24 jobs "
    "(base3_<model>_<dataset>_seed<S>, seeds 42, 1, 2, 3, 4, 5, 30 epochs, v100-sxm2, no W&B), "
    "all COMPLETED 0:0 in sacct, one completed log each. Models: A is the recorded SAINT+ "
    "(src/models/saint_plus.py), whose encoder input adds the response-time bin of step t "
    "unshifted while the causal mask admits the diagonal, so the prediction at step t sees the "
    "response time of step t (tests/test_kt_baseline_leakage.py); B "
    "(src/models/saint_plus_shifted.py) gives the encoder skill and position only and the decoder"
    " the previous step's correctness and time bin. B changes two things, the one-step shift and "
    "the move from encoder to decoder, and this experiment does not separate them. A, rerun under"
    " the current code, is the same-code control; the primary outcome uses the new runs only. "
    "Per-seed values are the 4 dp log banners, so a difference of two banners carries at most "
    "0.0001 of rounding. Report: analysis/paperD_saint_shift.py (job 12770625, 2026-12-21).")
NOTE = (
    "Reading rule (design, outcome 1): an interval wholly below zero reads that the recorded "
    "SAINT+ result on that dataset depends on the time stream as recorded (shift and placement "
    "together); an interval spanning zero is inconclusive; an interval wholly above zero is "
    "reported as found. Outcome 2 is descriptive: the section 1 means come from other runs. "
    "Algebra2006 was chosen as the row where the recorded SAINT+ leads DKT by the most and "
    "ASSIST2017 as the cheapest (design), so the two are not a random sample of the rows. Scope: "
    "two of the seven section 1 datasets; the other five need an amendment and Harry's yes. AUC "
    "only. Claims and framing for Paper D are Prof. Hazra's.")
READ = (
    "_Read: on Algebra2006 the shifted model is below the rerun of the recorded model (A) on 6 of"
    " 6 seeds, mean B - A -0.1987 [-0.2032, -0.1936], wholly below zero, so by the design's rule "
    "the recorded SAINT+ result there depends on the time stream as recorded (shift and placement"
    " together, not separated). Descriptively (other runs), the shifted mean 0.6762 would rank 4 "
    "of 4 with the three section 1 baselines (DKT 0.8028, AKT 0.7741, SAINT+ 0.8748). On "
    "ASSIST2017 the shifted model is above A (B below A in 0 of 6 seeds), mean +0.0072 [+0.0051, "
    "+0.0087], wholly above zero, reported as found. Descriptively (other runs), the shifted mean"
    " 0.6365 would rank 3 of 4 with the three section 1 baselines, above SAINT+ 0.6290 and below "
    "DKT 0.6974 and AKT 0.6519. The rerun A reproduces the section 1.1 per-seed values of both "
    "datasets within 0.005 per seed (exactly on three seed values; largest absolute differences "
    "0.0018 and 0.0015). This gives, on these two datasets, the combined effect of the shift and "
    "the move to the decoder; the part due to the step-t time alone, which the section 1 caveat "
    "names, is not separated, and the other five datasets are not measured._")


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
    L += ["", "Report by analysis/paperD_saint_shift.py, title replaced by this heading, headings "
          "lowered:", "", "#### " + title.lstrip("# ")] + body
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
        print("skip (already applied): 15.12")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.11; nothing written")
    new = build(check_all(src))
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.12")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
