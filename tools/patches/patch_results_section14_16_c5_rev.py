from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import sys
import textwrap
from fractions import Fraction
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "e30da28085498c184daf167d4364e2c9"
CODE = {
    Path("docs/paperB_c5_adaptation_regimes_design.md"): "eb8f232fc096b22c42421839869e5788",
    Path("scripts/c5_adapt.py"): "16655a36f65be9a916330554ff8cb69a",
    Path("tools/c5_pilot_gate.py"): "00b737064aea2152c50c74121d40b2ff",
    Path("slurm/generators/gen_c5_kt_jobs_v2.sh"): "921b541233b49d4ebde94a9c3f26671d",
    Path("analysis/paperB_c5_regimes.py"): "23a4463c07ad2978609a5e1a6d4cc49b",
    Path("tests/test_paperB_c5_regimes.py"): "6e2fd99cae9f501d7c8a80e3a211dbc5",
}
RUN_VERSION = ("c5d4a08", "scripts/c5_adapt.py", "eb8961d14c2b84683261fce3f80e1622")
FIRST_ANALYSIS = ("2e7ef5c", "analysis/paperB_c5_regimes.py", "68e0098133071de35fc861bd2b547280")
OUTDIR = "/projects/algl/dai.hany/c5kt_v2_20261220"
REPORT = "paperB_c5_regimes_report.md"
SUMMARY = "paperB_c5_regimes_summary.tsv"
TARGETS_TSV = "paperB_c5_regimes_targets.tsv"
OUTS = {
    REPORT: "9193ea6367ba5606abc954554ee3ed98",
    "paperB_c5_regimes_runs.tsv": "e55d2043b94e98bc3f867908a12ee7c9",
    TARGETS_TSV: "52fb5e5c7cbc1143381e7d0b97a2ac63",
    SUMMARY: "d5f196f25d5dc17e7ef8e78bdd310545",
    "c5kt2_12748851.log": "97c25a549487dede39db5989e33aa871",
}
HEAD = "### 14.16 C5. Adaptation regimes on knowledge tracing: probe, last block, LP-FT, full"
LAST = "### 14.15 C7. SFDA, PED, TransRate, GBC and LEAD on the vision benchmark"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# C5: the frozen-to-fine-tuned gap by adaptation regime, knowledge tracing"
CHECKS = [
    "Runs: 441 C5 logs (probe, block, lpft x 7 targets x 7 sources x seeds 42, 1, 2), one per run "
    "and none outside the grid;",
    "Reproduced: 12.3 hscore +0.5221, 11/21, 0.0012; logme +0.4507, 10/21, 0.0017;",
    "| P (probe) | +0.3265 |",
    "| B (last block) | +0.5561 |",
    "| LP-FT | +0.6327 |",
    "| F (seeds 42, 1, 2) | +0.5153 |",
    "| P (probe) | hscore | +0.4014 | +0.8027 | +0.4014 | 9/21 | 0.0026 |",
    "| P (probe) | logme | +0.4575 | +0.7313 | +0.2738 | 9/21 | 0.0023 |",
    "| B (last block) | hscore | +0.4881 | +0.8027 | +0.3146 | 8/21 | 0.0013 |",
    "| B (last block) | logme | +0.4388 | +0.7313 | +0.2925 | 7/21 | 0.0018 |",
    "| LP-FT | hscore | +0.5782 | +0.8027 | +0.2245 | 11/21 | 0.0014 |",
    "| LP-FT | logme | +0.4864 | +0.7313 | +0.2449 | 10/21 | 0.0018 |",
    "| F (seeds 42, 1, 2) | hscore | +0.4966 | +0.8027 | +0.3061 | 8/21 | 0.0013 |",
    "| F (seeds 42, 1, 2) | logme | +0.4388 | +0.7313 | +0.2925 | 7/21 | 0.0017 |",
    "| B minus P | shift | negative | +0.2296 [-0.0714, +0.5561]; +0.1071 to +0.3155 | 0 |",
    "| B minus P | gap_hscore | positive | -0.0867 [-0.3639, +0.1888]; -0.1964 to +0.0159 | 0 |",
    "| B minus P | gap_logme | positive | +0.0187 [-0.3095, +0.3367]; -0.0734 to +0.1488 | 0 |",
    "| F minus B | shift | negative | -0.0408 [-0.1429, +0.0765]; -0.0893 to -0.0119 | 0 |",
    "| F minus B | gap_hscore | positive | -0.0085 [-0.1190, +0.0799]; -0.0298 to +0.0397 | 0 |",
    "| F minus B | gap_logme | positive | +0.0000 [-0.0969, +0.0782]; -0.0198 to +0.0417 | 0 |",
    "| F minus LP-FT | shift | negative | -0.1173 [-0.2194, -0.0204]; -0.1488 to -0.0833 | 0 |",
    "| LP-FT minus P | shift | negative | +0.3061 [-0.0051, +0.6071]; +0.2202 to +0.4048 | 0 |",
    "- shift: Not supported (",
    "- gap_hscore: Not supported (",
    "- gap_logme: Not supported (",
    "within 1e-12 of zero (floating-point residue of an exact zero)",
    "| P (probe) | 0.7378 |",
    "| B (last block) | 0.7569 |",
    "| LP-FT | 0.7567 |",
    "| F (seeds 42, 1, 2) | 0.7591 |",
    "4/7 (assist2017, ednet, algebra2005, bridge2006) |",
    "| 0/7 |",
    "1/7 (assist2009) |",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): C5, measure the frozen-to-fine-tuned gap "
    "as adaptation deepens (linear probe, LoRA or last-block tuning, full fine-tuning, LP-FT), on "
    "knowledge tracing and a small vision subset. This section is the knowledge-tracing part; the "
    "vision subset is a later section. Design: docs/paperB_c5_adaptation_regimes_design.md (commit "
    "318cda0, 2026-12-14), committed before any C5 code or run, fixed the hypothesis (the shift "
    "grows with depth: probe < last block < full fine-tuning), the regimes (P: the tensors loaded "
    "from the source are frozen and the tensors the loader does not transfer train; B: P plus the "
    "last of the 6 encoder layers; F: the recorded Track B gold; LP-FT: P for 5 epochs, then the "
    "full recipe), the gold recipe, outcomes 1 to 4 and the reading rule (B minus P and F minus B; "
    "LP-FT reported against P and F without a rule). Fixed in the analysis script before the "
    "analysis was first run (after the C5 training runs ended; only the pilot AUCs of assist2017 "
    "had been seen), as its reading of the design: the predicted direction is negative for the shift "
    "difference and positive for the gap differences; a point estimate of exactly zero counts as "
    "not in the predicted direction (the design has no branch for it); LP-FT against P is "
    "reported as LP-FT minus P, next to the design's F minus LP-FT. Evidence class: "
    "pre-specified. Runs: "
    "scripts/c5_adapt.py at commit c5d4a08 (md5 eb8961d14c2b84683261fce3f80e1622, checked here from "
    "git); the file pinned below is the later version of commit 76ae079, which only adds an abort "
    "when the encoder lacks a shared tensor; the cluster clone stayed at c5d4a08 until all 441 runs "
    "ended. A pilot of 21 runs (assist2017, seed 42, the 7 sources x 3 regimes) passed the gate of "
    "tools/c5_pilot_gate.py (job 12716166); the pilot runs count as main runs, as the design "
    "fixes when nothing changes (the clone stayed at c5d4a08); the other 420 runs came from slurm/generators/gen_c5_kt_jobs_v2.sh; all 441 jobs "
    "COMPLETED. Analysis: analysis/paperB_c5_regimes.py, tested on synthetic fixtures, then run "
    "once on the cluster at commit 2e7ef5c (md5 68e0098133071de35fc861bd2b547280, job 12748744). "
    "That run labelled gap_logme Partly supported: its F minus B point estimate was a "
    "floating-point residue just above zero of a difference that is exactly zero, while the "
    "script's rule text already counted an exact zero as not in the predicted direction. The "
    "comparison was then fixed to count a value within 1e-12 of zero as zero (commit 382fc96, "
    "post hoc: made after the first run's verdicts were seen) and the analysis rerun (job 12748851): every number and every "
    "other verdict is unchanged, the gap_logme verdict becomes Not supported. The report below is "
    "the rerun's. Definitions in analysis/paperB_c5_regimes.py: the gold of a regime is the mean "
    "test AUC over seeds 42, 1, 2 per target and source, and F is that mean over the recorded runs "
    "of executions.tsv (full_gold(), line 136); shift = Spearman correlation between the 12.10 R0 "
    "frozen reference and a regime's gold, per target (outcomes(), line 194); gap = rho_frozen as "
    "14.2 minus the target's mean rho_tuned (line 202); paired differences, intervals and the "
    "leave-one-target-out range per summarize(), line 179; the reading rule per verdict(), line 185.")
READ = (
    "_Read: by the design's reading rule (B minus P and F minus B, F at seeds 42, 1, 2), none of "
    "the three quantities is supported: shift, gap_hscore and gap_logme are each Not supported. "
    "The predicted order does not appear: the probe gold is the furthest from the frozen "
    "reference (mean shift correlation +0.3265, against +0.5561 for the last block, +0.5153 for F "
    "and +0.6327 for LP-FT), so B minus P is +0.2296 [-0.0714, +0.5561], opposite to the "
    "prediction (its interval includes zero), and F minus B is -0.0408 [-0.1429, +0.0765], in the "
    "predicted direction but inconclusive. For H-score both differences are opposite to the "
    "prediction and inconclusive (B minus P -0.0867 [-0.3639, +0.1888], F minus B -0.0085 "
    "[-0.1190, +0.0799]). For LogME, B minus P is +0.0187 [-0.3095, +0.3367] (predicted "
    "direction, inconclusive) and F minus B is +0.0000: B and F have the same mean rho_tuned "
    "(+0.4388) and gap (+0.2925), although their per-target values differ (checked here: the "
    "per-target gaps of B and F differ on at least one target and sum to the same rational value "
    "over the 7 targets). The design defines Partly supported by both point estimates in the "
    "predicted direction and Not supported by either in the opposite direction, and does not say "
    "how an exact zero counts; the script's rule counts a zero, or a value within 1e-12 of zero, "
    "as not in the predicted direction, so LogME is Not supported. Counting the zero the other "
    "way would make LogME Partly supported; in neither case is any quantity Supported. The mean "
    "gap over targets is positive in every regime for both estimators (point estimates, no "
    "interval; H-score +0.4014 probe, +0.3146 last block, +0.2245 LP-FT, +0.3061 F; LogME +0.2738, "
    "+0.2925, +0.2449, +0.2925; checked here on the summary file); per target it is positive under "
    "the probe on 5 of 7 targets for H-score and 4 of 7 for LogME (checked here on the targets "
    "file, a value within 1e-12 of zero counted as not positive), so on average the gap is "
    "already present under the probe. LP-FT (reported without a rule, as the design fixes): F minus LP-FT "
    "shift is -0.1173 [-0.2194, -0.0204], the only interval in Outcome 3 that excludes zero (F's "
    "gold is further from the frozen reference than LP-FT's); LP-FT minus P shift is +0.3061 "
    "[-0.0051, +0.6071]. Descriptive (Outcome 4): mean test AUC is lowest for the probe (0.7378), "
    "then LP-FT (0.7567), the last block (0.7569) and F (0.7591); the probe's best source differs "
    "from F's on 4/7 targets, the last block's on 0/7 and LP-FT's on 1/7. Limits: each interval "
    "rests on 7 targets; F comes from the recorded 12.3 runs and the other regimes from the C5 "
    "runs, so differences involving F mix two campaigns (as the design fixes); F uses seeds 42, 1, 2 of the recorded six-seed gold (12.3, shown next to "
    "it, does not enter the rule); the probe trains the tensors the loader does not transfer "
    "(skill table and heads), so it is not the logistic readout of the frozen reference (12.10 "
    "R0); the reproduction line prints the 14.2 intervals as 14.2 recorded them (upper end "
    "+0.4388), which 15.9 later corrected; the reading is a direction rule over 7 targets, not a "
    "significance claim._")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
HEADING = re.compile(r"^(#+) ")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")


def git_md5(commit: str, path: str, want: str) -> None:
    r = subprocess.run(["git", "show", f"{commit}:{path}"], capture_output=True, check=False)
    if r.returncode != 0:
        sys.exit(f"ABORT: git show {commit}:{path} failed; nothing written")
    if md5b(r.stdout) != want:
        sys.exit(f"ABORT: {commit}:{path} md5 {md5b(r.stdout)}, expected {want}; nothing written")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def lower(ln: str) -> str:
    m = HEADING.match(ln)
    if not m:
        return ln
    if len(m.group(1)) != 2:
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def rows(p: Path) -> list[dict]:
    with p.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def check_data(d: Path) -> None:
    gaps = [r for r in rows(d / SUMMARY) if r["section"] == "outcome2"
            and r["quantity"].endswith("_gap")]
    if len(gaps) != 10 or not all(float(r["value"]) > 0 for r in gaps):
        sys.exit("ABORT: the summary does not show 10 positive outcome2 gaps; nothing written")
    t = {(r["regime"], r["target"]): Fraction(r["logme_gap"]).limit_denominator(10000)
         for r in rows(d / TARGETS_TSV) if r["regime"] in ("block", "full3")}
    pos = {e: sum(float(r[f"{e}_gap"]) > 1e-12 for r in rows(d / TARGETS_TSV)
                  if r["regime"] == "probe") for e in ("hscore", "logme")}
    if pos != {"hscore": 5, "logme": 4}:
        sys.exit(f"ABORT: probe per-target positive gaps {pos}, expected 5 and 4; nothing written")
    targets = sorted({k[1] for k in t})
    if len(targets) != 7 or len(t) != 14:
        sys.exit("ABORT: the targets file lacks the block and full3 rows; nothing written")
    same_sum = sum(t["block", x] for x in targets) == sum(t["full3", x] for x in targets)
    differ = any(t["block", x] != t["full3", x] for x in targets)
    if not (same_sum and differ):
        sys.exit("ABORT: the block and full3 LogME gaps do not differ per target with an equal "
                 "sum; nothing written")


def build(d: Path) -> str:
    text = (d / REPORT).read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    check_data(d)
    lines = text.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit(f"ABORT: {REPORT} does not start with its title; nothing written")
    files = [f"{p} {m}" for p, m in CODE.items()] + [f"{OUTDIR}/{n} {m}" for n, m in OUTS.items()]
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    L += [""] + wrap("Report as written by analysis/paperB_c5_regimes.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + [lower(ln) for ln in lines[2:]]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def check_inputs(d: Path) -> None:
    for p, m in CODE.items():
        pinned(p, m)
    for n, m in OUTS.items():
        pinned(d / n, m)
    git_md5(*RUN_VERSION)
    git_md5(*FIRST_ANALYSIS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default=OUTDIR,
                    help="folder holding the outputs of job 12748851")
    d = Path(ap.parse_args().reports)
    src = TARGET.read_text(encoding="utf-8")
    check_inputs(d)
    if HEAD in src:
        print("skip (already applied): 14.16")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.15; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.15; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build(d).rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.16")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
