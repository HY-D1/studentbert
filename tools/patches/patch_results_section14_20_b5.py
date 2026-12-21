from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "44f3d308cf1489c5a500dc6ac0a5950d"
CODE = {
    Path("docs/paperB_stats_design.md"): "276931c150d5bd18d560a5a5dbaa6cc9",
    Path("docs/paperB_stats_amendment_b5.md"): "2922c7778dbafd46abbd4652ceafbd1b",
    Path("docs/paperB_stats_amendment_b5_note1.md"): "f2196a5ffe8567f0e35cc47b2ca8e961",
    Path("analysis/paperB_stats_new.py"): "996127d97961d2065f16060c79bf3772",
    Path("analysis/intervals.py"): "967f98569941d0c66223244dd6698543",
    Path("tests/test_paperB_stats_new.py"): "52dc5f2c72f1723345ccdcd5717fa14e",
}
REPORT = "paperB_stats_new_report.md"
TABLE = "paperB_stats_new.tsv"
OUTS = {REPORT: "2cf6a2582c28a5d96961d2a1c9fa22c2", TABLE: "2ebb7bacdd07229c636c7a7109f07b9c"}
ANALYSIS_LOG = ("b5stats_12759397.log", "7659816b8cfb1cf61241b2a4d7c5a868")
HEAD = "### 14.20 D1 and D2. Practical significance and intervals on the C4 tuned gold, C5 (KT) and C6"
LAST = "### 14.19 E1. NLEEP and PARC sanity check, Part B: published values on the C6 standard zoo"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# Paper B statistics D1 and D2 on the new results (C6, C4 tuned gold, C5 on KT)"
CHECKS = [
    "| C6 | standard | logme | cifar100 |  | resnet101 | resnet152 | 0.72 | 0.33 | 2.20 | 0.33 | "
    "2.20 | 3/3 |  |",
    "| C6 | standard | reference | cifar100 |  | densenet201 | resnet152 | 1.58 | 0.26 | 6.15 | "
    "0.37 | 4.23 | 3/3 |  |",
    "| C6 | hetero | hscore | bloodmnist |  | vit_base_patch16_224.dino | "
    "convnext_base.fb_in22k_ft_in1k | 0.19 | 0.12 | 1.63 | 0.04 | 4.36 | 3/3 |  |",
    "| C4 | tuned gold | logme | ednet | 42 | bridge2006 | ednet | 0.0075 | 0.0007 | 10.84 | "
    "0.0005 | 16.37 | 3/3 |  |",
    "| C5 | probe | logme | ednet | 42 | bridge2006 | algebra2005 | 0.0003 | 0.0011 | 0.24 | "
    "0.0021 | 0.13 | 2/3 | tied |",
    "| C5 | block | logme | ednet | 42 | bridge2006 | ednet | 0.0103 | 0.0006 | 15.93 | 0.0013 | "
    "8.21 | 3/3 |  |",
    "| C5 | lpft | logme | ednet | 42 | bridge2006 | ednet | 0.0088 | 0.0005 | 18.04 | 0.0006 | "
    "13.55 | 3/3 |  |",
    "| C5 | full3 | logme | ednet | 42 | bridge2006 | ednet | 0.0081 | 0.0010 | 7.99 | 0.0004 | "
    "21.43 | 3/3 |  |",
    "| C5 | probe | hscore | assist2009 | 1 | assist2009 | junyi | 0.0067 | 0.0010 | 6.62 | "
    "0.0017 | 4.01 | 3/3 |  |",
    "| C4 | tuned gold | hscore | 21 | 7 | 0 | 6 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | "
    "0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | 0.0009 (49) |",
    "| C4 | tuned gold | logme | 21 | 8 | 0 | 6 | 0.0012 [0.0004, 0.0021]; 0.0010 to 0.0014 | "
    "0.0012 [0.0004, 0.0021]; 0.0010 to 0.0014 | 0.0009 (49) |",
    "| C5 | probe | hscore | 21 | 12 | 3 | 5 | 0.0026 [0.0008, 0.0050]; 0.0019 to 0.0030 |",
    "| C5 | lpft | hscore | 21 | 10 | 4 | 7 | 0.0014 [0.0004, 0.0023]; 0.0011 to 0.0016 |",
    "| C5 | block | logme | 21 | 14 | 3 | 10 | 0.0018 [0.0010, 0.0026]; 0.0016 to 0.0021 |",
    "| C6 | hetero | hscore | 4 | 3 | 2 | 3 | 0.08 [0.02, 0.16]; 0.05 to 0.11 | 0.05 [0.00, "
    "0.15]; 0.00 to 0.06 | 0.15 (48) |",
    "| C6 | hetero | reference | 4 | 4 | 2 | 4 | 0.15 [0.11, 0.18]; 0.13 to 0.16 |",
    "| C6 | standard | hscore | 4 | 2 | 1 | 2 | 0.01 [0.00, 0.02]; 0.01 to 0.02 | 0.00 [0.00, "
    "0.00]; 0.00 to 0.00 | 0.15 (44) |",
    "| C6 | standard | logme | 4 | 3 | 1 | 2 | 0.19 [0.01, 0.55]; 0.02 to 0.26 |",
    "| C6 | standard | reference | 4 | 3 | 0 | 0 | 0.46 [0.03, 1.20]; 0.08 to 0.61 |",
    "- assist2017 hscore: no failure on 3 rankings (regret 0)",
    "| standard | hscore | gap | +0.0090 [-0.2684, +0.3272]; -0.1547 to +0.1271 | 4 | 0 |",
    "| standard | logme | gap | -0.0694 [-0.2023, +0.1011]; -0.1531 to -0.0107 | 4 | 0 |",
    "| hetero | hscore | rho_frozen | +0.8916 [+0.8566, +0.9266]; +0.8765 to +0.9044 | 4 | 0 |",
    "| hetero | hscore | gap | +0.3992 [+0.0490, +0.8317]; +0.1696 to +0.5206 | 4 | 0 |",
    "| hetero | logme | gap | +0.3782 [+0.0280, +0.8466]; +0.1358 to +0.5090 | 4 | 0 |",
    "| hetero | hscore | rho_tuned | +0.4924 [+0.0931, +0.8392]; +0.3721 to +0.7068 | 4 | 0 |",
    "| hetero | logme | rho_tuned | +0.5134 [+0.0887, +0.8846]; +0.3815 to +0.7406 | 4 | 0 |",
    "| hetero | reference | top1 | 0.0000 [0.0000, 0.0000]; 0.0000 to 0.0000 | 4 | 0 |",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): D1 (practical significance of each "
    "failure) and D2 (intervals for the headline numbers), applied here to the results recorded "
    "after 14.1 and 14.2: the C4 tuned gold (14.11), the C6 vision benchmark (14.14) and C5 on "
    "knowledge tracing (14.16). Design: docs/paperB_stats_design.md (the D1 to D5 design of 14.1 "
    "to 14.5) and docs/paperB_stats_amendment_b5.md (commit a2bd430, 2026-12-20), written after "
    "those three sections were recorded and committed before analysis/paperB_stats_new.py "
    "(commit a4527d3). D3 to D5 are not rerun (the amendment gives the reasons); C5 vision (14.18) "
    "and C7 are outside its scope. The first run (job 12758940) stopped at an input check before "
    "any number was computed: the C4 column tuned_rate is a 0/1 flag, not a rate as the amendment "
    "describes it. docs/paperB_stats_amendment_b5_note1.md and the corrected script (commit "
    "4f6ab8b) select the rows flagged 1 and change no definition; the corrected script was run on "
    "the Mac on md5-verified copies of the inputs before that commit, and the cluster job 12759397 "
    "wrote byte-identical outputs. Evidence class: a pre-specified procedure on results already "
    "recorded, so descriptive. Every recorded regret is reproduced from the inputs before any "
    "summary (C6 within 1e-9 accuracy points, C4 and C5 within 1e-12 AUC; the script stops "
    "otherwise). Definitions (analysis/paperB_stats_new.py): regret is against the mean gold over "
    "seeds 42, 1, 2 (kt_d1(), line 130; c6_d1(), line 88), so it is never negative; a failure is a "
    "ranking whose pick has regret above 0 (d1_summary(), line 216); its ratio is the regret over "
    "the pooled seed SD of the pick and the best, with the paired SD and the seeds on which the "
    "best beats the pick, and it is tied when the regret is at most the margin, 0.001 AUC on "
    "knowledge tracing and 0.1 accuracy points on vision (d1_row(), line 72). Per result, zoo or "
    "regime, and estimator: the failures, how many have a ratio below 1 and below 2, the mean "
    "regret over all rankings with a cluster bootstrap over targets (analysis/intervals.py "
    "cluster_ci) and the leave-one-target-out range, and the same with tied failures counted as "
    "0 (d1_summary(), line 210). Knowledge-tracing rankings are one per target and estimator seed "
    "(7 targets, seeds 42, 1, 2, 21 per estimator), so the bootstrap resamples 7 targets; C6 has "
    "one ranking per target on the mean gold (4 per zoo). D2 on C6 per c6_d2(), line 228: "
    "rho_tuned, top-1, regret, rho_frozen and gap (rho_frozen minus rho_tuned) per zoo, the "
    "reference being the frozen logistic selector of 14.14. Counts over the 114 knowledge-tracing "
    "failure rows of the D1 table (C4 and C5; checked by this patcher): 87 have a ratio of at least "
    "1 and 33 of at least 2, 65 a paired ratio of at least 1, and 19 are tied; a row repeats at "
    "each estimator seed with the same pick, so the rows are not independent.")
READ = (
    "_Read: descriptive. Knowledge tracing: the failures are small in AUC, and their ratios to the "
    "pooled seed SD range from 0.03 to 18.04 (counts above). Under the C4 tuned gold, H-score fails on 7 of 21 rankings and LogME on 8; 6 of each "
    "have a ratio below 2 and none below 1; mean regret 0.0009 [0.0002, 0.0018] (H-score) and "
    "0.0012 [0.0004, 0.0021] (LogME), against a median seed SD of 0.0009. In the four C5 regimes "
    "the estimators fail on 10 to 14 of 21 rankings, with mean regrets from 0.0013 to 0.0026; all "
    "10 knowledge-tracing intervals (C4 and C5) lie above 0 (checked here on the table), which, "
    "since regret cannot be negative, says only that almost every resample of targets contains a "
    "failure. The failure with the largest ratio is LogME's pick of bridge2006 for ednet at seed 42: ratio 10.84 under "
    "the C4 tuned gold, 15.93 (last block), 18.04 (LP-FT) and 7.99 (full fine-tuning), best ahead "
    "3/3 each, while under the probe the same pick is tied (regret 0.0003). H-score on assist2009 "
    "under the probe has ratio 6.62 at each of the 3 seeds. D3 context: under the C4 tuned gold "
    "neither estimator fails on assist2017 (3 of 3 rankings at regret 0), and both fail on "
    "algebra2006 at every seed (regret 0.0019, ratio 1.27, best ahead 3/3). Vision (C6, 4 targets "
    "per zoo, median seed SD 0.15 points): on the standard zoo both H-score failures are within the "
    "0.1-point margin (mean regret 0.01 [0.00, 0.02], 0.00 with ties as 0); LogME fails on 3, one "
    "beyond the margin (cifar100, resnet101 for resnet152, 0.72 points, ratio 2.20, best ahead "
    "3/3), mean regret 0.19 [0.01, 0.55]; the frozen reference selector fails on 3 with mean "
    "regret 0.46 [0.03, 1.20], its largest 1.58 points on cifar100 (ratio 6.15). On the "
    "heterogeneous zoo, H-score and LogME have identical D1 rows: 3 of 4 targets fail, mean regret "
    "0.08 [0.02, 0.16] (0.05 [0.00, 0.15] with ties as 0), and the one failure beyond the margin "
    "is bloodmnist (0.19 points, ratio 1.63, paired ratio 4.36, best ahead 3/3); the reference "
    "fails on 4 of 4, mean regret 0.15 [0.11, 0.18]. D2: on the standard zoo the gap is +0.0090 "
    "[-0.2684, +0.3272] for H-score and -0.0694 [-0.2023, +0.1011] for LogME, both inconclusive. "
    "On the heterogeneous zoo it is +0.3992 [+0.0490, +0.8317] and +0.3782 [+0.0280, +0.8466], "
    "both above 0 with leave-one-target-out ranges that stay above 0 (+0.1696 to +0.5206 and "
    "+0.1358 to +0.5090): rho_frozen +0.8916 for both against rho_tuned +0.4924 and +0.5134; the "
    "reference picks the best model on 0 of 4 targets there. With 4 targets there are 35 distinct "
    "resamples, so the vision intervals are coarse. Limits: 3 seeds, so the best can be ahead on "
    "at most 3; knowledge-tracing rankings at different estimator seeds share their targets, and "
    "the bootstrap resamples targets for that reason; C4, C5 and C6 are separate campaigns and are "
    "not pooled; D3 to D5, C5 vision and C7 are not covered._")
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


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def lower(ln: str) -> str:
    m = HEADING.match(ln)
    if not m:
        return ln
    if len(m.group(1)) not in (2, 3):
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def check_data(d: Path) -> None:
    with (d / TABLE).open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    kt = [r for r in rows if r["task"] == "D1" and r["result"] in ("C4", "C5")
          and r["quantity"] == "mean_regret"]
    if len(kt) != 10 or any(float(r["lo"]) <= 0 for r in kt):
        sys.exit("ABORT: not all 10 knowledge-tracing intervals lie above 0; nothing written")
    gaps = [r for r in rows if r["task"] == "D2" and r["unit"] == "hetero"
            and r["quantity"] == "gap"]
    if len(gaps) != 2 or any(float(r["lo"]) <= 0 or float(r["loo_lo"]) <= 0 for r in gaps):
        sys.exit("ABORT: the heterogeneous-zoo gaps are not above 0; nothing written")
    text = (d / REPORT).read_text().split("\n")
    d1 = [[c.strip() for c in ln.split("|")[1:-1]] for ln in text
          if ln.count("|") == 15 and ln.startswith(("| C4 |", "| C5 |"))]
    counts = (len(d1), sum(float(r[9]) >= 1 for r in d1), sum(float(r[9]) >= 2 for r in d1),
              sum(float(r[11]) >= 1 for r in d1), sum(r[13] == "tied" for r in d1),
              min(float(r[9]) for r in d1), max(float(r[9]) for r in d1))
    if counts != (114, 87, 33, 65, 19, 0.03, 18.04):
        sys.exit(f"ABORT: knowledge-tracing D1 counts {counts} differ from the text; "
                 "nothing written")
    het = {e: [ln.split("|")[4:] for ln in text
               if ln.startswith(f"| C6 | hetero | {e} |") and ln.count("|") == 15]
           for e in ("hscore", "logme")}
    if len(het["hscore"]) != 3 or het["hscore"] != het["logme"]:
        sys.exit("ABORT: the heterogeneous-zoo D1 rows of H-score and LogME differ; "
                 "nothing written")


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
    files = ([f"{p} {m}" for p, m in CODE.items()]
             + [f"benchmark_final/{n} {m}" for n, m in OUTS.items()] + [" ".join(ANALYSIS_LOG)])
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(files) + "; inputs with their md5s in the "
                     "report's header.")
    L += [""] + wrap("Report as written by analysis/paperB_stats_new.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + [lower(ln) for ln in lines[2:]]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final",
                    help="folder holding the outputs of job 12759397")
    ap.add_argument("--analysis-log", default=ANALYSIS_LOG[0])
    a = ap.parse_args()
    d = Path(a.reports)
    for p, m in CODE.items():
        pinned(p, m)
    for n, m in OUTS.items():
        pinned(d / n, m)
    pinned(Path(a.analysis_log), ANALYSIS_LOG[1])
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.20")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.19; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.19; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build(d).rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.20")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
