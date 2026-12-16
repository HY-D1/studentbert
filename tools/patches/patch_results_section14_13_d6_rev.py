from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "61801372e58367ac74870cb17ea08c05"
BF = Path("benchmark_final")
FG = Path("/projects/algl/dai.hany/frozen_gold")
D6 = Path("/projects/algl/dai.hany/d6_readout")
REPORT = BF / "paperB_d6_readout_report.md"
PINNED = {
    Path("docs/paperB_d6_readout_design.md"): "aebc2b98912cb4abf7509712bae62dc4",
    Path("docs/paperB_d6_readout_amendment1.md"): "728b70aa7c22b00cc25c3905c3b247ff",
    Path("scripts/d6_readout_kt.py"): "48baee5469db96196138f76618b6e1e1",
    Path("analysis/paperB_d6_readout.py"): "fc40995baa056d3a88c04c90acde3dcd",
    Path("tests/test_d6_readout_kt.py"): "403a12cc43920d654027d0877b112d92",
    Path("tests/test_paperB_d6_readout.py"): "ccb587e66044412687bef49b0cedcf97",
    BF / "executions.tsv": "92a3e5250b50727f911fe6f09d4b225b",
    FG / "frozen_gold_kt_algebra2005.jsonl": "d2b9dff9d51114b5232304cafddab7c6",
    FG / "frozen_gold_kt_algebra2006.jsonl": "c11120a2e80b69d6e030e4e5ceefd2e9",
    FG / "frozen_gold_kt_assist2009.jsonl": "27fb1091d9a0994b938fbb1e148c9ae6",
    FG / "frozen_gold_kt_assist2017.jsonl": "5c1d61f903a88adb7bd35aff2e997246",
    FG / "frozen_gold_kt_bridge2006.jsonl": "01b7cd3d047132267f764a4a61a788da",
    FG / "frozen_gold_kt_ednet.jsonl": "8e45b3dd341e4ea416532968d8fd01d5",
    FG / "frozen_gold_kt_junyi.jsonl": "90b0fcd329daad8938041bc272c10fc3",
    Path("tg1_layerdiag7_kt_algebra2005.jsonl"): "ecbbf30f57b56f161db30f9c821d8a8f",
    Path("tg1_layerdiag7_kt_algebra2006.jsonl"): "d8cfac6ef74cdf7d0490dff70d263e94",
    Path("tg1_layerdiag7_kt_assist2009.jsonl"): "0a61fd7bc75c508e7dceb64ba404457c",
    Path("tg1_layerdiag7_kt_assist2017.jsonl"): "3c9c8916de6c7d903b4d4cec7cb5b668",
    Path("tg1_layerdiag7_kt_bridge2006.jsonl"): "8cc27fea6b99bced665e313fc9515a16",
    Path("tg1_layerdiag7_kt_ednet.jsonl"): "20320c12174d9dc7e90f707665518caf",
    Path("tg1_layerdiag7_kt_junyi.jsonl"): "29bb71a86174307385c52fbf50bbcefd",
    D6 / "d6_readout_kt_algebra2005.jsonl": "6a2bdca8cfd4748d1fa05c769782bf9b",
    D6 / "d6_readout_kt_algebra2006.jsonl": "cc78ed88b9fa3f02739e641ced22a3dc",
    D6 / "d6_readout_kt_assist2009.jsonl": "b3bf40f964492927f31886cb088988e0",
    D6 / "d6_readout_kt_assist2017.jsonl": "b84ef60f922217e954857f3e46553702",
    D6 / "d6_readout_kt_bridge2006.jsonl": "e9e5ff377fc7c5d6252edc110036eec9",
    D6 / "d6_readout_kt_ednet.jsonl": "304ac74dba50dc5322ea920e7edab9df",
    D6 / "d6_readout_kt_junyi.jsonl": "6d2ecda488a486496fdfb55e6eee334c",
    REPORT: "41ad715479ebb1a0c4150d8f48960bcf",
    BF / "paperB_d6_readout_rankings.tsv": "687c7ef05eec2736519dff12479ee79f",
    BF / "paperB_d6_readout_summary.tsv": "a9bf678400a49f25a9d71c603e9ffae7",
}
HEAD = "### 14.13 D6 and E2. Tuned logistic and MLP frozen readouts on knowledge tracing"
LAST = "### 14.12 C3. Layer-mean features for H-score and LogME"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# D6 and E2: tuned logistic and MLP frozen readouts on knowledge tracing"
CHECKS = [
    "R0 against 12.10: largest test AUC difference 8.76e-06 (tolerance 5e-05), 46 of 147 records "
    "above 1e-06; largest relative H-score difference 6.53e-08 (tolerance 0.0001), 0 of 147 "
    "records above 1e-06.",
    "Reproduced: 12.3 estimator rho, top-1 and regret; 14.9 per seed reference +0.5289 15/21 "
    "0.0011; 14.9 seed mean reference +0.5510 5/7 0.0007; 14.2 hscore rho_frozen +0.8027 gap "
    "+0.2806; 14.2 logme rho_frozen +0.7313 gap +0.2806.",
    "| R1 tuned logistic | 0.6832 [0.6504, 0.7270]; 0.6634 to 0.6923 | +0.0008 [+0.0005, +0.0010]; "
    "+0.0007 to +0.0009 | +0.9541 |",
    "| R2 MLP | 0.6918 [0.6545, 0.7443]; 0.6676 to 0.7017 | +0.0093 [+0.0033, +0.0185]; +0.0051 to "
    "+0.0110 | +0.7449 |",
    "R1 penalties chosen (of 147): 0.001 x25, 0.01 x95, 0.1 x23, 1e-05 x1, 1e-06 x3.",
    "| assist2009 | +1.0000 | +0.4286 |",
    "| R1 tuned logistic, per seed | 21 | +0.4966 [+0.2959, +0.6854]; +0.4464 to +0.5714 | 15/21 | "
    "15/21 | 0.0010 [0.0002, 0.0020]; 0.0006 to 0.0012 |",
    "| R2 MLP, per seed | 21 | +0.5765 [+0.3554, +0.7687]; +0.5278 to +0.6548 | 12/21 | 15/21 | "
    "0.0014 [0.0006, 0.0024]; 0.0011 to 0.0016 |",
    "| R2 MLP, seed mean | 7 | +0.6071 [+0.3316, +0.8265]; +0.5536 to +0.7202 | 4/7 | 6/7 | 0.0004 "
    "[0.0001, 0.0009]; 0.0002 to 0.0004 |",
    "| assist2017 | assist2017, assist2017, assist2017 | assist2017, ednet, assist2017 | assist2017, "
    "ednet, ednet |",
    "| R1 tuned logistic | hscore | +0.5221 | +0.7636 [+0.6344, +0.8588]; +0.7321 to +0.8214 | "
    "+0.2415 [+0.1037, +0.4133]; +0.1687 to +0.2778 |",
    "| R1 tuned logistic | logme | +0.4507 | +0.7024 [+0.5391, +0.8299]; +0.6667 to +0.7738 | "
    "+0.2517 [+0.0901, +0.4167]; +0.1806 to +0.3075 |",
    "| R2 MLP | hscore | +0.5221 | +0.6327 [+0.4541, +0.8061]; +0.5794 to +0.6885 | +0.1105 "
    "[-0.0187, +0.2296]; +0.0694 to +0.1587 |",
    "| R2 MLP | logme | +0.4507 | +0.6122 [+0.3929, +0.8146]; +0.5556 to +0.6845 | +0.1616 "
    "[-0.0289, +0.3435]; +0.0972 to +0.2222 |",
    "| R2 MLP | hscore | total | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.19 [0.06, 0.34]; "
    "0.13 to 0.22 |",
    "| R2 MLP | logme | total | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.25 [0.12, 0.40]; "
    "0.21 to 0.30 |",
    "| R1 tuned logistic | hscore | shift | 0.0010 [0.0002, 0.0020]; 0.0006 to 0.0012 | 0.15 [0.04, "
    "0.32]; 0.09 to 0.18 |",
    "| R2 MLP | hscore | shift | 0.0014 [0.0006, 0.0024]; 0.0011 to 0.0016 | 0.21 [0.08, 0.40]; "
    "0.16 to 0.28 |",
    "| R2 MLP | hscore | est | -0.0002 [-0.0013, +0.0008]; -0.0005 to +0.0003 | -0.02 [-0.23, "
    "+0.09]; -0.10 to +0.05 |",
    "| KT | R2 MLP, seed mean | +0.6071 | 4/7 | 0.0004 AUC |",
    "| NLP | published frozen result (14.2, 14.9; not recomputed) | +0.5036 | 4/10 | 1.85 points |",
    "- R1 tuned logistic: fails robust failure.",
    "- R2 MLP: fails gap, robust failure.",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): D6, tune the regularization of the "
    "frozen readout and report both logistic and MLP versions, so the reference selector is not a "
    "weak probe; E2, the two domains measure frozen performance differently (knowledge tracing: "
    "a logistic readout, 12.10; NLP: the published results of Bassignana et al. (2022), from an MLP "
    "head), so report the MLP version on knowledge tracing next to the NLP reference. Design: "
    "docs/paperB_d6_readout_design.md (commit 318cda0, 2026-12-14) fixed the readouts, the tuning, "
    "the reproductions, the five outcomes and the reading rule and was committed before the D6 code "
    "(commit 69f8e2e). The "
    "readout script, the analysis and their tests (2026-12-14) were tested only on "
    "synthetic fixtures before the cluster jobs: 7 readout jobs, one per target (12664937 to "
    "12664943, 21 records each, 147 in all). The first analysis job (12666864, code at b432840) "
    "stopped at the design's R0 reproduction check (test AUC within 1e-6 of 12.10; largest "
    "difference 8.76e-06) before any outcome was computed (the amendment says the H-score difference "
    "was never computed; that code computed it in the same loop but did not print it). Amendment 1 "
    "(docs/paperB_d6_readout_amendment1.md, commit 618fe08, 2026-12-16) set that tolerance to 5e-5 "
    "and the H-score one to relative 1e-4, kept the 14.9 and 14.2 reproductions at the printed "
    "precision, and made "
    "the report print how many records exceed the old 1e-6 limit; the analysis change followed "
    "(commit 1b6e051), then one job ran the analysis tests (6 passed) and the analysis (12667552). "
    "Evidence class: pre-specified, with one amendment to a reproduction tolerance written after "
    "the first run stopped and before any outcome was computed; the readout job logs, which "
    "existed then, print the R0, R1 and R2 test AUC of each record (scripts/d6_readout_kt.py, line "
    "261). Readouts (scripts/d6_readout_kt.py): R0 recomputes the recorded frozen_linear at L2 1e-4 "
    "(12.10); R1 chooses the penalty per (target, candidate, "
    "seed) from the grid on line 20 by validation AUC on 20% of the train learners (choose_lam(), "
    "line 63), then refits on all train positions; R2 is a two-hidden-layer MLP of width 256 "
    "(train_mlp(), line 77) whose weight decay (line 21) and epoch count are chosen the same way "
    "(choose_mlp(), line 69), then refit (fit_readouts(), line 112). In "
    "analysis/paperB_d6_readout.py: a reference ranking ranks the 7 candidates by a readout's "
    "frozen test AUC and is judged against the fine-tuned gold with the 0.001 AUC tie margin "
    "(ref_rec(), line 172); rho_frozen is the mean over estimator seeds of the Spearman "
    "correlation with the readout's seed-mean frozen test AUC, and the gap is rho_frozen minus "
    "rho_tuned (side(), lines 197 to 209); in F1 the shift part is the reference's regret on the "
    "same ranking and the estimation part is the total minus the shift (f1(), lines 212 to 219); "
    "the reading rule is reading() (lines 234 to 243): gap, both estimators' gap intervals above "
    "zero; shift share, the normalized shift at least half of the normalized total for both "
    "estimators; robust failure, the reference misses the fine-tuned winner on ASSISTments 2017 "
    "for all 3 seeds, as R0 does. Gold, rankings, estimator scores and margins are those of 12.3, "
    "14.2 and 14.9; the ASSISTments 2017 winner of the robust-failure check is that of the recorded "
    "gold, and 14.11 records that under the tuned-rate gold it becomes assist2017 (not a failure "
    "there).")
READ = (
    "_Read: by the design's reading rule, neither stronger readout passes all three checks, so the "
    "report does not state that the reference-dependent results are independent of the "
    "weak-probe choice. R1, the tuned logistic readout, passes the gap check (H-score +0.2415 "
    "[+0.1037, +0.4133], LogME +0.2517 [+0.0901, +0.4167]) and the shift-share check, and fails "
    "the robust-failure check on 1 of 3 seeds: on ASSISTments 2017 its seed-1 pick is ednet, which "
    "the rankings file marks as the fine-tuned winner, while R0 picks assist2017 for all 3 seeds; "
    "R1's seed-mean pick is still assist2017. R2, the MLP "
    "readout, fails the gap check, with both intervals including zero (H-score +0.1105 [-0.0187, "
    "+0.2296], LogME +0.1616 [-0.0289, +0.3435], inconclusive; the leave-one-target-out ranges "
    "stay above zero, +0.0694 to +0.1587 and +0.0972 to +0.2222), fails the robust-failure check "
    "(seeds 1 and 2 pick ednet, and so does its seed mean) and passes the shift-share check. On F1 "
    "the shift part stays at least half of the total under both readouts (point values, as the "
    "rule compares them; normalized shift 0.15 for R1 and 0.21 for R2, "
    "against totals of 0.19 for H-score and 0.25 for LogME, which do not depend on the readout); "
    "under R2 the H-score estimation part is -0.0002 [-0.0013, +0.0008], inconclusive. The "
    "readouts differ in strength: R1 adds +0.0008 [+0.0005, +0.0010] mean frozen test AUC over R0 "
    "and keeps nearly the same order (Spearman with R0 +0.9541 on average; penalty 0.01 chosen for "
    "95 of 147 records), while R2 adds +0.0093 [+0.0033, +0.0185] and reorders more (+0.7449 on "
    "average, +0.4286 on assist2009). As a selector, R1 has per-seed rho +0.4966 and top-1 15/21, "
    "and R2 +0.5765, top-1 12/21 (tied 15/21) and regret 0.0014, against R0's +0.5289, 15/21 and "
    "0.0011; these differences from R0 are point values, not tested. E2: with the MLP readout the "
    "knowledge-tracing seed-mean reference has rho +0.6071, top-1 4/7 and regret 0.0004 AUC, next "
    "to the NLP reference of +0.5036, 4/10 and 1.85 points (the published result, not "
    "recomputed); the two references are shown side by side and not compared (different "
    "candidates, targets, gold and regret units). Limits: the R0 records "
    "are recomputed features, not the 12.10 files (46 of 147 test AUCs differ from 12.10 by more "
    "than 1e-06, largest 8.76e-06), and the 14.9 and 14.2 reproductions hold at the printed "
    "precision; the robust-failure check uses the recorded gold, whose ASSISTments 2017 winner "
    "depends on the fine-tuning learning rate (see the task paragraph); R2 chose the largest "
    "weight decay, 0.001, for 78 of 147 records, so its best setting may lie beyond the grid; R2 "
    "matches "
    "the NLP head only in depth (its width, optimizer and schedule are fixed in the design), and "
    "it was trained on knowledge-tracing features; each readout is tuned per candidate on part of "
    "the train learners; the intervals rest on 7 targets; the Algebra 2006 picks carry no rule (a "
    "near tie)._")
NUM = re.compile(r"\d+(?:\.\d+)?")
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
    if len(m.group(1)) != 2:
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def build() -> str:
    for p, m in PINNED.items():
        pinned(p, m)
    text = REPORT.read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    lines = text.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit(f"ABORT: {REPORT} does not start with its title; nothing written")
    body = [lower(ln) for ln in lines[2:]]
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p.name} {m}" for p, m in PINNED.items())
                     + ".")
    L += [""] + wrap("Report as written by analysis/paperB_d6_readout.py, its title replaced "
                     "by this heading and its headings lowered two levels:")
    L += [""] + body + [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.13")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.12; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.12; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build().rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.13")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
