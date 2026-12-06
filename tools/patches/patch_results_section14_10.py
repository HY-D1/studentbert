from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "76a8064939e824b645f672118968502e"
BF = Path("benchmark_final")
T4 = Path("/projects/algl/dai.hany/task4")
REPORT = BF / "c2_racing_report.md"
PINNED = {
    Path("docs/paperB_c2_racing_design.md"): "77d97f3fd131f5fe672a4343d8f21731",
    Path("docs/paperB_c2_racing_amendment1.md"): "d715fde81afef3e926a3c0bf735d05f1",
    Path("analysis/paperB_c2_racing.py"): "996d64eb9904784b4bcb3e29c18a8199",
    Path("tests/test_paperB_c2_racing.py"): "f81ff1071df522a8926ae76c3362b300",
    Path("analysis/regret_compute.py"): "fd4288700ffd9af74fe92911371935ae",
    Path("analysis/selective_trust.py"): "561f9d471f9df4686c35bf6f5c7129a0",
    REPORT: "70daf50d13c55a9a2bc0bf048127cf75",
    BF / "c2_racing.tsv": "f6996334f162a3cd2e4b5ca046150ebc",
    BF / "c2_racing_figure.pdf": "452438f274210f6f553d8f4c8156f2e4",
    BF / "trajectories.tsv": "e93329cbc69ae8a3af843c544d43793b",
    BF / "reversal_pairs.tsv": "8f57558d142869b3e34a35ad18d095f7",
    Path("tg1_task2_kt_algebra2005.jsonl"): "268ff75c4c59a23b2fa4d9bcc85b60aa",
    Path("tg1_task2_kt_algebra2006.jsonl"): "d0f758940ee42bfdd8275e00ff12fe49",
    Path("tg1_task2_kt_assist2009.jsonl"): "5823dd2999f96921409b9cce5272d924",
    Path("tg1_task2_kt_assist2017.jsonl"): "f8a29e8c85e022e3306350ee159e31ff",
    Path("tg1_task2_kt_bridge2006.jsonl"): "38235d16b5d18d72d97bb9d8b9a9a0e0",
    Path("tg1_task2_kt_ednet.jsonl"): "59096f8a8941896c18ca60515ffdd9f2",
    Path("tg1_task2_kt_junyi.jsonl"): "bc1af53d5d042f25d57057952795dad0",
    BF / "nlp_head_pairs.tsv": "d023dd9346eb1020afa11d1dacbaf579",
    BF / "p2_head_pairs.tsv": "9123ad27c17496af7f5f51cdb1987bc1",
    BF / "p3_head_pairs.tsv": "9bad0afce43c426c8105473a6b8f918c",
    T4 / "task4_scores.jsonl": "9dfe5d930681ec04d79cb52c149bbc4e",
    T4 / "task4_scores_fresh.jsonl": "20c403eb43ade91bac987af41538299e",
    T4 / "task4_scores_p3.jsonl": "34ef47d06f1e7d155c585547a51f9220",
    BF / "regret_compute.tsv": "d77242c6243450571be358a5661c5ca6",
}
HEAD = "### 14.10 C2. The warning rule against racing at matched compute"
LAST = "### 14.9 A1/A2. Frozen reference selector on the estimators' rankings, with F1"
TITLE = "# C2: the warning rule against racing at matched compute"
CHECKS = [
    "| early leader | epoch 3 | 7.06 | 21/21 | 0.0006 [0.0000, 0.0016] | 18 | yes |",
    "| override rule | epoch 3 | 7.52 | 21/21 | 0.0006 [0.0001, 0.0016] | 17 |  |",
    "| successive halving (factor 3) | start 1 | 4.08 | 21/21 | 0.0008 [0.0000, 0.0018] | 15 | yes |",
    "| Hyperband (factor 3) | R 3 | 3.23 | 21/21 | 0.0030 [0.0016, 0.0044] | 8.9 |  |",
    "| Hyperband (factor 3) | R 5 | 5.59 | 21/21 | 0.0026 [0.0017, 0.0035] | 9.1 |  |",
    "| early leader | epoch 3 | 7.06 | 0.0006 | +0.0000 [+0.0000, +0.0001] |",
    "- Verdict, all racing: racing dominates: lower mean regret than the rule for early leader "
    "epoch 3 (inconclusive, interval spans zero).",
    "- Verdict, successive halving and Hyperband (A4 iii): the rule matches or beats racing (no "
    "comparator has lower mean regret).",
    ("| 3 | 12/21 | 0.0009 [0.0000, 0.0024] | 0.0017 [0.0004, 0.0027] | 0.0002 [0.0000, 0.0010] | "
     "+0.0015 [-0.0003, +0.0025] |"),
    "| override rule | epoch 3 | 16.96 | 90/90 | 1.61 [0.39, 3.09] | 45 |  |",
    "| early leader | epoch 3 | 15.20 | 90/90 | 0.97 [0.27, 2.03] | 48 | yes |",
    "| successive halving | rungs 1,2,3 | 9.45 | 90/90 | 1.26 [0.43, 2.69] | 41 | yes |",
    "| Hyperband (factor 3) | R 3 | 7.99 | 90/90 | 1.76 [0.78, 3.12] | 31.2 |  |",
    "| early leader | epoch 2 | 10.16 | 1.50 | +0.11 [-0.38, +0.63] |",
    "| early leader | epoch 3 | 15.20 | 0.97 | +0.64 [-0.04, +1.31] |",
    "| successive halving | rungs 1,2,3 | 9.45 | 1.26 | +0.35 [-0.11, +0.84] |",
    "- Verdict, successive halving and Hyperband (A4 iii): racing dominates: lower mean regret "
    "than the rule for successive halving rungs 1,2,3 (inconclusive, interval spans zero).",
    ("| 3 | 24/90 | 0.50 [0.00, 1.56] | 3.35 [1.79, 4.43] | 1.14 [0.36, 2.47] | "
     "+2.21 [+0.29, +3.78] |"),
    "Reproduction checks passed: every StudentBERT and NLP row of regret_compute.tsv (12.27) at "
    "full precision; studentbert successive halving start 1 minus static -0.0006 [-0.0011, "
    "-0.0001] (12.30, StudentBERT).",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B, C2; feedback of 2026-12-01, A4 iii): the "
    "rule already fine-tunes all candidates for 3 epochs, so compare it with racing (successive "
    "halving, Hyperband-style budgets, the early leader) simulated offline on the logged "
    "fine-tuning trajectories, plot regret against GPU-minutes, and say plainly if racing "
    "dominates; the warning rule stays a contribution only if it matches or beats successive "
    "halving at equal compute. Design: docs/paperB_c2_racing_design.md (commit 66236ad) fixed the "
    "methods, the matched-compute comparison, the verdict rule, the agreement diagnostic and the "
    "reproductions before any code for it existed; docs/paperB_c2_racing_amendment1.md (commit "
    "c51253b) dropped the NLP reproduction from 12.30, which is built on the 10-epoch reruns of "
    "12.28, before the script ran on real data. analysis/paperB_c2_racing.py and its tests (commit "
    "c51253b) were not run on real data before job 12454802, which ran the 8 tests (passed) and "
    "then the analysis. Evidence class: descriptive and retrospective (no new runs), with the "
    "verdict rule fixed before the Hyperband and paired-difference numbers existed; the static, "
    "early-leader, override, abstention and successive-halving rows, including the point values "
    "of the rule and the early leader at epoch 3, were known from 12.27 when the design was "
    "written. The three NLP early_ft folders are read but not pinned by md5, as in 12.27; the "
    "reproduction of every 12.27 NLP row is their content check.")
READ = (
    "_Read: at the rule's operating point (the override rule at epoch 3), on StudentBERT the rule "
    "(0.0006 at 7.52 GPU-minutes) has no higher mean regret than any successive-halving or "
    "Hyperband configuration at no more compute, so the A4 (iii) verdict is that the rule matches "
    "or beats successive halving. The all-racing verdict is racing dominates only through the "
    "early leader at epoch 3 (0.0006 at 7.06 GPU-minutes; 18 zero-regret decisions against the "
    "rule's 17), a difference that prints +0.0000 with interval [+0.0000, +0.0001]: the report "
    "calls it inconclusive, and the interval's lower bound is exactly zero rather than below it. "
    "On NLP the rule (1.61 at 16.96 GPU-minutes) has higher mean regret than the early leader at "
    "epoch 3 (0.97 at 15.20; +0.64 [-0.04, +1.31]), the early leader at epoch 2 (1.50; +0.11 "
    "[-0.38, +0.63]) and successive halving over rungs 1,2,3 (1.26 at 9.45; +0.35 [-0.11, "
    "+0.84]), so by the verdict rule racing dominates on NLP, including for A4 (iii); every one of "
    "these intervals spans zero, so none is a clear loss. Hyperband is on no frontier: on "
    "StudentBERT it is behind successive halving with factor 3 at similar compute (0.0030 at 3.23 "
    "and 0.0026 at 5.59 against 0.0008 at 4.08), and on NLP it has 1.76 at 7.99. Agreement "
    "diagnostic at epoch 3: on NLP, H-score and the race agree on 24/90 decisions, where H-score's "
    "regret is 0.50 [0.00, 1.56]; on the disagreeing decisions H-score's regret is 3.35 against "
    "the early leader's 1.14, a difference of +2.21 [+0.29, +3.78], the only epoch-3 diagnostic "
    "interval that excludes zero. On StudentBERT the split points the same way but is "
    "inconclusive (12/21 agree; +0.0015 [-0.0003, +0.0025])._")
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
    if len(m.group(1)) not in (2, 3):
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def build() -> str:
    for p, m in PINNED.items():
        pinned(p, m)
    report = REPORT.read_text()
    flat = " ".join(report.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(report)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    lines = report.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit("ABORT: the report does not start with its title; nothing written")
    body = [lower(ln) for ln in lines[2:]]
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p.name} {m}" for p, m in PINNED.items())
                     + ".")
    L += [""] + wrap("Report as written by analysis/paperB_c2_racing.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + body + [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.10")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 14.9; nothing written")
    out = src + build()
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.10")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
