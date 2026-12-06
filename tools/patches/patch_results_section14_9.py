from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "0745d9facf098a830a00758d7142e22c"
BF = Path("benchmark_final")
FG = Path("/projects/algl/dai.hany/frozen_gold")
REPORT = BF / "a1a2_reference_report.md"
PINNED = {
    Path("docs/paperB_a1a2_reference_design.md"): "ed0c8d3f34ae06f2c55262bf9a0ff367",
    Path("analysis/paperB_a1a2_reference.py"): "6dbc8f4225ad98685531fc5c2704a20f",
    Path("tests/test_paperB_a1a2_reference.py"): "0cf5a3038b16b408d6306b5055553482",
    REPORT: "f7daa55575f7a2d0697e887952d64673",
    BF / "a1a2_reference_rankings.tsv": "aec4c96bede137e2bf825ae811176782",
    BF / "a1a2_reference_summary.tsv": "4bbf777ed393c6e17522dbecbd556bc6",
    BF / "executions.tsv": "92a3e5250b50727f911fe6f09d4b225b",
    BF / "estimators_cells.tsv": "3a69311ffa9b0d90befdb7287f4ce632",
    BF / "frozen_gold_cells.tsv": "46008bbac2b0e3fba6b62b7f52359d73",
    Path("/projects/algl/dai.hany/task4/task4_scores.jsonl"): "9dfe5d930681ec04d79cb52c149bbc4e",
    Path("configs/task4/bassignana2022_table2.tsv"): "62dee49cdd471e280430885e28d6dd9d",
    FG / "frozen_gold_kt_algebra2005.jsonl": "d2b9dff9d51114b5232304cafddab7c6",
    FG / "frozen_gold_kt_algebra2006.jsonl": "c11120a2e80b69d6e030e4e5ceefd2e9",
    FG / "frozen_gold_kt_assist2009.jsonl": "27fb1091d9a0994b938fbb1e148c9ae6",
    FG / "frozen_gold_kt_assist2017.jsonl": "5c1d61f903a88adb7bd35aff2e997246",
    FG / "frozen_gold_kt_bridge2006.jsonl": "01b7cd3d047132267f764a4a61a788da",
    FG / "frozen_gold_kt_ednet.jsonl": "8e45b3dd341e4ea416532968d8fd01d5",
    FG / "frozen_gold_kt_junyi.jsonl": "90b0fcd329daad8938041bc272c10fc3",
}
HEAD = "### 14.9 A1/A2. Frozen reference selector on the estimators' rankings, with F1"
LAST = "### 14.8 C1. Own-encoder skill-table control"
TITLE = "# A1/A2: the frozen reference selector on the estimators' rankings, with F1"
CHECKS = [
    ("| frozen reference, per seed | 21 | +0.5289 [+0.3231, +0.7228]; +0.4683 to +0.6052 | "
     "15/21 | 15/21 | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 |"),
    "| algebra2005 | ednet, junyi, junyi | 0.0103 0.0000 0.0000 | 0.0034 | junyi |",
    ("| KT | hscore | rho | +0.5221 | +0.5289 | -0.0068 [-0.1412, +0.1327]; -0.0595 to +0.0337 | "
     "reference |"),
    "| KT | logme | top1 | 10/21 | 15/21 | -5 [-11, -1]; -6 to -2 | reference |",
    ("| KT | logme | regret | 0.0017 | 0.0011 | +0.0006 [+0.0001, +0.0015]; +0.0002 to +0.0007 | "
     "reference |"),
    ("| NLP | logme | top1 | 4.33/10 | 4.00/10 | +0.33 [-3.00, +4.00]; -1.25 to +1.67 | "
     "estimator |"),
    ("| NLP | logme | tied | 5.33/10 | 5.00/10 | +0.33 [-3.00, +4.00]; -1.25 to +1.67 | "
     "estimator |"),
    "- KT, hscore: no metric favors the estimator; the bound claim is not contradicted on these "
    "four metrics.",
    "- KT, logme: no metric favors the estimator; the bound claim is not contradicted on these "
    "four metrics.",
    "- NLP, hscore: no metric favors the estimator; the bound claim is not contradicted on these "
    "four metrics.",
    "- NLP, logme: favors the estimator on top1 (inconclusive, interval spans zero), tied "
    "(inconclusive, interval spans zero); the bound claim is contradicted by our data.",
    ("| KT per ranking | hscore | regret | est | +0.0002 [+0.0000, +0.0003]; +0.0001 to +0.0002 | "
     "+0.02 [+0.00, +0.07]; +0.01 to +0.04 |"),
    ("| KT seed mean | hscore | regret | est | +0.0006 [+0.0000, +0.0016]; +0.0001 to +0.0007 | "
     "+0.09 [+0.00, +0.28]; +0.01 to +0.13 |"),
    ("| KT per ranking | logme | regret | est | +0.0006 [+0.0001, +0.0015]; +0.0002 to +0.0007 | "
     "+0.09 [+0.01, +0.24]; +0.03 to +0.13 |"),
    ("| KT seed mean | logme | regret | est | +0.0010 [+0.0001, +0.0022]; +0.0006 to +0.0012 | "
     "+0.15 [+0.01, +0.36]; +0.09 to +0.22 |"),
    ("| NLP | hscore | ties as zero | shift | 1.63 [0.28, 2.98]; 1.08 to 2.03 | "
     "0.48 [0.09, 0.95]; 0.34 to 0.72 |"),
    "Reproduction checks passed: the seed-mean reference reproduces 12.10 on every target",
    "Every target has 7 sources with the primary readout on seeds 42, 1 and 2.",
]
INTRO = (
    "Task: Prof. Hazra (feedback of 2026-12-01, Paper B, items A1, A2 and F1): the oracle bound "
    "claim is neither new nor logically required, since a score computed from frozen features is "
    "not limited by frozen readout accuracy; check it on our own data by scoring the frozen "
    "reference on the same rankings as H-score and LogME, and recompute the F1 split on those "
    "rankings. A2 renames the frozen oracle to the frozen reference selector: it ranks candidates "
    "by frozen readout performance on held-out test labels, so it is not a usable method. Design: "
    "docs/paperB_a1a2_reference_design.md (commit a17952f) fixed the reference, the judging, the "
    "four outcomes, the comparison rule and the reproductions before any code for it existed. "
    "analysis/paperB_a1a2_reference.py and its tests (commit 86c598b) were not run on real data "
    "before job 12452453, which ran the 5 tests (passed) and then the analysis. Evidence class: "
    "descriptive (no new data, compute or tuned threshold), with the comparison rule fixed before "
    "any per-seed reference number existed. The 7 frozen_gold_kt jsonl files were not pinned "
    "before (12.10 pins only its cells and report); their md5s are recorded here, and the "
    "reproduction of 12.10 on every target is the content check.")
READ = (
    "_Read: on the same 21 KT rankings, the frozen reference selector judged per seed (rho "
    "+0.5289, top-1 15/21, tied 15/21, regret 0.0011) is ahead of H-score (+0.5221, 11/21, 14/21, "
    "0.0012) and LogME (+0.4507, 10/21, 13/21, 0.0017) on all four metrics, and no KT ranking has "
    "a negative estimation part (the per-ranking table). Only LogME's top-1 difference (-5 [-11, "
    "-1]) and regret difference (+0.0006 [+0.0001, +0.0015]) have intervals that exclude zero; "
    "H-score's rho difference (-0.0068) is negligible. On NLP, H-score is behind the reference on "
    "all four metrics; LogME is ahead on top-1 (4.33 against 4.00 of 10 settings) and tied (5.33 "
    "against 5.00), each by +0.33 with an interval of [-3.00, +4.00], so both are inconclusive. "
    "By the comparison rule fixed in the design, the bound claim is contradicted by our data for "
    "LogME on NLP, where the reference is one published ranking per setting set against a "
    "three-seed mean. With each ranking's own shift, the normalized estimation part falls from "
    "+0.09 to +0.02 for H-score and from +0.15 to +0.09 for LogME: the per-seed reference is "
    "noisier than the seed mean of 12.10 (shift 0.0011 against 0.0007; on algebra2005, seed 42, "
    "it picks ednet with regret 0.0103). The NLP reference's tied count (5.00 of 10) is not in "
    "section 14; the reproduced ties-as-zero shift (1.63, below 1.85) agrees with it._")
NUM = re.compile(r"\d+(?:\.\d+)?")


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
    body = ["#### " + ln[3:] if ln.startswith("## ") else ln for ln in lines[2:]]
    if any(ln.startswith("#") and not ln.startswith("#### ") for ln in body):
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p.name} {m}" for p, m in PINNED.items())
                     + ".")
    L += [""] + wrap("Report as written by analysis/paperB_a1a2_reference.py, its title replaced "
                     "by this heading and its headings lowered two levels:")
    L += [""] + body + [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.9")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 14.8; nothing written")
    out = src + build()
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.9")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
