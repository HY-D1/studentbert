from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "cecb878ef12150da761fb676fbf13a08"
LAST = "### 15.22 Paper E: matched dropout grid and cross-task consistency (2.1, 2.2, 8, 15.13)"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
SECTIONS = [
    {
        "num": "15.23",
        "head": "### 15.23 Text corrections from a second read: sections 3.3, 8.1, 9 and 11",
        "task": (
            "Task: on 2026-12-26 the italic readings of this file, with the text around them, were "
            "read against each other and against the tables they rest on. The items below are "
            "sentences that recorded lines of this file contradict or limit and that no earlier correction "
            "names; the read is not a proof that no other is left. Evidence class: post hoc "
            "text corrections; no run, no new analysis and no change to a recorded value. The "
            "sections themselves are not edited; each item quotes the sentence and names the "
            "sections whose recorded lines decide it."),
        "items": [
            {
                "wrong": [("3.3", "Every gain below is far larger than that drift.")],
                "lines": [
                    ("3.3", "to within 0.0101 on all 24 cells"),
                    ("3.3", "| 1000 | indomain | 0.7972 ±0.0010 | 0.6971 ±0.0045 | +0.0111 (3/3) |"),
                    ("3.3", "| 1000 | ednet | 0.7981 ±0.0010 | 0.6966 ±0.0085 | +0.0120 (3/3) |"),
                    ("3.3", "| 1000 | junyi | 0.7998 ±0.0002 | 0.7098 ±0.0052 | +0.0137 (3/3) |"),
                    ("3.3", "| 25 | ednet | 0.6922 ±0.0440 | 0.4256 ±0.0848 | +0.0327 (2/3) |"),
                ],
                "text": (
                    "The gains are above the sentence, not below, and it does not hold for top-1 at "
                    "N=1000: the gains +0.0111, +0.0120 and +0.0137 are 1.1, 1.2 and 1.4 times the "
                    "largest rerun difference, 0.0101. It holds at N=25 (+0.0327 and above), and "
                    "against the median difference, 0.0008 (15.4 PO-3), it holds for every gain. The "
                    "0.0101 is the largest over all 24 cells; the four N=1000 top-1 means printed in "
                    "3.1 and 3.3 differ by 0.0006 or less, so the N=1000 gains themselves are not in "
                    "question."),
            },
            {
                "wrong": [("8.1", "KT n3000 runs duplicated the same way differ by at most 0.0024.")],
                "lines": [
                    ("11", "24 runs were executed TWICE with an\nidentical command, identical encoder "
                           "and identical seed, and differ by up to\n0.0700 AUC"),
                    ("15.8", "0.0699 AUC, median 0.0199 to 0.0422 depending on the cell (W&B full "
                             "precision)"),
                ],
                "text": (
                    "This is not a bound on duplicated KT n3000 runs: the 24 duplicated runs of the "
                    "1,366 row of section 11, also n3000, differ by up to 0.0699 (W&B full precision, "
                    "15.8 PO-11). That row is a recorded failure mode, so 0.0699 is not typical of other KT "
                    "reruns. Which runs gave 0.0024 is not recorded in this file."),
            },
            {
                "wrong": [("11", "the largest effect anywhere in this file is +0.0261.")],
                "lines": [
                    ("2.1", "0.6957 ±0.0021 (+0.0261 [+0.0251,+0.0274] 6/6)"),
                    ("12.1", "| algebra2005 | junyi +0.0369 |"),
                    ("3.2", "| 25 | indomain | 3 | +0.0765 +0.1195 +0.0804 | +0.0922 |"),
                    ("3.3", "+0.0907 (3/3) | +0.1803 (3/3) |"),
                ],
                "text": (
                    "+0.0261 is the largest gain of the three-target KT table of 2.1, not of the "
                    "file. Larger ones include the KT gain of Junyi on Algebra 2005 (+0.0369, 12.1) and, "
                    "on next-skill at N=25, +0.0922 top-1 (3.2) and +0.1803 macro-top-1 (3.3). The "
                    "point made there stands for these KT gains: the largest duplicate difference of "
                    "the 1,366 row, 0.0699, is above both."),
            },
            {
                "wrong": [("11", "Below ~15,000\npretraining students EdNet-as-source does not help and "
                                 "on junyi actively hurts;")],
                "lines": [
                    ("11.1", "| assist2017 | 5,000 | 96 | 3,840 | +0.0148 [+0.0143, +0.0152] | 6/6 |"),
                    ("11.1", "| assist2017 | 15,000 | 33 | 3,894 | +0.0177 [+0.0175, +0.0179] | 6/6 |"),
                    ("11.1", "| junyi | 5,000 | 96 | 3,840 | -0.0002 [-0.0010, +0.0004] | 4/6 |"),
                    ("11.1", "| junyi | 15,000 | 33 | 3,894 | +0.0008 [+0.0000, +0.0015] | 5/6 |"),
                ],
                "text": (
                    "True for the ladder's fixed 10 pretraining epochs. With updates matched to the "
                    "49,153 rung (11.1), EdNet helps on assist2017 at 5,000 students (+0.0148 [+0.0143, "
                    "+0.0152], 6/6) and at 15,000 (+0.0177 [+0.0175, +0.0179], 6/6). On junyi it no "
                    "longer hurts, but at 5,000 it still does not help (-0.0002 [-0.0010, +0.0004], "
                    "4/6), and at 15,000 it gives +0.0008 [+0.0000, +0.0015] (5/6). The 2026-10-09 "
                    "correction in section 11 names the size sentence, point (a) and the sign flip, not "
                    "this clause."),
            },
            {
                "wrong": [("9", "LODO cross-dataset prediction does not generalize at n=6 "
                                "(overparameterized).")],
                "lines": [("5", "LODO does not generalize (analysis/lodo_regime.py, reproducible, all 7 "
                                "folds)")],
                "text": (
                    "The leave-one-dataset-out analysis has 7 folds, one per dataset (section 5). The "
                    "reading, that it does not generalize, is unchanged; section 5 reports single-feature "
                    "rules only, so \"overparameterized\" no longer applies."),
            },
            {
                "wrong": [("head", "_Auto-generated by `collect_all_results.py`. Every number below is "
                                   "parsed from a logged run or transcribed from a prior verified "
                                   "analysis")],
                "lines": [],
                "text": (
                    "Sections 0 to 9 are the generated base, since changed by patchers in places (section "
                    "1 is no longer regenerated). Sections 3.1, 8.1 and 10 were added by direct commits and "
                    "the other added sections by the patchers in tools/patches/. The heading of section 15 "
                    "describes 15.1 to 15.8; from 15.9 on it also holds later corrections, follow-ups and "
                    "experiments."),
            },
        ],
        "read": (
            "_Read: five sentences of sections 3.3, 8.1, 9 and 11 say more than the tables of this "
            "file support, or give a wrong count, and the header describes the generated base only. No "
            "recorded value or interval changes. Two matter most for a reader, both in section 11: "
            "+0.0261 is the largest gain of table 2.1, not of the file, and the statement that EdNet "
            "does not help below about 15,000 students fails on assist2017 once updates are matched "
            "(+0.0148 [+0.0143, +0.0152] with 5,000 students); on junyi at 5,000 it still does not "
            "help._"),
    },
    {
        "num": "15.24",
        "head": "### 15.24 Text corrections from a second read: section 12.18",
        "task": (
            "Task and evidence class as in 15.23: post hoc text corrections from the read of "
            "2026-12-26, no run, no new analysis, no recorded value changed, and the section is not "
            "edited."),
        "items": [
            {
                "wrong": [("12.18", "is the only method whose difference from H-score excludes zero")],
                "lines": [
                    ("12.18", "| early leader, epoch 1 | 9.01 | -0.58 [-1.94, +0.49] | -1.38 [-3.07, "
                              "-0.46] |"),
                    ("12.18", "| early leader, epoch 2 | 9.01 | -0.64 [-2.34, +1.07] | -1.93 [-3.22, "
                              "-0.44] |"),
                    ("12.18", "| early leader, epoch 3 | 6.91 | -1.26 [-2.55, +0.01] | -2.08 [-3.26, "
                              "-0.17] |"),
                    ("12.18", "| best-average rule | 3.84 | -1.01 [-1.98, -0.07] | -1.56 [-2.61, "
                              "+0.00] |"),
                ],
                "text": (
                    "True for the all-tasks column of supplement A. In the column for AG News, MNLI "
                    "and QNLI it is the reverse: the early leader's difference excludes zero at "
                    "epochs 1, 2 and 3 (-1.38 [-3.07, -0.46], -1.93 [-3.22, -0.44], -2.08 [-3.26, "
                    "-0.17]) and the best-average rule's does not (-1.56 [-2.61, +0.00]). That column "
                    "rests on three tasks; both columns were added after the results."),
            },
        ],
        "read": (
            "_Read: in 12.18 the best-average rule is the only method whose difference from H-score "
            "excludes zero over all five tasks, but on AG News, MNLI and QNLI alone the early leader's "
            "excludes zero at all three epochs and the best-average rule's does not. No recorded value "
            "changes._"),
    },
]


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def wrap(text: str, indent: str = "") -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False,
                         subsequent_indent=indent)


def section(src: str, sec: str) -> str:
    if sec == "head":
        return src[:src.index("\n## 0. ")]
    start = src.index(f"\n### {sec} " if "." in sec else f"\n## {sec}. ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def flat(text: str) -> str:
    return " ".join(text.split())


def build(s: dict, src: str) -> str:
    out = ["", s["head"], "", *wrap(s["task"]), "", "Corrections:", ""]
    known = set(NUM.findall(s["head"]))
    for it in s["items"]:
        for sec, q in it["wrong"] + it["lines"]:
            if section(src, sec).count(q) != 1:
                sys.exit(f"ABORT: {s['num']} quote not once in {sec}: {q!r}; nothing written")
        quoted = "; ".join(f'({sec}) "{flat(q)}"' for sec, q in it["wrong"])
        item = f"{quoted} {it['text']}"
        known |= set(NUM.findall(item))
        out += wrap("- " + item, "  ")
    if extra := sorted(set(NUM.findall(s["read"])) - known):
        sys.exit(f"ABORT: {s['num']} numbers in the reading not in its items: {extra}; "
                 "nothing written")
    return "\n".join([*out, "", *wrap(s["read"])]) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    done = [s["num"] for s in SECTIONS if s["head"] in src]
    if len(done) == len(SECTIONS):
        print("skip (already applied): " + ", ".join(done))
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if done or md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE} (sections present: {done}); nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if heads[-1] != LAST or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.22; nothing written")
    new = "".join(build(s, src) for s in SECTIONS)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: " + ", ".join(s["num"] for s in SECTIONS))
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
