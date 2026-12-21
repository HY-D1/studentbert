from __future__ import annotations

import contextlib
import hashlib
import io
import re
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

TARGET = Path("RESULTS.md")
PRE = "f5b374a1d53d5bc8c289e6d3fc61eb18"
CODE = {
    Path("docs/paperB_stats_design.md"): "276931c150d5bd18d560a5a5dbaa6cc9",
    Path("docs/paperB_stats_amendment_e3_sections14.md"): "d471fdb78b6856ef050003ba1c9b6d6f",
    Path("docs/paperB_stats_amendment_e3_addendum.md"): "cccbf8be1fa418ce800b56810d32fce7",
    Path("docs/paperB_stats_amendment_e3_addendum2.md"): "b5994c8d363aa516fbb412f59134e59d",
    Path("docs/paperB_e1_nleep_parc_check_design.md"): "ecfa8b8a21127b9c2bb1f6fcb828e081",
    Path("docs/paperB_e1_partA_amendment3.md"): "0ad88e172043f03e94ed1f459ae908ff",
    Path("analysis/paperB_e3_labels.py"): "67fc83e198cd619a4f280190c2dc7492",
    Path("analysis/paperB_e3_labels_addendum2.py"): "51e69c10a30fdeae2f266bd9e6782b48",
    Path("tests/test_paperB_e3_labels_addendum2.py"): "314e5d8c330f370f202c720891527045",
    Path("analysis/paperB_stats.py"): "ac3eefdebfc1b37130fc8a3374f6fe49",
}
NAME = "paperB_e3_labels_addendum2"
REPORT_MD5 = "6b583076214b1dbf163dfe01c69038e9"
TSV_MD5 = "2fb43159a5b8c2faa18ba8dfd1371cb3"
HEAD = "### 14.24 E3. Pre-specified against exploratory analyses, addendum 2 (sections 14.22 and 14.23)"
LAST = ("### 14.23 E1. NLEEP and PARC sanity check, Part A2: knowledge tracing and the sign "
        "question")
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# E3 addendum 2. Pre-specified against exploratory analyses (Paper B sections 14.22, 14.23)"
CHECKS = [
    "_Read: 4 rows over 2 sections: pre-specified 2 (amendments 2, each with its timing in the "
    "class), designed before the run 0, descriptive 1, retrospective 0, post hoc 1._",
    "| 14.22 | Part A1 checks, verdicts and reading | pre-specified (amendment 3 before any Part A "
    "code; synthetic group test-run on the Mac without project data before the code commit) | yes |",
    "| 14.23 | Part A2 checks, verdicts and sign question | pre-specified (amendment 3 and the "
    "script before any Part A2 run) | yes |",
    "| 14.23 | count of rankings with a Spearman correlation below 0 (named by neither the design "
    "nor amendment 3) | descriptive | no |",
    "| 14.23 | within-ranking agreement and per-target mean Spearman (written after the Part A2 "
    "report and its review were read) | post hoc | no |",
]
INTRO = (
    "Task: Prof. Hazra and Dr. Dinesh (task list of 2026-11-30, Paper B): E3, the table separating "
    "pre-specified from exploratory analyses. RESULTS.md 14.6, 14.17 and 14.21 hold it for the "
    "Paper B sections 12.3 to 12.21, 12.32, 13, 13.1, 14.8 to 14.16 and 14.18 to 14.20 (and 15.1, "
    "15.6, 15.9); this addendum extends it to the two Paper B sections recorded since (14.22, "
    "14.23) and leaves 14.17, 14.21 and their scripts unchanged. Design: the E3 part of "
    "docs/paperB_stats_design.md (commit 5c09bde) and docs/paperB_stats_amendment_e3_sections14.md "
    "(commit 508dd2a) fixed the classes, the row rule and the quote rule; "
    "docs/paperB_stats_amendment_e3_addendum.md (commit 0995f80) extended them to 14.18 onward, "
    "and docs/paperB_stats_amendment_e3_addendum2.md (commit 978ccad, 2026-12-21) extends them to "
    "14.22 onward and fixes the judgments for the new rows. The script "
    "analysis/paperB_e3_labels_addendum2.py and its tests (commit 6ac9e73) were written before "
    "the amendment was committed and tested only on fixtures before it; while they were written, "
    "their candidate quotes were checked with grep on a local copy of RESULTS.md with 14.23 "
    "applied; the script was first run on RESULTS.md after the amendment commit. Evidence class: descriptive (labels read from the "
    "text of each section and, for the count row, from the E1 design "
    "(docs/paperB_e1_nleep_parc_check_design.md) and amendment 3; no number, rule or decision "
    "changes). Method: the script imports the "
    "class list of analysis/paperB_e3_labels.py and the quote check of analysis/paperB_stats.py; "
    "check() stops unless each quote occurs exactly once in RESULTS.md outside the E3 tables "
    "(14.6, 14.17, 14.21, 14.24; blocks()) and lies inside its own section, and unless every Paper "
    "B section from 14.22 onward outside the E3 tables has a row. Run on the live RESULTS.md, the 14.17 and 14.21 "
    "scripts (and the 14.17 test, which reads it) stop on the later sections by their coverage "
    "rules, so they are not run on it. This patcher runs the addendum 2 script on RESULTS.md and checks the md5 of its report "
    "and table before inserting the report.")
READ = (
    "_Read: of the 4 rows, 2 are pre-specified, both with an amendment 3 timing in the class, 1 is "
    "descriptive and 1 is post hoc. Judgments: 14.22 is pre-specified (amendment 3 before any "
    "Part A code; its synthetic group was test-run on the Mac without project data before the "
    "code commit, as 14.22 states); 14.23's checks, verdicts and sign question are pre-specified "
    "(amendment 3 and the script before any Part A2 run; before the code commit the script was "
    "run on the Mac only on synthetic features and a stubbed reference, as 14.23 states). "
    "Amendment 3 set the P3 bar after the Part B result was known, as both sections state. "
    "14.23's count of rankings with a Spearman correlation below 0 is "
    "descriptive: the script committed before the run reports it, but neither the E1 design nor "
    "amendment 3 names it, and 14.23 does not label it. Its diagnostics written after the Part A2 "
    "report and its review were read are post hoc. The table checks quotes, not commit order: "
    "each pre-specified and post hoc class rests on the commit order its section states, and the "
    "descriptive row rests on the E1 design and amendment 3, which do not name the count._")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")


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


def report() -> str:
    from analysis import paperB_e3_labels_addendum2 as e3

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / NAME
        with contextlib.redirect_stdout(io.StringIO()):
            e3.main(["--results", str(TARGET), "--out", str(out)])
        rp, tp = Path(d) / f"{NAME}_report.md", Path(d) / f"{NAME}.tsv"
        if md5b(rp.read_bytes()) != REPORT_MD5 or md5b(tp.read_bytes()) != TSV_MD5:
            sys.exit("ABORT: the E3 addendum 2 report or table differs from the reviewed one; nothing written")
        return rp.read_text()


def build(text: str) -> str:
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    lines = text.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "" or any(ln.startswith("#") for ln in lines[1:]):
        sys.exit("ABORT: the report does not start with its title or holds a heading; nothing "
                 "written")
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p} {m}" for p, m in CODE.items())
                     + f"; report {REPORT_MD5}, table {NAME}.tsv {TSV_MD5} (written to a "
                     "temporary folder by this patcher).")
    L += [""] + wrap("Report as written by analysis/paperB_e3_labels_addendum2.py, its title "
                     "replaced by this heading:")
    L += [""] + lines[2:]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    for p, m in CODE.items():
        pinned(p, m)
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.24")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.23; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.23; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build(report()).rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.24")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
