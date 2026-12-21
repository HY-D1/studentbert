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
PRE = "d91c325142f746390f4aaa7672e4a3ce"
CODE = {
    Path("docs/paperB_stats_design.md"): "276931c150d5bd18d560a5a5dbaa6cc9",
    Path("docs/paperB_stats_amendment_e3_sections14.md"): "d471fdb78b6856ef050003ba1c9b6d6f",
    Path("docs/paperB_stats_amendment_e3_addendum.md"): "cccbf8be1fa418ce800b56810d32fce7",
    Path("analysis/paperB_e3_labels.py"): "67fc83e198cd619a4f280190c2dc7492",
    Path("analysis/paperB_e3_labels_addendum.py"): "a666aafbb911f7a3d61dd1001b4f44a4",
    Path("tests/test_paperB_e3_labels_addendum.py"): "ececaeca7b4701f79985ac6720fc5093",
    Path("analysis/paperB_stats.py"): "ac3eefdebfc1b37130fc8a3374f6fe49",
}
NAME = "paperB_e3_labels_addendum"
REPORT_MD5 = "f1ece0044d7fc0e0e8781bdb3fc2e173"
TSV_MD5 = "9e57ff438fa594ad5ea6595e12411121"
HEAD = "### 14.21 E3. Pre-specified against exploratory analyses, addendum (sections 14.18 to 14.20)"
LAST = "### 14.20 D1 and D2. Practical significance and intervals on the C4 tuned gold, C5 (KT) and C6"
ANCHOR = "\n\n## 15. Corrections"
TITLE = ("# E3 addendum. Pre-specified against exploratory analyses (Paper B sections 14.18, 14.19, "
         "14.20)")
CHECKS = [
    "_Read: 5 rows over 3 sections: pre-specified 2 (amendments 2, each with its timing in the "
    "class), designed before the run 0, descriptive 3, retrospective 0, post hoc 0._",
    "| 14.18 | LP-FT comparisons and mean accuracies (no reading rule) | descriptive | no |",
    "| 14.19 | context of the repository NLEEP failures (training size, PCA dimension) | "
    "descriptive | no |",
    "| 14.20 | D1 and D2 on the C4 tuned gold, C5 on knowledge tracing and C6 | descriptive "
    "(procedure fixed in docs/ before the script, on recorded results) | no |",
]
INTRO = (
    "Task: Prof. Hazra and Dr. Dinesh (task list of 2026-11-30, Paper B): E3, the table separating "
    "pre-specified from exploratory analyses. RESULTS.md 14.6 and 14.17 hold it for the Paper B "
    "sections 12.3 to 12.21, 12.32, 13, 13.1 and 14.8 to 14.16 (and 15.1, 15.6, 15.9); this addendum extends it to the three Paper B "
    "sections recorded since (14.18, 14.19, 14.20) and leaves 14.17 and its script unchanged. "
    "Design: the E3 part of docs/paperB_stats_design.md (commit 5c09bde) and "
    "docs/paperB_stats_amendment_e3_sections14.md (commit 508dd2a) fixed the classes, the row rule "
    "and the quote rule; docs/paperB_stats_amendment_e3_addendum.md (commit 0995f80, 2026-12-20) "
    "extends them to 14.18 onward and discloses that its candidate quotes were checked with grep "
    "on RESULTS.md while it was written. The script analysis/paperB_e3_labels_addendum.py and its "
    "tests (commit 5259fb5) were written before the amendment was committed and first run on "
    "RESULTS.md after it (disclosed here). Evidence class: descriptive (labels read from the text "
    "of each section; no number, rule or decision changes). Method: the script imports the class "
    "list of analysis/paperB_e3_labels.py and the quote check of analysis/paperB_stats.py; check() stops unless each quote "
    "occurs exactly once in RESULTS.md outside the E3 tables (14.6, 14.17, 14.21; blocks()) and "
    "lies inside its own section, and unless every Paper B section from 14.18 onward has a row. "
    "The 14.17 test (tests/test_paperB_e3_labels.py) reads the live RESULTS.md and stops on 14.18 "
    "onward by its coverage rule, so it is not run on the live file. This patcher runs the "
    "addendum script on RESULTS.md and checks the md5 of its report and table before inserting "
    "the report.")
READ = (
    "_Read: of the 5 rows, 2 are pre-specified, both with an amendment timing in the class, and 3 "
    "are descriptive. Judgments: 14.18 amendment 1 came after 14.14 and 14.16 were recorded and "
    "before any B or LP-FT run, and the LP-FT comparisons and mean accuracies get a descriptive row "
    "because the design gave LP-FT no reading rule; 14.19 amendment 2 replaced the repository PARC "
    "source after a smoke test on random data and before any NLEEP or PARC score on vision features, and the context of the "
    "repository NLEEP failures is descriptive; 14.20 is descriptive as a whole, since its procedure "
    "was fixed in docs/ before the script but its inputs were recorded results, and its note 1 "
    "(an input fix after the first run stopped, before any number) does not change that class. The "
    "table checks quotes, not commit order: each class rests on the commit order its section "
    "states._")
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
    from analysis import paperB_e3_labels_addendum as e3

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / NAME
        with contextlib.redirect_stdout(io.StringIO()):
            e3.main(["--results", str(TARGET), "--out", str(out)])
        rp, tp = Path(d) / f"{NAME}_report.md", Path(d) / f"{NAME}.tsv"
        if md5b(rp.read_bytes()) != REPORT_MD5 or md5b(tp.read_bytes()) != TSV_MD5:
            sys.exit("ABORT: the E3 addendum report or table differs from the reviewed one; nothing written")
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
    L += [""] + wrap("Report as written by analysis/paperB_e3_labels_addendum.py, its title "
                     "replaced by this heading:")
    L += [""] + lines[2:]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    for p, m in CODE.items():
        pinned(p, m)
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.21")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.20; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.20; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build(report()).rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.21")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
