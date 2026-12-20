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
PRE = "5f4345980de3525dc3725239c45f1b63"
CODE = {
    Path("docs/paperB_stats_design.md"): "276931c150d5bd18d560a5a5dbaa6cc9",
    Path("docs/paperB_stats_amendment_e3_sections14.md"): "d471fdb78b6856ef050003ba1c9b6d6f",
    Path("analysis/paperB_e3_labels.py"): "67fc83e198cd619a4f280190c2dc7492",
    Path("tests/test_paperB_e3_labels.py"): "0e98f590818c32e0d8df4ecc656fe7c8",
    Path("analysis/paperB_stats.py"): "ac3eefdebfc1b37130fc8a3374f6fe49",
}
NAME = "paperB_e3_labels"
REPORT_MD5 = "6da150554329bb60467d1795e27fd4ee"
TSV_MD5 = "438b9b31967ba9196379d362cd82c47a"
HEAD = ("### 14.17 E3. Pre-specified against exploratory analyses (Paper B task sections 14.8 to "
        "14.16)")
LAST = "### 14.16 C5. Adaptation regimes on knowledge tracing: probe, last block, LP-FT, full"
ANCHOR = "\n\n## 15. Corrections"
TITLE = ("# E3. Pre-specified against exploratory analyses (Paper B sections 14.8, 14.9, 14.10, "
         "14.11, 14.12, 14.13, 14.14, 14.15, 14.16, 15.1, 15.6, 15.9)")
CHECKS = [
    "_Read: 25 rows over 12 sections: pre-specified 11 (amendments 4, each with its timing in the "
    "class), designed before the run 2, descriptive 4, retrospective 3, post hoc 5._",
    "| 14.8 | estimator-side reset scores (runs of 2026-10-08) | retrospective | no |",
    "| 14.9 | comparison rule verdict on the bound claim | retrospective (rule fixed in the docs/ "
    "design before any per-seed reference number) | no |",
    "| 14.10 | Hyperband rows, paired differences, agreement diagnostic and verdict | retrospective "
    "(verdict rule fixed in the docs/ design before these numbers) | no |",
    "| 14.11 | amendment 2: value sources, tie rule, intervals, outcome 4 rule and bootstrap | "
    "pre-specified (amendment after the runs finished, before any C4 AUC was read except the pilot "
    "range) | yes |",
    "| 14.15 | amendment 3: LEAD settings and analysis details | pre-specified (amendment after "
    "four estimators' scores existed, before any LEAD score or correlation with a gold) | yes |",
    "| 14.15 | LEAD diagnostics | descriptive | no |",
    "| 14.16 | tolerance fix of the reading rule after the first analysis run | post hoc "
    "(correction; changes only the gap_logme verdict) | no |",
    "| 14.16 | the analysis script's reading of the design (directions, zero, LP-FT minus P) | "
    "designed before the run (fixed in the script after the training runs, pilot AUCs seen; no "
    "docs/ file) | no |",
    "| 15.1 | cross-check corrections of 12.3 to 14.10 (signs, ties, intervals) | post hoc "
    "(correction) | no |",
    "| 14.13 | amendment 1: reproduction tolerances | pre-specified (amendment after the first run "
    "stopped, before any outcome was computed; per-record test AUCs were in the existing job logs) "
    "| yes |",
    "| 14.8 | failure-rule and lead readings left open by the design | designed before the run "
    "(fixed in the script, no docs/ file) | no |",
]
INTRO = (
    "Task: Prof. Hazra and Dr. Dinesh (task list of 2026-11-30, Paper B): E3, a short table "
    "separating pre-specified from exploratory analyses. RESULTS.md 14.6 holds that table for the "
    "Paper B sections of the time (12.3 to 12.21, 12.32, 13, 13.1); this section extends it to the "
    "Paper B task sections recorded since (14.8 to 14.16) and the corrections that re-read them "
    "(15.1, 15.6, 15.9). Design: the E3 part of docs/paperB_stats_design.md (commit 5c09bde) fixed the "
    "classes and the quote rule; docs/paperB_stats_amendment_e3_sections14.md (commit 508dd2a, "
    "2026-12-20) extends the table to these sections and discloses that the mapping script had "
    "already been run on RESULTS.md versions with sections up to 14.15; it was also run, before "
    "that commit, on a local copy of RESULTS.md with 14.16 applied (disclosed here). After an "
    "independent review the script gained rows for 15.1 and for the 14.16 script choices, and its "
    "14.16 Outcome 4 row was folded into the pre-specified row, as for the descriptive outcomes "
    "of 14.12, 14.14 and 14.15. Evidence class: descriptive (labels read from the "
    "text of each section; no number, rule or decision changes). Method: "
    "analysis/paperB_e3_labels.py holds one row per section part whose class differs from its "
    "neighbors, with a quote from that section; check() stops unless each quote occurs exactly "
    "once in RESULTS.md and lies inside its own section, and unless every Paper B section from 14.8 "
    "onward (and 15.1, 15.6, 15.9) has a row; the E3 tables 14.6 and 14.17 are left out of "
    "both checks (blocks()), so a quote may also appear in an E3 table. This "
    "patcher runs the script on RESULTS.md and checks the md5 of its report and table before "
    "inserting the report.")
READ = (
    "_Read: of the 25 rows, 11 are pre-specified (4 of them amendments, each with its timing in the "
    "class), 2 designed before the run, 4 descriptive, 3 retrospective and 5 post hoc. Rows that "
    "needed a judgment, because a section mixes timings: the 14.8 reset scores are retrospective "
    "because the runs predate the design and were reused; the 14.9 bound-claim verdict and the "
    "14.10 Hyperband rows are retrospective because the rule was fixed in docs/ before these "
    "numbers were computed, from runs that already existed (14.9 calls itself descriptive; the "
    "verdict row is labelled retrospective since it applies a rule to existing files); the four "
    "amendments (14.11 amendment 2, 14.13 amendment 1, the 14.14 BatchNorm amendment after the "
    "12-run pilot, 14.15 amendment 3) stay pre-specified with their timing in the class, since "
    "each was committed before the outcome it governs was computed, although 14.11 amendment 2 "
    "came after the pilot range was seen, 14.13 amendment 1 when the per-record test AUCs were "
    "already in the job logs, and 14.15 amendment 3 after four estimators' scores existed; the "
    "14.16 script choices are designed before the run (fixed after the training runs, with the "
    "pilot AUCs seen, and before the analysis ran); the 14.15 LEAD diagnostics are descriptive; the "
    "14.16 tolerance fix and the 15.1 corrections are post hoc. Descriptive outcomes that a design "
    "lists next to pre-specified ones stay inside the pre-specified row. The table checks quotes, "
    "not commit order: each class rests on the commit order its section states._")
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
    from analysis import paperB_e3_labels as e3

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / NAME
        with contextlib.redirect_stdout(io.StringIO()):
            e3.main(["--results", str(TARGET), "--out", str(out)])
        rp, tp = Path(d) / f"{NAME}_report.md", Path(d) / f"{NAME}.tsv"
        if md5b(rp.read_bytes()) != REPORT_MD5 or md5b(tp.read_bytes()) != TSV_MD5:
            sys.exit("ABORT: the E3 report or table differs from the reviewed one; nothing written")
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
    L += [""] + wrap("Report as written by analysis/paperB_e3_labels.py, its title replaced by "
                     "this heading:")
    L += [""] + lines[2:]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    for p, m in CODE.items():
        pinned(p, m)
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.17")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.16; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.16; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build(report()).rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.17")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
