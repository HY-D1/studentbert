from __future__ import annotations

import argparse
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "de387c6923a4149d33fc56ab611a6074"
LAST = "### 15.25 Source check for the values of 15.4, PO-8 (sections 1, 6, 7, 8.2 and 11)"
HEAD = "### 15.26 The pooled r of section 6 (15.4, PO-8; 15.25)"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
CODE = (Path("analysis/po8_pooled_r.py"), "5ffada628a32e869d5575ccd8ca53a95")
TESTS = (Path("tests/test_po8_pooled_r.py"), "eed1b38496582660f7635dc0bfe62547")
REPORT = ("po8_pooled_r.md", "8192b9a9b9ad45bd2ff23b10e81a5714",
          "# The pooled r of RESULTS.md section 6, from the values recorded in July 2026")
CHECKS = [
    "| July values | +0.2557 | +0.26 |",
    "| July values, gains as differences of the means printed to 4 dp | +0.2560 | +0.26 |",
    "| July values, each gain rounded to 4 dp, as section 2.1 first printed them | +0.2546 "
    "| +0.25 |",
    "| July probe means, full-precision KT gains | +0.2563 | +0.26 |",
    "| probe means as section 6 prints them now, July KT gains | +0.2484 | +0.25 |",
    "| full-precision probe means, July KT gains | +0.2534 | +0.25 |",
    "| full precision, the same runs | +0.2540 | +0.25 |",
    "- 3 of the 7 combinations give +0.26 at 2 dp.",
    "- Check of the July values: 36 of 36 per-seed AUCs equal the full-precision value rounded to "
    "4 dp; 2 of 9 probe means do not: assist2017 fromednet 0.1417 (now 0.1416), junyi indomain "
    "0.0201 (now 0.0202).",
]
TASK = (
    "Task: 15.25 left one value of 15.4, PO-8 open, the pooled r = 0.26 of section 6, because the "
    "full-precision runs give another value. Here it is recomputed from the 4 dp values recorded "
    "in the same days of July 2026. Evidence class: post hoc. The earlier sections are not edited "
    "and no recorded value changes. The definition is the one of 15.25 (Pearson correlation of "
    "probe gain with KT gain at N=3000 over the 9 source-target pairs, on the 3-seed KT runs); it "
    "is inferred, because the calculation itself is not on record.")
ITEMS = [
    ([("6", "pooled r=0.26"),
      ("15.25", "Not reproduced at full precision: the Pearson correlation")],
     "A weak match by the July values, +0.2557, which is +0.26 at 2 dp. These are the per-seed "
     "AUCs and the probe means, both at 4 dp, that tools/patches/patch_results_n3000_logme.py "
     "holds (committed on 2026-07-30 in e099da7, the day after the r was printed in 965aa2d), with "
     "the scratch probe means of the section 6 table. The match depends on details that the record "
     "does not settle. With the KT gains each rounded to 4 dp, as section 2.1 first printed them, "
     "the r is +0.2546 (+0.25). It also needs two probe means that section 6 has corrected since, "
     "assist2017 from ednet 0.1417 (now 0.1416) and junyi in-domain 0.0201 (now 0.0202): with the "
     "probe means as section 6 prints them now the r is +0.2484 (+0.25). At full precision the "
     "same runs give +0.2540, as in 15.25 (+0.25)."),
    ([("15.25", "the pooled r is not reproduced at full precision"),
      ("15.25", "One stays open, not reproduced at full precision: the pooled r = 0.26 of section "
                "6.")],
     "Still true. The value has a weak match by an inferred definition, which is not a source: "
     "3 of the 7 combinations tried here round to +0.26, and all three use the July probe means. "
     "The 3 dp variant of 15.25 is not among the 7; it uses full-precision probe means."),
]
REFERENCES = re.compile(r"e099da7|965aa2d|\d{4}-\d\d-\d\d|15\.4, PO-8|(?<= )15\.25")
OTHER_NUMBERS = {"3000"}
READ = (
    "_Read: the pooled r = 0.26 of section 6 has a weak match and no source. The values recorded in "
    "July 2026 give +0.2557, but 4 of the 7 combinations tried, full precision among them, give "
    "+0.25 at 2 dp. The full-precision value is +0.2540. Section 6 already says never to report a "
    "pooled r, and that stands._")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def wrap(text: str, indent: str = "") -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False,
                         subsequent_indent=indent)


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} " if "." in sec else f"\n## {sec}. ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def flat(text: str) -> str:
    return " ".join(text.split())


def read_pinned(path: Path, want: str) -> str:
    if not path.is_file() or md5b(path.read_bytes()) != want:
        sys.exit(f"ABORT: {path} is missing or not {want}; nothing written")
    return path.read_text(encoding="utf-8")


def build(src: str, report: str) -> str:
    for c in CHECKS:
        if report.count(c) != 1:
            sys.exit(f"ABORT: check line not once in the report: {c!r}; nothing written")
    body = report.split("\n", 1)[1].strip("\n")
    files = ("Files (md5): " + ", ".join(f"{p} {m}" for p, m in (CODE, TESTS))
             + f", report {REPORT[0]} {REPORT[1]}, made on the Mac from the inputs below.")
    out = ["", HEAD, "", *wrap(TASK), "", *wrap(files), "",
           "Corrections to 15.4, PO-8 and 15.25:", ""]
    known = set(NUM.findall(report))
    for wrong, text in ITEMS:
        for sec, q in wrong:
            if flat(section(src, sec)).count(q) != 1:
                sys.exit(f"ABORT: quote not once in {sec}: {q!r}; nothing written")
        quoted = "; ".join(f'({sec}) "{q}"' for sec, q in wrong)
        known |= set(NUM.findall(quoted))
        body_numbers = set(NUM.findall(REFERENCES.sub("", text)))
        if extra := sorted(body_numbers - known - OTHER_NUMBERS):
            sys.exit(f"ABORT: numbers in an item not in the report: {extra}; nothing written")
        item = f"{quoted}: {text}"
        out += wrap("- " + item, "  ")
    if extra := sorted(set(NUM.findall(REFERENCES.sub("", READ))) - known):
        sys.exit(f"ABORT: numbers in the reading not in the report or items: {extra}")
    return "\n".join([*out, "", "Report by analysis/po8_pooled_r.py, its title replaced by this "
                      "heading:", "", body, "", *wrap(READ)]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final", help="folder holding po8_pooled_r.md")
    a = ap.parse_args()
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 15.26")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if heads[-1] != LAST or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.25; nothing written")
    for path, want in (CODE, TESTS):
        read_pinned(path, want)
    report = read_pinned(Path(a.reports) / REPORT[0], REPORT[1])
    if not report.startswith(REPORT[2] + "\n"):
        sys.exit("ABORT: unexpected report title; nothing written")
    new = build(src, report)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.26")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
