from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

try:
    from analysis import paperB_e3_labels as e3
    from analysis.paperB_stats import check_quotes, md5
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import paperB_e3_labels as e3
    from analysis.paperB_stats import check_quotes, md5

ROOT = Path(__file__).resolve().parents[1]
CODE = {"analysis/paperB_e3_labels.py": "67fc83e198cd619a4f280190c2dc7492",
        "analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
        "docs/paperB_stats_design.md": "276931c150d5bd18d560a5a5dbaa6cc9",
        "docs/paperB_stats_amendment_e3_sections14.md": "d471fdb78b6856ef050003ba1c9b6d6f",
        "docs/paperB_stats_amendment_e3_addendum.md": "cccbf8be1fa418ce800b56810d32fce7",
        "docs/paperB_stats_amendment_e3_addendum2.md": "b5994c8d363aa516fbb412f59134e59d"}
FIRST = 22
E3_SECTIONS = ("14.6", "14.17", "14.21", "14.24")

ROWS = [
    ("14.22", "Part A1 checks, verdicts and reading",
     "pre-specified (amendment 3 before any Part A code; synthetic group test-run on the Mac "
     "without project data before the code commit)",
     "_Read: pre-specified, Part A1 only (synthetic and NLP; knowledge tracing is Part A2). PARC: "
     "P1 holds"),
    ("14.23", "Part A2 checks, verdicts and sign question",
     "pre-specified (amendment 3 and the script before any Part A2 run)",
     "_Read: pre-specified, Part A2 (knowledge tracing, 168 cases), except where marked post hoc. "
     "Every"),
    ("14.23", "count of rankings with a Spearman correlation below 0 (named by neither the design "
     "nor amendment 3)", "descriptive",
     "and 18 of 21 rankings (ours 14, 12 and 18 of 21)"),
    ("14.23", "within-ranking agreement and per-target mean Spearman (written after the Part A2 "
     "report and its review were read)", "post hoc",
     "#### E1 Part A2 post-hoc diagnostics (not pre-specified)"),
]


def check_code() -> None:
    for rel, want in CODE.items():
        got = md5(ROOT / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")


def blocks(text: str) -> list[str]:
    return [b for b in re.split(r"^(?=#{2,3} )", text, flags=re.M)
            if not any(b.startswith(f"### {s} E3. ") for s in E3_SECTIONS)]


def sections(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for block in blocks(text):
        m = re.match(r"### 14\.(\d+) ", block)
        if m and int(m[1]) >= FIRST:
            s = f"14.{m[1]}"
            if s in found:
                sys.exit(f"ABORT: RESULTS.md holds section {s} twice")
            found[s] = block
    return found


def check(text: str, rows: list[tuple[str, str, str, str]]) -> None:
    for s, part, cls, quote in rows:
        if e3.base(cls) not in e3.CLASSES:
            sys.exit(f"ABORT: {s} {part}: class {cls!r} is not one of {e3.CLASSES}")
        if any(c in x for x in (s, part, cls, quote) for c in "|\t\n"):
            sys.exit(f"ABORT: {s} {part}: a field holds | or a tab or a newline")
    check_quotes("".join(blocks(text)), [r[3] for r in rows])
    found = sections(text)
    missing = sorted(set(found) - {r[0] for r in rows}, key=e3.key)
    if missing:
        sys.exit(f"ABORT: Paper B sections without a row: {', '.join(missing)}")
    for s, part, _, quote in rows:
        if quote not in found.get(s, ""):
            sys.exit(f"ABORT: {s} {part}: the quote is not inside section {s} of RESULTS.md")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper B task E3 labels, addendum 2 for 14.22 onward")
    ap.add_argument("--results", required=True, help="RESULTS.md")
    ap.add_argument("--out", required=True, help="prefix: writes <out>_report.md and <out>.tsv")
    a = ap.parse_args(argv)
    check_code()
    out = Path(a.out)
    rp, tp = out.with_name(out.name + "_report.md"), out.with_name(out.name + ".tsv")
    for p in (rp, tp):
        if p.exists():
            sys.exit(f"ABORT: {p} exists; choose a new --out")
    text = Path(a.results).read_text()
    check(text, ROWS)
    table = [(s, part, cls, "yes" if e3.base(cls) == "pre-specified" else "no", quote)
             for s, part, cls, quote in ROWS]
    tp.write_text("\n".join("\t".join(r) for r in
                            [("section", "part", "class", "pre_specified", "evidence"), *table])
                  + "\n")
    secs = sorted({r[0] for r in ROWS}, key=e3.key)
    L = [f"# E3 addendum 2. Pre-specified against exploratory analyses (Paper B sections "
         f"{', '.join(secs)})", "",
         "Classes of the E3 part of docs/paperB_stats_design.md, as in RESULTS.md 14.6 and 14.17, "
         "extended to these sections by docs/paperB_stats_amendment_e3_addendum2.md; each row's "
         "evidence occurs exactly once in RESULTS.md outside the E3 tables (14.6, 14.17, 14.21 and "
         f"this addendum) and lies inside its section. Input: {Path(a.results).name} "
         f"{md5(a.results)}.", "", e3.HEADER, "|---|---|---|---|---|"]
    L += [f"| {s} | {part} | {cls} | {pre} | \"{quote}\" |" for s, part, cls, pre, quote in table]
    L += ["", e3.summary(ROWS), "", f"Files: {tp.name} {md5(tp)}."]
    rp.write_text("\n".join(L) + "\n")
    print(f"wrote {rp} md5 {md5(rp)}; {tp} md5 {md5(tp)}; {len(ROWS)} rows")


if __name__ == "__main__":
    main()
