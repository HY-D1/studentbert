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
        "docs/paperB_stats_amendment_e3_addendum.md": "cccbf8be1fa418ce800b56810d32fce7"}
FIRST = 18
E3_SECTIONS = ("14.6", "14.17", "14.21")

ROWS = [
    ("14.18", "vision regimes, outcomes and reading (amendment 1 before any B or LP-FT run)",
     "pre-specified (amendment after 14.14 and 14.16 were recorded, before any B or LP-FT run)",
     "tests followed in commit 2a16d29. Evidence class: the regimes and the reading are "
     "pre-specified;"),
    ("14.18", "LP-FT comparisons and mean accuracies (no reading rule)", "descriptive",
     "reading rule; the design's hypothesis placed it between P and F, which holds for the shift "
     "on"),
    ("14.19", "Part B scores, outcomes 1 to 3 and reading (amendments 1 and 2)",
     "pre-specified (amendments before any NLEEP or PARC score on vision features)",
     "raises NameError. Code and tests: commit 2287c0e, before the run. Evidence class: "
     "pre-specified;"),
    ("14.19", "context of the repository NLEEP failures (training size, PCA dimension)",
     "descriptive",
     "(columns n_train and info, descriptive): the training sets hold 10,000 (cifar100) and 2,944 "
     "(pets)"),
    ("14.20", "D1 and D2 on the C4 tuned gold, C5 on knowledge tracing and C6",
     "descriptive (procedure fixed in docs/ before the script, on recorded results)",
     "Evidence class: a pre-specified procedure on results already recorded, so descriptive. "
     "Every"),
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
    ap = argparse.ArgumentParser(description="Paper B task E3 labels, addendum for 14.18 onward")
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
    L = [f"# E3 addendum. Pre-specified against exploratory analyses (Paper B sections "
         f"{', '.join(secs)})", "",
         "Classes of the E3 part of docs/paperB_stats_design.md, as in RESULTS.md 14.6 and 14.17, "
         "extended to these sections by docs/paperB_stats_amendment_e3_addendum.md; each row's "
         "evidence occurs exactly once in RESULTS.md outside the E3 tables (14.6, 14.17 and this "
         f"addendum) and lies inside its section. Input: {Path(a.results).name} "
         f"{md5(a.results)}.", "", e3.HEADER, "|---|---|---|---|---|"]
    L += [f"| {s} | {part} | {cls} | {pre} | \"{quote}\" |" for s, part, cls, pre, quote in table]
    L += ["", e3.summary(ROWS), "", f"Files: {tp.name} {md5(tp)}."]
    rp.write_text("\n".join(L) + "\n")
    print(f"wrote {rp} md5 {md5(rp)}; {tp} md5 {md5(tp)}; {len(ROWS)} rows")


if __name__ == "__main__":
    main()
