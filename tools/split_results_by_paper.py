"""Split RESULTS.md by paper, verbatim, without changing it (Prof. Hazra, Nov 2026).

RESULTS.md stays the single record: its sections are cited by md5 and pinned by the paper asset
scripts, so they are never moved or relabelled. This script copies each section, unchanged, into
one of four derived files, by the explicit table below, and writes an index of what went where:

  PAPER_B_RESULTS.md  original reliable-transfer results, estimator comparisons, reversal
                      pipeline, NLP cross-check, fresh-seed validation, warning signal, PARC
                      (12.3 to 12.21, 12.32, 13, 13.1, 14 and its subsections, 15.1, 15.6)
  PAPER_C_RESULTS.md  trajectories, compute, Quick-Tune, multi-fidelity and selective trust
                      (12.22 to 12.31, 15.2, 15.7, and later 12.x by their entry)
  SHARED_RESULTS.md   methods, datasets and the transfer benchmark both papers rest on
                      (0, 0.1, 12, 12.1, 12.33, 15, 15.3, 15.5)
  OTHER_RESULTS.md    sections of the other papers (Paper A, LAK, the TLT paper; 1 to 11, 12.2,
                      15.4, 15.8)

It stops if any section is unassigned or assigned twice, or if the sections do not reassemble
RESULTS.md byte for byte, so a new section must be given a paper before the files can be rebuilt.

  python tools/split_results_by_paper.py --results RESULTS.md --out .
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

FILES = {"B": "PAPER_B_RESULTS.md", "C": "PAPER_C_RESULTS.md", "S": "SHARED_RESULTS.md",
         "O": "OTHER_RESULTS.md"}
TITLES = {"B": "Paper B: reliable transfer guidance (estimators, warning signal, fresh-seed "
               "validation)",
          "C": "Paper C: trajectories, compute, Quick-Tune, multi-fidelity and selective trust",
          "S": "Shared by Papers B and C: methods, datasets and the transfer benchmark",
          "O": "Other papers (Paper A, LAK, TLT): sections outside Papers B and C"}
# Section number (from its heading) -> paper. "head" is the text before the first heading.
ASSIGN = {"head": "S", "0": "S", "0.1": "S",
          "1": "O", "1.1": "O", "2": "O", "2.1": "O", "2.2": "O", "3": "O", "3.1": "O",
          "3.2": "O", "3.3": "O", "4": "O", "5": "O", "6": "O", "6.1": "O", "6.2": "O",
          "7": "O", "8": "O", "8.1": "O", "8.2": "O", "9": "O", "10": "O", "11": "O",
          "11.1": "O", "12": "S", "12.1": "S", "12.2": "O",
          **{f"12.{i}": "B" for i in range(3, 22)},
          **{f"12.{i}": "C" for i in range(22, 32)}, "12.32": "B", "12.33": "S", "12.34": "C",
          "13": "B", "13.1": "B", "14": "B", **{f"14.{i}": "B" for i in range(1, 25)},
          "15": "S", "15.1": "B", "15.2": "C", "15.3": "S", "15.4": "O",
          "15.5": "S", "15.6": "B", "15.7": "C", "15.8": "O", "15.9": "B", "15.10": "S",
          "15.11": "O", "15.12": "O", "15.13": "O", "15.14": "O", "15.15": "O",
          "15.16": "O", "15.17": "S", "15.18": "B", "15.19": "B", "15.20": "C",
          "15.21": "O", "15.22": "O"}
HEADING = re.compile(r"^(#{2,3}) (\d+(?:\.\d+)?)[. ]", re.M)
MISLEVELLED = re.compile(r"^(?:# \d|#+ \d+\.\d+[. ])")


def md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def sections(text: str) -> list[tuple[str, str]]:
    starts = [(m.start(), m.group(2)) for m in HEADING.finditer(text)]
    out = [("head", text[:starts[0][0]])] if starts and starts[0][0] > 0 else []
    for i, (pos, num) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        out.append((num, text[pos:end]))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    src = Path(a.results)
    raw = src.read_bytes()
    text = raw.decode("utf-8")
    loose = [ln for ln in text.splitlines()
             if re.match(r"#{2,3} ", ln) and not HEADING.match(ln)]
    if loose:
        sys.exit(f"ABORT: headings without a section number {loose}; nothing written")
    mislevelled = [ln for ln in text.splitlines()
                   if MISLEVELLED.match(ln) and not HEADING.match(ln)]
    if mislevelled:
        sys.exit(f"ABORT: section numbers outside a ## or ### heading {mislevelled}; "
                 "nothing written")
    secs = sections(text)
    nums = [n for n, _ in secs]
    dup = sorted({n for n in nums if nums.count(n) > 1})
    unassigned = [n for n in nums if n not in ASSIGN]
    unused = sorted(set(ASSIGN) - set(nums))
    if dup or unassigned or unused:
        sys.exit(f"ABORT: duplicate sections {dup}, unassigned {unassigned}, "
                 f"assigned but absent {unused}; nothing written")
    if "".join(body for _, body in secs) != text:
        sys.exit("ABORT: the sections do not reassemble RESULTS.md; nothing written")
    src_md5 = md5(raw)
    out_dir = Path(a.out)
    index = []
    for key, name in FILES.items():
        part = [(n, b) for n, b in secs if ASSIGN[n] == key]
        hdr = [f"# {TITLES[key]}", "",
               f"Generated from RESULTS.md (md5 {src_md5}) by tools/split_results_by_paper.py. "
               "Do not edit: RESULTS.md stays the record, and every section below is copied from "
               "it unchanged. Sections, with the md5 of their text:", ""]
        hdr += [f"- {n}: {md5(b.encode('utf-8'))}" for n, b in part]
        body = "\n".join(hdr) + "\n\n---\n\n" + "".join(b for _, b in part)
        path = out_dir / name
        path.write_text(body, encoding="utf-8")
        index.append(f"{name}: {len(part)} sections, md5 {md5(path.read_bytes())}")
        print(f"{name}: sections {', '.join(n for n, _ in part)}")
    print(f"source RESULTS.md md5 {src_md5}")
    print("\n".join(index))


if __name__ == "__main__":
    main()
