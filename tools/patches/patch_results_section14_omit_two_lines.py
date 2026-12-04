from __future__ import annotations

import hashlib
import sys
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "a4dd3719639fc060af793f03c4a4a30e"
DROP = ("5cf87397b14b82a7fdaa16a5a6dd2d53", "20ab7060ade8c73b651b8a05fcd87467")
CLAUSE = "f28635039e2191e7eb44b4050f59ff84"
CLAUSE_NEW = "D3 asks. Two qualifiers apply: on Algebra"
ANCHOR = "dfe0c3d4a1a2507af0228450cb033bcf"
NOTE = ("Two lines of the report, in 14.3 and 14.4, are kept outside the repository; every other "
        "line\nis verbatim.")


def md5(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


def once(lines: list[str], h: str) -> int:
    hits = [i for i, ln in enumerate(lines) if md5(ln) == h]
    if len(hits) != 1:
        sys.exit(f"ABORT: line {h} found {len(hits)} times; nothing written")
    return hits[0]


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if NOTE in src:
        print("skip (already applied): 14 omit two lines")
        print("md5", hashlib.md5(TARGET.read_bytes()).hexdigest(), TARGET)
        return
    if hashlib.md5(src.encode()).hexdigest() != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    lines = src.split("\n")
    drop = [once(lines, h) for h in DROP]
    for i in drop:
        if lines[i - 1] != "":
            sys.exit(f"ABORT: line {i} is not preceded by a blank line; nothing written")
    lines[once(lines, CLAUSE)] = CLAUSE_NEW
    anchor = once(lines, ANCHOR)
    gone = {j for i in drop for j in (i - 1, i)}
    out = []
    for i, ln in enumerate(lines):
        if i == anchor:
            out += [NOTE, ""]
        if i not in gone:
            out.append(ln)
    text = "\n".join(out)
    if chr(0x2014) in text:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(text, encoding="utf-8")
    print("ok: 14 omit two lines")
    print("md5", hashlib.md5(TARGET.read_bytes()).hexdigest(), TARGET)


if __name__ == "__main__":
    main()
