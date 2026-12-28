from __future__ import annotations

import argparse
import csv
import io
import os
import sys
from pathlib import Path

from scripts import c6_extract as ex

DESIGN = ("docs/paperB_vision_extension_amendment2.md", "4e53398e420c6a846115c07cad39c7d5")
SPLITS_MD5 = "2ac593dacfbf82b1e2f1c61d06d05a79"
TABLES = {("standard", "dermamnist_c"): "48de9c8af21d171a433294fa482ef7a7",
          ("standard", "aircraft"): "82745e9717ff262023835fed5214a720",
          ("standard", "dtd"): "2604809df3fa4f0daab8ebcacb947569",
          ("hetero", "dermamnist_c"): "bf99f818f19a7991a06b0b1281759a06",
          ("hetero", "aircraft"): "d7315f264e81c6f7e680f75aca60577b",
          ("hetero", "dtd"): "6b6abf8052a97bf0c7c2f154b492decb"}
CEILING_TOL = 1e-6


def mark(text: str, k: int) -> tuple[str, list[str]]:
    rd = csv.DictReader(io.StringIO(text), delimiter="\t")
    rows, hit = list(rd), []
    for r in rows:
        if r["hscore_status"] == "ok" and abs(float(r["hscore"]) - (k - 1)) < CEILING_TOL:
            r["hscore_status"] = f"not defined: H-score at its ceiling {k - 1}"
            hit.append(r["model"])
    if not hit:
        return text, hit
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=rd.fieldnames, delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue(), hit


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True, help="folder of c6x_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--splits", required=True, help="c6x_splits.tsv")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    folder, splits = Path(a.frozen), Path(a.splits)
    if not a.no_pin and ex.md5(splits) != SPLITS_MD5:
        sys.exit(f"ABORT: {splits} md5 {ex.md5(splits)}, expected {SPLITS_MD5}")
    classes = {t: len({r[2] for r in s["train"]}) for t, s in ex.read_splits(splits).items()}
    kept, new = folder / "before_amendment2", {}
    for (z, t), want in TABLES.items():
        p = folder / f"c6x_frozen_{z}_{t}.tsv"
        first = kept / p.name if (kept / p.name).is_file() else p
        if not a.no_pin and ex.md5(first) != want:
            sys.exit(f"ABORT: {first} md5 {ex.md5(first)}, expected {want}")
        text = first.read_text()
        got, hit = mark(text, classes[t])
        now = p.read_text()
        if now not in (text, got):
            sys.exit(f"ABORT: {p} is neither the scored nor the marked table")
        new[p] = (text, got, hit, now)
    print(f"design {DESIGN[0]} {DESIGN[1]}, script md5 {ex.md5(__file__)}")
    for p, (text, got, hit, now) in new.items():
        if hit and now != got:
            kept.mkdir(exist_ok=True)
            (kept / p.name).write_text(text)
            part = p.with_suffix(".part")
            part.write_text(got)
            os.replace(part, p)
        state = "no H-score at the ceiling" if not hit else (
            f"{'marked before' if now == got else 'marked'}: {', '.join(hit)}")
        print(f"{p.name} md5 {ex.md5(p)}: {state}")
    print("CEILING RULE APPLIED")


if __name__ == "__main__":
    main()
