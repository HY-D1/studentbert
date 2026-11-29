from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

from tools import compare_ft_epochs as cf

ENV = ("torch", "transformers", "gpu")
BIG = 0.05


def collapsed(r: dict) -> bool:
    return any(abs(e["val_acc"] - r["val_majority"]) < 1e-12 for e in r["epochs"][:cf.OVERLAP])


def pair(new: dict, old: dict, epochs: int) -> dict:
    cf.compare(new, old, epochs)
    gaps = [abs(a["val_acc"] - b["val_acc"])
            for a, b in zip(new["epochs"][:cf.OVERLAP], old["epochs"][:cf.OVERLAP], strict=True)]
    row = {"model": new["model"], "task": new["task"], "pooling": new["pooling"],
           "seed": new["seed"], "gap1": gaps[0], "gap2": gaps[1], "gap3": gaps[2],
           "gap_max": max(gaps),
           "loss1_diff": abs(new["epochs"][0]["train_loss"] - old["epochs"][0]["train_loss"]),
           "maj_old": old["val_majority"], "maj_new": new["val_majority"],
           "collapsed_old": collapsed(old), "collapsed_new": collapsed(new)}
    for k in ENV:
        row[f"{k}_old"], row[f"{k}_new"] = old.get(k, ""), new.get(k, "")
    return row


def load(groups: list[tuple[str, str]], expect: int, epochs: int) -> list[dict]:
    rows = []
    for new_s, old_s in groups:
        new_dir, old_dir = Path(new_s), Path(old_s)
        files = sorted(new_dir.glob("*/*.json"))
        if len(files) != expect:
            sys.exit(f"ABORT: {len(files)} runs in {new_dir}, expected {expect}")
        for f in files:
            old = old_dir / f.relative_to(new_dir)
            if not old.is_file():
                sys.exit(f"ABORT: no recorded run {old}")
            try:
                r = pair(json.loads(f.read_text()), json.loads(old.read_text()), epochs)
            except (ValueError, KeyError) as e:
                sys.exit(f"ABORT: {f}: {e!r}")
            rows.append({"group": new_dir.name, **r})
    return rows


def report(rows: list[dict]) -> list[str]:
    n = len(rows)
    L = [f"Pairs: {n}.", "", "Environment (old run -> new run):"]
    for k in ENV:
        diff = sum(r[f"{k}_old"] != r[f"{k}_new"] for r in rows)
        old = sorted({r[f"{k}_old"] for r in rows})
        new = sorted({r[f"{k}_new"] for r in rows})
        L.append(f"- {k}: differs in {diff} of {n}; old {old}; new {new}")
    L += ["", f"val_majority differs in {sum(r['maj_old'] != r['maj_new'] for r in rows)} of {n}.",
          "", "| epoch | median gap | largest gap | pairs with gap 0 |", "|---|---|---|---|"]
    for e in (1, 2, 3):
        g = [r[f"gap{e}"] for r in rows]
        L.append(f"| {e} | {st.median(g):.4f} | {max(g):.4f} | {sum(x == 0 for x in g)} |")
    drift = sum(r["gap1"] == 0 and r["gap3"] > 0 for r in rows)
    big = [r for r in rows if r["gap_max"] > BIG]
    one = sum(r["collapsed_old"] != r["collapsed_new"] for r in big)
    L += ["", f"Pairs equal at epoch 1 but not at epoch 3: {drift} of {n}.",
          f"Pairs with a gap above {BIG}: {len(big)}; of these, exactly one run collapsed "
          f"(validation accuracy equal to val_majority) in {one}.", ""]
    for key in ("model", "task"):
        L += [f"| {key} | pairs | identical in epochs 1 to 3 | gap above {BIG} |",
              "|---|---|---|---|"]
        by = collections.defaultdict(list)
        for r in rows:
            by[r[key]].append(r)
        for k, rs in sorted(by.items()):
            L.append(f"| {k} | {len(rs)} | {sum(r['gap_max'] == 0 for r in rs)} | "
                     f"{sum(r['gap_max'] > BIG for r in rs)} |")
        L.append("")
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("NEW", "OLD"))
    ap.add_argument("--expect", type=int, required=True, help="runs expected in each NEW folder")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = load(a.pair, a.expect, a.epochs)
    out = Path(a.out)
    tsv = out.with_name(out.name + ".tsv")
    with tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    L = report(rows) + [f"Files: {tsv.name} {hashlib.md5(tsv.read_bytes()).hexdigest()}"]
    rp = out.with_name(out.name + "_report.md")
    rp.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
