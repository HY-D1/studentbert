from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

from tools import compare_ft_epochs as cf

TSV_MD5 = "cf318c68a1ae06a1f72739fda71cc5ee"
ENV = ("torch", "transformers", "gpu")
NAMES = {0: "neither", 1: "earlier run", 2: "rerun", 3: "both"}


def gaps(row: dict) -> list[float]:
    return [float(row[f"gap{e}"]) for e in range(1, cf.OVERLAP + 1)]


def top(rows: list[dict], n: int) -> list[dict]:
    key = ("task", "model", "pooling", "seed")
    return sorted(rows, key=lambda r: (-max(gaps(r)), *(r[k] for k in key)))[:n]


def at_share(run: dict, epoch: int) -> bool:
    return abs(run["epochs"][epoch - 1]["val_acc"] - run["val_majority"]) < 1e-12


def label(old: bool, new: bool) -> str:
    return NAMES[old + 2 * new]


def describe(row: dict, dirs: dict[str, tuple[Path, Path]], epochs: int) -> dict:
    name = f"{row['model'].replace('/', '__')}_{row['pooling']}_s{row['seed']}.json"
    new_dir, old_dir = dirs[row["group"]]
    new = json.loads((new_dir / row["task"] / name).read_text())
    old = json.loads((old_dir / row["task"] / name).read_text())
    cf.compare(new, old, epochs)
    g = gaps(row)
    for e in range(1, cf.OVERLAP + 1):
        d = abs(new["epochs"][e - 1]["val_acc"] - old["epochs"][e - 1]["val_acc"])
        if abs(d - g[e - 1]) > 1e-12:
            sys.exit(f"ABORT: {name} {row['task']}: gap {d} at epoch {e}, recorded {g[e - 1]}")
    ep = g.index(max(g)) + 1
    span = range(1, cf.OVERLAP + 1)
    return {"task": row["task"], "model": row["model"], "pooling": row["pooling"],
            "seed": row["seed"], "epoch": ep, "gap": max(g),
            "acc_old": old["epochs"][ep - 1]["val_acc"],
            "acc_new": new["epochs"][ep - 1]["val_acc"], "share": new["val_majority"],
            "at_epoch": label(at_share(old, ep), at_share(new, ep)),
            "any_epoch": label(any(at_share(old, e) for e in span),
                               any(at_share(new, e) for e in span)),
            "env_differs": [k for k in ENV if old.get(k) != new.get(k)]}


def report(rows: list[dict], total: int) -> list[str]:
    L = [f"# The {len(rows)} runs with the largest differences between the two NLP campaigns", "",
         f"Of {total} pairs (earlier 3-epoch run, 10-epoch rerun). Gap: the largest difference in "
         "validation accuracy at epochs 1 to 3, in points, and its epoch. One class: the run's "
         "accuracy equals the share of the largest class; predictions were not saved, so this is "
         "the sign of a run that predicts one class, not a proof.", "",
         "| # | task | encoder | pooling | seed | epoch | gap | earlier run | rerun | largest class "
         "| one class at that epoch | one class at any of epochs 1 to 3 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        L.append(f"| {i} | {r['task']} | {r['model']} | {r['pooling']} | {r['seed']} | "
                 f"{r['epoch']} | {100 * r['gap']:.2f} | {100 * r['acc_old']:.2f} | "
                 f"{100 * r['acc_new']:.2f} | {100 * r['share']:.2f} | {r['at_epoch']} | "
                 f"{r['any_epoch']} |")
    L.append("")
    for k in ("task", "model", "pooling", "seed", "epoch", "at_epoch", "any_epoch"):
        c = collections.Counter(r[k] for r in rows)
        L.append(f"- {k}: " + ", ".join(f"{v} {n}" for v, n in
                                        sorted(c.items(), key=lambda x: (-x[1], str(x[0])))))
    L += ["", "Checked equal in every listed pair: " + ", ".join(cf.SAME) + ".",
          f"Pairs that differ in {', '.join(ENV)}: {sum(bool(r['env_differs']) for r in rows)} of "
          f"{len(rows)}.",
          "Data order: drawn from a generator seeded with the run's seed "
          "(scripts/task4_early_ft.py), so equal by the code; the order itself was not saved."]
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("NEW", "OLD"))
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pin")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists")
    raw = Path(a.tsv).read_bytes()
    got = hashlib.md5(raw).hexdigest()
    if got != TSV_MD5 and not a.no_pin:
        sys.exit(f"ABORT: {a.tsv} md5 {got}, expected {TSV_MD5}")
    rows = list(csv.DictReader(raw.decode().splitlines(), delimiter="\t"))
    dirs = {Path(n).name: (Path(n), Path(o)) for n, o in a.pair}
    missing = {r["group"] for r in rows} - set(dirs)
    if missing:
        sys.exit(f"ABORT: no --pair for {sorted(missing)}")
    try:
        picked = [describe(r, dirs, a.epochs) for r in top(rows, a.top)]
    except (ValueError, KeyError, OSError) as e:
        sys.exit(f"ABORT: {e!r}")
    L = report(picked, len(rows)) + ["", f"Input: {Path(a.tsv).name} {got}"]
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {out.name} md5 {hashlib.md5(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
