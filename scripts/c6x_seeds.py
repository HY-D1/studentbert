from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_adapt as ad
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx

CODE = {**ad.CODE, "docs/paperB_vision_five_seeds_design.md": "788dc89bc8a583d87f07cc62ee02dca4",
        "scripts/c6x_adapt.py": "e84eb59d3cf870967cfec7203cdb0837"}
GOLD = ex.REPO / "benchmark_final/paperB_additional/vision_extension_gold.tsv"
GOLD_MD5 = "07ecaa327e1340033894ead822caf5d1"
SEEDS = (3, 4)


def check_code() -> None:
    for rel, want in CODE.items():
        got = ex.md5(ex.REPO / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")


def read_rates(path: Path, pin: bool) -> dict[tuple[str, str], float]:
    if pin and ex.md5(path) != GOLD_MD5:
        sys.exit(f"ABORT: {path} md5 {ex.md5(path)}, expected {GOLD_MD5}")
    final = ad.read_final(path)
    if {t for t, _ in final} != set(cs.ORDER):
        sys.exit(f"ABORT: {path} does not hold all of {cs.ORDER}")
    return {k: c["lr"] for k, c in final.items()}


def cases(out: Path, rates: dict[tuple[str, str], float]) -> None:
    if out.exists():
        sys.exit(f"ABORT: {out} exists; choose a new --out")
    rows = [("seeds", cs.ORDER.index(t) + 1, t, m, f"{rates[(t, m)]:g}", " ".join(map(str, SEEDS)))
            for t in cs.ORDER for m in (*ex.STANDARD, *ex.HETERO)]
    out.write_text("".join("\t".join(map(str, r)) + "\n" for r in (cs.COLS, *rows)))
    print(f"wrote {out} md5 {ex.md5(out)}: {len(rows)} jobs, {len(rows) * len(SEEDS)} runs")


def main(argv: list[str] | None = None, model_fn=ft.build_model, sources_fn=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("cases", "train"):
        p = sub.add_parser(step, allow_abbrev=False)
        p.add_argument("--gold", default=str(GOLD), help="the paperB_vision_extension.py gold table")
        p.add_argument("--out", required=True, help="cases: a new TSV; train: the runs folder")
        p.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    p.add_argument("--root", required=True, help="the data folder of the target")
    p.add_argument("--splits", required=True, help="the splits file of the target")
    p.add_argument("--target", required=True, choices=cs.ORDER)
    p.add_argument("--model", required=True, choices=(*ex.STANDARD, *ex.HETERO))
    p.add_argument("--lrs", nargs=1, required=True, help="must be the rate in the gold table")
    p.add_argument("--seeds", nargs="+", default=[str(s) for s in SEEDS])
    p.add_argument("--workers", default="8")
    a = ap.parse_args(argv)
    if not a.no_pin:
        check_code()
    rates = read_rates(Path(a.gold), not a.no_pin)
    if a.step == "cases":
        cases(Path(a.out), rates)
        return
    if float(a.lrs[0]) != rates[(a.target, a.model)]:
        sys.exit(f"ABORT: rate {a.lrs[0]}, the gold of {a.target} {a.model} has "
                 f"{rates[(a.target, a.model)]:g}")
    print(f"c6x_seeds.py md5 {ex.md5(__file__)}, gold md5 {ex.md5(a.gold)}", flush=True)
    with patch.object(ft, "SEEDS", SEEDS):
        fx.main(["--root", a.root, "--splits", a.splits, "--out", a.out, "--target", a.target,
                 "--model", a.model, "--lrs", *a.lrs, "--seeds", *a.seeds, "--workers", a.workers,
                 *(["--no-pin"] if a.no_pin else [])], model_fn=model_fn, sources_fn=sources_fn)


if __name__ == "__main__":
    main()
