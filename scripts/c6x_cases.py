from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_finetune as fx
from scripts.c6_pilot_report import PILOT

GOLD_MD5 = "b5bdd82cc27c71dd81628bf9d213e63d"
NOISY_TIES = {("bloodmnist", "vit_base_patch16_clip_224.laion2b"): 3e-5,
              ("bloodmnist", "convnext_base.clip_laion2b"): 3e-5}
ZOOS = {"standard": ex.STANDARD, "hetero": ex.HETERO}
PILOT_MODELS = tuple(m for ms in PILOT.values() for m in ms)
RERUN_TARGETS, PILOT_SEED = ("cifar100", "pets"), 42
ORDER = (*fx.TARGETS["old"], *fx.TARGETS["new"])
COLS = ("kind", "order", "target", "model", "lr", "seeds")


def read_gold(path: Path, pin: bool) -> dict[tuple[str, str], dict]:
    if pin and ex.md5(path) != GOLD_MD5:
        sys.exit(f"ABORT: {path} md5 {ex.md5(path)}, expected {GOLD_MD5}")
    out = {}
    for r in csv.DictReader(path.read_text().splitlines(), delimiter="\t"):
        z = ex.zoo(r["model"])
        val = {lr: float(r[f"val_mean_rate{i + 1}"]) for i, lr in enumerate(ft.LRS[z])}
        key, best, lr = (r["target"], r["model"]), fx.best_rate(val), float(r["lr"])
        if r["zoo"] != z or (lr != best and NOISY_TIES.get(key) != lr):
            sys.exit(f"ABORT: {path} row {r['target']} {r['model']} breaks the gold rule")
        out[key] = {"val": val, "lr": best,
                    "test_seed42": float(r["gold_seed42"]) if lr == best else None}
    want = {(t, m) for t in fx.TARGETS["old"] for ms in ZOOS.values() for m in ms}
    if set(out) != want:
        sys.exit(f"ABORT: {path} holds {len(out)} cases, expected {len(want)}")
    return out


def read_record(p: Path, kept_pilot: bool = False) -> dict:
    r = json.loads(p.read_text())
    if p.parts[-3:] != (r["target"], r["model"], f"lr{r['lr']:g}_seed{r['seed']}.json"):
        sys.exit(f"ABORT: {p} holds the record of {r['target']} {r['model']} {r['lr']:g} "
                 f"seed {r['seed']}")
    if r.get("script_md5") != fx.CODE["scripts/c6_finetune.py"] and not (
            kept_pilot and "script_md5" not in r):
        sys.exit(f"ABORT: {p} script_md5 {r.get('script_md5')}")
    npz = p.with_suffix(".npz")
    if ex.md5(npz) != r["preds_md5"]:
        sys.exit(f"ABORT: {npz} md5 differs from its record")
    with np.load(npz) as z:
        for s in ("val", "test"):
            y = z[f"{s}_labels"]
            if len(y) != r[f"n_{s}"] or r[f"{s}_acc_pts"] != 100.0 * float(
                    (z[f"{s}_preds"] == y).mean()):
                sys.exit(f"ABORT: {p} {s} accuracy or count differs from its predictions")
        r["labels"] = {s: z[f"{s}_labels"].tolist() for s in ("val", "test")}
    return r


def load_records(root: Path, targets: tuple[str, ...]) -> dict[tuple, dict]:
    out = {}
    for t in targets:
        for p in sorted((root / t).glob("*/lr*_seed*.json")):
            if not p.name.endswith(".part.json"):
                r = read_record(p)
                out[(t, r["model"], float(r["lr"]), int(r["seed"]))] = r
    return out


def val_means(recs: dict, gold: dict, t: str, m: str) -> dict[float, float]:
    val = dict(gold[(t, m)]["val"]) if fx.family(t) == "old" else {}
    for lr in fx.rates(t, ex.zoo(m)):
        got = [recs[(t, m, lr, s)]["val_acc_pts"] for s in ft.SEEDS if (t, m, lr, s) in recs]
        if len(got) == len(ft.SEEDS):
            val[lr] = sum(got) / len(got)
    return val


def cases(kind: str, targets: tuple[str, ...], gold: dict, recs: dict) -> list[tuple]:
    out = []
    for t in sorted(targets, key=ORDER.index):
        for m in (*ex.STANDARD, *ex.HETERO):
            if kind != "campaign" and m not in PILOT_MODELS:
                continue
            seeds = ft.SEEDS if kind == "campaign" else (PILOT_SEED,)
            lrs = ([gold[(t, m)]["lr"]] if kind == "rerun"
                   else fx.GRIDS["new"][ex.zoo(m)] if kind == "pilot"
                   else fx.next_rates(t, ex.zoo(m), val_means(recs, gold, t, m)))
            out += [(kind, ORDER.index(t) + 1, t, m, f"{lr:g}", " ".join(map(str, seeds)))
                    for lr in lrs]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("rerun", "pilot", "campaign"))
    ap.add_argument("--targets", nargs="+", choices=ORDER, required=True)
    ap.add_argument("--gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
    ap.add_argument("--runs", required=True, help="the c6x_finetune.py --out folder")
    ap.add_argument("--out", required=True, help="output TSV for gen_c6x.sh")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    if Path(a.out).exists():
        sys.exit(f"ABORT: {a.out} exists; choose a new --out")
    allowed = {"rerun": RERUN_TARGETS, "pilot": fx.TARGETS["new"], "campaign": ORDER}[a.kind]
    if set(a.targets) - set(allowed):
        sys.exit(f"ABORT: {a.kind} targets {a.targets} are not all in {allowed}")
    if not a.no_pin:
        fx.check_code()
    gold = read_gold(Path(a.gold), not a.no_pin)
    recs = load_records(Path(a.runs), tuple(a.targets)) if a.kind == "campaign" else {}
    rows = cases(a.kind, tuple(a.targets), gold, recs)
    with Path(a.out).open("w") as fh:
        fh.writelines("\t".join(map(str, r)) + "\n" for r in (COLS, *rows))
    for t in sorted(a.targets, key=ORDER.index):
        mine = [r for r in rows if r[2] == t]
        print(f"{t}: {len(mine)} jobs for {len({r[3] for r in mine})} models, at most "
              f"{sum(len(r[5].split()) for r in mine)} runs; records read "
              f"{sum(k[0] == t for k in recs)}")
    print(f"wrote {a.out} md5 {ex.md5(a.out)}: {len(rows)} jobs")


if __name__ == "__main__":
    main()
