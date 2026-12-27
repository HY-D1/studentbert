from __future__ import annotations

import argparse
import csv
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from scripts import c5_vision as c5
from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx
from scripts import c6x_setup_data as c6x

CODE = {**fx.CODE, **c5.CODE, "scripts/c5_vision.py": "ac64e41ecab1e4ee8db98ed67ffdf608",
        "scripts/c6x_cases.py": "4644c03f9ce14225544b25ee5c70be0a",
        "scripts/c6x_finetune.py": "7e7957c7f1d72d13a67fb0884c47fa5e"}
FROZEN_MD5 = {("hetero", "bloodmnist"): "75afefa37463cabd26800046b3b62fb6",
              ("hetero", "pets"): "2a4f91876ccbd5cb7b42aa1c259852c3",
              ("standard", "bloodmnist"): "8d48b66eb30503d6d5efd8a1276cb654",
              ("standard", "cifar100"): "063858014bc8df2df6a09d70fba9f771",
              ("standard", "eurosat"): "2591fd9eaacf8c762120c4e4124941fb",
              ("standard", "pets"): "92c15817d886738b49dfe55dd0bf493a",
              **{("hetero", t): m for t, m in c5.FROZEN_MD5.items()}}
READOUTS_MD5 = "04061e6b933b4db0fcf0570b0685e1f2"
MAX_CHECK, MAX_CHANGED = 10, 15
COLS = ("part", "runs_from", "regime", "target", "model", "lr", "below_ref_pts")


def read_final(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    for r in csv.DictReader(path.read_text().splitlines(), delimiter="\t"):
        t, m, lr = r["target"], r["model"], float(r["lr"])
        if t not in cs.ORDER or ex.zoo(m) != r["zoo"] or (t, m) in out:
            sys.exit(f"ABORT: {path} row {t} {m} is unknown, repeated or in the wrong zoo")
        if lr not in fx.rates(t, r["zoo"]) or r["below_ref"] not in ("0", "1"):
            sys.exit(f"ABORT: {path} row {t} {m} has rate {r['lr']}, below_ref {r['below_ref']}")
        out[(t, m)] = {"zoo": r["zoo"], "lr": lr, "below": r["below_ref"] == "1",
                       "deficit": float(r["ref_test"]) - float(r["gold_mean"])}
    targets = [t for t in cs.ORDER if any(k[0] == t for k in out)]
    if len(out) != len(targets) * len(ex.STANDARD + ex.HETERO) or set(fx.TARGETS["old"]) - set(targets):
        sys.exit(f"ABORT: {path} holds {len(out)} cases on {targets}, not whole targets with all "
                 "the old ones")
    return out


def adaptation_cases(final: dict, recorded: dict[tuple[str, str], float]) -> list[tuple]:
    changed = [k for k in recorded if final[k]["lr"] != recorded[k]]
    if len(changed) > MAX_CHANGED:
        sys.exit(f"ABORT: {len(changed)} changed rates, the design allows {MAX_CHANGED}")
    check, new = [], 0
    order = {t: max(0, i - len(fx.TARGETS["old"]) + 1) for i, t in enumerate(cs.ORDER)}
    for (t, m), c in sorted(final.items(), key=lambda kv: (order[kv[0][0]], -kv[1]["deficit"], kv[0])):
        if not c["below"]:
            continue
        if (t, m) in recorded:
            source = "3b" if (t, m) in changed else "14.18"
        else:
            new += 1
            source = "new" if new <= MAX_CHECK else "not run"
        check.append(("3a", source, "lpft", t, m, f"{c['lr']:g}", repr(c["deficit"])))
    return check + [("3b", "new", g, t, m, f"{final[(t, m)]['lr']:g}", repr(final[(t, m)]["deficit"]))
                    for g in c5.REGIMES for t, m in changed]


def case_list(a: argparse.Namespace) -> list[tuple]:
    return adaptation_cases(read_final(Path(a.final_gold)),
                            c5.read_gold_rates(Path(a.gold), not a.no_pin))


def cases(a: argparse.Namespace) -> None:
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; choose a new --out")
    rows = case_list(a)
    out.write_text("".join("\t".join(r) + "\n" for r in (COLS, *rows)))
    for part, source in (("3a", "new"), ("3a", "3b"), ("3a", "14.18"), ("3a", "not run"), ("3b", "new")):
        n = sum(r[:2] == (part, source) for r in rows)
        print(f"{part}, runs from {source}: {n}")
    print(f"wrote {out} md5 {ex.md5(out)}; final gold md5 {ex.md5(a.final_gold)}")


def reference_val(a: argparse.Namespace, z: str, t: str, m: str) -> float:
    old = fx.family(t) == "old"
    p = Path(a.c6_frozen) / f"c6_frozen_{z}_{t}.tsv" if old else Path(a.frozen) / f"c6x_frozen_{z}_{t}.tsv"
    if old and not a.no_pin:
        c5.check_md5(p, FROZEN_MD5[(z, t)])
    got = [r for r in csv.DictReader(p.read_text().splitlines(), delimiter="\t") if r["model"] == m]
    if len(got) != 1 or (got[0]["zoo"], got[0]["target"]) != (z, t):
        sys.exit(f"ABORT: {p} has {len(got)} rows for {m}, or is another table")
    return float(got[0]["ref_val_acc_pts"])


def readout(a: argparse.Namespace, z: str, t: str, m: str) -> tuple[Path, str]:
    if z == "hetero" and t in c5.TARGETS:
        folder, log = Path(a.c5_readouts), Path(a.c5_readouts) / "readout_log.jsonl"
        if not a.no_pin:
            c5.check_md5(log, READOUTS_MD5)
    elif fx.family(t) == "old":
        folder, log = Path(a.refits) / "readouts", Path(a.refits) / f"refit_{z}.jsonl"
    else:
        folder = Path(a.frozen) / "readouts"
        log = folder / t / f"readout_log_{z}.jsonl"
    if not log.is_file():
        sys.exit(f"ABORT: {log} missing")
    got = [r["md5"] for r in map(json.loads, log.read_text().splitlines())
           if (r["target"], r["model"]) == (t, m)]
    if len(got) != 1:
        sys.exit(f"ABORT: {log} has {len(got)} readouts for {t} {m}")
    return folder, got[0]


def all_trainable(model, regime: str) -> dict:
    if regime != "lpft":
        sys.exit(f"ABORT: {regime} is not defined for the standard zoo")
    for p in model.parameters():
        p.requires_grad_(True)
    n = sum(p.numel() for p in model.parameters())
    return {"trainable_params": n, "total_params": n, "trainable_prefixes": ["all"]}


def train(a: argparse.Namespace, model_fn, sources_fn) -> None:
    t, m, z = a.target, a.model, ex.zoo(a.model)
    lr = [float(r[5]) for r in case_list(a) if r[1:5] == ("new", a.regime, t, m)]
    if not lr:
        sys.exit(f"ABORT: {a.regime} {t} {m} is not on the list of new runs")
    val = reference_val(a, z, t, m)
    folder, head = readout(a, z, t, m) if a.regime == "lpft" else (Path(), "")
    print(f"c6x_adapt.py md5 {ex.md5(__file__)}, final gold md5 {ex.md5(a.final_gold)}, splits md5 "
          f"{ex.md5(a.splits)}", flush=True)
    ns = argparse.Namespace(no_pin=True, gold="", frozen_dir="", targets=[t], models=[m],
                            regime=a.regime, readouts=str(folder), splits=a.splits, root=a.root,
                            out=a.out, seeds=list(ft.SEEDS), workers=a.workers)
    fakes = {"read_gold_rates": lambda *_: {(t, m): lr[0]}, "read_frozen": lambda *_: {m: {"val": val}},
             "readout_md5s": lambda *_: {(t, m): head}}
    if z == "standard":
        fakes["set_trainable"] = all_trainable
    with ExitStack() as stack:
        for name, fn in fakes.items():
            stack.enter_context(patch.object(c5, name, fn))
        c5.train(ns, model_fn, sources_fn or (ex if fx.family(t) == "old" else c6x).open_sources)


def main(argv: list[str] | None = None, model_fn=ft.build_model, sources_fn=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("cases", "train"):
        p = sub.add_parser(step)
        p.add_argument("--final-gold", required=True, help="the paperB_vision_extension.py gold table")
        p.add_argument("--gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
        p.add_argument("--out", required=True, help="cases: a new TSV; train: the runs folder")
        p.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    p.add_argument("--regime", required=True, choices=c5.REGIMES)
    p.add_argument("--target", required=True, choices=cs.ORDER)
    p.add_argument("--model", required=True, choices=(*ex.STANDARD, *ex.HETERO))
    p.add_argument("--root", required=True, help="the data folder of the target")
    p.add_argument("--splits", required=True, help="the splits file of the target")
    p.add_argument("--c6-frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    p.add_argument("--frozen", required=True, help="the c6x_frozen.py score --out folder")
    p.add_argument("--c5-readouts", required=True, help="the readouts folder of 14.18")
    p.add_argument("--refits", required=True, help="the paperB_vision_resample.py refit --out folder")
    p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if not a.no_pin:
        for rel, want in CODE.items():
            c5.check_md5(ex.REPO / rel, want)
        if a.step == "train":
            c5.check_md5(Path(a.splits), fx.SPLITS_MD5[fx.family(a.target)])
    if a.step == "cases":
        cases(a)
    else:
        train(a, model_fn, sources_fn)


if __name__ == "__main__":
    main()
