from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from analysis import paperB_stats as pb
from scripts import c5_vision as c5
from scripts import c6_extract as ex
from scripts import c6_score as sc
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx

DESIGN = "docs/paperB_seed_noise_and_checks_design.md"
CODE = {**fx.CODE, **cv.CODE, **sn.CODE,
        "analysis/paperB_seed_noise.py": "a9f254f845608d488ff4c9b55748032f",
        "scripts/c5_vision.py": "ac64e41ecab1e4ee8db98ed67ffdf608",
        "scripts/c6x_cases.py": "4644c03f9ce14225544b25ee5c70be0a",
        "scripts/c6x_finetune.py": "7e7957c7f1d72d13a67fb0884c47fa5e"}
DRAWS, MAX_DIFF = 1000, 2
ESTS = sn.ESTS


def refit_one(z: dict, row: dict, what: str) -> tuple[dict, dict]:
    fit = c5.fit_readout(z, float(row["ref_C"]))
    if not fit["fold_err"] <= c5.FOLD_RTOL:
        sys.exit(f"ABORT: {what} folded readout differs from sklearn by {fit['fold_err']}")
    arrays, diff = {"W": fit["W"], "b": fit["b"]}, {}
    for s in ("val", "test"):
        y = z[f"{s}_labels"]
        p = (z[f"{s}_features"].astype(np.float64) @ fit["W"].T + fit["b"]).argmax(1)
        got = int((p == y).sum())
        if got != round(fit[s] * len(y) / 100):
            sys.exit(f"ABORT: {what} {s} accuracy of the folded readout differs from sklearn")
        diff[s] = got - round(float(row[f"ref_{s}_acc_pts"]) * len(y) / 100)
        arrays |= {f"{s}_preds": p, f"{s}_labels": y}
    if max(map(abs, diff.values())) > MAX_DIFF:
        sys.exit(f"ABORT: {what} refit differs from the record by {diff} correct images, more than "
                 f"{MAX_DIFF}")
    return arrays, diff


def refit(a: argparse.Namespace) -> None:
    out, logged = Path(a.out), sc.logged_md5s(Path(a.features))
    log = out / f"refit_{a.zoo}.jsonl"
    if log.exists():
        sys.exit(f"ABORT: {log} exists; choose a new --out")
    rows = []
    for t in a.targets:
        table = Path(a.frozen) / f"c6_frozen_{a.zoo}_{t}.tsv"
        if not a.no_pin and ex.md5(table) != cv.FROZEN_MD5[(a.zoo, t)]:
            sys.exit(f"ABORT: {table} md5 {ex.md5(table)}")
        for r in pb.read_tsv(str(table)):
            m, f = r["model"], Path(a.features) / t / f"{r['model']}.npz"
            if not ex.md5(f) == logged.get((t, m)) == r["features_md5"]:
                sys.exit(f"ABORT: {f} is not the feature file of {table}")
            with np.load(f) as npz:
                z = {k: npz[k] for k in npz.files}
            arrays, diff = refit_one(z, r, f"{t} {m}")
            dst = out / "readouts" / t / f"{m}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dst, **arrays)
            rows.append({"target": t, "model": m, "C": float(r["ref_C"]), "val_diff": diff["val"],
                         "test_diff": diff["test"], "md5": ex.md5(dst)})
            print(f"{t} {m}: correct images, refit minus record: validation {diff['val']:+d}, "
                  f"test {diff['test']:+d}", flush=True)
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"REFIT DONE: {len(rows)} readouts, {sum(r['val_diff'] != 0 or r['test_diff'] != 0 for r in rows)} "
          f"with a difference; {log} md5 {ex.md5(log)}")


def readout_folder(a: argparse.Namespace, t: str) -> Path:
    return Path(a.refits if fx.family(t) == "old" else a.frozen)


def readout_log(folder: Path, t: str, zoo: str) -> Path:
    p = folder / "readouts" / t / f"readout_log_{zoo}.jsonl"
    p = p if p.is_file() else folder / f"refit_{zoo}.jsonl"
    if not p.is_file():
        sys.exit(f"ABORT: no readout log for {zoo} {t} in {folder}")
    return p


def readout_md5s(p: Path, t: str) -> dict:
    return {r["model"]: r["md5"] for r in map(json.loads, p.read_text().splitlines())
            if r["target"] == t}


def correct_images(a: argparse.Namespace, zoo: str, t: str, rows: list[dict]) -> dict:
    folder = readout_folder(a, t)
    md5s = readout_md5s(readout_log(folder, t, zoo), t)
    ref, tuned, labels = [], [], None
    for r in rows:
        m, lr = r["model"], float(r["lr"])
        f = folder / "readouts" / t / f"{m}.npz"
        if ex.md5(f) != md5s.get(m):
            sys.exit(f"ABORT: {f} md5 differs from its log")
        with np.load(f) as z:
            y = z["test_labels"]
            ref.append(z["test_preds"] == y)
        labels = y if labels is None else labels
        old = fx.family(t) == "old" and lr in fx.GRIDS["old"][zoo]
        count = np.zeros(len(y))
        for s in cv.SEEDS:
            p = Path(a.c6_runs if old else a.runs) / t / m / f"lr{lr:g}_seed{s}.json"
            rec = cs.read_record(p, kept_pilot=old)
            if abs(rec["test_acc_pts"] - float(r[f"gold_seed{s}"])) > 1e-9:
                sys.exit(f"ABORT: {p} test accuracy differs from the gold table")
            with np.load(p.with_suffix(".npz")) as z:
                if not (np.array_equal(y, labels) and np.array_equal(z["test_labels"], labels)):
                    sys.exit(f"ABORT: {t} {m} test labels differ between the predictions")
                count += z["test_preds"] == labels
        tuned.append(count)
    return {"ref": np.array(ref, float), "tuned": np.array(tuned), "n": len(labels)}


def draw_counts(n: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    return np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(draws)], axis=1)


def gaps(units: np.ndarray, ref: np.ndarray, tuned: np.ndarray) -> np.ndarray:
    return (sn.unit_ranks(ref.T) - sn.unit_ranks(tuned.T)) @ units


def interval(x: np.ndarray) -> tuple[float, float]:
    return tuple(float(v) for v in np.quantile(x, (0.025, 0.975)))


def resample(a: argparse.Namespace) -> None:
    md, tsv = sn.new_file(a.out, ".md"), sn.new_file(a.out, ".tsv")
    targets = [*sn.OLD_TARGETS, *a.new_targets]
    if len(set(targets)) != len(targets):
        sys.exit(f"ABORT: --new-targets repeats a target: {a.new_targets}")
    gold = pb.read_tsv(a.final_gold)
    if {r["target"] for r in gold} != set(targets):
        sys.exit(f"ABORT: {a.final_gold} does not cover exactly {targets}")
    frozen = cv.load_frozen(Path(a.c6_frozen), not a.no_pin)
    frozen |= {(z, t): sn.new_cell(a.frozen, z, t) for z in cv.ZOOS for t in a.new_targets}
    files = [Path(a.final_gold), *(Path(a.frozen) / f"c6x_frozen_{z}_{t}.tsv" for z in cv.ZOOS
                                   for t in a.new_targets),
             *(readout_log(readout_folder(a, t), t, z) for t in targets for z in cv.ZOOS)]
    inputs = {f"{p.parent.name}/{p.name}": pb.md5(p) for p in files}
    rng = np.random.default_rng(0)
    rows, per = [], {}
    for t in targets:
        data, w = {}, None
        for z, ms in cv.ZOOS.items():
            by = {r["model"]: r for r in gold if (r["zoo"], r["target"]) == (z, t)}
            if set(by) != set(ms):
                sys.exit(f"ABORT: {a.final_gold} {z} {t} models differ from the zoo")
            data[z] = correct_images(a, z, t, [by[m] for m in ms])
        if len({d["n"] for d in data.values()}) != 1:
            sys.exit(f"ABORT: {t} test images differ between the zoos")
        w = draw_counts(data["hetero"]["n"], a.draws, rng)
        for z, d in data.items():
            for e in ESTS:
                x = np.array([frozen[(z, t)][m][e] for m in cv.ZOOS[z]])
                row = {"zoo": z, "target": t, "estimator": e, "test_images": d["n"],
                       "gap": math.nan, "lo": math.nan, "hi": math.nan, "undefined": 0}
                if np.isfinite(x).all():
                    u = sn.unit_ranks(x)
                    real = float(gaps(u, d["ref"].sum(1, keepdims=True),
                                      d["tuned"].sum(1, keepdims=True))[0])
                    g = gaps(u, d["ref"] @ w, d["tuned"] @ w)
                    row |= dict(zip(("gap", "lo", "hi"), (real, *interval(g)), strict=True))
                    per.setdefault((z, e), []).append((real, g))
                else:
                    row["undefined"] = 1
                rows.append(row)
        print(f"{t}: {data['hetero']['n']} test images, {a.draws} draws", flush=True)
    for (z, e), v in per.items():
        mean = np.mean([g for _, g in v], axis=0)
        rows.append({"zoo": z, "target": f"mean over {len(v)} targets", "estimator": e,
                     "test_images": "", "gap": math.fsum(r for r, _ in v) / len(v),
                     **dict(zip(("lo", "hi"), interval(mean), strict=True)), "undefined": 0})
    with tsv.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        wr.writeheader()
        wr.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    q4 = functools.partial(pb.q, places="0.0001", sign=True)
    L = ["# Paper B experiment 5e: resampling the vision test images", "",
         f"Design {DESIGN} {CODE[DESIGN]}. Script md5 {pb.md5(__file__)}. "
         f"{a.draws} draws, numpy default_rng(0); the same images for every "
         "model of a target. Interval: 2.5 and 97.5 percentiles. It covers noise from the test images, "
         "not from seeds or from the choice of targets.", "",
         "Inputs: " + ", ".join(f"{k} {v}" for k, v in inputs.items()) + ".", "",
         "| zoo | target | estimator | test images | gap [95% interval] |", "|---|---|---|---|---|"]
    L += [f"| {r['zoo']} | {r['target']} | {r['estimator']} | {r['test_images']} | "
          + ("score not defined |" if r["undefined"] else
             f"{q4(r['gap'])} [{q4(r['lo'])}, {q4(r['hi'])}] |") for r in rows]
    L += ["", f"Table md5 {pb.md5(tsv)}."]
    md.write_text("\n".join(L) + "\n")
    print(md.read_text())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    f = sub.add_parser("refit")
    f.add_argument("--features", required=True, help="C6 features folder of one zoo")
    f.add_argument("--frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    f.add_argument("--zoo", required=True, choices=tuple(cv.ZOOS))
    f.add_argument("--targets", nargs="+", default=list(sn.OLD_TARGETS), choices=sn.OLD_TARGETS)
    r = sub.add_parser("resample")
    r.add_argument("--final-gold", required=True)
    r.add_argument("--c6-frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    r.add_argument("--frozen", required=True, help="the c6x_frozen.py score --out folder")
    r.add_argument("--refits", required=True, help="the refit --out folder")
    r.add_argument("--c6-runs", required=True)
    r.add_argument("--runs", required=True, help="the c6x_finetune.py --out folder")
    r.add_argument("--new-targets", nargs="+", required=True, choices=sn.NEW_TARGETS)
    r.add_argument("--draws", type=int, default=DRAWS)
    for p in (f, r):
        p.add_argument("--out", required=True)
        p.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    if not a.no_pin:
        for rel, want in CODE.items():
            if ex.md5(ex.REPO / rel) != want:
                sys.exit(f"ABORT: {rel} md5 {ex.md5(ex.REPO / rel)}, expected {want}")
        if a.step == "resample" and a.draws != DRAWS:
            sys.exit(f"ABORT: the design asks for {DRAWS} draws")
    {"refit": refit, "resample": resample}[a.step](a)


if __name__ == "__main__":
    main()
