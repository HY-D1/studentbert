from __future__ import annotations

import argparse
import collections
import csv
import functools
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from analysis.kt_finetune_cost import seconds
from scripts import task4_early_ft as tf
from src.rounding import round_half_up
from tools import ft_rerun_top as top

PINS = {"executions.tsv": "92a3e5250b50727f911fe6f09d4b225b",
        "kt_finetune_cost.tsv": "8d48cdbf826faab22a1cccce4fd81d89",
        "ft_rerun_gap.tsv": top.TSV_MD5}
N_TOP, RUNS, PAIRS = 20, 336, 630
LABELS = {"mnli": ("entailment", "neutral", "contradiction"),
          "qnli": ("entailment", "not_entailment"), "rte": ("entailment", "not_entailment")}


def read(p: Path, skip: bool) -> tuple[list[dict], str]:
    raw = p.read_bytes()
    h = hashlib.md5(raw).hexdigest()
    if h != PINS[p.name] and not skip:
        sys.exit(f"ABORT: {p} md5 {h}, expected {PINS[p.name]}")
    return list(csv.DictReader(raw.decode().splitlines(), delimiter="\t")), f"{p.name} {h}"


def manifest(d: Path) -> str:
    files = sorted(d.glob("*/*.json"))
    lines = [f"{hashlib.md5(p.read_bytes()).hexdigest()}  {p.relative_to(d)}\n" for p in files]
    return f"{d.name} {len(files)} files {hashlib.md5(''.join(lines).encode()).hexdigest()}"


def kt_runs(rows: list[dict]) -> dict[tuple, list[dict]]:
    out = collections.defaultdict(list)
    for r in rows:
        if (r["track"] == "B" and r["task"] == "kt" and r["valid_for_primary_analysis"] == "yes"
                and r["config_epochs"] == "20" and r["budget"] in ("n3000", "full_split")
                and r["elapsed"]):
            out[(r["target_dataset"], r["candidate"], r["finetune_seed"])].append(r)
    return out


def part_a(rows: list[dict], cost: list[dict], models: Path) -> list[str]:
    runs = kt_runs(rows)
    hours = collections.defaultdict(float)
    for (target, _, _), rs in runs.items():
        jobs = {r["slurm_job_id"]: seconds(r["elapsed"]) for r in rs}
        hours[target] += sum(jobs.values()) / 3600
    for r in cost:
        if abs(hours[r["target"]] - float(r["total_gpu_hours"])) > 1e-9:
            sys.exit(f"ABORT: {r['target']}: {hours[r['target']]} GPU hours, recorded "
                     f"{r['total_gpu_hours']}")
    if set(hours) != {r["target"] for r in cost}:
        sys.exit("ABORT: the targets differ from the recorded cost table")

    def count(fn) -> str:
        c = collections.Counter(fn(rs) for rs in runs.values())
        return ", ".join(f"{k} ({v} runs)" for k, v in sorted(c.items(), key=lambda x: -x[1]))
    names = {rs[0]["run_id"] for rs in runs.values()}
    files = [models / f"{n}_best.pt" for n in names]
    older = {r["run_id"] for rs in runs.values() for r in rs if int(r["duplicate_copies"]) > 1}
    other = [r for r in rows if r["run_id"] in older and r["metric"] == "test_auc"
             and r["valid_for_primary_analysis"] != "yes"]
    camp = collections.Counter(r["campaign"] for r in other)
    return ["## A. StudentBERT runs and models", "",
            f"- Runs (target, candidate, seed): {len(runs)}, run names: {len(names)}.",
            f"- Jobs per run: {count(lambda rs: len({r['slurm_job_id'] for r in rs}))}.",
            f"- Campaign: {count(lambda rs: '+'.join(sorted({r['campaign'] for r in rs})))}.",
            "- Rows per run in executions.tsv, by metric: "
            f"{count(lambda rs: ' and '.join(sorted(r['metric'] for r in rs)))}.",
            f"- Runs with an older, excluded copy under the same name: {len(older)} (campaign "
            + ", ".join(f"{k} {v}" for k, v in sorted(camp.items())) + ").",
            f"- Model files that exist and are not empty: "
            f"{sum(f.is_file() and f.stat().st_size > 0 for f in files)} of {len(files)}. Their "
            "contents were not checked.",
            "- GPU hours with each job counted once equal the recorded table of 12.22 on all "
            f"{len(cost)} targets; total {round_half_up(sum(hours.values()), 1)}.", ""]


@functools.cache
def pool(task: str) -> tuple[np.ndarray, int | None]:
    hub, cfg, _ = tf.ex.TASKS[task]
    if hub == "local":
        path, prefix = tf.AIRLINE_DEV
        h = hashlib.md5(Path(path).read_bytes()).hexdigest()
        if not h.startswith(prefix):
            sys.exit(f"ABORT: {path} is not the recorded dev split")
        _, _, col, allowed = tf.ex.LOCAL[task]
        return tf.ex.read_local(path, h, col, allowed)[1], None
    from datasets import load_dataset
    held = task in tf.VAL_SPLIT
    data = load_dataset(hub, cfg, split=tf.VAL_SPLIT[task] if held else "train")
    names = tuple(data.features["label"].names)
    if names != LABELS.get(task, names):
        sys.exit(f"ABORT: {task}: class names {names}, expected {LABELS[task]}")
    return np.asarray(data["label"]), None if held else len(data)


@functools.cache
def class_counts(task: str, seed: int, n_train: int) -> tuple[tuple[int, ...], str]:
    labels, n_all = pool(task)
    drop = None if n_all is None else tf.ex.sample_indices(n_all, n_train, seed)
    rows = tf.val_indices(len(labels), drop, seed)
    return (tuple(np.bincount(labels[rows], minlength=tf.N_CLASSES[task]).tolist()),
            hashlib.md5(rows.tobytes()).hexdigest())


def one_class(acc: float, counts: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(c for c, n in enumerate(counts) if abs(acc * sum(counts) - n) < 1e-6)


def pair(row: dict, dirs: dict[str, tuple[Path, Path]]) -> dict:
    name = f"{row['model'].replace('/', '__')}_{row['pooling']}_s{row['seed']}.json"
    new, old = (json.loads((d / row["task"] / name).read_text()) for d in dirs[row["group"]])
    counts, h = class_counts(row["task"], int(row["seed"]), new["n_train"])
    for r in (old, new):
        if r["val_idx_md5"] != h or abs(r["val_majority"] - max(counts) / sum(counts)) > 1e-12:
            sys.exit(f"ABORT: {row['task']} {name}: the validation rows are not those of the run")
    g = top.gaps(row)
    e = g.index(max(g))
    acc = [r["epochs"][e]["val_acc"] for r in (old, new)]
    if abs(abs(acc[0] - acc[1]) - g[e]) > 1e-12:
        sys.exit(f"ABORT: {row['task']} {name}: the difference is not the recorded one")
    hit = [one_class(a, counts) for a in acc]
    return {**row, "epoch": e + 1, "gap": g[e], "acc": acc, "counts": counts, "hit": hit,
            "n_hit": sum(map(bool, hit))}


def part_b(rows: list[dict], dirs: dict[str, tuple[Path, Path]]) -> list[str]:
    first = {id(r) for r in top.top(rows, N_TOP)}
    done = [(id(r) in first, pair(r, dirs)) for r in rows]
    listed = top.top([p for f, p in done if f], N_TOP)

    def shown(p: dict, i: int) -> str:
        names = LABELS.get(p["task"], tuple(f"class {c}" for c in range(len(p["counts"]))))
        return " or ".join(f"{names[c]} ({'largest' if p['counts'][c] == max(p['counts']) else 'smaller'})"
                           for c in p["hit"][i]) or "no"
    L = ["## B. One-class runs", "", "A run counts as one-class at an epoch if its number of "
         "correct validation rows equals the number of rows of one class. Predictions were not "
         "saved, so this is a sign, not a proof.", "", f"### The {len(listed)} largest differences",
         "", "| # | task | encoder | pooling | seed | epoch | gap | earlier run | rerun | rows per "
         "class | earlier run one-class | rerun one-class |", "|---" * 12 + "|"]
    for i, p in enumerate(listed, 1):
        L.append(f"| {i} | {p['task']} | {p['model']} | {p['pooling']} | {p['seed']} | {p['epoch']} "
                 f"| {100 * p['gap']:.2f} | {100 * p['acc'][0]:.2f} | {100 * p['acc'][1]:.2f} | "
                 f"{', '.join(map(str, p['counts']))} | {shown(p, 0)} | {shown(p, 1)} |")
    big = [p["counts"][p["hit"][i][0]] == max(p["counts"]) for p in listed for i in (0, 1)
           if p["hit"][i]]
    L += ["", f"Exactly one of the two runs is one-class in {sum(p['n_hit'] == 1 for p in listed)} "
          f"of {len(listed)}, both in {sum(p['n_hit'] == 2 for p in listed)}. Of these runs, "
          f"{sum(big)} match the largest class and {len(big) - sum(big)} a smaller one.", "",
          "### All pairs, at the epoch of their largest difference", "",
          "| pairs | number | neither | exactly one | both |", "|---|---|---|---|---|"]
    groups = [(f"the {N_TOP} largest", [p for f, p in done if f]),
              ("the others", [p for f, p in done if not f])]
    groups += [(t, [p for _, p in done if p["task"] == t]) for t in sorted({r["task"] for r in rows})]
    for name, ps in groups:
        c = collections.Counter(p["n_hit"] for p in ps)
        L.append(f"| {name} | {len(ps)} | {c[0]} | {c[1]} | {c[2]} |")
    return [*L, ""]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    for n in ("executions", "cost", "gap", "models", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--pair", nargs=2, type=Path, action="append", required=True,
                    metavar=("NEW", "OLD"))
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip pins and counts")
    return ap


def main(argv: list[str] | None = None) -> None:
    a = parser().parse_args(argv)
    if a.out.exists():
        sys.exit(f"ABORT: {a.out} exists")
    (ex, h1), (cost, h2), (gap, h3) = (read(p, a.no_pin) for p in (a.executions, a.cost, a.gap))
    dirs = {n.name: (n, o) for n, o in a.pair}
    n = len(kt_runs(ex)), len(gap)
    if n != (RUNS, PAIRS) and not a.no_pin:
        sys.exit(f"ABORT: {n} runs and pairs, expected {(RUNS, PAIRS)}")
    L = ["# Saved StudentBERT models and one-class NLP runs", "",
         "Design: docs/paperC_saved_run_checks_design.md. Checks passed: the GPU hours of 12.22; "
         "for every pair the md5 of the validation rows, the share of the largest class and the "
         f"recorded difference. Inputs: {h1}, {h2}, {h3}. Run files (md5 of the sorted list of "
         f"md5s and names): {', '.join(manifest(d) for p in a.pair for d in p)}.", "",
         *part_a(ex, cost, a.models), *part_b(gap, dirs)]
    a.out.write_text("\n".join(L).rstrip("\n") + "\n")
    print(a.out.read_text())
    print(f"wrote {a.out.name} md5 {hashlib.md5(a.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
