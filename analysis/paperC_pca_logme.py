from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from analysis import qt_model_level as qml
from analysis.qt_score import SEEDS, estimators, half

REFERENCE_MD5 = "a83777a3aebb5a13c9a2659f5acf6223"
FIELDS = ("spearman", "score_vs_dim", "top1", "regret", "rankings")


def score_pairs(features: Path, cands: dict[str, list[str]]) -> list[dict]:
    fn = estimators()["logme"]
    rows = []
    for task, models in sorted(cands.items()):
        z = {m: np.load(features / task / f"{m}.npz") for m in models}
        ref = z[models[0]]
        for m in models:
            if not (np.array_equal(z[m]["labels"], ref["labels"])
                    and np.array_equal(z[m]["files"], ref["files"])):
                sys.exit(f"ABORT: {task} {m}: files or labels differ")
        for seed in SEEDS:
            idx = half(ref["labels"], seed)
            y = ref["labels"][idx]
            for m in models:
                F = z[m]["features"][idx].astype(np.float64)
                t0 = time.perf_counter()
                F = F - F.mean(axis=0)
                if F.shape[1] > qml.PCA_DIM:
                    _, _, vt = np.linalg.svd(F, full_matrices=False)
                    F = F @ vt[:qml.PCA_DIM].T
                score = float(fn(F, y)[0])
                if not math.isfinite(score):
                    sys.exit(f"ABORT: {task} {m} seed {seed}: LogME is {score}")
                rows.append({"task": task, "seed": seed, "model": m, "estimator": "logme_pca128",
                             "score": score, "n": int(F.shape[0]), "dim": int(F.shape[1]),
                             "seconds": time.perf_counter() - t0})
        print(f"{task}: {len(models)} models scored", flush=True)
    return rows


def check(rows: list[dict], outc: dict, cands: dict, extract_log: Path, recorded: Path) -> None:
    dims = {r["model"]: r["dim"] for r in map(json.loads, extract_log.read_text().splitlines())}
    val = {(e, r["task"], r["seed"], r["model"]): r["score"] for r in rows
           for e in qml.ESTIMATORS}
    got = {r["outcome"]: r for r in qml.summarize({"pca128": val}, outc, dims, cands)
           if r["estimator"] == "logme"}
    rec = {r["outcome"]: r for r in csv.DictReader(recorded.read_text().splitlines(),
                                                   delimiter="\t")
           if r["variant"] == "pca128" and r["estimator"] == "logme"}
    if set(got) != set(rec) or len(rec) != len(qml.OUTCOMES):
        sys.exit(f"ABORT: outcomes {sorted(got)}, recorded {sorted(rec)}")
    for o, r in rec.items():
        for f in FIELDS:
            if not abs(float(r[f]) - got[o][f]) <= 1e-9:
                sys.exit(f"ABORT: {o} {f}: {got[o][f]}, recorded {r[f]}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    for n in ("quicktune", "features", "extract-log", "recorded", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pin")
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit(f"ABORT: {a.out} exists")
    if not a.no_pin and qml.md5(a.recorded) != REFERENCE_MD5:
        sys.exit(f"ABORT: {a.recorded} md5 {qml.md5(a.recorded)}, expected {REFERENCE_MD5}")
    outc, _, _ = qml.outcomes(a.quicktune)
    cands = collections.defaultdict(list)
    for t, m in sorted(outc):
        cands[t].append(m)
    rows = score_pairs(a.features, cands)
    check(rows, outc, cands, a.extract_log, a.recorded)
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"check passed: the three pca128 LogME rows of 12.26; {len(rows)} scores of {len(outc)} "
          f"pairs, {sum(r['seconds'] for r in rows):.1f} s\nwrote {a.out.name} md5 "
          f"{qml.md5(a.out)}")


if __name__ == "__main__":
    main()
