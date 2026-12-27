from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import sklearn

from scripts import c5_vision as cv
from scripts import c6_extract as ex
from scripts import c6_score as sc
from scripts import c6x_finetune as fx
from scripts import c6x_setup_data as c6x
from scripts import c7_score as c7
from scripts.task4_score import logme_multiclass
from src.estimators.hscore import hscore

CODE = {**c7.CODE, **sc.CODE, **fx.CODE,
        "scripts/c5_vision.py": "ac64e41ecab1e4ee8db98ed67ffdf608", "scripts/c7_score.py": "286144b7ae4f1598732945955a1615e4",
        "scripts/c6_score.py": "4da39bbcda099dbc8bf311ba2658363c"}
ZOOS = {"standard": ex.STANDARD, "hetero": ex.HETERO}
OTHERS = ("sfda", "transrate", "gbc")
SIDE = ("dtd", "standard")
SCORES = ("hscore", "logme", *OTHERS, "hscore_trainval", "logme_trainval")
COLS = ("target", "model", "zoo", "dim", *(f"n_{s}" for s in ex.SPLITS), "features_md5",
        "hscore_rank", *(c for s in SCORES for c in (s, f"{s}_status")), "ref_C",
        "ref_val_acc_pts", "ref_test_acc_pts", "ref_converged",
        *(f"val_acc_pts_C{c:g}" for c in sc.GRID), "fold_rel_err", "readout_md5", "seconds")


def check_code() -> None:
    for rel, want in CODE.items():
        got = ex.md5(ex.REPO / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")


def two_scores(X: np.ndarray, y: np.ndarray) -> dict:
    h, info = hscore(X, y)
    if info["rank"] >= len(y) - 1:
        why = f"not defined: rank {info['rank']} with {len(y)} images"
        return {"hscore": math.nan, "hscore_status": why, "logme": math.nan,
                "logme_status": why, "rank": info["rank"]}
    lm, status, _ = c7.run_one(lambda a, b, _: logme_multiclass(a, b)[0], X, y, "")
    return {"hscore": h, "hscore_status": "ok" if math.isfinite(h) else "non-finite",
            "logme": lm, "logme_status": status, "rank": info["rank"]}


def read_features(feats: Path, t: str, m: str, logged: dict, rows: dict) -> tuple[dict, str]:
    f = feats / t / f"{m}.npz"
    if not f.is_file() or (t, m) not in logged:
        sys.exit(f"ABORT: {f} or its extract_log record is missing")
    if ex.md5(f) != logged[(t, m)]:
        sys.exit(f"ABORT: {f} md5 {ex.md5(f)}, extract_log says {logged[(t, m)]}")
    with np.load(f) as npz:
        z = {k: npz[k] for k in npz.files}
    for s in ex.SPLITS:
        if z[f"{s}_labels"].tolist() != [r[2] for r in rows[s]]:
            sys.exit(f"ABORT: {t} {m} {s} labels differ from the splits file")
    c7.check_labels(z["train_labels"])
    return z, logged[(t, m)]


def readout(z: dict, what: str) -> tuple[dict, dict]:
    ref = sc.reference(z)
    fit = cv.fit_readout(z, ref["ref_C"])
    if (fit["val"], fit["test"]) != (ref["ref_val_acc_pts"], ref["ref_test_acc_pts"]):
        sys.exit(f"ABORT: {what} refit accuracy {fit['val']!r} {fit['test']!r}, reference "
                 f"{ref['ref_val_acc_pts']!r} {ref['ref_test_acc_pts']!r}")
    if not fit["fold_err"] <= cv.FOLD_RTOL:
        sys.exit(f"ABORT: {what} folded readout differs from sklearn by {fit['fold_err']}")
    arrays = {"W": fit["W"], "b": fit["b"]}
    for s in ("val", "test"):
        p = (z[f"{s}_features"].astype(np.float64) @ fit["W"].T + fit["b"]).argmax(1)
        if 100 * float((p == z[f"{s}_labels"]).mean()) != fit[s]:
            sys.exit(f"ABORT: {what} {s} accuracy of the folded readout differs from sklearn")
        arrays[f"{s}_preds"], arrays[f"{s}_labels"] = p, z[f"{s}_labels"]
    return {**ref, "fold_rel_err": fit["fold_err"]}, arrays


def extract(a: argparse.Namespace, model_fn, sources_fn) -> None:
    old = ex.TARGETS
    ex.TARGETS = c6x.TARGETS
    try:
        ex.main(["--root", a.root, "--splits", a.splits, "--out", a.features, "--models",
                 *(a.models or ZOOS[a.zoo]), "--targets", *a.targets, "--workers",
                 str(a.workers), "--no-pin"], model_fn=model_fn, sources_fn=sources_fn)
    finally:
        ex.TARGETS = old


def score(a: argparse.Namespace, scorers_fn) -> None:
    out, feats = Path(a.out), Path(a.features)
    tsvs = {t: out / f"c6x_frozen_{a.zoo}_{t}.tsv" for t in a.targets}
    for p in tsvs.values():
        if p.exists():
            sys.exit(f"ABORT: {p} exists; choose a new --out")
    if not a.no_pin:
        c7.check_md5s(Path(a.repos), {k: v for k, v in c7.REPO_FILES.items() if "SFDA" in k})
    fns = scorers_fn(Path(a.repos), OTHERS)
    logged, splits = sc.logged_md5s(feats), ex.read_splits(Path(a.splits))
    print(f"zoo {a.zoo}, targets {a.targets}, C grid {sc.GRID}, numpy {np.__version__}, sklearn "
          f"{sklearn.__version__}, script md5 {ex.md5(__file__)}", flush=True)
    for t in a.targets:
        rows, log = [], []
        for m in ZOOS[a.zoo]:
            t0 = time.perf_counter()
            z, fmd5 = read_features(feats, t, m, logged, splits[t])
            X, y = z["train_features"], z["train_labels"]
            two = two_scores(X, y)
            row = {"target": t, "model": m, "zoo": a.zoo, "dim": X.shape[1], "features_md5": fmd5,
                   **{f"n_{s}": len(z[f"{s}_labels"]) for s in ex.SPLITS},
                   "hscore_rank": two.pop("rank"), **two}
            for e in OTHERS:
                row[e], row[f"{e}_status"], _ = c7.run_one(fns[e], X.copy(), y, t)
            if (t, a.zoo) == SIDE:
                both = two_scores(np.concatenate([X, z["val_features"]]),
                                  np.concatenate([y, z["val_labels"]]))
                row |= {k.replace(e, f"{e}_trainval"): v for e in ("hscore", "logme")
                        for k, v in both.items() if k.startswith(e)}
            ref, arrays = readout(z, f"{t} {m}")
            dst = out / "readouts" / t / f"{m}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez(dst, **arrays)
            row |= {**ref, "readout_md5": ex.md5(dst), "seconds": time.perf_counter() - t0}
            rows.append(row)
            log.append({"target": t, "model": m, "C": ref["ref_C"],
                        "val_acc_pts": ref["ref_val_acc_pts"],
                        "test_acc_pts": ref["ref_test_acc_pts"], "features_md5": fmd5,
                        "md5": row["readout_md5"]})
            print(f"{t} {m}: rank {row['hscore_rank']} of {row['dim']}, "
                  + ", ".join(f"{s} {row[f'{s}_status']}" for s in SCORES if f"{s}_status" in row)
                  + f", C {ref['ref_C']:g}, {row['seconds']:.0f} s", flush=True)
        with tsvs[t].open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t", extrasaction="ignore",
                               lineterminator="\n")
            w.writeheader()
            w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()}
                        for r in rows)
        lp = out / "readouts" / t / f"readout_log_{a.zoo}.jsonl"
        lp.write_text("".join(json.dumps(r) + "\n" for r in log))
        bad = [f"{r['model']} {s}" for r in rows for s in SCORES
               if r.get(f"{s}_status", "ok") != "ok"]
        print(f"wrote {tsvs[t]} md5 {ex.md5(tsvs[t])}: {len(rows)} models; reference converged "
              f"{sum(r['ref_converged'] for r in rows)}; chosen C at a grid edge "
              f"{sum(r['ref_C'] in (sc.GRID[0], sc.GRID[-1]) for r in rows)}; scores not defined "
              f"{len(bad)}{': ' + ', '.join(bad) if bad else ''}; readout log md5 {ex.md5(lp)}")


def main(argv: list[str] | None = None, model_fn=ex.load_model, sources_fn=c6x.open_sources,
         scorers_fn=c7.scorers) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("extract", "score"):
        p = sub.add_parser(step)
        p.add_argument("--splits", required=True, help="c6x_splits.tsv")
        p.add_argument("--features", required=True, help="features folder of one zoo")
        p.add_argument("--zoo", required=True, choices=tuple(ZOOS))
        p.add_argument("--targets", nargs="+", default=list(c6x.TARGETS), choices=c6x.TARGETS)
        p.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
        if step == "extract":
            p.add_argument("--root", required=True, help="the c6x data folder")
            p.add_argument("--models", nargs="+", help="default: the whole zoo")
            p.add_argument("--workers", type=int, default=4)
        else:
            p.add_argument("--repos", required=True, help="folder holding the SFDA clone")
            p.add_argument("--out", required=True, help="folder for the tables and readouts")
    a = ap.parse_args(argv)
    if not a.no_pin:
        check_code()
        if ex.md5(a.splits) != fx.SPLITS_MD5["new"]:
            sys.exit(f"ABORT: {a.splits} md5 {ex.md5(a.splits)}, expected {fx.SPLITS_MD5['new']}")
    if a.step == "extract":
        extract(a, model_fn, sources_fn)
    else:
        score(a, scorers_fn)


if __name__ == "__main__":
    main()
