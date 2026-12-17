from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.c6_extract import CODE, HETERO, SPLITS, SPLITS_MD5, STANDARD, TARGETS, md5, zoo
from scripts.task4_score import logme_multiclass
from src.estimators.hscore import hscore

CODE = {**CODE, "scripts/c6_extract.py": "f7f34fdfe323a4ad196ef53c1873a63a",
        "scripts/task4_score.py": "55872901641905f16505f24567808eff",
        "src/estimators/hscore.py": "a52aeac0e6fe032547ce04535dd3492a",
        "src/estimators/logme.py": "987dcb7872297724d1cafaef867def26"}
GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
MAX_ITER = 2000
COLS = ("target", "model", "zoo", "dim", "n_train", "n_val", "n_test", "features_md5", "hscore",
        "hscore_rank", "logme", "logme_converged", "ref_C", "ref_val_acc_pts", "ref_test_acc_pts",
        "ref_converged", *(f"val_acc_pts_C{c:g}" for c in GRID), "seconds")


def check_code(repo: Path) -> None:
    for rel, want in CODE.items():
        if md5(repo / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(repo / rel)}, expected {want}")


def logged_md5s(features: Path) -> dict[tuple[str, str], str]:
    log = features / "extract_log.jsonl"
    if not log.is_file():
        sys.exit(f"ABORT: {log} missing")
    out = {}
    for line in log.read_text().splitlines():
        r = json.loads(line)
        out[(r["target"], r["model"])] = r["md5"]
    return out


def split_labels(path: Path) -> dict[tuple[str, str], np.ndarray]:
    rows: dict[tuple[str, str], list[int]] = {}
    with path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.setdefault((r["target"], r["split"]), []).append(int(r["label"]))
    return {k: np.asarray(v) for k, v in rows.items()}


def reference(z: dict) -> dict:
    sc = StandardScaler().fit(z["train_features"])
    X = {s: sc.transform(z[f"{s}_features"]) for s in SPLITS}
    fits = []
    for c in GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m = LogisticRegression(C=c, max_iter=MAX_ITER).fit(X["train"], z["train_labels"])
        val = float((m.predict(X["val"]) == z["val_labels"]).mean())
        fits.append((c, val, m, bool(m.n_iter_.max() < MAX_ITER)))
    best = max(fits, key=lambda f: (f[1], -f[0]))
    c, val, m, conv = best
    test = float((m.predict(X["test"]) == z["test_labels"]).mean())
    return {"ref_C": c, "ref_val_acc_pts": 100 * val, "ref_test_acc_pts": 100 * test,
            "ref_converged": conv, **{f"val_acc_pts_C{f[0]:g}": 100 * f[1] for f in fits},
            "all_converged": all(f[3] for f in fits)}


def score(z: dict) -> dict:
    h, hinfo = hscore(z["train_features"], z["train_labels"])
    lm, linfo = logme_multiclass(z["train_features"], z["train_labels"])
    return {"hscore": h, "hscore_rank": hinfo["rank"], "logme": lm,
            "logme_converged": linfo["converged"], **reference(z)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="c6_extract.py --out folder")
    ap.add_argument("--splits", required=True, help="c6_setup_splits.tsv")
    ap.add_argument("--out", required=True, help="output stem: <out>.tsv and <out>_report.md")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
    ap.add_argument("--zoo", choices=("standard", "hetero", "both"), default="both")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out_tsv, out_md = Path(f"{a.out}.tsv"), Path(f"{a.out}_report.md")
    for p in (out_tsv, out_md):
        if p.exists():
            sys.exit(f"ABORT: {p} exists; choose a new --out")
    if not a.no_pin:
        check_code(Path(__file__).resolve().parents[1])
        if md5(a.splits) != SPLITS_MD5:
            sys.exit(f"ABORT: {a.splits} md5 {md5(a.splits)}, expected {SPLITS_MD5}")
    models = {"standard": STANDARD, "hetero": HETERO, "both": STANDARD + HETERO}[a.zoo]
    feats, logged, labels = Path(a.features), logged_md5s(Path(a.features)), split_labels(
        Path(a.splits))
    rows = []
    for t in a.targets:
        for name in models:
            f = feats / t / f"{name}.npz"
            if not f.is_file() or (t, name) not in logged:
                sys.exit(f"ABORT: {f} or its extract_log record is missing")
            got = md5(f)
            if got != logged[(t, name)]:
                sys.exit(f"ABORT: {f} md5 {got}, extract_log says {logged[(t, name)]}")
            with np.load(f) as npz:
                z = {k: npz[k] for k in npz.files}
            for s in SPLITS:
                if not np.array_equal(z[f"{s}_labels"], labels[(t, s)]):
                    sys.exit(f"ABORT: {t} {name} {s} labels differ from the splits file")
            t0 = time.perf_counter()
            r = score(z)
            row = {"target": t, "model": name, "zoo": zoo(name),
                   "dim": z["train_features"].shape[1],
                   **{f"n_{s}": z[f"{s}_labels"].size for s in SPLITS}, "features_md5": got,
                   **r, "seconds": time.perf_counter() - t0}
            rows.append(row)
            print(f"{t} {name}: hscore {r['hscore']:.4f}, logme {r['logme']:.4f}, "
                  f"ref C {r['ref_C']:g}, test {r['ref_test_acc_pts']:.2f}", flush=True)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t", extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)
    edge = sum(r["ref_C"] in (GRID[0], GRID[-1]) for r in rows)
    lines = [
        "# C6 frozen side: H-score, LogME and the logistic frozen reference", "",
        "Design docs/paperB_c6_vision_design.md (Frozen side). Estimators on the training "
        "features: plain H-score (src/estimators/hscore.py) and multiclass LogME "
        "(scripts/task4_score.py logme_multiclass).",
        "Frozen reference: StandardScaler fit on train; sklearn LogisticRegression (lbfgs, "
        f"multinomial, max_iter {MAX_ITER}) for each C in {list(GRID)}; C chosen by validation "
        "accuracy, a tie going to the smaller C (fixed by this script, the design names no tie "
        "rule); the chosen fit, trained on train only, is scored on test.",
        f"sklearn {sklearn.__version__}, numpy {np.__version__}.", "",
        f"- Records: {len(rows)} (targets {', '.join(a.targets)}; zoo {a.zoo}).",
        f"- Features md5 equal to extract_log: {len(rows)} of {len(rows)}; labels equal to "
        f"the splits file: {len(rows)} of {len(rows)}.",
        f"- Chosen C at a grid edge: {edge} of {len(rows)}.",
        f"- Chosen fit converged: {sum(r['ref_converged'] for r in rows)} of {len(rows)}; all "
        f"5 fits converged: {sum(r['all_converged'] for r in rows)} of {len(rows)}.",
        f"- LogME converged on every class: {sum(r['logme_converged'] for r in rows)} of "
        f"{len(rows)}.", "", f"Scores: {out_tsv.name} md5 {md5(out_tsv)}.", ""]
    out_md.write_text("\n".join(lines))
    print(f"wrote {out_tsv} md5 {md5(out_tsv)}, {out_md} md5 {md5(out_md)}")


if __name__ == "__main__":
    main()
