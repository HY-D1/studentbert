from __future__ import annotations

import argparse
import csv
import importlib
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import sklearn

from scripts.c6_extract import HETERO, SPLITS_MD5, STANDARD, TARGETS, md5, zoo
from scripts.c6_score import logged_md5s, split_labels
from src.estimators.gbc import gbc
from src.estimators.lead import SAMPLES, TIME, UNIT, WIDTHS, lead_parts
from src.estimators.transrate import transrate

REPO = Path(__file__).resolve().parents[1]
CODE = {"docs/paperB_c7_estimators_design.md": "8866ba38d76ad7bd8fde9d265a5a09e5",
        "docs/paperB_c7_amendment1_ped_rescaling.md": "eca3f5a88997c6fdfbd92ace6146fcc7",
        "docs/paperB_c7_amendment2_sources.md": "2bf65324f24f2a77e97ac69abf722b96",
        "docs/paperB_c7_amendment3_lead_and_analysis.md": "6d9d2a4d0adcb48a50db5ddd652e897a",
        "scripts/c6_extract.py": "f7f34fdfe323a4ad196ef53c1873a63a",
        "scripts/c6_score.py": "4da39bbcda099dbc8bf311ba2658363c",
        "src/estimators/gbc.py": "08045d654dda3382f29b0d3ccf32dbf8",
        "src/estimators/lead.py": "48f0416851a7d96dccd4f81333621c61",
        "src/estimators/transrate.py": "fbed49fcdf0e567b72e8d17bbfa96fc9"}
REPO_FILES = {"SFDA/metrics.py": "3a3302b6ea241ccb133478a99afc38ee",
              "SFDA/utils.py": "fbcccbddfa9ab54f3f8163a67f85e65d",
              "PED/metrics.py": "dcc07c00066b171cdf0bde42f780770f",
              "PED/utils.py": "7f46c85671d64cff9cb68d7c9dec1703"}
ESTIMATORS = ("sfda", "ped", "transrate", "gbc", "lead")
PED_SETTINGS = {"exit_ratio": 0.5, "time_step": 0.1, "type": "SFDA", "nsigma": 0.6, "constant": 1.0}
SHARED_NAMES = ("metrics", "utils", "models")
COLS = ("target", "model", "zoo", "estimator", "dim", "n_train", "features_md5", "score", "status",
        "seconds")


def check_md5s(root: Path, pins: dict[str, str]) -> None:
    for rel, want in pins.items():
        got = md5(root / rel)
        if got != want:
            sys.exit(f"ABORT: {root / rel} md5 {got}, expected {want}")


def load_metrics(repo_dir: Path):
    def clear() -> None:
        for k in [k for k in sys.modules if k.split(".")[0] in SHARED_NAMES]:
            del sys.modules[k]
    clear()
    sys.path.insert(0, str(repo_dir))
    pkg = types.ModuleType("models")
    pkg.__path__ = [str(repo_dir / "models")]
    sys.modules["models"] = pkg
    try:
        mod = importlib.import_module("metrics")
    finally:
        sys.path.remove(str(repo_dir))
        clear()
    return mod


def check_labels(y: np.ndarray) -> None:
    if not np.array_equal(np.unique(y), np.arange(int(y.max()) + 1)):
        sys.exit("ABORT: labels are not the integers 0 to K-1")


def scorers(repos: Path, names: tuple[str, ...]) -> dict:
    out = {}
    if "sfda" in names:
        sfda_metrics = load_metrics(repos / "SFDA")
        out["sfda"] = lambda X, y, t: sfda_metrics.SFDA_Score(X.copy(), y)
    if "ped" in names:
        ped_metrics = load_metrics(repos / "PED")
        out["ped"] = lambda X, y, t: ped_metrics.PED_Score(
            X.copy(), y, general_X=X.copy(), component_ratio=1 if t == "pets" else 5,
            **PED_SETTINGS)
    if "transrate" in names:
        out["transrate"] = lambda X, y, t: transrate(X.copy(), y)
    if "gbc" in names:
        out["gbc"] = lambda X, y, t: gbc(X.copy(), y)
    if "lead" in names:
        out["lead"] = lead_score
    return out


def lead_score(X: np.ndarray, y: np.ndarray, t: str) -> float:
    s, coef = lead_parts(X.copy(), y)
    print(f"lead c_k {t}: min {coef.min():.6g} median {float(np.median(coef)):.6g} max "
          f"{coef.max():.6g}", flush=True)
    return s


def run_one(fn, X: np.ndarray, y: np.ndarray, target: str) -> tuple[float, str, float]:
    t0 = time.perf_counter()
    try:
        s = float(fn(X, y, target))
        status = "ok" if math.isfinite(s) else "non-finite"
    except Exception as e:  # noqa: BLE001
        s, status = float("nan"), f"error: {type(e).__name__}: {e}"[:200]
    return s, status, time.perf_counter() - t0


def main(argv: list[str] | None = None, scorers_fn=scorers) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="c6_extract.py --out folder of one zoo")
    ap.add_argument("--splits", required=True, help="c6_setup_splits.tsv")
    ap.add_argument("--repos", required=True, help="folder holding the SFDA and PED clones")
    ap.add_argument("--out", required=True, help="output stem: <out>.tsv and <out>_report.md")
    ap.add_argument("--zoo", choices=("standard", "hetero"), required=True)
    ap.add_argument("--estimators", nargs="+", choices=ESTIMATORS, default=list(ESTIMATORS))
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out_tsv, out_md = Path(f"{a.out}.tsv"), Path(f"{a.out}_report.md")
    for p in (out_tsv, out_md):
        if p.exists():
            sys.exit(f"ABORT: {p} exists; choose a new --out")
    repos = Path(a.repos)
    if not a.no_pin:
        check_md5s(REPO, CODE)
        check_md5s(repos, REPO_FILES)
        if md5(a.splits) != SPLITS_MD5:
            sys.exit(f"ABORT: {a.splits} md5 {md5(a.splits)}, expected {SPLITS_MD5}")
    names = tuple(e for e in ESTIMATORS if e in a.estimators)
    fns = scorers_fn(repos, names)
    models = STANDARD if a.zoo == "standard" else HETERO
    feats, logged = Path(a.features), logged_md5s(Path(a.features))
    labels = split_labels(Path(a.splits))
    print(f"settings: zoo {a.zoo}, estimators {list(names)}, targets {a.targets}, PED "
          f"{PED_SETTINGS} with general_X = the training features (amendment 2, run B), LEAD "
          f"widths {WIDTHS} S {SAMPLES} t {TIME} unit {UNIT:g} (amendment 3), "
          f"numpy {np.__version__}, sklearn {sklearn.__version__}", flush=True)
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
                X, y = npz["train_features"], npz["train_labels"]
            if not np.array_equal(y, labels[(t, "train")]):
                sys.exit(f"ABORT: {t} {name} train labels differ from the splits file")
            check_labels(y)
            X0 = X.copy()
            for e in names:
                s, status, sec = run_one(fns[e], X, y, t)
                if not np.array_equal(X, X0):
                    sys.exit(f"ABORT: {e} changed the shared feature array ({t} {name})")
                rows.append({"target": t, "model": name, "zoo": zoo(name), "estimator": e,
                             "dim": X.shape[1], "n_train": y.size, "features_md5": got,
                             "score": s, "status": status, "seconds": sec})
                print(f"{t} {name} {e}: {s!r} ({status}, {sec:.1f} s)", flush=True)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)
    lines = [f"# C7 scores: {', '.join(names)} on the C6 {a.zoo} zoo", "",
             "Design docs/paperB_c7_estimators_design.md with amendments 1 to 3. Training "
             "features of C6 (at most 10,000 per target). Sources: SFDA official, PED official "
             "(run B: general_X = the training features, not the authors' rescaling), TransRate "
             "authors' listing, GBC authors' code transcribed to numpy, LEAD ours from the paper "
             "(amendment 3).",
             f"PED settings {PED_SETTINGS}; component_ratio 1 on pets, 5 elsewhere (no effect "
             "with type SFDA).",
             f"numpy {np.__version__}, sklearn {sklearn.__version__}.", ""]
    for e in names:
        mine = [r for r in rows if r["estimator"] == e]
        ok = sum(r["status"] == "ok" for r in mine)
        lines.append(f"- {e}: {ok} of {len(mine)} scored; not scorable "
                     f"{len(mine) - ok}; seconds per score median "
                     f"{float(np.median([r['seconds'] for r in mine])):.1f}.")
    lines += ["", f"Scores: {out_tsv.name} md5 {md5(out_tsv)}.", ""]
    out_md.write_text("\n".join(lines))
    print(f"wrote {out_tsv} md5 {md5(out_tsv)}, {out_md} md5 {md5(out_md)}")


if __name__ == "__main__":
    main()
