from __future__ import annotations

import argparse
import csv
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.decomposition import PCA

from scripts.c6_extract import SPLITS_MD5, STANDARD, md5
from scripts.c6_score import logged_md5s, split_labels
from scripts.c7_score import check_labels, check_md5s, load_metrics, run_one
from src.estimators.nleep import nleep
from src.estimators.parc import parc

REPO = Path(__file__).resolve().parents[1]
CODE = {"docs/paperB_e1_nleep_parc_check_design.md": "ecfa8b8a21127b9c2bb1f6fcb828e081",
        "docs/paperB_e1_amendment1_partB.md": "45f7a3bcffd33efc822863d0d3a2d82c",
        "docs/paperB_e1_amendment2_parc_source.md": "8839179576cf3b1cc552d1ad614ed102",
        "scripts/c6_extract.py": "f7f34fdfe323a4ad196ef53c1873a63a",
        "scripts/c6_score.py": "4da39bbcda099dbc8bf311ba2658363c",
        "scripts/c7_score.py": "286144b7ae4f1598732945955a1615e4",
        "src/estimators/nleep.py": "dd97910f0fc28f03ac70eacbfc339c99",
        "src/estimators/parc.py": "7a0cc68bd4b9392c70070b31190badc5"}
REPO_FILES = {"SFDA/metrics.py": "3a3302b6ea241ccb133478a99afc38ee",
              "SFDA/utils.py": "fbcccbddfa9ab54f3f8163a67f85e65d",
              "PED/metrics.py": "dcc07c00066b171cdf0bde42f780770f",
              "PED/utils.py": "7f46c85671d64cff9cb68d7c9dec1703"}
TARGETS = ("cifar100", "pets")
SEED = 42
KT_KS = (4, 8, 16)
KT_DIM = 32
VARIANTS = (*(f"nleep_ours_k{k}" for k in KT_KS), "nleep_ours_pub", "nleep_repo", "parc_ours",
            "parc_repo")
COLS = ("target", "model", "variant", "score", "status", "seconds", "n_train", "features_md5",
        "info")


def ratio(target: str) -> int:
    return 1 if target == "pets" else 5


def pub_dim(X: np.ndarray) -> int:
    return int(PCA(n_components=0.8).fit(X).n_components_)


def scorers(repos: Path, names: tuple[str, ...], info: dict) -> dict:
    out = {}
    for k in KT_KS:
        def ours_k(X, y, t, k=k):
            s, meta = nleep(X, y, k=k, dim=KT_DIM, seed=SEED)
            info.update(meta)
            return s
        out[f"nleep_ours_k{k}"] = ours_k

    def ours_pub(X, y, t):
        dim, k = pub_dim(X), ratio(t) * int(y.max() + 1)
        s, meta = nleep(X, y, k=k, dim=dim, seed=SEED)
        info.update(meta)
        return s
    out["nleep_ours_pub"] = ours_pub

    def ours_parc(X, y, t):
        s, meta = parc(X, y, seed=SEED)
        info.update(meta)
        return s
    out["parc_ours"] = ours_parc
    if "nleep_repo" in names:
        m = load_metrics(repos / "SFDA")

        def repo_nleep(X, y, t):
            np.random.seed(SEED)
            info.update({"component_ratio": ratio(t)})
            return m.NLEEP(X.copy(), y, component_ratio=ratio(t))
        out["nleep_repo"] = repo_nleep
    if "parc_repo" in names:
        ped = load_metrics(repos / "PED")
        out["parc_repo"] = lambda X, y, t: ped.PARC_Score(X.copy(), y, ratio=2)
    return {n: out[n] for n in names}


def threads() -> str:
    aff = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    env = {k: os.environ.get(k, "") for k in ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK")}
    return f"cpus available {aff}, {env}"


def main(argv: list[str] | None = None, scorers_fn=scorers) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="c6_extract.py --out folder, standard zoo")
    ap.add_argument("--splits", required=True, help="c6_setup_splits.tsv")
    ap.add_argument("--repos", required=True, help="folder holding the SFDA and PED clones")
    ap.add_argument("--out", required=True, help="output stem: <out>.tsv")
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    ap.add_argument("--models", nargs="+", choices=STANDARD, default=list(STANDARD))
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out_tsv = Path(f"{a.out}.tsv")
    if out_tsv.exists():
        sys.exit(f"ABORT: {out_tsv} exists; choose a new --out")
    if not a.no_pin:
        check_md5s(REPO, CODE)
        check_md5s(Path(a.repos), REPO_FILES)
        if md5(a.splits) != SPLITS_MD5:
            sys.exit(f"ABORT: {a.splits} md5 {md5(a.splits)}, expected {SPLITS_MD5}")
    names = tuple(v for v in VARIANTS if v in a.variants)
    info: dict = {}
    fns = scorers_fn(Path(a.repos), names, info)
    feats, logged = Path(a.features), logged_md5s(Path(a.features))
    labels = split_labels(Path(a.splits))
    print(f"settings: variants {list(names)}, targets {a.targets}, models {a.models}, seed {SEED}, "
          f"KT K {KT_KS} dim {KT_DIM}, published K ratio 5 (1 on pets) and PCA 80%, PARC ours "
          f"probe 500 dim 32, PARC repo (PED clone) ratio 2; node {socket.gethostname()}, {threads()}, "
          f"numpy {np.__version__}, sklearn {sklearn.__version__}", flush=True)
    rows = []
    for t in a.targets:
        for name in a.models:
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
            for v in names:
                info.clear()
                s, status, sec = run_one(fns[v], X, y, t)
                if not np.array_equal(X, X0):
                    sys.exit(f"ABORT: {v} changed the shared feature array ({t} {name})")
                rows.append({"target": t, "model": name, "variant": v, "score": s,
                             "status": status, "seconds": sec, "n_train": y.size,
                             "features_md5": got, "info": json.dumps(info, sort_keys=True)})
                print(f"{t} {name} {v}: {s!r} ({status}, {sec:.1f} s) {json.dumps(info)}",
                      flush=True)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)
    print(f"wrote {out_tsv}: {len(rows)} rows, md5 {md5(out_tsv)}")


if __name__ == "__main__":
    main()
