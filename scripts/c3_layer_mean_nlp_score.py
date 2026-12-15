from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CODE = {"scripts/task4_score.py": "55872901641905f16505f24567808eff",
        "src/estimators/hscore.py": "a52aeac0e6fe032547ce04535dd3492a",
        "src/estimators/logme.py": "987dcb7872297724d1cafaef867def26",
        "docs/paperB_c3_layer_mean_design.md": "40bdded33e5dc3668e06eec02248294a"}
FEATURES = ("last", "lmean", "lmean0")
POOLINGS = ("cls", "mean")


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def check_code() -> None:
    for rel, want in CODE.items():
        if md5(REPO / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(REPO / rel)}, expected {want}")


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_file(path: Path, estimators: dict) -> list[dict]:
    meta = json.loads(path.with_suffix(".json").read_text())
    z = np.load(path)
    y = z["labels"]
    recs = []
    for feature in FEATURES:
        for pooling in POOLINGS:
            F = z[f"{pooling}_{feature}"]
            if not np.isfinite(F).all():
                sys.exit(f"ABORT: non-finite features in {path} ({pooling}_{feature})")
            for est, fn in estimators.items():
                t0 = time.time()
                score, info = fn(F, y)
                recs.append({"estimator": est, "feature": feature, "task": meta["task"],
                             "model": meta["model"], "pooling": pooling, "seed": meta["seed"],
                             "score": float(score), "score_direction": "higher_is_better",
                             "n": int(y.size), "dim": int(F.shape[1]),
                             "scoring_s": time.time() - t0, "extract_s": meta["extract_s"],
                             "layers_in_lmean": meta["layers_in_lmean"],
                             "converged": bool(info.get("converged", True)),
                             "file": f"{path.parent.name}/{path.name}"})
    return recs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the code pins")
    a = ap.parse_args(argv)
    if not a.no_pin:
        check_code()
    t4s = load_module("task4_score", "scripts/task4_score.py")
    if sorted(t4s.ESTIMATORS) != ["hscore", "hscore_shrunk", "logme"]:
        sys.exit(f"ABORT: task4_score estimators {sorted(t4s.ESTIMATORS)}")
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {json.loads(ln)["file"] for ln in out.read_text().splitlines() if ln.strip()}
    files = sorted(p for p in Path(a.features).glob("*/*.npz") if ".tmp" not in p.name)
    if not files:
        sys.exit(f"ABORT: no feature files under {a.features}")
    new = 0
    with out.open("a") as fh:
        for p in files:
            if f"{p.parent.name}/{p.name}" in done:
                continue
            for r in score_file(p, t4s.ESTIMATORS):
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            new += 1
    print(f"{len(files)} feature files, {new} newly scored, {len(done)} already scored; out {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
