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
CODE = {"scripts/diagnose_logme.py": "beb8fcc3209a3499728b91b99801d91d",
        "src/estimators/features.py": "a3f9c3d09388dee858712e5b93605484",
        "src/estimators/hscore.py": "a52aeac0e6fe032547ce04535dd3492a",
        "src/estimators/logme.py": "987dcb7872297724d1cafaef867def26",
        "docs/paperB_c3_layer_mean_design.md": "40bdded33e5dc3668e06eec02248294a"}
N_LAYERS = 6
FEATURES = ("last", "lmean", "lmean0")
ESTIMATORS = ("hscore", "hscore_shrunk", "logme")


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


def est_name(est: str, feature: str) -> str:
    return f"{est}_kt_causal_{feature}"


ALL_NAMES = tuple(est_name(e, f) for f in FEATURES for e in ESTIMATORS)


def combine(feats: list[np.ndarray]) -> dict[str, np.ndarray]:
    if len(feats) != N_LAYERS + 1:
        sys.exit(f"ABORT: {len(feats)} feature layers, expected L0 to L{N_LAYERS}")
    stack = np.stack([np.asarray(f, dtype=np.float64) for f in feats])
    return {"last": stack[-1], "lmean": stack[1:].mean(axis=0), "lmean0": stack.mean(axis=0)}


def score_all(sets: dict[str, np.ndarray], y: np.ndarray) -> list[tuple[str, float, dict]]:
    from src.estimators.hscore import hscore
    from src.estimators.logme import logme

    fns = {"hscore": lambda F: hscore(F, y), "hscore_shrunk": lambda F: hscore(F, y, shrink=True),
           "logme": lambda F: logme(F, y)}
    out = []
    for feature in FEATURES:
        for est in ESTIMATORS:
            t0 = time.perf_counter()
            score, info = fns[est](sets[feature])
            if not np.isfinite(score):
                sys.exit(f"ABORT: non-finite {est} on {feature}")
            out.append((est_name(est, feature), float(score),
                        {"scoring_s": time.perf_counter() - t0,
                         "converged": bool(info.get("converged", True))}))
    return out


def done_pairs(path: Path) -> set:
    if not path.exists():
        return set()
    seen: dict = {}
    for ln in path.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            seen.setdefault((r["candidate"], r["seed"]), set()).add(r["estimator"])
    return {k for k, v in seen.items() if v == set(ALL_NAMES)}


def score_candidate(dl, ck: str, target_dir: str, *, seed: int, n_students, max_positions: int,
                    device: str) -> list[dict]:
    target = Path(target_dir).name
    t0 = time.perf_counter()
    bb = dl.build_backbone(dl.target_num_skills(target_dir), seed=seed, d_model=256,
                           n_layers=N_LAYERS, max_len=512)
    load = dl.load_candidate(bb, ck, target)
    bb.to(device)
    subset, _rows, fp = dl.sample_target(target_dir, n_students, seed, 512)
    sel = dl.cap_positions(dl.n_positions(subset), max_positions, seed)
    feats, y, _nxt = dl.layer_features(bb, subset, sel, device)
    extract_s = time.perf_counter() - t0
    sets = combine(feats)
    recs = []
    for name, score, info in score_all(sets, y):
        recs.append({"estimator": name, "candidate": Path(ck).name, "target": target,
                     "seed": seed, "score": score, "score_direction": "higher_is_better",
                     "metadata": {"feature": name.rsplit("_", 1)[1], "sample_fingerprint": fp,
                                  "n_students_requested": n_students,
                                  "positions_used": int(y.size), "extract_s": extract_s,
                                  "load": {k: load.get(k) for k in ("source", "in_domain")},
                                  **info}})
    return recs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_dir", required=True)
    ap.add_argument("--candidates", nargs="+", required=True, help="the 7 source encoders")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    ap.add_argument("--n_students", type=int, required=True)
    ap.add_argument("--max_positions", type=int, default=50000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the code pins")
    a = ap.parse_args(argv)
    if not a.no_pin:
        check_code()
    if "scratch" in a.candidates:
        sys.exit("ABORT: C3 scores the 7 source encoders only, not scratch")
    if len(set(a.candidates)) != len(a.candidates):
        sys.exit("ABORT: a candidate is given twice")
    dl = load_module("diagnose_logme", "scripts/diagnose_logme.py")
    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    target = Path(a.target_dir).name
    out = Path(a.out)
    skip = done_pairs(out)
    for seed in a.seeds:
        for ck in a.candidates:
            if (Path(ck).name, seed) in skip:
                print(f"skip (done): {target} {Path(ck).name} seed {seed}", flush=True)
                continue
            recs = score_candidate(dl, ck, a.target_dir, seed=seed, n_students=a.n_students,
                                   max_positions=a.max_positions, device=device)
            with out.open("a") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            print(f"C3KT target={target} seed={seed} cand={Path(ck).name} "
                  + " ".join(f"{r['estimator']}={r['score']:.6f}" for r in recs), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
