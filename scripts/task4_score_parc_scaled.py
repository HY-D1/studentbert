from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from analysis import paperB_e1_parta as pa
from src.estimators.parc import DIM, N_PROBE, parc
from src.estimators.parc_scaled import parc_scaled

CODE = {"analysis/paperB_e1_parta.py": "5528b5cd4dcb5e18b152db15b61e9f8b",
        "scripts/task4_score_parc.py": "ff529ab75b1e1bb0a19ce2bbbe23f33d",
        "src/estimators/nleep.py": "dd97910f0fc28f03ac70eacbfc339c99",
        "src/estimators/parc.py": "7a0cc68bd4b9392c70070b31190badc5",
        "src/estimators/parc_scaled.py": "bc44ab07fab6d4ea9589f5e8e31db218"}
SCORES_MD5 = pa.NLP_SCORES_MD5
A1_MD5 = "927c254a101268cfaefb690a20a30109"
N_FILES = 105
POOLINGS = ("cls", "mean")
TOL = 1e-6
EST = "parc_scaled"


def recorded(path: Path) -> dict[tuple[str, str], float]:
    out = {}
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        key = (r["file"], r["pooling"])
        if key in out:
            sys.exit(f"ABORT: {key} twice in {path}")
        out[key] = float(r["score"])
    return out


def a1_reference(path: Path) -> dict[str, float]:
    out = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["group"] == "nlp" and r["check"] == "P2_standardization":
                if r["case"] in out:
                    sys.exit(f"ABORT: {r['case']} twice in {path}")
                out[r["case"]] = float(r["reference"])
    return out


def score_all(features: Path, rec: dict, ref: dict) -> tuple[list, list]:
    files = sorted(p for p in features.glob("*/*.npz") if ".tmp" not in p.name)
    if len(files) != N_FILES:
        sys.exit(f"ABORT: {len(files)} feature files under {features}, expected {N_FILES}")
    want = {(f"{p.parent.name}/{p.name}", pl) for p in files for pl in POOLINGS}
    if want != set(rec):
        sys.exit(f"ABORT: the feature files and the recorded scores differ: "
                 f"{len(want - set(rec))} keys without a recorded score, "
                 f"{len(set(rec) - want)} recorded scores without a feature file")
    if set(ref) != {f"{n}:{pl}" for n, pl in want}:
        sys.exit(f"ABORT: the e1_parta_a1 P2_standardization cases ({len(ref)}) are not the "
                 f"{len(want)} feature cases")
    out, lines = [], []
    for p in files:
        meta = json.loads(p.with_suffix(".json").read_text())
        z = np.load(p)
        y = z["labels"]
        name = f"{p.parent.name}/{p.name}"
        for pooling in POOLINGS:
            case = f"{name}:{pooling}"
            F = z[pooling]
            if not np.isfinite(F).all():
                sys.exit(f"ABORT: non-finite features in {p} ({pooling})")
            seed = int(meta["seed"])
            old, oinfo = parc(F, y, n_probe=N_PROBE, dim=DIM, seed=seed)
            if not abs(old - rec[(name, pooling)]) <= TOL:
                sys.exit(f"ABORT: {case} recomputed parc {old!r} differs from the recorded "
                         f"{rec[(name, pooling)]!r} by more than {TOL}")
            t0 = time.time()
            new, info = parc_scaled(F, y, n_probe=N_PROBE, dim=DIM, seed=seed)
            secs = time.time() - t0
            if not abs(new - ref[case]) <= TOL:
                sys.exit(f"ABORT: {case} parc_scaled {new!r} differs from the e1_parta_a1 "
                         f"reference {ref[case]!r} by more than {TOL}")
            out.append({"estimator": EST, "task": meta["task"], "model": meta["model"],
                        "pooling": pooling, "seed": meta["seed"], "score": float(new),
                        "score_direction": "higher_is_better", "n": int(y.size),
                        "n_probe": info["n_probe"], "dim": int(F.shape[1]),
                        "pca_dim": info["dim"], "scoring_s": secs,
                        "extract_s": meta["extract_s"], "peak_gpu_mb": meta["peak_gpu_mb"],
                        "converged": True, "file": name})
            lines.append(f"SCORE {case} parc {old:.6f} (recorded {rec[(name, pooling)]:.6f}) "
                         f"parc_scaled {new:.6f} (e1_parta_a1 {ref[case]:.6f}) "
                         f"probe {oinfo['n_probe']} PCA {oinfo['dim']}")
    return out, lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="PARC with standardized components on the Task 4 "
                                 "features (docs/paperB_b8_parc_standardized_design.md)")
    ap.add_argument("--features", default="/projects/algl/dai.hany/task4/features")
    ap.add_argument("--recorded", default="/projects/algl/dai.hany/task4/task4_parc_scores.jsonl")
    ap.add_argument("--a1", default="benchmark_final/e1_parta/e1_parta_a1.tsv")
    ap.add_argument("--code_root", default=".")
    ap.add_argument("--out", default="/projects/algl/dai.hany/task4/task4_parc_scaled_scores.jsonl")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    for rel, want in CODE.items():
        pa.pinned(Path(a.code_root) / rel, want, True)
    pa.pinned(Path(a.recorded), SCORES_MD5, True)
    pa.pinned(Path(a.a1), A1_MD5, True)
    print(f"settings: {N_FILES} feature files x {len(POOLINGS)} poolings, probe {N_PROBE}, PCA "
          f"{DIM}, probe seed the file's seed, tolerance {TOL}; recorded {a.recorded} "
          f"{pa.md5(a.recorded)}, e1_parta_a1 {pa.md5(a.a1)}, features {a.features}", flush=True)
    recs, lines = score_all(Path(a.features), recorded(Path(a.recorded)), a1_reference(Path(a.a1)))
    print("\n".join(lines))
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"wrote {len(recs)} records to {out} md5 {pa.md5(out)}")


if __name__ == "__main__":
    main()
