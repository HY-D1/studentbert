from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from analysis import paperB_e1_parta as pa
from analysis import paperB_e1_parta2 as pa2
from src.estimators.parc import DIM, N_PROBE, parc
from src.estimators.parc_scaled import parc_scaled

CODE = {"analysis/paperB_e1_parta.py": "5528b5cd4dcb5e18b152db15b61e9f8b",
        "analysis/paperB_e1_parta2.py": "5417d9ad609d2d079e7bb09506c0e0a1",
        "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314",
        "src/estimators/nleep.py": "dd97910f0fc28f03ac70eacbfc339c99",
        "src/estimators/parc.py": "7a0cc68bd4b9392c70070b31190badc5",
        "src/estimators/parc_scaled.py": "bc44ab07fab6d4ea9589f5e8e31db218"}
A2_MD5 = "ae426bc12d84bdc144b4f908ffc1a808"
N_CASES = len(pa2.SEEDS) * (1 + len(pa2.TARGETS))
TOL = 1e-6
EST = "parc_scaled_kt_causal"


def a2_reference(path: Path, target: str) -> dict[str, float]:
    out = {}
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["group"] != "kt" or r["check"] != "P2_standardization":
                continue
            if not r["case"].startswith(f"{target}:"):
                continue
            if r["case"] in out:
                sys.exit(f"ABORT: {r['case']} twice in {path}")
            out[r["case"]] = float(r["reference"])
    return out


def score_target(target: str, folder: Path, parc_file: Path, a2: Path) -> tuple[list, list]:
    pr = pa2.recorded(parc_file, target, {"parc_kt_causal"})
    man = pa2.manifest(folder)
    have = [(m["candidate"], int(m["seed"])) for m in man]
    if len(set(have)) != len(have) or set(have) != {(c, s) for _, c, s in pr}:
        sys.exit("ABORT: the feature manifest and the recorded PARC file cover different "
                 "candidates or seeds")
    if len(have) != N_CASES:
        sys.exit(f"ABORT: {len(have)} cases, the design fixes {N_CASES}")
    ref = a2_reference(a2, target)
    by = {(m["candidate"], int(m["seed"])): m for m in man}
    out, lines = [], []
    for (_, cand, seed), rec in pr.items():
        m = by[(cand, seed)]
        case = f"{target}:{pa2.label(cand)}:s{seed}"
        md = rec["metadata"]
        if (md["sample_fingerprint"], md["positions_used"]) != (m["sample_fingerprint"],
                                                                 m["positions_used"]):
            sys.exit(f"ABORT: {case} drew other learners or positions than the recorded PARC")
        if case not in ref:
            sys.exit(f"ABORT: {case} has no P2_standardization row in {a2}")
        z = np.load(folder / m["file"])
        feats, y = z["feats"], z["y"]
        old, oinfo = parc(feats, y, n_probe=N_PROBE, dim=DIM, seed=seed)
        if (oinfo["n_probe"], oinfo["dim"]) != (N_PROBE, DIM):
            sys.exit(f"ABORT: {case} probe {oinfo['n_probe']} PCA {oinfo['dim']}, expected "
                     f"{N_PROBE} and {DIM}")
        if not abs(old - float(rec["score"])) <= TOL:
            sys.exit(f"ABORT: {case} recomputed parc {old!r} differs from the recorded "
                     f"{rec['score']!r} by more than {TOL}")
        t0 = time.perf_counter()
        new, info = parc_scaled(feats, y, n_probe=N_PROBE, dim=DIM, seed=seed)
        secs = time.perf_counter() - t0
        if not abs(new - ref[case]) <= TOL:
            sys.exit(f"ABORT: {case} parc_scaled {new!r} differs from the e1_parta_a2 reference "
                     f"{ref[case]!r} by more than {TOL}")
        out.append({**rec, "estimator": EST, "score": float(new), "scoring_time": secs,
                    "uncertainty_signals": info})
        lines.append(f"SCORE {case} parc {old:.6f} (recorded {float(rec['score']):.6f}) "
                     f"parc_scaled {new:.6f} (e1_parta_a2 {ref[case]:.6f})")
    return out, lines


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="PARC with standardized components on the kept "
                                 "Part A2 KT features (docs/paperB_b8_parc_standardized_design.md)")
    ap.add_argument("--target", required=True, choices=pa2.TARGETS)
    ap.add_argument("--features", default="/projects/algl/dai.hany/e1_parta2/features")
    ap.add_argument("--parc", default=None, help="default tg1_parc_kt_<target>.jsonl")
    ap.add_argument("--a2", default="benchmark_final/e1_parta/e1_parta_a2.tsv")
    ap.add_argument("--code_root", default=".")
    ap.add_argument("--out", default=None, help="default tg1_parc_scaled_kt_<target>.jsonl")
    a = ap.parse_args(argv)
    out = Path(a.out or f"tg1_parc_scaled_kt_{a.target}.jsonl")
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    for rel, want in CODE.items():
        pa.pinned(Path(a.code_root) / rel, want, True)
    parc_file = Path(a.parc or f"tg1_parc_kt_{a.target}.jsonl")
    pa.pinned(parc_file, pa2.PARC_MD5[a.target], True)
    pa.pinned(Path(a.a2), A2_MD5, True)
    folder = Path(a.features) / a.target
    if not (folder / "manifest.jsonl").is_file():
        sys.exit(f"ABORT: {folder / 'manifest.jsonl'} is missing")
    print(f"settings: target {a.target}, {N_CASES} cases, probe {N_PROBE}, PCA {DIM}, tolerance "
          f"{TOL}; recorded {parc_file} {pa.md5(parc_file)}, e1_parta_a2 {pa.md5(a.a2)}, "
          f"manifest {pa.md5(folder / 'manifest.jsonl')}; {pa2.versions()}", flush=True)
    recs, lines = score_target(a.target, folder, parc_file, Path(a.a2))
    print("\n".join(lines))
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"wrote {len(recs)} records to {out} md5 {pa.md5(out)}")


if __name__ == "__main__":
    main()
