from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn

from analysis import paperB_e1_parta as pa
from analysis.build_transfer_benchmark import q4

REPO = pa.REPO
KS = pa.KS
TARGETS = ("assist2017", "ednet", "junyi", "algebra2005", "bridge2006", "assist2009",
           "algebra2006")
SEEDS = (42, 1, 2)
N_STUDENTS, MAX_POSITIONS = 3000, 50000
CODE = {**pa.CODE,
        "analysis/paperB_e1_parta.py": "5528b5cd4dcb5e18b152db15b61e9f8b",
        "scripts/score_task2.py": "9fc21193f246aaff2c40178cef75251b",
        "src/estimators/features.py": "a3f9c3d09388dee858712e5b93605484",
        "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
        "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314",
        "analysis/lodo_regime.py": "0ad19e0fe300e5abf29e205df9d529bf"}
TASK2_MD5 = {"algebra2005": "268ff75c4c59a23b2fa4d9bcc85b60aa",
             "algebra2006": "d0f758940ee42bfdd8275e00ff12fe49",
             "assist2009": "5823dd2999f96921409b9cce5272d924",
             "assist2017": "f8a29e8c85e022e3306350ee159e31ff",
             "bridge2006": "38235d16b5d18d72d97bb9d8b9a9a0e0",
             "ednet": "59096f8a8941896c18ca60515ffdd9f2",
             "junyi": "bc1af53d5d042f25d57057952795dad0"}
PARC_MD5 = {"algebra2005": "79d7a17779247908f5f60aca72bcae6f",
            "algebra2006": "042568523fa3b24cd7826d8399c9eb8c",
            "assist2009": "e7b98c82b1ee1af19fcce299be4d5869",
            "assist2017": "50338441f0699dacd1f61279e957844e",
            "bridge2006": "ba9a9deea80a50e2fe2a17a687b731c8",
            "ednet": "10fef3f7fcb6ee9e6dbe0930c5d42eb5",
            "junyi": "b08e7ac34a877e28e760b2c77b083c17"}
EXECUTIONS_MD5 = "92a3e5250b50727f911fe6f09d4b225b"
RECORDED_123 = {4: ("-0.1837", 1, 2, "0.0090", "0.0278", 6),
                8: ("-0.1531", 2, 2, "0.0078", "0.0278", 4),
                16: ("-0.3197", 2, 2, "0.0080", "0.0278", 2)}
CKPT = re.compile(r"^edubert_([a-z0-9]+)_pretrain_full_encoder\.pt$")
CHECKS = ("recorded_parc", "P1", "P2", "P2_standardization", "P2_pca")
PER_K = ("recorded_nleep", "L1", "L2")
EVALUATOR = "analysis/evaluate_estimators.py"


def label(candidate: str) -> str:
    if candidate == "scratch":
        return candidate
    m = CKPT.match(candidate)
    if not m:
        sys.exit(f"ABORT: candidate {candidate} is neither scratch nor a full encoder")
    return f"src:{m.group(1)}"


def pin_code(repo: str) -> None:
    for rel, want in CODE.items():
        pa.pinned(Path(repo) / rel, want, True)


def versions() -> str:
    return (f"numpy {np.__version__}, scipy {scipy.__version__}, scikit-learn "
            f"{sklearn.__version__}")


def extract(a, feature_fn=None) -> None:
    out = Path(a.out_dir) / a.target
    if out.exists():
        sys.exit(f"ABORT: {out} exists; choose a new --out-dir")
    if not a.no_pin:
        pin_code(a.repo)
    if feature_fn is None:
        import torch

        if a.device == "cuda" and not torch.cuda.is_available():
            sys.exit("ABORT: no GPU; the recorded features were extracted on the gpu partition")
        sys.path.insert(0, str(Path(a.repo) / "scripts"))
        from score_task2 import features_like_logme as feature_fn
    target_dir = Path(a.processed) / a.target
    encoders = [Path(a.checkpoints) / f"edubert_{s}_pretrain_full_encoder.pt" for s in TARGETS]
    for p in [target_dir, *encoders]:
        if not p.exists():
            sys.exit(f"ABORT: {p} is missing")
    print(f"settings: target {a.target}, candidates scratch and {len(encoders)} encoders, seeds "
          f"{list(SEEDS)}, n_students {N_STUDENTS}, max_positions {MAX_POSITIONS}, split train, "
          f"device {a.device}", flush=True)
    out.mkdir(parents=True)
    with (out / "manifest.jsonl").open("w") as fh:
        for seed in SEEDS:
            for ck in [None, *encoders]:
                feats, y, meta, secs = feature_fn(
                    None if ck is None else str(ck), str(target_dir), seed=seed,
                    n_students=N_STUDENTS, max_positions=MAX_POSITIONS, device=a.device,
                    split="train")
                name = "scratch" if ck is None else ck.name
                f = out / f"{Path(name).stem}_s{seed}.npz"
                np.savez(f, feats=feats, y=y)
                fh.write(json.dumps({"candidate": name, "seed": seed, "file": f.name,
                                     "md5": pa.md5(f), "rows": int(y.size),
                                     "dim": int(feats.shape[1]), "dtype": str(feats.dtype),
                                     "sample_fingerprint": meta["sample_fingerprint"],
                                     "positions_used": meta["positions_used"],
                                     "load": meta["load"], "seconds": secs}) + "\n")
                fh.flush()
                print(f"EXTRACT target={a.target} seed={seed} cand={name} rows={y.size} "
                      f"dim={feats.shape[1]} md5={pa.md5(f)}", flush=True)
    print(f"wrote {out / 'manifest.jsonl'} md5 {pa.md5(out / 'manifest.jsonl')}")


def recorded(path: Path, target: str, estimators: set[str]) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        md = r["metadata"]
        if (r["estimator"] not in estimators or md.get("score_tag")
                or md.get("score_split", "train") != "train"
                or md.get("n_students_requested") != N_STUDENTS):
            continue
        if r["target"] != target:
            sys.exit(f"ABORT: {path} holds target {r['target']}, expected {target}")
        key = (r["estimator"], r["candidate"], int(r["seed"]))
        if key in out and out[key]["score"] != r["score"]:
            sys.exit(f"ABORT: {key} has two different scores in {path}")
        out[key] = r
    if not out:
        sys.exit(f"ABORT: no default-protocol records of {sorted(estimators)} in {path}")
    return out


def manifest(folder: Path) -> list[dict]:
    p = folder / "manifest.jsonl"
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing")
    out = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    for m in out:
        if pa.md5(folder / m["file"]) != m["md5"]:
            sys.exit(f"ABORT: {folder / m['file']} md5 differs from the manifest")
    return out


def score(a) -> None:
    out_tsv, out_ref = Path(f"{a.out}.tsv"), Path(f"{a.out}_ref.jsonl")
    if out_tsv.exists() or out_ref.exists():
        sys.exit(f"ABORT: {out_tsv} or {out_ref} exists; choose a new --out")
    pin = not a.no_pin
    if pin:
        pin_code(a.repo)
        pa.pinned(Path(a.task2), TASK2_MD5[a.target], True)
        pa.pinned(Path(a.parc), PARC_MD5[a.target], True)
    methods, constants, stubbed = pa.load_reference(Path(a.parc_repo), pin)
    if pin and stubbed:
        sys.exit(f"ABORT: methods.py needed empty modules ({stubbed}); run A2 in the environment "
                 "that imported it directly in A1")
    names = {k: f"nleep_k{k}_kt_causal" for k in KS}
    t2 = recorded(Path(a.task2), a.target, set(names.values()))
    pr = recorded(Path(a.parc), a.target, {"parc_kt_causal"})
    folder = Path(a.features) / a.target
    man = manifest(folder)
    have = [(m["candidate"], int(m["seed"])) for m in man]
    if len(set(have)) != len(have) or set(have) != {(c, s) for _, c, s in pr}:
        sys.exit("ABORT: the feature manifest and the recorded PARC file cover different "
                 "candidates or seeds")
    if pin and len(have) != len(SEEDS) * (1 + len(TARGETS)):
        sys.exit(f"ABORT: {len(have)} cases, the design fixes {len(SEEDS) * (1 + len(TARGETS))}")
    print(f"settings: target {a.target}, {len(have)} cases, probe {pa.N_PROBE}, PCA {pa.DIM}, K "
          f"{list(KS)}, recorded tolerance {pa.TOL_RECORDED}; task2 {pa.md5(a.task2)}, parc "
          f"{pa.md5(a.parc)}, manifest {pa.md5(folder / 'manifest.jsonl')}; import "
          f"{'direct' if not stubbed else stubbed}; {versions()}", flush=True)
    rows, refs = [], []
    for m in man:
        cand, seed = m["candidate"], int(m["seed"])
        case = f"{a.target}:{label(cand)}:s{seed}"
        rec = {k: t2.get((names[k], cand, seed)) for k in KS}
        if None in rec.values():
            sys.exit(f"ABORT: {case} lacks a recorded NLEEP score")
        rec_p = pr[("parc_kt_causal", cand, seed)]
        for r in (rec_p, *rec.values()):
            md = r["metadata"]
            if ((md["sample_fingerprint"], md["positions_used"])
                    != (m["sample_fingerprint"], m["positions_used"])):
                sys.exit(f"ABORT: {case} drew other learners or positions than the recorded "
                         f"{r['estimator']}")
        z = np.load(folder / m["file"])
        feats, y = z["feats"], z["y"]
        t0 = time.perf_counter()
        pc = pa.parc_case(methods, feats, y, seed)
        if (pc["n_probe"], pc["pca_dim"]) != (pa.N_PROBE, pa.DIM):
            sys.exit(f"ABORT: {case} probe {pc['n_probe']} PCA {pc['pca_dim']}, expected "
                     f"{pa.N_PROBE} and {pa.DIM}")
        nl = pa.nleep_case(methods, constants, feats, y, seed, case)
        got = [("recorded_parc", "", pc["parc"], float(rec_p["score"]))]
        got += [("recorded_nleep", k, nl[k]["nleep"], float(rec[k]["score"])) for k in KS]
        for chk, k, ours, want in got:
            if abs(ours - want) > pa.TOL_RECORDED:
                sys.exit(f"ABORT: {case} recomputed {chk} {k} {ours!r} differs from the recorded "
                         f"{want!r} by {abs(ours - want):.1e}; no comparison made")
        rows += [("kt", case, *g) for g in got]
        rows += [("kt", case, "P1", "", pc["parc_scaled"], pc["after"]),
                 ("kt", case, "P2", "", pc["parc"], pc["official"]),
                 ("kt", case, "P2_standardization", "", pc["parc"], pc["parc_scaled"]),
                 ("kt", case, "P2_pca", "", pc["parc_scaled"], pc["official"])]
        for k in KS:
            rows += [("kt", case, "L1", k, nl[k]["step"], nl[k]["ref_step"]),
                     ("kt", case, "L2", k, nl[k]["nleep"], nl[k]["reference"])]
            refs.append({**rec[k], "estimator": f"nleep_ref_k{k}_kt_causal",
                         "score": nl[k]["reference"], "feature_extraction_time": math.nan,
                         "scoring_time": math.nan, "peak_memory_mb": None,
                         "uncertainty_signals": {}})
        print(f"SCORE {case} parc {pc['parc']:.6f} official {pc['official']:.6f} "
              + " ".join(f"k{k} {nl[k]['nleep']:.6f} ref {nl[k]['reference']:.6f}" for k in KS)
              + f" ({time.perf_counter() - t0:.0f}s)", flush=True)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(pa.COLS)
        w.writerows([(*r[:4], repr(r[4]), repr(r[5]), repr(abs(r[4] - r[5]))) for r in rows])
    out_ref.write_text("".join(json.dumps(r) + "\n" for r in refs))
    print(f"wrote {out_tsv} md5 {pa.md5(out_tsv)}")
    print(f"wrote {out_ref} md5 {pa.md5(out_ref)}")


def read_part(stem: str) -> list[tuple]:
    p = Path(f"{stem}.tsv")
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing")
    with p.open(newline="") as fh:
        rd = csv.reader(fh, delimiter="\t")
        if next(rd) != list(pa.COLS):
            sys.exit(f"ABORT: {p} has another header")
        return [(g, case, chk, int(k) if k else "", float(o), float(r), abs(float(o) - float(r)))
                for g, case, chk, k, o, r, _ in rd]


def a1_checks(rows: list[tuple]) -> tuple[dict, list[str]]:
    as_synthetic = [("synthetic", *r[1:]) for r in rows]
    s = pa.summarize(as_synthetic)["synthetic"]
    return s, [ln.replace("Part A1", "Part A2") for ln in pa.verdicts({"synthetic": s})]


def sign_question(a, refs: list[str], prefix: str) -> dict:
    cmd = [sys.executable, str(Path(a.evaluator).resolve()), "--executions",
           str(Path(a.executions).resolve()), "--scores",
           *[str(Path(p).resolve()) for p in [*a.task2, *refs]], "--out-prefix",
           str(Path(prefix).resolve())]
    done = subprocess.run(cmd, cwd=a.repo, env={**os.environ, "PYTHONPATH": str(a.repo)},
                          capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"ABORT: the evaluator failed: {done.stderr[-2000:]}")
    with open(f"{prefix}_summary.tsv", newline="") as fh:
        summ = {(r["estimator"], r["view"]): r for r in csv.DictReader(fh, delimiter="\t")
                if r["track"] == "B"}
    with open(f"{prefix}_cells.tsv", newline="") as fh:
        cells = [r for r in csv.DictReader(fh, delimiter="\t")
                 if r["track"] == "B" and r["view"] == "pretrained" and r["rho"] != ""]
    out = {}
    for k in KS:
        for name in (f"nleep_k{k}_kt_causal", f"nleep_ref_k{k}_kt_causal"):
            r = summ.get((name, "pretrained"))
            if r is None:
                sys.exit(f"ABORT: the evaluator has no pretrained row for {name}")
            rhos = [float(c["rho"]) for c in cells if c["estimator"] == name]
            out[name] = {"judged": (int(r["rankings"]), q4(r["rho"]), int(r["top1"]),
                                    int(r["equivalent"]), q4(r["mean_regret"]),
                                    q4(r["max_regret"]), int(r["negative_choices"])),
                         "below_zero": sum(x < 0 for x in rhos), "n": len(rhos),
                         "rho": float(r["rho"])}
        got = out[f"nleep_k{k}_kt_causal"]["judged"]
        if got != (21, *RECORDED_123[k]):
            sys.exit(f"ABORT: our NLEEP K={k} is judged {got}, 12.3 records "
                     f"{(21, *RECORDED_123[k])}; 12.3 not reproduced")
    return out


def signed(x: str) -> str:
    return x if x.startswith("-") else f"+{x}"


def report(a) -> None:
    md_out, tsv_out, prefix = Path(f"{a.out}.md"), Path(f"{a.out}.tsv"), f"{a.out}_eval"
    if any(p.exists() for p in (md_out, tsv_out, Path(f"{prefix}_summary.tsv"))):
        sys.exit(f"ABORT: outputs for {a.out} exist; choose a new --out")
    pin = not a.no_pin
    if pin:
        pin_code(a.repo)
        if Path(a.evaluator).resolve() != (Path(a.repo) / EVALUATOR).resolve():
            sys.exit(f"ABORT: the sign question uses {EVALUATOR} unchanged")
        pa.pinned(Path(a.executions), EXECUTIONS_MD5, True)
        named = {Path(p).name: p for p in a.task2}
        if set(named) != {f"tg1_task2_kt_{t}.jsonl" for t in TARGETS}:
            sys.exit("ABORT: --task2 must name the seven tg1_task2_kt_<target>.jsonl files")
        for t in TARGETS:
            pa.pinned(Path(named[f"tg1_task2_kt_{t}.jsonl"]), TASK2_MD5[t], True)
    rows, refs, inputs = [], [], []
    for stem in a.parts:
        rows += read_part(stem)
        ref = Path(f"{stem}_ref.jsonl")
        pa.pinned(ref, "", False)
        refs.append(str(ref))
        inputs += [f"{Path(stem).name}.tsv {pa.md5(f'{stem}.tsv')}", f"{ref.name} {pa.md5(ref)}"]
    expect = {(c, "") for c in CHECKS} | {(c, k) for c in PER_K for k in KS}
    by_case: dict = {}
    for r in rows:
        by_case.setdefault(r[1], []).append((r[2], r[3]))
    for case, got in by_case.items():
        if len(got) != len(expect) or set(got) != expect:
            sys.exit(f"ABORT: {case} lacks or repeats a check")
    n_cases = len(TARGETS) * len(SEEDS) * (1 + len(TARGETS))
    if pin and len(by_case) != n_cases:
        sys.exit(f"ABORT: {len(by_case)} cases, the design fixes {n_cases}")
    rec = [r for r in rows if r[2].startswith("recorded")]
    rec_max = max(r[6] for r in rec)
    if rec_max > pa.TOL_RECORDED:
        sys.exit(f"ABORT: a recomputed score differs from the recorded one by {rec_max:.1e}")
    s, lines = a1_checks(rows)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    sign = sign_question(a, refs, prefix)
    for k in KS:
        o, r = sign[f"nleep_k{k}_kt_causal"], sign[f"nleep_ref_k{k}_kt_causal"]
        lines.append(f"Sign question, K = {k}: mean Spearman over {r['judged'][0]} rankings, ours "
                     f"{signed(o['judged'][1])} (12.3 reproduced), reference "
                     f"{signed(r['judged'][1])}; the reference mean is "
                     f"{'below' if r['rho'] < 0 else 'not below'} zero.")
    evals = ", ".join(f"{Path(f'{prefix}_{x}').name} {pa.md5(f'{prefix}_{x}')}"
                      for x in ("summary.tsv", "cells.tsv"))
    settings = (f"targets {len(TARGETS)}, seeds {list(SEEDS)}, n_students {N_STUDENTS}, "
                f"max_positions {MAX_POSITIONS}, probe {pa.N_PROBE}, PCA {pa.DIM}, K {list(KS)}, "
                f"tolerances P {pa.TOL_PARC} L {pa.TOL_LEEP} recorded {pa.TOL_RECORDED}, "
                f"Spearman bar {pa.MIN_RHO}; reference imported directly in every score job; "
                f"{versions()}; executions {pa.md5(a.executions)}; parts {', '.join(inputs)}; "
                f"evaluator outputs {evals}")
    print(f"settings: {settings}", flush=True)
    p1, p2 = s[("P1", "")], s[("P2", "")]
    out = ["# E1 Part A2: NLEEP and PARC against reference code, knowledge tracing", "",
           f"Design docs/paperB_e1_nleep_parc_check_design.md with "
           f"docs/paperB_e1_partA_amendment3.md. Settings: {settings}. Recomputed parc and nleep "
           f"(K = 4, 8, 16) equal the recorded scores within 1e-6 on {len(rec)} records (largest "
           f"difference {rec_max:.1e}). P1 reduces the probe rows with our PCA at parc_scaled's "
           f"dimension.", "", "## PARC", "",
           "| group | cases | probe rows | P1 within 1e-6 | P1 largest | P2 within 1e-6 | "
           "P2 largest | standardization part largest | PCA part largest | P3 parc | "
           "P3 parc_scaled |",
           "|---|---|---|---|---|---|---|---|---|---|---|",
           f"| kt | {s['cases']} | {pa.N_PROBE} | {p1[0]} of {p1[1]} | {p1[2]:.1e} | "
           f"{p2[0]} of {p2[1]} | {p2[2]:.1e} | {s[('P2_standardization', '')]:.1e} | "
           f"{s[('P2_pca', '')]:.1e} | {s[('P3', 'parc')]:+.4f} | "
           f"{s[('P3', 'parc_scaled')]:+.4f} |", "", "## NLEEP", "",
           "| K | L1 within 1e-9 | L1 largest | L2 Spearman |", "|---|---|---|---|"]
    for k in KS:
        l1 = s[("L1", k)]
        out.append(f"| {k} | {l1[0]} of {l1[1]} | {l1[2]:.1e} | {s[('L2', k)]:+.4f} |")
    out += ["", "## Sign question (12.3 judging, pretrained view)", "",
            "| estimator | rankings | rho | rankings with rho below 0 | top-1 | tied with best | "
            "regret mean / max | negative picks |", "|---|---|---|---|---|---|---|---|"]
    for k in KS:
        for name in (f"nleep_k{k}_kt_causal", f"nleep_ref_k{k}_kt_causal"):
            v = sign[name]
            n, rho, top1, eq, mean_r, max_r, neg = v["judged"]
            out.append(f"| {name} | {n} | {signed(rho)} | {v['below_zero']} of {v['n']} | "
                       f"{top1}/{n} | {eq}/{n} | {mean_r} / {max_r} | {neg} |")
    out += ["", "## Verdicts", ""] + [f"- {ln}" for ln in lines]
    md_out.write_text("\n".join(out) + "\n")
    with tsv_out.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(pa.COLS)
        w.writerows([(*r[:4], repr(r[4]), repr(r[5]), repr(r[6])) for r in rows])
    for ln in lines:
        print(ln)
    print(f"wrote {md_out} md5 {pa.md5(md_out)}")
    print(f"wrote {tsv_out} md5 {pa.md5(tsv_out)}")


def main(argv: list[str] | None = None, feature_fn=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    e = sub.add_parser("extract", help="GPU: save the 12.3 features of one target")
    e.add_argument("--target", required=True, choices=TARGETS)
    e.add_argument("--processed", default="../processed")
    e.add_argument("--checkpoints", default="../checkpoints")
    e.add_argument("--device", default="cuda")
    e.add_argument("--out-dir", required=True)
    s = sub.add_parser("score", help="CPU: recorded check and A1 checks on one target")
    s.add_argument("--target", required=True)
    s.add_argument("--features", required=True, help="the extract step's --out-dir")
    s.add_argument("--task2", required=True, help="tg1_task2_kt_<target>.jsonl")
    s.add_argument("--parc", required=True, help="tg1_parc_kt_<target>.jsonl")
    s.add_argument("--parc-repo", required=True, help="clone of dbolya/parc at ddfca43")
    s.add_argument("--out", required=True, help="output stem: <out>.tsv and <out>_ref.jsonl")
    r = sub.add_parser("report", help="CPU: all targets, then the sign question")
    r.add_argument("--parts", nargs="+", required=True, help="the score step's --out stems")
    r.add_argument("--task2", nargs="+", required=True)
    r.add_argument("--executions", required=True)
    r.add_argument("--evaluator", default=str(REPO / EVALUATOR))
    r.add_argument("--out", required=True, help="output stem: <out>.md and <out>.tsv")
    for p in (e, s, r):
        p.add_argument("--repo", default=str(REPO))
        p.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    if a.step == "extract":
        extract(a, feature_fn)
    elif a.step == "score":
        score(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
