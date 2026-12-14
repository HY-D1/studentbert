from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE = {"scripts/split_bootstrap_kt.py": "6186d3ae72fdc997407762d1d4f35fad",
        "scripts/finetune_edubert.py": "6e2f70315b430e873c2e94f032309aed",
        "docs/paperB_c4_lr_sweep_amendment2.md": "dde0aba96e6f57db0742528f4150f8b6"}
SEEDS = (42, 1, 2)
REC = "1e-3"
WINS_NEEDED = 3
TOL = 5e-5
EPS = 1e-12
PAIR_COLS = ["target", "best", "best_rate", "pick", "pick_rate", "seeds", "wins"]


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_code() -> None:
    for rel, want in CODE.items():
        if md5(REPO / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(REPO / rel)}, expected {want}")


def read_pairs(path: str) -> list[dict]:
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        if not set(PAIR_COLS) <= set(rd.fieldnames or []):
            sys.exit(f"ABORT: {path} lacks the columns {PAIR_COLS}")
        rows = list(rd)
    for r in rows:
        if tuple(int(s) for s in r["seeds"].split()) != SEEDS:
            sys.exit(f"ABORT: pair {r['target']} has seeds {r['seeds']}, expected {SEEDS}")
        r["wins"] = int(r["wins"])
    return rows


def c4_run(t: str, src: str, rate: str, s: int) -> str:
    return f"edubert_{t}_c4_{t}_from{src.removeprefix('src:')}_lr{rate}_n3000_seed{s}"


def recorded_rec(executions: str, t: str, src: str) -> dict:
    got: dict = {}
    with open(executions, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r["track"] == "B" and r["budget"] == "n3000" and r["metric"] == "test_auc"
                    and r["target_dataset"] == t and r["candidate"] == src
                    and r["valid_for_primary_analysis"] == "yes" and r["finetune_seed"]
                    and int(r["finetune_seed"]) in SEEDS):
                s = int(r["finetune_seed"])
                if s in got:
                    sys.exit(f"ABORT: two primary Track B N=3000 rows for {t} {src} seed {s}")
                got[s] = (r["run_id"], float(r["value"]))
    if sorted(got) != sorted(SEEDS):
        sys.exit(f"ABORT: executions has {t} {src} at seeds {sorted(got)}, expected {SEEDS}")
    return got


def recorded_c4(values: str, t: str, src: str, rate: str) -> dict:
    got: dict = {}
    with open(values, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if (r["target"], f"src:{r['source']}", r["rate"]) == (t, src, rate):
                s = int(r["seed"])
                if s in got or not r["test_auc"]:
                    sys.exit(f"ABORT: values row for {t} {src} {rate} seed {s} is doubled or empty")
                got[s] = (c4_run(t, src, rate, s), float(Decimal(r["test_auc"])))
    if sorted(got) != sorted(SEEDS):
        sys.exit(f"ABORT: values has {t} {src} {rate} at seeds {sorted(got)}, expected {SEEDS}")
    return got


def side_runs(pair: dict, side: str, executions: str, values: str) -> dict:
    t, src, rate = pair["target"], pair[side], pair[f"{side}_rate"]
    return recorded_rec(executions, t, src) if rate == REC else recorded_c4(values, t, src, rate)


def q(x: float) -> str:
    return f"{Decimal(repr(float(x))).quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP):+}"


def label(lo: float, hi: float, wins: int) -> tuple[str, str]:
    excl = lo > 0 or hi < 0
    if excl and wins >= WINS_NEEDED:
        return "robust failure", f"interval excludes zero, best ahead on {wins}/{len(SEEDS)} seeds"
    why = [] if excl else ["interval includes zero"]
    if wins < WINS_NEEDED:
        why.append(f"best ahead on only {wins}/{len(SEEDS)} seeds")
    return "near-tie", ", ".join(why)


def score_pair(pair: dict, runs: dict, processed_root: str, ckpt_dir: str, boots: int,
               boot_seed: int, device: str) -> tuple[dict, list[tuple]]:
    import numpy as np
    import torch

    from src.data.dataset import InteractionDataset

    sb = load_module("split_bootstrap_kt", "scripts/split_bootstrap_kt.py")
    fte = load_module("finetune_edubert", "scripts/finetune_edubert.py")
    ds = InteractionDataset(str(Path(processed_root) / pair["target"]), "test", 512)
    preds, checks, y0, own0, n0 = {}, [], None, None, 0
    for side in ("best", "pick"):
        for s in SEEDS:
            run, want = runs[side][s]
            ck = torch.load(Path(ckpt_dir) / f"{run}_best.pt", map_location=device,
                            weights_only=True)
            cfg = ck.get("config") or {}
            model = fte.EduBERTForKT(num_skills=ck["num_skills"], d_model=cfg.get("d_model", 256),
                                     n_layers=cfg.get("n_layers", 6),
                                     dropout=cfg.get("dropout", 0.1),
                                     max_len=cfg.get("max_seq_len", 512)).to(device)
            model.load_state_dict(ck["model_state"])
            y, p, own, n = sb.predict(model, ds, device)
            if y0 is not None and not (np.array_equal(y0, y) and np.array_equal(own0, own)):
                sys.exit(f"ABORT: {run} sees different test positions from the first checkpoint")
            y0, own0, n0 = y, own, n
            got = sb.auc(y, p)
            diff = abs(got - want)
            checks.append((run, got, want, diff))
            print(f"CHECK {run} test AUC recomputed {got:.8f} recorded {want:.8f} diff "
                  f"{diff:.2e}", flush=True)
            if diff > TOL + EPS:
                sys.exit(f"ABORT: {run} does not reproduce its recorded test AUC "
                         f"(diff {diff:.2e} > {TOL:g})")
            preds[(side, s)] = p
    pa = [preds[("pick", s)] for s in SEEDS]
    pbst = [preds[("best", s)] for s in SEEDS]
    per_seed = [sb.auc(y0, b) - sb.auc(y0, a) for a, b in zip(pa, pbst, strict=True)]
    dist = sb.bootstrap(y0, own0, pa, pbst, n0, boots, np.random.default_rng(boot_seed))
    lo, hi = (float(x) for x in np.percentile(dist, [2.5, 97.5]))
    lab, why = label(lo, hi, pair["wins"])
    return {"target": pair["target"], "best": pair["best"], "best_rate": pair["best_rate"],
            "pick": pair["pick"], "pick_rate": pair["pick_rate"], "learners": n0,
            "positions": int(y0.size), "best_minus_pick": float(np.mean(per_seed)), "ci_low": lo,
            "ci_high": hi, "p_boot_gt0": float(np.mean(dist > 0)),
            "seeds_positive_recomputed": sum(d > 0 for d in per_seed), "wins": pair["wins"],
            "per_seed": " ".join(f"{d:+.6f}" for d in per_seed), "label": lab,
            "reason": why}, checks


def report(a, rows: list[dict], checks: list[tuple]) -> list[str]:
    L = ["# C4 outcome 4: learner-level bootstrap of the failure pairs (D3 rule, three seeds)", "",
         f"Amendment 2 of docs/paperB_c4_lr_sweep_design.md ({CODE['docs/paperB_c4_lr_sweep_amendment2.md']}): "
         "the saved best checkpoints re-scored on the test learners as "
         "scripts/split_bootstrap_kt.py does (the same learner resample for every checkpoint, "
         f"the statistic the mean over seeds 42, 1, 2 of best minus pick), {a.boots} resamples, "
         f"boot seed {a.boot_seed} for each pair. Robust failure: the interval excludes zero and "
         f"the best is ahead on {WINS_NEEDED}/{len(SEEDS)} seeds (seed counts from the analysis "
         "pairs file); otherwise near-tie.", "",
         f"Inputs: {Path(a.pairs).name} {md5(a.pairs)}, {Path(a.values).name} {md5(a.values)}, "
         f"{Path(a.executions).name} {md5(a.executions)}. Code: "
         + ", ".join(f"{Path(k).name} {v}" for k, v in CODE.items() if k.endswith(".py")) + ".",
         ""]
    if not rows:
        return L + ["No pair: the analysis found no failure target whose H-score picks differ "
                    "from the tuned best, so no checkpoint was scored."]
    worst = max(c[3] for c in checks)
    L += [f"Checks: {len(checks)} checkpoints, each reproducing its recorded test AUC (C4: the "
          "4 dp log value; 1e-3: executions.tsv) within "
          f"{worst:.2e} (limit {TOL:g}).", "",
          "| target | best (rate) | pick (rate) | learners | best minus pick | 95% interval | "
          "P(>0) | best ahead (recorded / recomputed) | label |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['target']} | {r['best'].removeprefix('src:')} ({r['best_rate']}) | "
                 f"{r['pick'].removeprefix('src:')} ({r['pick_rate']}) | {r['learners']} | "
                 f"{q(r['best_minus_pick'])} | [{q(r['ci_low'])}, {q(r['ci_high'])}] | "
                 f"{r['p_boot_gt0']:.4f} | {r['wins']}/3 / {r['seeds_positive_recomputed']}/3 | "
                 f"{r['label']} ({r['reason']}) |")
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="the C4 analysis <stem>_pairs.tsv")
    ap.add_argument("--values", required=True, help="the C4 analysis <stem>_values.tsv")
    ap.add_argument("--executions", required=True)
    ap.add_argument("--processed_root", default="../processed")
    ap.add_argument("--ckpt_dir", default="../checkpoints")
    ap.add_argument("--boots", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True, help="stem: <stem>_report.md, _summary.tsv, "
                                                 "_checks.json")
    a = ap.parse_args(argv)
    check_code()
    out = {k: Path(f"{a.out}{k}") for k in ("_report.md", "_summary.tsv", "_checks.json")}
    if any(p.exists() for p in out.values()):
        sys.exit(f"ABORT: an output of {a.out} exists; give a new --out")
    rows, checks = [], []
    for pair in read_pairs(a.pairs):
        runs = {side: side_runs(pair, side, a.executions, a.values) for side in ("best", "pick")}
        row, ck = score_pair(pair, runs, a.processed_root, a.ckpt_dir, a.boots, a.boot_seed,
                             a.device)
        rows.append(row)
        checks += ck
    text = "\n".join(report(a, rows, checks)) + "\n"
    if chr(0x2014) in text:
        sys.exit("ABORT: em dash in the report")
    if rows:
        with out["_summary.tsv"].open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()}
                        for r in rows)
    out["_checks.json"].write_text(json.dumps(
        [{"run": c[0], "recomputed": c[1], "recorded": c[2], "abs_diff": c[3]} for c in checks],
        indent=1) + "\n")
    out["_report.md"].write_text(text)
    print(text)
    print(f"wrote {out['_report.md'].name} md5 {md5(out['_report.md'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
