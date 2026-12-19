from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

SOURCES = ("assist2017", "ednet", "junyi", "algebra2005", "bridge2006", "assist2009",
           "algebra2006")
REGIMES = ("probe", "block", "lpft")
TARGET = "assist2017"
SEED = 42
EPOCHS = 20
LP_EPOCHS = 5
PAIRS = 49
LIMIT_GPU_H = 150.0
RECIPE = {"epochs": EPOCHS, "lp_epochs": LP_EPOCHS, "batch_size": 64, "lr": 1e-3,
          "warmup_frac": 0.1, "dropout": 0.1, "max_seq_len": 512, "d_model": 256,
          "n_layers": 6, "n_students": 3000, "seed": SEED}
EPOCH = re.compile(r"^(epoch|lp_epoch)\s+(\d+)\s+train_loss=(\S+)\s+val_AUC=(\S+)$", re.M)
TEST_AUC = re.compile(r"^test AUC\s*:\s*(\S+)$", re.M)


def run_type(regime: str, target: str, source: str, seed: int) -> str:
    return f"c5_{regime}_{target}_from{source}_n3000_seed{seed}"


def run_name(regime: str, target: str, source: str, seed: int) -> str:
    return f"edubert_{target}_{run_type(regime, target, source, seed)}"


def json_line(text: str, prefix: str) -> dict | None:
    rows = [ln[len(prefix):] for ln in text.splitlines() if ln.startswith(prefix)]
    return json.loads(rows[-1]) if len(rows) == 1 else None


def parse_log(text: str) -> dict:
    rows = EPOCH.findall(text)
    test = TEST_AUC.findall(text)
    return {"epochs": [int(e) for k, e, _, _ in rows if k == "epoch"],
            "lp_epochs": [int(e) for k, e, _, _ in rows if k == "lp_epoch"],
            "finite": all(math.isfinite(float(x)) for r in rows for x in r[2:]),
            "test_auc": float(test[-1]) if len(test) == 1 else None,
            "traceback": "Traceback" in text,
            "settings": json_line(text, "c5 settings: "),
            "result": json_line(text, "c5 result: ")}


def settings_fails(cfg: dict, regime: str, source: str) -> list[str]:
    fails = [f"{k} {cfg.get(k)!r}, expected {v!r}" for k, v in RECIPE.items() if cfg.get(k) != v]
    if cfg.get("regime") != regime:
        fails.append(f"regime {cfg.get('regime')!r}, expected {regime!r}")
    if not str(cfg.get("encoder_ckpt", "")).endswith(f"edubert_{source}_pretrain_full_encoder.pt"):
        fails.append(f"encoder {cfg.get('encoder_ckpt')!r} is not the {source} encoder")
    if Path(str(cfg.get("processed_dir", ""))).name != TARGET:
        fails.append(f"processed_dir {cfg.get('processed_dir')!r} is not {TARGET}")
    return fails


def result_fails(res: dict, regime: str) -> list[str]:
    if regime == "lpft":
        ok = res.get("lp_frozen_checked", 0) > 0 and res.get("frozen_checked") == 0
    else:
        ok = res.get("frozen_checked", 0) > 0
    return [] if ok else [f"frozen-tensor counts {res} do not fit regime {regime}"]


def check_run(regime: str, source: str, logs: list[Path]) -> tuple[list[str], dict | None]:
    name = run_name(regime, TARGET, source, SEED)
    held = [p for p in logs if f"run={name} " in p.read_text(errors="replace")]
    if len(held) != 1:
        return [f"{len(held)} logs hold {name}, expected 1"], None
    log = parse_log(held[0].read_text(errors="replace"))
    fails = []
    if not log["finite"]:
        fails.append("a non-finite training loss or validation AUC")
    if log["epochs"] != list(range(1, EPOCHS + 1)):
        fails.append(f"{len(log['epochs'])} epoch lines, expected 1 to {EPOCHS}")
    want_lp = list(range(1, LP_EPOCHS + 1)) if regime == "lpft" else []
    if log["lp_epochs"] != want_lp:
        fails.append(f"{len(log['lp_epochs'])} lp_epoch lines, expected {len(want_lp)}")
    if log["traceback"]:
        fails.append("a traceback in the log")
    if log["test_auc"] is None:
        fails.append("not exactly one test AUC line")
    if log["settings"] is None or log["result"] is None:
        return fails + ["not exactly one c5 settings line and one c5 result line"], None
    fails += settings_fails(log["settings"], regime, source)
    fails += result_fails(log["result"], regime)
    return fails, log["result"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--n_seeds", type=int, choices=(2, 3), default=3)
    a = ap.parse_args(argv)
    logs = [Path(p) for p in a.logs]
    results, failed = {}, 0
    for regime in REGIMES:
        for source in SOURCES:
            fails, res = check_run(regime, source, logs)
            for f in fails:
                print(f"GATE FAIL: {run_name(regime, TARGET, source, SEED)}: {f}")
            failed += bool(fails)
            if not fails:
                results[regime, source] = res
    for source in SOURCES:
        p, b = results.get(("probe", source)), results.get(("block", source))
        if p and b and not b["trained"] > p["trained"]:
            failed += 1
            print(f"GATE FAIL: {source}: block trains {b['trained']} tensors, probe {p['trained']}")
    n = len(SOURCES) * len(REGIMES)
    if failed:
        sys.exit(f"ABORT: pilot gate failed on {failed} checks over {n} runs")
    total = 0.0
    for regime in REGIMES:
        secs = [results[regime, s]["wall_seconds"] for s in SOURCES]
        hours = sum(secs) / len(secs) * PAIRS * a.n_seeds / 3600
        total += hours
        aucs = [results[regime, s]["test_auc"] for s in SOURCES]
        print(f"{regime}: wall seconds {min(secs):.0f} to {max(secs):.0f}, test AUC "
              f"{min(aucs):.4f} to {max(aucs):.4f}, projected {hours:.1f} GPU-hours for "
              f"{PAIRS * a.n_seeds} runs")
    runs = PAIRS * a.n_seeds * len(REGIMES)
    print(f"projection: {total:.1f} GPU-hours for {runs} runs ({a.n_seeds} seeds), from the "
          f"{TARGET} pilot only; limit {LIMIT_GPU_H:.0f}")
    if total > LIMIT_GPU_H:
        sys.exit(f"ABORT: projected {total:.1f} GPU-hours exceeds {LIMIT_GPU_H:.0f}; the design "
                 "drops seed 2 through an amendment")
    print(f"GATE PASS: {n} pilot runs complete with the recipe, frozen tensors unchanged, "
          f"projected {total:.1f} GPU-hours")


if __name__ == "__main__":
    main()
