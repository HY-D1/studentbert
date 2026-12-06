from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import torch

SOURCES = ("assist2017", "ednet", "junyi", "algebra2005", "bridge2006", "assist2009",
           "algebra2006")
RATES = ("3e-4", "3e-3")
NUMERIC_OK = "3e-3"
TARGET = "assist2017"
SEED = 42
EPOCHS = 20
RECIPE = {"epochs": EPOCHS, "batch_size": 64, "warmup_frac": 0.1, "n_students": 3000,
          "seed": SEED, "init": "pretrained"}
EPOCH = re.compile(r"^epoch\s+(\d+)\s+train_loss=(\S+)\s+val_AUC=(\S+)$", re.M)
TEST_AUC = re.compile(r"^test AUC\s*:\s*(\S+)$", re.M)


def run_type(target: str, source: str, rate: str, seed: int) -> str:
    return f"c4_{target}_from{source}_lr{rate}_n3000_seed{seed}"


def run_name(target: str, source: str, rate: str, seed: int) -> str:
    return f"edubert_{target}_{run_type(target, source, rate, seed)}"


def parse_log(text: str) -> dict:
    rows = [(int(e), float(loss), float(val)) for e, loss, val in EPOCH.findall(text)]
    test = TEST_AUC.findall(text)
    return {"epochs": [r[0] for r in rows],
            "finite": all(math.isfinite(x) for r in rows for x in r[1:]),
            "test_auc": float(test[-1]) if test else None,
            "traceback": "Traceback" in text}


def config_fails(cfg: dict, source: str, rate: str) -> list[str]:
    fails = [f"{k} {cfg.get(k)!r}, expected {v!r}" for k, v in RECIPE.items() if cfg.get(k) != v]
    if cfg.get("lr") != float(rate):
        fails.append(f"lr {cfg.get('lr')!r}, expected {float(rate)!r}")
    if not str(cfg.get("encoder_ckpt", "")).endswith(f"edubert_{source}_pretrain_full_encoder.pt"):
        fails.append(f"encoder {cfg.get('encoder_ckpt')!r} is not the {source} encoder")
    if Path(str(cfg.get("processed_dir", ""))).name != TARGET:
        fails.append(f"processed_dir {cfg.get('processed_dir')!r} is not {TARGET}")
    return fails


def check_run(name: str, logs: list[Path], ckpt_dir: Path, source: str,
              rate: str) -> tuple[str, list[str], float | None]:
    held = [p for p in logs if f"run={name} " in p.read_text(errors="replace")]
    if len(held) != 1:
        return "fail", [f"{len(held)} logs hold {name}, expected 1"], None
    log = parse_log(held[0].read_text(errors="replace"))
    if not log["finite"]:
        return ("numerical" if rate == NUMERIC_OK else "fail"), [
            f"{held[0].name}: a non-finite training loss or validation AUC"], log["test_auc"]
    fails = []
    if log["epochs"] != list(range(1, EPOCHS + 1)):
        fails.append(f"{len(log['epochs'])} epoch lines, expected 1 to {EPOCHS}")
    if log["traceback"]:
        fails.append("a traceback in the log")
    if log["test_auc"] is None:
        fails.append("no test AUC in the log")
    ck = ckpt_dir / f"{name}_best.pt"
    if not ck.is_file():
        fails.append(f"{ck} is missing")
    else:
        fails += config_fails(torch.load(ck, map_location="cpu", weights_only=True)["config"],
                              source, rate)
    return ("fail" if fails else "ok"), fails, log["test_auc"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--ckpt_dir", default="../checkpoints")
    a = ap.parse_args(argv)
    logs = [Path(p) for p in a.logs]
    ok, numerical, failed = [], [], []
    for source in SOURCES:
        for rate in RATES:
            name = run_name(TARGET, source, rate, SEED)
            state, notes, test = check_run(name, logs, Path(a.ckpt_dir), source, rate)
            if state == "ok":
                ok.append(test)
            elif state == "numerical":
                numerical.append(name)
                print(f"NUMERICAL FAILURE (recorded, not a gate failure): {name}: {notes[0]}")
            else:
                failed.append(name)
                for n in notes:
                    print(f"GATE FAIL: {name}: {n}")
    if failed:
        sys.exit(f"ABORT: pilot gate failed on {len(failed)} of {len(SOURCES) * len(RATES)} runs")
    print(f"GATE PASS: {len(ok)} runs complete with the recipe and their rate in the checkpoint "
          f"config, {len(numerical)} numerical failures at {NUMERIC_OK}; test AUC "
          f"{min(ok):.4f} to {max(ok):.4f}")


if __name__ == "__main__":
    main()
