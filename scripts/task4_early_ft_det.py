from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "task4_early_ft", Path(__file__).resolve().parent / "task4_early_ft.py")
ft = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft)


def train_fingerprint(task: str) -> str:
    hub, cfg, _ = ft.ex.TASKS[task]
    if hub == "local":
        return ""
    from datasets import load_dataset

    return load_dataset(hub, cfg, split="train")._fingerprint


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("--model", "--task", "--pooling", "--out_dir"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, required=True)
    a, _ = ap.parse_known_args(argv)
    out = ft.out_path(a.out_dir, a.task, a.model, a.pooling, a.seed)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; deterministic runs need a fresh out_dir")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rc = ft.main(argv)
    record = json.loads(out.read_text())
    record.update(deterministic=True, cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                  train_fingerprint=train_fingerprint(a.task))
    out.write_text(json.dumps(record, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
