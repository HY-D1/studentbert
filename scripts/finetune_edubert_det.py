from __future__ import annotations

import importlib.util
import os
import shlex
import sys
from pathlib import Path


def load_target():
    spec = importlib.util.spec_from_file_location(
        "finetune_edubert", Path(__file__).resolve().parent / "finetune_edubert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"deterministic=True cublas={os.environ['CUBLAS_WORKSPACE_CONFIG']}", flush=True)
    print(f"args: {shlex.join(sys.argv[1:])}", flush=True)
    load_target().main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
