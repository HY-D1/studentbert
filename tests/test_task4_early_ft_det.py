from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "task4_early_ft_det", Path(__file__).resolve().parents[1] / "scripts" / "task4_early_ft_det.py")
det = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(det)


def args(out_dir: str) -> list[str]:
    return ["--model", "roberta-base", "--task", "airline", "--pooling", "cls", "--seed", "3",
            "--epochs", "3", "--out_dir", out_dir]


def test_flags_set_before_the_run_and_recorded() -> None:
    import torch

    seen = {}

    def fake_main(argv):
        seen["argv"] = argv
        seen["det"] = torch.are_deterministic_algorithms_enabled()
        seen["env"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        out = det.ft.out_path(argv[-1], "airline", "roberta-base", "cls", 3)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"epochs": []}))
        return 0

    real = det.ft.main
    det.ft.main = fake_main
    try:
        with tempfile.TemporaryDirectory() as t:
            assert det.main(args(t)) == 0
            rec = json.loads(det.ft.out_path(t, "airline", "roberta-base", "cls", 3).read_text())
    finally:
        det.ft.main = real
        torch.use_deterministic_algorithms(False)
    assert seen["det"] and seen["env"] == ":4096:8" and "--epochs" in seen["argv"]
    assert rec["deterministic"] is True and rec["train_fingerprint"] == "", "airline is local"


def test_refuses_an_existing_run() -> None:
    with tempfile.TemporaryDirectory() as t:
        out = det.ft.out_path(t, "airline", "roberta-base", "cls", 3)
        out.parent.mkdir(parents=True)
        out.write_text("{}")
        try:
            det.main(args(t))
        except SystemExit as e:
            assert str(e).startswith("ABORT"), e
        else:
            raise AssertionError("an existing run was not refused")


def main() -> None:
    tests = [test_flags_set_before_the_run_and_recorded, test_refuses_an_existing_run]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
