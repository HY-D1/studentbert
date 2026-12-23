from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path

from scripts import finetune_edubert_det as det


def test_flags_set_before_the_run() -> None:
    import torch

    seen = {}

    class Fake:
        @staticmethod
        def main():
            seen["det"] = torch.are_deterministic_algorithms_enabled()
            seen["cudnn"] = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
            seen["env"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

    real, argv = det.load_target, sys.argv
    det.load_target = lambda: Fake
    sys.argv = ["x", "--max_seq_len", "10", "--run_type", "a b"]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            assert det.main() == 0
    finally:
        det.load_target, sys.argv = real, argv
        torch.use_deterministic_algorithms(False)
    assert seen == {"det": True, "cudnn": (True, False), "env": ":4096:8"}, seen
    want = "deterministic=True cublas=:4096:8\nargs: --max_seq_len 10 --run_type 'a b'\n"
    assert buf.getvalue() == want, buf.getvalue()


def test_target_is_the_unchanged_script() -> None:
    mod = det.load_target()
    assert Path(mod.__file__).name == "finetune_edubert.py"
    assert callable(mod.main) and callable(mod.first_n_students)


def main() -> None:
    tests = [test_flags_set_before_the_run, test_target_is_the_unchanged_script]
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
