from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "downstream_edubert_det", Path(__file__).resolve().parents[1] / "scripts" / "downstream_edubert_det.py")
det = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(det)


def test_flags_set_before_the_run() -> None:
    import torch

    seen = {}

    class Fake:
        @staticmethod
        def main():
            seen["det"] = torch.are_deterministic_algorithms_enabled()
            seen["cudnn"] = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
            seen["env"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")

    real = det.load_target
    det.load_target = lambda: Fake
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            assert det.main() == 0
    finally:
        det.load_target = real
        torch.use_deterministic_algorithms(False)
    assert seen == {"det": True, "cudnn": (True, False), "env": ":4096:8"}, seen
    assert buf.getvalue().startswith("deterministic=True cublas=:4096:8\n"), buf.getvalue()


def test_target_is_the_unchanged_script() -> None:
    mod = det.load_target()
    assert Path(mod.__file__).name == "downstream_edubert.py"
    assert callable(mod.main)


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
