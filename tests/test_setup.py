"""Minimal tests to confirm the package imports and device helper works."""
import random
import sys

import numpy as np
import torch

from src.utils import get_device, set_seed


def test_get_device_returns_valid():
    assert get_device() in {"mps", "cuda", "cpu"}


def test_set_seed_runs():
    def draws():
        return random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist()

    set_seed(123)
    first = draws()
    set_seed(123)
    assert draws() == first, "set_seed must make python, numpy and torch draws repeatable"
    set_seed(124)
    assert draws() != first


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
