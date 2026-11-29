from __future__ import annotations

import sys

import numpy as np

from src.estimators.nleep import leep_from_resp


def test_one_class_is_refused() -> None:
    resp = np.full((4, 2), 0.5)
    try:
        leep_from_resp(resp, np.zeros(4, dtype=int))
    except ValueError as e:
        assert "two label classes" in str(e)
    else:
        raise AssertionError("a single class was scored")
    assert leep_from_resp(resp, np.array([0, 1, 0, 1])) < 0


def main() -> None:
    try:
        test_one_class_is_refused()
        print("ok   test_one_class_is_refused\n1 passed, 0 failed")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL test_one_class_is_refused: {e!r}\n0 passed, 1 failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
