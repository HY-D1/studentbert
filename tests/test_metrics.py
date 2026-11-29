from __future__ import annotations

import sys

import numpy as np

from src.eval.metrics import auc, ece


def test_ece_by_hand() -> None:
    y = np.array([0, 1, 1, 1])
    p = np.array([0.05, 0.15, 0.95, 1.0])
    assert abs(ece(y, p) - (0.05 + 0.85 + 2 * 0.025) / 4) < 1e-12, "1.0 falls in the last bin"
    assert ece(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0


def test_auc_single_class_is_nan() -> None:
    assert np.isnan(auc(np.array([1, 1]), np.array([0.2, 0.8])))
    assert auc(np.array([0, 1, 1]), np.array([0.1, 0.7, 0.7])) == 1.0


def main() -> None:
    tests = [test_ece_by_hand, test_auc_single_class_is_nan]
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
