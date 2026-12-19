from __future__ import annotations

from src.eval.metrics import ece
from src.eval.metrics_checked import ece_checked


def test_empty_is_nan_not_zero() -> None:
    assert ece([], []) == 0.0
    v = ece_checked([], [])
    assert v != v, v


def test_nonempty_equals_ece() -> None:
    y, p = [1, 0, 1, 1, 0], [0.9, 0.2, 0.55, 0.7, 0.4]
    assert ece_checked(y, p) == ece(y, p) and ece_checked(y, p, 5) == ece(y, p, 5)


def main() -> None:
    tests = [test_empty_is_nan_not_zero, test_nonempty_equals_ece]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
