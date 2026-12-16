from __future__ import annotations

import sys

from scripts.pretrain_edubert import require_finite


def test_nan_and_inf_abort() -> None:
    for bad in (float("nan"), float("inf")):
        try:
            require_finite(bad, 3)
        except SystemExit as e:
            assert str(e).startswith("ABORT: mlm_loss is") and "epoch 3" in str(e), e
        else:
            raise AssertionError(f"{bad} did not abort")


def test_finite_passes() -> None:
    require_finite(2.5, 1)


def main() -> None:
    tests = [test_nan_and_inf_abort, test_finite_passes]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
