from __future__ import annotations

from decimal import Decimal

from src.decimal_mean import decimal_mean


def test_exact_tie_rounds_half_up() -> None:
    assert f"{(2.56 + 2.57) / 2:.2f}" == "2.56"
    assert decimal_mean(["2.56", "2.57"], 2) == Decimal("2.57")
    assert decimal_mean(["-2.56", "-2.57"], 2) == Decimal("-2.57")
    assert decimal_mean(["0.1", "0.2", "0.3"], 4) == Decimal("0.2000")
    assert decimal_mean([1, 2], 1) == Decimal("1.5")
    assert decimal_mean(["1", "2", "2"], 3) == Decimal("1.667")


def test_refuses_floats_and_empty() -> None:
    for bad, err in (([2.565], TypeError), ([], ValueError)):
        try:
            decimal_mean(bad, 2)
        except err:
            pass
        else:
            raise AssertionError(f"{bad} was not refused")


def main() -> None:
    tests = [test_exact_tie_rounds_half_up, test_refuses_floats_and_empty]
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
