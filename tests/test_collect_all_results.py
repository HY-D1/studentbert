from __future__ import annotations

import sys
import tempfile
import traceback
from decimal import Decimal
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from analysis import collect_all_results as car  # noqa: E402
from src.rounding import round_half_up  # noqa: E402

FULL = ("0.1416", "0.1417", "0.1417")
SCRATCH = ("0.1366", "0.1366", "0.1367")


def write_probe_logs(d: Path) -> None:
    for cond, vals in (("full", FULL), ("scratch", SCRATCH)):
        for sd, v in zip(("42", "1", "2"), vals, strict=True):
            (d / f"w8_probe7_assist2017_{cond}_s{sd}_x.log").write_text(f"test probe acc {v}\n")


def test_round_half_up_ties_go_away_from_zero():
    assert round_half_up(0.00015) == Decimal("0.0002")
    assert round_half_up(-0.00015) == Decimal("-0.0002")
    assert round_half_up(0.125, 2) == Decimal("0.13")
    assert round_half_up("0.00015") == Decimal("0.0002")
    assert round_half_up(Decimal("0.00025")) == Decimal("0.0003")
    assert f"{0.00015:.4f}" == "0.0001"


def test_round_half_up_keeps_places():
    assert str(round_half_up(0.005)) == "0.0050"
    assert str(round_half_up(0.0, 2)) == "0.00"
    assert str(round_half_up(3)) == "3.0000"


def test_agg_keeps_full_precision():
    a = car.agg(list(FULL))
    assert a["n"] == 3
    assert a["values"] == [0.1416, 0.1417, 0.1417]
    assert Decimal(repr(a["mean"])).quantize(Decimal("1e-12")) == Decimal("0.141666666667")
    assert a["std"] > 0
    assert car.fmt_agg(a) == "0.1417 \u00b10.0000 (n=3)"


def test_gain_rounds_once_from_unrounded_means():
    old = round(round(car.agg(list(FULL))["mean"], 4) - round(car.agg(list(SCRATCH))["mean"], 4), 4)
    assert old == 0.0051
    with tempfile.TemporaryDirectory() as td:
        write_probe_logs(Path(td))
        res = car.collect_probe7(td)
    r = res["assist2017"]
    assert r["gain"] == 0.005
    assert format(r["gain"], ".4f") == "0.0050"
    assert car.fmt_agg(r["full"]) == "0.1417 \u00b10.0000 (n=3)"
    assert car.fmt_agg(r["scratch"]) == "0.1366 \u00b10.0000 (n=3)"
    assert res["ednet"]["full"] is None and "gain" not in res["ednet"]


def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except (Exception, SystemExit):
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
