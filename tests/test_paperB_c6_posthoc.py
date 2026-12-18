from __future__ import annotations

import contextlib
import io
import math
import statistics as st
import sys
import tempfile
from pathlib import Path

from analysis import paperB_c6_posthoc as ph
from analysis import paperB_c6_vision as c6
from tests import test_paperB_c6_vision as tv


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def fixture(d: Path) -> tuple[Path, Path]:
    runs, frozen, pub = tv.build(d)
    out = d / "o" / "c6"
    with contextlib.redirect_stdout(io.StringIO()):
        c6.main(["--runs", str(runs), "--frozen", str(frozen), "--published", str(pub), "--out",
                 str(out), "--no-pin"])
    return out.parent / "c6_gold.tsv", frozen


def test_spread_hand_computed() -> None:
    golds = {}
    for i, m in enumerate(c6.ZOOS["standard"]):
        golds[("standard", "pets", m)] = {"mean": 90.0 + i, 42: 89.0 + i, 1: 90.0 + i,
                                          2: 91.0 + i}
    s = ph.spread(golds, "standard", "pets")
    assert s["range"] == 10.0 and s["top_gap"] == 1.0 and (s["low"], s["high"]) == (90.0, 100.0)
    assert math.isclose(s["seed_sd"], 1.0) and math.isclose(s["across"], math.sqrt(10.0))
    assert math.isclose(s["ratio"], 1.0 / math.sqrt(10.0))
    assert math.isclose(st.pstdev(range(11)), math.sqrt(10.0))


def test_drop_matches_manual_filter() -> None:
    with tempfile.TemporaryDirectory() as d:
        gold, frozen = fixture(Path(d))
        golds, fz = ph.load_gold(gold, False), c6.load_frozen(frozen, False)
        cut = ph.results(fz, golds, (ph.DROP,))
        ms = [m for m in c6.ZOOS["hetero"] if m != ph.DROP]
        want = c6.outcomes({m: fz[("hetero", "eurosat")][m] for m in ms},
                           {m: golds[("hetero", "eurosat", m)][1] for m in ms}, "x")
        assert cut[("hetero", "eurosat", 1)] == want
        assert ph.DROP in c6.ZOOS["hetero"]
        assert ph.results(fz, golds)[("standard", "pets", "mean")] == cut[("standard", "pets",
                                                                           "mean")]


def test_load_gold_checks() -> None:
    with tempfile.TemporaryDirectory() as d:
        gold, _ = fixture(Path(d))
        assert len(ph.load_gold(gold, False)) == 92
        assert "md5" in aborts(ph.load_gold, gold, True)
        lines = gold.read_text().splitlines()
        gold.write_text("\n".join(lines[:-1]) + "\n")
        assert "expected one per model and target" in aborts(ph.load_gold, gold, False)
        cols = lines[1].split("\t")
        cols[8] = repr(float(cols[8]) + 0.5)
        gold.write_text("\n".join([lines[0], "\t".join(cols), *lines[2:]]) + "\n")
        assert "not the seed mean" in aborts(ph.load_gold, gold, False)


def test_main_report() -> None:
    with tempfile.TemporaryDirectory() as d:
        gold, frozen = fixture(Path(d))
        out = Path(d) / "post.md"
        argv = ["--gold", str(gold), "--frozen", str(frozen), "--out", str(out), "--no-pin"]
        with contextlib.redirect_stdout(io.StringIO()):
            ph.main(argv)
        text = out.read_text()
        assert text.startswith(ph.TITLE + "\n\nPost hoc:")
        for h in ("## 1. Heterogeneous zoo without", "## 2. Seed spread", "## 3. Fine-tuned gold",
                  "## 4. Estimation part"):
            assert h in text
        golds, fz = ph.load_gold(gold, False), c6.load_frozen(frozen, False)
        full = ph.results(fz, golds)
        k = sum(full[(z, t, s)][f"{e}_est"] > 0 for z in c6.ZOOS for t in c6.TARGETS
                for s in c6.SEEDS for e in c6.ESTIMATORS)
        assert f"Single-seed rows with a positive estimation part: {k} of 48" in text
        assert text.count("- H1, ") == 2 and text.count("- H2 hetero, ") == 2
        assert "Models below their frozen reference: " in text
        assert str(gold) not in text and str(frozen) not in text
        assert "exists" in aborts(ph.main, argv)


TESTS = [test_spread_hand_computed, test_drop_matches_manual_filter, test_load_gold_checks,
         test_main_report]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
