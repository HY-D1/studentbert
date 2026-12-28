from __future__ import annotations

import csv
import io
import math
import sys
import tempfile
from pathlib import Path

from analysis import paperB_vision_extension as ve
from scripts import c6_extract as ex
from scripts import c6x_frozen as fz
from scripts import c6x_hscore_ceiling as hc

K = {"dermamnist_c": 7, "aircraft": 100, "dtd": 47}
DTD = {"resnet34": 25.68289456551831, "resnet50": 45.99999999998164, "resnet101": 46.00000000000378,
       "resnet152": 45.99999999994857, "densenet121": 34.49117898042414,
       "densenet169": 38.39132912427627, "densenet201": 40.30019853336487,
       "mnasnet1_0": 38.14702828187238, "mobilenet_v2": 38.079944722813764,
       "googlenet": 34.77841449200554, "inception_v3": 46.00000000000411}
CEILING = ["resnet50", "resnet101", "resnet152", "inception_v3"]


def table(z: str, t: str) -> str:
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=fz.COLS, delimiter="\t", lineterminator="\n", restval="")
    w.writeheader()
    for i, m in enumerate(fz.ZOOS[z]):
        h = DTD[m] if (z, t) == ("standard", "dtd") else K[t] / 2 + i / 10
        w.writerow({"target": t, "model": m, "zoo": z, "ref_test_acc_pts": 50.0 + i, "n_val": 10,
                    "n_test": 10, **{k: v for s in fz.SCORES for k, v in (
                        (s, 1.5 + i), (f"{s}_status", "ok"))}, "hscore": repr(h)})
    return out.getvalue()


def setup(d: Path) -> list[str]:
    (d / "frozen").mkdir()
    for z, t in hc.TABLES:
        (d / "frozen" / f"c6x_frozen_{z}_{t}.tsv").write_text(table(z, t))
    rows = [f"{t}\t{s}\tx\t{i}\t{i}" for t, k in K.items() for s in ex.SPLITS for i in range(k)]
    (d / "splits.tsv").write_text("\n".join(["target\tsplit\tsource\tindex\tlabel", *rows]) + "\n")
    return ["--frozen", str(d / "frozen"), "--splits", str(d / "splits.tsv"), "--no-pin"]


def aborts(argv: list[str]) -> str:
    try:
        hc.main(argv)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def test_only_the_four_dtd_models_change_and_only_their_status() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        argv = setup(d)
        before = {p.name: p.read_text() for p in (d / "frozen").glob("*.tsv")}
        hc.main(argv)
        after = {p.name: p.read_text() for p in (d / "frozen").glob("*.tsv")}
        name = "c6x_frozen_standard_dtd.tsv"
        assert [n for n in before if before[n] != after[n]] == [name] and len(before) == 6
        assert (d / "frozen/before_amendment2" / name).read_text() == before[name]
        a, b = (list(csv.DictReader(io.StringIO(x[name]), delimiter="\t")) for x in (before, after))
        assert [r["model"] for r, s in zip(a, b, strict=True) if r != s] == CEILING
        for r, s in zip(a, b, strict=True):
            assert {k for k in r if r[k] != s[k]} <= {"hscore_status"}
        hc.main(argv)
        assert after == {p.name: p.read_text() for p in (d / "frozen").glob("*.tsv")}
        assert (d / "frozen/before_amendment2" / name).read_text() == before[name]


def test_the_outcome_script_reads_the_marked_scores_as_undefined() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        hc.main(setup(d))
        cell = ve.new_frozen(d / "frozen", "standard", "dtd")
        assert [m for m in cell if math.isnan(cell[m]["hscore"])] == CEILING
        assert all(math.isfinite(c["hscore_trainval"]) for c in cell.values())
        ref = {m: c["ref"] for m, c in cell.items()}
        assert ve.judge({m: c["hscore"] for m, c in cell.items()}, ref, ref, "x") is None


def test_bad_input_stops_before_any_write() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        argv = setup(d)
        p = d / "frozen/c6x_frozen_standard_dtd.tsv"
        text = p.read_text()
        assert "expected" in aborts(argv[:-1])
        assert p.read_text() == text and not (d / "frozen/before_amendment2").exists()
        hc.main(argv)
        p.write_text(p.read_text().replace("25.68", "25.69"))
        assert "neither the scored nor the marked table" in aborts(argv)


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
