from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path

from analysis import paperB_c6_vision as cv
from analysis import paperB_lpft_dtd as lp
from analysis import paperB_stats as pb
from analysis import paperB_vision_adapt as va
from scripts import c6x_adapt as ad
from tests import test_c6x_adapt as base
from tests.test_paperB_vision_adapt import N, put

VIT, CONV = cv.HETERO[0], cv.HETERO[5]
DTD = {("hetero", VIT): (82, 82, 82), ("hetero", CONV): (80, 81, 84), ("standard", "resnet34"): (79, 82, 84)}
PETS = list(base.ZOO)[:10]
LATE = next(m for m in cv.STANDARD if m not in PETS)


def gold(path: Path, below: dict) -> Path:
    rows = base.final_rows(below, {})
    return base.write(path, [{**r, **dict.fromkeys(("gold_seed42", "gold_seed1", "gold_seed2"), "80.0")} for r in rows])


def world(d: Path) -> list[str]:
    below = {**{("pets", m): 1.0 for m in PETS}, ("cifar100", VIT): 3.0, **{("dtd", m): 2.0 for _, m in DTD}}
    final = gold(d / "final.tsv", below)
    gold(d / "five.tsv", {**{k: v for k, v in below.items() if k[0] != "cifar100"}, ("pets", LATE): 1.0})
    rec = base.recorded(d)
    cases = ad.adaptation_cases(ad.read_final(final), {(t, m): 1e-4 for t in ("cifar100", "eurosat") for m in cv.HETERO})
    old = [{"zoo": base.ZOO[m], "target": t, "model": m, "lr": lr, "runs": source, "reference": repr(80.0 + below[(t, m)]),
            "fine_tuned": "80.0", "lpft": "nan" if source == "not run" else "90.0",
            "reached": "" if source == "not run" else "yes" if m != PETS[0] or t != "pets" else "no"}
           for _, source, _, t, m, lr, _ in cases]
    base.write(d / "3a.tsv", old)
    for z, ms in cv.ZOOS.items():
        ok = {k: v for e in ("hscore", "logme", "sfda", "transrate", "gbc", "hscore_trainval", "logme_trainval")
              for k, v in ((e, "1.0"), (f"{e}_status", "ok"))}
        base.write(d / f"c6x_frozen_{z}_dtd.tsv", [
            {"zoo": z, "target": "dtd", "model": m, "ref_test_acc_pts": repr(80.0 + below.get(("dtd", m), -1.0)),
             "n_val": N, "n_test": N, "readout_md5": "x", **ok} for m in ms])
        log = d / "readouts/dtd" / f"readout_log_{z}.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(json.dumps({"target": "dtd", "model": m, "md5": f"h-{m}"}) + "\n" for m in ms))
    for (_, m), right in DTD.items():
        for s, k in zip(cv.SEEDS, right, strict=True):
            put(d / "runs", "lpft", "dtd", m, s, 1e-4, k, f"h-{m}")
    return ["--final-gold", str(final), "--gold", str(rec), "--table-3a", str(d / "3a.tsv"), "--five-gold",
            str(d / "five.tsv"), "--frozen", str(d), "--runs", str(d / "runs"), "--no-pin"]


def run(argv: list[str], out: Path) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        lp.main([*argv, "--out", str(out)])
    return Path(f"{out}.md").read_text()


def test_counts_follow_the_images_and_the_lists() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        text = run(world(d), d / "out")
        rows = {(r["zoo"], r["model"]): r for r in pb.read_tsv(str(d / "out.tsv"))}
        assert set(rows) == set(DTD)
        for k, right in DTD.items():
            r = rows[k]
            assert math.isclose(float(r["lpft"]), sum(right) / 3) and float(r["reference"]) == 82.0
            assert r["reached"] == ("yes" if sum(right) >= 3 * 82 else "no") and r["precision"] == "16-bit"
        assert "on 1 of 3 DTD cases, on 10 of the 11 earlier cases, and on 11 of all 14." in text, text
        assert "Three seeds: 14. Five seeds: 14." in text
        assert f"with three seeds only: hetero cifar100 {VIT} (has LP-FT runs)." in text
        assert f"with five seeds only: standard pets {LATE} (no LP-FT runs)." in text
        assert "| standard | pets | 10 | 11 |" in text and "| hetero | cifar100 | 1 | 0 |" in text
        assert "exists" in base.aborts(lp.main, [*world(d), "--out", str(d / "out")])


def test_wrong_inputs_stop() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        argv = [*world(d), "--out", str(d / "bad")]
        js = d / "runs/lpft/dtd" / CONV / "seed1.json"
        keep = js.read_text()
        js.write_text(json.dumps(json.loads(keep) | {"precision": "float32"}))
        assert "mixes precisions ['16-bit', 'float32']" in base.aborts(lp.main, argv)
        js.write_text(json.dumps(json.loads(keep) | {"lr": 1e-3}))
        assert "expected" in base.aborts(lp.main, argv)
        js.write_text(keep)
        rows = pb.read_tsv(str(d / "3a.tsv"))
        last = {**rows[-1], "reference": "82.5"}
        base.write(d / "3a.tsv", [*rows[:-1], last])
        assert "differs from its row" in base.aborts(lp.main, argv)
        base.write(d / "3a.tsv", rows[:-1])
        assert "cases, " in base.aborts(lp.main, argv)
        base.write(d / "3a.tsv", rows[1:])
        assert "list different cases" in base.aborts(lp.main, argv)


def test_pins_match_the_files() -> None:
    for rel, want in {**lp.CODE, **va.CODE}.items():
        assert pb.md5(cv.REPO / rel) == want, rel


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
