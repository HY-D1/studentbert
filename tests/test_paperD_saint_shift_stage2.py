from __future__ import annotations

import contextlib
import hashlib
import io
import tempfile
from decimal import Decimal
from pathlib import Path

from analysis import paperD_saint_shift as s1
from analysis import paperD_saint_shift_stage2 as s2

REPO = Path(__file__).resolve().parents[1]
B06 = ["0.8772", "0.8731", "0.8770", "0.8738", "0.8751", "0.8724"]
SHIFT = {"ednet": [Decimal("-0.0100")] * 6, "junyi": [Decimal("0.0100")] * 6,
         "algebra2005": [Decimal(x) for x in ("0.0010", "-0.0010") * 3],
         "bridge2006": [Decimal("0")] * 6, "assist2009": [Decimal("-0.0200")] * 6}


def log_text(model: str, ds: str, auc: str, epochs: int = 30) -> str:
    lines = ["device=cuda  num_skills=10  run=x  seed=1"]
    lines += [f"epoch {e:3d}  train_loss=0.5000  val_AUC=0.7000" for e in range(1, epochs + 1)]
    lines += ["", f"=== {model.upper()} on {ds} ===", "best val AUC : 0.7000",
              f"test AUC     : {auc}", "test ECE     : 0.0100"]
    return "\n".join(lines) + "\n"


def recorded_seeds(ds: str) -> list[Decimal]:
    lines = (REPO / "RESULTS.md").read_text().splitlines()
    r11 = s1.row(s1.span(lines, "### 1.1 SAINT+ per-seed", "---"), ds)
    return [Decimal(v) for v in r11[1:7]]


def write_stage1(root: Path) -> None:
    job = 100
    a17, a06 = recorded_seeds("assist2017"), recorded_seeds("algebra2006")
    for i, s in enumerate(s1.SEEDS):
        for model, ds, auc in (("saint", "assist2017", a17[i]),
                               ("saint_shifted", "assist2017", a17[i] - Decimal("0.0100")),
                               ("saint", "algebra2006", a06[i]),
                               ("saint_shifted", "algebra2006", Decimal(B06[i]))):
            job += 1
            (root / f"base3_{model}_{ds}_seed{s}_{job}.log").write_text(log_text(model, ds, str(auc)))


def write_stage2(root: Path, a2005_seed4: str | None = None) -> None:
    job = 500
    for ds, _ in s2.DATASETS:
        base = recorded_seeds(ds)
        if ds == "algebra2005" and a2005_seed4:
            base[s1.SEEDS.index("4")] = Decimal(a2005_seed4)
        for i, s in enumerate(s1.SEEDS):
            for model, auc in (("saint", base[i]), ("saint_shifted", base[i] + SHIFT[ds][i])):
                job += 1
                (root / f"base3_{model}_{ds}_seed{s}_{job}.log").write_text(log_text(model, ds, str(auc)))


def setup(t: str, a2005_seed4: str | None = None) -> tuple[Path, Path, Path]:
    base = Path(t)
    l1, l2 = base / "l1", base / "l2"
    l1.mkdir()
    l2.mkdir()
    write_stage1(l1)
    write_stage2(l2, a2005_seed4)
    rep1 = base / "stage1.md"
    with contextlib.redirect_stdout(io.StringIO()):
        s1.main(["--logs", str(l1), "--results", str(REPO / "RESULTS.md"), "--out", str(rep1),
                 "--code_root", str(REPO)])
    return l1, l2, rep1


def run(l1: Path, l2: Path, rep1: Path, out: Path, pin: bool = True) -> str:
    saved = s2.STAGE1_REPORT_MD5
    if pin:
        s2.STAGE1_REPORT_MD5 = hashlib.md5(rep1.read_bytes()).hexdigest()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            s2.main(["--logs", str(l2), "--stage1_logs", str(l1), "--stage1_report", str(rep1),
                     "--results", str(REPO / "RESULTS.md"), "--out", str(out),
                     "--code_root", str(REPO)])
    finally:
        s2.STAGE1_REPORT_MD5 = saved
    return out.read_text()


def aborts(*args, **kw) -> str:
    try:
        run(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an abort")


def test_recorded_rows_for_stage2() -> None:
    rec = s2.recorded(REPO / "RESULTS.md", s2.DATASETS)
    assert [str(rec["algebra2005"]["seeds"][s]) for s in s1.SEEDS] == [
        "0.8420", "0.8369", "0.8391", "0.8270", "0.7800", "0.8340"]
    assert (str(rec["ednet"]["DKT"]), str(rec["ednet"]["AKT"]), str(rec["ednet"]["SAINT+"])) == (
        "0.6799", "0.6721", "0.6860")
    assert str(rec["assist2009"]["SAINT+"]) == "0.8406"


def test_outcomes_and_table() -> None:
    with tempfile.TemporaryDirectory() as t:
        l1, l2, rep1 = setup(t, a2005_seed4="0.8300")
        text = run(l1, l2, rep1, Path(t) / "out" / "r.md")
        ed = text.split("## EdNet (ednet)")[1].split("## Junyi")[0]
        assert ("- Outcome 1: mean B - A -0.0100, 95% bootstrap interval [-0.0100, -0.0100] "
                "(20000 resamples over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.") in ed
        assert "| 42 | 0.6863 | 0.6763 | -0.0100 | 0.6863 | +0.0000 |" in ed
        assert "reproduces within 0.005." in ed
        a05 = text.split("## Algebra2005 (algebra2005)")[1].split("## Bridge2006")[0]
        assert "largest absolute difference 0.0500; does NOT reproduce within 0.005" in a05
        assert "B below A in 3 of 6 seeds." in a05
        assert "| Junyi | 2 | +0.0100 | [+0.0100, +0.0100] | wholly above zero |" in text
        assert "| Bridge2006 | 2 | +0.0000 | [+0.0000, +0.0000] | spans zero (inconclusive) |" in text
        assert "| ASSIST2017 | 1 | -0.0100 | [-0.0100, -0.0100] | wholly below zero |" in text
        order = [ln.split(" | ")[0][2:] for ln in text.splitlines()
                 if ln.startswith("| ") and ln.split(" | ")[1] in ("1", "2")]
        assert order == ["ASSIST2017", "EdNet", "Junyi", "Algebra2005", "Bridge2006", "ASSIST2009",
                         "Algebra2006"]
        assert ("Datasets by reading (of 7): wholly below zero 3, spans zero 3, wholly above zero 1."
                " No pooled mean over datasets.") in text
        assert "Stage 1 check: the ASSIST2017 and Algebra2006 blocks recomputed from" in text
        assert "analysis/paperD_saint_shift.py 6d0dc4790bb4caa1997ecd9b441da575" in text
        assert "## ASSIST2017" not in text and "Incomplete logs ignored: none." in text


def test_stage1_checks() -> None:
    with tempfile.TemporaryDirectory() as t:
        l1, l2, rep1 = setup(t)
        assert "missing or not md5" in aborts(l1, l2, rep1, Path(t) / "r1.md", pin=False)
        p = next(l1.glob("base3_saint_shifted_algebra2006_seed2_*.log"))
        p.write_text(log_text("saint_shifted", "algebra2006", "0.8000"))
        assert "is not in" in aborts(l1, l2, rep1, Path(t) / "r2.md")


def test_aborts() -> None:
    with tempfile.TemporaryDirectory() as t:
        l1, l2, rep1 = setup(t)
        (l2 / "base3_saint_assist2017_seed1_9.log").write_text(log_text("saint", "assist2017", "0.6"))
        assert "not a stage 2 dataset" in aborts(l1, l2, rep1, Path(t) / "r1.md")
    with tempfile.TemporaryDirectory() as t:
        l1, l2, rep1 = setup(t)
        next(l2.glob("base3_saint_shifted_junyi_seed5_*.log")).unlink()
        assert "no completed log for base3_saint_shifted_junyi_seed5" in aborts(
            l1, l2, rep1, Path(t) / "r2.md")
    with tempfile.TemporaryDirectory() as t:
        l1, l2, rep1 = setup(t)
        (l2 / "base3_saint_ednet_seed3_9.log").write_text(log_text("saint", "ednet", "0.7"))
        assert "two completed logs" in aborts(l1, l2, rep1, Path(t) / "r3.md")
    with tempfile.TemporaryDirectory() as t:
        l1, l2, rep1 = setup(t)
        p = next(l2.glob("base3_saint_bridge2006_seed1_*.log"))
        p.write_text(log_text("saint", "bridge2006", "0.85", epochs=29))
        assert "29 epoch lines" in aborts(l1, l2, rep1, Path(t) / "r4.md")
    with tempfile.TemporaryDirectory() as t:
        l1, l2, rep1 = setup(t)
        (l2 / "base3_saint_ednet_seed42_9.log").write_text("device=cuda\nepoch   1  x\n")
        text = run(l1, l2, rep1, Path(t) / "r5.md")
        assert "Incomplete logs ignored: base3_saint_ednet_seed42_9.log." in text
        assert "exists" in aborts(l1, l2, rep1, Path(t) / "r5.md")
    saved = dict(s2.PINNED)
    s2.PINNED["analysis/paperD_saint_shift.py"] = "0" * 32
    try:
        with tempfile.TemporaryDirectory() as t:
            l1, l2, rep1 = setup(t)
            assert "pinned" in aborts(l1, l2, rep1, Path(t) / "r6.md")
    finally:
        s2.PINNED.clear()
        s2.PINNED.update(saved)


if __name__ == "__main__":
    tests = [test_recorded_rows_for_stage2, test_outcomes_and_table, test_stage1_checks, test_aborts]
    for f in tests:
        f()
    print(f"{len(tests)} passed, 0 failed")
