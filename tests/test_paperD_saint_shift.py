from __future__ import annotations

import contextlib
import io
import tempfile
from decimal import Decimal
from pathlib import Path

from analysis import paperD_saint_shift as ps

REPO = Path(__file__).resolve().parents[1]
A17 = ["0.6286", "0.6290", "0.6275", "0.6322", "0.6274", "0.6293"]
A06 = ["0.8762", "0.8741", "0.8760", "0.8748", "0.8741", "0.8734"]
B06 = ["0.8772", "0.8731", "0.8770", "0.8738", "0.8751", "0.8724"]


def log_text(model: str, ds: str, auc: str, epochs: int = 30) -> str:
    lines = ["device=cuda  num_skills=10  run=x  seed=1"]
    lines += [f"epoch {e:3d}  train_loss=0.5000  val_AUC=0.7000" for e in range(1, epochs + 1)]
    lines += ["", f"=== {model.upper()} on {ds} ===", "best val AUC : 0.7000",
              f"test AUC     : {auc}", "test ECE     : 0.0100"]
    return "\n".join(lines) + "\n"


def write_logs(root: Path) -> None:
    job = 100
    for i, s in enumerate(ps.SEEDS):
        b17 = str(Decimal(A17[i]) - Decimal("0.0100"))
        for model, ds, auc in (("saint", "assist2017", A17[i]), ("saint_shifted", "assist2017", b17),
                               ("saint", "algebra2006", A06[i]), ("saint_shifted", "algebra2006", B06[i])):
            job += 1
            (root / f"base3_{model}_{ds}_seed{s}_{job}.log").write_text(log_text(model, ds, auc))


def run(root: Path, out: Path) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        ps.main(["--logs", str(root), "--results", str(REPO / "RESULTS.md"), "--out", str(out),
                 "--code_root", str(REPO)])
    return out.read_text()


def aborts(root: Path, out: Path) -> str:
    try:
        run(root, out)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an abort")


def test_recorded_rows_from_results() -> None:
    rec = ps.recorded(REPO / "RESULTS.md")
    assert [str(rec["assist2017"]["seeds"][s]) for s in ps.SEEDS] == A17
    assert [str(rec["algebra2006"]["seeds"][s]) for s in ps.SEEDS] == A06
    assert (str(rec["assist2017"]["DKT"]), str(rec["assist2017"]["AKT"])) == ("0.6974", "0.6519")
    assert str(rec["algebra2006"]["SAINT+"]) == "0.8748"


def test_outcomes() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root)
        (root / "base3_saint_assist2017_seed42_9999.log").write_text("device=cuda\nepoch   1  x\n")
        text = run(root, root / "out" / "r.md")
        assert "Incomplete logs ignored: base3_saint_assist2017_seed42_9999.log." in text
        assert ("- Outcome 1: mean B - A -0.0100, 95% bootstrap interval [-0.0100, -0.0100] "
                "(20000 resamples over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.") in text
        assert "the shifted mean ranks 4 of 4" in text
        assert "analysis/intervals.py 967f98569941d0c66223244dd6698543." in text
        assert "mean difference +0.0000, largest absolute difference 0.0000; reproduces within 0.005." in text
        assert "| 42 | 0.6286 | 0.6186 | -0.0100 | 0.6286 | +0.0000 |" in text
        part06 = text.split("## Algebra2006")[1]
        assert "spans zero (inconclusive); B below A in 3 of 6 seeds." in part06
        assert "mean B - A +0.0000" in part06
        assert "the shifted mean ranks 2 of 4" in part06


def test_aborts() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root)
        (root / "base3_saint_algebra2006_seed3_5555.log").write_text(log_text("saint", "algebra2006", "0.8"))
        assert "two completed logs" in aborts(root, root / "r1.md")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root)
        next(root.glob("base3_saint_shifted_algebra2006_seed5_*.log")).unlink()
        assert "no completed log for base3_saint_shifted_algebra2006_seed5" in aborts(root, root / "r2.md")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root)
        p = next(root.glob("base3_saint_assist2017_seed1_*.log"))
        p.write_text(log_text("saint", "assist2017", "0.6290", epochs=29))
        assert "29 epoch lines" in aborts(root, root / "r3.md")
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root)
        (root / "r4.md").write_text("x")
        assert "exists" in aborts(root, root / "r4.md")
    saved = dict(ps.PINNED)
    ps.PINNED["analysis/intervals.py"] = "0" * 32
    try:
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            write_logs(root)
            assert "pinned" in aborts(root, root / "r5.md")
    finally:
        ps.PINNED.clear()
        ps.PINNED.update(saved)


if __name__ == "__main__":
    tests = [test_recorded_rows_from_results, test_outcomes, test_aborts]
    for f in tests:
        f()
    print(f"{len(tests)} passed, 0 failed")
