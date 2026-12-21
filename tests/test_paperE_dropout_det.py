from __future__ import annotations

import contextlib
import io
import tempfile
from decimal import Decimal
from pathlib import Path

from analysis import paperE_dropout_det as pe

REPO = Path(__file__).resolve().parents[1]
B2_SCRATCH5 = ["0.6600", "0.6600", "0.6600", "0.5200", "0.4995", "0.6600", "0.6600", "0.6600"]


def log_text(rt: str, spec: tuple, auc: str, vals: list[str] | None = None) -> str:
    _, ds, epochs, src = spec
    init = "scratch" if src is None else "pretrained"
    seed = rt.rsplit("_seed", 1)[1]
    lines = [pe.DET_LINE,
             f"device=cuda  task=dropout  num_skills=10  run=edubert_{ds}_{rt}  init={init}  seed={seed}"]
    if src:
        lines.append(f"loaded 79/82 encoder tensors from ../checkpoints/edubert_{src}_pretrain_full_encoder.pt")
    lines.append("[dropout] label=bottom-quartile disengagement; positive rate=0.2500")
    if ds == "ednet":
        lines.append("[dropout] WARNING: --n_students=3000 is IGNORED by the dropout task and always has been.")
    for e, v in enumerate(vals or ["0.7000"] * epochs, 1):
        lines.append(f"epoch {e:3d}  loss=0.5000  val_AUC={v}")
    lines += ["", f"=== dropout (edubert_{ds}_{rt}, init={init}) ===", f"test AUC          : {auc}",
              "test F1 (minority): 0.3000"]
    return "\n".join(lines) + "\n"


def auc_for(rt: str) -> str:
    d = Decimal
    if rt.startswith("det_r"):
        return "0.7000"
    seed = rt.rsplit("_seed", 1)[1]
    if rt.startswith("det_drop_ednet_"):
        i = pe.B2_SEEDS.index(seed)
        base5, base10 = d(B2_SCRATCH5[i]), d("0.6000")
        if "_scratch_k5_" in rt:
            return str(base5)
        if "_indomain_k5_" in rt:
            return str(base5 + d("0.1000"))
        if "_scratch_k10_" in rt:
            return str(base10)
        return str(base10 - d("0.0500"))
    i = pe.B1_SEEDS.index(seed)
    base = d("0.7000") + d("0.0100") * i
    k = int(rt.split("_dropout_k")[1].split("_")[0])
    if rt.startswith("det_scratch_") or rt.startswith("det_junyi_"):
        return str(base)
    if rt.startswith("det_ednet_"):
        return str(base + d("0.0100"))
    shift = ["0.0100", "+0.0100", "0.0000"] if k == 50 else ["0.0400", "0.0300", "0.0500"]
    return str(base + d(shift[i])) if k == 50 and i == 1 else str(base - d(shift[i].lstrip("+")))


def write_logs(root: Path, stage: str = "all", override: dict | None = None) -> None:
    job = 1000
    for rt, spec in pe.expected(stage).items():
        job += 1
        text = (override or {}).get(rt) or log_text(rt, spec, auc_for(rt))
        (root / f"{rt}_{job}.log").write_text(text)


def run(root: Path, out: Path, *extra: str) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        pe.main(["--logs", str(root), "--results", str(REPO / "RESULTS.md"), "--out", str(out),
                 "--code_root", str(REPO), *extra])
    return out.read_text()


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an abort")


def test_expected_counts():
    spec = pe.expected("all")
    stages = [v[0] for v in spec.values()]
    assert len(spec) == 84 and stages.count("A") == 4
    assert stages.count("B1") == 48 and stages.count("B2") == 32
    assert len(pe.expected("A")) == 4


def test_full_report():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "logs"
        root.mkdir()
        write_logs(root)
        text = run(root, Path(t) / "out" / "r.md")
    assert "- Outcome 1: pass, both cells identical." in text
    assert "| 8.1 indomain K=50 seed 42 | 0.7000 | 0.7000 | 30 of 30 | identical |" in text
    assert "| 8.2 fromassist k5 seed 6 | 0.7000 | 0.7000 | 15 of 15 | identical |" in text
    assert "| 5 | indomain | 0.6600 | 0.6800 | 0.6700 | 0.6700 |" in text
    rows = [ln for ln in text.splitlines() if ln.startswith("| 8.1 | indomain - scratch | 5 |")]
    assert len(rows) == 1 and rows[0].startswith("| 8.1 | indomain - scratch | 5 | -0.0400 | [")
    assert rows[0].endswith("| wholly below zero | 0 of 3 | -0.0376 [-0.0541, -0.0264] | holds |")
    k50 = [ln for ln in text.splitlines() if ln.startswith("| 8.1 | indomain - scratch | 50 |")][0]
    assert k50.endswith("| spans zero (inconclusive) | 1 of 3 | -0.0373 [-0.0651, +0.0007] | holds |")
    assert ("| 8.1 | ednet - scratch | 10 | +0.0100 | [+0.0100, +0.0100] | wholly above zero | 3 of 3 "
            "| none | reported as found |") in text
    assert ("| 8.2 | indomain - scratch | 5 | +0.1000 | [+0.1000, +0.1000] | wholly above zero | 8 of 8 "
            "| +0.0902 [+0.0153, +0.1601] | holds |") in text
    assert ("| 8.2 | fromjunyi - scratch | 10 | -0.0500 | [-0.0500, -0.0500] | wholly below zero | 0 of 8 "
            "| +0.0952 [+0.0569, +0.1315] | reversed |") in text
    assert "| 8.1 | scratch | 5 | 0.7100 | 0.7118 | -0.0018 | yes |" in text
    assert "| 8.2 | scratch | 5 | 0.6224 | 0.5701 | +0.0523 | no |" in text
    assert "| 8.2 | fromjunyi | 10 | 0.5500 | 0.6853 | -0.1353 | no |" in text
    assert "| B2 | drop_ednet_scratch_k5_n3000 | 2 of 8 |" in text
    assert "- Stage B1: 0 of 48 runs collapsed." in text
    assert "- Stage B2: 2 of 32 runs collapsed." in text
    assert "- Stage A: 0 of 4 runs collapsed." in text
    assert f"analysis/intervals.py {pe.PINNED['analysis/intervals.py']}" in text


def test_stage_a_differs_blocks_readings():
    rt = "det_r2_drop_ednet_fromassist_k5_n3000_seed6"
    spec = pe.expected("all")[rt]
    vals = ["0.7000"] * 14 + ["0.7001"]
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root, override={rt: log_text(rt, spec, "0.7000", vals)})
        text = run(root, root / "r.md")
    assert "| 8.2 fromassist k5 seed 6 | 0.7000 | 0.7000 | 14 of 15 | differ |" in text
    assert "- Outcome 1: FAIL, deterministic setting not achieved." in text
    assert "Deterministic setting not achieved (outcome 1); values reported, no reading." in text
    assert "| holds |" not in text and "no reading (deterministic setting not achieved)" in text


def test_stage_a_only():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root, stage="A")
        text = run(root, root / "r.md", "--stage", "A")
    assert "- Outcome 1: pass, both cells identical." in text
    assert "Outcome 2" not in text and "- Stage A: 0 of 4 runs collapsed." in text


def test_reading_rule():
    assert pe.reading("below", "below", True) == "holds"
    assert pe.reading("below", "spans", True) == "not reproduced"
    assert pe.reading("above", "below", True) == "reversed"
    assert pe.reading("spans", "spans", True) == "holds"
    assert pe.reading("spans", "below", True).startswith("outside the rule")
    assert pe.reading("below", "below", False).startswith("no reading")
    assert pe.side(Decimal("-0.0651"), Decimal("+0.0007")) == "spans"
    assert pe.side(Decimal("0.0001"), Decimal("0.2")) == "above"


def test_recorded_tables():
    rec = pe.recorded(REPO / "RESULTS.md")
    assert rec[("8.1", "scratch", 5)] == Decimal("0.7118")
    assert rec[("8.1", "junyi", 50)] == Decimal("0.7699")
    assert rec[("8.2", "indomain", 5)] == Decimal("0.6669")
    assert rec[("8.2", "fromjunyi", 10)] == Decimal("0.6853")


def test_log_checks_abort():
    rt = "det_indomain_dropout_k5_seed42"
    spec = pe.expected("all")[rt]
    good = log_text(rt, spec, "0.6600")
    cases = {
        "no line": good.replace(pe.DET_LINE + "\n", ""),
        "encoder loaded from": good.replace("edubert_assist2017_pretrain", "edubert_ednet_pretrain"),
        "2 test AUC banners": good + "test AUC          : 0.6600\n",
        "epoch lines": good.replace("epoch  30  loss=0.5000  val_AUC=0.7000\n", ""),
        "missing": good.replace("init=pretrained) ===", "init=scratch) ==="),
    }
    for want, text in cases.items():
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            write_logs(root, override={rt: text})
            msg = aborts(lambda root=root: run(root, root / "r.md"))
            assert want in msg, (want, msg)


def test_folder_checks_abort():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root)
        (root / "det_scratch_dropout_k5_seed42_9999.log").write_text("x")
        assert "two logs" in aborts(lambda: run(root, root / "r.md"))
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root)
        (root / "det_scratch_dropout_k7_seed42_9999.log").write_text("x")
        assert "unexpected log" in aborts(lambda: run(root, root / "r.md"))
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        write_logs(root)
        next(root.glob("det_drop_ednet_scratch_k5_n3000_seed4_*.log")).unlink()
        assert "1 runs have no log" in aborts(lambda: run(root, root / "r.md"))
        (root / "r2.md").write_text("old")
        assert "exists" in aborts(lambda: run(root, root / "r2.md"))


def test_pin_mismatch_aborts():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        (root / "analysis").mkdir()
        (root / "analysis" / "intervals.py").write_text("changed\n")
        msg = aborts(lambda: pe.main(["--logs", t, "--out", str(root / "r.md"), "--code_root", t]))
    assert "analysis/intervals.py md5" in msg


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e!r}")
            failed += 1
    print(f"{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
