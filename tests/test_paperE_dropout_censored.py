from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np

from analysis import paperE_dropout_censored as pc

REPO = Path(__file__).resolve().parents[1]
SPLIT_IDS = {"train": [1, 2, 3, 4, 5, 6], "val": [7, 8], "test": [9, 10, 11]}
TOTALS = {1: 15, 2: 20, 3: 30, 4: 50, 5: 60, 6: 300, 7: 20, 8: 300, 9: 45, 10: 50, 11: 300}
LABELS = {1: 1, 2: 1, 3: 0, 4: 1, 5: 0, 6: 0, 7: 1, 8: 0, 9: 1, 10: 0, 11: 0}
KEPT = {20: (4, 1, 3), 50: (2, 1, 1)}
BELOW = {20: {"train": (1, 1), "val": (0, 0), "test": (0, 0)},
         50: {"train": (3, 2), "val": (1, 1), "test": (1, 1)}}


def make_data(d: Path) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    ids = sorted(TOTALS)
    offsets = np.cumsum([0] + [TOTALS[i] for i in ids])
    np.savez(d / "sequences.npz", student_ids=np.array(ids), offsets=offsets)
    (d / "splits.json").write_text(json.dumps(SPLIT_IDS))
    labels = {str(k): v for k, v in LABELS.items()}
    labels["_meta"] = {"definition": "synthetic"}
    (d / "dropout_labels.json").write_text(json.dumps(labels))
    return {n: hashlib.md5((d / n).read_bytes()).hexdigest() for n in pc.INPUTS}


def auc_for(name: str) -> str:
    k = int(name.split("_dropout_k")[1].split("_")[0])
    i = pc.SEEDS.index(name.rsplit("_seed", 1)[1])
    base = Decimal("0.7000") + Decimal("0.0100") * i
    if name.startswith("detc_indomain_"):
        base -= Decimal("0.0300")
    elif name.startswith("detc_ednet_"):
        base += Decimal("0.0100")
    elif name.startswith("detc_junyi_") and k == 50:
        base -= Decimal("0.0100")
    return str(base)


def log_text(name: str, spec: tuple, auc: str, kept: tuple | None = None) -> str:
    k, src = spec
    init = "scratch" if src is None else "pretrained"
    seed = name.rsplit("_seed", 1)[1]
    lines = [pc.DET_LINE,
             f"device=cuda  task=dropout  num_skills=10  run=edubert_assist2017_{name}  init={init}  "
             f"seed={seed}"]
    if src:
        lines.append(f"loaded 79/82 encoder tensors from ../checkpoints/edubert_{src}_pretrain_full_encoder.pt")
    lines.append("[dropout] label=bottom-quartile disengagement; positive rate=0.2500")
    for x, y in zip(kept or KEPT[k], (6, 2, 3), strict=True):
        lines.append(f"window_censor: kept {x}/{y} students with total_len > {k}")
    for e in range(1, pc.EPOCHS + 1):
        lines.append(f"epoch {e:3d}  loss=0.5000  val_AUC=0.7000")
    lines += ["", f"=== dropout (edubert_assist2017_{name}, init={init}) ===", f"test AUC          : {auc}",
              "test F1 (minority): 0.3000"]
    return "\n".join(lines) + "\n"


def write_logs(root: Path, override: dict | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for job, (name, spec) in enumerate(pc.expected().items(), 2000):
        text = (override or {}).get(name) or log_text(name, spec, auc_for(name))
        (root / f"{name}_{job}.log").write_text(text)


def make_ckpt(d: Path) -> dict:
    d.mkdir(parents=True, exist_ok=True)
    for name in pc.ENCODERS:
        (d / name).write_bytes(name.encode())
    return {n: hashlib.md5((d / n).read_bytes()).hexdigest() for n in pc.ENCODERS}


def run(t: Path, out: Path, override: dict | None = None, logs: bool = True,
        eligible: dict | None = None, below: dict | None = None, enc: dict | None = None) -> str:
    sums, enc_sums = make_data(t / "data"), make_ckpt(t / "ckpt")
    if logs:
        write_logs(t / "logs", override)
    tables = (pc.INPUTS, pc.ELIGIBLE, pc.BELOW, pc.ENCODERS)
    saved = [dict(x) for x in tables]
    pc.INPUTS.update(sums)
    pc.ELIGIBLE.update(eligible or {"train": 6, "val": 2, "test": 3})
    pc.BELOW.update(below or BELOW)
    pc.ENCODERS.update(enc_sums | (enc or {}))
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            pc.main(["--logs", str(t / "logs"), "--data", str(t / "data"), "--checkpoints",
                     str(t / "ckpt"), "--results", str(REPO / "RESULTS.md"), "--out", str(out),
                     "--code_root", str(REPO)])
    finally:
        for x, s in zip(tables, saved, strict=True):
            x.clear()
            x.update(s)
    return out.read_text()


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an abort")


def test_expected_runs():
    spec = pc.expected()
    assert len(spec) == 24
    assert spec["detc_indomain_dropout_k20_seed42"] == (20, "assist2017")
    assert spec["detc_scratch_dropout_k50_seed2"] == (50, None)


def test_censor_counts():
    with tempfile.TemporaryDirectory() as t:
        make_data(Path(t))
        data = pc.load_dataset(Path(t))
    c20, c50 = pc.censor_counts(data, 20), pc.censor_counts(data, 50)
    assert c20["train"] == {"eligible": 6, "kept": 4, "below": 1, "below_l1": 1, "equal": 1, "equal_l1": 1}
    assert c20["val"] == {"eligible": 2, "kept": 1, "below": 0, "below_l1": 0, "equal": 1, "equal_l1": 1}
    assert c50["train"] == {"eligible": 6, "kept": 2, "below": 3, "below_l1": 2, "equal": 1, "equal_l1": 1}
    assert c50["test"] == {"eligible": 3, "kept": 1, "below": 1, "below_l1": 1, "equal": 1, "equal_l1": 0}


def test_reading_rule():
    assert pc.reading("below", "below") == "holds"
    assert pc.reading("spans", "spans") == "holds"
    assert pc.reading("below", "spans") == "not reproduced"
    assert pc.reading("above", "below") == "reversed"
    assert pc.reading("spans", "above") == "new side"


def test_uncensored_from_results():
    unc = pc.uncensored(REPO / "RESULTS.md")
    assert len(unc) == 24
    assert unc[("scratch", 20, "42")] == Decimal("0.6972")
    assert unc[("junyi", 50, "2")] == Decimal("0.7733")


def test_full_report():
    with tempfile.TemporaryDirectory() as t:
        text = run(Path(t), Path(t) / "out" / "r.md")
    assert "| 20 | train | 6 | 4 | 1 | 1 | 1 | 1 |" in text
    assert "| 50 | test | 3 | 1 | 1 | 1 | 1 | 0 |" in text
    assert "| 50 | train | 6 | 2 | 3 | 2 | 1 | 1 |" in text
    assert "| 20 | indomain | 0.6700 | 0.6800 | 0.6900 | 0.6800 |" in text
    assert ("| indomain - scratch | 20 | -0.0300 | [-0.0300, -0.0300] | wholly below zero | 0 of 3 | "
            "-0.0390 [-0.0748, -0.0190] | -0.0390 [-0.0748, -0.0190] | holds |") in text
    assert ("| indomain - scratch | 50 | -0.0300 | [-0.0300, -0.0300] | wholly below zero | 0 of 3 | "
            "-0.0372 [-0.0651, +0.0007] | -0.0373 [-0.0651, +0.0007] | new side |") in text
    assert "| ednet - scratch | 20 | +0.0100 | [+0.0100, +0.0100] | wholly above zero | 3 of 3 |" in text
    junyi20 = [ln for ln in text.splitlines() if ln.startswith("| junyi - scratch | 20 |")][0]
    assert "spans zero (inconclusive)" in junyi20 and junyi20.endswith("| none | not reproduced |")
    assert "| spans zero (inconclusive) | 0 of 3 |" in junyi20, "a zero difference is not positive"
    assert "edubert_junyi_pretrain_full_encoder.pt " in text and "equal 15.15 L1 at both K" in text
    assert [ln for ln in text.splitlines() if ln.startswith("| junyi - scratch | 50 |")][0].endswith(
        "| none | reversed |")
    assert "| 20 | scratch | +0.0028 | -0.0036 | +0.0238 | +0.0077 |" in text
    assert "- 0 of 24 runs collapsed." in text
    assert f"analysis/paperE_dropout_det.py {pc.PINNED['analysis/paperE_dropout_det.py']}" in text


def test_collapse_count():
    cen = {pc.rt(c, k, s): Decimal("0.7000") for k in pc.KS for c in pc.CONDS for s in pc.SEEDS}
    cen[pc.rt("ednet", 50, "1")] = Decimal("0.5200")
    text = "\n".join(pc.outcome4(cen))
    assert "| 50 | ednet | 1 of 3 |" in text and "- 1 of 24 runs collapsed." in text


def test_log_checks_abort():
    name = "detc_indomain_dropout_k20_seed42"
    spec = pc.expected()[name]
    good = log_text(name, spec, "0.6700")
    cases = {
        "no line": good.replace(pc.DET_LINE + "\n", ""),
        "window_censor lines": log_text(name, spec, "0.6700", kept=(5, 1, 3)),
        "encoder loaded from": good.replace("edubert_assist2017_pretrain", "edubert_ednet_pretrain"),
        "2 test AUC banners": good + "test AUC          : 0.6700\n",
        "epoch lines": good.replace("epoch  30  loss=0.5000  val_AUC=0.7000\n", ""),
        "missing": good.replace("init=pretrained) ===", "init=scratch) ==="),
    }
    for want, text in cases.items():
        with tempfile.TemporaryDirectory() as t:
            msg = aborts(lambda t=t, text=text: run(Path(t), Path(t) / "r.md", {name: text}))
            assert want in msg, (want, msg)


def test_folder_and_input_checks_abort():
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        write_logs(tp / "logs")
        (tp / "logs" / "detc_scratch_dropout_k20_seed42_9999.log").write_text("x")
        assert "two logs" in aborts(lambda: run(tp, tp / "r.md", logs=False))
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        write_logs(tp / "logs")
        next((tp / "logs").glob("detc_junyi_dropout_k50_seed1_*.log")).unlink()
        assert "1 runs have no log" in aborts(lambda: run(tp, tp / "r.md", logs=False))
        (tp / "r2.md").write_text("old")
        assert "exists" in aborts(lambda: run(tp, tp / "r2.md", logs=False))
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        make_data(tp / "data")
        write_logs(tp / "logs")
        msg = aborts(lambda: pc.main(["--logs", str(tp / "logs"), "--data", str(tp / "data"),
                                      "--out", str(tp / "r.md"), "--code_root", str(REPO)]))
        assert "15.15 inputs" in msg


def test_count_and_encoder_gates_abort():
    cases = [
        ({"eligible": {"train": 6, "val": 2, "test": 4}}, "eligible split sizes"),
        ({"below": {50: {"train": (3, 3), "val": (1, 1), "test": (1, 1)}}}, "15.15 L1 has"),
        ({"enc": {"edubert_ednet_pretrain_full_encoder.pt": "0" * 32}}, "design encoders"),
    ]
    for kw, want in cases:
        with tempfile.TemporaryDirectory() as t:
            msg = aborts(lambda t=t, kw=kw: run(Path(t), Path(t) / "r.md", **kw))
            assert want in msg, (want, msg)


def test_log_name_and_total_abort():
    name = "detc_scratch_dropout_k50_seed1"
    good = log_text(name, pc.expected()[name], "0.7100")
    assert "kept 2/6 students" in good
    bad = good.replace("kept 2/6", "kept 2/7")
    with tempfile.TemporaryDirectory() as t:
        msg = aborts(lambda: run(Path(t), Path(t) / "r.md", {name: bad}))
        assert "window_censor lines" in msg, msg
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        write_logs(tp / "logs")
        (tp / "logs" / "detc_scratch_dropout_k30_seed42_1.log").write_text("x")
        assert "unexpected log" in aborts(lambda: run(tp, tp / "r.md", logs=False))


def test_uncensored_reproduction_aborts():
    text = (REPO / "RESULTS.md").read_text()
    start = text.index("### 15.13 ")
    head, sec = text[:start], text[start:]
    cases = {
        "is not 0.7023": sec.replace("| 20 | scratch | 0.6972 |", "| 20 | scratch | 0.6973 |", 1),
        "recomputed": sec.replace("| 8.1 | indomain - scratch | 20 | -0.0390 |",
                                  "| 8.1 | indomain - scratch | 20 | -0.0391 |", 1),
        "2 times, want 1": text[start:] + "\n-0.0390 [-0.0748,-0.0190] at K=20\n",
    }
    for want, new in cases.items():
        assert new != sec
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "results_copy.md"
            p.write_text(head + new)
            msg = aborts(lambda p=p: pc.uncensored(p))
            assert want in msg, (want, msg)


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
