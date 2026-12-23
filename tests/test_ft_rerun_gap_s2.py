from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import tempfile
from pathlib import Path

from tools import ft_rerun_gap_s2 as s2

REPO = Path(__file__).resolve().parents[1]
NVAL = 20
TSV_COLS = ("group", "model", "task", "pooling", "seed", "gap_max", "loss1_diff")


def record(cfg: tuple, rows: list[int], loss: float = 0.7, vloss: float = 0.69, det: bool = False,
           majority: float = 0.25, **over) -> dict:
    model, task, pooling, seed = cfg[:4]
    r = {"model": model, "task": task, "pooling": pooling, "seed": seed, "n_train": 100,
         "n_val": NVAL, "val_majority": majority, "train_idx_md5": "a", "val_idx_md5": "b",
         "lr": 5e-5, "batch_size": 32, "max_length": 256, "gpu": "Tesla V100-SXM2-32GB",
         "epochs": [{"epoch": i + 1, "train_loss": loss, "val_acc": c / NVAL, "val_loss": vloss,
                     "train_s": 9.0, "epoch_s": 10.0 * (2 if det else 1)}
                    for i, c in enumerate(rows)],
         "total_s": 30.0, "peak_gpu_mb": 1000.0}
    if det:
        r.update(deterministic=True, cublas_workspace=":4096:8", train_fingerprint="fp")
    r.update(over)
    return r


def put(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec))


def build(tp: Path, plain: dict | None = None, dets: dict | None = None,
          codes: dict | None = None, tsv_zero: bool = True, enc_zero: bool = True,
          extra: list[dict] | None = None) -> dict:
    plain, dets, codes = plain or {}, dets or {}, codes or {}
    root, run2 = tp / "task4", tp / "task4" / "rerun_gap_s2"
    (run2 / "logs").mkdir(parents=True)
    for k, cfg in s2.CONFIGS.items():
        put(root / cfg[4] / s2.rel(cfg), record(cfg, [10, 11, 12]))
        put(root / cfg[5] / s2.rel(cfg), record(cfg, [10, 11, 13] + [14] * 7))
        log = ["host: c2001", "driver: 535.54.03"]
        for a in s2.ARMS:
            code = codes.get((k, a), 0)
            log.append("epoch 1: train_loss=0.7000 val_acc=0.5000 epoch_s=10.0")
            if code:
                log.append("RuntimeError: no deterministic implementation")
            else:
                rows = plain.get((k, a), [10, 11, 12]) if a in s2.PLAIN else \
                    dets.get((k, a), [10, 11, 12])
                put(run2 / a / s2.rel(cfg), record(cfg, rows, det=a.startswith("d")))
            log.append(f"arm {a} exit {code}")
        (run2 / "logs" / f"t4gap2_{k}.sbatch_100{k[1]}.log").write_text("\n".join(log) + "\n")
    tsv = tp / "ft_rerun_gap.tsv"
    with tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TSV_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for model, task, pooling, seed, _, group in s2.CONFIGS.values():
            w.writerow({"group": group, "model": model, "task": task, "pooling": pooling,
                        "seed": seed, "gap_max": 0.1, "loss1_diff": 0.003})
            w.writerow({"group": group, "model": "bert-base-uncased", "task": task,
                        "pooling": "cls", "seed": seed, "gap_max": 0.0,
                        "loss1_diff": 0.0 if tsv_zero else 0.001})
            w.writerow({"group": group, "model": model, "task": "agnews", "pooling": "cls",
                        "seed": 99, "gap_max": 0.0, "loss1_diff": 0.0 if enc_zero else 0.002})
        for row in extra or []:
            w.writerow(row)
    return {"root": root, "s2": run2, "tsv": tsv}


def run(paths: dict, out: Path) -> str:
    s2.TSV_MD5 = hashlib.md5(paths["tsv"].read_bytes()).hexdigest()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s2.main(["--root", str(paths["root"]), "--s2", str(paths["s2"]), "--tsv",
                 str(paths["tsv"]), "--code_root", str(REPO), "--out", str(out)])
    return out.read_text()


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        assert str(e).startswith("ABORT"), e
        return str(e)
    raise AssertionError("no abort")


CFG = s2.CONFIGS["K1"]


def test_equality_is_exact() -> None:
    a = record(CFG, [10, 11, 12])
    assert s2.same(a, record(CFG, [10, 11, 12]))
    b = record(CFG, [10, 11, 12])
    b["epochs"][1]["val_loss"] = 0.69 + 2 ** -52
    assert b["epochs"][1]["val_loss"] != 0.69 and not s2.same(a, b)
    assert not s2.same(a, record(CFG, [10, 11, 12], loss=0.7000000000000001))
    assert s2.same(a, record(CFG, [10, 11, 12] + [1] * 7)), "only epochs 1 to 3 count"


def test_gap_threshold_is_strict() -> None:
    a = record(CFG, [10, 10, 10])
    g1 = s2.gap(a, record(CFG, [11, 10, 10]))
    assert g1 == s2.BIG and not g1 > s2.BIG, "one row in 20 is exactly 0.05, not above"
    assert 11 / NVAL - 10 / NVAL > 0.05, "the float difference would wrongly count as above"
    assert s2.gap(a, record(CFG, [10, 12, 10])) > s2.BIG
    bad = record(CFG, [10, 10, 10])
    bad["epochs"][0]["val_acc"] = 0.501
    try:
        s2.gap(a, bad)
    except ValueError as e:
        assert "row count" in str(e)
    else:
        raise AssertionError("val_acc that is no row count passed")


def test_arm_labels() -> None:
    assert s2.arm_of(record(CFG, [1, 1, 1])) == "P"
    assert s2.arm_of(record(CFG, [1, 1, 1], det=True)) == "D"
    for over in ({"cublas_workspace": ":16:8"}, {"deterministic": False}):
        try:
            s2.arm_of(record(CFG, [1, 1, 1], det=True, **over))
        except ValueError:
            pass
        else:
            raise AssertionError(f"{over} passed as an arm")
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        paths = build(tp)
        put(paths["s2"] / "d1" / s2.rel(CFG), record(CFG, [10, 11, 12]))
        assert "is a P run in the d1 folder" in aborts(lambda: run(paths, tp / "r.md"))


def test_rule_d_all_equal() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp), tp / "r.md")
        assert "Precondition: passes." in text
        assert "Configurations with an unequal plain pair: 0 of 4; with a plain gap above 0.05: " \
               "0 of 4." in text
        assert "Rule D: not explained" in text
        assert "| K1 | P1 | yes | 0.0000 | no | 0.0500 |" in text, "rerun differs at epoch 3"
        assert "| K1 | D1 | yes | 0.0000 |" in text
        assert "| K1 | 10.0 | 20.0 | 2.00 | 1000 | 1000 | c2001 | 535.54.03 |" in text


def test_rule_b_and_one_sided_readout4() -> None:
    plain = {("K2", "p2"): [10, 13, 12], ("K3", "p3"): [10, 11, 15]}
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp, plain=plain), tp / "r.md")
        assert "Configurations with an unequal plain pair: 2 of 4 (K2, K3); with a plain gap " \
               "above 0.05: 2 of 4 (K2, K3)." in text
        assert "| K2 | yes | 0.0000 | no | 0.1000 | no | 0.1000 |" not in text
        assert "| K2 | no | 0.1000 | yes | 0.0000 | no | 0.1000 |" in text
        assert "| K2 | early_ft10_p3 | 1 of 2 | 1 of 2 |" in text
        assert "Rule B: GPU nondeterminism explains the gap" in text
        assert "- K2: a change of data or encoder between the campaigns is ruled out" in text
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp, plain=plain, tsv_zero=False), tp / "r.md")
        assert "| K2 | early_ft10_p3 | 0 of 2 | 1 of 2 |" in text
        assert "- K2: a change of data or encoder between the campaigns is not ruled out" in text
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp, plain=plain, enc_zero=False), tp / "r.md")
        assert "| K2 | early_ft10_p3 | 1 of 2 | 0 of 2 |" in text, "(a) alone does not suffice"
        assert "- K2: a change of data or encoder between the campaigns is not ruled out" in text


def test_readout4_filters_seed_group_task_and_seed() -> None:
    other = [{"group": g, "model": "bert-base-uncased", "task": "rte", "pooling": "cls", "seed": s,
              "gap_max": 0.0, "loss1_diff": 0.0}
             for g, s in (("early_ft10", 7), ("early_ft10_p3", 8))]
    other.append({"group": "early_ft10_p3", "model": "roberta-base", "task": "qnli",
                  "pooling": "cls", "seed": 7, "gap_max": 0.0, "loss1_diff": 0.0})
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp, tsv_zero=False, enc_zero=False, extra=other), tp / "r.md")
        assert "| K2 | early_ft10_p3 | 0 of 2 | 1 of 3 |" in text, "other group, seed or task"
        assert "| K4 | early_ft10 | 0 of 2 | 0 of 4 |" in text


def test_precondition_needs_same_fingerprint() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        paths = build(tp)
        put(paths["s2"] / "d2" / s2.rel(CFG), record(CFG, [10, 11, 12], det=True,
                                                    train_fingerprint="other"))
        text = run(paths, tp / "r.md")
        assert "| K1 | yes | no | none |" in text and "Precondition: fails." in text
        assert "Rule A" in text and "Rule D: not explained" in text, "rule D needs no precondition"


def test_env_column_and_nan() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        paths = build(tp)
        put(paths["s2"] / "p2" / s2.rel(CFG), record(CFG, [10, 11, 12], torch="2.6.0",
                                                    gpu="NVIDIA A100"))
        text = run(paths, tp / "r.md")
        assert "| K1 | P2 | yes | 0.0000 | no | 0.0500 | torch, gpu |" in text
        assert "| K1 | P1 | yes | 0.0000 | no | 0.0500 | none |" in text
        assert "Runs whose torch, transformers, gpu differs from a recorded run: 1 of 20." in text
    a, b = record(CFG, [10, 11, 12]), record(CFG, [10, 11, 12])
    a["epochs"][2]["val_loss"] = b["epochs"][2]["val_loss"] = float("nan")
    try:
        s2.same(a, b)
    except ValueError as e:
        assert "NaN" in str(e)
    else:
        raise AssertionError("NaN compared as a value")


def test_input_files_listed_with_md5() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        paths = build(tp)
        text = run(paths, tp / "r.md")
        part = text.split("## Input files (32)\n\n", 1)[1].splitlines()
        assert len(part) == 32 and all(ln.startswith("- ") for ln in part)
        p = paths["s2"] / "d1" / s2.rel(CFG)
        assert f"- {p} {hashlib.md5(p.read_bytes()).hexdigest()}" in part
        log = paths["s2"] / "logs" / "t4gap2_K1.sbatch_1001.log"
        assert any(ln.startswith(f"- {log} ") for ln in part)


def test_rule_c_small_gaps() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp, plain={("K4", "p1"): [11, 11, 12]}), tp / "r.md")
        assert "with a plain gap above 0.05: 0 of 4." in text
        assert "Rule C: nondeterminism present" in text


def test_rule_a_and_collapse() -> None:
    dets = {("K1", "d2"): [10, 11, 13]}
    plain = {("K3", "p1"): [5, 6, 7], ("K3", "p2"): [5, 6, 7], ("K3", "p3"): [5, 6, 7]}
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp, plain=plain, dets=dets), tp / "r.md")
        assert "| K1 | no | yes | none |" in text
        assert "Precondition: fails." in text and "Rule A: deterministic setting not achieved" in text
        assert "| 3 of 3 | 0 of 2 |" in text, "K3 plain runs sit at val_majority 0.25"
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp, plain={("K2", "p2"): [10, 13, 12]}, dets=dets), tp / "r.md")
        assert "Rule A: deterministic" in text
        assert "Rule B:" not in text and "Rule C:" not in text and "Rule D:" not in text
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        text = run(build(tp, codes={("K2", "d1"): 1, ("K2", "d2"): 1}), tp / "r.md")
        assert "| K2 | n/a | n/a | d1, d2 |" in text and "Rule A" in text
        assert "Rule D: not explained" in text, "all plain pairs equal, so rule D is read too"
        assert "- K2 D1 stopped: RuntimeError: no deterministic implementation" in text
        assert "| K2 | 10.0 | n/a | n/a | 1000 | n/a |" in text


def test_aborts() -> None:
    cases = [
        (lambda p: (p["s2"] / "p2" / s2.rel(CFG)).unlink(), "exit 0 but no run file"),
        (lambda p: put(p["s2"] / "p9" / "rte" / "x_cls_s1.json", {}), "outside the design"),
        (lambda p: (p["s2"] / "logs" / "t4gap2_K1.sbatch_2.log").write_text(""), "2 job logs"),
        (lambda p: (p["root"] / "early_ft" / s2.rel(CFG)).unlink(), "no recorded old run"),
        (lambda p: put(p["s2"] / "p1" / s2.rel(CFG), record(CFG, [10, 11, 12], n_val=40)),
         "data or settings differ"),
    ]
    for change, msg in cases:
        with tempfile.TemporaryDirectory() as t:
            tp = Path(t)
            paths = build(tp)
            change(paths)
            got = aborts(lambda paths=paths, tp=tp: run(paths, tp / "r.md"))
            assert msg in got, (msg, got)
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        paths = build(tp, codes={("K1", "p3"): 1})
        assert "plain run exited 1" in aborts(lambda: run(paths, tp / "r.md"))
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        paths = build(tp)
        log = paths["s2"] / "logs" / "t4gap2_K4.sbatch_1004.log"
        log.write_text(log.read_text().replace("arm p3 exit 0\n", ""))
        assert "expected ['p1', 'd1', 'p2', 'd2', 'p3']" in aborts(lambda: run(paths, tp / "r.md"))
        (tp / "r2.md").write_text("old")
        assert "exists" in aborts(lambda: run(paths, tp / "r2.md"))
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        paths = build(tp)
        assert "pinned" in aborts(lambda: s2.main(
            ["--root", str(paths["root"]), "--s2", str(paths["s2"]), "--tsv", str(REPO / "RESULTS.md"),
             "--code_root", str(REPO), "--out", str(tp / "r.md")]))


def test_report_written_with_md5() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        paths = build(tp)
        s2.TSV_MD5 = hashlib.md5(paths["tsv"].read_bytes()).hexdigest()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            s2.main(["--root", str(paths["root"]), "--s2", str(paths["s2"]), "--tsv",
                     str(paths["tsv"]), "--code_root", str(REPO), "--out", str(tp / "o" / "r.md")])
        md5 = hashlib.md5((tp / "o" / "r.md").read_bytes()).hexdigest()
        assert buf.getvalue().endswith(f"md5 {md5}\n")
        assert (tp / "o" / "r.md").read_text().startswith(s2.TITLE)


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
