from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

from analysis import paperB_b9_pilot_gate as pg

REPO = Path(__file__).resolve().parents[1]
N_VAL = {"agnews": 2000, "mnli": 2000, "qnli": 2000, "rte": 277, "airline": 1464}
MAJORITY = 100
NAN_LINE = "ValueError: bad epoch record {'epoch': 2, 'train_loss': nan, 'val_acc': 0.8765, 'val_loss': nan}"
DET_LINE = ("RuntimeError: cumsum_cuda_kernel does not have a deterministic implementation, but you set "
            "'torch.use_deterministic_algorithms(True)'. You can turn off determinism just for this operation")


def record(c: pg.Cell, correct: int, **extra: object) -> dict:
    n = N_VAL[c.task]
    epochs = [{"epoch": e, "train_loss": 0.5, "val_acc": correct / n, "val_loss": 0.6}
              for e in range(1, pg.EPOCHS + 1)]
    return {"model": c.model, "task": c.task, "pooling": c.pooling, "seed": c.seed, "n_train": 2490, "n_val": n,
            "val_majority": MAJORITY / n, "train_idx_md5": f"t{c.seed}", "val_idx_md5": f"v{c.seed}",
            "lr": float(c.rate), "batch_size": 32, "max_length": 256, **pg.ENVIRONMENT, "epochs": epochs,
            "total_s": 100.04, **extra}


def det_record(c: pg.Cell, correct: int) -> dict:
    return record(c, correct, deterministic=True, cublas_workspace=":4096:8", train_fingerprint="f", total_s=102.05)


def put(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def stop(t4: Path, name: str, code: int, message: str) -> None:
    log = t4 / name.split("/")[0] / "logs" / f"job_{len(list(t4.glob('b9_lr*/logs/*')))}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"epoch 1: val_acc=0.8765\n{message}\n\nb9_exit={code} run={name}\n")


def pilot_name(rate: str, model: str = "roberta-base") -> str:
    return pg.run_id(pg.Cell(rate, model, "rte", "cls", 42))


def gate(change=None, out: str = "gate.md") -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as td:
        t4 = Path(td)
        for name, c in pg.PILOT.items():
            put(t4 / name, det_record(c, 243))
            if c.rate == pg.REF:
                put(t4 / name.replace("b9_lr5e-5", "early_ft10"), record(c, 243))
        if change:
            change(t4)
        code = ""
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                pg.main(["--t4", td, "--out", str(t4 / out), "--code_root", str(REPO)])
            except SystemExit as e:
                code = str(e)
        path = t4 / out
        return (path.read_text() if path.exists() else ""), code


def edit(name: str, **new: object):
    def change(t4: Path) -> None:
        data = json.loads((t4 / name).read_text())
        put(t4 / name, data | new)
    return change


def error(name: str, code: int, message: str):
    def change(t4: Path) -> None:
        (t4 / name).unlink()
        stop(t4, name, code, message)
    return change


def test_grid_and_pilot() -> None:
    assert len(pg.GRID) == 840 and len(pg.PILOT) == 21
    assert {(c.task, c.pooling, c.seed) for c in pg.PILOT.values()} == {("rte", "cls", 42)}
    assert {c.rate for c in pg.GRID.values() if c.seed in pg.NOISE_SEEDS} == {"5e-5"}
    assert "b9_lr1.5e-5/rte/dmis-lab__biobert-v1.1_cls_s42.json" in pg.PILOT


def test_pass_prints_times_and_no_accuracy() -> None:
    text, code = gate()
    assert code == "" and "\nGATE: pass (21 of 21 runs pass, 0 numerical" in text, (text, code)
    assert "| roberta-base | 5e-5 | pass | 102.1 | 100.0 |" in text, text
    assert "| roberta-base | 1.5e-4 | pass | 102.1 |  |" in text
    assert not re.search(r"val_acc|collaps|0\.877|87\.7|243", text.partition("| encoder")[2]), text


def test_nan_at_the_top_rate_is_listed_not_failed() -> None:
    name = pilot_name("1.5e-4")
    text, code = gate(error(name, 1, NAN_LINE))
    assert code == "" and "GATE: pass (20 of 21 runs pass, 1 numerical" in text, (text, code)
    assert f"- numerical failure: {name}: NaN training loss" in text and "0.8765" not in text


def test_nan_at_a_lower_rate_fails() -> None:
    for rate in ("1.5e-5", "5e-5"):
        text, code = gate(error(pilot_name(rate), 1, NAN_LINE))
        assert code.startswith("ABORT: the pilot gate failed") and "\nGATE: FAIL" in text, (text, code)
        assert "0.8765" not in text


def test_errors_fail_and_name_determinism() -> None:
    text, code = gate(error(pilot_name("1.5e-4"), 1, DET_LINE + "\nmore"))
    assert "GATE: FAIL" in text and "determinism error" in text and code
    text, code = gate(error(pilot_name("1.5e-4"), 127, "bash: no python"))
    assert "GATE: FAIL" in text and "script error" in text and "bash: no python" in text and code
    text, code = gate(error(pilot_name("1.5e-4"), 1, "epoch 3: val_acc=0.8765"))
    assert "GATE: FAIL" in text and "0.8765" not in text and "message withheld" in text and code


def test_each_field_is_checked() -> None:
    name = pilot_name("1.5e-5")
    epochs = det_record(pg.GRID[name], 243)["epochs"]
    for key, new in {"lr": 5e-5, "deterministic": False, "cublas_workspace": ":16:8", "gpu": "Tesla P100",
                     "torch": "2.6", "transformers": "4.47", "n_train": 1, "n_val": 1, "train_idx_md5": "x",
                     "val_idx_md5": "x", "epochs": epochs[:9], "batch_size": 16, "model": "bert"}.items():
        text, code = gate(edit(name, **{key: new}))
        assert "GATE: FAIL (20 of 21" in text and code and f"FAIL: {name}: " in text, (key, text)


def test_unfinished_pilot_aborts_without_a_report() -> None:
    name = pilot_name("5e-5")

    def interrupted(t4: Path) -> None:
        put(t4 / name, record(pg.GRID[name], 243))
        stop(t4, name, 1, "ConnectionError: hub")

    def truncated(t4: Path) -> None:
        (t4 / name).write_text('{"deterministic": true,')

    for change in (lambda t4: (t4 / name).unlink(), error(name, 137, "Killed"), error(name, 143, ""),
                   interrupted, truncated):
        text, code = gate(change)
        assert text == "" and "resubmit their jobs" in code and name in code, code


def test_aborts() -> None:
    _, code = gate(lambda t4: (t4 / "gate.md").write_text("old"))
    assert "exists; write to a new --out" in code
    _, code = gate(lambda t4: (t4 / pilot_name("5e-5").replace("b9_lr5e-5", "early_ft10")).unlink())
    assert "no 12.29 run" in code

    def outside(t4: Path) -> None:
        stop(t4, pilot_name("5e-5"), 1, "x")
        log = next(t4.glob("b9_lr*/logs/*.log"))
        log.write_text(log.read_text().replace("_s42", "_s7"))
    assert "outside the grid" in gate(outside)[1]
    saved = pg.PINNED["scripts/task4_early_ft.py"]
    pg.PINNED["scripts/task4_early_ft.py"] = "0"
    try:
        assert "pinned 0" in gate()[1]
    finally:
        pg.PINNED["scripts/task4_early_ft.py"] = saved


def run_tests(found: dict) -> None:
    tests = [v for k, v in found.items() if k.startswith("test_")]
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
    run_tests(globals())
