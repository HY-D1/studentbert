from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

from tools import ft_rerun_gap as fg
from tools import ft_rerun_top as ft


def record(accs: list[float], model: str, seed: int = 42, **over) -> dict:
    r = {"model": model, "task": "rte", "pooling": "cls", "seed": seed, "n_train": 10, "n_val": 4,
         "train_idx_md5": "a", "val_idx_md5": "b", "lr": 5e-5, "batch_size": 32, "max_length": 256,
         "val_majority": 0.5, "torch": "2", "transformers": "4", "gpu": "V100",
         "epochs": [{"epoch": i + 1, "val_acc": v, "train_loss": 0.7, "epoch_s": 1.0}
                    for i, v in enumerate(accs)]}
    return {**r, **over}


RUNS = {"a/one": ([0.5, 0.5, 0.5], [0.75, 1.0, 0.75]), "b": ([0.75, 0.5, 0.75], [0.75, 0.75, 0.75]),
        "c": ([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])}


def setup(tmp: Path) -> list[str]:
    new, old = tmp / "early_ft10", tmp / "early_ft"
    for m, (o, n) in RUNS.items():
        for root, accs in ((old, o), (new, n + [1.0] * 7)):
            p = root / "rte" / f"{m.replace('/', '__')}_cls_s42.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(record(accs, m)))
    rows = fg.load([(str(new), str(old))], 3, 10)
    tsv = tmp / "gap.tsv"
    with tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return ["--tsv", str(tsv), "--pair", str(new), str(old), "--top", "2",
            "--out", str(tmp / "out.md")]


def run(args: list[str]) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ft.main(args)
    return buf.getvalue()


def aborts(args: list[str], word: str) -> None:
    try:
        run(args)
    except SystemExit as e:
        assert word in str(e.code), e.code
        return
    raise AssertionError("no abort")


def test_list_order_epoch_and_one_class() -> None:
    with tempfile.TemporaryDirectory() as t:
        text = run([*setup(Path(t)), "--no-pin"])
    assert "| 1 | rte | a/one | cls | 42 | 2 | 50.00 | 50.00 | 100.00 | 50.00 | earlier run | " \
           "earlier run |" in text, text
    assert "| 2 | rte | b | cls | 42 | 2 | 25.00 | 50.00 | 75.00 | 50.00 | earlier run |" in text
    assert "| 3 |" not in text
    assert "- task: rte 2" in text
    assert "Pairs that differ in torch, transformers, gpu: 0 of 2." in text


def test_one_class_at_epoch_and_at_any_epoch_can_differ() -> None:
    old, new = record([0.5, 1.0, 1.0], "b"), record([0.75, 0.5, 1.0], "b")
    assert ft.label(ft.at_share(old, 2), ft.at_share(new, 2)) == "rerun"
    assert ft.label(ft.at_share(old, 1), ft.at_share(new, 1)) == "earlier run"


def test_aborts() -> None:
    with tempfile.TemporaryDirectory() as t:
        args = setup(Path(t))
        aborts(args, "expected")
        p = Path(t) / "early_ft" / "rte" / "b_cls_s42.json"
        keep = p.read_text()
        p.write_text(json.dumps(record([0.75, 0.25, 0.75], "b")))
        aborts([*args, "--no-pin"], "recorded")
        p.write_text(json.dumps(record([0.75, 0.5, 0.75], "b", lr=1e-5)))
        aborts([*args, "--no-pin"], "differ")
        p.write_text(keep)
        run([*args, "--no-pin"])
        aborts([*args, "--no-pin"], "exists")


def main() -> None:
    tests = [test_list_order_epoch_and_one_class,
             test_one_class_at_epoch_and_at_any_epoch_can_differ, test_aborts]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
