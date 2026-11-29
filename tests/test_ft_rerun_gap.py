from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

from tools import ft_rerun_gap as fg


def record(accs: list[float], model: str = "roberta-base", **over) -> dict:
    r = {"model": model, "task": "rte", "pooling": "cls", "seed": 42, "n_train": 10000,
         "n_val": 4, "train_idx_md5": "a", "val_idx_md5": "b", "lr": 5e-5, "batch_size": 32,
         "max_length": 256, "val_majority": 0.5, "torch": "2.5.1", "transformers": "4.46.3",
         "gpu": "Tesla V100-SXM2-32GB",
         "epochs": [{"epoch": i + 1, "val_acc": v, "train_loss": 0.7, "epoch_s": 30.0}
                    for i, v in enumerate(accs)]}
    r.update(over)
    return r


def write(root: Path, name: str, rec: dict) -> None:
    p = root / "rte" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))


def setup(tmp: Path) -> tuple[Path, Path]:
    new, old = tmp / "early_ft10", tmp / "early_ft"
    write(old, "bert_cls_s42.json", record([0.75, 0.75, 1.0], model="bert-base-uncased"))
    write(new, "bert_cls_s42.json", record([0.75, 0.75, 1.0] + [1.0] * 7,
                                           model="bert-base-uncased"))
    write(old, "roberta_cls_s42.json", record([0.5, 0.5, 0.5], transformers="4.45.0"))
    write(new, "roberta_cls_s42.json", record([0.75, 0.75, 1.0] + [1.0] * 7))
    return new, old


def test_pairs_and_report() -> None:
    with tempfile.TemporaryDirectory() as t:
        new, old = setup(Path(t))
        rows = fg.load([(str(new), str(old))], 2, 10)
        by = {r["model"]: r for r in rows}
        assert by["bert-base-uncased"]["gap_max"] == 0
        rob = by["roberta-base"]
        assert (rob["gap1"], rob["gap3"]) == (0.25, 0.5)
        assert rob["collapsed_old"] and not rob["collapsed_new"], "old run sits at val_majority"
        text = "\n".join(fg.report(rows))
        assert "- transformers: differs in 1 of 2" in text
        assert "- torch: differs in 0 of 2" in text
        assert "exactly one run collapsed (validation accuracy equal to val_majority) in 1" in text
        assert "Pairs equal at epoch 1 but not at epoch 3: 0 of 2." in text


def test_aborts() -> None:
    with tempfile.TemporaryDirectory() as t:
        new, old = setup(Path(t))
        for expect, broken in ((3, None), (2, "settings")):
            if broken:
                write(old, "bert_cls_s42.json", record([0.75, 0.75, 1.0], lr=1e-4))
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    fg.load([(str(new), str(old))], expect, 10)
            except SystemExit as e:
                assert str(e).startswith("ABORT"), e
            else:
                raise AssertionError(f"no abort for {expect}, {broken}")


def test_main_writes_files() -> None:
    with tempfile.TemporaryDirectory() as t:
        new, old = setup(Path(t))
        out = Path(t) / "gap"
        with contextlib.redirect_stdout(io.StringIO()):
            fg.main(["--pair", str(new), str(old), "--expect", "2", "--out", str(out)])
        assert (Path(t) / "gap.tsv").read_text().count("\n") == 3
        assert "Files: gap.tsv " in (Path(t) / "gap_report.md").read_text()


def main() -> None:
    tests = [test_pairs_and_report, test_aborts, test_main_writes_files]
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
