from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
from pathlib import Path

from tests.test_estimators import _fake_encoder, _make_processed

REPO = Path(__file__).resolve().parents[1]


def _ft():
    spec = importlib.util.spec_from_file_location("finetune_edubert",
                                                  REPO / "scripts" / "finetune_edubert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(extra: list[str], tmp: Path) -> tuple[str, str | None]:
    tgt = tmp / "tgt"
    if not tgt.exists():
        _make_processed(tmp, "tgt", n_students=24)
        _fake_encoder(tmp / "enc.pt", str(tgt), 6, seed=1, max_len=64)
    argv = ["finetune_edubert.py", "--processed_dir", str(tgt), "--init", "pretrained",
            "--encoder_ckpt", str(tmp / "enc.pt"), "--epochs", "1", "--d_model", "16",
            "--n_layers", "2", "--run_type", "t", "--ckpt_dir", str(tmp / "ck"), *extra]
    buf, old = io.StringIO(), sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(buf):
            ft = _ft()
            ft.get_device = lambda: "cpu"
            ft.main()
        err = None
    except SystemExit as e:
        err = str(e.code)
    finally:
        sys.argv = old
    return buf.getvalue(), err


def test_shorter_positional_table_is_refused_unless_model_len_is_kept() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _, err = _run(["--max_seq_len", "32"], tmp)
        assert err and "pos_emb.weight" in err, err
        out, err = _run(["--max_seq_len", "32", "--model_max_len", "64"], tmp)
        assert err is None, err
        assert "skipped" not in out and "test AUC" in out
        loaded = next(ln for ln in out.splitlines() if ln.startswith("loaded "))
        k, n = loaded.split()[1].split("/")
        assert k == n, loaded


def test_tests_the_best_epoch_without_reading_the_file_back() -> None:
    import torch

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        out, err = _run(["--max_seq_len", "64", "--epochs", "2"], tmp)
        assert err is None and "test AUC" in out, err
        save = torch.save
        torch.save = lambda obj, path: Path(path).write_bytes(b"overwritten by another job")
        try:
            out2, err = _run(["--max_seq_len", "64", "--epochs", "2"], tmp)
        finally:
            torch.save = save
        assert err is None, err
        auc = [ln for ln in out.splitlines() if ln.startswith("test AUC")]
        auc2 = [ln for ln in out2.splitlines() if ln.startswith("test AUC")]
        assert auc == auc2, (auc, auc2)


def main() -> None:
    tests = [test_shorter_positional_table_is_refused_unless_model_len_is_kept,
             test_tests_the_best_epoch_without_reading_the_file_back]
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
