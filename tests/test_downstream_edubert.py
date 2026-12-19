from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
from pathlib import Path

from tests.test_estimators import _fake_encoder, _make_processed

REPO = Path(__file__).resolve().parents[1]


def _ds():
    spec = importlib.util.spec_from_file_location("downstream_edubert",
                                                  REPO / "scripts" / "downstream_edubert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(extra: list[str], tmp: Path) -> tuple[str, str | None]:
    tgt = tmp / "tgt"
    if not tgt.exists():
        _make_processed(tmp, "tgt", n_students=24)
        _fake_encoder(tmp / "enc.pt", str(tgt), 6, seed=1, max_len=64)
    argv = ["downstream_edubert.py", "--task", "next_skill", "--processed_dir", str(tgt),
            "--init", "pretrained", "--encoder_ckpt", str(tmp / "enc.pt"), "--epochs", "1",
            "--d_model", "16", "--n_layers", "2", "--run_type", "t", "--ckpt_dir",
            str(tmp / "ck"), *extra]
    buf, old = io.StringIO(), sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(buf):
            ds = _ds()
            ds.get_device = lambda: "cpu"
            ds.main()
        err = None
    except SystemExit as e:
        err = str(e.code)
    finally:
        sys.argv = old
    return buf.getvalue(), err


def test_dropped_shared_tensor_is_refused() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _, err = _run(["--max_seq_len", "32"], tmp)
        assert err and "pos_emb.weight" in err, err
        out, err = _run(["--max_seq_len", "64"], tmp)
        assert err is None and "test top-1 acc" in out, (err, out[-500:])


def test_tests_the_best_epoch_without_reading_the_file_back() -> None:
    import torch

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        out, err = _run(["--max_seq_len", "64", "--epochs", "2"], tmp)
        assert err is None, err
        save = torch.save
        torch.save = lambda obj, path: Path(path).write_bytes(b"overwritten by another job")
        try:
            out2, err = _run(["--max_seq_len", "64", "--epochs", "2"], tmp)
        finally:
            torch.save = save
        assert err is None, err
        top1 = [ln for ln in out.splitlines() if ln.startswith("test top-1")]
        top1_2 = [ln for ln in out2.splitlines() if ln.startswith("test top-1")]
        assert top1 and top1 == top1_2, (top1, top1_2)


def main() -> None:
    tests = [test_dropped_shared_tensor_is_refused,
             test_tests_the_best_epoch_without_reading_the_file_back]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
