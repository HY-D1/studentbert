from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from tools import c4_pilot_gate as g


def write_run(root: Path, source: str, rate: str, *, lr: float | None = None, epochs: int = 20,
              nan_at: int | None = None, test: bool = True, ckpt: bool = True) -> None:
    name = g.run_name("assist2017", source, rate, 42)
    lines = [f"device=cuda  num_skills=10  run={name}  init=pretrained  train_students=3000  "
             "seed=42"]
    for e in range(1, epochs + 1):
        loss = "nan" if nan_at is not None and e >= nan_at else "0.5000"
        lines.append(f"epoch {e:3d}  train_loss={loss}  val_AUC=0.7000")
    if test:
        lines += ["", f"=== EduBERT-KT ({name}, init=pretrained) ===", "best val AUC   : 0.7000",
                  "test AUC       : 0.7100"]
    (root / f"{g.run_type('assist2017', source, rate, 42)}_1.log").write_text("\n".join(lines) + "\n")
    if ckpt:
        cfg = {"processed_dir": "../processed/assist2017", "init": "pretrained",
               "encoder_ckpt": f"../checkpoints/edubert_{source}_pretrain_full_encoder.pt",
               "epochs": 20, "batch_size": 64, "lr": float(rate) if lr is None else lr,
               "warmup_frac": 0.1, "n_students": 3000, "seed": 42}
        torch.save({"model_state": {"w": torch.zeros(1)}, "epoch": 3, "config": cfg},
                   root / "ck" / f"{name}_best.pt")


def full(root: Path) -> None:
    (root / "ck").mkdir()
    for s in g.SOURCES:
        for r in g.RATES:
            write_run(root, s, r)


def run_gate(root: Path) -> tuple[str, str | None]:
    out = io.StringIO()
    code = None
    with contextlib.redirect_stdout(out):
        try:
            g.main(["--logs", *map(str, sorted(root.glob("*.log"))), "--ckpt_dir", str(root / "ck")])
        except SystemExit as e:
            code = str(e.code)
    return out.getvalue(), code


def test_pass() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        full(root)
        out, code = run_gate(root)
        assert code is None and "GATE PASS: 14 runs complete" in out, (out, code)


def test_nan_at_high_rate_is_recorded_not_failed() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        full(root)
        write_run(root, "ednet", "3e-3", nan_at=4, test=False, ckpt=False)
        out, code = run_gate(root)
        assert code is None and "NUMERICAL FAILURE" in out and "13 runs complete" in out \
            and "1 numerical failures" in out, (out, code)


def test_nan_at_low_rate_fails() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        full(root)
        write_run(root, "ednet", "3e-4", nan_at=4)
        out, code = run_gate(root)
        assert code is not None and "GATE FAIL" in out, (out, code)


def test_wrong_rate_in_checkpoint_fails() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        full(root)
        write_run(root, "junyi", "3e-4", lr=1e-3)
        out, code = run_gate(root)
        assert code is not None and "lr 0.001, expected 0.0003" in out, (out, code)


def test_short_run_missing_test_and_duplicate_log_fail() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        full(root)
        write_run(root, "algebra2005", "3e-4", epochs=19, test=False)
        dup = root / f"{g.run_type('assist2017', 'bridge2006', '3e-3', 42)}_1.log"
        (root / "extra.log").write_text(dup.read_text())
        out, code = run_gate(root)
        assert "19 epoch lines" in out and "no test AUC" in out and "2 logs hold" in out, out
        assert code is not None


def test_missing_checkpoint_fails() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        full(root)
        name = g.run_name("assist2017", "assist2009", "3e-4", 42)
        (root / "ck" / f"{name}_best.pt").unlink()
        out, code = run_gate(root)
        assert code is not None and "is missing" in out, (out, code)


def test_generator_refuses_without_gate() -> None:
    gen = Path(__file__).resolve().parent.parent / "slurm" / "generators" / "gen_c4_lr_jobs.sh"
    with tempfile.TemporaryDirectory() as d:
        bin_dir = Path(d) / "bin"
        bin_dir.mkdir()
        (bin_dir / "sinfo").write_text("#!/bin/sh\necho 'gpu:v100-sxm2:4'\n")
        (bin_dir / "sinfo").chmod(0o755)
        code = Path(d) / "code"
        code.mkdir()
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "CODE": str(code), "C4_GPU": "v100-sxm2"}
        r = subprocess.run(["bash", str(gen)], env=env, capture_output=True, text=True)
        assert "pass the pilot gate first" in r.stdout and r.returncode == 1, r
        r = subprocess.run(["bash", str(gen)], env={**env, "PILOT": "1"}, capture_output=True,
                           text=True)
        assert "MISSING ENCODER" in r.stdout and r.returncode == 1, r
        ck = Path(d) / "checkpoints"
        ck.mkdir()
        for s in g.SOURCES:
            (ck / f"edubert_{s}_pretrain_full_encoder.pt").write_text("x")
        r = subprocess.run(["bash", str(gen)], env={**env, "PILOT": "1"}, capture_output=True,
                           text=True)
        assert "written 14 " in r.stdout, r
        jobs = sorted((code / "queue_c4_pilot").glob("*.sbatch"))
        assert len(jobs) == 14
        text = jobs[0].read_text()
        assert "--lr 3e-" in text and "--epochs 20" in text and "--seed 42" in text, text
        (code / "c4_pilot_gate_1.log").write_text("GATE PASS: test\n")
        r = subprocess.run(["bash", str(gen)], env=env, capture_output=True, text=True)
        assert "written 294 " in r.stdout, r


TESTS = [test_pass, test_nan_at_high_rate_is_recorded_not_failed, test_nan_at_low_rate_fails,
         test_wrong_rate_in_checkpoint_fails, test_short_run_missing_test_and_duplicate_log_fail,
         test_missing_checkpoint_fails, test_generator_refuses_without_gate]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
