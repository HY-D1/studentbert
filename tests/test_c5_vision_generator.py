from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts import c5_vision as cv
from scripts import c6_extract as ex

GEN = ex.REPO / "slurm" / "generators" / "gen_c5_vision.sh"
SQUEUE = """#!/bin/sh
[ -e "$STATE/squeue_fail" ] && exit 1
cat "$STATE/running" 2>/dev/null
exit 0
"""


def setup(d: Path) -> dict:
    for rel in ("code/scripts/c5_vision.py", "code/benchmark_final/c6_setup_splits.tsv",
                "code/benchmark_final/paperB_c6_vision_gold.tsv", "ro/readout_log.jsonl"):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).touch()
    for sub in ("data", "bin", "state"):
        (d / sub).mkdir()
    (d / "bin" / "squeue").write_text(SQUEUE)
    (d / "bin" / "squeue").chmod(0o755)
    return {**os.environ, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(d / "state"),
            "USER": "me", "CODE": str(d / "code"), "DATA": str(d / "data"),
            "RUNS": str(d / "runs"), "READOUTS": str(d / "ro"), "Q": str(d / "q")}


def generate(env: dict) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
    jobs = {p.name: p.read_text() for p in Path(env["Q"]).glob("*.sbatch")}
    return out, jobs


def done(d: Path, regime: str, target: str, model: str, seeds) -> None:
    for s in seeds:
        p = d / "runs" / regime / target / model / f"seed{s}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def test_all_cells_and_the_command() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        out, jobs = generate(env)
        assert out.returncode == 0, out.stderr
        assert len(jobs) == 48 and "jobs written: 48, runs to do: 144," in out.stdout, out.stdout
        job = jobs["c5v_lpft_eurosat_convnext_base.clip_laiona.sbatch"]
        line = job.splitlines()[-1]
        args = shlex.split(line.split(" PYTHONPATH=. ", 1)[1])
        assert args[1:3] == ["scripts/c5_vision.py", "train"], args
        opts = dict(zip(args[3::2], args[4::2], strict=False))
        assert opts["--regime"] == "lpft" and opts["--targets"] == "eurosat"
        assert opts["--models"] == "convnext_base.clip_laiona" and opts["--readouts"] == str(d / "ro")
        assert line.endswith("--seeds 42 1 2 --workers 8"), line
        assert "#SBATCH --gres=gpu:1" in job and "#SBATCH --exclude=c0615" in job
        names = {n[len("c5v_"):-len(".sbatch")] for n in jobs}
        assert names == {f"{g}_{t}_{m}" for g in cv.REGIMES for t in cv.TARGETS
                         for m in ex.HETERO}


def test_complete_live_queued_and_cut_cells_are_skipped() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        done(d, "block", "cifar100", ex.HETERO[0], (42, 1, 2))
        done(d, "block", "cifar100", ex.HETERO[1], (42,))
        live = f"c5v_lpft_cifar100_{ex.HETERO[2]}.sbatch"
        (d / "state" / "running").write_text(f"{live}\n")
        (d / "q" / "done").mkdir(parents=True)
        cut = f"c5v_block_eurosat_{ex.HETERO[3]}.sbatch"
        (d / "q" / "done" / cut).write_text("sent\n")
        out, jobs = generate(env)
        assert out.returncode == 0, out.stderr
        assert "jobs written: 45, runs to do: 134, cells already complete: 1, in squeue: 1, " \
               "already queued: 0" in out.stdout, out.stdout
        assert f"move {d / 'q' / 'done' / cut} back" in out.stdout
        again, jobs2 = generate(env)
        assert "jobs written: 0," in again.stdout and "already queued: 45" in again.stdout
        assert jobs2 == jobs


def test_missing_readouts_or_squeue_failure_abort() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        (d / "ro" / "readout_log.jsonl").unlink()
        out, jobs = generate(env)
        assert out.returncode == 1 and "MISSING:" in out.stdout and jobs == {}
        (d / "ro" / "readout_log.jsonl").touch()
        (d / "state" / "squeue_fail").touch()
        out, jobs = generate(env)
        assert out.returncode == 1 and "ABORT: squeue failed" in out.stderr and jobs == {}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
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
