from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts import c6_extract as ex
from scripts import c6_finetune as ft

GEN = ex.REPO / "slurm" / "generators" / "gen_c6_gold_v2.sh"
GEN_V1 = ex.REPO / "slurm" / "generators" / "gen_c6_gold.sh"
SQUEUE = """#!/bin/sh
[ -e "$STATE/squeue_fail" ] && exit 1
cat "$STATE/running" 2>/dev/null
exit 0
"""


def setup(d: Path) -> dict:
    for rel in ("code/scripts/c6_finetune.py", "code/benchmark_final/c6_setup_splits.tsv"):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).touch()
    (d / "data").mkdir()
    (d / "bin").mkdir()
    (d / "state").mkdir()
    (d / "bin" / "squeue").write_text(SQUEUE)
    (d / "bin" / "squeue").chmod(0o755)
    return {**os.environ, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(d / "state"),
            "USER": "me", "CODE": str(d / "code"), "DATA": str(d / "data"),
            "RUNS": str(d / "runs"), "Q": str(d / "q")}


def generate(env: dict, gen: Path = GEN) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    out = subprocess.run(["bash", str(gen)], env=env, capture_output=True, text=True)
    jobs = {p.name: p.read_text() for p in Path(env["Q"]).glob("*.sbatch")}
    return out, jobs


def done(d: Path, target: str, model: str, lr: float, seeds) -> None:
    for s in seeds:
        p = d / "runs" / target / model / f"lr{lr:g}_seed{s}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def test_same_jobs_as_v1() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        for lr in ft.LRS["hetero"]:
            done(d, "pets", "convnext_base.fb_in1k", lr, ft.SEEDS)
        done(d, "cifar100", "resnet152", ft.LRS["standard"][0], [42])
        out1, v1 = generate({**env, "Q": str(d / "q1")}, GEN_V1)
        out2, v2 = generate(env)
        assert out1.returncode == 0 and out2.returncode == 0, (out1.stderr, out2.stderr)
        assert len(v2) == 273 and v1 == v2, (len(v1), len(v2))
        assert "jobs written: 273, runs to do: 818, cells already complete: 3" in out2.stdout


def test_job_in_squeue_is_skipped() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        live = "c6gold_pets_resnet50_lr0.0003.sbatch"
        (d / "state" / "running").write_text(f"{live}\nsomething_else.sbatch\n")
        out, jobs = generate(env)
        assert out.returncode == 0, out.stderr
        assert len(jobs) == 275 and live not in jobs, len(jobs)
        assert "in squeue: 1," in out.stdout, out.stdout


def test_job_in_queue_or_done_is_skipped() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        (d / "q" / "done").mkdir(parents=True)
        sent = "c6gold_eurosat_convnext_base.fb_in1k_lr3e-05.sbatch"
        waiting = "c6gold_bloodmnist_googlenet_lr0.001.sbatch"
        (d / "q" / "done" / sent).write_text("submitted\n")
        (d / "q" / waiting).write_text("waiting\n")
        out, jobs = generate(env)
        assert out.returncode == 0, out.stderr
        assert len(jobs) == 275 and sent not in jobs and jobs[waiting] == "waiting\n", len(jobs)
        assert "jobs written: 274," in out.stdout and "already queued: 1" in out.stdout
        assert f"failed or cut (in done/, not in squeue, runs missing): move {d / 'q' / 'done' / sent}" in out.stdout, out.stdout
        again, jobs2 = generate(env)
        assert "jobs written: 0," in again.stdout and jobs2 == jobs, again.stdout


def test_failing_squeue_aborts() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        (d / "state" / "squeue_fail").touch()
        out, jobs = generate(env)
        assert out.returncode == 1 and "ABORT: squeue failed" in out.stderr, out
        assert jobs == {}


def main() -> None:
    tests = [test_same_jobs_as_v1, test_job_in_squeue_is_skipped,
             test_job_in_queue_or_done_is_skipped, test_failing_squeue_aborts]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
