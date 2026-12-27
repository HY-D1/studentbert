from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts import c6_extract as ex
from scripts import c6x_cases as cs

GEN = ex.REPO / "slurm" / "generators" / "gen_c6x.sh"
SQUEUE = """#!/bin/sh
[ -e "$STATE/squeue_fail" ] && exit 1
cat "$STATE/running" 2>/dev/null
exit 0
"""
FLOCK = """#!/bin/sh
printf "%s\\n" "$*" >> "$STATE/flock_calls"
[ ! -e "$STATE/locked" ]
"""
ROWS = (("campaign", 1, "cifar100", "resnet34", "3e-05", "42 1 2"),
        ("campaign", 2, "pets", "convnext_base.fb_in1k", "0.0003", "42 1 2"),
        ("campaign", 7, "dtd", "resnet34", "0.001", "42 1 2"),
        ("pilot", 5, "dermamnist_c", "resnet152", "3e-05", "42"),
        ("rerun", 2, "pets", "resnet152", "0.0001", "42"))


def setup(d: Path) -> dict:
    for rel in ("studentbert/code/scripts/c6x_finetune.py", "c6x_setup/c6x_splits.tsv",
                "studentbert/code/benchmark_final/c6_setup_splits.tsv"):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).touch()
    for sub in ("bin", "state"):
        (d / sub).mkdir()
    for cmd, text in (("squeue", SQUEUE), ("flock", FLOCK)):
        (d / "bin" / cmd).write_text(text)
        (d / "bin" / cmd).chmod(0o755)
    (d / "cases.tsv").write_text("".join("\t".join(map(str, r)) + "\n" for r in (cs.COLS, *ROWS)))
    keep = {k: v for k, v in os.environ.items() if k not in ("CODE", "PY", "RUNS")}
    return {**keep, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(d / "state"),
            "USER": "me", "BASE": str(d), "Q": str(d / "q")}


def generate(d: Path, env: dict, cases: str = "cases.tsv") -> tuple:
    out = subprocess.run(["bash", str(GEN), str(d / cases)], env=env, capture_output=True,
                         text=True)
    return out, {p.name: p.read_text() for p in (d / "q").glob("*.sbatch")}


def finish(d: Path, folder: str, r: tuple, seeds: str) -> None:
    for s in seeds.split():
        p = d / folder / r[2] / r[3] / f"lr{r[4]}_seed{s}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def name(r: tuple) -> str:
    return f"c6x_{r[0]}_{r[1]}_{r[2]}_{r[3]}_lr{r[4]}"


def test_one_job_per_row_with_the_right_data() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        out, jobs = generate(d, setup(d))
        assert out.returncode == 0, out.stderr
        assert set(jobs) == {f"{name(r)}.sbatch" for r in ROWS}, sorted(jobs)
        assert "jobs written: 5 (second attempts: 0), runs to do: 11," in out.stdout, out.stdout
        for r in ROWS:
            line = jobs[f"{name(r)}.sbatch"].splitlines()[-1]
            args = shlex.split(line.split(" PYTHONPATH=. ", 1)[1])
            assert args[1] == "scripts/c6x_finetune.py"
            flags = {k: v.split() for k, v in re.findall(r"--(\w+) ((?:(?!--)\S+ ?)+)",
                                                         " ".join(args[2:]))}
            new = r[2] in ("dermamnist_c", "aircraft", "dtd")
            assert flags["root"] == [str(d / ("c6x_data" if new else "c6_data"))], flags
            assert flags["splits"][0].endswith("c6x_splits.tsv" if new else "c6_setup_splits.tsv")
            assert flags["out"] == [str(d / ("c6x_runs_rerun" if r[0] == "rerun" else "c6x_runs"))]
            assert (flags["target"], flags["model"], flags["lrs"], flags["seeds"]) == (
                [r[2]], [r[3]], [r[4]], r[5].split()), flags


def test_done_running_and_queued_jobs_are_skipped() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        finish(d, "c6x_runs", ROWS[0], "42 1 2")
        finish(d, "c6x_runs", ROWS[1], "42")
        finish(d, "c6x_runs", ROWS[4], "42")
        (d / "state" / "running").write_text(f"{name(ROWS[2])}.sbatch\n")
        out, jobs = generate(d, env)
        assert set(jobs) == {f"{name(ROWS[i])}.sbatch" for i in (1, 3, 4)}, sorted(jobs)
        assert "runs to do: 4, already complete: 1, in squeue: 1," in out.stdout, out.stdout
        out, again = generate(d, env)
        assert again == jobs and "jobs written: 0 " in out.stdout, out.stdout
        assert "already queued: 3" in out.stdout


def test_nothing_is_written_while_the_drip_loop_holds_the_queue() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        (d / "state" / "locked").touch()
        out, jobs = generate(d, env)
        assert out.returncode == 1 and "owns" in out.stderr and not jobs, out
        assert (d / "state" / "flock_calls").read_text() == "-n 9\n"
        assert (d / "q" / ".drip.lock").exists(), "the lock file of tools/drip_submit.sh"
        (d / "state" / "locked").unlink()
        assert len(generate(d, env)[1]) == len(ROWS)


def test_a_campaign_job_waits_for_the_pilot_of_the_same_run() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        row = ("campaign", *ROWS[3][1:5], "42 1 2")
        (d / "one.tsv").write_text("".join("\t".join(map(str, r)) + "\n"
                                           for r in (cs.COLS, row)))
        (d / "state" / "running").write_text(f"{name(ROWS[3])}.sbatch\n")
        out, jobs = generate(d, env, "one.tsv")
        assert not jobs and "in squeue: 1," in out.stdout, out.stdout
        (d / "state" / "running").write_text("")
        (d / "q" / f"{name(ROWS[3])}.sbatch").touch()
        out, jobs = generate(d, env, "one.tsv")
        assert set(jobs) == {f"{name(ROWS[3])}.sbatch"} and "already queued: 1" in out.stdout
        (d / "q" / f"{name(ROWS[3])}.sbatch").unlink()
        assert set(generate(d, env, "one.tsv")[1]) == {f"{name(row)}.sbatch"}


def test_a_failed_job_is_tried_twice_only() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        generate(d, env)
        job = f"{name(ROWS[3])}.sbatch"

        def submit() -> None:
            (d / "q" / job).rename(d / "q" / "done" / job)

        submit()
        out, jobs = generate(d, env)
        assert job in jobs and "second attempts: 1" in out.stdout, out.stdout
        submit()
        out, jobs = generate(d, env)
        assert job not in jobs and f"FAILED TWICE, not resubmitted: {name(ROWS[3])}" in out.stdout
        finish(d, "c6x_runs", ROWS[3], "42")
        out, _ = generate(d, env)
        assert "FAILED TWICE" not in out.stdout and "already complete: 1" in out.stdout


def test_bad_inputs_stop() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        (d / "other.tsv").write_text("target\tmodel\n")
        assert "not a c6x_cases.py table" in generate(d, env, "other.tsv")[0].stdout
        assert "usage" in generate(d, env, "none.tsv")[0].stdout
        (d / "state" / "squeue_fail").touch()
        out, jobs = generate(d, env)
        assert out.returncode == 1 and "squeue failed" in out.stderr and not jobs
        (d / "state" / "squeue_fail").unlink()
        (d / "c6x_setup" / "c6x_splits.tsv").unlink()
        assert "MISSING" in generate(d, env)[0].stdout


def main() -> None:
    tests = [test_one_job_per_row_with_the_right_data,
             test_done_running_and_queued_jobs_are_skipped,
             test_nothing_is_written_while_the_drip_loop_holds_the_queue,
             test_a_campaign_job_waits_for_the_pilot_of_the_same_run,
             test_a_failed_job_is_tried_twice_only, test_bad_inputs_stop]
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
