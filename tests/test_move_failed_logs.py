from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "move_failed_logs.sh"


def test_moves_only_finished_runs_without_a_test_auc() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        (t / "bin").mkdir()
        (t / "bin" / "squeue").write_text("#!/bin/sh\n[ -e fail ] && exit 1\necho 103\n")
        (t / "bin" / "squeue").chmod(0o755)
        logs = {"run_a_101.log": "run=x\ntest AUC       : 0.70\n", "run_b_102.log": "run=y\n",
                "run_c_103.log": "run=z\n"}
        for name, text in logs.items():
            (t / name).write_text(text)
        env = {**os.environ, "PATH": f"{t / 'bin'}:{os.environ['PATH']}", "USER": "me"}
        r = subprocess.run(["bash", str(TOOL), *logs], cwd=t, env=env, capture_output=True,
                           text=True, timeout=10)
        assert r.returncode == 0 and "moved 1 log(s)" in r.stdout, r.stdout
        assert (t / "failed_logs" / "run_b_102.log").exists(), "finished without a test AUC"
        assert (t / "run_a_101.log").exists() and (t / "run_c_103.log").exists()
        (t / "fail").touch()
        r = subprocess.run(["bash", str(TOOL), "run_c_103.log"], cwd=t, env=env,
                           capture_output=True, text=True, timeout=10)
        assert r.returncode == 1 and (t / "run_c_103.log").exists(), "squeue failure moves nothing"


def test_keeps_finished_pretrain_and_probe_logs() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        (t / "bin").mkdir()
        (t / "bin" / "squeue").write_text("#!/bin/sh\nexit 0\n")
        (t / "bin" / "squeue").chmod(0o755)
        logs = {"pt_201.log": "epoch   1  mlm_loss=2.1\nbest mlm_loss : 2.1000\n",
                "probe_202.log": "test probe acc: 0.8100\n", "pt_203.log": "epoch   1\n"}
        for name, text in logs.items():
            (t / name).write_text(text)
        env = {**os.environ, "PATH": f"{t / 'bin'}:{os.environ['PATH']}", "USER": "me"}
        r = subprocess.run(["bash", str(TOOL), *logs], cwd=t, env=env, capture_output=True,
                           text=True, timeout=10)
        assert r.returncode == 0 and "moved 1 log(s)" in r.stdout, r.stdout
        assert (t / "pt_201.log").exists() and (t / "probe_202.log").exists()
        assert (t / "failed_logs" / "pt_203.log").exists(), "unfinished pretrain log"


def test_keeps_finished_c6_logs_and_moves_failed_ones() -> None:
    ok = ("{} vit_s lr 0.001 seed {}: val 81.20, test 80.10, loss 0.1234, nonfinite 0, 95 s, "
          "peak 3.1 GB\n")
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        (t / "bin").mkdir()
        (t / "bin" / "squeue").write_text("#!/bin/sh\nexit 0\n")
        (t / "bin" / "squeue").chmod(0o755)
        logs = {"c6gold_a_301.log": ok.format("cub", 1) + ok.format("cub", 2) + "\n",
                "c6gold_b_302.log": ok.format("cub", 1) + "cub vit_s lr 0.001 seed 2: FAILED, see "
                "runs/cub/vit_s/lr0.001_seed2.error.txt\nABORT: 1 runs failed\n",
                "c6gold_c_303.log": ok.format("cub", 1) + "slurmstepd: error: *** JOB 303 ON d1007 "
                "CANCELLED AT 2026-12-17T10:00:00 DUE TO TIME LIMIT ***\n"}
        for name, text in logs.items():
            (t / name).write_text(text)
        env = {**os.environ, "PATH": f"{t / 'bin'}:{os.environ['PATH']}", "USER": "me"}
        r = subprocess.run(["bash", str(TOOL), *logs], cwd=t, env=env, capture_output=True,
                           text=True, timeout=10)
        assert r.returncode == 0 and "moved 2 log(s)" in r.stdout, r.stdout
        assert (t / "c6gold_a_301.log").exists(), "finished C6 log"
        assert (t / "failed_logs" / "c6gold_b_302.log").exists(), "C6 log with a failed run"
        assert (t / "failed_logs" / "c6gold_c_303.log").exists(), "C6 log cut by the time limit"


def main() -> None:
    tests = [test_moves_only_finished_runs_without_a_test_auc,
             test_keeps_finished_pretrain_and_probe_logs,
             test_keeps_finished_c6_logs_and_moves_failed_ones]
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
