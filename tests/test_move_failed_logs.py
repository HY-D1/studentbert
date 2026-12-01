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


def main() -> None:
    try:
        test_moves_only_finished_runs_without_a_test_auc()
        print("ok   test_moves_only_finished_runs_without_a_test_auc\n1 passed, 0 failed")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL test_moves_only_finished_runs_without_a_test_auc: {e!r}\n0 passed, 1 failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
