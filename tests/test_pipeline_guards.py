from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def run(args: list[str], cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=30)


def test_reversal_pipeline_guards() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        env = {**os.environ, "CODE": str(t), "PY": "false"}
        env.pop("OVERWRITE", None)
        script = str(TOOLS / "reversal_pipeline.sh")
        r = run(["bash", script], t, env)
        out = r.stdout + r.stderr
        assert r.returncode == 1 and "ABORT:" in out and "0 of 7 layer files" in out, out
        (t / "benchmark_final").mkdir()
        (t / "benchmark_final" / "early_ft_epochs.tsv").write_text("x\n")
        (t / "benchmark_final" / "reversal_model_report.md").write_text("x\n")
        r = run(["bash", script], t, env)
        out = r.stdout + r.stderr
        assert r.returncode == 1 and "ABORT:" in out, out
        assert "benchmark_final/early_ft_epochs.tsv" in out, out
        assert "benchmark_final/reversal_model_report.md" in out, out
        assert "layer files" not in out, "the output guard runs first"
        r = run(["bash", script], t, {**env, "OVERWRITE": "1"})
        out = r.stdout + r.stderr
        assert "will overwrite benchmark_final/early_ft_epochs.tsv" in out, out
        assert "will overwrite benchmark_final/reversal_model_report.md" in out, out
        assert r.returncode == 1 and "0 of 7 layer files" in out, out


def test_tg1_final_build_aborts_with_its_message() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        (t / "bin").mkdir()
        for tool in ("sacct", "sinfo", "srun"):
            (t / "bin" / tool).write_text("#!/bin/sh\nexit 0\n")
            (t / "bin" / tool).chmod(0o755)
        src = (TOOLS / "tg1_final_build.sh").read_text()
        cd = "cd /projects/algl/dai.hany/studentbert/code\n"
        assert src.count(cd) == 1, "the copied script must point at the temp dir"
        (t / "build.sh").write_text(src.replace(cd, f"cd {t}\n"))
        env = {**os.environ, "PATH": f"{t / 'bin'}:{os.environ['PATH']}", "USER": "me"}
        env.pop("OVERWRITE", None)
        r = run(["bash", str(t / "build.sh")], t, env)
        out = r.stdout + r.stderr
        assert r.returncode == 1 and "ABORT: no Task 2 score files" in out, out
        (t / "benchmark_final").mkdir()
        (t / "benchmark_final" / "executions.tsv").write_text("x\n")
        r = run(["bash", str(t / "build.sh")], t, env)
        out = r.stdout + r.stderr
        assert r.returncode == 1 and "ABORT: benchmark_final/executions.tsv exists" in out, out


def main() -> None:
    tests = [test_reversal_pipeline_guards, test_tg1_final_build_aborts_with_its_message]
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
