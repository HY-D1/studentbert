from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMIT = ROOT / "tools" / "drip_submit.sh"
MULTI = ROOT / "tools" / "drip_multi.sh"

SBATCH = """#!/bin/sh
b=$(basename "$1")
echo "$b" >> "$STATE/calls"
submitted() { echo "$b $(date +%Y-%m-%dT%H:%M:%S)" >> "$STATE/submits"; }
if [ -e "$STATE/fail_after_submit_$b" ]; then
  rm -f "$STATE/fail_after_submit_$b"
  echo "$b" >> "$STATE/jobs"
  submitted
  echo "sbatch: error: Unexpected message received" >&2
  exit 1
fi
if [ -e "$STATE/fail_once_$b" ]; then
  rm -f "$STATE/fail_once_$b"
  echo "sbatch: error: rejected" >&2
  exit 1
fi
echo "$b" >> "$STATE/jobs"
submitted
echo "Submitted batch job 1"
"""
SQUEUE = """#!/bin/sh
[ -e "$STATE/squeue_fail" ] && exit 1
cat "$STATE/jobs" 2>/dev/null
exit 0
"""
SACCT = """#!/bin/sh
name=""
for a in "$@"; do case "$a" in --name=*) name="${a#--name=}" ;; esac; done
awk -v n="$name" '$1 == n {print $2}' "$STATE/submits" 2>/dev/null
exit 0
"""
FLOCK = "#!/bin/sh\nexit 0\n"


def setup(t: Path, jobs: list[str]) -> tuple[Path, Path, dict]:
    bin_, state, q = t / "bin", t / "state", t / "queue_x"
    for d in (bin_, state, q / "done"):
        d.mkdir(parents=True)
    for name, body in (("sbatch", SBATCH), ("squeue", SQUEUE), ("sacct", SACCT),
                       ("flock", FLOCK)):
        (bin_ / name).write_text(body)
        (bin_ / name).chmod(0o755)
    for j in jobs:
        (q / j).write_text("#!/bin/bash\n")
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "STATE": str(state),
           "SLEEP": "0", "CAP": "7", "USER": "me", "DRIP_LOCK": str(t / ".lock")}
    return q, state, env


def run(script: Path, args: list[str], env: dict, cwd: Path, timeout: float) -> str | None:
    try:
        r = subprocess.run(["bash", str(script), *args], env=env, cwd=cwd, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    return r.stdout


def ago(seconds: int) -> str:
    return (datetime.now() - timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S")


def calls(state: Path) -> list[str]:
    p = state / "calls"
    return p.read_text().split() if p.exists() else []


def test_submit_once_when_sbatch_errors_after_submitting() -> None:
    with tempfile.TemporaryDirectory() as d:
        q, state, env = setup(Path(d), ["a.sbatch", "b.sbatch"])
        (state / "fail_after_submit_a.sbatch").touch()
        out = run(SUBMIT, [str(q)], env, Path(d), 30)
        assert out is not None and "was submitted" in out
        assert sorted(calls(state)) == ["a.sbatch", "b.sbatch"]
        assert sorted(p.name for p in (q / "done").iterdir()) == ["a.sbatch", "b.sbatch"]


def test_submit_real_failure_returns_to_queue_and_retries() -> None:
    with tempfile.TemporaryDirectory() as d:
        q, state, env = setup(Path(d), ["a.sbatch"])
        (state / "fail_once_a.sbatch").touch()
        out = run(SUBMIT, [str(q)], env, Path(d), 30)
        assert out is not None and "SUBMIT FAILED for a.sbatch" in out
        assert calls(state) == ["a.sbatch", "a.sbatch"]
        assert (state / "jobs").read_text().split() == ["a.sbatch"]


def test_submit_waits_while_squeue_fails() -> None:
    with tempfile.TemporaryDirectory() as d:
        q, state, env = setup(Path(d), ["a.sbatch"])
        (state / "squeue_fail").touch()
        assert run(SUBMIT, [str(q)], env, Path(d), 2) is None, "keeps waiting"
        assert calls(state) == [] and (q / "a.sbatch").exists()


def test_submit_drops_a_copy_already_in_done() -> None:
    with tempfile.TemporaryDirectory() as d:
        q, state, env = setup(Path(d), ["a.sbatch"])
        (q / "done" / "a.sbatch").write_text("#!/bin/bash\n")
        out = run(SUBMIT, [str(q)], env, Path(d), 10)
        assert out is not None and "already in done/" in out
        assert calls(state) == [] and not (q / "a.sbatch").exists()


def test_multi_done_cmd_waits_for_squeue() -> None:
    with tempfile.TemporaryDirectory() as d:
        q, state, env = setup(Path(d), [])
        env = {**env, "ONCE": "1", "DONE_CMD": f"touch {state}/built"}
        (state / "squeue_fail").touch()
        out = run(MULTI, [str(q)], env, Path(d), 10)
        assert out is not None and "squeue failed" in out and not (state / "built").exists()
        (state / "squeue_fail").unlink()
        run(MULTI, [str(q)], env, Path(d), 10)
        assert (state / "built").exists(), "no jobs left and squeue answers"


def test_multi_lock_defaults_to_local_tmp() -> None:
    with tempfile.TemporaryDirectory() as d:
        q, state, env = setup(Path(d), [])
        user = f"driptest{os.getpid()}"
        env = {k: v for k, v in env.items() if k != "DRIP_LOCK"}
        env.update({"ONCE": "1", "USER": user})
        lock = Path(f"/tmp/{user}_drip_multi.lock")
        try:
            out = run(MULTI, [str(q)], env, Path(d), 10)
            assert out is not None and lock.exists(), out
            assert not (Path(d) / ".drip_multi.lock").exists()
        finally:
            lock.unlink(missing_ok=True)


def test_multi_submit_once_when_sbatch_errors_after_submitting() -> None:
    with tempfile.TemporaryDirectory() as d:
        q, state, env = setup(Path(d), ["a.sbatch", "b.sbatch"])
        (state / "fail_after_submit_a.sbatch").touch()
        out = run(MULTI, [str(q)], env, Path(d), 30)
        assert out is not None and "all queues drained" in out
        assert sorted(calls(state)) == ["a.sbatch", "b.sbatch"]


def test_submit_ignores_an_earlier_job_of_the_same_name() -> None:
    for script in (SUBMIT, MULTI):
        with tempfile.TemporaryDirectory() as d:
            q, state, env = setup(Path(d), ["a.sbatch"])
            (state / "submits").write_text(f"a.sbatch {ago(300)}\n")
            (state / "fail_once_a.sbatch").touch()
            out = run(script, [str(q)], env, Path(d), 30)
            assert out is not None and "SUBMIT FAILED for" in out, (script.name, out)
            assert calls(state) == ["a.sbatch", "a.sbatch"], (script.name, calls(state))



def test_submit_finds_a_job_the_server_clock_dates_before_t0() -> None:
    with tempfile.TemporaryDirectory() as d:
        q, state, env = setup(Path(d), ["a.sbatch"])
        (state / "submits").write_text(f"a.sbatch {ago(60)}\n")
        (state / "fail_once_a.sbatch").touch()
        out = run(SUBMIT, [str(q)], env, Path(d), 30)
        assert out is not None and "was submitted" in out, out
        assert calls(state) == ["a.sbatch"] and (q / "done" / "a.sbatch").exists()

def test_refuses_a_queue_others_can_write_or_a_linked_queue() -> None:
    for script in (SUBMIT, MULTI):
        with tempfile.TemporaryDirectory() as d:
            q, state, env = setup(Path(d), ["a.sbatch"])
            q.chmod(0o777)
            run(script, [str(q)], env, Path(d), 10)
            assert calls(state) == [] and (q / "a.sbatch").exists(), script.name
        with tempfile.TemporaryDirectory() as d:
            q, state, env = setup(Path(d), ["a.sbatch"])
            link = Path(d) / "queue_link"
            link.symlink_to(q)
            for arg in (str(link), f"{link}/"):
                run(script, [arg], env, Path(d), 10)
                assert calls(state) == [] and (q / "a.sbatch").exists(), (script.name, arg)


def main() -> None:
    tests = [test_submit_once_when_sbatch_errors_after_submitting,
             test_submit_real_failure_returns_to_queue_and_retries,
             test_submit_waits_while_squeue_fails, test_submit_drops_a_copy_already_in_done,
             test_multi_done_cmd_waits_for_squeue, test_multi_lock_defaults_to_local_tmp,
             test_multi_submit_once_when_sbatch_errors_after_submitting,
             test_submit_ignores_an_earlier_job_of_the_same_name,
             test_submit_finds_a_job_the_server_clock_dates_before_t0,
             test_refuses_a_queue_others_can_write_or_a_linked_queue]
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
