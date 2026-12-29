from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tests.test_run_c6x import STUBS, lines

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "tools" / "run_c6x_seeds.sh"
TARGETS = ("cifar100", "pets", "eurosat", "bloodmnist", "dermamnist_c", "aircraft", "dtd")
LEFT = (("pets", "m0"), ("dtd", "m1"), ("dtd", "m2"))
REPORTS = ("vision_extension", "4ab_vision", "5e_resample", "3_adaptation", "3c_final_gold")
PYTHON = """#!@EXE@
import os
import sys
from pathlib import Path

state, a = Path(os.environ["STATE"]), sys.argv[1:]
with (state / "commands").open("a") as fh:
    fh.write(" ".join(a) + "\\n")


def value(flag):
    return a[a.index(flag) + 1]


name = a[1] if a[1] != "train" else f"{value('--target')}_{value('--model')}"
bad = state / f"fail_{name}"
left = int(bad.read_text()) if bad.exists() else 0
if left:
    bad.write_text(str(left - 1))
    sys.exit(1)
if a[1] == "cases":
    Path(value("--out")).write_text((state / "table").read_text())
elif a[1] == "train":
    d = Path(value("--out"), value("--target"), value("--model"))
    d.mkdir(parents=True, exist_ok=True)
    for s in "34":
        (d / f"lr{value('--lrs')}_seed{s}.json").touch()
else:
    Path(value("--out") + ".md").write_text(a[1])
"""


def setup(d: Path) -> dict:
    code, state = d / "studentbert/code", d / "state"
    for sub in (code / "slurm/generators", code / "tools", code / "scripts", d / "bin", state / "q",
                d / "c6x_setup", d / "c6x_cases", code / "benchmark_final/paperB_additional",
                code / "benchmark_final/paperB_seed_noise"):
        sub.mkdir(parents=True)
    for rel in ("slurm/generators/gen_c6x.sh", "slurm/generators/gen_c6x_seeds.sh",
                "tools/drip_submit.sh"):
        (code / rel).write_text((REPO / rel).read_text())
    for p in (d / "c6x_setup/c6x_splits.tsv", code / "scripts/c6x_finetune.py",
              code / "scripts/c6x_seeds.py", code / "benchmark_final/c6_setup_splits.tsv"):
        p.write_text("x\n")
    (d / "c6x_cases/run_c6x.log").write_text("ALL STEPS ENDED\nLOOP ENDED\n")
    for r in REPORTS:
        (code / f"benchmark_final/paperB_additional/{r}.md").write_text("x\n")
    rows = ["kind\torder\ttarget\tmodel\tlr\tseeds"]
    for i, t in enumerate(TARGETS, 1):
        for m in (f"m{j}" for j in range(23)):
            rows.append(f"seeds\t{i}\t{t}\t{m}\t0.0001\t3 4")
            if (t, m) not in LEFT:
                (d / "c6x_seed_runs" / t / m).mkdir(parents=True)
                for s in (3, 4):
                    (d / "c6x_seed_runs" / t / m / f"lr0.0001_seed{s}.json").touch()
    (state / "table").write_text("\n".join(rows) + "\n")
    squeue = '#!/bin/sh\necho "$SQUEUE_STATES" >> "$STATE/states"\ncat "$STATE"/q/* 2>/dev/null\nexit 0\n'
    host = '#!/bin/sh\necho "${NODE:-node1}"\n'
    for name, body in {**STUBS, "squeue": squeue, "hostname": host, "fakepy": PYTHON.replace("@EXE@", sys.executable)}.items():
        (d / "bin" / name).write_text(body)
        (d / "bin" / name).chmod(0o755)
    keep = {k: v for k, v in os.environ.items() if k not in ("CODE", "RUNS", "CAP", "DRYRUN")}
    return {**keep, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(state), "USER": "me",
            "BASE": str(d), "PY": str(d / "bin/fakepy"), "Q": str(d / "q"), "SLEEP": "0",
            "CASES_MD5": hashlib.md5((state / "table").read_bytes()).hexdigest()}


def run(env: dict, rc: int = 0, mode: str = "run") -> str:
    r = subprocess.run(["bash", str(RUNNER), mode], env=env, capture_output=True, text=True, timeout=300,
                       start_new_session=True)
    assert r.returncode == rc, (r.returncode, r.stdout[-1500:], r.stderr[-1500:])
    return r.stdout


def calls(env: dict) -> list[str]:
    return [x.removesuffix(".sbatch") for x in lines(env, "calls")]


def job(t: str, m: str) -> str:
    return f"c6x_seeds_{TARGETS.index(t) + 1}_{t}_{m}_lr0.0001"


def test_simulation_then_runs_then_the_analysis_once() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        out = run(env)
        assert out.rstrip().endswith("EXPERIMENT 6 ENDED"), out
        want = ["c6xs_simulate", "c6xs_cases", *(job(*k) for k in LEFT), "c6xs_analyze"]
        assert calls(env) == want, calls(env)
        assert "dtd: 46 of 46 runs finished" in out
        assert set(lines(env, "states")) == {"PENDING,RUNNING,CONFIGURING,SUSPENDED"}
        assert run(env).rstrip().endswith("EXPERIMENT 6 ENDED") and calls(env) == want, "a rerun sends nothing"


def test_a_run_gets_two_tries_and_then_the_outcomes_wait() -> None:
    for fails, rc in ((1, 0), (2, 1)):
        with tempfile.TemporaryDirectory() as td:
            env = setup(Path(td))
            (Path(td) / "state/fail_dtd_m1").write_text(str(fails))
            out = run(env, rc)
            assert calls(env).count(job("dtd", "m1")) == 2 and calls(env).count(job("dtd", "m2")) == 1
            assert ("c6xs_analyze" in calls(env)) == (rc == 0)
            assert (f"FAILED TWICE, not resubmitted: {job('dtd', 'm1')}" in out) == (rc == 1)
            assert ("wait for an amendment" in out) == (rc == 1) == ("dtd: 44 of 46" in out), out
            if rc:
                run(env, 1)
                assert calls(env).count(job("dtd", "m1")) == 2, "a rerun gives no third try"


def test_a_lost_step_is_sent_again_once() -> None:
    for name, fails, rc in (("simulate", 1, 0), ("cases", 1, 0), ("analyze", 2, 1), ("simulate", 2, 1)):
        with tempfile.TemporaryDirectory() as td:
            env = setup(Path(td))
            (Path(td) / f"state/fail_{name}").write_text(str(fails))
            out = run(env, rc)
            assert calls(env).count(f"c6xs_{name}") == 2, (name, calls(env))
            assert (f"ABORT: {name}" in out or f"{name} left no" in out) == (rc == 1), out
            if (name, fails) == ("simulate", 2):
                assert set(calls(env)) == {"c6xs_simulate"}, "no run before the simulation is saved"


def stopped(what: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        if what == "loop":
            (d / "c6x_cases/run_c6x.log").write_text("ALL STEPS ENDED\n")
        elif what == "lock":
            (d / "state/locked").touch()
        elif what == "table":
            env["CASES_MD5"] = "0"
        else:
            (d / f"studentbert/code/benchmark_final/paperB_additional/{what}.md").unlink()
        assert "ABORT" in run(env, 1), what
        assert not any("seeds" in x for x in calls(env)) and (what == "table" or not calls(env)), what


def test_nothing_starts_before_experiments_1_to_5_are_finished() -> None:
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(stopped, ("loop", "lock", "table", *REPORTS)))


def test_jobs_in_the_queue_are_waited_for() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = {**setup(Path(td)), "BACKGROUND": "1", "SLEEP": "0.2"}
        out, events = run(env), lines(env, "events")
        assert out.rstrip().endswith("EXPERIMENT 6 ENDED") and not lines(env, "twice"), out
        ends = [events.index(f"end {job(*k)}.sbatch") for k in LEFT]
        assert max(ends) < events.index("start c6xs_analyze.sbatch"), events
        assert events.index("end c6xs_simulate.sbatch") < events.index("start c6xs_cases.sbatch")


def test_a_killed_runner_continues_without_sending_a_job_twice() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = {**setup(Path(td)), "BACKGROUND": "1", "SLEEP": "0.2"}
        kills = (1, 2, 4, 6)
        (Path(td) / "state/kill_at").write_text("".join(f"{k}\n" for k in kills))
        for _ in kills:
            run(env, -9)
        out = run(env)
        assert out.rstrip().endswith("EXPERIMENT 6 ENDED"), out
        assert len(calls(env)) == len(set(calls(env))) == 6, calls(env)


def test_a_rerun_on_another_node_or_without_its_queue_stops() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        (d / "state/fail_dtd_m1").write_text("9")
        run(env, 1)
        sent = calls(env)
        assert "was started on node1" in run({**env, "NODE": "node2"}, 1)
        assert "used tries are unknown" in run({**env, "Q": str(d / "q2")}, 1)
        assert calls(env) == sent and sent.count(job("dtd", "m1")) == 2


def test_status_reads_only() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        out = run(env, mode="status")
        assert "dtd: 42 of 46 runs finished" in out and "pets: 44 of 46" in out, out
        assert not calls(env) and not (Path(td) / "c6x_seeds").exists()
        run(env, 2, "other")


def test_every_command_uses_options_its_script_knows() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        run(env)
        seen = set()
        for c in lines(env, "commands"):
            script, step, *rest = c.split()
            text = (REPO / script).read_text()
            known = set(re.findall(r'"(--[a-z0-9-]+)"', text))
            flags = {x for x in rest if x.startswith("--")}
            assert flags <= known and f'"{step}"' in text, (script, flags - known)
            seen.add(step)
            if step == "analyze":
                needed = set(re.findall(r'v\.add_argument\("(--[a-z0-9-]+)", required=True', text))
                assert len(needed) == 7 and needed | {"--out"} == flags, needed ^ flags
        assert seen == {"simulate", "cases", "train", "analyze"}


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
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
