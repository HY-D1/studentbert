from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "run_finish_all.sh"
NAMES = ("gen_section5_rerun.sh", "gen_paperE_dropout_grid.sh", "gen_b9_nlp_lr_jobs.sh")
SBATCH = """#!/bin/bash
wrap=""; out=/dev/null; name=""
for a in "$@"; do
  case "$a" in --wrap=*) wrap="${a#--wrap=}" ;; --output=*) out="${a#--output=}" ;; --job-name=*) name="${a#--job-name=}" ;;
    *.sbatch) name=$(basename "$a"); file="$a" ;; esac
done
echo "$name" >> "$STATE/calls"
n=$(wc -l < "$STATE/calls" | tr -d ' ')
if [ -n "$wrap" ]; then bash -c "$wrap" > "${out//%j/$n}" 2>&1; else bash "$file"; fi
echo "Submitted batch job $n"
"""
PYTHON = """#!/bin/bash
script=$(basename "$1" .py)
stage=$(echo "$*" | sed -n 's/.*--stage \\([a-z]*\\).*/\\1/p')
case "$script$stage" in
  paperB_b9_nlp_lr_sweep)
    if [ -e "$STATE/bad_inputs" ]; then echo "ABORT: scores md5"; exit 1; fi
    if [ ! -e "$STATE/ran_b9_rest" ]; then echo "ABORT: 840 runs are missing, killed or interrupted"; exit 1; fi
    out=paperB_b9/nlp_lr_sweep.md ;;
  paperB_b9_pilot_gate) out=paperB_b9/pilot_gate.md ;;
  paperE_cross_taskcheck) out=paperE_cross_task/reuse_check.md ;;
  paperE_cross_taskall) [ -e "$STATE/ran_dropgrid_grid" ] || { echo "ABORT: 0 logs"; exit 1; }
    out=paperE_cross_task/paperE_cross_task.md ;;
  section5_rerunall) out=section5_rerun/section5_rerun.md ;;
esac
mkdir -p "$(dirname "benchmark_final/$out")"
if [ -e "$STATE/fail_$stage" ]; then echo "- FAIL" > "benchmark_final/$out"; exit 1; fi
echo "- pass" > "benchmark_final/$out"
"""
GENERATOR = """#!/bin/bash
echo "@KEY@ $1" >> "$STATE/generated"
[ -e "$STATE/squeue_blip" ] && { rm "$STATE/squeue_blip"; echo "ABORT: squeue failed, so"; exit 1; }
if [ "$1" = "@SECOND@" ] && [ -n "@GATE@" ]; then
  grep -q pass "$CODE/benchmark_final/@GATE@" 2>/dev/null || { echo "ABORT: no passing gate"; exit 1; }
fi
mkdir -p "$Q/done"
J="@PREFIX@_$1.sbatch"
if [ -e "$STATE/ran_@KEY@_$1" ]; then echo "$1: wrote 0"; exit 0; fi
if [ -e "$Q/done/$J" ]; then
  echo "submitted before with runs not finished (remove from done/ to resubmit): $J"; exit 0
fi
echo "if [ -e $STATE/kill_@KEY@_$1 ]; then rm $STATE/kill_@KEY@_$1; else touch $STATE/ran_@KEY@_$1; fi" > "$Q/$J"
echo "$1: wrote 1"
"""
STUBS = {"sbatch": SBATCH, "fakepy": PYTHON, "squeue": "#!/bin/sh\nexit 0\n", "sacct": "#!/bin/sh\nexit 0\n",
         "flock": "#!/bin/sh\nexit 0\n", "git": "#!/bin/sh\necho abc1234\n", "md5sum": '#!/bin/sh\necho "feed  $1"\n'}


def setup(d: Path) -> dict:
    code, state = d / "code", d / "state"
    for sub in (code / "slurm" / "generators", code / "tools", d / "bin", state, d / "task4"):
        sub.mkdir(parents=True)
    (code / "tools" / "drip_multi.sh").write_text((REPO / "tools" / "drip_multi.sh").read_text())
    for name, key, prefix, second, gate in (
            (NAMES[0], "section5", "s5r", "rest", ""),
            (NAMES[1], "dropgrid", "det", "grid", "paperE_cross_task/reuse_check.md"),
            (NAMES[2], "b9", "b9", "rest", "paperB_b9/pilot_gate.md")):
        text = GENERATOR.replace("@KEY@", key).replace("@PREFIX@", prefix).replace("@SECOND@", second)
        (code / "slurm" / "generators" / name).write_text(text.replace("@GATE@", gate))
    for name, body in STUBS.items():
        (d / "bin" / name).write_text(body)
        (d / "bin" / name).chmod(0o755)
    return {**os.environ, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(state), "USER": "me",
            "CODE": str(code), "T4": str(d / "task4"), "SBPY": str(d / "bin" / "fakepy"), "QROOT": str(d / "me"),
            "SLEEP": "0", "DRIP_LOCK": str(d / ".lock")}


def run(env: dict, mode: str = "run") -> str:
    r = subprocess.run(["bash", str(SCRIPT), mode], env=env, capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r
    return r.stdout


def lines(env: dict, name: str) -> list[str]:
    return (Path(env["STATE"]) / name).read_text().splitlines()


def test_all_items_run_in_order_and_a_killed_job_is_resubmitted() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        (Path(td) / "state" / "kill_section5_rest").touch()
        (Path(td) / "state" / "squeue_blip").touch()
        out = run(env)
        calls = lines(env, "calls")
        assert calls[0] == "fin_b9_inputs.sbatch"
        assert set(calls[1:3]) == {"det_check.sbatch", "b9_pilot.sbatch"}
        assert calls[3:5] == ["fin_reuse_check.sbatch", "fin_pilot_gate.sbatch"]
        assert sorted(calls[5:9]) == ["b9_rest.sbatch", "det_grid.sbatch", "s5r_rest.sbatch", "s5r_rest.sbatch"]
        assert calls[9:] == ["fin_section5.sbatch", "fin_paperE.sbatch", "fin_b9.sbatch"], calls
        assert "resubmitting s5r_rest.sbatch" in out and "ALL STEPS ENDED" in out
        assert out.count("written: feed") == 5 and "NOT WRITTEN" not in out and "LEFT OUT" not in out, out
        again = run(env)
        assert lines(env, "calls") == calls and again.count("written before") == 5


def test_a_failed_gate_stops_only_its_item() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        (Path(td) / "state" / "fail_check").touch()
        out = run(env)
        calls = lines(env, "calls")
        assert "det_grid.sbatch" not in calls and {"s5r_rest.sbatch", "b9_rest.sbatch"} <= set(calls)
        assert "LEFT OUT: dropgrid grid" in out and "NOT WRITTEN: paperE" in out and "ALL STEPS ENDED" in out


def test_b9_is_left_out_when_its_inputs_do_not_pass() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        (Path(td) / "state" / "bad_inputs").touch()
        out = run(env)
        assert "LEFT OUT: B9" in out and not [x for x in lines(env, "generated") if x.startswith("b9")]
        assert {"s5r_rest.sbatch", "det_grid.sbatch"} <= set(lines(env, "calls"))


def test_a_job_that_never_finishes_ends_after_the_last_pass() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td)) | {"PASSES": "3"}
        gen = Path(env["CODE"]) / "slurm" / "generators" / NAMES[0]
        gen.write_text(gen.read_text().replace("rm $STATE/kill_section5_$1", "true").replace(
            "[ -e $STATE/kill_section5_$1 ]", "true"))
        out = run(env)
        assert lines(env, "calls").count("s5r_rest.sbatch") == 3 and "stopped after 3 passes" in out


def test_queue_folders_are_private_and_a_foreign_one_stops_the_run() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        run(env)
        assert {(Path(td) / f"me_queue_{q}").stat().st_mode & 0o777 for q in ("section5", "dropgrid", "b9")} == {0o700}
    for foreign in ("link", "file"):
        with tempfile.TemporaryDirectory() as td:
            env = setup(Path(td))
            if foreign == "link":
                (Path(td) / "other").mkdir()
                (Path(td) / "me_queue_b9").symlink_to(Path(td) / "other")
            else:
                (Path(td) / "bin" / "id").write_text('#!/bin/sh\n[ "$1" = -u ] && echo 1 || echo me\n')
                (Path(td) / "bin" / "id").chmod(0o755)
            r = subprocess.run(["bash", str(SCRIPT), "run"], env=env, capture_output=True, text=True, timeout=100)
            assert r.returncode == 1 and "belongs to another user" in r.stdout, r
            assert not (Path(td) / "state" / "calls").exists()


def test_status_counts() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        code, t4 = Path(env["CODE"]), Path(env["T4"])
        for sub in (code / "section5_logs", t4 / "b9_lr5e-5" / "rte", t4 / "b9_lr5e-5" / "logs"):
            sub.mkdir(parents=True)
        for i, end in enumerate((0, 1, 127, 137, 254)):
            (code / "section5_logs" / f"s5r_a_seed{i}_1.log").write_text(f"x\nrun_exit={end}\n")
        (t4 / "b9_lr5e-5" / "rte" / "a.json").write_text('{\n  "deterministic": true\n}')
        (t4 / "b9_lr5e-5" / "logs" / "j.log").write_text("b9_exit=1 run=b\n")
        out = run(env, "status")
        assert "section 5: 3 of 218 runs ended, 2 of them on a script error" in out
        assert "Paper E  : 0 of 106" in out and "B9       : 1 of 840 runs complete, 1 job logs" in out
        assert out.count("NOT WRITTEN") == 5


def test_the_generators_match_the_runner() -> None:
    text = SCRIPT.read_text()
    for name in NAMES:
        gen = (REPO / "slurm" / "generators" / name).read_text()
        assert 'echo "submitted before with runs not finished (remove from done/ to resubmit):$cut"' in gen, name
        for stage in re.findall(rf"{name} (\w+)", text):
            assert re.search(rf"^  {stage}\)", gen, re.M), (name, stage)
        assert re.search(r'Q="\$\{Q:-/tmp/\$\{ME\}_queue_(section5|dropgrid|b9)\}"', gen), name


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
