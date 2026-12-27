from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "tools" / "run_c6x.sh"
OLD = ("cifar100", "pets", "eurosat", "bloodmnist")
NEW = ("dermamnist_c", "aircraft", "dtd")
SBATCH = """#!/bin/bash
wrap=""; out=/dev/null; name=""; file=""
for a in "$@"; do
  case "$a" in --wrap=*) wrap="${a#--wrap=}" ;; --output=*) out="${a#--output=}" ;;
    --job-name=*) name="${a#--job-name=}" ;; *.sbatch) name=$(basename "$a"); file="$a" ;; esac
done
echo "$name" >> "$STATE/calls"
n=$(wc -l < "$STATE/calls" | tr -d ' ')
export SLURM_JOB_ID=$n
work() {
  echo "start $name" >> "$STATE/events"
  if [ -n "$wrap" ]; then bash -c "$wrap" > "${out//%j/$n}" 2>&1; else bash "$file" > /dev/null 2>&1; fi
  echo "end $name" >> "$STATE/events"
}
if [ -z "${BACKGROUND:-}" ]; then
  work
else
  mkdir -p "$STATE/q"
  grep -qxF "$name" "$STATE"/q/* 2>/dev/null && echo "$name" >> "$STATE/twice"
  echo "$name" > "$STATE/q/$n"
  case "$*$name" in *--gres=gpu*|*resnet34*) ls "$STATE/q" | wc -l >> "$STATE/depth" ;; esac
  set -m
  (sleep 1; work; rm "$STATE/q/$n") > /dev/null 2>&1 &
  grep -qx "$n" "$STATE/kill_at" 2>/dev/null && kill -9 0
  grep -qx "$n" "$STATE/error_at" 2>/dev/null && exit 1
fi
echo "Submitted batch job $n"
"""
PYTHON = """#!@EXE@
import os
import sys
from pathlib import Path

state, a = Path(os.environ["STATE"]), sys.argv[1:]
script = Path(a[0]).stem
step = a[1] if not a[1].startswith("--") else ""
with (state / "commands").open("a") as fh:
    fh.write(" ".join(a) + "\\n")


def values(flag):
    i = a.index(flag) + 1
    j = next((k for k in range(i, len(a)) if a[k].startswith("--")), len(a))
    return a[i:j]


def record(root, target, lr, seed):
    return Path(root) / target / "resnet34" / f"lr{lr}_seed{seed}.json"


def fails(name):
    bad = state / f"fail_{name}"
    left = int(bad.read_text()) if bad.exists() else 0
    if left:
        bad.write_text(str(left - 1))
    return left > 0


if script + step == "c6x_frozenscore":
    out = Path(values("--out")[0])
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"c6x_frozen_{values('--zoo')[0]}.tsv").open("x") as fh:
        fh.write("scores")
elif script == "paperB_c6_tie_correction":
    Path(values("--out")[0]).mkdir()
if script != "c6x_finetune" and fails(script + step):
    sys.exit(1)
if script == "c6x_cases":
    kind, runs, rows = values("--kind")[0], values("--runs")[0], []
    order = "cifar100 pets eurosat bloodmnist dermamnist_c aircraft dtd".split()
    for t in values("--targets"):
        seeds = "42" if kind == "pilot" else "42 1 2"
        grid = ["0.0001", "0.001"] if t in order[4:] else []
        steps = [grid, ["0.003"], ["0.01"]] if kind == "campaign" else [grid]
        for lrs in steps:
            todo = [lr for lr in lrs
                    if not all(record(runs, t, lr, s).exists() for s in seeds.split())]
            if kind == "pilot":
                todo = lrs
            rows += [f"{kind}\\t{order.index(t) + 1}\\t{t}\\tresnet34\\t{lr}\\t{seeds}" for lr in todo]
            if todo:
                break
    Path(values("--out")[0]).write_text(
        "\\n".join(["kind\\torder\\ttarget\\tmodel\\tlr\\tseeds", *rows]) + "\\n")
elif script == "c6x_finetune":
    t, lr = values("--target")[0], values("--lrs")[0]
    if fails(f"{t}_{lr}"):
        sys.exit(1)
    for s in values("--seeds"):
        p = record(values("--out")[0], t, lr, s)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
elif script == "c6x_adapt" and step == "cases":
    rows = ["part runs_from regime target model lr below_ref_pts",
            "3a new lpft pets resnet34 0.0001 1.0", "3a 14.18 lpft cifar100 vit 0.0001 1.0",
            "3a new lpft dtd resnet34 0.0001 1.0", "3b new block cifar100 vit 0.0003 -1.0"]
    Path(values("--out")[0]).write_text("".join(r.replace(" ", "\\t") + "\\n" for r in rows))
elif script == "c6x_adapt":
    p = Path(values("--out")[0], values("--regime")[0], values("--target")[0], values("--model")[0])
    p.mkdir(parents=True, exist_ok=True)
    (p / "seed42.json").touch()
elif script == "paperB_c6x_gates":
    t = values("--target")[0]
    ok = not (state / f"gate_fail_{t}").exists()
    Path(values("--out")[0]).write_text(f"# x\\n\\nGATE {'PASS' if ok else 'FAIL'}: pilot {t}\\n")
    sys.exit(not ok)
"""
STUBS = {"sbatch": SBATCH, "squeue": '#!/bin/sh\ncat "$STATE"/q/* 2>/dev/null\nexit 0\n',
         "sacct": "#!/bin/sh\nexit 0\n", "git": "#!/bin/sh\necho abc1234\n",
         "flock": '#!/bin/sh\n[ ! -e "$STATE/locked" ]\n',
         "md5sum": f'#!/bin/sh\nexec {sys.executable} -c "import hashlib, sys; '
                   "p = sys.argv[1:]; [print(hashlib.md5(open(x, 'rb').read() if x else "
                   'sys.stdin.buffer.read()).hexdigest(), x) for x in p or [None]]" "$@"\n'}


def setup(d: Path) -> dict:
    code, state = d / "studentbert" / "code", d / "state"
    for sub in (code / "slurm" / "generators", code / "tools", code / "scripts", code / "logs",
                code / "benchmark_final", d / "bin", state, d / "c6x_setup"):
        sub.mkdir(parents=True)
    for rel in ("slurm/generators/gen_c6x.sh", "tools/drip_submit.sh"):
        (code / rel).write_text((REPO / rel).read_text())
    (d / "c6x_setup" / "c6x_splits.tsv").write_text("splits\n")
    pin = hashlib.md5(b"splits\n").hexdigest()
    (code / "scripts" / "c6x_finetune.py").write_text(f'SPLITS_MD5 = {{"old": "x", "new": "{pin}"}}\n')
    (code / "benchmark_final" / "c6_setup_splits.tsv").touch()
    (code / "logs" / "c7lead_standard_12713268.log").touch()
    for name, body in {**STUBS, "fakepy": PYTHON.replace("@EXE@", sys.executable)}.items():
        (d / "bin" / name).write_text(body)
        (d / "bin" / name).chmod(0o755)
    keep = {k: v for k, v in os.environ.items() if k not in ("CODE", "RUNS", "CAP", "DRYRUN")}
    return {**keep, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(state), "USER": "me",
            "BASE": str(d), "PY": str(d / "bin" / "fakepy"), "Q": str(d / "q"), "SLEEP": "0"}


def run(env: dict, mode: str = "run", rc: int = 0) -> str:
    r = subprocess.run(["bash", str(RUNNER), mode], env=env, capture_output=True, text=True,
                       timeout=300, start_new_session=True)
    assert r.returncode == rc, (r.returncode, r.stdout[-1500:], r.stderr[-1500:])
    return r.stdout


def lines(env: dict, name: str) -> list[str]:
    p = Path(env["STATE"]) / name
    return p.read_text().splitlines() if p.exists() else []


def jobs(env: dict) -> list[str]:
    return [x.removesuffix(".sbatch").removeprefix("c6x_") for x in lines(env, "calls")
            if x != "c6x_cases.sbatch"]


def records(d: Path, target: str) -> list[str]:
    return sorted(p.stem for p in (d / "c6x_runs" / target).glob("*/*.json"))


def test_everything_runs_once_in_the_order_of_the_design() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        out, calls = run(env), jobs(env)
        assert out.rstrip().endswith("ALL STEPS ENDED") and "NOT DONE" not in out, out
        at = {x: calls.index(x) for x in calls}
        assert len(at) == len(calls), calls
        assert calls[:3] == ["kt_readout", "parc", "tie_correction"]
        assert calls[3:7] == [f"campaign_{i + 1}_{t}_resnet34_lr0.003" for i, t in enumerate(OLD)]
        pilots = [x for x in calls if x.startswith("pilot_")]
        assert len(pilots) == 6 and max(at[p] for p in pilots) < min(at[f"gate_{t}"] for t in NEW)
        first = [at[f"campaign_{5 + i}_{t}_resnet34_lr0.0001"] for i, t in enumerate(NEW)]
        assert max(at[f"gate_{t}"] for t in NEW) < first[0] and first == sorted(first)
        assert at["campaign_5_dermamnist_c_resnet34_lr0.003"] < first[1]
        for z in ("standard", "hetero"):
            assert at[f"extract_{z}"] < at[f"score_{z}"] < at["outcomes"]
        assert calls[-8:] == ["outcomes", "noise_vision", "checks_vision", "resample", "adapt_cases",
                              "adapt_lpft_pets_resnet34", "adapt_lpft_dtd_resnet34",
                              "adapt_block_cifar100_vit"], calls
        for c in lines(env, "commands"):
            if "c6x_adapt.py train" in c:
                old = "--target dtd" not in c
                assert (f"--root {td}/c6_data --splits benchmark_final/c6_setup_splits.tsv" in c) == old
                assert (f"--root {td}/c6x_data --splits {td}/c6x_setup/c6x_splits.tsv" in c) != old
        for t in (*OLD, *NEW):
            assert len(records(Path(td), t)) == (6 if t in OLD else 12), t
        before = len(calls)
        again = run(env)
        assert len(jobs(env)) == before and again.count("done before") == 20, again


def test_a_failed_job_is_sent_twice_and_then_stops_the_outcomes() -> None:
    for fails, rc in ((1, 0), (2, 1)):
        with tempfile.TemporaryDirectory() as td:
            env = setup(Path(td))
            (Path(td) / "state" / "fail_aircraft_0.003").write_text(str(fails))
            out, name = run(env, rc=rc), "campaign_6_aircraft_resnet34_lr0.003"
            assert jobs(env).count(name) == 2, jobs(env)
            assert ("outcomes" in jobs(env)) == (rc == 0)
            assert (f"FAILED TWICE, not resubmitted: c6x_{name}" in out) == (rc == 1)
            assert ("cases not finished on: aircraft (table" in out) == (rc == 1), out[-800:]


def test_a_failed_gate_leaves_out_only_its_target() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        (Path(td) / "state" / "gate_fail_aircraft").touch()
        out = run(env, rc=1)
        assert "LEFT OUT: aircraft" in out and "outcomes wait" in out
        assert len(records(Path(td), "aircraft")) == 2
        assert len(records(Path(td), "dtd")) == 12 and "outcomes" not in jobs(env)


def test_a_failed_report_stops_the_steps_that_need_it() -> None:
    for bad, missing in (("paperB_vision_extension", {"noise_vision", "checks_vision", "resample"}),
                         ("c6x_frozenscore", {"outcomes", "noise_vision", "resample"}),
                         ("paperB_vision_resamplerefit", {"resample"})):
        with tempfile.TemporaryDirectory() as td:
            env = setup(Path(td))
            (Path(td) / "state" / f"fail_{bad}").write_text("9")
            out = run(env, rc=0 if bad.endswith("refit") else 1)
            assert "NOT DONE" in out and not missing & set(jobs(env)), (bad, jobs(env))


def lose_once(bad: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        (Path(td) / "state" / f"fail_{bad}").write_text("1")
        out = run(env)
        assert out.rstrip().endswith("ALL STEPS ENDED"), (bad, out[-800:])
        assert not re.search("NOT DONE|LEFT OUT", out), (bad, out[-800:])


def test_a_job_lost_once_is_sent_again() -> None:
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lose_once, (
            "c6x_cases", "c6x_frozenextract", "c6x_frozenscore", "paperB_c6x_gatespilot",
            "paperB_c6_tie_correction", "paperB_vision_extension",
            "paperB_vision_resampleresample", "c6x_adapttrain")))


def test_a_restart_repairs_a_step_lost_twice() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        (Path(td) / "state" / "fail_c6x_frozenscore").write_text("3")
        assert "the frozen side is not complete" in run(env, rc=1)
        assert "NOT DONE" not in run(env)
        assert sorted(p.name for p in (Path(td) / "c6x_frozen").iterdir()) == [
            "c6x_frozen_hetero.tsv", "c6x_frozen_standard.tsv"]


def test_queued_jobs_are_waited_for_and_survive_a_killed_runner() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = {**setup(Path(td)), "BACKGROUND": "1", "SLEEP": "0.1"}
        kills = (1, 8, 20)
        (Path(td) / "state" / "error_at").write_text("2\n")
        (Path(td) / "state" / "q").mkdir()
        for i in range(6):
            (Path(td) / "state" / "q" / f"other{i}").write_text(f"other{i}.sbatch\n")
        (Path(td) / "state" / "kill_at").write_text("".join(f"{k}\n" for k in kills))
        for _ in kills:
            run(env, rc=-9)
        out, events = run(env), lines(env, "events")
        assert out.rstrip().endswith("ALL STEPS ENDED") and "NOT DONE" not in out, out[-800:]
        assert not lines(env, "twice"), lines(env, "twice")
        depth = [int(x) for x in lines(env, "depth")]
        assert max(depth) == 7, depth
        starts = [x for x in events if x.startswith("start ") and "cases" not in x]
        assert len(set(starts)) == len(starts) == 45, (len(starts), len(set(starts)))
        at = {x: i for i, x in enumerate(events)}
        for z in ("standard", "hetero"):
            assert at[f"end c6x_extract_{z}.sbatch"] < at[f"start c6x_score_{z}.sbatch"]
            assert at[f"end c6x_score_{z}.sbatch"] < at["start c6x_outcomes.sbatch"]
        assert at["end c6x_outcomes.sbatch"] < at["start c6x_resample.sbatch"]
        for t in (*OLD, *NEW):
            assert len(records(Path(td), t)) == (6 if t in OLD else 12), t


def test_wrong_splits_or_a_second_runner_submit_nothing() -> None:
    for what in ("splits", "pending", "lock"):
        with tempfile.TemporaryDirectory() as td:
            env = setup(Path(td))
            if what == "splits":
                (Path(td) / "c6x_setup" / "c6x_splits.tsv").write_text("other\n")
            elif what == "pending":
                (Path(td) / "studentbert/code/scripts/c6x_finetune.py").write_text(
                    'SPLITS_MD5 = {"old": "x", "new": "SPLITS_MD5_PENDING"}\n')
            else:
                (Path(td) / "state" / "locked").touch()
            assert "ABORT" in run(env, rc=1) and not lines(env, "calls"), what


def test_status_reads_only() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        out = run(env, "status")
        assert "dtd: 0 new runs finished" in out and out.count("not done, logs: 0") == 14, out
        assert "pilot gate dtd: not run" in out and not (Path(td) / "c6x_steps").exists()
        run(env)
        out = run(env, "status")
        assert "dtd: 12 new runs finished" in out and out.count(": done") == 14, out
        assert "pilot gate dtd: GATE PASS: pilot dtd" in out
        assert "Experiment 3: 3 runs finished" in out


def test_every_command_uses_options_its_script_knows() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        run(env)
        seen = set()
        for c in lines(env, "commands"):
            script, *rest = c.split()
            text = (REPO / script).read_text()
            known = set(re.findall(r'"(--[a-z0-9-]+)"', text))
            if "for k in (" in text:
                known |= {f"--{k}" for k in re.findall(r'"(c[45]-[a-z]+)"', text)}
            flags = {x for x in rest if x.startswith("--")}
            assert flags <= known, (script, flags - known)
            if not rest[0].startswith("--"):
                assert f'"{rest[0]}"' in text, c
            seen.add((script, rest[0] if not rest[0].startswith("--") else ""))
        assert len(seen) == 15, sorted(seen)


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
