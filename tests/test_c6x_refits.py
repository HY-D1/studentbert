from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "c6x_refits.sh"
STUBS = {"sbatch": """#!/bin/bash
echo "$*" >> "$STATE/calls"
for a in "$@"; do case "$a" in --wrap=*) W="${a#--wrap=}" ;; --output=*) O="${a#--output=}" ;; esac; done
N=$(wc -l < "$STATE/calls" | tr -d ' ')
while [ "$1" != -w ]; do shift; done
NODE="$2" bash -c "$W" > "${O//%j/$N}" 2>&1
echo "Submitted batch job $N"
""", "cp": """#!/bin/bash
[ -e "$STATE/cp_fails" ] && case "$*" in *.jsonl*) exit 1 ;; esac
exec /bin/cp "$@"
""", "squeue": "#!/bin/bash\ncat \"$STATE/queue\" 2>/dev/null\nexit 0\n",
         "sinfo": """#!/bin/bash
if [ -e "$STATE/sinfo_fails" ]; then rm "$STATE/sinfo_fails"; exit 1; fi
case "$*" in
  *"%N %t %c"*) cat "$STATE/nodes" ;;
  *) while [ "$1" != -n ]; do shift; done; awk -v n="$2" '$1 == n {print $2}' "$STATE/nodes" ;;
esac
""", "flock": "#!/bin/bash\nexit 0\n", "lscpu": "#!/bin/bash\necho 'Model name: test'\n",
         "md5sum": "#!/bin/bash\ncat > /dev/null\necho 'abc  -'\n"}
PYTHON = """#!@EXE@
import json
import os
import sys
from pathlib import Path

a = sys.argv[1:]
z, t, out = (a[a.index(f) + 1] for f in ("--zoo", "--targets", "--out"))
node, plan = os.environ["NODE"], json.loads((Path(os.environ["STATE"]) / "plan").read_text())
d = Path(out) / "readouts" / t
d.mkdir(parents=True, exist_ok=True)
what = plan.get(f"{z} {t} {node}", "ok")
if what == "rule":
    sys.exit(f"ABORT: {t} m refit differs from the record by (3, 0) correct images, more than 2")
if what == "error":
    sys.exit("Killed")
names = [f"{z}{i}" for i in range({"standard": 11, "hetero": 12}[z])]
for m in names:
    (d / f"{m}.npz").write_text(node)
(Path(out) / f"refit_{z}.jsonl").write_text("".join(
    json.dumps({"target": t, "model": m}) + "\\n" for m in names))
"""
NODES = """d0097 alloc 56
d0038 mix 56
d0031 alloc 56
d0142 mix 128
d0146 mix 128
c0625 alloc 28
c3022 down* 20
c3030 mix 20
c3031 idle 20
c3032 idle 20
c3100 idle 40
"""


def setup(d: Path, plan: dict | None = None, nodes: str = NODES) -> dict:
    code, state, stubs = d / "studentbert" / "code", d / "state", d / "bin"
    for p in (code, state, stubs, d / "c6x_steps"):
        p.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    for name, text in {**STUBS, "python": PYTHON.replace("@EXE@", sys.executable)}.items():
        (stubs / name).write_text(text)
        (stubs / name).chmod(0o755)
    (state / "plan").write_text(json.dumps(plan or {}))
    (state / "nodes").write_text(nodes)
    return {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "STATE": str(state), "BASE": str(d),
            "PY": str(stubs / "python"), "SLEEP": "0", "USER": "me", "LOCK": str(d / "lock")}


def run(env: dict, rc: int = 0) -> str:
    p = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert p.returncode == rc, (p.returncode, p.stdout, p.stderr)
    return p.stdout


def calls(env: dict) -> list[str]:
    p = Path(env["STATE"]) / "calls"
    return p.read_text().splitlines() if p.exists() else []


def test_first_nodes_accept_and_both_zoos_merge() -> None:
    with tempfile.TemporaryDirectory() as td:
        d, env = Path(td), setup(Path(td))
        out = run(env)
        assert len(calls(env)) == 8 and "REFITS ENDED" in out, out
        assert all(" -w " in c and "--cpus-per-task=8 --mem=32G" in c for c in calls(env))
        for z, n in (("standard", 44), ("hetero", 48)):
            rows = [json.loads(x) for x in (d / "c6x_refits" / f"refit_{z}.jsonl").read_text().splitlines()]
            assert len({(r["target"], r["model"]) for r in rows}) == len(rows) == n
            assert (d / "c6x_steps" / f"refit_{z}.ok").exists() and f"MERGED: {z}, {n} readouts" in out
        assert (d / "c6x_refit_tries" / "hetero_pets.node").read_text() == "c3030\n"
        assert "free 20-CPU nodes: c3030 c3031" in out and "Model name: test" in out
        before = len(calls(env))
        again = run(env)
        assert len(calls(env)) == before and again.count("ACCEPTED before") == 8, again
        assert again.count("done before") == 2


def test_rule_stop_moves_to_the_next_node_and_is_not_repeated() -> None:
    with tempfile.TemporaryDirectory() as td:
        d, env = Path(td), setup(Path(td), {"standard cifar100 d0097": "rule"})
        out = run(env)
        mine = [c for c in calls(env) if "rf_standard_cifar100" in c]
        assert len(mine) == 2 and "-w d0097" in mine[0] and "-w d0038" in mine[1], mine
        assert "not accepted: standard cifar100 on d0097" in out and "MERGED: standard" in out
        assert (d / "c6x_refits/readouts/cifar100/standard0.npz").read_text() == "d0038"


def test_no_node_left_keeps_that_zoo_open_only() -> None:
    with tempfile.TemporaryDirectory() as td:
        plan = {f"standard pets {n}": "rule" for n in ("d0142", "d0146")}
        d, env = Path(td), setup(Path(td), plan)
        out = run(env)
        assert "NO NODE LEFT: standard pets" in out and "NOT MERGED: standard" in out
        assert "MERGED: hetero, 48 readouts" in out
        assert not (d / "c6x_steps/refit_standard.ok").exists()
        assert not (d / "c6x_refits/refit_standard.jsonl").exists()


def test_other_error_is_sent_once_more_then_named() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td), {"hetero eurosat d0038": "error"})
        out = run(env)
        mine = [c for c in calls(env) if "rf_hetero_eurosat" in c]
        assert len(mine) == 3 and sum("-w d0038" in c for c in mine) == 2, mine
        assert "OTHER ERROR: hetero eurosat on d0038" in out and "ACCEPTED: hetero eurosat on d0031" in out


def test_down_nodes_are_skipped() -> None:
    with tempfile.TemporaryDirectory() as td:
        nodes = NODES.replace("d0142 mix", "d0142 drng").replace("c3030 mix", "c3030 down*").replace(
            "c3031 idle", "c3031 idle*").replace("c3032 idle", "c3032 alloc").replace("d0038 mix", "d0038 mix*")
        env = setup(Path(td), nodes=nodes)
        out = run(env)
        assert not [c for c in calls(env) if "-w d0142" in c or "-w c3" in c]
        assert "d0142: state drng, skipped" in out and "d0038: state mix*, skipped" in out and "free 20-CPU nodes: none" in out
        assert "NO NODE LEFT: hetero pets" in out and "MERGED: standard" in out


def test_scheduler_trouble_does_not_change_the_order() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td), nodes=NODES.replace("d0142 mix", "d0142 mix-"))
        (Path(env["STATE"]) / "sinfo_fails").touch()
        out = run(env)
        assert "-w d0142" in calls(env)[0] and "skipped" not in out and out.count("MERGED: ") == 2, out


def test_the_c3_nodes_are_picked_once() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td), {f"hetero pets {n}": "rule" for n in ("c3030", "c3031", "d0142")})
        assert "NO NODE LEFT: hetero pets" in run(env)
        before = len(calls(env))
        (Path(env["STATE"]) / "nodes").write_text(NODES.replace("c3030 mix", "c3030 alloc").replace(
            "c3031 idle", "c3031 alloc"))
        out = run(env)
        assert len(calls(env)) == before and "NOT MERGED: hetero" in out, out


def test_failed_copy_of_the_log_stops() -> None:
    with tempfile.TemporaryDirectory() as td:
        d, env = Path(td), setup(Path(td))
        (d / "state" / "cp_fails").touch()
        out = run(env, rc=1)
        assert "ABORT: the log of standard could not be written" in out and "MERGED" not in out
        assert not (d / "c6x_steps/refit_standard.ok").exists()


def test_refused_submission_stops() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        p = Path(td) / "bin" / "sbatch"
        p.write_text("#!/bin/bash\necho \"$*\" >> \"$STATE/calls\"\nexit 1\n")
        assert "ABORT: sbatch refuses rf_standard_pets_d0142" in run(env, rc=1)
        assert len(calls(env)) == 5


def test_merge_waits_while_the_runner_refits() -> None:
    with tempfile.TemporaryDirectory() as td:
        d, env = Path(td), setup(Path(td))
        (d / "state" / "queue").write_text("c6x_refit_standard.sbatch\n")
        assert "ABORT: the runner is refitting standard now" in run(env, rc=1)
        assert not (d / "c6x_steps/refit_standard.ok").exists()


def test_refit_command_matches_its_script() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = setup(Path(td))
        run(env)
        text = (REPO / "analysis/paperB_vision_resample.py").read_text()
        cmd = calls(env)[0].split("paperB_vision_resample.py ")[1].split()
        assert cmd[0] == "refit" and all(f'"{x}"' in text for x in cmd if x.startswith("--"))
        assert "refit differs from the record by" in text and 'f"refit_{a.zoo}.jsonl"' in text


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
