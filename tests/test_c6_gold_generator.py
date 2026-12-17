from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from scripts import c6_extract as ex
from scripts import c6_finetune as ft

GEN = ex.REPO / "slurm" / "generators" / "gen_c6_gold.sh"


def setup(d: Path) -> dict:
    for rel in ("code/scripts/c6_finetune.py", "code/benchmark_final/c6_setup_splits.tsv"):
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).touch()
    (d / "data").mkdir()
    return {**os.environ, "CODE": str(d / "code"), "DATA": str(d / "data"), "RUNS": str(d / "runs")}


def generate(env: dict) -> tuple[str, list[Path]]:
    out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True, check=True)
    return out.stdout, sorted(Path(env["CODE"], "queue_c6gold").glob("*.sbatch"))


def done(d: Path, target: str, model: str, lr: float, seeds) -> None:
    for s in seeds:
        p = d / "runs" / target / model / f"lr{lr:g}_seed{s}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def test_all_cells_and_arguments() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        stdout, jobs = generate(setup(d))
        assert len(jobs) == 276, len(jobs)
        assert "jobs written: 276, runs to do: 828, cells already complete: 0" in stdout, stdout
        cells = set()
        for j in jobs:
            text = j.read_text()
            cmd = text.strip().splitlines()[-1]
            m = re.search(r"--models (\S+) --targets (\S+) --lrs (\S+) --seeds 42 1 2 --workers 8$",
                          cmd)
            assert m, cmd
            model, target, lr = m.group(1), m.group(2), m.group(3)
            assert lr in {f"{x:g}" for x in ft.LRS[ex.zoo(model)]}, (model, lr)
            assert j.name == f"c6gold_{target}_{model}_lr{lr}.sbatch", j.name
            assert "#SBATCH --gres=gpu:1" in text and "#SBATCH --exclude=c0615" in text
            assert "envs/qt/bin/python scripts/c6_finetune.py" in cmd
            cells.add((model, target, float(lr)))
        want = {(m, t, lr) for m in (*ex.STANDARD, *ex.HETERO) for t in ex.TARGETS
                for lr in ft.LRS[ex.zoo(m)]}
        assert cells == want


def test_finished_cells_are_skipped() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        for m in ("resnet152", "mnasnet1_0"):
            for lr in ft.LRS["standard"]:
                done(d, "cifar100", m, lr, [42])
        for lr in ft.LRS["hetero"]:
            done(d, "pets", "convnext_base.fb_in1k", lr, ft.SEEDS)
        stdout, jobs = generate(env)
        assert len(jobs) == 273, len(jobs)
        assert "runs to do: 813, cells already complete: 3" in stdout, stdout
        assert not [j for j in jobs if "pets_convnext_base.fb_in1k_" in j.name]
        stdout, again = generate(env)
        assert [j.name for j in again] == [j.name for j in jobs]


def test_missing_inputs_abort() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup(d)
        (d / "code" / "benchmark_final" / "c6_setup_splits.tsv").unlink()
        out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
        assert out.returncode == 1 and "MISSING" in out.stdout, out.stdout


def main() -> None:
    tests = [test_all_cells_and_arguments, test_finished_cells_are_skipped,
             test_missing_inputs_abort]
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
