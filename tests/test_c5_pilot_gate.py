from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

from tools import c5_pilot_gate as g

REPO = Path(__file__).resolve().parents[1]
GEN = REPO / "slurm" / "generators" / "gen_c5_kt_jobs_v3.sh"


def write_run(root: Path, regime: str, source: str, *, secs: float = 1000.0, lr: float = 1e-3,
              lp: int | None = None, frozen: int | None = None) -> None:
    name = g.run_name(regime, g.TARGET, source, g.SEED)
    cfg = {**g.RECIPE, "lr": lr, "regime": regime, "run_type": g.run_type(regime, g.TARGET,
           source, g.SEED), "processed_dir": f"../processed/{g.TARGET}",
           "encoder_ckpt": f"../checkpoints/edubert_{source}_pretrain_full_encoder.pt"}
    trained = {"probe": 5, "block": 17, "lpft": 80}[regime]
    res = {"regime": regime, "run": name, "trained": trained, "test_auc": 0.71, "val": 0.7,
           "best_epoch": 3, "wall_seconds": secs, "test_ece": 0.01,
           "frozen_checked": (0 if regime == "lpft" else 70) if frozen is None else frozen}
    if regime == "lpft":
        res.update({"lp_trained": 5, "lp_frozen_checked": 75, "lp_val": 0.69,
                    "lp_best_epoch": 5})
    lines = [f"device=cuda  num_skills=10  run={name}  init=pretrained  train_students=3000  "
             f"seed=42  regime={regime}", "c5 settings: " + json.dumps(cfg)]
    n_lp = (g.LP_EPOCHS if regime == "lpft" else 0) if lp is None else lp
    lines += [f"lp_epoch {e:3d}  train_loss=0.5000  val_AUC=0.6900" for e in range(1, n_lp + 1)]
    lines += [f"epoch {e:3d}  train_loss=0.5000  val_AUC=0.7000" for e in range(1, g.EPOCHS + 1)]
    lines += ["", f"=== EduBERT-KT C5 ({name}, regime={regime}) ===", "test AUC       : 0.7100",
              "c5 result: " + json.dumps(res)]
    (root / f"{g.run_type(regime, g.TARGET, source, g.SEED)}_1.log").write_text(
        "\n".join(lines) + "\n")


def full(root: Path, secs: float = 1000.0) -> None:
    for r in g.REGIMES:
        for s in g.SOURCES:
            write_run(root, r, s, secs=secs)


def run_gate(root: Path, extra: list[str] | None = None) -> tuple[str, str | None]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            g.main(["--logs", *map(str, sorted(root.glob("*.log"))), *(extra or [])])
        except SystemExit as e:
            return out.getvalue(), str(e.code)
    return out.getvalue(), None


def test_pass_and_projection() -> None:
    with tempfile.TemporaryDirectory() as d:
        full(Path(d))
        out, code = run_gate(Path(d))
        assert code is None and "GATE PASS: 21 pilot runs" in out, (out, code)
        assert "projection: 122.5 GPU-hours for 441 runs (3 seeds)" in out, out


def test_projection_over_the_limit_aborts_unless_seeds_drop() -> None:
    with tempfile.TemporaryDirectory() as d:
        full(Path(d), secs=1300.0)
        out, code = run_gate(Path(d))
        assert code and "exceeds 150" in code and "GATE PASS" not in out, (out, code)
        out, code = run_gate(Path(d), ["--n_seeds", "2"])
        assert code is None and "projection: 106.2 GPU-hours for 294 runs" in out, (out, code)


def test_recipe_and_regime_failures() -> None:
    cases = [({"lr": 3e-3}, "lr 0.003"), ({"lp": 4}, "4 lp_epoch lines"),
             ({"frozen": 0}, "frozen-tensor counts")]
    for kw, msg in cases:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            full(root)
            regime = "lpft" if "lp" in kw else "probe"
            write_run(root, regime, "junyi", **kw)
            out, code = run_gate(root)
            assert code and "ABORT" in code and msg in out, (kw, out, code)


def test_missing_and_duplicate_logs_fail() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        full(root)
        (root / f"{g.run_type('block', g.TARGET, 'ednet', 42)}_1.log").unlink()
        text = (root / f"{g.run_type('probe', g.TARGET, 'junyi', 42)}_1.log").read_text()
        (root / "copy_2.log").write_text(text)
        out, code = run_gate(root)
        assert code and "0 logs hold" in out and "2 logs hold" in out, out


def _gen_env(d: Path, pilot: bool) -> dict:
    (d / "code").mkdir()
    (d / "checkpoints").mkdir()
    for s in g.SOURCES:
        (d / "checkpoints" / f"edubert_{s}_pretrain_full_encoder.pt").touch()
    (d / "bin").mkdir()
    (d / "bin" / "sinfo").write_text("#!/bin/sh\necho gpu:v100-sxm2:4\n")
    (d / "bin" / "sinfo").chmod(0o755)
    (d / "squeue_names").write_text("")
    (d / "bin" / "squeue").write_text(f"#!/bin/sh\ncat {d / 'squeue_names'}\n")
    (d / "bin" / "squeue").chmod(0o755)
    return {**os.environ, "CODE": str(d / "code"), "Q": str(d / "q"), "C5_GPU": "v100-sxm2",
            "PILOT": "1" if pilot else "0", "TMPDIR": str(d), "PATH": f"{d / 'bin'}:{os.environ['PATH']}"}


def test_generator_pilot_and_gate_requirement() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = _gen_env(d, pilot=True)
        out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
        jobs = sorted((d / "q").glob("*.sbatch"))
        assert out.returncode == 0 and len(jobs) == 21, (out.stdout, out.stderr)
        want = {g.run_type(r, g.TARGET, s, 42) + ".sbatch" for r in g.REGIMES for s in g.SOURCES}
        assert {j.name for j in jobs} == want
        cmd = jobs[0].read_text().strip().splitlines()[-1]
        assert "scripts/c5_adapt.py" in cmd and "--lr 1e-3 " in cmd and "--epochs 20 " in cmd
        write_run(d / "code", "probe", "junyi")
        out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
        assert len(list((d / "q").glob("*.sbatch"))) == 20, out.stdout
        env["PILOT"] = "0"
        out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
        assert out.returncode == 1 and "pass the pilot gate first" in out.stdout, out.stdout
        (d / "code" / "c5_pilot_gate_1.log").write_text("GATE PASS: 21 pilot runs\n")
        out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
        assert out.returncode == 0 and len(list((d / "q").glob("*.sbatch"))) == 440, out.stdout


def test_generator_refuses_a_linked_queue() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = _gen_env(d, pilot=True)
        (d / "elsewhere").mkdir()
        (d / "q").symlink_to(d / "elsewhere")
        out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
        assert out.returncode == 1 and "is a link" in out.stdout, (out.stdout, out.stderr)
        assert not list((d / "elsewhere").iterdir())


def test_generator_skips_squeue_and_reports_cut_runs() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = _gen_env(d, pilot=True)
        live = g.run_type("probe", g.TARGET, "junyi", 42)
        cut = g.run_type("block", g.TARGET, "ednet", 42)
        (d / "squeue_names").write_text(f"{live}.sbatch\nother_job.sbatch\n")
        (d / "q" / "done").mkdir(parents=True)
        (d / "q" / "done" / f"{cut}.sbatch").write_text("old\n")
        out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
        names = {j.name for j in (d / "q").glob("*.sbatch")}
        assert out.returncode == 0 and len(names) == 19, (out.stdout, out.stderr)
        assert f"{live}.sbatch" not in names and f"{cut}.sbatch" not in names, names
        assert "skipped (in squeue) 1" in out.stdout, out.stdout
        want = f"failed or cut (in done/, no log, not in squeue): move {d / 'q'}/done/{cut}.sbatch back"
        assert want in out.stdout, out.stdout


def test_generator_aborts_when_squeue_fails() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = _gen_env(d, pilot=True)
        (d / "bin" / "squeue").write_text("#!/bin/sh\nexit 1\n")
        out = subprocess.run(["bash", str(GEN)], env=env, capture_output=True, text=True)
        assert out.returncode == 1 and "squeue failed" in out.stderr, (out.stdout, out.stderr)
        assert not list((d / "q").glob("*.sbatch")), "queue written despite squeue failure"


def main() -> None:
    tests = [test_pass_and_projection, test_projection_over_the_limit_aborts_unless_seeds_drop,
             test_recipe_and_regime_failures, test_missing_and_duplicate_logs_fail,
             test_generator_pilot_and_gate_requirement, test_generator_refuses_a_linked_queue,
             test_generator_skips_squeue_and_reports_cut_runs,
             test_generator_aborts_when_squeue_fails]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
