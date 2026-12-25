from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import torch

from analysis import paperB_c4x_pilot_gate as cx
from tests.test_paperB_b9_nlp_lr_sweep import FAKE_PYTHON, bash, setup_generator
from tests.test_paperB_b9_pilot_gate import DET_LINE, NAN_LINE, det_record, put, run_tests

pg, kt = cx.pg, cx.kt
REPO = Path(__file__).resolve().parents[1]
STALE = "OSError: [Errno 116] Stale file handle"
GENERATORS = REPO / "slurm" / "generators"
NLP_GEN = Path(os.environ.get("C4X_NLP_GEN", GENERATORS / "gen_c4x_nlp_jobs.sh"))
KT_GEN = Path(os.environ.get("C4X_KT_GEN", GENERATORS / "gen_c4x_kt_jobs.sh"))
KT_GRID = {cx.kt_run_type(t, s, seed): (t, s, seed) for t in kt.SOURCES for s in kt.SOURCES for seed in pg.SEEDS}
FAKE_KT_PYTHON = """[ "$1" = -c ] && { [ ! -e "$STATE/nogpu" ]; exit; }
[ -e "$STATE/dies" ] && touch "$STATE/nogpu"
echo "args $*"
[ -n "$FAKE_RC" ] && { echo "ValueError: boom"; exit "$FAKE_RC"; }
echo "test AUC       : 0.7100"
"""


def nlp_new(model: str = "roberta-base", seed: int = 42) -> str:
    return cx.nlp_id(f"b9x_lr{cx.NLP_NEW}", pg.Cell(cx.NLP_NEW, model, "rte", "cls", seed))


def nlp_rerun(model: str = "roberta-base") -> str:
    return cx.nlp_id(f"b9x_rerun_lr{cx.NLP_RERUN}", pg.Cell(cx.NLP_RERUN, model, "rte", "cls", 42))


def nlp_stop(t4: Path, name: str, code: int, message: str) -> None:
    log = t4 / name.split("/")[0] / "logs" / f"job_{len(list(t4.glob('b9x_*/logs/*')))}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"{message}\n\nc4x_exit={code} run={name}\n")


def edit(name: str, **new: object):
    def change(t4: Path) -> None:
        put(t4 / name, json.loads((t4 / name).read_text()) | new)
    return change


def stopped(name: str, code: int, message: str):
    def change(t4: Path) -> None:
        (t4 / name).unlink()
        nlp_stop(t4, name, code, message)
    return change


def call(root: Path, *args: str) -> tuple[str, str]:
    code = ""
    with contextlib.redirect_stdout(io.StringIO()) as printed:
        try:
            cx.main([*args, "--out", str(root / "gate.md"), "--code_root", str(REPO)])
        except SystemExit as e:
            code = str(e)
            assert code.startswith("ABORT"), code
    text = (root / "gate.md").read_text() if (root / "gate.md").exists() else ""
    assert text in printed.getvalue() or "exists; write to a new --out" in code
    return text, code


def nlp_gate(change=None) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as td:
        t4 = Path(td)
        for name, c in cx.NLP_PILOT.items():
            put(t4 / name, det_record(c, 243 if c.rate == cx.NLP_RERUN else 199))
            put(t4 / pg.run_id(c._replace(rate=cx.NLP_RERUN)), det_record(c._replace(rate=cx.NLP_RERUN), 243))
        if change:
            change(t4)
        return call(t4, "nlp", "--t4", td)


def test_grids() -> None:
    assert len(cx.NLP_GRID) == 210 and len(cx.NLP_RERUNS) == 7 and len(cx.NLP_PILOT) == 14
    assert len(KT_GRID) == 147
    assert cx.nlp_id("b9x_lr5e-6", pg.Cell("5e-6", pg.MODELS[3], "rte", "cls", 1)) == \
        "b9x_lr5e-6/rte/emilyalsentzer__Bio_ClinicalBERT_cls_s1.json"
    assert not set(cx.NLP_GRID) & set(pg.GRID)


def test_nlp_pass_prints_no_accuracy() -> None:
    text, code = nlp_gate()
    assert code == "" and "\nGATE: pass (7 of 7 reruns repeat the recorded run)\n" in text, (text, code)
    assert "| roberta-base | 1.5e-5 | pass | 102.1 | 10 of 10 epochs equal, largest gap 0.0000 |" in text, text
    assert "| roberta-base | 5e-6 | pass | 102.1 |  |" in text and "No failed run." in text
    for shown in ("0.7184", "0.8773", "71.8", "87.7", "val_acc", "collapsed"):
        assert shown not in text, shown


def test_nlp_rerun_must_repeat_every_epoch() -> None:
    def change(t4: Path) -> None:
        data = json.loads((t4 / nlp_rerun()).read_text())
        data["epochs"][3]["val_acc"] = 244 / 277
        put(t4 / nlp_rerun(), data)
    text, code = nlp_gate(change)
    assert "| 9 of 10 epochs equal, largest gap 0.0036 |" in text and "failed; no more of its runs" in code
    assert "GATE: FAIL (rerun check failed; 6 of 7 reruns repeat the recorded run)" in text, text


def test_nlp_fields_are_checked() -> None:
    fields = {"lr": 5e-5, "deterministic": False, "cublas_workspace": ":16:8", "gpu": "Tesla P100", "torch": "2.6",
              "transformers": "4.47", "n_train": 1, "n_val": 1, "train_idx_md5": "x", "val_idx_md5": "x",
              "epochs": [], "train_fingerprint": "g"}
    for name in (nlp_new(), nlp_rerun()):
        for key, new in fields.items():
            text, code = nlp_gate(edit(name, **{key: new}))
            want = "1 runs fail; rerun check failed; 6" if name == nlp_rerun() else "1 runs fail; 7"
            assert f"GATE: FAIL ({want} of 7" in text, (key, text)
            assert code and f"- FAIL: {name}: " in text, (key, text)


def test_nlp_stops() -> None:
    for name in (nlp_new(), nlp_rerun()):
        text, code = nlp_gate(stopped(name, 1, NAN_LINE))
        assert f"- FAIL: {name}: NaN training loss" in text and code and "numerical" not in text, text
    text, code = nlp_gate(stopped(nlp_new(), 1, "epoch 3: val_acc=0.8765"))
    assert "0.8765" not in text and "message withheld" in text and code
    text, code = nlp_gate(stopped(nlp_new(), 1, DET_LINE))
    assert "determinism error" in text and "GATE: FAIL" in text and code


def test_nlp_storage_error_is_resubmitted_once() -> None:
    def stops(*messages: str):
        def change(t4: Path) -> None:
            for x in messages:
                nlp_stop(t4, nlp_new(), 1, x)
        return change

    text, code = nlp_gate(stopped(nlp_new(), 1, f"Traceback\n{STALE}"))
    assert text == "" and "stopped on an OSError before training" in code and "with RETRY" in code, code
    text, code = nlp_gate(stops(f"Traceback\n{STALE}"))
    assert code == "" and "No failed run." in text and "\nGATE: pass" in text, (text, code)
    assert f"- finished on its one resubmission after an OSError before training: {nlp_new()} (job_0.log)" in text
    for bad in ((STALE, STALE), (STALE, "RuntimeError: x"), (NAN_LINE,), (f"epoch 1: val_acc=0.8\n{STALE}",)):
        text, code = nlp_gate(stops(*bad))
        assert "GATE: FAIL (1 runs fail; 7 of 7" in text and code, (bad, text)
    kinds = {"FileNotFoundError: x": True, "PermissionError": True, "ValueError: OSError: x": False, "OSError": True,
             "RuntimeError: x": False, "epoch 1: x": False, "Killed": False}
    frame = ['File "a.py", line 3, in f', "raise"]
    kinds |= {"socket.timeout: x": True, "json.decoder.JSONDecodeError: x": False, "no.such.Error: x": False,
              "..: x": False, "OSError: no connection\nCheck your internet connection": True,
              "ValueError: x\nOSError: y": False, "json.decoder.JSONDecodeError: x\nOSError: y": False,
              f"OSError: x\n{frame[0]}\nraise\nRuntimeError: y": False,
              f"KeyError: x\n{frame[0]}\nraise\nshutil.Error: y": True}
    assert {k: cx.stop_of([*frame, *k.split("\n")], "a").kind == cx.STORAGE for k in kinds} == kinds
    assert cx.stop_of([], "a").text == "no message"


def test_nlp_unfinished_or_wrong_input_aborts_without_a_report() -> None:
    def outside(t4: Path) -> None:
        nlp_stop(t4, nlp_new().replace("_s42", "_s7"), 1, "x")

    cases = [(lambda t4: (t4 / nlp_new()).unlink(), "resubmit their jobs"),
             (stopped(nlp_rerun(), 137, "Killed"), "resubmit their jobs"),
             (lambda t4: (t4 / nlp_new()).write_text('{"deterministic": true,'), "resubmit their jobs"),
             (outside, "is outside the grid"),
             (lambda t4: (t4 / nlp_rerun().replace("b9x_rerun", "b9")).unlink(), "no recorded run")]
    for change, want in cases:
        text, code = nlp_gate(change)
        assert text == "" and want in code, (want, code)
    assert "exists; write to a new --out" in nlp_gate(lambda t4: (t4 / "gate.md").write_text("old"))[1]


def kt_stop(root: Path, message: str, job: int, code: int = 1) -> None:
    log = root / "logs" / f"{cx.kt_run_type(kt.TARGET, 'ednet', kt.SEED)}_{job}.log"
    log.write_text(f"node=d1 gpu=x\nTraceback\n{message}\nrun_seconds=9\nrun_exit={code}\n")


def write_kt(root: Path, source: str, rate: str, *, test: str = "0.7100", val: str = "0.7000", lr: str | None = None,
             nan: bool = False, code: int = 0, job: int = 1, gpu: str = "Tesla V100-SXM2-32GB",
             ckpt: bool = True) -> str:
    run_type = cx.kt_rerun_type(source) if rate == cx.KT_RERUN else cx.kt_run_type(kt.TARGET, source, kt.SEED)
    name = f"edubert_{kt.TARGET}_{run_type}"
    lines = [f"node=d1 gpu={gpu}", f"device=cuda  num_skills=10  run={name}  init=pretrained",
             *(f"epoch {e:3d}  train_loss={'nan' if nan else '0.5000'}  val_AUC={val if e == 9 else '0.6000'}"
               for e in range(1, kt.EPOCHS + 1)), "", f"=== EduBERT-KT ({name}, init=pretrained) ===",
             f"best val AUC   : {val}", f"test AUC       : {test}", "run_seconds=321", f"run_exit={code}"]
    (root / "logs" / f"{run_type}_{job}.log").write_text("\n".join(lines) + "\n")
    if ckpt:
        cfg = {"processed_dir": f"../processed/{kt.TARGET}", "lr": float(lr or rate),
               "encoder_ckpt": f"../checkpoints/edubert_{source}_pretrain_full_encoder.pt", **kt.RECIPE}
        torch.save({"config": cfg}, root / "ck" / f"{name}_best.pt")
    return run_type


def kt_gate(change=None, test: str = "0.7100", val: str = "0.7000") -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "logs").mkdir()
        (root / "ck").mkdir()
        for s in kt.SOURCES:
            write_kt(root, s, cx.KT_RERUN)
            write_kt(root, s, cx.KT_NEW, test="0.6543", val="0.6432")
        with (root / "values.tsv").open("w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(("target", "source", "rate", "seed", "test_auc", "best_val_auc"))
            for s in kt.SOURCES:
                w.writerow((kt.TARGET, s, cx.KT_RERUN, kt.SEED, test, val))
                w.writerow((kt.TARGET, s, cx.KT_RERUN, 1, "0.1", "0.1"))
                w.writerow((kt.TARGET, s, "1e-3", kt.SEED, "0.1", "0.1"))
        if change:
            change(root)
        saved = cx.KT_VALUES_MD5
        cx.KT_VALUES_MD5 = pg.md5(root / "values.tsv")
        try:
            return call(root, "kt", "--logs", str(root / "logs"), "--ckpt_dir", str(root / "ck"),
                        "--kt_values", str(root / "values.tsv"))
        finally:
            cx.KT_VALUES_MD5 = saved


def test_kt_pass_prints_differences_only() -> None:
    text, code = kt_gate(lambda root: write_kt(root, "junyi", "3e-4", test="0.7086", val="0.7007"))
    assert code == "" and "\nGATE: pass (both mean rerun differences printed)\n" in text, (text, code)
    assert "| junyi | 3e-4 | pass | 321 | -0.0014 | +0.0007 |" in text, text
    assert "| ednet | 3e-4 | pass | 321 | +0.0000 | +0.0000 |" in text and "| ednet | 1e-4 | pass | 321 |  |  |" in text
    assert "test AUC: mean -0.00020 over 7 sources, within 0.001." in text
    assert "best validation AUC: mean +0.00010 over 7 sources, within 0.001." in text
    for shown in ("0.6543", "0.6432", "0.7100", "0.7000", "0.7086"):
        assert shown not in text, shown


def test_kt_rerun_margin() -> None:
    text, code = kt_gate(test="0.7110", val="0.6990")
    assert code == "" and "mean -0.00100 over" in text and "mean +0.00100 over" in text, (text, code)
    for shift in ({"test": "0.7111"}, {"test": "0.7089"}, {"val": "0.7011"}, {"val": "0.6989"}):
        text, code = kt_gate(**shift)
        assert "beyond 0.001." in text and "GATE: FAIL (rerun check failed; " in text and code, (shift, text)
    diffs = {s: {k: Decimal(v) for k in ("test AUC", "best validation AUC")}
             for s, v in zip(kt.SOURCES, ("0.01", "-0.01", "0", "0", "0", "0", "0.0071"), strict=True)}
    assert not cx.rerun_check(diffs)[1]


def test_kt_run_checks() -> None:
    cases = [({"lr": "1e-3"}, "expected 0.0001"), ({"nan": True}, "non-finite"), ({"code": 1}, "script error (c4x_assist2017_fromednet"),
             ({"gpu": "Tesla P100-PCIE"}, "does not name a Tesla V100-SXM2")]
    for new, want in cases:
        text, code = kt_gate(lambda root, new=new: write_kt(root, "ednet", cx.KT_NEW, **new))
        assert want in text and "GATE: FAIL (1 runs fail; " in text and code, (want, text)
    text, code = kt_gate(lambda root: write_kt(root, "ednet", cx.KT_RERUN, nan=True))
    assert "rerun check not computed; 6 of 7 reruns usable" in text and code, text

    def no_checkpoint(root: Path) -> None:
        next((root / "ck").glob("*_c4x_assist2017_fromednet_*")).unlink()
    assert "is missing" in kt_gate(no_checkpoint)[0]


def test_kt_unfinished_aborts_and_resubmitted_log_is_used() -> None:
    for exits in ((), (137,), (254,)):
        def cut(root: Path, exits=exits) -> None:
            (root / "logs" / f"{cx.kt_run_type(kt.TARGET, 'ednet', 42)}_1.log").unlink()
            for i, code in enumerate(exits, 2):
                write_kt(root, "ednet", cx.KT_NEW, code=code, job=i)
        text, code = kt_gate(cut)
        assert text == "" and "resubmit its job" in code, (exits, code)

    def resubmitted(root: Path) -> None:
        for code, job in ((137, 1), (0, 2)):
            write_kt(root, "ednet", cx.KT_NEW, code=code, job=job)
    assert kt_gate(resubmitted)[1] == ""

    def twice(root: Path) -> None:
        write_kt(root, "ednet", cx.KT_NEW, job=2)
    assert "2 finished logs of" in kt_gate(twice)[1]


def test_kt_script_errors() -> None:
    def stops(finished: bool, *messages: str):
        def change(root: Path) -> None:
            if not finished:
                (root / "logs" / f"{cx.kt_run_type(kt.TARGET, 'ednet', kt.SEED)}_1.log").unlink()
            for job, x in enumerate(messages, 2):
                kt_stop(root, x, job)
        return change

    text, code = kt_gate(stops(False, STALE))
    assert text == "" and "stopped on an OSError before training" in code and "with RETRY" in code, code
    text, code = kt_gate(stops(True, STALE))
    assert code == "" and "\nGATE: pass" in text and "after an OSError before training: c4x_assist2017_" in text, text
    epoch = "epoch   1  train_loss=0.5000  val_AUC=0.6000"
    for finished in (True, False):
        for bad in (("ValueError: Input contains NaN.",), (STALE, STALE), (f"{epoch}\n{STALE}",), (epoch,)):
            text, code = kt_gate(stops(finished, *bad))
            assert "GATE: FAIL (1 runs fail; " in text and code and "0.6000" not in text, (finished, bad, text)
    assert "| ednet | 1e-4 | FAIL | none |  |  |" in kt_gate(stops(False, "ValueError: x"))[0]


def test_kt_recorded_values_are_pinned_and_complete() -> None:
    def drop(root: Path) -> None:
        rows = (root / "values.tsv").read_text().splitlines()
        (root / "values.tsv").write_text("\n".join(r for r in rows if "\tednet\t" not in r) + "\n")
    assert "has 6 recorded runs" in kt_gate(drop)[1]
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "values.tsv").write_text("x")
        assert "values.tsv md5" in call(Path(td), "kt", "--kt_values", str(Path(td) / "values.tsv"))[1]
        assert (Path(td) / "gate.md").exists() is False


def test_every_imported_module_is_pinned() -> None:
    script = ("import sys; from pathlib import Path; import analysis.paperB_c4x_pilot_gate; root = Path.cwd(); "
              "files = [Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None)]; "
              "print(*[f.relative_to(root).as_posix() for f in files if root in f.parents and f.stat().st_size], "
              "sep='\\n')")
    loaded = subprocess.run([sys.executable, "-c", script], cwd=REPO, env={**os.environ, "PYTHONPATH": "."},
                            capture_output=True, text=True, check=True).stdout.split()
    assert set(loaded) - set(cx.PINNED) == {"analysis/paperB_c4x_pilot_gate.py"}, loaded
    pg.check_pins({REPO / k: v for k, v in cx.PINNED.items()})


def generator_env(d: Path) -> dict:
    env = setup_generator(d)
    (d / "task4" / "b9_lr1.5e-5").mkdir()
    (d / "code" / "scripts" / "finetune_edubert.py").touch()
    (d / "checkpoints").mkdir()
    for s in kt.SOURCES:
        (d / "processed" / s).mkdir(parents=True)
        (d / "checkpoints" / f"edubert_{s}_pretrain_full_encoder.pt").touch()
    (d / "bin" / "nvidia-smi").write_text("#!/bin/bash\necho Tesla V100-SXM2-32GB\n")
    (d / "bin" / "nvidia-smi").chmod(0o755)
    return env


def pass_gate(d: Path, name: str, text: str = "GATE: pass (x)\n") -> None:
    p = d / "code" / "benchmark_final" / "paperB_c4x" / f"pilot_gate_{name}.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def commands(q: Path) -> dict[str, dict[str, str]]:
    out = {}
    for p in q.glob("*.sbatch"):
        for line in p.read_text().splitlines():
            if line.startswith(("run b9x_", "run c4x_")):
                name, *args = shlex.split(line)[1:]
                assert name not in out and len(args) % 2 == 0, line
                out[name] = dict(zip(args[::2], args[1::2], strict=True))
    return out


def clear(q: Path) -> None:
    for p in q.glob("*.sbatch"):
        p.unlink()


def refuses_without_gate(d: Path, env: dict, gen: Path, name: str) -> None:
    assert bash(env, str(gen)).returncode == 2
    other = "kt" if name == "nlp" else "nlp"
    pass_gate(d, other)
    for text in (None, "GATE: FAIL (x)\n"):
        if text:
            pass_gate(d, name, text)
        refused = bash(env, str(gen), "rest")
        assert refused.returncode == 1 and "no passing pilot gate" in refused.stdout, refused
    assert not (d / "q").exists()


def nlp_args(d: Path, name: str) -> dict[str, str]:
    c = {**cx.NLP_GRID, **cx.NLP_RERUNS}[name]
    return {"--model": c.model, "--task": c.task, "--pooling": c.pooling, "--seed": str(c.seed), "--lr": c.rate,
            "--epochs": str(pg.EPOCHS), "--out_dir": str(d / "task4" / name.split("/")[0])}


def kt_args(target: str, source: str, seed: int, rate: str) -> dict[str, str]:
    return {"--processed_dir": f"../processed/{target}", "--init": "pretrained", "--seed": str(seed), "--lr": rate,
            "--encoder_ckpt": f"../checkpoints/edubert_{source}_pretrain_full_encoder.pt", "--n_students": "3000",
            "--epochs": str(kt.EPOCHS)}


def test_nlp_generator_commands_equal_the_gate_grid() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = generator_env(d)
        refuses_without_gate(d, env, NLP_GEN, "nlp")
        assert "wrote 14 sbatch files with 14 runs" in bash(env, str(NLP_GEN), "pilot").stdout
        assert commands(d / "q") == {n: nlp_args(d, n) for n in cx.NLP_PILOT}
        clear(d / "q")
        pass_gate(d, "nlp")
        for name in cx.NLP_PILOT:
            put(d / "task4" / name, {"deterministic": True})
        assert "wrote 70 sbatch files with 203 runs" in bash(env, str(NLP_GEN), "rest").stdout
        assert commands(d / "q") == {n: nlp_args(d, n) for n in cx.NLP_GRID if n not in cx.NLP_PILOT}
        job = d / "q" / "b9x_lr5e-6_rte_roberta-base_mean_s42-1-2.sbatch"
        head = job.read_text().splitlines()[1:9]
        assert head == [f"#SBATCH --job-name={job.name}", "#SBATCH --partition=gpu",
                        "#SBATCH --exclude=c0615,d1020", "#SBATCH --gres=gpu:v100-sxm2:1",
                        "#SBATCH --cpus-per-task=8", "#SBATCH --mem=32G", "#SBATCH --time=04:00:00",
                        f"#SBATCH --output={d}/task4/b9x_lr5e-6/logs/%x_%j.log"], head


def test_nlp_generator_skips_and_stops() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = generator_env(d)
        pass_gate(d, "nlp")
        t4 = d / "task4"
        nlp_stop(t4, nlp_new(seed=1), 1, NAN_LINE)
        nlp_stop(t4, nlp_new(seed=2), 137, "Killed")
        (d / "state" / "running").write_text("b9x_lr5e-6_rte_bert-base-uncased_cls_s42-1-2.sbatch\n")
        first = bash(env, str(NLP_GEN), "rest").stdout
        assert "wrote 69 sbatch files with 206 runs" in first, first
        assert f"do not move them):\n  {nlp_new(seed=1)}\nsubmit with" in first, first
        assert {n for n in commands(d / "q") if "/rte/roberta-base_cls" in n} == {nlp_new(), nlp_new(seed=2)}
        assert "wrote 0 sbatch" in bash(env, str(NLP_GEN), "rest").stdout
        job = d / "q" / "b9x_lr5e-6_rte_roberta-base_mean_s42-1-2.sbatch"
        job.rename(d / "q" / "done" / job.name)
        assert f"to resubmit): {job.name}" in bash(env, str(NLP_GEN), "rest").stdout
        (d / "state" / "fail").touch()
        assert bash(env, str(NLP_GEN), "rest").returncode == 1
        (d / "state" / "fail").unlink()
        no_gpu = bash({**env, "GRES": "a100"}, str(NLP_GEN), "rest")
        assert no_gpu.returncode == 1 and "is not in any gpu GRES" in no_gpu.stdout
        nlp_stop(t4, nlp_new(seed=1), 1, DET_LINE)
        halted = bash(env, str(NLP_GEN), "rest")
        assert halted.returncode == 1 and "until an amendment" in halted.stdout, halted
        (t4 / "b9_lr1.5e-5").rmdir()
        assert "no recorded runs" in bash(env, str(NLP_GEN), "rest").stdout


def test_nlp_job_writes_what_the_gate_reads() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = generator_env(d)
        pass_gate(d, "nlp")
        t4, nogpu, python = d / "task4", d / "state" / "nogpu", d / "bin" / "fakepy"
        bash(env, str(NLP_GEN), "rest")
        job = d / "q" / "b9x_lr5e-6_rte_roberta-base_cls_s42-1-2.sbatch"
        log = t4 / "b9x_lr5e-6" / "logs" / "job_1.log"
        a, b, c = (nlp_new(seed=s) for s in pg.SEEDS)
        put(t4 / a, {"seed": 42})
        put(t4 / b, {"deterministic": True})
        done = bash(env, str(job))
        exits = [x for x in done.stdout.splitlines() if x.startswith("c4x_exit=")]
        assert exits == [f"c4x_exit=0 run={a}", f"c4x_exit=0 run={c}"] and f"skip {b}: complete" in done.stdout, done
        assert (t4 / f"{a}.interrupted_77").exists() and pg.read_run(t4 / a) == {"deterministic": True}
        log.write_text(f"{STALE}\nc4x_exit=1 run={a}\n")
        (t4 / a).unlink()
        out = bash(env, str(job)).stdout
        assert f"skip {a}: stopped on a script error before" in out and "c4x_exit" not in out, out
        out = bash({**env, "RETRY": f"x {a}"}, str(job)).stdout
        assert f"c4x_exit=0 run={a}" in out and f"skip {c}: complete" in out, out
        for code, count in ((3, 2), (137, 0), (127, 2), (128, 0)):
            log.unlink()
            for x in (a, c):
                (t4 / x).unlink(missing_ok=True)
            log.write_text(bash({**env, "FAKE_RC": str(code)}, str(job)).stdout)
            stops = cx.read_stops(t4)
            assert len(stops) == count and all(x[0].text == "ValueError: boom" for x in stops.values()), stops
        log.unlink()
        nogpu.touch()
        out = bash(env, str(job))
        assert out.returncode == 1 and "no run started" in out.stdout and "c4x_exit" not in out.stdout, out
        nogpu.unlink()
        probe, _ = FAKE_PYTHON.split("\n", 1)
        python.write_text(f'#!/bin/bash\n{probe}\ntouch "$STATE/nogpu"\necho "RuntimeError: ECC"\nexit 1\n')
        out = bash(env, str(job))
        assert out.returncode == 1 and out.stdout.count("c4x_exit=254") == 1 == out.stdout.count("c4x_exit="), out
        log.write_text(out.stdout)
        assert cx.read_stops(t4) == {}


def kt_env(d: Path) -> dict:
    env = generator_env(d)
    (d / "bin" / "fakepy").write_text("#!/bin/bash\n" + FAKE_KT_PYTHON)
    return env


def test_kt_generator_commands_equal_the_gate_grid() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = kt_env(d)
        refuses_without_gate(d, env, KT_GEN, "kt")
        assert "wrote 14 sbatch files with 14 runs" in bash(env, str(KT_GEN), "pilot").stdout
        want = {cx.kt_rerun_type(s): kt_args(kt.TARGET, s, kt.SEED, cx.KT_RERUN) for s in kt.SOURCES}
        want |= {cx.kt_run_type(kt.TARGET, s, kt.SEED): kt_args(kt.TARGET, s, kt.SEED, cx.KT_NEW) for s in kt.SOURCES}
        assert commands(d / "q") == want
        clear(d / "q")
        pass_gate(d, "kt")
        assert "wrote 49 sbatch files with 147 runs" in bash(env, str(KT_GEN), "rest").stdout
        assert commands(d / "q") == {n: kt_args(t, s, seed, cx.KT_NEW) for n, (t, s, seed) in KT_GRID.items()}
        for target, limit in (("ednet", "04:00:00"), ("junyi", "02:00:00")):
            job = d / "q" / f"c4x_{target}_fromednet_lr1e-4_n3000_s42-1-2.sbatch"
            head = job.read_text().splitlines()[1:9]
            assert head == [f"#SBATCH --job-name={job.name}", "#SBATCH --partition=gpu",
                            "#SBATCH --exclude=c0615,d1020", "#SBATCH --gres=gpu:v100-sxm2:1",
                            "#SBATCH --cpus-per-task=8", "#SBATCH --mem=24G", f"#SBATCH --time={limit}",
                            f"#SBATCH --output={d}/code/c4x_logs/job_%x_%j.log"], head


def test_kt_generator_skips_and_jobs_log_their_exit() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = kt_env(d)
        pass_gate(d, "kt")
        logs = d / "code" / "c4x_logs"
        logs.mkdir()
        a, b, c = (cx.kt_run_type("junyi", "ednet", s) for s in pg.SEEDS)
        for name, code in ((a, 0), (b, 1), (c, 137)):
            (logs / f"{name}_1.log").write_text(f"x\nrun_exit={code}\n")
        (d / "state" / "running").write_text("c4x_ednet_fromednet_lr1e-4_n3000_s42-1-2.sbatch\n")
        first = bash(env, str(KT_GEN), "rest").stdout
        assert "wrote 48 sbatch files with 142 runs" in first and f"do not move them):\n{logs}/{b}_1.log\n" in first
        got = commands(d / "q")
        assert c in got and not {a, b} & set(got)
        assert "wrote 0 sbatch" in bash(env, str(KT_GEN), "rest").stdout
        job = d / "q" / "c4x_junyi_fromjunyi_lr1e-4_n3000_s42-1-2.sbatch"
        x, y, z = (cx.kt_run_type("junyi", "junyi", s) for s in pg.SEEDS)
        (logs / f"{y}_5.log").write_text("run_exit=0\n")
        out = bash(env, str(job))
        assert out.returncode == 0 and f"skip {y}: finished before" in out.stdout and f"{x} exit 0" in out.stdout, out
        text = (logs / f"{x}_77.log").read_text()
        assert text.startswith("node=") and f"\n{cx.GPU}" not in text and cx.GPU in text.splitlines()[0], text
        assert f"--run_type {x}\n" in text and cx.KT_EXIT.search(text)[1] == "0" and cx.SECONDS.search(text), text
        assert cx.kt_logs(logs, x) == (logs / f"{x}_77.log", []) and (logs / f"{z}_77.log").exists()
        for code, found in ((1, "1"), (127, "127"), (128, None), (137, None)):
            (logs / f"{x}_77.log").unlink()
            (logs / f"{z}_77.log").unlink()
            bash({**env, "FAKE_RC": str(code)}, str(job))
            m = cx.KT_EXIT.search((logs / f"{x}_77.log").read_text())
            assert (m and m[1]) == found, (code, m)
        (logs / f"{x}_77.log").unlink()
        (logs / f"{x}_6.log").write_text(f"{STALE}\nrun_exit=1\n")
        out = bash(env, str(job))
        assert f"skip {x}: stopped on a script error before" in out.stdout, out
        assert not (logs / f"{x}_77.log").exists()
        out = bash({**env, "RETRY": f"{x} y"}, str(job))
        assert f"{x} exit 0" in out.stdout and cx.kt_logs(logs, x)[0].name == f"{x}_77.log", out
        for name in (f"{x}_6.log", f"{x}_77.log"):
            (logs / name).unlink()
        (d / "state" / "dies").touch()
        out = bash({**env, "FAKE_RC": "1"}, str(job))
        assert out.returncode == 1 and "node fault" in out.stdout, out
        assert (logs / f"{x}_77.log").read_text().endswith("run_exit=254\n")
        out = bash(env, str(job))
        assert out.returncode == 1 and "no run started" in out.stdout, out
        job.rename(d / "q" / "done" / job.name)
        assert f"to resubmit): {job.name}" in bash(env, str(KT_GEN), "rest").stdout
        (d / "state" / "fail").touch()
        assert bash(env, str(KT_GEN), "rest").returncode == 1
        (d / "state" / "fail").unlink()
        (d / "checkpoints" / "edubert_ednet_pretrain_full_encoder.pt").unlink()
        assert "missing encoder" in bash(env, str(KT_GEN), "rest").stdout


if __name__ == "__main__":
    run_tests(globals())
