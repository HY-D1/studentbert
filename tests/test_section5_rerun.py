from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import numpy as np

from analysis import section5_rerun as sr

REPO = Path(__file__).resolve().parents[1]
GEN = Path(os.environ.get("SECTION5_GEN", REPO / "slurm" / "generators" / "gen_section5_rerun.sh"))
BASE = {"full": "0.6900", "skill_only": "0.6800", "correct_only": "0.6700", "scratch": "0.6600"}
STUBS = {"squeue": '[ -e "$STATE/fail" ] && exit 1\ncat "$STATE/running" 2>/dev/null\nexit 0\n',
         "sinfo": "echo gpu:v100-sxm2:4\n", "nvidia-smi": "echo Tesla V100-SXM2-32GB\n",
         "md5sum": 'echo "feed  $1"\n', "hostname": "echo node1\n"}
FAKE_PYTHON = 'shift 2\necho "args: $*"\nexit "${FAKE_RC:-0}"\n'
TOTALS = {1: 5, 2: 15, 3: 30, 4: 600, 5: 700, 6: 45, 7: 90, 8: 200}
SPLIT_IDS = {"train": [1, 2, 3, 4, 5, 6], "val": [7], "test": [8]}


def auc_for(name: str) -> str:
    m = re.match(r"s5r_(.+)_([kn]\d+)_seed(\d+)", name)
    cond, cell, seed = m[1], m[2], sr.SEEDS.index(m[3])
    v = Decimal(BASE[cond]) + Decimal("0.0010") * seed
    if cond == "correct_only" and cell in ("k10", "k20", "k40", "k80", "k160", "k320", "n2"):
        v += Decimal("0.0200") + Decimal("0.0001") * seed
    if cell == "k512" and cond in ("full", "skill_only"):
        v += Decimal("0.0300")
    return str(v)


def log_text(name: str, run: sr.Run, auc: str) -> str:
    init = "pretrained" if run.cond in sr.ENCODERS else "scratch"
    seed = re.search(r"_seed(\d+)", name)[1]
    lines = ["node=d1 gpu=Tesla V100-SXM2-32GB"]
    if init == "pretrained":
        lines.append(f"encoder_md5={sr.ENCODERS[run.cond][1]}")
    lines += [sr.DET_LINE, f"args: {run.args}",
              f"device=cuda  num_skills=102  run=edubert_assist2017_{name}  init={init}  "
              f"train_students={run.learners}  seed={seed}"]
    if init == "pretrained":
        lines += [f"loaded 79/82 tensors from ../checkpoints/{sr.ENCODERS[run.cond][0]} (epoch 30, mlm 1.0)",
                  "  skipped 3 vocab-specific tensors (cross-dataset): ['skill_emb.weight', "
                  "'skill_head.bias', 'skill_head.weight']"]
    lines += [f"epoch {e:3d}  train_loss=0.5000  val_AUC=0.7000" for e in range(1, run.epochs + 1)]
    lines += ["", f"=== EduBERT-KT (edubert_assist2017_{name}, init={init}) ===",
              f"train students : {run.learners}", "best val AUC   : 0.7000", f"test AUC       : {auc}",
              "test ECE       : 0.0500", "run_seconds=60", "run_exit=0"]
    return "\n".join(lines) + "\n"


def make_inputs(t: Path) -> dict:
    for sub in ("data", "ckpt", "logs"):
        (t / sub).mkdir()
    size = sum(TOTALS.values())
    np.savez(t / "data" / "sequences.npz", student_ids=np.array(list(TOTALS)),
             offsets=np.cumsum([0, *TOTALS.values()]), skill=np.zeros(size), correct=np.zeros(size),
             time_bin=np.zeros(size))
    (t / "data" / "splits.json").write_text(json.dumps(SPLIT_IDS))
    for name, _ in sr.ENCODERS.values():
        (t / "ckpt" / name).write_text(name)
    return {"INPUTS": {n: sr.md5(t / "data" / n) for n in sr.INPUTS},
            "ENCODERS": {c: (n, sr.md5(t / "ckpt" / n)) for c, (n, _) in sr.ENCODERS.items()},
            "LEARNERS": 6, "SIZES": {2: (660, 10), 4: (220, 40)},
            "KEPT": {k: sum(min(TOTALS[i], k) for i in SPLIT_IDS["train"]) for k in sr.KS}}


@contextlib.contextmanager
def small_world(t: Path):
    new = make_inputs(t)
    saved = {k: getattr(sr, k) for k in new}
    for k, v in new.items():
        setattr(sr, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(sr, k, v)


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        assert str(e).startswith("ABORT"), e
        return str(e)
    raise AssertionError("expected an abort")


def report(stage: str, change=None) -> str:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        with small_world(t):
            texts = {f"{n}_{100 + i}.log": log_text(n, r, auc_for(n))
                     for i, (n, r) in enumerate(sr.expected(stage).items())}
            if change:
                change(texts)
            for name, text in texts.items():
                (t / "logs" / name).write_text(text)
            args = ["--stage", stage, "--logs", str(t / "logs"), "--data", str(t / "data"), "--checkpoints",
                    str(t / "ckpt"), "--results", str(REPO / "RESULTS.md"), "--out", str(t / "r.md"),
                    "--code_root", str(REPO)]
            with contextlib.redirect_stdout(io.StringIO()):
                sr.main(args)
            assert "exists; write to a new --out" in aborts(lambda: sr.main(args))
            return (t / "r.md").read_text()


def key_of(texts: dict, run: str) -> str:
    return next(k for k in texts if re.fullmatch(rf"{run}_\d+\.log", k))


def edit(run: str, old: str, new: str):
    def change(texts: dict) -> None:
        key = key_of(texts, run)
        assert old in texts[key], (run, old)
        texts[key] = texts[key].replace(old, new)
    return change


def stop_with_error(run: str):
    def change(texts: dict) -> None:
        key = key_of(texts, run)
        texts[key] = "\n".join([*texts[key].splitlines()[:4], "RuntimeError: x", "run_exit=1"]) + "\n"
    return change


def test_run_list() -> None:
    assert len(sr.expected("pilot")) == 4
    runs = sr.expected("all")
    assert len(runs) == 218
    r = runs["s5r_correct_only_n36_seed5"]
    assert (r.epochs, r.learners) == (660, 36)
    assert "--max_seq_len 512 --n_students 36 --epochs 660 --model_max_len 512 --seed 5" in r.args
    assert sum("--model_max_len 512" in x.args for x in runs.values()) == 218


def test_pilot_pass_and_fail() -> None:
    assert "- Outcome 1: pass, both pairs identical." in report("pilot")
    line = "epoch   7  train_loss=0.5000  val_AUC=0.7000"
    for other in (line.replace("0.7000", "0.7001"), line.replace("0.5000", "0.5001")):
        text = report("pilot", edit("s5r_full_k10_seed42_rep2", line, other))
        assert "- Outcome 1: FAIL" in text and "| 29 of 30 |" in text


def test_pilot_script_error_fails_the_gate() -> None:
    text = report("pilot", stop_with_error("s5r_full_k10_seed42_rep2"))
    assert "- Outcome 1: FAIL" in text and "stopped on a script error" in text


def test_full_report_values() -> None:
    text = report("all")
    assert "| D(K = 10) | +0.0103 | [" in text
    assert "| D(K = 512) | -0.0400 | [-0.0400, -0.0400] | 0 of 6 | wholly below zero |" in text
    assert "- Outcome 2: Holds with the table kept." in text
    assert "- Outcome 3: the recorded bracket (between K = 320 and 512) holds." in text
    assert "| full | +0.0300 | [+0.0300, +0.0300] | 6 of 6 | wholly above zero | holds |" in text
    assert "this reduction also gives the correctness-driven order; the order at K = 10 cannot" in text
    assert "the smaller quantity alone does not produce the order seen at K = 40" in text
    assert "| all learners | 55 |" in text
    assert "| D(10) - D(512) | +0.0503 | [" in text
    assert "| 2 | +0.0503 | [" in text and "| 4 | +0.0300 | [+0.0300, +0.0300] | 6 of 6 |\n" in text
    assert "| 10 | full | +0.0300 | [+0.0300, +0.0300] | 6 of 6 |" in text
    assert "| 512 | correct_only | +0.0100 | [+0.0100, +0.0100] | 6 of 6 |" in text
    for n in (2, 4):
        drawn = [sum(min(TOTALS[SPLIT_IDS["train"][i]], 512)
                     for i in np.random.default_rng(int(s)).permutation(6)[:n]) for s in sr.SEEDS]
        assert f"| {n} | " + " | ".join(map(str, drawn)) + " | " in text, (n, drawn)
    assert "| 10 | +0.0568 | +0.0463 | +0.0445 | +0.0278 |" in text, text


def test_reading_rules() -> None:
    a, b, z, no = "above", "below", "spans", "not read"
    assert sr.flip_reading(a, b) == "Holds with the table kept"
    for pair in ((b, b), (a, a), (z, a), (b, z)):
        assert sr.flip_reading(*pair) == "Not supported with the table kept", pair
    for pair in ((a, z), (z, b), (z, z)):
        assert sr.flip_reading(*pair) == "inconclusive", pair
    assert sr.flip_reading(a, no) == sr.NOT_READ

    def bracket(*s: str) -> str:
        return sr.bracket_reading(dict(zip(sr.KS, s, strict=True)))

    assert bracket(a, z, a, z, z, z, b).endswith("between K = 40 and 512")
    assert bracket(a, z, a, z, b, b, b).endswith("between K = 40 and 160")
    assert bracket(b, z, z, z, z, z, a).endswith("no bracket exists")
    assert bracket(z, z, z, z, z, z, b).endswith("no bracket exists")
    assert bracket(b, z, z, z, z, a, b).endswith(") holds")
    assert bracket(a, no, z, z, z, a, b).endswith(") holds")
    assert bracket(no, z, a, z, z, z, b).endswith("between K = 40 and 512")
    for unread in ((z, z, a, z, no, z, b), (no, z, z, z, z, z, b), (z, z, a, z, z, no, b), (z, z, z, z, z, a, no)):
        assert bracket(*unread) == sr.NOT_READ, unread
    assert sr.quantity_reading(z, b, 10).startswith("no reading")
    assert sr.quantity_reading(a, z, 10) == "inconclusive"
    assert sr.quantity_reading(a, no, 10) == sr.NOT_READ
    assert [sr.gain_reading(s) for s in (a, b, z)] == ["holds", "contradicted", "inconclusive"]


def test_exact_ties_span_zero_and_print_plus() -> None:
    assert sr.where([Decimal("0.0000")] * 6) == "spans"
    assert sr.where([Decimal("0.0001"), Decimal("-0.0001")] * 3) == "spans"
    assert sr.signed(Decimal("-0.00001")) == "+0.0000"


def test_failed_cell_is_not_read_and_killed_logs_are_listed() -> None:
    def change(texts: dict) -> None:
        stop_with_error("s5r_correct_only_k10_seed3")(texts)
        texts["s5r_full_k20_seed1_9.log"] = "node=d1\n"
        texts["s5r_full_k20_seed2_9.log"] = "node=d1\nrun_exit=137\n"
    text = report("all", change)
    assert "| 10 | not read | not read | not read | not read (a run stopped" in text
    assert f"- Outcome 2: {sr.NOT_READ}." in text
    assert "- Outcome 3: the recorded bracket (between K = 320 and 512) holds." in text
    assert text.count("killed before the end, resubmitted, not used") == 2
    assert "| K = 10 | correct_only | 0.6900 |" in text and "| error |" in text


def test_log_problems_abort() -> None:
    k10 = "s5r_full_k10_seed1"
    cases = [(edit(k10, "V100-SXM2-32GB", "A100"), "does not name"),
             (edit(k10, "deterministic=True", "deterministic=False"), "no line"),
             (edit(k10, "--model_max_len 512", "--model_max_len 10"), "args"),
             (edit(k10, "encoder_md5=", "encoder_md5=0"), "encoder_md5"),
             (edit(k10, "device=cuda", "device=cpu"), "device line"),
             (edit(k10, "epoch  30", "epoch  31"), "epoch lines"),
             (edit(k10, "'skill_emb.weight'", "'pos_emb.weight'"), "shared tensors"),
             (edit(k10, "run_exit=0", "run_exit=137"), "0 logs of a finished run"),
             (edit(k10, "test AUC       : ", "x"), "0 test AUC"),
             (lambda t: t.update({f"{k10}_9.log": t[key_of(t, k10)]}), "2 logs of a finished run"),
             (lambda t: t.update({"s5r_other_k10_seed1_9.log": ""}), "unexpected log")]
    for change, want in cases:
        msg = aborts(lambda c=change: report("all", c))
        assert want in msg, (want, msg)


def test_encoders_must_be_pinned() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        with small_world(t):
            sr.ENCODERS["full"] = (sr.ENCODERS["full"][0], "UNPINNED")
            assert "pinned UNPINNED" in aborts(lambda: sr.check_pins(REPO, t / "data", t / "ckpt"))


def test_recorded_table() -> None:
    rec = sr.recorded(REPO / "RESULTS.md")
    assert len(rec) == 28
    assert rec[("full", 10)] == Decimal("0.6357") and rec[("scratch", 512)] == Decimal("0.6675")


def setup_generator(d: Path) -> dict:
    code = d / "code"
    for sub in (code / "scripts", d / "processed" / "assist2017", d / "checkpoints", d / "bin", d / "state"):
        sub.mkdir(parents=True)
    (code / "scripts" / "finetune_edubert_det.py").touch()
    for name, _ in sr.ENCODERS.values():
        (d / "checkpoints" / name).touch()
    for name, body in (STUBS | {"fakepy": FAKE_PYTHON}).items():
        (d / "bin" / name).write_text("#!/bin/sh\n" + body)
        (d / "bin" / name).chmod(0o755)
    return {**os.environ, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(d / "state"), "USER": "me",
            "CODE": str(code), "PY": str(d / "bin" / "fakepy"), "Q": str(d / "q"), "SLURM_JOB_ID": "77"}


def bash(env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", *args], env=env, capture_output=True, text=True)


def pass_pilot(d: Path, text: str = "- Outcome 1: pass, both pairs identical.\n") -> None:
    p = d / "code" / "benchmark_final" / "section5_rerun" / "pilot.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def commands(q: Path) -> dict[str, list[str]]:
    out = {}
    for p in q.glob("*.sbatch"):
        for line in p.read_text().splitlines():
            if line.startswith("run s5r_"):
                name, *args = shlex.split(line)[1:]
                assert name not in out, name
                out[name] = [*args, "--run_type", name]
    return out


def options(args: list[str]) -> dict[str, str]:
    assert len(args) % 2 == 0, args
    return dict(zip(args[::2], args[1::2], strict=True))


def test_generator_commands_equal_the_analysis() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        gate = bash(env, str(GEN), "rest")
        assert gate.returncode == 1 and "no passing pilot" in gate.stdout, gate
        pass_pilot(d, "- Outcome 1: FAIL, nothing else is generated until an amendment.\n")
        assert bash(env, str(GEN), "rest").returncode == 1
        assert "wrote 4 sbatch" in bash(env, str(GEN), "pilot").stdout
        got = commands(d / "q")
        for p in (d / "q").glob("*.sbatch"):
            p.unlink()
        pass_pilot(d)
        assert "wrote 36 sbatch" in bash(env, str(GEN), "rest").stdout
        rest = commands(d / "q")
        assert len(got) == 4 and len(rest) == 216
        want = {n: options(shlex.split(r.args)) for n, r in sr.expected("all").items()}
        assert {n: options(a) for n, a in (got | rest).items()} == want


def test_job_args_line_equals_the_analysis() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        bash(env, str(GEN), "pilot")
        name = "s5r_skill_only_k512_seed42_rep2"
        bash(env, str(d / "q" / f"{name}.sbatch"))
        lines = (d / "code" / "section5_logs" / f"{name}_77.log").read_text().splitlines()
        assert lines[2] == f"args: {sr.expected('pilot')[name].args}", lines


def test_generator_skips_and_job_logs() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        pass_pilot(d)
        logs = d / "code" / "section5_logs"
        logs.mkdir()
        for run, code in (("seed42_rep2", 0), ("seed1", 0), ("seed2", 1), ("seed3", 137)):
            (logs / f"s5r_full_k10_{run}_1.log").write_text(f"run_exit={code}\n")
        (d / "state" / "running").write_text("s5r_scratch_n36.sbatch\n")
        assert "wrote 35 sbatch" in bash(env, str(GEN), "rest").stdout
        assert "wrote 0 sbatch" in bash(env, str(GEN), "rest").stdout
        job = d / "q" / "s5r_full_k10.sbatch"
        out = bash(env, str(job))
        assert out.returncode == 0 and "skip s5r_full_k10_seed1:" in out.stdout, out
        assert "skip s5r_full_k10_seed2:" in out.stdout
        ran = sorted(p.name for p in logs.glob("s5r_full_k10_*_77.log"))
        assert ran == [f"s5r_full_k10_seed{s}_77.log" for s in ("3", "42", "4", "5")], ran
        lines = (logs / "s5r_full_k10_seed42_77.log").read_text().splitlines()
        assert lines[:2] == ["node=node1 gpu=Tesla V100-SXM2-32GB", "encoder_md5=feed"], lines
        assert lines[-1] == "run_exit=0" and lines[-2].startswith("run_seconds="), lines
        job.rename(d / "q" / "done" / job.name)
        assert "wrote 0 sbatch" in bash(env, str(GEN), "rest").stdout
        (logs / "s5r_full_k10_seed4_77.log").unlink()
        assert "resubmit): s5r_full_k10.sbatch" in bash(env, str(GEN), "rest").stdout
        bash({**env, "FAKE_RC": "3"}, str(d / "q" / "s5r_scratch_k20.sbatch"))
        text = (logs / "s5r_scratch_k20_seed42_77.log").read_text()
        assert text.endswith("run_exit=3\n") and "encoder_md5" not in text
        (d / "state" / "fail").touch()
        assert bash(env, str(GEN), "rest").returncode == 1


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
