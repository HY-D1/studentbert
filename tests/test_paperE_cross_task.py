from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
import subprocess
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

from analysis import paperE_cross_task as ct

REPO = Path(__file__).resolve().parents[1]
GEN = Path(os.environ.get("PAPERE_GRID_GEN", REPO / "slurm" / "generators" / "gen_paperE_dropout_grid.sh"))
STUBS = {"squeue": '[ -e "$STATE/fail" ] && exit 1\ncat "$STATE/running" 2>/dev/null\nexit 0\n',
         "sinfo": "echo gpu:v100-sxm2:4\n", "nvidia-smi": "echo Tesla V100-SXM2-32GB\n", "hostname": "echo node1\n"}
FAKE_PYTHON = '[ "$1" = -c ] && { [ ! -e "$STATE/nogpu" ]; exit; }\nshift 2\necho "ran: $*"\nexit "${FAKE_RC:-0}"\n'
SHIFT = {"scratch": "0", "assist2017": "0.0100", "ednet": "0.0300", "junyi": "-0.0200"}
SPEC = ct.grid()


def recorded_1513() -> dict[str, str]:
    lines = ct.span((REPO / "RESULTS.md").read_text().splitlines(), "### 15.13 ", "### 15.14 ")
    out = {}
    for name, run in SPEC.items():
        if run.reused:
            cond = ct.condition(run.target, run.source)
            assist = run.target == "assist2017"
            order = ct.OLD_SEEDS if assist else ("1", "2", "3", "4", "5", "6", "7", "42")
            cells = ct.row(lines, f"| {run.k} | {cond} |" if assist else f"| {cond} | {run.k} |")
            out[name] = cells[2 + order.index(run.seed)]
    return out


OLD = recorded_1513()


def auc_for(run: ct.Run) -> str:
    seed = ct.seeds_of(run.target).index(run.seed)
    return str(Decimal("0.7000") + Decimal(SHIFT[run.source]) + Decimal("0.0010") * seed)


def log_text(name: str, run: ct.Run, auc: str, new: bool) -> str:
    init = "scratch" if run.source == "scratch" else "pretrained"
    lines = ["node=d1 gpu=Tesla V100-SXM2-32GB", f"args: {ct.arguments(name, run)}"] if new else []
    lines += [ct.DET_LINE, f"device=cuda  task=dropout  num_skills=9  run=edubert_{run.target}_{name}  init={init}  "
              f"seed={run.seed}"]
    if init == "pretrained":
        lines.append(f"loaded 74/79 encoder tensors from ../checkpoints/edubert_{run.source}_pretrain_full_encoder.pt")
    if run.target != "assist2017":
        lines.append(f"[dropout] WARNING: {ct.NSTUD} by the dropout task")
    lines += [f"epoch {e:3d}  loss=0.5000  val_AUC={'0.5100' if e == 1 else '0.7000'}" for e in range(1, ct.EPOCHS[run.target] + 1)]
    lines += ["", f"=== dropout (edubert_{run.target}_{name}, init={init}) ===", f"test AUC          : {auc}"]
    lines += ["run_seconds=60", "run_exit=0"] if new else []
    return "\n".join(lines) + "\n"


def junyi_logs() -> dict[str, str]:
    out = {}
    for k in ct.KS:
        lines = []
        for s in ct.OLD_SEEDS:
            for src in ("scratch", *ct.SOURCES):
                name = f"edubert_junyi_drop_junyi_{ct.condition('junyi', src)}_k{k}_n3000_seed{s}"
                auc = Decimal(auc_for(ct.Run("junyi", src, k, s, False))) - (Decimal("0.0004") if k == 10 else 0)
                init = "scratch" if src == "scratch" else "pretrained"
                lines += ["", f"=== dropout ({name}, init={init}) ===", f"test AUC          : {auc}"]
        out[f"w6_drop_junyi_k{k}_80.log"] = "\n".join(lines) + "\n"
    return out


def next_skill_logs() -> dict[str, str]:
    out = {}
    for t in ct.TARGETS:
        for src in ("scratch", *ct.SOURCES):
            cond = "scratch" if src == "scratch" else "indomain" if src == t else f"from{ct.SHORT[src]}"
            init = "scratch" if src == "scratch" else "pretrained"
            for i, s in enumerate(ct.SEEDS):
                stem = f"ns_{ct.SHORT[t]}_{cond}_n3000_seed{s}"
                top = Decimal("0.4000") + (Decimal("0.0200") if src != "scratch" else 0) + Decimal("0.0010") * i
                macro = Decimal("0.3000") - (Decimal("0.0100") if src == "junyi" else 0)
                out[f"{stem}_90.log"] = (
                    f"\n=== next_skill (edubert_{t}_{stem}, init={init}) ===\ntest top-1 acc    : {top}\n"
                    f"test top-5 acc    : 0.9000\ntest macro-OVR AUC: {top}  (over 9 classes)\n"
                    f"test macro-top1   : {macro}  (over 9 classes)\ntest top-1 acc  (excl): 0.1000\n"
                    "test macro-top1 (excl): 0.1000  (over 8 classes)\n")
    return out


@contextlib.contextmanager
def small_world(t: Path, loose: bool):
    for sub in ("data", "ckpt", "logs", "old", "rec"):
        (t / sub).mkdir()
    for rel in ct.INPUTS:
        (t / "data" / rel).parent.mkdir(exist_ok=True)
        (t / "data" / rel).write_text(rel)
    for s in ct.ENCODERS:
        (t / "ckpt" / f"edubert_{s}_pretrain_full_encoder.pt").write_text(s)
    new = {"INPUTS": {r: ct.md5(t / "data" / r) for r in ct.INPUTS},
           "ENCODERS": {s: ct.md5(t / "ckpt" / f"edubert_{s}_pretrain_full_encoder.pt") for s in ct.ENCODERS},
           "TOLERANCE": Decimal(9) if loose else ct.TOLERANCE}
    saved = {k: getattr(ct, k) for k in new}
    for k, v in new.items():
        setattr(ct, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(ct, k, v)


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        assert str(e).startswith("ABORT"), e
        return str(e)
    raise AssertionError("expected an abort")


def report(stage: str, change=None, loose: bool = True) -> str:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        with small_world(t, loose):
            texts = {f"logs/{n}_7.log": log_text(n, SPEC[old], OLD[old], True) for n, old in ct.CHECKS.items()}
            texts |= {f"old/{n}_5.log": log_text(n, r, OLD[n], False) for n, r in SPEC.items() if r.reused}
            if stage == "all":
                texts |= {f"logs/{n}_7.log": log_text(n, r, auc_for(r), True)
                          for n, r in SPEC.items() if not r.reused}
                texts |= {f"rec/{n}": x for n, x in (junyi_logs() | next_skill_logs()).items()}
            if change:
                change(texts)
            for name, text in texts.items():
                (t / name).write_text(text)
            args = ["--stage", stage, "--logs", str(t / "logs"), "--reused_logs", str(t / "old"), "--recorded_logs",
                    str(t / "rec"), "--data", str(t / "data"), "--checkpoints", str(t / "ckpt"), "--results",
                    str(REPO / "RESULTS.md"), "--out", str(t / "r.md"), "--code_root", str(REPO)]
            with contextlib.redirect_stdout(io.StringIO()):
                ct.main(args)
            assert "exists; write to a new --out" in aborts(lambda: ct.main(args))
            return (t / "r.md").read_text()


def edit(key: str, old: str, new: str):
    def change(texts: dict) -> None:
        assert old in texts[key], (key, old)
        texts[key] = texts[key].replace(old, new)
    return change


def stop_with_error(key: str):
    def change(texts: dict) -> None:
        texts[key] = "\n".join([*texts[key].splitlines()[:4], "RuntimeError: x", "run_exit=1"]) + "\n"
    return change


JUNYI = "logs/det_drop_junyi_fromednet_k5_n3000_seed3_7.log"
CHECK = "logs/det_re_indomain_dropout_k5_seed42_7.log"


def test_grid_counts() -> None:
    assert len(SPEC) == 160
    new = [r for r in SPEC.values() if not r.reused]
    assert len(new) == 104
    assert [sum(r.target == t for r in new) for t in ct.TARGETS] == [24, 32, 48]
    assert len(OLD) == 56


def test_recorded_signs() -> None:
    signs = {task: [ct.SIGN[ct.side(r.lo, r.hi)] for r in ct.recorded_gains(REPO / "RESULTS.md", task).values()]
             for task in ("KT", "next-skill")}
    assert [signs["KT"].count(s) for s in "+0-"] == [7, 1, 1], signs
    assert signs["next-skill"] == ["+"] * 9, signs
    kt = ct.recorded_gains(REPO / "RESULTS.md", "KT")
    assert kt[("junyi", "assist2017")].hi < 0 and kt[("ednet", "assist2017")].lo < 0 < kt[("ednet", "assist2017")].hi


def test_reuse_check() -> None:
    text = report("check")
    assert "- Reuse check: pass, both runs identical" in text and "New runs: 2 in" in text
    line = "epoch   7  loss=0.5000  val_AUC=0.7000"
    text = report("check", edit(CHECK, line, line.replace("0.7000", "0.7001")))
    assert "- Reuse check: FAIL" in text and "| 29 of 30 |" in text
    assert "- Reuse check: pass" in report("check", edit(CHECK, line, line.replace("0.5000", "0.5001")))
    auc = OLD["det_indomain_dropout_k5_seed42"]
    assert "- Reuse check: FAIL" in report("check", edit(CHECK, f"test AUC          : {auc}",
                                                         "test AUC          : 0.1234"))
    text = report("check", stop_with_error(CHECK))
    assert "- Reuse check: FAIL" in text and "stopped on a script error" in text


def test_full_report_values() -> None:
    text = report("all")
    assert "| junyi to junyi (in-domain) | 5 | -0.0200 | [-0.0200, -0.0200] | 0 of 6 | wholly below zero |" in text
    assert "| ednet to junyi | 10 | +0.0300 | [+0.0300, +0.0300] | 6 of 6 | wholly above zero |" in text
    assert "| ednet to ednet (in-domain) | 5 | +0.0568 | [-0.0104, +0.1265] | 3 of 6 |" in text
    assert "| ednet to ednet (in-domain) | 5 | +0.0898 | [+0.0215, +0.1593] | 5 of 8 | wholly above zero |" in text
    assert "| ednet to junyi | + | + | + | + | + | same direction |" in text
    assert "| assist2017 to junyi | - | + | + | + | + | opposite |" in text
    assert "| ednet to ednet (in-domain) | + | + | 0 | " in text
    assert "- Of 9 pairs: 2 same direction, 3 opposite, 4 not settled." in text
    assert "all seeds share the sign): 10 of 18." in text
    assert "| junyi | ednet - assist2017 | 5 | +0.0200 | [+0.0200, +0.0200] | 6 of 6 | carries |" in text
    assert "| ednet | junyi - assist2017 | 5 | -0.0300 | [-0.0300, -0.0300] | 0 of 6 | reversed |" in text
    assert "| assist2017 | ednet - junyi | 5 | +0.0157 | [-0.0177, +0.0438] | 4 of 6 | inconclusive |" in text
    for row in ("| assist2017 | 0 | 3 | 3 | 0 | 0 | 3 |", "| ednet | 3 | 0 | 2 | 0 | 2 | 1 |",
                "| junyi | 1 | 2 | 2 | 0 | 0 | 3 |", "| ednet | 5 | scratch | 2 (seed 6, 7) | 0 | 8 |",
                "| junyi to ednet | + | - | + | + | + | opposite |"):
        assert f"{row}\n" in text, row
    assert "- Of 9 pairs: 0 same direction, 4 opposite, 5 not settled." in text
    assert "| ednet > assist2017 > junyi | ednet > assist2017 > junyi |" in text
    assert "| 5 | fromednet | +0.0000 | +0.0000 | +0.0000 |" in text
    assert "| 10 | fromednet | +0.0004 | +0.0004 | +0.0004 |" in text
    assert "- Equal at 4 dp: 12 of 24; largest absolute difference 0.0004." in text
    assert "| top-1 | ednet to junyi | +0.0200 | [+0.0200, +0.0200] | 6 of 6 | wholly above zero |" in text
    assert "| macro-top-1 | junyi to ednet | -0.0100 | [-0.0100, -0.0100] | 0 of 6 | wholly below zero |" in text
    assert "GPU time of the completed new runs: 6360 seconds." in text
    assert "| junyi | 5 | scratch | 0.7000 | 0.7010 | 0.7020 | 0.7030 | 0.7040 | 0.7050 | n/a | n/a | 0.7025 |" in text
    assert len(re.findall(r"\d\*", text)) == 56
    primary = text.split("## Outcome 1")[1].split("Secondary, EdNet")[0]
    counts = [int(x) for x in re.search(r"(\d+) wholly above zero, (\d+) wholly below, (\d+) inconclusive, "
                                        r"(\d+) not read", primary).groups()]
    assert sum(counts) == 18 and counts == [primary.count(f"| {w} |") for w in
                                            ("wholly above zero", "wholly below zero", "spans zero (inconclusive)")] + [0], counts


def test_collapse_counts() -> None:
    def change(texts: dict) -> None:
        edit(JUNYI, "test AUC          : 0.7330", "test AUC          : 0.5200")(texts)
        key = JUNYI.replace("seed3", "seed4")
        texts[key] = texts[key].replace("val_AUC=0.7000", "val_AUC=0.5200")
        first, rest = texts[JUNYI].split("val_AUC=0.7000", 1)
        texts[JUNYI] = first + "val_AUC=0.7000" + rest.replace("val_AUC=0.7000", "val_AUC=0.5000")
    text = report("all", change)
    assert "| junyi | 5 | fromednet | 1 (seed 3) | 1 (seed 4) | 6 |" in text


def test_reading_rules() -> None:
    assert ct.both_signs("+", "+") == "+" and ct.both_signs("-", "-") == "-"
    for pair in (("+", "0"), ("+", "-"), ("0", "0")):
        assert ct.both_signs(*pair) == "0", pair
    assert ct.both_signs("+", "not read") == "not read"
    assert ct.both_signs("0", "not read") == ct.both_signs("not read", "0") == "0"
    cases = {("+", "+", "+"): "same direction", ("-", "-", "-"): "same direction", ("+", "-", "0"): "opposite",
             ("0", "0", "0"): "not settled", ("+", "+", "0"): "not settled", ("-", "+", "not read"): "opposite",
             ("+", "+", "not read"): ct.NOT_READ}
    for signs, want in cases.items():
        assert ct.consistency(list(signs)) == want, signs
    one, two = Decimal(1), Decimal(2)
    assert ct.ranking({"ednet": one, "junyi": two, "assist2017": one}) == "junyi > ednet = assist2017"
    a = {"ednet": two, "junyi": one, "assist2017": one}
    b = {"ednet": two, "junyi": one, "assist2017": Decimal(0)}
    assert ct.same_order(a, b) == 2 and ct.same_order(b, b) == 3


def test_strict_count_drops_a_mixed_contrast() -> None:
    base = int(re.search(r"share the sign\): (\d+) of 18", report("all"))[1])
    text = report("all", edit(JUNYI, "test AUC          : 0.7330", "test AUC          : 0.7029"))
    assert "| ednet to junyi | 5 | +0.0250 | [" in text and "| 5 of 6 | wholly above zero |" in text
    assert f"share the sign): {base - 1} of 18" in text


def test_failed_run_is_not_read_and_killed_logs_are_listed() -> None:
    def change(texts: dict) -> None:
        stop_with_error(JUNYI)(texts)
        texts["logs/det_drop_junyi_scratch_k10_n3000_seed1_3.log"] = "node=d1\n"
        texts["logs/det_drop_junyi_scratch_k10_n3000_seed2_3.log"] = "node=d1\nrun_exit=137\n"
    text = report("all", change)
    assert "| ednet to junyi | 5 | not read | not read | not read | not read" in text
    assert f"| ednet to junyi | + | + | not read | + | not read | {ct.NOT_READ} |" in text
    assert "| junyi | ednet - assist2017 | 5 | not read" in text
    assert "1 not read." in text and text.count("killed before the end, resubmitted, not used") == 2


def test_log_problems_abort() -> None:
    k = JUNYI
    old = "old/det_indomain_dropout_k5_seed42_5.log"
    ns = "rec/ns_ednet_scratch_n3000_seed4_90.log"
    cases = [(edit(k, "V100-SXM2-32GB", "A100"), "does not name"),
             (edit(k, "deterministic=True", "deterministic=False"), "no line"),
             (edit(k, "--k_prefix 5", "--k_prefix 10"), "args"),
             (edit(k, "device=cuda", "device=cpu"), "device line"),
             (edit(k, "encoder tensors from ../checkpoints/edubert_ednet",
                   "encoder tensors from ../checkpoints/edubert_junyi"), "encoder loaded"),
             (edit(k, ct.NSTUD, ""), "n_students warning"),
             (edit(k, "epoch  30", "epoch  31"), "epoch lines"),
             (edit(k, "run_exit=0", "run_exit=137"), "0 logs of a finished run"),
             (lambda t: t.update({k.replace("_7.log", "_9.log"): t[k]}), "2 logs of a finished run"),
             (lambda t: t.pop(k) and None, "0 logs of a finished run"),
             (lambda t: t.update({"logs/det_other_seed1_9.log": ""}), "unexpected logs"),
             (edit(old, "test AUC          : ", "x"), "0 completed 15.13 logs"),
             (edit(old, OLD["det_indomain_dropout_k5_seed42"], "0.6521"), "RESULTS.md 15.13 has"),
             (lambda t: t.update({old: t[old] + "run_exit=0\n"}), "not a 15.13 log"),
             (edit("rec/w6_drop_junyi_k5_80.log", "fromednet_k5_n3000_seed1,", "x,"), "0 test AUC banners"),
             (lambda t: t.pop("rec/w6_drop_junyi_k10_80.log") and None, "0 recorded logs"),
             (edit(ns, "test macro-top1   :", "x"), "metric lines"),
             (edit(ns, "init=scratch", "init=pretrained"), "no next_skill banner"),
             (lambda t: t.pop(ns) and None, "0 logs ns_ednet_scratch")]
    for change, want in cases:
        msg = aborts(lambda c=change: report("all", c))
        assert want in msg, (want, msg)
    assert "2.2 has" in aborts(lambda: report("all", loose=False))


def test_failed_reuse_check_stops_the_full_report() -> None:
    line = "epoch   7  loss=0.5000  val_AUC=0.7000"
    assert "not reused" in aborts(lambda: report("all", edit(CHECK, line, line.replace("0.7000", "0.7001"))))


def test_next_skill_check() -> None:
    ns = {(t, src, s): {"macro-OVR AUC": Decimal("0.8000") + (Decimal("0.0200") if src != "scratch" else 0)}
          for t in ct.TARGETS for src in ("scratch", *ct.SOURCES) for s in ct.SEEDS}
    rec = {p: ct.Recorded(*[Decimal("0.0201")] * 3) for p in ct.pairs()}
    ct.check_next_skill(ns, rec)
    for i in range(3):
        cells = [Decimal("0.0200")] * 3
        cells[i] = Decimal("0.0203")
        assert "2.2 has" in aborts(lambda c=cells: ct.check_next_skill(ns, rec | {("junyi", "ednet"): ct.Recorded(*c)}))


def test_pins_abort() -> None:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        with small_world(t, True):
            ct.check_pins(REPO, t / "data", t / "ckpt")
            (t / "data" / "ednet" / "splits.json").write_text("changed")
            assert "ednet/splits.json md5" in aborts(lambda: ct.check_pins(REPO, t / "data", t / "ckpt"))
        results = t / "R.md"
        head, tail = (REPO / "RESULTS.md").read_text().split("### 2.1 ", 1)
        results.write_text(head + "### 2.1 " + tail.replace("| junyi ", "| junyi  ", 1))
        assert "pinned" in aborts(lambda: ct.recorded_gains(results, "KT"))


def setup_generator(d: Path) -> dict:
    code = d / "code"
    for sub in (code / "scripts", d / "checkpoints", d / "bin", d / "state"):
        sub.mkdir(parents=True)
    (code / "scripts" / "downstream_edubert_det.py").touch()
    for ds in ct.TARGETS:
        (d / "processed" / ds).mkdir(parents=True)
        (d / "processed" / ds / "dropout_labels.json").touch()
        (d / "checkpoints" / f"edubert_{ds}_pretrain_full_encoder.pt").touch()
    for name, body in (STUBS | {"fakepy": FAKE_PYTHON}).items():
        (d / "bin" / name).write_text("#!/bin/sh\n" + body)
        (d / "bin" / name).chmod(0o755)
    return {**os.environ, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(d / "state"), "USER": "me",
            "CODE": str(code), "PY": str(d / "bin" / "fakepy"), "Q": str(d / "q"), "SLURM_JOB_ID": "77"}


def bash(env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", *args], env=env, capture_output=True, text=True)


def pass_check(d: Path, text: str = "- Reuse check: pass, both runs identical.\n") -> None:
    p = d / "code" / "benchmark_final" / "paperE_cross_task" / "reuse_check.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def commands(q: Path) -> dict[str, list[str]]:
    out = {}
    for p in q.glob("*.sbatch"):
        for line in p.read_text().splitlines():
            if line.startswith("run det_"):
                name, *args = shlex.split(line)[1:]
                assert name not in out, name
                out[name] = [*args, "--run_type", name]
    return out


def test_generator_commands_equal_the_analysis() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        assert "no passing reuse check" in bash(env, str(GEN), "grid").stdout
        pass_check(d, "- Reuse check: FAIL, nothing else is generated until an amendment.\n")
        assert bash(env, str(GEN), "grid").returncode == 1
        assert "wrote 2 sbatch" in bash(env, str(GEN), "check").stdout
        pass_check(d)
        assert "wrote 32 sbatch" in bash(env, str(GEN), "grid").stdout
        want = {n: r for n, r in SPEC.items() if not r.reused} | {n: SPEC[old] for n, old in ct.CHECKS.items()}
        assert commands(d / "q") == {n: shlex.split(ct.arguments(n, r)) for n, r in want.items()}
        assert "--exclude=c0615,d1020" in (d / "q" / "det_junyi_scratch_k5.sbatch").read_text()


def test_job_logs_and_skips() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        pass_check(d)
        logs = d / "code" / "dropgrid_logs"
        logs.mkdir()
        stem = "det_drop_junyi_fromednet_k5_n3000_seed"
        for s, code in (("1", 0), ("2", 1), ("3", 137)):
            (logs / f"{stem}{s}_1.log").write_text(f"run_exit={code}\n")
        (d / "state" / "running").write_text("det_junyi_scratch_k5.sbatch\n")
        out = bash(env, str(GEN), "grid").stdout
        assert "wrote 31 sbatch" in out and f"{stem}2_1.log\nsubmit with" in out and f"{stem}3_1.log" not in out, out
        assert "wrote 0 sbatch" in bash(env, str(GEN), "grid").stdout
        job = d / "q" / "det_junyi_fromednet_k5.sbatch"
        out = bash(env, str(job))
        assert f"skip {stem}1:" in out.stdout and f"skip {stem}2:" in out.stdout, out
        assert sorted(p.name for p in logs.glob("*_77.log")) == [f"{stem}{s}_77.log" for s in ("3", "42", "4", "5")]
        name = f"{stem}3"
        lines = (logs / f"{name}_77.log").read_text().splitlines()
        assert lines[0] == "node=node1 gpu=Tesla V100-SXM2-32GB"
        assert shlex.split(lines[1][6:]) == shlex.split(ct.arguments(name, SPEC[name])), lines
        assert lines[2] == "ran: " + lines[1][6:], lines
        assert lines[-1] == "run_exit=0" and lines[-2].startswith("run_seconds="), lines
        job.rename(d / "q" / "done" / job.name)
        assert "wrote 0 sbatch" in bash(env, str(GEN), "grid").stdout
        (logs / f"{stem}4_77.log").unlink()
        assert "resubmit): det_junyi_fromednet_k5.sbatch" in bash(env, str(GEN), "grid").stdout
        (d / "state" / "fail").touch()
        assert bash(env, str(GEN), "grid").returncode == 1


def test_node_faults_are_resubmitted_and_script_errors_are_not() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        pass_check(d)
        bash(env, str(GEN), "grid")
        job, logs = d / "q" / "det_junyi_scratch_k5.sbatch", d / "code" / "dropgrid_logs"
        (d / "state" / "nogpu").touch()
        out = bash(env, str(job))
        assert out.returncode == 1 and "no run started" in out.stdout and not list(logs.glob("det_*")), out
        (d / "state" / "nogpu").unlink()
        env["FAKE_RC"] = "1"
        (d / "bin" / "fakepy").write_text("#!/bin/sh\n" + FAKE_PYTHON.replace("shift 2", 'touch "$STATE/nogpu"\nshift 2'))
        assert bash(env, str(job)).returncode == 1
        only = list(logs.glob("det_*"))
        assert len(only) == 1 and only[0].read_text().endswith("run_exit=254\n") and ct.state(only[0]) == "killed"
        (d / "state" / "nogpu").unlink()
        (d / "bin" / "fakepy").write_text("#!/bin/sh\n" + FAKE_PYTHON)
        env["SLURM_JOB_ID"] = "78"
        bash(env, str(job))
        assert [ct.state(p) for p in logs.glob("*_78.log")] == ["failed"] * 6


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
