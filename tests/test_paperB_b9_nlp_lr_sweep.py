from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

from analysis import paperB_b9_nlp_lr_sweep as am
from analysis import paperB_b9_pilot_gate as pg
from tests.test_paperB_b9_pilot_gate import (
    DET_LINE,
    NAN_LINE,
    det_record,
    put,
    record,
    run_tests,
    stop,
)

REPO = Path(__file__).resolve().parents[1]
GEN = Path(os.environ.get("B9_GEN", REPO / "slurm" / "generators" / "gen_b9_nlp_lr_jobs.sh"))
LOW, REF, TOP = pg.RATES
BERT, ROBERTA, DISTIL = pg.MODELS[:3]
F = Fraction
FAKE_PYTHON = """[ "$1" = -c ] && { [ ! -e "$STATE/nogpu" ]; exit; }
[ -n "$FAKE_RC" ] && { echo "ValueError: boom"; exit "$FAKE_RC"; }
shift 2
while [ $# -gt 0 ]; do
  case "$1" in --model) M=$2 ;; --task) T=$2 ;; --pooling) P=$2 ;; --seed) S=$2 ;; --out_dir) O=$2 ;; esac
  shift 2
done
mkdir -p "$O/$T"
printf '{\\n  "deterministic": true\\n}' > "$O/$T/$(echo "$M" | sed 's#/#__#')_${P}_s$S.json"
"""
STUBS = {"squeue": '[ -e "$STATE/fail" ] && exit 1\ncat "$STATE/running" 2>/dev/null\nexit 0\n',
         "sinfo": 'echo "gpu:${GRES:-v100-sxm2}:4"\n', "fakepy": FAKE_PYTHON}


def cell(rate: str, model: str, task: str, pooling: str, seed: int) -> str:
    return pg.run_id(pg.Cell(rate, model, task, pooling, seed))


def correct_of(c: pg.Cell) -> int:
    i = pg.MODELS.index(c.model)
    if c.task == "mnli" and c.rate == TOP:
        i = 20 - i
    return 120 + 10 * i + {LOW: -5, REF: 0, TOP: -3}[c.rate]


def build(t4: Path) -> None:
    for name, c in pg.GRID.items():
        put(t4 / name, det_record(c, correct_of(c)))
    for folder, seeds in am.OLD_FOLDERS.items():
        for task, pooling in am.SETTINGS:
            for m in pg.MODELS:
                for s in seeds:
                    c = pg.Cell(REF, m, task, pooling, s)
                    turned = (folder, task, pooling) == ("early_ft10", "agnews", "cls")
                    put(am.ft.out_path(str(t4 / folder), task, m, pooling, s),
                        record(c, 300 - correct_of(c) if turned else correct_of(c)))
    rows = [{"estimator": e, "task": t, "pooling": p, "seed": s, "model": m, "score": i if e == "hscore" else -i,
             "score_direction": "higher_is_better"} for e in am.EST for t, p in am.SETTINGS for s in pg.SEEDS
            for i, m in enumerate(pg.MODELS)]
    (t4 / "scores.jsonl").write_text("\n".join(map(json.dumps, rows)))


@contextlib.contextmanager
def patched(**new: object):
    saved = {k: getattr(am, k) for k in new}
    for k, v in new.items():
        setattr(am, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(am, k, v)


def published_rows(t4: Path) -> str:
    gold = am.t4e.load_gold()
    tuned = {s: {m: gold[s][m]["tuned"] for m in pg.MODELS} for s in am.SETTINGS}
    recs = am.rankings(am.t4e.load_scores(str(t4 / "scores.jsonl")), gold, tuned)
    return "\n".join(am.rows_142(recs))


def run(change=None, **new: object) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as td, patched(BOOTS=200):
        t4 = Path(td)
        build(t4)
        used = {p for f in am.OLD_FOLDERS for p in (t4 / f).glob("*/*.json")}
        pins = {"MANIFEST": am.nb.manifest([t4 / f for f in am.OLD_FOLDERS], used, 210),
                "SCORES_MD5": pg.md5(t4 / "scores.jsonl")}
        (t4 / "recorded.md").write_text(f"x\n### 14.2 D2\n{published_rows(t4)}\n### 14.3 D3\n")
        if change:
            change(t4)
        code = ""
        with patched(**(pins | new)), contextlib.redirect_stdout(io.StringIO()):
            try:
                am.main(["--t4", td, "--scores", str(t4 / "scores.jsonl"), "--results", str(t4 / "recorded.md"),
                         "--out", str(t4 / "r.md"), "--code_root", str(REPO)])
            except SystemExit as e:
                code = str(e)
                assert code.startswith("ABORT"), code
        text = (t4 / "r.md").read_text() if (t4 / "r.md").exists() else ""
        if not code:
            assert len((t4 / "r_values.tsv").read_text().splitlines()) == 841
        return text, code


def failed(name: str, message: str = NAN_LINE, code: int = 1):
    def change(t4: Path) -> None:
        (t4 / name).unlink()
        stop(t4, name, code, message)
    return change


def several(*changes):
    def change(t4: Path) -> None:
        for c in changes:
            c(t4)
    return change


def edit(name: str, **new: object):
    def change(t4: Path) -> None:
        put(t4 / name, json.loads((t4 / name).read_text()) | new)
    return change


def test_full_report() -> None:
    text, code = run()
    assert code == "", code
    assert "- Ranking changes at 1.5e-5: 0 of 10 settings (none); undetermined: none; not computed: none." in text
    assert "- Ranking changes at 1.5e-4: 2 of 10 settings (mnli cls, mnli mean)" in text
    assert "By task: agnews 0 of 2, mnli 2 of 2, qnli 0 of 2" in text
    assert "have a different top-1 in 0 of 10 settings." in text
    assert "- Ranking changes for the tuned gold: 2 of 10 settings (mnli cls, mnli mean)" in text
    assert "- Leave-one-seed-out choices: 1.5e-5 0, 5e-5 168, 1.5e-4 42 (of 210)." in text
    assert "- In-sample choices (highest three-seed mean): 1.5e-5 0, 5e-5 56, 1.5e-4 14 (of 70)." in text
    assert "| (b) 5e-5 | hscore | rho_tuned |  | +1.0000 [+1.0000, +1.0000]" in text
    assert "| (b) 5e-5 | hscore | top1 | 30/30 |" in text and "| (c) tuned | hscore | top1 | 24/30 |" in text
    assert "| (c) tuned | hscore | regret |  | 0.60 [0.00," in text, text
    assert "| +0.4000 [+0.0000, " in text and "| 10 of 10 | 30 of 30 |" in text
    assert "| rte cls | bert-base-uncased | 41.5162 | 43.3213 | 42.2383 | 43.3213 | 43.3213 | 5e-5, 5e-5, 5e-5 " \
           "| 5e-5 | in-sample |" in text
    assert "| agnews cls | bert-base-uncased | 5.7500 | 6.0000 |" in text and "| drawn per seed |" in text
    assert "| agnews cls | +1.0000 | +1.0000 | yes | -1.0000 | -1.0000 | no | -1.0000 | -1.0000 | no |" in text
    assert "| mnli cls | -0.2381 | -0.3571 | no | +0.2381 | +0.3571 | no |" in text
    assert "- Gap rule (H-score): our own fixed-rate fine-tunes do not reproduce" in text
    assert "- Failed runs at 1.5e-4: 0." in text and "| all | 0 of 210 | 0 of 210 | 0 of 210 | 0 of 210 |" in text


def test_failed_run_rule() -> None:
    low = cell(TOP, BERT, "mnli", "cls", 1)
    text, code = run(several(failed(low), failed(cell(REF, DISTIL, "qnli", "cls", 3)),
                             failed(cell(REF, ROBERTA, "airline", "mean", 2)),
                             *(failed(cell(r, BERT, "rte", "mean", 42)) for r in pg.RATES),
                             lambda t4: stop(t4, cell(LOW, BERT, "agnews", "cls", 1), 1, "OSError: x")))
    assert code == "", code
    assert "at 1.5e-4: 1 of 6 settings (mnli mean); undetermined: qnli cls; not computed: mnli cls, rte mean, " \
           "airline mean." in text, text
    assert "for the tuned gold: 2 of 7 settings (mnli cls, mnli mean); undetermined: qnli cls; not computed: " \
           "rte mean, airline mean." in text
    assert "(of 207)" in text and "(of 69)" in text
    assert "| mnli cls | bert-base-uncased | 5.7500 | 6.0000 | failed seed | 6.0000 | 6.0000 |" in text
    assert "| (b) 5e-5 | hscore | top1 | 24/24 | " in text and "| 8 of 10 | 24 of 30 |" in text
    assert "| 9 of 10 | 27 of 30 |" in text and "| hscore | 8 of 10 |" in text
    assert "- Failed runs at 1.5e-4: 2: " in text and f"{low} (NaN training loss, " in text
    assert "no rate left" in text and "- Finished runs with an earlier script error: b9_lr1.5e-5/agnews/" in text


def test_collapsed_runs_are_counted_and_kept() -> None:
    name = cell(TOP, BERT, "rte", "cls", 42)
    for hit in (100, 90):
        text, code = run(edit(name, epochs=det_record(pg.GRID[name], hit)["epochs"]))
        assert code == "" and "| rte cls | 0 of 21 | 0 of 21 | 1 of 21 | 0 of 21 |" in text, code
        assert "at 1.5e-4: 2 of 10 settings" in text
    assert not am.collapsed(record(pg.GRID[name], 101))


def test_changes_rule() -> None:
    a = {"tau": 0.8, "same_top1": 1}
    assert am.change(a, {"tau": 0.8}) == "no" and am.change(a, {"tau": 0.81}) == "yes"
    assert am.change({"tau": 0.9, "same_top1": 0}, {"tau": 0.1}) == "yes"
    nan = am.UNDEFINED
    for found, noise in ((a, None), (a, nan), ({"same_top1": 1, **nan}, {"tau": 0.1})):
        assert am.change(found, noise) == "undetermined"
        assert am.change({**found, "same_top1": 0}, noise) == "yes"
    assert am.change(None, {"tau": 0.1}) == "not computed"


def test_top1_sets() -> None:
    a = {"x": F(1), "y": F(1), "z": F(0)}
    assert am.compare(a, dict(a))["same_top1"] == 1
    assert am.compare(a, {**a, "y": F(1, 2)})["same_top1"] == 0
    flat = am.compare(dict.fromkeys(a, F(1)), a)
    assert flat["tau"] != flat["tau"] and flat["same_top1"] == 0


def test_exact_ties_of_equal_counts() -> None:
    rows = {m: {42: F(1), 1: F(2), 2: F(4)} for m in pg.MODELS}
    rows[BERT] = {42: F(4), 1: F(1), 2: F(2)}
    assert len(set(am.means(rows, pg.SEEDS).values())) == 1
    runs = [cell(REF, ROBERTA, "rte", "cls", s) for s in pg.SEEDS]
    text, code = run(several(*(edit(name, epochs=det_record(pg.GRID[name], k)["epochs"])
                               for name, k in zip(runs, (179, 180, 181), strict=True))))
    assert code == "" and "top of (b) (judge() breaks them by model name): rte cls: scibert_scivocab_uncased, " \
        "roberta-base." in text, text


def test_choice_and_ties() -> None:
    assert am.choose({LOW: F(1), REF: F(1), TOP: F(0)}) == REF
    assert am.choose({LOW: F(0), REF: F(1), TOP: F(1)}) == REF
    assert am.choose({LOW: F(1), REF: F(0), TOP: F(1)}) == LOW
    assert am.choose({LOW: F(1), REF: F(1), TOP: F(1)}) == REF
    assert am.choose({LOW: F(0), TOP: F(1)}) == TOP


def test_leave_one_seed_out() -> None:
    by_rate = {LOW: {42: F(9), 1: F(0), 2: F(0)}, REF: {42: F(1), 1: F(2), 2: F(3)},
               TOP: {42: F(2), 1: F(0), 2: F(0)}}
    x = am.tune(by_rate)
    assert x == am.Tuned(F(1 + 0 + 0, 3), (REF, LOW, LOW), LOW), x
    assert am.tune({**by_rate, LOW: {42: F(9), 1: F(0)}}).picks == (REF, REF, REF)
    assert am.tune({LOW: {}, REF: {42: F(1)}, TOP: {}}) is None


def test_gap_rule() -> None:
    def s(lo: float, hi: float) -> dict:
        return {"lo": lo, "hi": hi}

    up, zero, down = s(0.1, 0.5), s(-0.1, 0.5), s(-0.5, -0.1)
    assert am.gap_reading(up, up, zero).startswith("the gap holds on our fine-tunes at the fixed and at")
    assert am.gap_reading(up, zero, down).startswith("the gap depends on the rate.")
    assert am.gap_reading(up, zero, zero).startswith("not settled.")
    assert am.gap_reading(up, s(0.0, 0.5), zero).startswith("not settled.")
    assert "wholly below zero) on (c)." in am.gap_reading(up, down, down)
    for c in (up, zero):
        assert am.gap_reading(zero, c, up).startswith("our own fixed-rate fine-tunes do not reproduce")
    assert "on (b) and (c)" in am.gap_reading(down, down, zero)
    nan = s(float("nan"), float("nan"))
    assert am.gap_reading(nan, nan, nan).startswith("not computed")
    assert all(x.endswith("The published gold's own recipe stays untested.") for x in
               (am.gap_reading(up, up, up), am.gap_reading(zero, up, up), am.gap_reading(up, zero, zero)))
    assert am.spans(zero) == "spans zero: inconclusive" and am.spans(up) == "excludes zero"


def test_all_tied_gold_aborts() -> None:
    try:
        am.run_gold({("rte", "cls"): dict.fromkeys(pg.MODELS, F(1)), ("rte", "mean"): None})
    except SystemExit as e:
        assert "all encoders are tied on ['rte cls']" in str(e)
    else:
        raise AssertionError("an all-tied gold was accepted")


def test_float_noise_is_not_a_positive_gap() -> None:
    noise = 0.1 + 0.2 - 0.3
    assert noise > 0
    s = am.summarize([{"group": g, am.GAP: noise} for g in "ab"], am.GAP)
    assert am.spans(s) == "spans zero: inconclusive" and am.gap_reading(s, s, s).startswith("our own fixed-rate")


def test_aborts() -> None:
    name = cell(TOP, BERT, "rte", "cls", 42)
    epochs = det_record(pg.GRID[name], 120)["epochs"]
    old = f"early_ft10_p3/rte/{BERT}_cls_s6.json"

    def outside(t4: Path) -> None:
        put(t4 / name.replace("_s42", "_s3"), {})

    def half_written(t4: Path) -> None:
        put(t4 / name, record(pg.GRID[name], 120))

    cases = [(lambda t4: (t4 / "r.md").write_text(""), "exists; write to a new --out"),
             (lambda t4: (t4 / "r_values.tsv").write_text(""), "exists; write to a new --out"),
             (lambda t4: (t4 / "scores.jsonl").write_text(""), "scores.jsonl md5"),
             (lambda t4: (t4 / "recorded.md").write_text("### 14.2 x\n"), "not a row of RESULTS.md 14.2"),
             (edit(old, total_s=1), "manifest md5"),
             (lambda t4: (t4 / old).unlink(), "209 runs in"),
             (outside, "1 runs outside the grid"),
             (lambda t4: (t4 / name).unlink(), "resubmit their jobs"),
             (failed(name, "Killed", 137), "resubmit their jobs"),
             (half_written, "resubmit their jobs"),
             (failed(name, DET_LINE), "the campaign needs an amendment"),
             (edit(name, epochs=[*epochs[:9], {**epochs[9], "val_acc": 0.5001}]), "is not a row count"),
             (edit(name, epochs=epochs[:9]), "the epochs are not 1 to 10")]
    cases += [(edit(name, **{k: "x"}), f"{k} 'x', want") for k in
              ("lr", "deterministic", "cublas_workspace", "gpu", "torch", "transformers", "n_train",
               "train_idx_md5", "val_idx_md5")]
    for change, want in cases:
        text, code = run(change)
        assert want in code and text == "", (want, code)
    assert "bassignana2022_table2.tsv md5" in run(GOLD_MD5="0")[1]
    assert "intervals.py md5" in run(PINNED={**am.PINNED, "analysis/intervals.py": "0"})[1]


def test_scores_must_cover_the_grid() -> None:
    gold = am.t4e.load_gold()
    try:
        am.rankings({(e, *s): {42: {}} for e in am.EST for s in am.SETTINGS}, gold, {})
    except SystemExit as e:
        assert "is not scored at seeds" in str(e)
    else:
        raise AssertionError("an incomplete score file was accepted")


def test_every_imported_module_is_pinned() -> None:
    script = ("import sys; from pathlib import Path; import analysis.paperB_b9_nlp_lr_sweep as am; "
              "root = Path.cwd(); files = [Path(m.__file__) for m in list(sys.modules.values()) "
              "if getattr(m, '__file__', None)]; "
              "print(*[f.relative_to(root).as_posix() for f in files if root in f.parents "
              "and f.stat().st_size], sep='\\n')")
    loaded = subprocess.run([sys.executable, "-c", script], cwd=REPO, env={**os.environ, "PYTHONPATH": "."},
                            capture_output=True, text=True, check=True).stdout.split()
    assert len(loaded) > 20
    assert set(loaded) - set(am.PINNED) == {"analysis/paperB_b9_nlp_lr_sweep.py"}, loaded
    pg.check_pins({REPO / k: v for k, v in am.PINNED.items()})


def setup_generator(d: Path) -> dict:
    for sub in ("code/scripts", "task4/early_ft10", "bin", "state"):
        (d / sub).mkdir(parents=True)
    (d / "code" / "scripts" / "task4_early_ft_det.py").touch()
    for name, body in STUBS.items():
        (d / "bin" / name).write_text("#!/bin/bash\n" + body)
        (d / "bin" / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("PILOT", "GATE", "T4")}
    return {**env, "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "STATE": str(d / "state"), "USER": "me",
            "ROOT": str(d), "CODE": str(d / "code"), "PY": str(d / "bin" / "fakepy"), "Q": str(d / "q"),
            "FAKE_RC": "", "SLURM_JOB_ID": "77"}


def bash(env: dict, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", *args], env=env, capture_output=True, text=True)


def pass_gate(d: Path, text: str = "GATE: pass (21 of 21\n") -> None:
    p = d / "code" / "benchmark_final" / "paperB_b9" / "pilot_gate.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def commands(q: Path) -> dict[str, dict[str, str]]:
    out = {}
    for p in q.glob("*.sbatch"):
        for line in p.read_text().splitlines():
            if line.startswith("run b9_"):
                name, *args = shlex.split(line)[1:]
                assert name not in out and len(args) % 2 == 0, line
                out[name] = dict(zip(args[::2], args[1::2], strict=True))
    return out


def wanted(d: Path, name: str) -> dict[str, str]:
    c = pg.GRID[name]
    return {"--model": c.model, "--task": c.task, "--pooling": c.pooling, "--seed": str(c.seed), "--lr": c.rate,
            "--epochs": str(pg.EPOCHS), "--out_dir": str(d / "task4" / f"b9_lr{c.rate}")}


def test_generator_commands_equal_the_analysis() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        assert bash(env, str(GEN)).returncode == 2
        for text in (None, "GATE: FAIL (20 of 21\n"):
            if text:
                pass_gate(d, text)
            refused = bash(env, str(GEN), "rest")
            assert refused.returncode == 1 and "no passing pilot gate" in refused.stdout, refused
            assert not (d / "q").exists()
        assert "wrote 21 sbatch files with 21 runs" in bash({**env, "PILOT": "1"}, str(GEN)).stdout
        assert commands(d / "q") == {n: wanted(d, n) for n in pg.PILOT}
        for p in (d / "q").glob("*.sbatch"):
            p.unlink()
        pass_gate(d)
        assert "wrote 280 sbatch files with 840 runs" in bash(env, str(GEN), "rest").stdout
        assert commands(d / "q") == {n: wanted(d, n) for n in pg.GRID}
        job = d / "q" / "b9_lr5e-5_rte_roberta-base_cls_s3-4-5.sbatch"
        head = job.read_text().splitlines()[1:9]
        assert head == [f"#SBATCH --job-name={job.name}", "#SBATCH --partition=gpu",
                        "#SBATCH --exclude=c0615,d1020", "#SBATCH --gres=gpu:v100-sxm2:1",
                        "#SBATCH --cpus-per-task=8", "#SBATCH --mem=32G", "#SBATCH --time=04:00:00",
                        f"#SBATCH --output={d}/task4/b9_lr5e-5/logs/%x_%j.log"], head
        assert "set -e" not in job.read_text()


def test_generator_skips_and_resubmits() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        pass_gate(d)
        t4 = d / "task4"
        put(t4 / cell(REF, ROBERTA, "rte", "cls", 42), {"deterministic": True})
        stop(t4, cell(REF, ROBERTA, "rte", "cls", 1), 1, NAN_LINE)
        stop(t4, cell(REF, ROBERTA, "rte", "cls", 2), 137, "Killed")
        for s in pg.SEEDS:
            put(t4 / cell(LOW, BERT, "rte", "cls", s), {"deterministic": True})
        interrupted = cell(LOW, ROBERTA, "rte", "cls", 42)
        put(t4 / interrupted, {"seed": 42})
        stop(t4, interrupted, 1, "OSError: hub")
        (d / "state" / "running").write_text("b9_lr1.5e-4_rte_roberta-base_cls_s42-1-2.sbatch\n")
        first = bash(env, str(GEN), "rest").stdout
        assert "wrote 278 sbatch" in first
        assert f"do not move them):\n  {cell(REF, ROBERTA, 'rte', 'cls', 1)}\nsubmit with" in first, first
        assert "wrote 0 sbatch" in bash(env, str(GEN), "rest").stdout
        got = commands(d / "q")
        assert {n for n in got if n.startswith("b9_lr5e-5/rte/roberta-base_cls")} == {
            cell(REF, ROBERTA, "rte", "cls", s) for s in (2, 3, 4, 5)}
        assert interrupted in got and len(got) == 840 - 2 - 3 - 3
        job = d / "q" / "b9_lr1.5e-5_rte_roberta-base_cls_s42-1-2.sbatch"
        job.rename(d / "q" / "done" / job.name)
        again = bash(env, str(GEN), "rest").stdout
        assert "wrote 0 sbatch" in again and f"to resubmit): {job.name}" in again, again
        (d / "state" / "fail").touch()
        assert bash(env, str(GEN), "rest").returncode == 1
        (d / "state" / "fail").unlink()
        no_gpu = bash({**env, "GRES": "a100"}, str(GEN), "rest")
        assert no_gpu.returncode == 1 and "is not in any gpu GRES" in no_gpu.stdout
        stop(t4, cell(REF, BERT, "rte", "cls", 1), 1, DET_LINE)
        halted = bash(env, str(GEN), "rest")
        assert halted.returncode == 1 and "until an amendment" in halted.stdout, halted


def test_job_log_and_interrupted_file() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        pass_gate(d)
        t4 = d / "task4"
        a, b, c = (cell(LOW, ROBERTA, "rte", "cls", s) for s in pg.SEEDS)
        assert "wrote 280" in bash(env, str(GEN), "rest").stdout
        job = d / "q" / "b9_lr1.5e-5_rte_roberta-base_cls_s42-1-2.sbatch"
        log = t4 / "b9_lr1.5e-5" / "logs" / "job_1.log"
        put(t4 / a, {"seed": 42})
        put(t4 / b, {"deterministic": True})
        done = bash(env, str(job))
        assert done.returncode == 0 and not done.stderr, done
        exits = [x for x in done.stdout.splitlines() if x.startswith("b9_exit=")]
        assert exits == [f"b9_exit=0 run={a}", f"b9_exit=0 run={c}"] and f"skip {b}: complete" in done.stdout
        assert (t4 / f"{a}.interrupted_77").exists() and pg.read_run(t4 / a) == {"deterministic": True}
        for code, count in ((3, 2), (137, 0), (127, 2), (128, 0)):
            for x in (a, c):
                (t4 / x).unlink(missing_ok=True)
            log.write_text(bash({**env, "FAKE_RC": str(code)}, str(job)).stdout)
            stops = pg.read_stops(t4)
            assert len(stops) == count and all(x[0].text == "ValueError: boom" for x in stops.values()), stops


def test_faults_in_a_job() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = setup_generator(d)
        pass_gate(d)
        t4, nogpu, python = d / "task4", d / "state" / "nogpu", d / "bin" / "fakepy"
        bash(env, str(GEN), "rest")
        job = d / "q" / "b9_lr1.5e-5_rte_roberta-base_cls_s42-1-2.sbatch"
        log = t4 / "b9_lr1.5e-5" / "logs" / "job_1.log"
        nogpu.touch()
        out = bash(env, str(job))
        assert out.returncode == 1 and "no run started" in out.stdout and "b9_exit" not in out.stdout, out
        nogpu.unlink()
        probe, body = FAKE_PYTHON.split("\n", 1)
        python.write_text(f'#!/bin/bash\n{probe}\ntouch "$STATE/nogpu"\necho "RuntimeError: ECC"\nexit 1\n')
        out = bash(env, str(job))
        assert out.returncode == 1 and out.stdout.count("b9_exit=254") == 1 == out.stdout.count("b9_exit="), out
        log.write_text(out.stdout)
        assert pg.read_stops(t4) == {}
        nogpu.unlink()
        python.write_text(f"#!/bin/bash\n{probe}\n{body}echo 'ConnectionError: hub'\nexit 1\n")
        out = bash(env, str(job))
        assert out.returncode == 0 and out.stdout.count("b9_exit=254") == 3 == out.stdout.count("b9_exit="), out
        log.write_text(out.stdout)
        assert pg.read_stops(t4) == {}
        log.write_text(f"{DET_LINE}\nb9_exit=1 run={cell(LOW, BERT, 'rte', 'cls', 1)}\n")
        other = d / "q" / "b9_lr5e-5_rte_roberta-base_cls_s42-1-2.sbatch"
        out = bash(env, str(other))
        assert out.returncode == 1 and "needs an amendment" in out.stdout and "b9_exit" not in out.stdout, out


if __name__ == "__main__":
    run_tests(globals())
