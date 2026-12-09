from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from fractions import Fraction as F
from pathlib import Path

from analysis import crosscheck_20261208_followup as fu
from analysis import crosscheck_20261208_other as co
from analysis import regret_compute as rc


def decision(cluster: str, key: str, curves: dict, outcome: dict, hs: dict) -> rc.Decision:
    costs = {c: [10.0 * (e + 1) for e in range(len(v))] for c, v in curves.items()}
    return rc.Decision("studentbert", cluster, key, outcome, hs, curves, costs, 4.0,
                       lambda d, a, b, k: 0.001)


def aborts(fn, *args) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*args)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def eft_file(tmp: Path, rows: list[tuple]) -> Path:
    head = ("target\tcandidate\tfinetune_seed\tepoch\tval_auc\tbest_val_auc\tbest_val_source\t"
            "test_auc_reference\tlog_file")
    lines = [head] + ["\t".join(map(str, r)) for r in rows]
    p = tmp / "early_ft_epochs.tsv"
    p.write_text("\n".join(lines) + "\n")
    return p


def traj_file(tmp: Path, best: dict) -> Path:
    lines = ["benchmark\ttarget\tseed\tcandidate\tepoch\tscore"]
    for (t, s, c), v in best.items():
        lines += [f"studentbert\t{t}\t{s}\t{c}\t1\t0.5000",
                  f"studentbert\t{t}\t{s}\t{c}\t2\t{v}"]
    p = tmp / "traj_fixture.tsv"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_snap_infers_the_set_size() -> None:
    assert fu.smallest_n([100 * 58 / 160, 100 * 99 / 160, 62.5]) == 160
    assert fu.snap(97.36842145417866, 152) == F(1850, 19)
    assert fu.snap(36.25, 160) == F(145, 4)
    keep = fu.NMAX
    fu.NMAX = 10
    try:
        assert "no evaluation-set size" in aborts(fu.smallest_n, [33.3433, 0.1234])
    finally:
        fu.NMAX = keep


def test_run_stats_counts_float32_like_values() -> None:
    top1 = {"t": {"r1": [36.25, 97.36842145417866], "r2": [50.0, 25.0]}}
    S, n_of = fu.snap_runs(top1)
    assert n_of["r1"] == 1520 and n_of["r2"] == 4
    s = fu.run_stats({"r1", "r2"}, top1, S, n_of)
    assert s["runs"] == 2 and s["values"] == 4 and s["nearest"] == 3
    assert 0 < s["dev"] < F(1, 10 ** 6)
    assert s["tasks"] == 1 and s["max_n"] == 1520 and s["nondiv"] == 0
    assert s["const"] == 0 and s["min_n_varying"] == 4
    top1["t"]["r3"] = [100 / 3, 200 / 3]
    S, n_of = fu.snap_runs(top1)
    s = fu.run_stats({"r1", "r2", "r3"}, top1, S, n_of)
    assert n_of["r3"] == 3 and s["nondiv"] == 1
    top1["t"]["r4"] = [50.0, 50.0]
    S, n_of = fu.snap_runs(top1)
    s = fu.run_stats({"r1", "r4"}, top1, S, n_of)
    assert n_of["r4"] == 2 and s["const"] == 1 and s["min_n_varying"] == 1520
    assert "not in eval_top1" in aborts(fu.run_stats, {"r9"}, top1, S, n_of)


def test_full_precision_breaks_a_4dp_tie() -> None:
    curves = {"a": [0.7000, 0.8898], "b": [0.7100, 0.8898], "c": [0.6000, 0.7000]}
    outcome = {"a": 0.70, "b": 0.72, "c": 0.71}
    hs = {"b": 3.0, "a": 2.0, "c": 1.0}
    d = decision("t0", "t0/2", curves, outcome, hs)
    src = fu.FULL_SOURCE
    full = {"a": "0.88981295", "b": "0.88981857", "c": "0.70001"}
    four = {"a": "0.8898", "b": "0.8898", "c": "0.7000"}
    rows, best = [], {}
    for s in (1, 2, 3, 4, 5, 42):
        for c in "abc":
            rows.append(("t0", c, s, 1, 0.5, full[c], src, 0.7, "x"))
            best[("t0", s, c)] = four[c]
    spread = {s: "0.0200" for s in (1, 2, 3, 4, 5, 42)}
    with tempfile.TemporaryDirectory() as tmp:
        eft, traj = eft_file(Path(tmp), rows), traj_file(Path(tmp), best)
        lines, check = fu.f2([d], eft, traj, "0.0000", spread)
        assert "RESULTS.md 12.30 records 0.0003" in aborts(fu.f2, [d], eft, traj, "0.0003",
                                                           spread)
        assert "12.30 prints" in aborts(fu.f2, [d], eft, traj, "0.0000", {**spread, 42: "0.0201"})
    assert "full-precision pick equals rule F in 1 and rule N in 0 of 1" in check
    assert "1 decisions tied at 4 dp, 1 of 1 with a single maximum" in check
    assert any(x.startswith("| t0/2 | a, b |") and "| 5.6e-06 | b | a |" in x for x in lines)
    assert "spread cells tied at 4 dp 6 of 6, picks changed 6" in check
    assert "spread range recorded rule 0.0200 to 0.0200, full precision 0.0000 to 0.0000" in check


def test_full_precision_must_round_to_the_4dp_value() -> None:
    curves = {"a": [0.8898], "b": [0.8897]}
    d = decision("t0", "t0/2", curves, {"a": 0.7, "b": 0.7}, {"a": 1.0, "b": 2.0})
    with tempfile.TemporaryDirectory() as tmp:
        src = fu.FULL_SOURCE
        p = eft_file(Path(tmp), [("t0", "a", 2, 1, 0.8898, "0.88990", src, 0.7, "x"),
                                 ("t0", "b", 2, 1, 0.8897, "0.88970", src, 0.7, "x")])
        assert "does not round" in aborts(fu.f2, [d], p, Path(tmp) / "none.tsv", "0.0000", {})
        p = eft_file(Path(tmp), [("t0", "a", 2, 1, 0.8898, "0.88980", "log", 0.7, "x")])
        assert "best_val_source" in aborts(fu.full_best, p)
        p = eft_file(Path(tmp), [("t0", "a", 2, 1, 0.8898, "0.88980", src, 0.7, "x"),
                                 ("t0", "a", 2, 2, 0.8898, "0.88981", src, 0.7, "x")])
        assert "two best_val_auc" in aborts(fu.full_best, p)


def copies_1366(skip: tuple | None = None) -> list[co.Copy]:
    out = []
    tgt_ds = {"assist2017": "assist", "junyi": "junyi"}
    for tgt, ds in tgt_ds.items():
        for dr in (1, 2):
            for i, s in enumerate(co.SEEDS6):
                for j in (0, 1):
                    if skip == (tgt, dr, s) and j == 1:
                        continue
                    name = f"edubert_{tgt}_kt_{ds}_fromednet_n1366d{dr}_src_n3000_seed{s}"
                    full = F(6, 10) + j * F(i + 1, 1000) + j * F(dr, 10 ** 7)
                    out.append(co.Copy(name, "x.log", 1, "id", F(round(full * 10000), 10000),
                                       full))
    return out


def test_duplicate_medians_on_both_bases() -> None:
    printed = {("assist2017", 2): "0.0035"}
    lines, check = fu.f3(copies_1366(), printed, "0.0060")
    assert "prints 0.0036" in aborts(fu.f3, copies_1366(), {("junyi", 1): "0.0036"}, "0.0060")
    assert "not the printed 0.0061" in aborts(fu.f3, copies_1366(), printed, "0.0061")
    assert "banners 0.0035 to 0.0035 (max 0.0060)" in check
    assert "W&B full precision 0.0035 to 0.0035" in check
    assert "assist2017 d2 0.003500200 at full precision" in check
    assert "has 1 executions" in aborts(fu.f3, copies_1366(("junyi", 2, 5)), printed, "0.0060")


def test_seed_inventory() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        ex = t / "executions.tsv"
        ex.write_text("run_id\tlog_file\tslurm_job_id\tcampaign\ttrack\ttask\tfinetune_seed\t"
                      "valid_for_primary_analysis\texclusion_reason\n"
                      "r1\ta.log\t1\tW1\tA\tkt\t42\tyes\t\n"
                      "r2\tb.log\t2\tW7\tC-drop\tdropout\t7\tyes\t\n"
                      "r2\tb.log\t2\tW7\tC-drop\tdropout\t7\tyes\t\n"
                      "r3\tc.log\t3\tW7\tC-drop\tdropout\t9\tno\tdup\n"
                      "r4\td.log\t4\tW2\tB\tkt\t\tyes\t\n")
        sc = t / "s.jsonl"
        sc.write_text("\n".join(json.dumps({"seed": s}) for s in (6, 7, 8)) + "\n")
        qs = t / "q.jsonl"
        qs.write_text(json.dumps({"seed": 42}) + "\n")
        t2 = t / "t2.jsonl"
        t2.write_text("\n".join(json.dumps({"seed": s}) for s in (2, 1, 42)) + "\n")
        lines, check = fu.f1(ex, [sc], qs, [t2])
    assert ("StudentBERT fine-tuning seeds 7, 42; outside the six: W7 C-drop dropout seed 7 1 "
            "executions") in check
    assert "NLP estimator seeds 6, 7, 8; Quick-Tune estimator seeds 42" in check
    assert "StudentBERT estimator seeds 1, 2, 42" in check
    assert "| 7 | 1 | 2 |" in lines and "| (none) | 1 | 1 |" in lines
    assert "4 rows, one per metric, of 3 executions" in lines[2]
    assert "| W7 | C-drop | dropout | 9 | dup | 1 |" in lines
    assert "outside the primary analysis 1 rows, seeds outside the six in 1 executions" in check


def test_refuses_to_overwrite() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.md"
        out.write_text("keep\n")
        msg = aborts(fu.main, ["--code-root", tmp, "--task4-root", tmp, "--quicktune-root", tmp,
                               "--out", str(out), "--no-pin"])
        assert "already exists" in msg
        assert out.read_text() == "keep\n"


def test_missing_input_aborts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        msg = aborts(fu.main, ["--code-root", tmp, "--task4-root", tmp, "--quicktune-root", tmp,
                               "--out", str(Path(tmp) / "r.md"), "--no-pin"])
        assert "is missing" in msg


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
