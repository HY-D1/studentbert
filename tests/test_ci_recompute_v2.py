from __future__ import annotations

import contextlib
import io
import random
import statistics
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from analysis import ci_recompute_v2 as rec
from analysis import (
    nlp_budget_extension,
    nlp_option1_supplement,
    phase2_eval,
    phase2_supplement,
    phase3_eval,
)

TASKS = tuple(f"t{i:02d}" for i in range(40))


class Recorder:
    def __init__(self) -> None:
        self.means: list[float] = []

    def mean(self, xs) -> float:
        v = statistics.mean(xs)
        self.means.append(v)
        return v


def by_task(seed: int) -> dict:
    rng = random.Random(seed)
    return {t: [rng.random() for _ in range(rng.randint(1, 4))] for t in TASKS}


def restore(orig) -> None:
    sys.modules[orig.__name__] = orig
    setattr(sys.modules["analysis"], orig.__name__.rsplit(".", 1)[1], orig)


def check(orig, call, tail: int, patch: dict | None = None) -> None:
    new = rec.load(orig.__name__)
    rec_o, rec_n = Recorder(), Recorder()
    saved = {k: getattr(orig, k) for k in ("st", *(patch or {}))}
    try:
        for m, r in ((orig, rec_o), (new, rec_n)):
            m.st = r
            for k, v in (patch or {}).items():
                setattr(m, k, v)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got_new = call(new)
        got_old = call(orig)
    finally:
        for k, v in saved.items():
            setattr(orig, k, v)
        restore(orig)
    assert rec_n.means == rec_o.means, "the resamples differ"
    draws = sorted(rec_o.means[:len(rec_o.means) - tail])
    n = len(draws)
    k = int(0.025 * n)
    assert got_new[:-1] == got_old[:-1] and got_old[-2] == draws[k], (got_old, got_new)
    assert got_old[-1] == draws[int(0.975 * n)], (got_old, draws[int(0.975 * n)])
    assert got_new[-1] == draws[n - 1 - k] != got_old[-1], (got_new, got_old)
    line = out.getvalue()
    assert f"n={n} lo={draws[k]!r} hi_old={got_old[-1]!r} hi_new={got_new[-1]!r}" in line, line


def test_phase2_eval_boot() -> None:
    vals = by_task(1)
    check(phase2_eval, lambda m: m.boot(vals), tail=0)


def test_phase3_eval_diff_ci() -> None:
    rng = random.Random(2)
    gold = {(t, "cls"): {"A": {"tuned": (rng.uniform(50, 90), 0.5)},
                         "B": {"tuned": (rng.uniform(50, 90), 0.5)}} for t in TASKS}
    rows = [{"task": t, "pooling": "cls", "full_3": "A", "hscore": "B"}
            for t in TASKS for _ in range(1 + TASKS.index(t) % 3)]
    check(phase3_eval, lambda m: m.diff_ci(rows, gold, "full_3"), tail=1)


def test_phase2_supplement_cluster_ci() -> None:
    by = by_task(3)
    check(phase2_supplement, lambda m: m.cluster_ci(by), tail=1)


def test_nlp_option1_supplement_cluster_boot() -> None:
    rng = random.Random(4)
    recs = [{"target": t, "regret": repr(rng.uniform(0, 5)), "flag": rng.random() < 0.3}
            for t in TASKS for _ in range(3)]
    check(nlp_option1_supplement, lambda m: m.cluster_boot(recs, lambda r: r["flag"]), tail=0,
          patch={"TASKS": TASKS})


def test_nlp_budget_extension_paired_boot_with_drops() -> None:
    rng = random.Random(5)
    ds = [SimpleNamespace(cluster=t, a=rng.random() if i < 3 else None, b=rng.random())
          for i, t in enumerate(TASKS)]
    new = rec.load("analysis.nlp_budget_extension")
    seen: list[list[float]] = []
    hook = new._ci_v2_upper
    new._ci_v2_upper = lambda vals, i: seen.append(list(vals)) or hook(vals, i)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            (lo_n, hi_n), empty_n = new.paired_boot(ds, lambda d: d.a, lambda d: d.b)
        (lo_o, hi_o), empty_o = nlp_budget_extension.paired_boot(ds, lambda d: d.a, lambda d: d.b)
    finally:
        restore(nlp_budget_extension)
    diffs = seen[0]
    n, k = len(diffs), int(0.025 * len(diffs))
    assert empty_n == empty_o > 0 and n + empty_o == nlp_budget_extension.rc.BOOT and n % 40
    assert lo_n == lo_o == diffs[k] and hi_o == diffs[int(0.975 * n) - 1], (lo_o, hi_o)
    assert hi_n == diffs[n - 1 - k] != hi_o, (hi_n, hi_o)


def test_load_aborts_on_md5_or_expression_mismatch() -> None:
    name = "analysis.phase2_eval"
    func, md5, old = rec.UPPER[name]
    try:
        for bad, msg in (((func, "0" * 32, old), "expected the cited"),
                         ((func, md5, "vals[int(0.975 * BOOTS)]"), "occurs 0 times")):
            rec.UPPER[name] = bad
            try:
                rec.load(name)
            except SystemExit as e:
                assert msg in str(e), e
            else:
                raise AssertionError(f"no abort for {bad}")
    finally:
        rec.UPPER[name] = (func, md5, old)
    assert sys.modules[name] is phase2_eval


def test_refuses_existing_out() -> None:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "res_report.md").write_text("old\n")
        try:
            rec.main(["analysis.phase2_supplement", "--out", str(Path(d, "res"))])
        except SystemExit as e:
            assert "exists; give a new --out" in str(e), e
        else:
            raise AssertionError("an existing output was not refused")


def test_main_passes_args_and_loads_phase2_for_phase3() -> None:
    with tempfile.TemporaryDirectory() as d:
        try:
            rec.main(["analysis.phase3_eval", "--early_ft", d, "--head", str(Path(d, "p3_head")),
                      "--p2_choices", str(Path(d, "c.tsv")), "--out", str(Path(d, "o"))])
        except SystemExit as e:
            assert "p3_head_report.md is missing" in str(e), e
        else:
            raise AssertionError("phase3_eval did not reach its own input check")
        p2, p3 = sys.modules["analysis.phase2_eval"], sys.modules["analysis.phase3_eval"]
        try:
            assert p2 is not phase2_eval and p3 is not phase3_eval and p3.ev is p2
            assert hasattr(p2, "_ci_v2_upper") and hasattr(p3, "_ci_v2_upper")
        finally:
            restore(phase2_eval)
            restore(phase3_eval)


def main() -> None:
    tests = [test_phase2_eval_boot, test_phase3_eval_diff_ci, test_phase2_supplement_cluster_ci,
             test_nlp_option1_supplement_cluster_boot, test_nlp_budget_extension_paired_boot_with_drops,
             test_load_aborts_on_md5_or_expression_mismatch, test_refuses_existing_out,
             test_main_passes_args_and_loads_phase2_for_phase3]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
