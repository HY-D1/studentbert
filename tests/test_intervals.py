from __future__ import annotations

import contextlib
import io
import random
import sys
import tempfile
from pathlib import Path

from analysis import cluster_ci_recompute as rec
from analysis import intervals as iv
from analysis import paired_bootstrap_lak as pbl
from analysis import paperB_stats as pb
from analysis import warning_metrics as wm


def fixture() -> list[dict]:
    rng = random.Random(5)
    return [{"group": f"g{i % 7}", "v": rng.random()} for i in range(40)]


def mean_v(recs: list[dict], key: str) -> float:
    return sum(r[key] for r in recs) / len(recs)


def nan_when_g0_missing(recs: list[dict], key: str) -> float:
    return mean_v(recs, key) if any(r["group"] == "g0" for r in recs) else float("nan")


def resampled_means(recs: list[dict], boots: int) -> list[float]:
    by: dict = {}
    for r in recs:
        by.setdefault(r["group"], []).append(r)
    groups = sorted(by)
    rng = random.Random(0)
    out = []
    for _ in range(boots):
        out.append(mean_v([r for g in (rng.choice(groups) for _ in groups) for r in by[g]], "v"))
    return sorted(out)


def test_equal_tail() -> None:
    for n in (9999, 10000, 20000, 39, 1):
        lo, hi = iv.equal_tail(list(range(n)))
        k = int(0.025 * n)
        assert (lo, hi) == (k, n - 1 - k), (n, lo, hi)
    lo, hi = iv.equal_tail([])
    assert lo != lo and hi != hi


def test_cluster_ci_equal_tails_and_same_draws_as_warning_metrics() -> None:
    recs, boots = fixture(), 1000
    vals = resampled_means(recs, boots)
    lo, hi, dropped = iv.cluster_ci(recs, "v", mean_v, boots)
    k = int(0.025 * boots)
    assert (lo, hi, dropped) == (vals[k], vals[boots - 1 - k], 0), (lo, hi, dropped)
    old_boots, wm.BOOTS = wm.BOOTS, boots
    try:
        wlo, whi = wm.cluster_ci(recs, "v", mean_v)
    finally:
        wm.BOOTS = old_boots
    assert wlo == lo and whi == vals[int(0.975 * boots)] != hi, (wlo, whi, hi)


def test_cluster_ci_counts_dropped_resamples() -> None:
    recs, boots = fixture(), 2000
    lo, hi, dropped = iv.cluster_ci(recs, "v", nan_when_g0_missing, boots)
    expected = round(boots * (6 / 7) ** 7)
    assert abs(dropped - expected) < 80 and dropped > 0, (dropped, expected)
    assert lo == lo and hi == hi and lo <= hi
    lo, hi, dropped = iv.cluster_ci(recs, "v", lambda r, k: float("nan"), 50)
    assert dropped == 50 and lo != lo and hi != hi


def test_boot_ci_matches_lak_draws_with_equal_tails() -> None:
    gaps, B = [0.01, -0.002, 0.004], 20000
    lo, hi = iv.boot_ci(gaps, B)
    rng = random.Random(0)
    means = sorted(sum(gaps[rng.randrange(3)] for _ in range(3)) / 3 for _ in range(B))
    assert (lo, hi) == (means[500], means[19499]), (lo, hi)
    plo, phi = pbl.boot_ci(gaps, B)
    assert plo == lo and phi == means[19500], (plo, phi)


def test_wilson_z() -> None:
    lo, hi = iv.wilson(18, 20)
    assert (lo, hi) == pb.wilson(18, 20, z=1.959964), (lo, hi)
    assert pb.wilson(18, 20) != (lo, hi)
    assert round(lo, 4) == 0.6990 and round(hi, 4) == 0.9721, (lo, hi)
    assert iv.wilson(0, 0)[0] != iv.wilson(0, 0)[0]


def test_recompute_patches_and_refuses_existing_out() -> None:
    with tempfile.TemporaryDirectory() as d:
        Path(d, "fake_ci_mod.py").write_text(
            "from analysis import warning_metrics as wm\n"
            "def main(argv):\n"
            "    recs = [{'group': g, 'v': float(i)} for i, g in enumerate('aabbc')]\n"
            "    lo, hi = wm.cluster_ci(recs, 'v', lambda r, k: sum(x[k] for x in r) / len(r))\n"
            "    print('got', lo, hi)\n")
        sys.path.insert(0, d)
        old = wm.cluster_ci
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rec.main(["fake_ci_mod", "--out", str(Path(d, "res"))])
            text = out.getvalue()
            assert "cluster_ci_v2 key=v" in text and "dropped=0" in text and "got" in text, text
            Path(d, "res_report.md").write_text("old\n")
            try:
                rec.main(["fake_ci_mod", "--out", str(Path(d, "res"))])
            except SystemExit as e:
                assert "exists; give a new --out" in str(e), e
            else:
                raise AssertionError("an existing output was not refused")
        finally:
            wm.cluster_ci = old
            sys.path.remove(d)


def test_c4_expects_the_equal_tail_142_gap() -> None:
    from types import SimpleNamespace

    from analysis import paperB_c4_lr_sweep as c4
    fake = SimpleNamespace(__name__="c4", REPRO_142=dict(c4.REPRO_142))
    with contextlib.redirect_stdout(io.StringIO()):
        rec.use_equal_tail_142(fake)
    changed = {k for k in c4.REPRO_142 if fake.REPRO_142[k] != c4.REPRO_142[k]}
    assert changed == {("logme", "gap")}, changed
    assert fake.REPRO_142[("logme", "gap")].startswith("+0.2806 [+0.1412, +0.4371]")
    assert fake.REPRO_142[("hscore", "gap")] == c4.REPRO_142[("hscore", "gap")]
    try:
        rec.use_equal_tail_142(fake)
    except SystemExit as e:
        assert "expected" in str(e), e
    else:
        raise AssertionError("a second override was not refused")


def main() -> None:
    tests = [test_equal_tail, test_cluster_ci_equal_tails_and_same_draws_as_warning_metrics,
             test_cluster_ci_counts_dropped_resamples, test_boot_ci_matches_lak_draws_with_equal_tails,
             test_wilson_z, test_recompute_patches_and_refuses_existing_out,
             test_c4_expects_the_equal_tail_142_gap]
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
