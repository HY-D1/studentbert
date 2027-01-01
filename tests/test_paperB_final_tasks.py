from __future__ import annotations

import contextlib
import io
import statistics as st
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import spearmanr

from analysis import paperB_c3_layer_mean as c3
from analysis import paperB_c6_vision as cv
from analysis import paperB_final_tasks as fi
from analysis import paperB_seed_noise as sn
from analysis import paperB_stats as pb
from tests import test_paperB_seed_noise as base
from tests.test_paperB_c3_layer_mean import MODELS, aborts

EST = {"hscore": [np.arange(7.0)], "logme": [np.arange(7.0)[::-1]]}


def table(seed: int, s: int = 6, noise: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.arange(7)[:, None] + noise * rng.standard_normal((7, s)) + rng.standard_normal((1, s))


def test_unbalanced_fit_equals_the_balanced_test_and_recovers_lost_cells() -> None:
    y, f = table(0), np.arange(7.0)[::-1]
    a, b = sn.from_seeds("t", y, f, EST), fi.unbalanced("t", y, f, EST)
    assert all(abs(a[k] - b[k]) < 1e-9 for k in ("R", "lo", "hi", "mse", "msb", "S", "df"))
    x, z = sn.noise_test([a])["hscore"], sn.noise_test([b])["hscore"]
    assert all(abs(x[k] - z[k]) < 1e-9 for k in x)
    y = table(1, noise=1e-6)
    cut = y.copy()
    cut[6, 0] = cut[6, 3] = cut[2, 3] = np.nan
    got = fi.unbalanced("t", cut, f, EST)
    assert abs(got["means"] - y.mean(axis=1)).max() < 1e-5, "a lost good seed does not move the encoder's mean"
    assert abs(np.nanmean(cut, axis=1) - y.mean(axis=1)).max() > 0.01
    assert got["df"] == 39 - 7 - 6 + 1 and abs(got["S"] - 7 / (5 / 6 + 1 / 5 + 1 / 4)) < 1e-12
    cut[2] = np.nan
    assert "without runs" in aborts(fi.unbalanced, "t", cut, f, EST)


def test_residuals_of_the_unbalanced_fit_by_hand() -> None:
    y = np.array([[1.0, 2.0, np.nan], [4.0, 6.0, 5.5], [7.0, 7.5, 9.0]])
    got = fi.unbalanced("t", y, [1, 2, 3], {"hscore": [[1, 2, 3]], "logme": None})
    best = None
    for b2 in np.linspace(-1, 3, 401):
        for b3 in np.linspace(-1, 3, 401):
            r = y - np.array([0, b2, b3])
            loss = float(np.nansum((r - np.nanmean(r, axis=1, keepdims=True)) ** 2))
            best = min(best or (loss,), (loss,))
    assert abs(got["mse"] * got["df"] - best[0]) < 1e-4 and got["df"] == 3


def test_fake_gaps_are_those_of_the_test() -> None:
    ts = [sn.from_seeds(str(i), table(i, noise=2.0), np.arange(7.0), {**EST, **({"logme": None} if i == 1 else {})})
          for i in range(3)]
    want, got = sn.noise_test(ts), fi.fake_gaps(ts)
    for r in fi.test_rows("s", "v", ts):
        g, w = np.sort(got[r["estimator"]]), want[r["estimator"]]
        assert r["targets"] == (2 if r["estimator"] == "logme" else 3) and len(g) == 2000
        assert r["fake_low"] == g[0] and r["p"] == w["p"] and abs(r["fake_95"] - np.quantile(g, 0.95)) < 1e-12
        assert r["agrees"] == 1
    fake = {e: np.arange(2000.0) for e in ("hscore",)}
    for gap, p, agrees in ((1899.0, 102 / 2001, 1), (1900.0, 101 / 2001, 0), (1900.5, 100 / 2001, 1)):
        res = {"hscore": {"targets": 1, "gap": gap, "fake_mean": 999.5, "fake_95": 1899.05, "p": p}}
        with patch.object(sn, "noise_test", lambda *_, r=res: r), patch.object(fi, "fake_gaps", lambda *_: fake):
            assert fi.test_rows("s", "v", ts)[0]["agrees"] == agrees, gap
    res["hscore"]["fake_mean"] = 999.0
    with patch.object(sn, "noise_test", lambda *_: res), patch.object(fi, "fake_gaps", lambda *_: fake):
        assert "are not those of the test" in aborts(fi.test_rows, "s", "v", ts)
    assert fi.test_rows("s", "v", []) == []


def run_rows(correct) -> list[dict]:
    out = []
    for t, p in fi.SETTINGS:
        for i, m in enumerate(MODELS):
            for r in fi.FOUR:
                for s in fi.SIX if r == fi.REF else fi.SEEDS:
                    k = correct(t, p, i, r, s)
                    out.append({"rate": r, "model": m, "task": t, "pooling": p, "seed": s, "correct": k, "n_val": 2000,
                                "val_majority": "0.5", "collapsed": int(k <= 1000), "status": "finished"})
    return out


def correct(t: str, p: str, i: int, r: str, s: int) -> int:
    if r == "1.5e-4" and i or (t, p, i, r) == ("rte", "cls", 6, "5e-5") and s == 1:
        return 1000
    noise = int(np.random.default_rng([len(t), len(p), i, fi.FOUR.index(r), s]).integers(0, 60))
    return 1400 + 30 * i + 40 * ((i + fi.FOUR.index(r)) % 2) + noise


def write_values(folder: Path, rows: list[dict]) -> list[Path]:
    out = [folder / "sweep.tsv", folder / "lower.tsv"]
    base.write(out[0], [r for r in rows if r["rate"] != "5e-6"])
    base.write(out[1], [r for r in rows if r["rate"] == "5e-6"])
    return out


def test_runs_rule_and_choices() -> None:
    with tempfile.TemporaryDirectory() as td, patch.object(fi.b9, "MODELS", tuple(MODELS)):
        d, rows = Path(td), run_rows(correct)
        values, collapsed, near = fi.load_runs(write_values(d, rows))
        assert len(values) == 1050 and len(collapsed) == 181 and set(near) == set(fi.FOUR)
        least = min(r["correct"] / 20 - 50 for r in rows if r["rate"] == "5e-5" and not r["collapsed"])
        assert abs(near["5e-5"] - least) < 1e-9
        loso, one = fi.picks(values, fi.FOUR), fi.picks(values, fi.FOUR, True)
        for k, got in loso.items():
            def score(r: str, seeds: list[int], k=k) -> Fraction:
                return sum(values[(*k, r, s)] for s in seeds)

            for r, s in got:
                rest = [x for x in fi.SEEDS if x != s]
                assert score(r, rest) == max(score(x, rest) for x in fi.FOUR), k
            assert [s for _, s in got] == list(fi.SEEDS) and len({r for r, _ in one[k]}) == 1
            assert score(one[k][0][0], list(fi.SEEDS)) == max(score(x, list(fi.SEEDS)) for x in fi.FOUR)
        assert any(len({r for r, _ in v}) > 1 for v in loso.values()), "the choice never differs between seeds"
        assert not any(r == "5e-6" for v in fi.picks(values, fi.THREE).values() for r, _ in v)
        for change, what in (({"collapsed": 1}, "the rule says False"), ({"status": "failed"}, "not finished"),
                             ({"seed": 1}, "repeated")):
            assert what in aborts(fi.load_runs, write_values(d, [{**rows[0], **change}, *rows[1:]])), change
        assert "not the 1050" in aborts(fi.load_runs, write_values(d, rows[1:]))


def world(d: Path) -> list[str]:
    inp = base.noisy_inputs(d)
    base.vision_inputs(d)
    rng = np.random.default_rng(9)
    gold = [{**r, "gold_seed3": repr(float(r["gold_seed42"]) + round(float(rng.standard_normal()), 2)),
             "gold_seed4": repr(float(r["gold_seed1"]) + round(float(rng.standard_normal()), 2))}
            for r in pb.read_tsv(str(d / "final_gold.tsv"))]
    for r in gold:
        r["gold_mean"] = repr(st.mean(float(r[f"gold_seed{s}"]) for s in (42, 1, 2, 3, 4)))
    rec = d / "rec"
    for rel, _ in fi.RECORD.values():
        (rec / rel).parent.mkdir(parents=True, exist_ok=True)
        (rec / rel).write_text("")
    base.write(rec / fi.RECORD["five_gold"][0], gold)
    sweep, lower = write_values(d, run_rows(correct))
    for name, p in (("sweep", sweep), ("lower", lower)):
        (rec / fi.RECORD[name][0]).write_bytes(p.read_bytes())
    for p in d.glob("c6x_frozen_*.tsv"):
        base.write(p, [{**r, "readout_md5": "x", **{f"{e}{x}": "1.0" if not x else "ok" for e in (
            "sfda", "transrate", "gbc") for x in ("", "_status")}} for r in pb.read_tsv(str(p))])
    return ["--executions", inp["executions"], "--scores", inp["nlp"], "--gold", inp["gold"], "--layers", *inp["layers"],
            "--frozen-kt", *inp["frozen"], "--c6-frozen", str(d), "--frozen", str(d), "--record", str(rec),
            "--repeats", "4", "--draws", "50", "--no-pin"]


def rho(x, y) -> float:
    return float(spearmanr(x, y)[0])


def test_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td, patch.object(fi.b9, "MODELS", tuple(MODELS)):
        d = Path(td)
        argv = world(d)
        with contextlib.redirect_stdout(io.StringIO()), patch.object(fi, "report", wraps=fi.report) as made:
            fi.main([*argv, "--out", str(d / "out")])
        text = (d / "out.md").read_text()
        a, got = made.call_args.args
        few = [r for r in got["tests"] if r["version"] != fi.RELIABLE]
        good, bad = ("\n".join(fi.report(a, {**got, **x})) for x in ({"passed": True}, {"passed": False, "tests": few}))
        assert len(few) == len(got["tests"]) - 2
        for note in ("check above FAILED", "no setting is reliable"):
            assert note not in good and note in bad, note
        assert "recorded in 14.28 and 14.35" in text and "read and is descriptive" in text
        tests = {(r["setting"], r["version"], r["estimator"]): r for r in pb.read_tsv(str(d / "out_tests.tsv"))}
        assert [k[0] for k in tests if k[1:] == (fi.ALL, "hscore")] == [fi.KT, fi.PUB, fi.OWN, fi.TUNED, fi.STD, fi.HET]
        assert {k[1] for k in tests if k[0] == fi.OWN} == {fi.ALL, "seeds 42, 1, 2 only", "without collapsed runs"}
        p = float(tests[(fi.TUNED, fi.ALL, "hscore")]["p"])
        assert f"p = {pb.q(p)}, so the NLP claim {'also covers' if p < 0.05 else 'covers only'}" in text
        assert f"{len(tests)} of {len(tests)} rows." in text and "TRIAL" in text
        rel = pb.read_tsv(str(d / "out_reliability.tsv"))
        count = {s: sum(r["setting"] == s for r in rel) for s in (fi.KT, fi.PUB, fi.OWN, fi.TUNED, fi.STD, fi.HET)}
        assert list(count.values()) == [7, 10, 10, 10, 7, 7] and len(rel) == 61
        assert {r["seeds"] for r in rel if r["setting"] == fi.TUNED} == {"3"}
        less = {r["target"]: r["seeds"] for r in rel if "without" in r["setting"]}
        assert abs(float(less.pop("rte cls")) - 7 / (6 / 6 + 1 / 5)) < 1e-12 and set(less.values()) == {"6"}
        gold = base.sn.t4.load_gold(Path(argv[5]))
        values, collapsed, _ = fi.load_runs([d / "sweep.tsv", d / "lower.tsv"])
        chosen = fi.picks(values, fi.FOUR)
        rows = {r["setting"]: r for r in pb.read_tsv(str(d / "out_settings.tsv"))}
        gaps = []
        scores = base.sn.t4.load_scores(argv[3])
        for t, q in fi.SETTINGS:
            ours = [float(st.mean(values[(t, q, m, *c)] for c in chosen[(t, q, m)])) for m in MODELS]
            six = [float(st.mean(values[(t, q, m, fi.REF, s)] for s in fi.SIX)) for m in MODELS]
            paper, froz = ([gold[(t, q)][m][k][0] for m in MODELS] for k in ("tuned", "frozen"))
            r = rows[f"{t} {q}"]
            assert abs(float(r["agreement_tuned"]) - rho(ours, paper)) < 1e-9
            assert abs(float(r["agreement_5e-5"]) - rho(six, paper)) < 1e-9
            x = [[scores[("hscore", t, q)][s][m] for m in MODELS] for s in c3.SEEDS]
            gaps.append(st.mean(rho(v, froz) - rho(v, ours) for v in x))
            assert abs(float(r["own_tuned_hscore_gap"]) - gaps[-1]) < 1e-9
            assert r["collapsed_5e-5"] == str(int((t, q) == ("rte", "cls"))) and r["runs_5e-5"] == "42"
        assert abs(float(tests[(fi.TUNED, fi.ALL, "hscore")]["gap"]) - st.mean(gaps)) < 1e-9
        ints = {(r["setting"], r["version"], r["quantity"], r["estimator"]): r
                for r in pb.read_tsv(str(d / "out_intervals.tsv"))}
        assert len(ints) == 18 and ints[(fi.TUNED, fi.ALL, "gap", "hscore")]["groups"] == "5"
        cut = ints[(fi.HET, "without BloodMNIST and EuroSAT", "gap", "hscore")]
        want = [float(r["hscore_gap"]) for r in rel if r["setting"] == fi.HET and r["target"] not in fi.LEFT_OUT]
        assert cut["targets"] == "5" and abs(float(cut["value"]) - st.mean(want)) < 1e-9
        for e in sn.ESTS:
            f, t, g = (float(ints[(fi.STD, fi.ALL, k, e)]["value"]) for k in ("rho_frozen", "rho_tuned", "gap"))
            assert abs(f - t - g) < 1e-9 and ints[(fi.STD, fi.ALL, "gap", e)]["targets"] == "6"
        assert not any("np." in x.read_text() for x in d.glob("out*")) and "—" not in text
        assert "exists" in aborts(fi.main, [*argv, "--out", str(d / "out")])
        assert "md5" in aborts(fi.main, [*argv[:-1], "--out", str(d / "pinned")])


def test_reproduction_stops_on_a_changed_line() -> None:
    def sets_of(seed: int) -> dict:
        def one(name: str, s: int) -> dict:
            return sn.from_seeds(name, table(seed + s, s), np.arange(7.0), EST)

        ten = [f"{t} {p}" for t, p in fi.SETTINGS]
        return {fi.PUB: [one(n, 5) for n in ten], fi.OWN: [one(n, 6) for n in ten], fi.TUNED: [one(n, 3) for n in ten],
                fi.KT: [one("a", 6)], fi.STD: [one("b", 5), one("c", 4)], fi.HET: [one("b", 3), one("c", 5)]}

    sets = sets_of(1)
    rel = [r for n, ts in sets.items() if n != fi.TUNED for r in sn.rel_rows(n, ts)]
    tests = [r for n, ts in sets.items() if n != fi.TUNED for r in fi.test_rows(n, fi.ALL, ts)]
    agree = {k: dict.fromkeys(fi.SETTINGS, v) for k, v in (("three", 0.25), (fi.TUNED, -0.5))}
    bridge = ("| setting | (b): tau-b | Spearman | same top-1 |\n|---|\n" + "".join(
        f"| {t} {p} | +0.1000 | +0.2500 | no | +0.1000 | -0.5000 | no |\n" for t, p in fi.SETTINGS))
    with tempfile.TemporaryDirectory() as td:
        files = {k: Path(td) / k for k in ("kt_nlp", "five", "tuned")}
        for p in files.values():
            p.write_text("")
        lines = {}
        for k in files:
            seen = []
            for _ in range(60):
                for n in files:
                    files[n].write_text("\n".join(lines.get(n, seen if n == k else [])) + "\n" + bridge)
                got = aborts(fi.reproduce, files, sets, tests, rel, sets[fi.TUNED], agree) if k != "tuned" or len(
                    seen) < 4 else ""
                if f"/{k}, first: " not in got:
                    break
                seen.append(got.split("first: ")[1])
            lines[k] = seen
        assert [len(lines[k]) for k in files] == [1 * 3 + 2 * 12, 2 * 4 + 4, 4], {k: len(v) for k, v in lines.items()}
        files["tuned"].write_text("\n".join(lines["tuned"]) + "\n" + bridge)
        assert "4 gap intervals and 20 agreement" in fi.reproduce(files, sets, tests, rel, sets[fi.TUNED], agree)
        files["tuned"].write_text("\n".join(lines["tuned"]) + "\n" + bridge.replace("-0.5000", "-0.5001", 1))
        assert "agreement with the published ranking" in aborts(fi.reproduce, files, sets, tests, rel, sets[fi.TUNED], agree)
        files["five"].write_text("\n".join(lines["five"]).replace("| yes |", "| no |", 1) + "\n")
        assert "recorded lines are not in" in aborts(fi.reproduce, files, sets, tests, rel, sets[fi.TUNED], agree)


def test_pins_match_the_files() -> None:
    for rel, want in fi.CODE.items():
        assert pb.md5(cv.REPO / rel) == want, rel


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
