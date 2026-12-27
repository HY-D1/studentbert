from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import statistics as st
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import spearmanr

from analysis import paperB_c3_layer_mean as c3
from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from tests.test_paperB_c3_layer_mean import MODELS, SRC, aborts, write_inputs


def close(a: float, b: float, tol: float = 1e-12) -> bool:
    return abs(a - b) < tol


def rho(x, y) -> float:
    return float(spearmanr(x, y)[0])


class NoNoise:
    def __init__(self) -> None:
        self.ties = np.random.default_rng(3)

    def standard_normal(self, shape) -> np.ndarray:
        return np.zeros(shape)

    def random(self, shape) -> np.ndarray:
        return self.ties.random(shape)


def make(rng, name: str = "t", m: int = 6, s: int = 4, noise: float = 0.5, seeds: int = 2) -> dict:
    y = np.arange(m)[:, None] + noise * rng.standard_normal((m, s))
    e = {k: [rng.standard_normal(m) for _ in range(seeds)] for k in ("a", "b")}
    return sn.from_seeds(name, y, rng.standard_normal(m), e)


def test_reliability_by_hand() -> None:
    y = [[1.0, 3.0], [2.0, 6.0], [6.0, 6.0]]
    t = sn.from_seeds("t", y, [1, 2, 3], {"a": [[1, 2, 3]]})
    assert close(t["msb"], 2 * np.var([2, 4, 6], ddof=1)) and close(t["msb"], 8.0)
    left = [[0.0, 0.0], [-1.0, 1.0], [1.0, -1.0]]
    assert close(t["mse"], sum(x * x for r in left for x in r) / 2) and t["df"] == 2
    ratio = t["mse"] / t["msb"]
    assert close(t["R"], 1 - ratio) and close(t["R"], 0.75)
    assert close(t["lo"], 1 - f_dist.ppf(0.975, 2, 2) * ratio)
    assert close(t["hi"], 1 - f_dist.ppf(0.025, 2, 2) * ratio)
    assert t["lo"] < 0 and not t["reliable"], "the lower limit rule"
    moved = sn.from_seeds("t", np.array(y) + [[10.0, -3.0]], [1, 2, 3], {"a": [[1, 2, 3]]})
    assert close(moved["R"], t["R"]), "a shift shared by all models of a seed is not noise"
    t = make(np.random.default_rng(8), m=7, s=6)
    for k, p in (("lo", 0.975), ("hi", 0.025)):
        assert close(t[k], 1 - f_dist.ppf(p, 6, 30) * t["mse"] / t["msb"]), "models first, then noise"
    assert abs(f_dist.ppf(0.975, 6, 30) - f_dist.ppf(0.975, 30, 6)) > 1


def test_nlp_reliability_and_reliable_rule() -> None:
    t = sn.from_sds("t", [10, 12, 14, 20], [1.0, 2.0, 1.0, 2.0], 5, [1, 2, 3, 4], {"a": None})
    assert close(t["mse"], 2.5) and t["df"] == 16 and t["S"] == 5 and t["ests"]["a"] is None
    assert close(t["msb"], 5 * np.var([10, 12, 14, 20], ddof=1))
    base = np.arange(40.0)
    msb = 5 * float(np.var(base, ddof=1))
    for r, want in ((0.51, True), (0.49, False)):
        x = sn.reliability(base, (1 - r) * msb, 5, 2000)
        assert close(x["R"], r) and x["reliable"] is want and x["lo"] < x["R"] < x["hi"], x
    x = sn.reliability(base, 0.4 * msb, 5, 4)
    assert x["R"] > 0.5 and x["lo"] < 0 and not x["reliable"]
    assert "must be positive" in aborts(sn.reliability, np.ones(3), 1.0, 3, 4)


def test_fake_gold_steps() -> None:
    y = [[5.0, 5.5], [9.0, 8.0], [1.0, 2.0], [7.0, 6.5]]
    t = sn.from_seeds("t", y, [0.4, 0.1, 0.3, 0.2], {"a": [[1, 2, 3, 4]]})
    f = sn.fake_means(t, 3, NoNoise())
    want = np.array([8.5, 1.5, 6.75, 5.25])
    want = want.mean() + math.sqrt(t["R"]) * (want - want.mean())
    assert f.shape == (3, 4) and np.allclose(f, want), "frozen order, then the shrink"
    low = {**t, "R": -0.4}
    assert np.allclose(sn.fake_means(low, 2, NoNoise()), t["means"].mean()), "R below 0 counts as 0"
    g = sn.fake_means(t, 200000, np.random.default_rng(1)) - want
    assert close(g.std(), math.sqrt(t["mse"] / 2), 0.01) and close(g.mean(), 0, 0.01)
    tied = sn.from_seeds("t", y, [0.4, 0.1, 0.1, 0.4], {"a": [[1, 2, 3, 4]]})
    f = sn.fake_means(tied, 400, NoNoise())
    order = f.argsort(axis=1).argsort(axis=1)
    assert ({tuple(sorted(r)) for r in order[:, [1, 2]]}, {tuple(sorted(r)) for r in order[:, [0, 3]]}
            ) == ({(0, 1)}, {(2, 3)})
    assert 0.4 < (order[:, 1] == 0).mean() < 0.6 and 0.4 < (order[:, 0] == 2).mean() < 0.6


def test_gap_and_p_against_a_plain_loop() -> None:
    rng = np.random.default_rng(5)
    ts = [make(rng, str(i), noise=2.0) for i in range(3)]
    fr = [make(np.random.default_rng(6), "x", m=6)["frozen"] for _ in range(1)][0]
    est = [[3.0, 3.0, 1.0, 2.0, 5.0, 4.0], [6.0, 5.0, 4.0, 3.0, 2.0, 2.0]]
    y = np.arange(6)[:, None] + rng.standard_normal((6, 4))
    ts.append(sn.from_seeds("tied", y, fr, {"a": est, "b": None}))
    for e in ("a", "b"):
        assert ts[0]["ests"][e]["units"].shape == (2, 6)
    want = st.mean(rho(x, fr) - rho(x, y.mean(axis=1)) for x in est)
    assert close(ts[-1]["ests"]["a"]["gap"], want)
    got = sn.noise_test(ts, draws=300)
    fake_rng = np.random.default_rng(0)
    fakes = [sn.fake_means(t, 300, fake_rng) for t in ts]
    units = {"a": ts, "b": ts[:3]}
    for e, used in units.items():
        gaps = []
        for d in range(300):
            per = []
            for t, f in zip(used, fakes, strict=False):
                v = t["ests"][e]
                per.append(v["rho_frozen"] - st.mean(rho(u, f[d]) for u in v["units"]))
            gaps.append(st.mean(per))
        obs = st.mean(t["ests"][e]["gap"] for t in used)
        assert got[e]["targets"] == len(used) and close(got[e]["gap"], obs)
        assert close(got[e]["p"], (1 + sum(g >= obs - 1e-12 for g in gaps)) / 301), e
    again = sn.noise_test(ts, draws=300)
    assert again == got, "every call starts a new default_rng(0)"
    assert sn.noise_test([]) == {}


def test_corrected_gap_and_holm() -> None:
    rng = np.random.default_rng(2)
    good, bad = make(rng, "good", m=8, s=6), make(rng, "bad", noise=80.0)
    assert good["reliable"] and not bad["reliable"]
    c = sn.corrected([good, bad], "a")
    v = good["ests"]["a"]
    assert c["targets"] == 1 and close(c["gap"], v["gap"])
    for k in ("R", "hi"):
        want = v["rho_frozen"] - max(-1, min(1, st.mean(v["rho_each"].tolist())
                                             / math.sqrt(good[k])))
        assert close(c[f"gap_{k}"], want)
    seeds = {**good, "R": 0.8, "ests": {"a": {**v, "rho_each": np.array([1.0, 0.9, 0.5])}}}
    assert close(sn.corrected([seeds], "a")["gap_R"], v["rho_frozen"] - 0.8 / math.sqrt(0.8))
    top = sn.from_seeds("top", np.arange(8)[:, None] + 0.8 * rng.standard_normal((8, 6)),
                        np.arange(8), {"a": [np.arange(8)]})
    if close(top["ests"]["a"]["rho_each"][0], 1.0):
        assert close(sn.corrected([top], "a")["gap_R"], 0.0), "limited to 1"
    assert sn.corrected([bad], "a") is None
    h = sn.holm({"x": 0.01, "y": 0.04, "z": 0.03, "w": 0.5})
    assert close(h["x"], 0.04) and close(h["z"], 0.09) and close(h["y"], 0.09)
    assert close(h["w"], 0.5)


def test_simulation_rule_and_shapes() -> None:
    def rows(null: int, high: int) -> list[dict]:
        base = {"table": "main", "repeats": 100}
        return ([{**base, "corr": 1.0, "R": 0.3, "hits": null if i == 0 else 0} for i in range(12)]
                + [{**base, "corr": 0.5, "R": 0.9, "hits": high if i == 0 else 99}
                   for i in range(4)] + [{**base, "corr": 0.8, "R": 0.9, "hits": 0}])

    assert sn.sim_verdict(rows(7, 80)) == (True, True)
    assert sn.sim_verdict(rows(8, 80)) == (False, True)
    assert sn.sim_verdict(rows(7, 79)) == (True, False)
    assert "expected 12 and 4" in aborts(sn.sim_verdict, rows(7, 80)[1:])
    rng = np.random.default_rng(0)
    rs = [sn.sim_target(12, 3, False, 0.5, 0.6, rng) for _ in range(1500)]
    truth = st.mean(t["mse"] / t["S"] for t in rs)
    assert close(truth, 0.4 / 0.6, 0.04), truth
    assert all(t["df"] == 22 for t in rs)
    rs = [sn.sim_target(7, 5, True, 1.0, 0.9, rng) for _ in range(1500)]
    assert close(st.mean(t["mse"] / t["S"] for t in rs), 1 / 9, 0.01) and rs[0]["df"] == 28
    noisy = [sn.sim_target(12, 3, False, 1.0, 0.9, rng, True) for _ in range(1500)]
    assert close(st.mean(t["mse"] / t["S"] for t in noisy), (11 + 100) / 12 / 9, 0.15)
    e = [t["ests"]["est"]["rho_frozen"] for t in rs]
    assert 0.65 < st.mean(e) < 0.85, "estimator and frozen quality correlate at 0.8"
    for corr in sn.CORRS:
        t = sn.sim_target(20000, 3, False, corr, 0.9999, rng)
        assert close(float(np.corrcoef(t["frozen"], t["means"])[0, 1]), corr, 0.02), corr


def test_simulation_counts() -> None:
    size = (12, 3, 7, False)
    none, shift = (sn.sim_case(size, c, 0.9, 20, 200, [1, 2]) for c in (1.0, 0.0))
    assert none["hits"] <= 4 and none["reliable_hits"] <= 4, none
    assert shift["hits"] == shift["reliable_hits"] == 20 and shift["reliable_runs"] == 20, shift
    flags, real = [], sn.sim_target
    sn.sim_target = lambda *a: flags.append(a[-1]) or real(*a)
    try:
        sn.sim_case(size, 1.0, 0.9, 2, 20, [1, 2], noisy=2)
    finally:
        sn.sim_target = real
    assert flags == ([True] * 2 + [False] * 5) * 2


def simulate(d: Path) -> str:
    out = d / "sim"
    with contextlib.redirect_stdout(io.StringIO()):
        sn.main(["simulate", "--repeats", "4", "--draws", "50", "--out", str(out), "--no-pin"])
    return str(out)


def test_simulation_must_be_saved_first() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        assert "run and save 5d first" in aborts(sn.read_simulation, str(d / "sim"), False)
        out = simulate(d)
        rows = sn.pb.read_tsv(out + ".tsv")
        assert len(rows) == 42 and {r["table"] for r in rows} == {"main", "one noisy model"}
        verdict, power = sn.read_simulation(out, False)
        assert verdict in ("SIMULATION PASS", "SIMULATION FAIL")
        assert {k: len(v) for k, v in power.items()} == dict.fromkeys(sn.SIZES, 6)
        assert "is a trial" in aborts(sn.read_simulation, out, True)
        assert "exists" in aborts(sn.main, ["simulate", "--out", out, "--no-pin"])
        assert "does not exist" in aborts(sn.main, ["simulate", "--out", str(d / "x" / "y"), "--no-pin"])
        Path(out + ".tsv").write_text(Path(out + ".tsv").read_text() + "\n")
        assert "does not name the md5" in aborts(sn.read_simulation, out, False)


def noisy_inputs(d: Path) -> dict:
    inp = write_inputs(d)
    rng = np.random.default_rng(11)
    ex = sn.pb.read_tsv(inp["executions"])
    for r in ex:
        r["value"] = repr(float(r["value"]) + 0.001 * float(rng.standard_normal()))
    write(Path(inp["executions"]), ex)
    p = Path(inp["gold"])
    rows = []
    for r in csv.DictReader(p.read_text().splitlines()[1:], delimiter="\t"):
        mnli = (r["dataset"], r["pooling"]) == ("mnli", "mean")
        rows.append({**r, "tuned_sd": "60.0" if r["dataset"] == "agnews" else "0.4",
                     "frozen_mean": repr(100 - float(r["frozen_mean"])) if mnli else r["frozen_mean"]})
    write(p, rows)
    tuned = [{"target": t, "source": c.removeprefix("src:"), "rate": r, "seed": s,
              "test_auc": repr(0.7 + 0.01 * i + 0.002 * float(rng.standard_normal())),
              "four_rate_choice": int(r == "1e-3")}
             for t in c3.TARGETS for i, c in enumerate(SRC) for r in ("1e-3", "1e-4")
             for s in c3.SEEDS]
    own = [{"rate": r, "model": m, "task": t, "pooling": p, "seed": s, "status": "finished",
            "correct": 1500 + 20 * i + int(rng.integers(0, 15)), "n_val": 2000}
           for r in ("5e-5", "5e-6") for i, m in enumerate(MODELS) for t in c3.NLP_TASKS
           for p in c3.POOLINGS for s in (42, 1, 2, 3, 4, 5)]
    write(d / "kt_tuned.tsv", tuned)
    write(d / "own.tsv", own)
    return inp


def write(p: Path, rows: list[dict]) -> None:
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def kt_nlp(d: Path, inp: dict, sim: str, out: str) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        sn.main(["kt-nlp", "--executions", inp["executions"], "--frozen-cells", inp["cells"],
                 "--scores", inp["nlp"], "--gold", inp["gold"], "--kt-tuned",
                 str(d / "kt_tuned.tsv"), "--nlp-own", str(d / "own.tsv"), "--layers",
                 *inp["layers"], "--frozen-kt", *inp["frozen"], "--simulation", sim, "--out",
                 str(d / out), "--no-pin"])
    return (d / f"{out}.md").read_text()


def vision_inputs(d: Path) -> None:
    rng = np.random.default_rng(4)
    old, final, table = [], [], []
    names = {"c6": list(sn.OLD_TARGETS), "c6x": list(sn.NEW_TARGETS)}
    for z, ms in cv.ZOOS.items():
        for prefix, targets in names.items():
            for t in targets:
                rows = []
                side = (z, t) == ("standard", "dtd")
                for i, m in enumerate(ms):
                    noise = 30 if t == "eurosat" else 1
                    y = [round(80 + i + noise * float(x), 2) for x in rng.standard_normal(3)]
                    gold = {"zoo": z, "target": t, "model": m, "gold_mean": repr(sum(y) / 3),
                            **{f"gold_seed{s}": repr(v) for s, v in zip(c3.SEEDS, y, strict=True)}}
                    final.append(gold)
                    if prefix == "c6":
                        old.append(gold)
                    ref, h, lm = (repr(float(x)) for x in 60 + 10 * rng.random(3))
                    row = {"target": t, "model": m, "zoo": z, "n_val": 10, "n_test": 10,
                           "hscore": h, "logme": lm, "logme_converged": "True", "ref_C": "1.0",
                           "ref_val_acc_pts": "50", "ref_test_acc_pts": ref,
                           "ref_converged": "True", "val_acc_pts_C1": "50"}
                    for e in c3.PRIMARY:
                        bad = side and i > 7
                        row[f"{e}_status"] = "not defined: rank" if bad else "ok"
                        row[f"{e}_trainval"] = row[e]
                        row[f"{e}_trainval_status"] = "ok"
                        row[e] = "nan" if bad else row[e]
                    rows.append(row)
                write(d / f"{prefix}_frozen_{z}_{t}.tsv", rows)
                if prefix == "c6":
                    gap = {}
                    y = [float(g["gold_mean"]) for g in final[-len(ms):]]
                    for e in c3.PRIMARY:
                        x = [float(r[e]) for r in rows]
                        gap[f"{e}_gap"] = repr(rho(x, [float(r["ref_test_acc_pts"]) for r in rows])
                                               - rho(x, y))
                    table.append({"zoo": z, "target": t, "gold": "mean", **gap})
    write(d / "old_gold.tsv", old)
    write(d / "final_gold.tsv", final)
    write(d / "table.tsv", table)


def vision(d: Path, sim: str, out: str, *new: str) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        sn.main(["vision", "--c6-frozen", str(d), "--frozen", str(d), "--c6-gold",
                 str(d / "old_gold.tsv"), "--c6-table", str(d / "table.tsv"), "--final-gold",
                 str(d / "final_gold.tsv"), "--new-targets", *(new or sn.NEW_TARGETS), "--first",
                 str(d / "first"), "--simulation", sim, "--out", str(d / out), "--no-pin"])
    return (d / f"{out}.md").read_text()


def gap_over(rel: list[dict], setting: str, e: str, drop: str = "", kept: bool = False) -> float:
    v = [float(r[f"{e}_gap"]) for r in rel if r["setting"] == setting and r["target"] != drop
         and (r["reliable"] == "1" or not kept)]
    return st.mean(x for x in v if not math.isnan(x))


def readings(rep: str) -> dict:
    lines = rep.split("Reading of the main tests:")[1].split("##")[0].strip().splitlines()
    return dict(x.removeprefix("- ").split(": ", 1) for x in lines)


def check_readings(rep: str, tests: list[dict]) -> None:
    main = {f"{r['setting']}, {r['estimator']}": float(r["p"]) for r in tests
            if r["version"] == "all targets"}
    said = readings(rep)
    assert set(said) == set(main) and len(main) == 4
    for k, p in main.items():
        assert said[k].startswith("larger than" if p < 0.05 else "could be"), (k, p, said[k])


def test_report_reads_p_and_names_what_is_missing() -> None:
    row = {"estimator": "hscore", "targets": 7, "gap": 0.2, "fake_mean": 0.1, "fake_95": 0.15}
    rel = [{"setting": s, "target": "t", "models": 7, "seeds": 6, "R": 0.4, "lo": 0.1, "hi": 0.6,
            "reliable": 0, "hscore_gap": 0.2, "logme_gap": 0.2} for s in ("A", "B")]
    tests = [{**row, "setting": s, "version": "all targets", "p": p}
             for s, p in (("A", 0.049), ("B", 0.05))]
    tests.append({**row, "setting": "B", "version": "reliable targets only", "p": 0.01})
    with tempfile.TemporaryDirectory() as td:
        def text(name: str, verdict: str) -> str:
            a = argparse.Namespace(out=f"{td}/{name}", simulation="sim", step="kt-nlp")
            with contextlib.redirect_stdout(io.StringIO()):
                sn.report("x", a, ["c"], verdict, {"A": ["1%"], "B": ["88%"]}, rel, tests, [], {})
            return Path(f"{td}/{name}.md").read_text()

        good, bad = text("good", "SIMULATION PASS"), text("bad", "SIMULATION FAIL")
    said = readings(good)
    assert said["A, hscore"] == "larger than seed noise alone would give."
    assert said["B, hscore"].startswith("could be seed noise") and "88%" in said["B, hscore"]
    assert "none in 5c: A, hscore." in good
    assert "5d failed" not in good and "5b is then not used in the main text" in bad


def test_both_steps_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        sim, inp = simulate(d), noisy_inputs(d)
        rep = kt_nlp(d, inp, sim, "first")
        tests = sn.pb.read_tsv(str(d / "first_tests.tsv"))
        assert [(r["setting"], r["version"], r["targets"]) for r in tests
                if r["estimator"] == "hscore" and r["version"] != "reliable targets only"] == [
            ("knowledge tracing", "all targets", "7"), ("NLP", "all targets", "10"),
            ("NLP", "without MNLI mean pooling", "9"),
            ("knowledge tracing", "four-rate tuned gold (14.27), 3 seeds", "7"),
            ("NLP", "own runs at 5e-5 (14.25), 6 seeds", "10")], tests
        rel = sn.pb.read_tsv(str(d / "first_reliability.tsv"))
        assert [sum(r["setting"] == k for r in rel) for k in ("knowledge tracing", "NLP")] == [7, 10]
        assert {r["seeds"] for r in rel} == {"6", "5", "3"} and len(rel) == 34
        assert {r["seeds"] for r in rel if "own runs" in r["setting"]} == {"6"}
        check_readings(rep, tests)
        got = {(r["setting"], r["version"], r["estimator"]): float(r["gap"]) for r in tests}
        for e in sn.ESTS:
            assert close(got[("NLP", "without MNLI mean pooling", e)],
                         gap_over(rel, "NLP", e, "mnli mean"))
            for k in ("knowledge tracing", "NLP"):
                assert close(got[(k, "all targets", e)], gap_over(rel, k, e))
                if (k, "reliable targets only", e) in got:
                    assert close(got[(k, "reliable targets only", e)], gap_over(rel, k, e, kept=True))
        assert {r["reliable"] for r in rel if r["setting"] == "NLP"} == {"0", "1"}, "both kinds"
        assert "Holm" not in rep and "5c. Corrected gap" in rep
        assert not any("np." in p.read_text() for p in d.glob("first*"))

        vision_inputs(d)
        rep = vision(d, sim, "vis")
        tests = {(r["setting"], r["version"], r["estimator"]): r
                 for r in sn.pb.read_tsv(str(d / "vis_tests.tsv"))}
        std, het = "standard zoo", "heterogeneous zoo"
        assert tests[(std, "all targets", "hscore")]["targets"] == "6", "DTD enters 5a only"
        assert tests[(het, "all targets", "logme")]["targets"] == "7"
        assert tests[(std, "without BloodMNIST", "hscore")]["targets"] == "5"
        assert tests[(std, "DTD scored on training and validation images", "logme")]["targets"] == "7"
        assert tests[(het, f"without {sn.NOISY_MODEL}", "hscore")]["targets"] == "7"
        rel = sn.pb.read_tsv(str(d / "vis_reliability.tsv"))
        assert {r["models"] for r in rel if "without" in r["setting"]} == {"11"} and len(rel) == 21
        assert sum(r["hscore_gap"] == "nan" for r in rel) == 1
        check_readings(rep, list(tests.values()))
        for z in (std, het):
            assert {r["reliable"] for r in rel if r["setting"] == z} == {"0", "1"}, "both kinds"
            assert (z, "reliable targets only", "hscore") in tests
        less = f"without {sn.NOISY_MODEL}"
        for e in sn.ESTS:
            for z in (std, het):
                assert close(float(tests[(z, "without BloodMNIST", e)]["gap"]),
                             gap_over(rel, z, e, "bloodmnist"))
                if (z, "reliable targets only", e) in tests:
                    assert close(float(tests[(z, "reliable targets only", e)]["gap"]),
                                 gap_over(rel, z, e, kept=True))
            gold = [r for r in sn.pb.read_tsv(str(d / "final_gold.tsv"))
                    if r["zoo"] == "hetero" and r["model"] != sn.NOISY_MODEL]
            want = []
            for t in (*sn.OLD_TARGETS, *sn.NEW_TARGETS):
                name = f"c6{'x' if t in sn.NEW_TARGETS else ''}_frozen_hetero_{t}.tsv"
                cell = {r["model"]: r for r in sn.pb.read_tsv(str(d / name))}
                g = [r for r in gold if r["target"] == t]
                x, ref = ([float(cell[r["model"]][k]) for r in g] for k in (e, "ref_test_acc_pts"))
                want.append(rho(x, ref) - rho(x, [float(r["gold_mean"]) for r in g]))
            assert close(float(tests[(het, less, e)]["gap"]), st.mean(want))
        assert rep.count("| standard zoo | hscore |") >= 2 and "Holm-adjusted p over the 8" in rep

        assert "repeats a target" in aborts(vision, d, sim, "v2", "dtd", "dtd")
        first = (d / "first_tests.tsv").read_text()
        (d / "first_tests.tsv").write_text(first + "\n")
        assert "does not name the md5" in aborts(vision, d, sim, "v2")
        (d / "first_tests.tsv").write_text(first)
        p = d / "c6x_frozen_hetero_dtd.tsv"
        dtd = p.read_text()
        p.write_text((d / "c6x_frozen_hetero_aircraft.tsv").read_text())
        assert "holds a row of hetero aircraft" in aborts(vision, d, sim, "v2")
        p.write_text(dtd)
        gold = (d / "final_gold.tsv").read_text()
        (d / "final_gold.tsv").write_text(gold.replace("\tdtd\t", "\tdtd2\t"))
        assert "does not cover exactly" in aborts(vision, d, sim, "v2")
        (d / "final_gold.tsv").write_text(gold)
        rows = sn.pb.read_tsv(str(d / "table.tsv"))
        rows[0]["logme_gap"] = repr(float(rows[0]["logme_gap"]) + 1e-6)
        write(d / "table.tsv", rows)
        assert "14.14 has" in aborts(vision, d, sim, "v3")


def test_input_checks() -> None:
    y = [[1.0, 2.0], [2.0, 3.5], [3.0, 5.0]]
    ok = {"a": [[1, 2, 3]]}
    assert "differ from the mean" in aborts(sn.from_seeds, "t", y, [1, 2, 3], ok, [1.0, 2.0, 3.0])
    assert "finite" in aborts(sn.from_seeds, "t", [[1.0, math.nan], *y[1:]], [1, 2, 3], ok)
    assert "3 finite values" in aborts(sn.from_seeds, "t", y, [1, math.nan, 3], ok)
    assert "constant ranking" in aborts(sn.from_seeds, "t", y, [1, 1, 1], ok)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        inp = noisy_inputs(d)
        gold = sn.t4.load_gold(Path(inp["gold"]))
        scores = c3.nlp_complete(sn.t4.load_scores(inp["nlp"]), gold, "x")
        rows = sn.pb.read_tsv(str(d / "own.tsv"))
        write(d / "own.tsv", rows[1:])
        assert "lacks a 5e-5 run" in aborts(sn.own_nlp, str(d / "own.tsv"), gold, scores, (42, 1))
        rows[0]["status"] = "failed"
        write(d / "own.tsv", rows)
        assert "not finished" in aborts(sn.own_nlp, str(d / "own.tsv"), gold, scores, (42, 1))
        rows = sn.pb.read_tsv(str(d / "kt_tuned.tsv"))
        write(d / "kt_tuned.tsv", rows[1:])
        assert "3 seeds" in aborts(sn.tuned_kt, str(d / "kt_tuned.tsv"))
        write(d / "kt_tuned.tsv", [rows[0], *rows])
        assert "two chosen rates" in aborts(sn.tuned_kt, str(d / "kt_tuned.tsv"))


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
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
