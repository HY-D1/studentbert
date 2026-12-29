from __future__ import annotations

import contextlib
import functools
import io
import json
import math
import statistics as st
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import kendalltau

from analysis import intervals as iv
from analysis import paperB_c3_layer_mean as c3
from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from analysis import paperB_stats as pb
from analysis import paperB_vision_checks as ck
from analysis import paperB_vision_extension as vx
from analysis import paperB_vision_five_seeds as sf
from scripts import c6x_cases as cs
from scripts import c6x_finetune as cf
from scripts import c6x_seeds as sd
from tests.test_paperB_c6_vision import aborts
from tests.test_paperB_seed_noise import rho, write
from tests.test_paperB_vision_checks import ACC, table_rows

N_VAL, N_TEST = 40, 500
Y = {"val": np.arange(N_VAL) % 4, "test": np.arange(N_TEST) % 4}
TIED = ("standard", "aircraft")
ESTIMATORS = (*vx.MAIN, *vx.OTHERS, *(f"{e}_trainval" for e in vx.MAIN))


def quiet(fn, *a) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        fn(*a)


def lr_of(z: str, t: str, i: int) -> float:
    grid = cf.GRIDS["old" if t in vx.OLD else "new"][z]
    return grid[i % len(grid)]


def hits_of(rng: np.random.Generator, z: str, t: str, i: int) -> dict[int, int]:
    if (z, t) == TIED and i < 2:
        return dict(zip(sf.ALL_SEEDS, (480, 480, 482, 484, 481) if i else (481, 480, 482, 480, 484),
                        strict=True))
    noise = 40 if t == "bloodmnist" else 6
    return {s: int(min(479, 380 + 6 * i + noise * abs(x)))
            for s, x in zip(sf.ALL_SEEDS, rng.standard_normal(5), strict=True)}


def write_run(root: Path, z: str, t: str, m: str, lr: float, s: int, hits: int) -> Path:
    p = root / t / m / f"lr{lr:g}_seed{s}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    pred = {k: np.where(np.arange(len(y)) < (hits if k == "test" else 20), y, y + 1)
            for k, y in Y.items()}
    np.savez(p.with_suffix(".npz"), **{f"{k}_labels": y for k, y in Y.items()},
             **{f"{k}_preds": v for k, v in pred.items()})
    p.write_text(json.dumps({
        "target": t, "model": m, "zoo": z, "lr": lr, "seed": s, "steps": 1, "nonfinite_losses": 0,
        **{f"n_{k}": len(y) for k, y in Y.items()},
        **{f"{k}_acc_pts": 100.0 * float((pred[k] == y).mean()) for k, y in Y.items()},
        "script_md5": cf.CODE["scripts/c6_finetune.py"],
        "preds_md5": cv.md5(p.with_suffix(".npz"))}))
    return p


def frozen_rows(rng: np.random.Generator, z: str, t: str) -> list[dict]:
    out = []
    for i, m in enumerate(cv.ZOOS[z]):
        ref = 100.0 * (370 + 7 * i + int(rng.integers(0, 30))) / N_TEST
        row = {"target": t, "model": m, "zoo": z, "n_val": N_VAL, "n_test": N_TEST, "ref_C": "1.0",
               "ref_val_acc_pts": "50", "ref_test_acc_pts": repr(ref), "ref_converged": "True",
               "logme_converged": "True", "val_acc_pts_C1": "50", "readout_md5": "x"}
        for e in ESTIMATORS:
            bad = (z, t) == ("standard", "dtd") and i > 7 and e in vx.MAIN
            row |= {e: "nan" if bad else repr(i + 4 * float(rng.random())),
                    f"{e}_status": "not defined: rank" if bad else "ok"}
        out.append(row)
    return out


def save_simulation(d: Path, name: str, null_hits: int) -> str:
    rows = [{"table": "main", "size": n, "corr": c, "R": r, "repeats": 100,
             "hits": null_hits if c == 1.0 else 90} for n in sf.SIZES for c in sn.CORRS for r in sn.RELS]
    md5 = sn.write_tsv(d / f"{name}.tsv", rows)
    word = "PASS" if all(sf.sim_verdict(rows)) else "FAIL"
    (d / f"{name}.md").write_text(f"Table md5 {md5}.\n\nSIMULATION {word}\n")
    return str(d / name)


def recorded_reports(d: Path, cases: dict, frozen: dict) -> None:
    write(d / "table.tsv", table_rows(d))
    write(d / "imagenet.tsv", [{"model": m, "acc1": repr(x)} for m, x in ACC.items()])
    first = [{"setting": s, "version": "all targets", "estimator": e, "p": p}
             for s, p in (("knowledge tracing", 0.0005), ("NLP", 0.02)) for e in sn.ESTS]
    write(d / "first_tests.tsv", first)
    (d / "first.md").write_text(pb.md5(d / "first_tests.tsv"))
    quiet(sn.main, ["simulate", "--repeats", "1", "--draws", "20", "--out", str(d / "sim3"), "--no-pin"])
    common = ["vision", "--c6-frozen", str(d), "--c6-gold", str(d / "old_gold.tsv"), "--c6-table",
              str(d / "table.tsv"), "--frozen", str(d), "--final-gold", str(d / "final_gold.tsv"),
              "--new-targets", *vx.NEW, "--no-pin"]
    for rel in ("paperB_additional", "paperB_seed_noise"):
        (d / "rec" / rel).mkdir(parents=True)
    quiet(sn.main, [*common, "--first", str(d / "first"), "--simulation", str(d / "sim3"), "--out",
                    str(d / "rec/paperB_seed_noise/vision")])
    quiet(ck.main, [*common, "--imagenet", str(d / "imagenet.tsv"), "--out",
                    str(d / "rec/paperB_additional/4ab_vision")])
    full = {k: {**c, "before": c["after"], "steps": {1}} for k, c in cases.items()}
    res = vx.final_outcomes(full, frozen)
    with patch.object(vx, "balanced_cell", lambda cell, cases, z, t, *_: (
            cell, {m: cases[(z, t, m)]["after"] for m in cell})):
        L = [*vx.experiment_1(full, frozen, list(vx.OLD), {k: c["after"] for k, c in full.items()}),
             *vx.experiment_2(full, frozen, res, list(vx.NEW), type("A", (), {"runs": "", "frozen": ""})),
             *vx.reading(res, list(vx.NEW), [])]
    (d / "rec/paperB_additional/vision_extension.md").write_text("\n".join(L) + "\n")
    for src, name in (("final_gold.tsv", "paperB_additional/vision_extension_gold.tsv"),
                      ("first_tests.tsv", "paperB_seed_noise/kt_nlp_tests.tsv")):
        (d / "rec" / name).write_bytes((d / src).read_bytes())


@functools.cache
def world() -> tuple[Path, dict, dict, dict]:
    d, rng = Path(tempfile.mkdtemp()), np.random.default_rng(3)
    hits, cases = {}, {}
    for z, ms in cv.ZOOS.items():
        for t in cs.ORDER:
            write(d / f"{'c6' if t in vx.OLD else 'c6x'}_frozen_{z}_{t}.tsv", frozen_rows(rng, z, t))
            for i, m in enumerate(ms):
                h = hits[(z, t, m)] = hits_of(rng, z, t, i)
                k, lr = sum(h[s] for s in sf.OLD_SEEDS), lr_of(z, t, i)
                cases[(z, t, m)] = {"n": (N_VAL, N_TEST), "after": {
                    "lr": lr, "edge": i == 0, "rates": [lr], "val": 50.0, "hits": k,
                    "mean": 100 * k / (3 * N_TEST),
                    **{s: 100.0 * float((np.arange(N_TEST) < h[s]).mean()) for s in sf.OLD_SEEDS}}}
                for s in sf.NEW_SEEDS:
                    write_run(d / "runs", z, t, m, lr, s, h[s])
    frozen = cv.load_frozen(d, False) | {(z, t): vx.new_frozen(d, z, t) for z in cv.ZOOS for t in vx.NEW}
    vx.write_gold(d / "final_gold.tsv", cases, frozen)
    write(d / "old_gold.tsv", [r for r in pb.read_tsv(str(d / "final_gold.tsv")) if r["target"] in vx.OLD])
    for name, ts in (("old", vx.OLD), ("new", vx.NEW)):
        write(d / f"{name}_splits.tsv", [
            {"target": t, "split": s, "source": s, "index": i, "label": int(v)}
            for t in ts for s, y in Y.items() for i, v in enumerate(y)])
    recorded_reports(d, cases, frozen)
    save_simulation(d, "pass", 5)
    save_simulation(d, "fail", 8)
    return d, hits, cases, frozen


def args(d: Path, sim: str, out: str) -> list[str]:
    return ["analyze", "--record", str(d / "rec"), "--c6-frozen", str(d), "--frozen", str(d),
            "--c6-splits", str(d / "old_splits.tsv"), "--c6x-splits", str(d / "new_splits.tsv"),
            "--imagenet", str(d / "imagenet.tsv"), "--runs", str(d / "runs"), "--simulation",
            str(d / sim), "--out", str(d / out), "--no-pin"]


@functools.cache
def result(sim: str = "pass") -> tuple[str, Path]:
    d = world()[0]
    quiet(sf.main, args(d, sim, f"five_{sim}"))
    return (d / f"five_{sim}.md").read_text(), d / f"five_{sim}"


def part(text: str, start: str, stop: str = "\n#") -> list[list[str]]:
    body = text.split(start, 1)[1].split(stop, 1)[0]
    return [[c.strip() for c in x.strip("|").split("|")] for x in sf.data_rows(body.splitlines())]


def q4(x: float) -> str:
    return pb.q(float(x), "0.0001", True)


def test_pins_and_seeds_match_the_files() -> None:
    for rel, want in sf.CODE.items():
        assert pb.md5(cv.REPO / rel) == want, rel
    assert sf.NEW_SEEDS == sd.SEEDS and sf.OLD_SEEDS == cv.SEEDS == c3.SEEDS
    assert sf.RECORD["gold"][1] == sd.GOLD_MD5 and str(sd.GOLD).endswith(sf.RECORD["gold"][0])
    assert sf.CODE[sf.DESIGN] == sd.CODE[sf.DESIGN]


def test_the_gold_uses_all_five_seeds_and_whole_counts() -> None:
    _, hits, _, frozen = world()
    text, stem = result()
    rows = {(r["zoo"], r["target"], r["model"]): r for r in pb.read_tsv(f"{stem}_gold.tsv")}
    assert set(rows) == set(hits)
    for k, h in hits.items():
        assert float(rows[k]["gold_mean"]) == 100 * sum(h.values()) / (5 * N_TEST), k
        assert all(math.isclose(float(rows[k][f"gold_seed{s}"]), 100 * h[s] / N_TEST) for s in h), k
        low = sum(h.values()) < 5 * round(frozen[k[:2]][k[2]]["ref"] * N_TEST / 100)
        assert rows[k]["below_ref"] == str(int(low)), k
    a, b = cv.STANDARD[:2]
    assert hits[(*TIED, a)] != hits[(*TIED, b)]
    line = next(r for r in part(text, "## Outcome 2") if tuple(r[:2]) == TIED)
    assert line[4] == f"{a} = {b}", "equal totals must give equal golds"


def test_outcomes_1_and_2_by_hand() -> None:
    _, hits, _, frozen = world()
    text, _ = result()
    rows = part(text, "## Outcome 1")
    assert [r[0] for r in rows] == list(cs.ORDER)
    for t, n, mean, median in rows:
        d = [100 * ((h[3] + h[4]) / 2 - (h[42] + h[1] + h[2]) / 3) / N_TEST
             for k, h in hits.items() if k[1] == t]
        assert n == "23" and abs(float(mean) - st.mean(d)) < 0.00501, (t, mean, st.mean(d))
        assert abs(float(median) - st.median(d)) < 0.00501, (t, median)
    for z, t, tau, _, _, low3, low5 in part(text, "## Outcome 2", "Seed spread"):
        hs = [hits[(z, t, m)] for m in cv.ZOOS[z]]
        ref = [round(frozen[(z, t)][m]["ref"] * N_TEST / 100) for m in cv.ZOOS[z]]
        three, five = [h[42] + h[1] + h[2] for h in hs], [sum(h.values()) for h in hs]
        assert tau == q4(kendalltau(three, five)[0]), (z, t)
        assert low3 == f"{sum(a < 3 * r for a, r in zip(three, ref, strict=True))} of {len(hs)}"
        assert low5 == f"{sum(a < 5 * r for a, r in zip(five, ref, strict=True))} of {len(hs)}"
    spread = {tuple(r[:3]): r for r in part(text, "Seed spread against model spread", "\n## ")}
    for n, seeds in (("3", sf.OLD_SEEDS), ("5", sf.ALL_SEEDS)):
        sds = [st.stdev(100 * hits[("hetero", "dtd", m)][s] / N_TEST for s in seeds) for m in cv.HETERO]
        assert abs(float(spread[(n, "hetero", "dtd")][7]) - st.mean(sds)) < 0.00501, n


def test_outcomes_3_and_4_against_plain_spearman() -> None:
    _, hits, _, frozen = world()
    text, _ = result()
    rows = {(r[0], r[1], r[2], r[4]): r for r in part(text, "## Outcome 3", "Secondary, in no mean")}
    assert len(rows) == 2 * (8 * 2 + 6 * 5), "SFDA, TransRate and GBC only on the new targets"
    side = {(r[0], r[4]): r for r in part(text, "Secondary, in no mean")}
    gaps: dict = {}

    def expected(z: str, t: str, col: str, seeds: tuple[int, ...]) -> tuple[list, list, float]:
        ms = cv.ZOOS[z]
        x, ref = ([frozen[(z, t)][m][k] for m in ms] for k in (col, "ref"))
        ys = [[sum(hits[(z, t, m)][s] for s in g) for m in ms] for g in (seeds, *((s,) for s in seeds))]
        i = x.index(max(x))
        return ([rho(x, y) for y in ys], [100 * (max(ys[0]) - ys[0][i]) / len(seeds) / N_TEST],
                rho(x, ref))

    for n, seeds in (("3", sf.OLD_SEEDS), ("5", sf.ALL_SEEDS)):
        for (z, t), cell in frozen.items():
            for e in vx.MAIN if t in vx.OLD else (*vx.MAIN, *vx.OTHERS):
                r = rows[(n, z, t, e)]
                if (z, t) == ("standard", "dtd") and e in vx.MAIN:
                    assert r[5] == "not defined"
                    r, col = side[(n, e)], f"{e}_trainval"
                else:
                    col = e
                tuned, regret, rf = expected(z, t, col, seeds)
                gap = [rf - x for x in tuned]
                for got, v in ((r[6], tuned), (r[7], gap)):
                    want = f"{q4(v[0])} ({q4(min(v[1:]))} to {q4(max(v[1:]))})"
                    assert got.replace("-0.0000", "+0.0000") == want.replace("-0.0000", "+0.0000"), (
                        n, z, t, e, got, want)
                assert abs(float(r[10].split()[0]) - regret[0]) < 0.00501, (n, z, t, e)
                if col == e:
                    gaps[(n, z, e, t)] = gap[0]
            assert len(cell) == len(cv.ZOOS[z])
    means = part(text, "## Outcome 4")
    assert len(means) == 16
    for n, z, e, what, value, _ in means:
        g = {t: x for (a, b, c, t), x in gaps.items() if (a, b, c) == (n, z, e)
             and ("without" not in what or t != "bloodmnist")}
        lo, hi, _ = iv.cluster_ci([{"group": t, "d": x} for t, x in g.items()], "d",
                                  lambda rs, key: st.mean(r[key] for r in rs))
        loo = [st.mean(x for u, x in g.items() if u != t) for t in g]
        assert what.split(",")[0] == str(len(g)), what
        assert value == (f"{q4(st.mean(g.values()))} [{q4(lo)}, {q4(hi)}]; {q4(min(loo))} to "
                         f"{q4(max(loo))}"), (n, z, e, what, value)


def test_outcome_5_has_the_planned_rows_with_five_seeds() -> None:
    d, hits, _, frozen = world()
    text, stem = result()
    rel, tests = (pb.read_tsv(f"{stem}_{k}.tsv") for k in ("reliability", "tests"))
    old = pb.read_tsv(str(d / "rec/paperB_seed_noise/vision_tests.tsv"))
    assert {r["seeds"] for r in rel} == {"5"}
    versions = {(r["setting"], r["version"]) for r in tests}
    assert versions == {(r["setting"], r["version"]) for r in old} and len(versions) == 8
    for r in rel:
        if r["setting"] == "heterogeneous zoo":
            y = np.array([[100 * hits[("hetero", r["target"], m)][s] / N_TEST for s in sf.ALL_SEEDS]
                          for m in cv.HETERO])
            left = y - y.mean(0) - y.mean(1, keepdims=True) + y.mean()
            msb = 5 * y.mean(1).var(ddof=1)
            assert math.isclose(float(r["R"]), 1 - (left**2).sum() / 44 / msb, abs_tol=1e-9), r
            assert r["df"] == "44"
    with patch.object(c3, "SEEDS", sf.ALL_SEEDS):
        ts = ck.vision_targets(f"{stem}_gold.tsv", list(cs.ORDER), frozen)
    want = {(z, e): r["p"] for z in cv.ZOOS for e, r in sn.noise_test(ts[z]).items()}
    main = {(r["setting"], r["estimator"]): float(r["p"]) for r in tests if r["version"] == "all targets"}
    assert main == {(sn.ZOO_NAMES[z], e): p for (z, e), p in want.items()}
    main |= {(s, e): p for s, p in (("knowledge tracing", 0.0005), ("NLP", 0.02)) for e in sn.ESTS}
    adjusted = sn.holm(main)
    holm = part(text, "Holm-adjusted p over")
    assert len(holm) == 8
    for s, e, _, _, p5, h5 in holm:
        assert (p5, h5) == tuple(pb.q(x[(s, e)], "0.0001") for x in (main, adjusted)), (s, e)
    reading = text.split("Reading of the main tests")[1].split("Holm")[0]
    for (s, e), p in main.items():
        if "zoo" in s:
            word = "larger than seed noise" if p < 0.05 else "could be seed noise, which is not evidence"
            assert f"- {s}, {e}: {word}" in reading, (s, e, p)


def test_printed_rows_of_5_and_6_come_from_the_five_seed_tables() -> None:
    d, hits, _, _ = world()
    text, stem = result()
    rec = {k: d / "rec" / sf.RECORD[k][0] for k in sf.TABLES}
    for n, path in (("3", lambda k: str(rec[k])), ("5", lambda k: f"{stem}_{k}.tsv")):
        got = {k: [r[1:] for r in part(text, start) if r[0] == n] for k, start in (
            ("5a", "### 5a"), ("5b", "### 5b"), ("5c", "### 5c"), ("4a", "### 4a"))}
        got["5b"] = [r for r in got["5b"] if len(r) == 8]
        t = {k: pb.read_tsv(path(k)) for k in sf.TABLES}

        def q(r: dict, *keys: str) -> list[str]:
            return [q4(float(r[k])) for k in keys]

        assert got["5a"] == [[r["setting"], r["target"], r["models"], r["seeds"], "{} [{}, {}]".format(
            *(pb.q(float(r[k]), "0.0001") for k in ("R", "lo", "hi"))), "yes" if r["reliable"] == "1"
            else "no", *q(r, "hscore_gap", "logme_gap")] for r in t["reliability"]], n
        assert got["5b"] == [[r["setting"], r["version"], r["estimator"], r["targets"],
                              *q(r, "gap", "fake_mean", "fake_95"), pb.q(float(r["p"]), "0.0001")]
                             for r in t["tests"]], n
        assert got["5c"] == [[r["setting"], r["estimator"], r["targets"],
                              *q(r, "gap", "gap_R", "gap_hi")] for r in t["corrected"]], n
        full = [r for r in t["left_out"] if r["left_out"] == "none"]
        assert [r[3] for r in got["4a"]] == [q4(float(r["mean_gap"])) for r in full for _ in "tm"], n
        fixed = {(r["target"], ck.FIXED.get(r["ranking"], r["ranking"])): r for r in t["fixed"]}
        rows = [r for r in part(text, "### 4b") if r[0] == n and (r[1], r[2]) in fixed]
        assert len(rows) == len(fixed), n
        for r in rows:
            assert r[3:6] == q(fixed[(r[1], r[2])], "rho_frozen", "rho_tuned", "gap"), (n, r)
    for z, t, _, best3, best5, _, _ in part(text, "## Outcome 2", "Seed spread"):
        for seeds, best in ((sf.OLD_SEEDS, best3), (sf.ALL_SEEDS, best5)):
            k = {m: sum(hits[(z, t, m)][s] for s in seeds) for m in cv.ZOOS[z]}
            assert best.split(" = ") == [m for m in k if k[m] == max(k.values())], (z, t, best)


def test_a_failed_simulated_check_leaves_5b_out() -> None:
    text, stem = result("fail")
    body = text.split("### 5b")[1].split("### 5c")[0]
    assert "5b with five seeds is not used" in body and "Reading of the main tests" not in text
    assert "Holm" not in text and not Path(f"{stem}_tests.tsv").exists()
    good, _ = result()
    for start in ("### 5a", "### 5c", "## Outcome 6"):
        assert part(text, start) == part(good, start), start
    assert "Simulated check of 5b with 5 seeds: FAIL" in text


def test_outcome_6_and_the_rule_on_five_seeds() -> None:
    d, _, _, frozen = world()
    text, stem = result()
    with patch.object(c3, "SEEDS", sf.ALL_SEEDS):
        ts = ck.vision_targets(f"{stem}_gold.tsv", list(cs.ORDER), frozen)
    left = pb.read_tsv(f"{stem}_left_out.tsv")
    full = {(r["zoo"], r["estimator"]): float(r["mean_gap"]) for r in left
            if r["left_out"] == "none" and r["version"] == "all"}
    for (z, e), x in full.items():
        gaps = [t["ests"][e]["gap"] for t in ts[z] if t["ests"][e]]
        assert math.isclose(x, st.mean(gaps), abs_tol=1e-12), (z, e)
    assert len(part(text, "### 4b")) == 2 * (28 + 4 + 4)
    rule = text.split("## Reading rule")[1]
    three, five = rule.split("Five seeds, not the decision:")
    assert "Three seeds, the decision, as recorded:" in three
    recorded = (d / "rec/paperB_additional/vision_extension.md").read_text().split("## Reading rule")[1]
    assert [x for x in three.splitlines() if x[:3] in ("- (", "- B")] == recorded.splitlines()[2:5]
    assert five.count("of 5 seeds)") == 3 and "of 5 single-seed golds" in five
    assert "of 3 seeds" not in five and "single-seed golds" in five
    assert five.count("of the 3 new targets") == 1 and "Finished 3 of 3" in five


def test_a_gap_of_rounding_size_is_not_positive() -> None:
    d, _, cases, frozen = world()
    real = vx.judge

    def tiny(*a):
        r = real(*a)
        return r and {**r, "gap": 1e-16}

    with patch.object(vx, "judge", tiny), patch.object(sf, "noise_tables", lambda *a: {
            k: [] for k in ("reliability", "tests", "corrected")}):
        out = sf.measure(cases, frozen, d / "final_gold.tsv", ACC, True)
    assert "positive on 0:" in out["rule"][0], out["rule"]


def test_a_changed_record_stops() -> None:
    d, _, cases, frozen = world()
    three = sf.measure(cases, frozen, d / "final_gold.tsv", ACC, True)
    files = {k: d / "rec" / rel for k, (rel, _) in sf.RECORD.items()}
    holm = sf.holm_lines(sf.main_tests(three["tables"]["tests"], pb.read_tsv(str(files["first"]))))
    assert "the 6 tables" in sf.reproduce(three, holm, files)
    with tempfile.TemporaryDirectory() as td:
        for k in sf.TABLES:
            rows = pb.read_tsv(str(files[k]))
            col = next(c for c in reversed(rows[-1]) if "." in rows[-1][c])
            rows[-1][col] = repr(float(rows[-1][col]) + 1e-6)
            bad = Path(td) / f"{k}.tsv"
            write(bad, rows)
            assert f"{k} row {len(rows)} {col}" in aborts(sf.reproduce, three, holm, {**files, k: bad}), k
            write(bad, rows[:-1])
            assert "rows" in aborts(sf.reproduce, three, holm, {**files, k: bad}), k
        for k, start in (("extension", "- (b)"), ("extension", "| hetero | pets | after"),
                         ("extension", "| standard | dtd | "), ("noise", "| NLP | hscore"),
                         ("checks", "| dtd | ImageNet")):
            lines = files[k].read_text().splitlines()
            i = max(i for i, x in enumerate(lines) if x.startswith(start))
            bad = Path(td) / f"{k}.md"
            bad.write_text("\n".join([*lines[:i], lines[i] + " ", *lines[i + 1:]]))
            assert "are not in" in aborts(sf.reproduce, three, holm, {**files, k: bad}), (k, start)
        rows = pb.read_tsv(str(d / "final_gold.tsv"))
        rows[0]["gold_mean"] = repr(float(rows[0]["gold_mean"]) + 1e-7)
        rec = Path(td) / "rec"
        for k, p in files.items():
            to = rec / sf.RECORD[k][0]
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_bytes(p.read_bytes())
        write(rec / sf.RECORD["gold"][0], rows)
        argv = args(d, "pass", "bad")
        argv[argv.index("--record") + 1] = str(rec)
        assert "byte for byte" in aborts(sf.main, argv)
        write(rec / sf.RECORD["gold"][0], rows[1:])
        assert "holds 160 cases" in aborts(sf.main, argv)
        assert not list(d.glob("bad*"))


def test_only_the_322_planned_runs_are_accepted() -> None:
    d, _, cases, _ = world()
    splits = [str(d / "old_splits.tsv"), str(d / "new_splits.tsv")]
    root = d / "runs"
    assert len(sf.new_runs(root, cases, splits)) == 322
    z, t, m = "hetero", "dtd", cv.HETERO[2]
    lr = cases[(z, t, m)]["after"]["lr"]

    def stops(word: str) -> None:
        got = aborts(sf.new_runs, root, cases, splits)
        assert word in got, (word, got)

    def drop(p: Path) -> None:
        p.unlink()
        if p.suffix == ".json":
            p.with_suffix(".npz").unlink()

    for rate, s in ((lr, 5), (9e-4, 3)):
        extra = write_run(root, z, t, m, rate, s, 400)
        stops("unexpected 1")
        drop(extra)
    p = root / t / m / f"lr{lr:g}_seed4.json"
    keep = p.read_bytes(), p.with_suffix(".npz").read_bytes()
    drop(p)
    stops("321 new runs, expected 322; missing 1")
    with patch.dict(Y, {"test": (np.arange(N_TEST) + 1) % 4}):
        write_run(root, z, t, m, lr, 4, 400)
    stops("labels differ")
    p.write_bytes(keep[0])
    p.with_suffix(".npz").write_bytes(keep[1])
    for name in ("lr1_seed3.error.txt", "lr1_seed3.part.json"):
        (root / t / m / name).write_text("x")
        stops("unfinished or failed")
        (root / t / m / name).unlink()
    assert "expected" in aborts(sf.new_runs, root, cases, splits[:1])
    wrong = {**cases, (z, t, m): {**cases[(z, t, m)], "n": (N_VAL, N_TEST + 1)}}
    assert "image counts differ" in aborts(sf.new_runs, root, wrong, splits)
    assert len(sf.new_runs(root, cases, splits)) == 322


def test_outputs_and_pins_stop_before_any_result() -> None:
    d = world()[0]
    result()
    assert "exists" in aborts(sf.main, args(d, "pass", "five_pass"))
    assert "expected" in aborts(sf.main, [x for x in args(d, "pass", "pinned") if x != "--no-pin"])
    assert "run and save" in aborts(sf.main, args(d, "none", "nosim"))
    assert not list(d.glob("pinned*")) and not list(d.glob("nosim*"))


def test_simulation_sizes_and_rule() -> None:
    assert sf.SIZES == {"standard zoo": (11, 5, 7, False), "heterogeneous zoo": (12, 5, 7, False)}
    with tempfile.TemporaryDirectory() as td:
        out = f"{td}/sim"
        quiet(sf.main, ["simulate", "--repeats", "2", "--draws", "50", "--out", out])
        rows = pb.read_tsv(out + ".tsv")
        assert len(rows) == 24 and {r["seeds"] for r in rows} == {"5"}
        noisy = [(r["models"], r["corr"], r["R"], r["noisy"]) for r in rows if r["table"] != "main"]
        assert noisy == [("12", c, "0.9", n) for c in ("1.0", "0.5") for n in "012"]
        assert set(sf.read_simulation(out, False)[1]) == set(sf.SIZES)
        assert "is a trial" in aborts(sf.read_simulation, out, True)
        assert "exists" in aborts(sf.main, ["simulate", "--out", out])
        d = Path(td)
        assert sf.read_simulation(save_simulation(d, "seven", 7), False)[0]
        assert not sf.read_simulation(save_simulation(d, "eight", 8), False)[0]
        assert "written by another version" in aborts(sf.read_simulation, str(d / "seven"), True)
        old = d / "old"
        quiet(sn.main, ["simulate", "--repeats", "1", "--draws", "20", "--out", str(old), "--no-pin"])
        assert "not a finished simulation" in aborts(sf.read_simulation, str(old), False)
    weak = [{"table": "main", "corr": c, "R": r, "repeats": 100, "hits": 79 if c == 0.5 else 0}
            for _ in sf.SIZES for c in sn.CORRS for r in sn.RELS]
    assert sf.sim_verdict(weak) == (True, False)
    assert "expected 6 and 2" in aborts(sf.sim_verdict, weak[:-1])


def test_rows_side_by_side() -> None:
    head = ["text", "| a | b | p |", "|---|---|---|"]
    three, five = [*head, "| x | 1 | 0.5 |"], [*head, "| x | 1 | 0.4 |"]
    assert sf.beside(three, five) == ["text", "| gold seeds | a | b | p |", "|---|---|---|---|",
                                      "| 3 | x | 1 | 0.5 |", "| 5 | x | 1 | 0.4 |"]
    assert "changes with the seeds" in aborts(sf.beside, three, ["other", *five[1:]])
    paired = sf.pair_rows(three[1:], [*five[1:], "| y | 2 | 0.3 |"], 2)
    assert paired[2:] == ["| 3 | x | 1 | 0.5 |", "| 5 | x | 1 | 0.4 |", "| 3 | y | 2 | none |",
                          "| 5 | y | 2 | 0.3 |"], paired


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
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
