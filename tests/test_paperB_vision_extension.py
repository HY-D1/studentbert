from __future__ import annotations

import contextlib
import io
import json
import math
import re
import statistics as st
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import balanced_accuracy_score

from analysis import intervals as iv
from analysis import paperB_c6_vision as cv
from analysis import paperB_stats as pb
from analysis import paperB_vision_extension as vx
from scripts import c6x_finetune as cf
from tests import test_paperB_c6_vision as fx

aborts = fx.aborts
Y = np.arange(100) % 4
SKEW = np.repeat([0, 1, 2], [70, 20, 10])


def run_of(val: int, test: int, n: int = 1712, k: int = 1000) -> dict:
    return {"val": 100.0 * val / n, "test": 100.0 * test / k, "n_val": n, "n_test": k}


def runs_of(t: str, table: dict[float, tuple[int, ...]], test: int = 500) -> dict:
    return {(t, "m", lr, s): run_of(v, test + round(1e6 * lr) % 97 + i)
            for lr, vs in table.items() for i, (s, v) in enumerate(zip(cv.SEEDS, vs, strict=True))}


def test_gold_follows_the_edge_rule() -> None:
    base = {1e-5: (1701, 1700, 1699), 3e-5: (1700, 1699, 1701), 1e-4: (1600, 1600, 1600)}
    c = vx.case(runs_of("pets", {**base, 3e-6: (1690,) * 3}), "pets", "m", "hetero", True)
    assert c["before"]["lr"] == c["after"]["lr"] == 1e-5, "an exact tie goes to the smaller rate"
    assert c["before"]["edge"] and not c["after"]["edge"]
    two = {**base, 3e-6: (1702,) * 3, 1e-6: (1703, 1702, 1702)}
    c = vx.case(runs_of("pets", two), "pets", "m", "hetero", True)
    assert c["after"]["lr"] == 1e-6 and c["after"]["edge"] and c["after"]["rates"][0] == 1e-6
    tests = [500 + 1 + i for i in range(3)]
    assert c["after"]["mean"] == 100 * sum(tests) / 3000 and c["after"][42] == 100.0 * 501 / 1000
    c = vx.case(runs_of("pets", base), "pets", "m", "hetero", False)
    assert c["after"] == c["before"], "an unfinished target keeps its recorded rates"


def test_incomplete_or_extra_runs_stop() -> None:
    base = {1e-5: (10, 10, 10), 3e-5: (12, 12, 12), 1e-4: (9, 9, 9)}
    go = vx.case
    assert "does not ask for" in aborts(go, runs_of("pets", {**base, 3e-6: (1,) * 3}), "pets", "m",
                                        "hetero", True)
    edge = {**base, 1e-5: (13, 13, 13)}
    assert "still needs rate 3e-06" in aborts(go, runs_of("pets", edge), "pets", "m", "hetero", True)
    won = {**edge, 3e-6: (14, 14, 14)}
    assert "still needs rate 1e-06" in aborts(go, runs_of("pets", won), "pets", "m", "hetero", True)
    runs = runs_of("pets", base)
    del runs[("pets", "m", 3e-5, 2)]
    assert "lacks a seed" in aborts(go, runs, "pets", "m", "hetero", True)
    assert "lacks a seed or a rate" in aborts(go, runs_of("dtd", base), "dtd", "m", "hetero", True)
    runs = runs_of("pets", base)
    runs[("pets", "m", 3e-5, 2)]["n_test"] = 999
    assert "number of images" in aborts(go, runs, "pets", "m", "hetero", True)


def test_judge_agrees_with_c6_and_averages_ties() -> None:
    cell = {m: {"ref": r, "hscore": h, "logme": x} for m, r, h, x in
            (("a", 90.0, 1.0, 3.0), ("b", 80.0, 3.0, 2.0), ("c", 70.0, 2.0, 1.0))}
    gold = {"a": 85.0, "b": 88.0, "c": 80.0}
    old, ref = cv.outcomes(cell, gold, "x"), {m: c["ref"] for m, c in cell.items()}
    for e in vx.MAIN:
        r = vx.judge({m: c[e] for m, c in cell.items()}, ref, gold, "x")
        assert all(r[k] == old[f"{e}_{k}"] for k in (*vx.KEYS, "pick")), r
    r = vx.judge({"a": 5.0, "b": 5.0, "c": 1.0}, ref, gold, "x")
    assert (r["top1"], r["regret"], r["pick"]) == (0.5, 1.5, "a = b"), r
    assert vx.judge({"a": math.nan, "b": 5.0, "c": 1.0}, ref, gold, "x") is None


def test_equal_counts_are_not_below_the_reference() -> None:
    n = 3669
    c = vx.case({("pets", "m", lr, s): run_of(100, 2218 + i, k=n) for lr in cv.LRS["hetero"]
                 for i, s in enumerate(cv.SEEDS)}, "pets", "m", "hetero", False)
    ref = 100 * float((np.arange(n) < 2219).mean())
    assert c["after"]["mean"] < ref, "the example needs two floats that differ for equal counts"
    assert not vx.below(c, ref, "x")
    assert vx.below(c, 100 * 2220 / n, "x") and not vx.below(c, 100 * 2218 / n, "x")
    assert "whole number" in aborts(vx.hits, 50.003, 1000, "x")


def test_balanced_accuracy_by_hand() -> None:
    y = np.array([0, 0, 0, 0, 1, 1])
    assert vx.balanced(np.array([0, 0, 0, 1, 1, 0]), y) == Fraction(5, 8)
    assert vx.balanced(np.zeros(6, int), y) == Fraction(1, 2)


def fake(gaps: dict[str, tuple[float, ...]]) -> dict:
    return {("hetero", t): {g: {"hscore": {"gap": x}} for g, x in zip(cv.GOLDS, v, strict=True)}
            for t, v in gaps.items()}


def test_reading_rule() -> None:
    old = {"cifar100": (0.1,) * 4, "pets": (0.2,) * 4, "eurosat": (0.3,) * 4, "bloodmnist": (-9.0,) * 4}
    up, down = (0.2, 0.1, -0.1, 0.3), (-0.2, 0.1, -0.1, -0.3)

    def rule(**new: tuple[float, ...]) -> list[str]:
        return vx.reading(fake({**old, **new}), list(new), ["bloodmnist"])

    assert "targets: not met. Finished 1 of 3, positive on 1" in rule(dermamnist_c=up)[3]
    both = rule(dermamnist_c=up, aircraft=up)
    assert "targets: met. Finished 2 of 3, positive on 2" in both[3], both
    assert "dermamnist_c +0.2000 (2 of 3 seeds)" in both[3]
    assert "above zero: met. 5 targets, +0.2000" in both[4], "BloodMNIST is not in (b)"
    assert "positive on 5 of 5 targets" in both[5] and "bloodmnist" in both[6]
    assert "targets: not met" in rule(dermamnist_c=up, aircraft=down)[3]
    wide = rule(dermamnist_c=up, aircraft=(-0.4, 0.1, -0.1, -0.3))[4]
    assert "above zero: not met. 5 targets, +0.0800" in wide, "the interval decides, not the mean"
    seeds_ = rule(dermamnist_c=(0.2, -9.0, -9.0, 0.3), aircraft=up)[5]
    assert "mean gap positive on 1 of 3 single-seed golds" in seeds_, seeds_
    none = rule()
    assert "targets: not met. Finished 0 of 3, positive on 0: none." in none[3], none
    three = rule(dermamnist_c=up, aircraft=down, dtd=up)
    assert "targets: met. Finished 3 of 3, positive on 2" in three[3]
    assert "above zero: not met" in rule(dermamnist_c=(-9.0,) * 4, aircraft=down)[4]


def add_run(root: Path, t: str, m: str, z: str, lr: float, s: int, val: int, test: int,
            y: np.ndarray) -> Path:
    js = fx.write_run(root, t, m, z, lr, s, val, test)
    wrong = (y + 1) % 3 if y is SKEW else (y + 1) % 4
    pred = {k: np.where(np.arange(100) < n, y, wrong) for k, n in (("val", val), ("test", test))}
    npz = js.with_suffix(".npz")
    np.savez(npz, **{f"{k}_labels": y for k in pred}, **{f"{k}_preds": v for k, v in pred.items()})
    rec = json.loads(js.read_text())
    js.write_text(json.dumps({**rec, "steps": 1280, "preds_md5": cv.md5(npz)}))
    return js


def new_runs(x: Path, t: str, m: str, z: str, i: int, y: np.ndarray) -> None:
    low, high = (t, z, i) == ("aircraft", "hetero", 4), (t, z, i) == ("aircraft", "standard", 5)
    table = {lr: (50 + 5 * (j == (0 if low else 3 if high else 1)), 40 + 3 * ((i * 5) % 11) + 2 * j)
             for j, lr in enumerate(cf.GRIDS["new"][z])}
    if low:
        table |= {cf.BELOW["new"][z][0]: (60, 85), cf.BELOW["new"][z][1]: (20, 90)}
    if high:
        table[cf.ABOVE["new"][z][0]] = (30, 91)
    for lr, (val, test) in table.items():
        for k, s in enumerate(cv.SEEDS):
            add_run(x, t, m, z, lr, s, val + k, test + (k if i % 2 else 3 * k if i == 4 else 2 - k), y)


def build(d: Path, new: tuple[str, ...]) -> list[str]:
    runs, frozen, pub = fx.build(d)
    with contextlib.redirect_stdout(io.StringIO()):
        cv.main(["--runs", str(runs), "--frozen", str(frozen), "--published", str(pub), "--out",
                 str(d / "rec"), "--no-pin"])
    x, fz = d / "x", d / "fz"
    fz.mkdir()
    for z, ms in cv.ZOOS.items():
        for t in vx.OLD:
            for i, m in enumerate(ms):
                if i % 3 == 0 and t != "eurosat":
                    for k, s in enumerate(cv.SEEDS):
                        win = (t, i) == ("pets", 3)
                        first, second = cf.BELOW["old"][z]
                        add_run(x, t, m, z, first, s, 90 if win else 10, 95 if win else 5, 0 * Y)
                        if win:
                            add_run(x, t, m, z, second, s, 80, 20 + k, 0 * Y)
        for t in new:
            rows, y = [], SKEW if t == "dermamnist_c" else Y
            for i, m in enumerate(ms):
                new_runs(x, t, m, z, i, y)
                p = fz / "readouts" / t / f"{m}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                right = 44 + (i * 7) % 12 * 4
                hit = np.arange(100) < right if i % 2 else np.arange(100) >= 100 - right
                pred = np.where(hit, y, (y + 1) % (3 if y is SKEW else 4))
                np.savez(p, val_labels=y, test_labels=y, test_preds=pred)
                off = t == "dtd" and z == "standard" and i == 2
                row = {"target": t, "model": m, "zoo": z, "n_val": 100, "n_test": 100,
                       "ref_test_acc_pts": right, "readout_md5": cv.md5(p)}
                for q, e in enumerate((*vx.MAIN, *vx.OTHERS, "hscore_trainval", "logme_trainval")):
                    bad = off and e in vx.MAIN
                    row |= {e: "nan" if bad else (i * (q + 2)) % 13 + i / 100,
                            f"{e}_status": "not defined: rank" if bad else "ok"}
                rows.append(row)
            (fz / f"c6x_frozen_{z}_{t}.tsv").write_text("\n".join(
                ["\t".join(rows[0]), *("\t".join(map(str, r.values())) for r in rows)]) + "\n")
    return ["--c6-runs", str(runs), "--c6-gold", str(d / "rec_gold.tsv"), "--c6-table",
            str(d / "rec.tsv"), "--c6-frozen", str(frozen), "--runs", str(x), "--frozen", str(fz),
            "--no-pin"]


def plain(d: Path, targets: tuple[str, ...]) -> dict:
    out = {}
    for z, ms in cv.ZOOS.items():
        for t in targets:
            f = "old" if t in vx.OLD else "new"
            p = d / ("frozen/c6" if f == "old" else "fz/c6x")
            rows = {r["model"]: r for r in pb.read_tsv(f"{p}_frozen_{z}_{t}.tsv")}
            for m in ms:
                val, test, files = {}, {}, {}
                for npz in [*(d / "runs" / t / m).glob("*.npz"), *(d / "x" / t / m).glob("*.npz")]:
                    lr, s = re.fullmatch(r"lr(.+)_seed(\d+)", npz.stem).groups()
                    with np.load(npz) as a:
                        for k, to in (("val", val), ("test", test)):
                            to.setdefault(float(lr), {})[int(s)] = int(
                                (a[f"{k}_preds"] == a[f"{k}_labels"]).sum())
                    files.setdefault(float(lr), {})[int(s)] = npz
                cell = {"row": rows[m], "ref": float(rows[m]["ref_test_acc_pts"])}
                for name, lrs in (("before", cf.GRIDS[f][z]), ("after", tuple(val))):
                    lr = min(lrs, key=lambda x: (-sum(val[x].values()), x))
                    cell[name] = {"lr": lr, "edge": lr in (min(lrs), max(lrs)), "files": files[lr],
                                  "mean": sum(test[lr].values()) / 3, **test[lr]}
                out[(z, t, m)] = cell
    return out


def by_hand(cells: dict, z: str, t: str, e: str, version: str = "after", refs: dict | None = None,
            golds: dict | None = None) -> list | None:
    ms, res = cv.ZOOS[z], []
    ref = [refs[m] if refs else cells[(z, t, m)]["ref"] for m in ms]
    raw = [ref[i] if e == "ref" else cells[(z, t, m)]["row"][e] for i, m in enumerate(ms)]
    if "nan" in raw:
        return None
    x = np.array(raw, float)
    for g in cv.GOLDS:
        y = np.array([golds[m][g] if golds else cells[(z, t, m)][version][g] for m in ms], float)
        rf, rt = spearmanr(x, ref)[0], spearmanr(x, y)[0]
        i = int(x.argmax())
        res.append({"rf": rf, "rt": rt, "gap": rf - rt, "top1": float(y[i] == y.max()),
                    "regret": y.max() - y[i], "pick": ms[i]})
    return res


def ranged(res: list, key: str) -> list[float]:
    v = [r[key] for r in res[1:]]
    return [res[0][key], min(v), max(v)]


def yes_no(res: list) -> str:
    a, b, c = ("yes" if x else "no" for x in ranged(res, "top1"))
    return f"{a} ({b} to {c})"


def boot(gaps: dict[str, float]) -> list[float]:
    lo, hi, _ = iv.cluster_ci([{"group": t, "d": g} for t, g in gaps.items()], "d",
                              lambda rs, key: st.mean(r[key] for r in rs))
    loo = [st.mean(g for u, g in gaps.items() if u != t) for t in gaps]
    return [st.mean(gaps.values()), lo, hi, min(loo), max(loo)]


def word(b: list[float]) -> str:
    return "above zero" if b[1] > 0 else "below zero" if b[2] < 0 else "inconclusive"


def table(text: str, title: str) -> list[list[str]]:
    part = text.split(title)[1].split("\n#")[0]
    rows = [[c.strip() for c in x.strip("|").split("|")] for x in part.splitlines() if x[:1] == "|"]
    return [r for r in rows if r[0] != "zoo" and set(r[0]) != {"-"}]


def near(cell: str, want: list[float], places: int = 4) -> None:
    got = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", cell)]
    assert len(got) == len(want) and np.allclose(got, want, rtol=0, atol=0.6 * 10 ** -places), (
        cell, want)


def check_outcomes(rows: list[list[str]], want: list[tuple]) -> None:
    assert [r[:2] + [r[3]] for r in rows] == [[z, t, e] for z, t, e, *_ in want], rows
    for r, (_z, _t, _e, ref, res) in zip(rows, want, strict=True):
        near(r[2], ranged(ref, "rt"))
        if res is None:
            assert r[4] == "not defined", r
            continue
        near(r[4], [res[0]["rf"]])
        near(r[5], ranged(res, "rt"))
        near(r[6], ranged(res, "gap"))
        assert (r[7], r[8]) == (res[0]["pick"], yes_no(res)), r
        near(r[9], ranged(res, "regret"), 2)


def go(argv: list[str], out: Path, *finished: str) -> tuple[str, dict]:
    with contextlib.redirect_stdout(io.StringIO()):
        vx.main([*argv, "--out", str(out), "--finished", *finished])
    rows = pb.read_tsv(f"{out}_gold.tsv")
    return Path(f"{out}.md").read_text(), {(r["zoo"], r["target"], r["model"]): r for r in rows}


def test_experiment_1_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        argv = build(d, ())
        text, gold = go(argv, d / "one", "cifar100", "pets", "bloodmnist")
        won = gold[("hetero", "pets", cv.HETERO[3])]
        assert (won["lr"], won["rates"]) == ("3e-06", "1e-06,3e-06,1e-05,3e-05,0.0001"), won
        assert won["edge"] == "0" and float(won["gold_mean"]) == 95.0
        lost, same = gold[("hetero", "pets", cv.HETERO[0])], gold[("hetero", "eurosat", cv.HETERO[0])]
        assert lost["lr"] == "1e-05" and lost["edge"] == "0" and same["edge"] == "1"
        assert len(gold) == 92 and all(int(r["below_ref"]) == (float(r["gold_mean"]) < float(
            r["ref_test"])) for r in gold.values())
        part = text.split("### Cases at an edge")
        assert part[0].count("| yes |\n") + part[0].count("| no |\n") == 24, part[0]
        assert "| hetero | pets | 4 of 12 | 0 | 1 |" in part[1], part[1]
        assert "| hetero | eurosat | 4 of 12 | 4 | 0 | +1.0000 |" in part[1]
        assert "Not finished, so with the 3 recorded rates: eurosat." in text
        assert "36 new" not in text and f"{(24 + 2) * 3} new" in text, text[:900]
        assert "| recorded |" not in text and "Experiment 2" not in text
        frozen = cv.load_frozen(Path(argv[7]), False)[("hetero", "pets")]
        r = cv.outcomes(frozen, {m: float(gold[("hetero", "pets", m)]["gold_mean"]) for m in frozen}, "x")
        assert (f"| hetero | pets | after | {pb.q(r['rho_ref'], '0.0001', True)} (") in text
        assert f"| hscore | {pb.q(r['hscore_rho_tuned'], '0.0001', True)} (" in text
        assert "exists" in aborts(vx.main, [*argv, "--out", str(d / "one"), "--finished", "pets"])
        assert "still needs" in aborts(vx.main, [*argv, "--out", str(d / "e"), "--finished", "eurosat"])


def test_experiment_1_tables_equal_a_plain_recount() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        text, gold = go(build(d, ()), d / "one", "cifar100", "pets", "bloodmnist")
        cells = plain(d, vx.OLD)
        for k, c in cells.items():
            r, a = gold[k], c["after"]
            assert float(r["lr"]) == a["lr"] and float(r["gold_mean"]) == a["mean"], (k, r)
            assert np.allclose([float(r[f"gold_seed{s}"]) for s in cv.SEEDS],
                               [a[s] for s in cv.SEEDS], rtol=0, atol=1e-9), (k, r)
            assert int(r["below_ref"]) == (sum(a[s] for s in cv.SEEDS) < 3 * c["ref"])
        won = next(r for r in table(text, "### Cases with an added rate") if r[2] == cv.HETERO[3]
                   and r[1] == "pets")
        old = cells[("hetero", "pets", cv.HETERO[3])]["before"]
        assert won[3:6] == ["1e-06, 3e-06", "1e-05", "3e-06"] and won[10] == "no", won
        near(won[8], [old["mean"]], 2)
        near(won[9], [95.0], 2)
        for r in table(text, "### Cases at an edge and change of the gold"):
            z, t, ms = r[0], r[1], cv.ZOOS[r[0]]
            b, a = ([cells[(z, t, m)][v] for m in ms] for v in ("before", "after"))
            assert r[2] == f"{sum(x['edge'] for x in b)} of {len(ms)}"
            assert r[3:5] == [str(sum(x["edge"] for x in a)),
                              str(sum(x["lr"] != y["lr"] for x, y in zip(a, b, strict=True)))], r
            near(r[5], [kendalltau([x["mean"] for x in b], [x["mean"] for x in a])[0]])
            best = [" = ".join(m for m, x in zip(ms, v, strict=True) if x["mean"] == max(
                y["mean"] for y in v)) for v in (b, a)]
            assert r[6:] == best, r
        rows = table(text, "### Correlations and picks")
        assert len(rows) == 8 * 2 * 2
        for r in rows:
            ref, res = (by_hand(cells, r[0], r[1], e, r[2]) for e in ("ref", r[4]))
            near(r[3], ranged(ref, "rt"))
            near(r[5], ranged(res, "rt"))
            near(r[6], ranged(res, "gap"))
            assert r[7] == yes_no(res), r
            near(r[8], ranged(res, "regret"), 2)
        rows = table(text, "### Mean gap per zoo")
        assert len(rows) == 8
        for i, r in enumerate(rows):
            ts = [t for t in vx.OLD if i % 2 == 0 or t != "bloodmnist"]
            b, a = ({t: by_hand(cells, r[0], t, r[1], v)[0]["gap"] for t in ts} for v in (
                "before", "after"))
            diff = boot({t: a[t] - b[t] for t in ts})
            assert r[2] == ("3, without BloodMNIST" if i % 2 else "4"), r
            for cell, want in zip(r[3:6], (boot(b), boot(a), diff), strict=True):
                near(cell, want)
            assert r[6:] == [word(boot(a)), word(diff)], r
        assert "## Reading rule" in text and "Finished 0 of 3, positive on 0: none." in text


def test_recorded_values_stand_beside_the_corrected_ones() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d, seen, real = Path(tmp), [], vx.experiment_1
        vx.experiment_1 = lambda *a: seen.append(a) or real(*a)
        try:
            go(build(d, ()), d / "r", "cifar100", "bloodmnist")
        finally:
            vx.experiment_1 = real
        cases, frozen, done, recorded = seen[0]
        noise = {k: {**c, "mean": c["mean"] + 1e-12 * i} for i, (k, c) in enumerate(recorded.items())}
        clean = "\n".join(real(cases, frozen, done, noise))
        assert "(recorded" not in clean and "| recorded |" not in clean
        k = ("hetero", "bloodmnist", cv.HETERO[9])
        assert cases[k]["before"]["edge"] and cases[k]["before"]["lr"] == 1e-5
        noise[k] = {**noise[k], "lr": 3e-5, "edge": False, "mean": 1.0, **dict.fromkeys(cv.SEEDS, 1.0)}
        text = "\n".join(real(cases, frozen, done, noise))
        row = next(r for r in table(text, "### Cases with an added rate") if tuple(r[:3]) == k)
        assert row[4] == "1e-05 (recorded 3e-05)" and row[8].endswith("(recorded 1.00)"), row
        near(row[6], [recorded[k]["val"][1e-5], recorded[k]["val"][3e-5]], 2)
        edges = {tuple(r[:2]): r for r in table(text, "### Cases at an edge and change of the gold")}
        assert edges.pop(k[:2])[2:5] == ["4 (recorded 3) of 12", "0", "0 (recorded 1)"]
        assert not any("recorded" in " ".join(r) for r in edges.values())
        rows = [r for r in table(text, "### Correlations and picks") if r[2] == "recorded"]
        assert len(rows) == 2 and all(tuple(r[:2]) == k[:2] for r in rows), rows
        for r in table(text, "### Mean gap per zoo"):
            assert ("(recorded " in r[3]) == (r[0] == "hetero" and r[2] == "4"), r
            assert not any("recorded" in x for x in r[4:]), r


def test_broken_inputs_stop() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        argv = build(d, ())
        go_ = [*argv, "--out", str(d / "b"), "--finished", "cifar100"]
        err = d / "x" / "cifar100" / cv.HETERO[0] / "lr3e-06_seed1.error.txt"
        err.write_text("x")
        assert "unfinished or failed" in aborts(vx.main, go_)
        err.unlink()
        add_run(d / "x", "cifar100", cv.HETERO[0], "hetero", 3e-6, 1, 10, 5, 0 * Y + 1)
        assert "labels differ" in aborts(vx.main, go_)
        add_run(d / "x", "cifar100", cv.HETERO[0], "hetero", 3e-6, 1, 10, 5, 0 * Y)
        extra = add_run(d / "x", "cifar100", "other_model", "hetero", 3e-6, 1, 10, 5, 0 * Y)
        assert "outside both zoos" in aborts(vx.main, go_)
        extra.unlink()
        twice = add_run(d / "x", "cifar100", cv.HETERO[0], "hetero", 1e-5, 1, 10, 5, 0 * Y)
        assert "in the recorded and in the new runs" in aborts(vx.main, go_)
        twice.unlink()
        table = d / "rec.tsv"
        keep = table.read_text()
        rows = [x.split("\t") for x in keep.splitlines()]
        j = rows[0].index("logme_gap")
        rows[1][j] = repr(float(rows[1][j]) + 1e-6)
        table.write_text("\n".join("\t".join(r) for r in rows) + "\n")
        assert "14.14 has" in aborts(vx.main, go_)
        table.write_text(keep)
        assert "expected" in aborts(vx.main, [x for x in go_ if x != "--no-pin"])
        assert not (d / "b.md").exists() and not (d / "b_gold.tsv").exists()


def test_experiment_2_tables_equal_a_plain_recount() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        argv = build(d, vx.NEW)
        text, gold = go(argv, d / "all", "cifar100", "pets", "bloodmnist", *vx.NEW)
        every = (*vx.OLD, *vx.NEW)
        cells = plain(d, every)
        assert len(gold) == 92 + 69 and "Finished new targets: dermamnist_c, aircraft, dtd." in text
        for k, c in cells.items():
            assert float(gold[k]["lr"]) == c["after"]["lr"], k
            assert float(gold[k]["gold_mean"]) == 100 * sum(c["after"][s] for s in cv.SEEDS) / 300
            assert (gold[k]["edge"] == "1") == c["after"]["edge"], k
        assert gold[("hetero", "aircraft", cv.HETERO[4])]["lr"] == "3e-06"
        names = (*vx.MAIN, *vx.OTHERS)
        res = {(z, t, e): by_hand(cells, z, t, e) for z in cv.ZOOS for t in every
               for e in (names if t in vx.NEW else vx.MAIN)}
        ref = {(z, t): by_hand(cells, z, t, "ref") for z in cv.ZOOS for t in every}

        rows = table(text, "### Rates, steps, edges and cases below")
        assert [r[:2] for r in rows] == [[z, t] for z in cv.ZOOS for t in vx.NEW]
        for r in rows:
            c = [cells[(r[0], r[1], m)] for m in cv.ZOOS[r[0]]]
            lrs = [x["after"]["lr"] for x in c]
            assert r[2] == ", ".join(f"{x:g} x{lrs.count(x)}" for x in sorted(set(lrs))), r
            low = sum(sum(x["after"][s] for s in cv.SEEDS) < 3 * x["ref"] for x in c)
            assert 0 < low < len(c) and 2 * low != len(c), "the example must have both kinds"
            assert r[3:] == ["1,280", f"{sum(x['after']['edge'] for x in c)} of {len(c)}",
                             f"{low} of {len(c)}"], r

        head, side = text.split("### Outcomes per target")[1].split("Secondary, in no mean")
        check_outcomes(table("#" + head, "#"), [(z, t, e, ref[(z, t)], res[(z, t, e)])
                                                for z in cv.ZOOS for t in vx.NEW for e in names])
        assert head.count("| not defined |") == 2
        assert any(len(set(ranged(x, "top1"))) > 1 for x in res.values() if x), "no seed differs"
        check_outcomes(table("#" + side.split("###")[0], "#"), [
            ("standard", "dtd", e, ref[("standard", "dtd")],
             by_hand(cells, "standard", "dtd", f"{e}_trainval")) for e in vx.MAIN])

        for r in table(text, "### Seed spread against model spread"):
            c = [cells[(r[0], r[1], m)]["after"] for m in cv.ZOOS[r[0]]]
            means, sd = [x["mean"] for x in c], np.mean([np.std([x[s] for s in cv.SEEDS], ddof=1)
                                                         for x in c])
            near(" ".join(r[2:]), [min(means), max(means), np.ptp(means), np.std(means), sd,
                                   sd / np.std(means)], 2)

        def recall(p: Path) -> float:
            with np.load(p) as f:
                return 100 * balanced_accuracy_score(f["test_labels"], f["test_preds"])

        t, want = "dermamnist_c", []
        for z, ms in cv.ZOOS.items():
            refs = {m: recall(d / "fz" / "readouts" / t / f"{m}.npz") for m in ms}
            golds = {m: {s: recall(p) for s, p in cells[(z, t, m)]["after"]["files"].items()}
                     for m in ms}
            golds = {m: {**g, "mean": st.mean(g.values())} for m, g in golds.items()}
            want += [(z, t, e, by_hand(cells, z, t, "ref", refs=refs, golds=golds),
                      by_hand(cells, z, t, e, refs=refs, golds=golds)) for e in names]
        check_outcomes(table(text, "### DermaMNIST-C with balanced accuracy"), want)

        rows = table(text, "### Mean gap over the old and the finished new targets")
        assert len(rows) == 8
        for i, r in enumerate(rows):
            g = {t: res[(r[0], t, r[1])] for t in every if i % 2 == 0 or t != "bloodmnist"}
            b = boot({t: x[0]["gap"] for t, x in g.items() if x})
            n = sum(x is not None for x in g.values())
            assert r[2] == f"{n}{', without BloodMNIST' if i % 2 else ''}" and r[4] == word(b), r
            assert n == (6 if r[0] == "standard" else 7) - i % 2
            near(r[3], b)

        rows = table(text, "### DermaMNIST-C and Aircraft side by side")
        assert len(rows) == 6
        for i, r in enumerate(rows):
            for cell, t in zip(r[2:], vx.NEW[:2], strict=True):
                near(cell, ranged(ref[(r[0], t)], "rt") if i % 3 == 0 else
                     ranged(res[(r[0], t, vx.MAIN[i % 3 - 1])], "gap"))

        rule = text.split("## Reading rule")[1]
        g = {t: res[("hetero", t, "hscore")] for t in every}
        n = sum(g[t][0]["gap"] > 0 for t in vx.NEW)
        assert f"{'met' if n >= 2 else 'not met'}. Finished 3 of 3, positive on {n}" in rule
        for t in vx.NEW:
            k = sum(x["gap"] > 0 for x in g[t][1:])
            assert re.search(rf"{t} [+-]\d\.\d+ \({k} of 3 seeds\)", rule), rule
        assert "Old targets with their recorded rates only: eurosat." in rule

        bad = [*argv, "--out", str(d / "bad"), "--finished", "dermamnist_c"]
        p = d / "fz" / "c6x_frozen_hetero_dermamnist_c.tsv"
        full = p.read_text()
        p.write_text(full.replace("\t100\t100\t", "\t100\t99\t", 1))
        assert "image counts differ" in aborts(vx.main, bad)
        p.write_text(full)
        p = d / "fz" / "readouts" / "dermamnist_c" / f"{cv.HETERO[0]}.npz"
        with np.load(p) as f:
            np.savez(p, **{**f, "test_preds": f["test_preds"][::-1]})
        assert "differs from its frozen table" in aborts(vx.main, bad)
        assert not (d / "bad_gold.tsv").exists()


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (AssertionError, SystemExit, Exception) as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {str(e)[:600]}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
