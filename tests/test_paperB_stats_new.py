from __future__ import annotations

import contextlib
import csv
import io
import math
import statistics as st
import tempfile
from pathlib import Path

from analysis import paperB_stats_new as ps

SOURCES = tuple(f"s{i}" for i in range(7))
C6_TARGETS = ("cifar100", "pets", "eurosat", "bloodmnist")
MODELS = {"standard": ("m0", "m1", "m2"), "hetero": ("h0", "h1", "h2", "h3")}
ALL_SEEDS = ("42", "1", "2", "3", "4", "5")


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def aborts(fn, *a) -> str:
    try:
        quiet(fn, *a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def write(p: Path, rows: list[dict]) -> Path:
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return p


def auc(ti: int, ci: int, si: int, shift: int = 0) -> float:
    return 0.7 + 0.001 * ((ti * 3 + ci * (5 + shift)) % 7) + 0.0003 * ((ci + si * (ti + 1)) % 4)


def kt_ps(shift: int) -> dict:
    return {t: {c: {s: auc(ti, ci, si, shift) for si, s in enumerate(ps.SEEDS)}
                for ci, c in enumerate(SOURCES)} for ti, t in enumerate(ps.KT_TARGETS)}


def pick(t: str, e: str, s: str) -> str:
    return SOURCES[(ps.KT_TARGETS.index(t) + ps.EST.index(e) * 2 + ps.SEEDS.index(s)) % 7]


def regret(per_seed: dict, t: str, c: str) -> float:
    g = {x: st.mean(per_seed[t][x][s] for s in ps.SEEDS) for x in per_seed[t]}
    return g[ps.best_of(g)] - g[c]


def build(root: Path, bad: str = "") -> dict:
    tuned, recorded = kt_ps(0), kt_ps(1)
    values = []
    for t in ps.KT_TARGETS:
        for ci, c in enumerate(SOURCES):
            rate = "3e-4" if ci % 2 else "1e-3"
            for r, ps_ in (("1e-3", tuned if rate == "1e-3" else recorded),
                           ("3e-4", tuned if rate == "3e-4" else recorded)):
                for s in ps.SEEDS:
                    values.append({"target": t, "source": c, "rate": r, "seed": s,
                                   "test_auc": repr(ps_[t][c][s]),
                                   "tuned_rate": "1" if r == rate else "0"})
    rankings = []
    for g, per_seed in (("recorded", recorded), ("tuned", tuned)):
        for t in ps.KT_TARGETS:
            for e in ps.EST:
                for s in ps.SEEDS:
                    c = pick(t, e, s)
                    reg = regret(per_seed, t, c)
                    if bad == "c4" and g == "tuned" and (t, e, s) == ("junyi", "hscore", "1"):
                        reg += 1e-6
                    pk = "src:s9" if bad == "picks" and g == "recorded" and t == "ednet" else c
                    rankings.append({"gold": g, "group": t, "estimator": e, "seed": s,
                                     "pick": f"src:{pk}" if pk == c else pk, "top1": "0",
                                     "regret": repr(reg), "rho": "0.5"})
    runs, targets = [], []
    for k, name in enumerate(ps.REGIMES):
        regime = ps.REGIMES[name]
        per = kt_ps(k + 2)
        for t in ps.KT_TARGETS:
            for c in SOURCES:
                for si, s in enumerate(ALL_SEEDS if regime == "full" else ps.SEEDS):
                    v = per[t][c][s] if s in ps.SEEDS else 0.5 + 0.01 * si
                    runs.append({"regime": regime, "target": t, "source": c, "seed": s,
                                 "test_auc": repr(v)})
            row = {"regime": name, "target": t}
            for e in ps.EST:
                m = st.mean(regret(per, t, pick(t, e, s)) for s in ps.SEEDS)
                row[f"{e}_regret"] = repr(m + (1e-6 if bad == "c5" and name == "lpft" else 0))
            targets.append(row)
    gold, table = [], []
    for z, ms in MODELS.items():
        for ti, t in enumerate(C6_TARGETS):
            g = {}
            for mi, m in enumerate(ms):
                per = {s: 80 + ((mi * 3 + ti + si) % 5) + 0.25 * mi for si, s in enumerate(ps.SEEDS)}
                g[m] = st.mean(per.values())
                gold.append({"zoo": z, "target": t, "model": m, "gold_mean": repr(g[m]),
                             **{f"gold_seed{s}": repr(v) for s, v in per.items()}})
            best = ps.best_of(g)
            row = {"zoo": z, "target": t, "gold": "mean"}
            for col, mi in (("ref", 1), ("hscore", 0), ("logme", ti % len(ms))):
                reg = g[best] - g[ms[mi]]
                if bad == "c6" and col == "logme" and t == "pets":
                    reg += 0.01
                row |= {f"{col}_pick": ms[mi], f"{col}_regret": repr(reg),
                        f"{col}_top1": str(ms[mi] == best)}
            row |= {"rho_ref": repr(0.1 * ti), "hscore_rho_tuned": repr(0.2 + 0.1 * ti),
                    "hscore_rho_frozen": repr(0.9), "hscore_gap": repr(0.7 - 0.1 * ti),
                    "logme_rho_tuned": repr(0.3), "logme_rho_frozen": repr(0.8 - 0.05 * ti),
                    "logme_gap": repr(0.5 - 0.05 * ti)}
            if bad == "bool" and t == "eurosat":
                row["ref_top1"] = "1"
            table.append(row)
            table.append({**row, "gold": "42"})
    files = {"c6_gold": write(root / "gold.tsv", gold), "c6_table": write(root / "c6.tsv", table),
             "c4_values": write(root / "values.tsv", values),
             "c4_rankings": write(root / "rankings.tsv", rankings),
             "c5_runs": write(root / "runs.tsv", runs),
             "c5_targets": write(root / "targets.tsv", targets)}
    return {"files": files, "tuned": tuned, "root": root}


def run(fx: dict, out: str = "o") -> tuple[str, list[dict]]:
    f = fx["files"]
    quiet(ps.main, ["--c6-gold", str(f["c6_gold"]), "--c6-table", str(f["c6_table"]),
                    "--c4-values", str(f["c4_values"]), "--c4-rankings", str(f["c4_rankings"]),
                    "--c5-runs", str(f["c5_runs"]), "--c5-targets", str(f["c5_targets"]),
                    "--out", str(fx["root"] / out), "--no-pin"])
    rows = list(csv.DictReader((fx["root"] / f"{out}.tsv").open(), delimiter="\t"))
    return (fx["root"] / f"{out}_report.md").read_text(), rows


def test_d1_row_definitions() -> None:
    per = {"a": {"42": 0.70, "1": 0.72, "2": 0.71}, "b": {"42": 0.73, "1": 0.72, "2": 0.75}}
    r = ps.d1_row({"x": 1}, "a", "b", 0.0233333, per, "KT")
    sd = math.sqrt((st.stdev([0.70, 0.72, 0.71]) ** 2 + st.stdev([0.73, 0.72, 0.75]) ** 2) / 2)
    assert math.isclose(r["sd"], sd) and math.isclose(r["ratio"], 0.0233333 / sd)
    assert math.isclose(r["sd_diff"], st.stdev([0.03, 0.0, 0.04]))
    assert r["wins"] == 2 and r["seeds"] == 3 and r["tied"] == 0
    assert ps.d1_row({}, "a", "a", 0.0, per, "KT").get("sd") is None
    assert ps.d1_row({}, "a", "b", 0.001, per, "KT")["tied"] == 1
    assert ps.d1_row({}, "a", "b", 0.1, per, "vision")["tied"] == 1
    assert ps.d1_row({}, "a", "b", 0.10001, per, "vision")["tied"] == 0


def test_c4_uses_tuned_rate_and_summary_counts() -> None:
    with tempfile.TemporaryDirectory() as d:
        fx = build(Path(d))
        md, rows = run(fx)
        tuned = fx["tuned"]
        regs = [regret(tuned, t, pick(t, "hscore", s)) for t in ps.KT_TARGETS for s in ps.SEEDS]
        got = [r for r in rows if (r["result"], r["unit"], r["estimator"], r["quantity"])
               == ("C4", "tuned gold", "hscore", "mean_regret")]
        assert len(got) == 1 and math.isclose(float(got[0]["value"]), st.mean(regs))
        assert got[0]["units"] == "7" and got[0]["rankings"] == "21"
        fails = [r for r in rows if (r["result"], r["estimator"], r["quantity"])
                 == ("C4", "hscore", "failures")]
        assert fails[0]["value"] == str(sum(x > 0 for x in regs))
        z = [r for r in rows if (r["result"], r["estimator"], r["quantity"])
             == ("C4", "hscore", "mean_regret0")]
        assert math.isclose(float(z[0]["value"]),
                            st.mean(0.0 if x <= 0.001 else x for x in regs))
        assert "### D3 context" in md and chr(0x2014) not in md


def test_c5_regimes_use_seeds_42_1_2() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, rows = run(build(Path(d)))
        for k, name in enumerate(ps.REGIMES):
            per = kt_ps(k + 2)
            regs = [regret(per, t, pick(t, "logme", s)) for t in ps.KT_TARGETS for s in ps.SEEDS]
            got = [r for r in rows if (r["result"], r["unit"], r["estimator"], r["quantity"])
                   == ("C5", name, "logme", "mean_regret")]
            assert len(got) == 1 and math.isclose(float(got[0]["value"]), st.mean(regs)), name


def test_c6_d1_and_d2() -> None:
    with tempfile.TemporaryDirectory() as d:
        md, rows = run(build(Path(d)))
        d2 = {(r["unit"], r["estimator"], r["quantity"]): r for r in rows if r["task"] == "D2"}
        x = d2[("standard", "hscore", "rho_tuned")]
        vals = [0.2 + 0.1 * ti for ti in range(4)]
        assert math.isclose(float(x["value"]), st.mean(vals)) and x["units"] == "4"
        loo = [st.mean(vals[:i] + vals[i + 1:]) for i in range(4)]
        assert math.isclose(float(x["loo_lo"]), min(loo))
        assert math.isclose(float(x["loo_hi"]), max(loo))
        assert ("hetero", "reference", "top1") in d2 and ("hetero", "reference", "gap") not in d2
        d1 = [r for r in rows if (r["task"], r["result"], r["quantity"]) == ("D1", "C6",
                                                                            "mean_regret")]
        assert {(r["unit"], r["estimator"]) for r in d1} == {
            (z, e) for z in ps.ZOOS for e in (*ps.EST, "reference")}
        assert "| C6 | standard | reference |" in md


def test_reproduction_and_input_stops() -> None:
    for bad, msg in (("c4", "C4 tuned regret"), ("c5", "C5 lpft"), ("c6", "C6 ('standard', 'pets')"),
                     ("picks", "two picks"), ("bool", "True or False")):
        with tempfile.TemporaryDirectory() as d:
            assert msg in aborts(run, build(Path(d), bad)), bad
    with tempfile.TemporaryDirectory() as d:
        fx = build(Path(d))
        run(fx)
        assert "exists" in aborts(run, fx)


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as ex:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {ex!r}")
    print(f"{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
