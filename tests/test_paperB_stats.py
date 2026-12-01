from __future__ import annotations

import math
import random
import statistics as st
import sys
import tempfile
from pathlib import Path

from analysis import paperB_stats as p
from analysis import warning_metrics as wm

TARGETS = ["algebra2005", "algebra2006", "assist2009", "assist2017", "bridge2006", "ednet",
           "junyi"]
SRCS = [f"src:{t}" for t in TARGETS]
SEEDS = (1, 2, 3, 4, 5, 42)
TASKS = ("agnews", "airline", "mnli", "qnli", "rte")
MODELS = [f"m{i}" for i in range(7)]


def raises_exit(fn, *args) -> bool:
    try:
        fn(*args)
    except SystemExit:
        return True
    return False


def test_q_rounds_once_half_away_from_zero() -> None:
    assert p.q(0.00125) == "0.0013"
    assert p.q(-0.00005) == "-0.0001"
    assert p.q(-0.00001, sign=True) == "+0.0000"
    assert p.q(0.5, sign=True) == "+0.5000"
    assert p.q(2.695, "0.01") == "2.70"
    assert p.q(float("nan")) == "nan"


def test_wilson_reproduces_12_16() -> None:
    lo, hi = p.wilson(18, 20)
    assert (p.q(100 * lo, "1"), p.q(100 * hi, "1")) == ("70", "97")
    lo, hi = p.wilson(4, 10)
    assert (p.q(100 * lo, "1"), p.q(100 * hi, "1")) == ("17", "69")


def test_summarize_value_interval_and_leave_one_out() -> None:
    recs = [{"group": g, "x": float(i)} for i, g in enumerate("aabbcc")]
    s = p.summarize(recs, "x")
    assert s["value"] == 2.5 and s["units"] == 3 and s["n"] == 6
    assert s["lo"] <= s["value"] <= s["hi"]
    assert (s["loo_lo"], s["loo_hi"]) == (1.5, 3.5)
    nan = [{"group": "a", "x": float("nan")}, {"group": "b", "x": 1.0}]
    assert p.m_mean(nan, "x") == 1.0


def test_kt_gold_means_and_aborts() -> None:
    cells = {("B", "t", "n3000"): {c: {s: 0.7 + i * 0.01 for s in SEEDS}
                                   for i, c in enumerate(SRCS)}}
    gold, per_seed = p.kt_gold(cells, ["t"])
    assert abs(gold["t"]["src:junyi"] - 0.76) < 1e-12 and len(per_seed["t"]) == 7
    short = {("B", "t", "n3000"): {c: {1: 0.7} for c in SRCS}}
    assert raises_exit(p.kt_gold, short, ["t"])
    assert raises_exit(p.kt_gold, cells, ["missing"])


def test_d1_kt_pooled_sd_paired_sd_and_wins() -> None:
    a = {1: 0.70, 2: 0.72, 3: 0.71, 4: 0.69, 5: 0.70, 42: 0.72}
    steps = (0.01, 0.02, -0.01, 0.01, 0.0, 0.01)
    b = {s: v + d for (s, v), d in zip(a.items(), steps, strict=True)}
    per_seed = {"t": {"src:a": a, "src:b": b}}
    reg = st.mean(b.values()) - st.mean(a.values())
    out = p.d1_kt([{"group": "t", "choice": "src:a", "best": "src:b", "regret": reg},
                   {"group": "t", "choice": "src:b", "best": "src:b", "regret": 0.0}], per_seed)
    assert len(out) == 1
    pooled = math.sqrt((st.stdev(a.values()) ** 2 + st.stdev(b.values()) ** 2) / 2)
    assert abs(out[0]["sd"] - pooled) < 1e-12 and abs(out[0]["ratio"] - reg / pooled) < 1e-12
    assert out[0]["wins"] == 4 and out[0]["seeds"] == 6
    assert abs(out[0]["sd_diff"] - st.stdev([0.01, 0.02, -0.01, 0.01, 0.0, 0.01])) < 1e-12


def test_d1_nlp_flags_copied_sd() -> None:
    gold = {("mnli", "mean"): {"m0": {"tuned": (80.0, 3.0)}, "m1": {"tuned": (82.0, 4.0)}},
            ("rte", "cls"): {"m0": {"tuned": (60.0, 1.0)}, "m1": {"tuned": (62.0, 1.0)}}}
    recs = [{"setting": s, "choice": "m0", "best": "m1", "regret": 2.0} for s in gold]
    out = p.d1_nlp(recs, gold, {"m1"})
    assert [r["flag"] for r in out] == ["copied SD", ""]
    assert abs(out[0]["ratio"] - 2.0 / math.sqrt(12.5)) < 1e-12 and out[1]["ratio"] == 2.0


def test_d3_label_and_quoted_interval() -> None:
    assert p.d3_label(0.0003, 0.0057, 6, 6)[0] == "robust failure"
    assert p.d3_label(-0.0001, 0.0035, 6, 6) == ("near-tie", "interval includes zero")
    assert p.d3_label(0.001, 0.002, 4, 6) == ("near-tie", "best ahead on only 4/6 seeds")
    assert p.quoted_interval(p.D3_QUOTES["algebra2006"][1]) == (0.0017, -0.0001, 0.0035)
    assert p.quoted_interval(p.D3_QUOTES["assist2017"][1]) == (0.003, 0.0003, 0.0057)


def warning_recs(rng: random.Random, groups: list[str], per: int, tag: str) -> list[dict]:
    recs = []
    for g in groups:
        for i in range(per):
            y = int(rng.random() < 0.6)
            r = {"group": g, "id": f"{tag} {g} {i}", "y": y,
                 "regret": rng.random() * (3.0 if y else 0.5), "frozen": rng.gauss(0, 1)}
            for k in p.EPOCHS:
                r[f"s{k}"] = rng.uniform(-1, 1)
                r[f"n{k}"] = r[f"f{k}"] = r[f"s{k}"] > 0
            recs.append(r)
    return recs


def test_cov_metric_matches_warning_metrics_coverage() -> None:
    recs = warning_recs(random.Random(3), list(TASKS), 6, "x")
    rows = wm.coverage("x", recs)[1]
    for row in rows:
        k = row["epoch"]
        always, margin = p.cov_metric("always")(recs, k), p.cov_metric("margin")(recs, k)
        assert abs(always - (row["rule_regret"] - row["always_regret"])) < 1e-12
        assert abs(margin - (row["rule_regret"] - row["margin_regret"])) < 1e-12
    none = [{**r, "f1": True} for r in recs]
    assert math.isnan(p.cov_metric("always")(none, 1))


def test_early_rank_ties_go_to_hscore_order() -> None:
    gold = {"src:a": 0.70, "src:b": 0.72, "src:c": 0.71}
    dec = {"val": {"src:a": {1: 0.65}, "src:b": {1: 0.65}, "src:c": {1: 0.60}},
           "rank": {"src:a": 1.0, "src:b": 2.0, "src:c": 3.0}}
    r = p.early_rank(dec, gold, 1)
    assert r["top1"] == 0 and abs(r["regret"] - 0.02) < 1e-12
    dec["rank"] = {"src:a": 2.0, "src:b": 1.0, "src:c": 3.0}
    assert p.early_rank(dec, gold, 1)["top1"] == 1


def test_f1_parts_add_up_and_normalize() -> None:
    recs = p.f1_records({"t1": 0.003, "t2": 0.001}, {"t1": 0.002, "t2": 0.0015},
                        {"t1": 0.01, "t2": 0.02}, {"t1": "t1", "t2": "t2"})
    for r in recs:
        assert abs(r["total"] - r["shift"] - r["est"]) < 1e-15
    assert recs[1]["est"] < 0
    norm = p.m_ratio("total", "rand")(recs, "total")
    assert abs(norm - 0.002 / 0.015) < 1e-12


def test_compare_wording_follows_the_interval() -> None:
    below = p.compare({"value": -2.0, "lo": -3.0, "hi": -1.0}, "x")
    above = p.compare({"value": 0.11, "lo": 0.02, "hi": 0.19}, "x")
    spans_lower = p.compare({"value": -0.5, "lo": -1.0, "hi": 0.2}, "x")
    spans_higher = p.compare({"value": 0.5, "lo": -0.2, "hi": 1.0}, "x")
    assert below.startswith("lower regret than x (") and "includes zero" not in below
    assert above.startswith("higher regret than x (") and "includes zero" not in above
    assert spans_lower.startswith("lower regret than x in point estimate only")
    assert spans_higher.startswith("higher regret than x in point estimate only")
    assert "includes zero" in spans_lower and "includes zero" in spans_higher


def test_check_quotes_needs_exactly_one_copy() -> None:
    assert not raises_exit(p.check_quotes, "a line\nother", ["a line"])
    assert raises_exit(p.check_quotes, "a line\na line", ["a line"])
    assert raises_exit(p.check_quotes, "other", ["a line"])
    assert raises_exit(p.as_bool, "yes")


def fixtures(rng: random.Random) -> tuple[dict, dict, dict, list[dict], dict]:
    per_seed = {t: {c: {s: 0.70 + 0.001 * i + rng.random() * 0.0004 for s in SEEDS}
                    for i, c in enumerate(SRCS)} for t in TARGETS}
    gold = {t: {c: st.mean(v.values()) for c, v in per_seed[t].items()} for t in TARGETS}
    best = {t: max(gold[t], key=gold[t].get) for t in TARGETS}
    est = {}
    for name in (*p.KT_EST, *p.PROXIES):
        recs = []
        for t in TARGETS:
            for s in (42, 1, 2):
                c = f"src:{t}" if t in p.FAILS or rng.random() < 0.3 else best[t]
                reg = gold[t][best[t]] - gold[t][c]
                recs.append({"group": t, "seed": s, "choice": c, "best": best[t],
                             "regret": reg, "rho": rng.uniform(-1, 1), "top1": int(c == best[t]),
                             "tied": 0, "regret_tie0": reg})
        est[name] = recs
    oracle = {}
    for t in TARGETS:
        c = f"src:{t}" if t in p.FAILS else best[t]
        reg = gold[t][best[t]] - gold[t][c]
        oracle[t] = {"group": t, "rho": rng.uniform(0, 1), "top1": int(c == best[t]), "tied": 0,
                     "regret": reg, "regret_tie0": reg, "pick": c,
                     **{f"{e}_{g}": rng.uniform(0, 1) for e in p.KT_EST
                        for g in ("frozen", "tuned")}}
    kt = {"targets": TARGETS, "gold": gold, "per_seed": per_seed, "best": best, "est": est,
          "oracle": oracle}
    settings = [(t, pool) for t in TASKS for pool in ("cls", "mean")]
    ngold = {s: {m: {"tuned": (80.0 + i + rng.random(), 0.5 + rng.random()),
                     "frozen": (70.0 + rng.random() * 5, 1.0), "logme": rng.random()}
                 for i, m in enumerate(MODELS)} for s in settings}
    nbest = {s: max(MODELS, key=lambda m, s=s: ngold[s][m]["tuned"][0]) for s in settings}
    nest = {}
    for e in p.NLP_EST:
        recs = []
        for s in settings:
            for seed in (42, 1, 2):
                c = rng.choice(MODELS)
                reg = ngold[s][nbest[s]]["tuned"][0] - ngold[s][c]["tuned"][0]
                rt, rf = rng.uniform(-1, 1), rng.uniform(0, 1)
                recs.append({"group": s[0], "setting": s, "seed": seed, "choice": c,
                             "best": nbest[s], "regret": reg, "rho": rt,
                             "top1": int(c == nbest[s]), "tied": 0, "regret_tie0": reg,
                             "rho_frozen": rf, "top1_frozen": int(rng.random() < 0.5),
                             "regret_frozen": rng.random(), "gap": rf - rt})
        nest[e] = recs
    noracle = {s: {"group": s[0], "rho": rng.uniform(0, 1), "top1": 0, "tied": 0,
                   "regret": 1.0 + rng.random(), "regret_tie0": 0.5, "pick": "m0"}
               for s in settings}
    rand = {s: rng.uniform(3, 5) for s in settings}
    nlp = {"gold": ngold, "settings": settings, "est": nest, "oracle": noracle,
           "copied": {"m3", "m4", "m5", "m6"}, "rand": rand}
    sets = {"StudentBERT": warning_recs(rng, TARGETS, 3, "sb")}
    for name in ("42,1,2", "3,4,5", "6,7,8"):
        sets[name] = warning_recs(rng, list(TASKS), 6, name)
    sets[p.POOL] = [r for k in ("42,1,2", "3,4,5", "6,7,8") for r in sets[k]]
    det = []
    for name, recs in sets.items():
        for row in wm.evaluate(f"synthetic {name}", recs)[1]:
            det.append({**row, "data": name})
    early = {k: [{"group": t, "rho": rng.uniform(-1, 1), "top1": int(rng.random() < 0.5),
                  "regret": rng.random() * 0.002} for t in TARGETS for _ in range(3)]
             for k in p.EPOCHS}
    return kt, nlp, sets, det, early


def test_main_smoke_on_synthetic_inputs() -> None:
    kt, nlp, sets, det, early = fixtures(random.Random(0))
    saved = (p.load_kt, p.load_nlp, p.load_warning, p.load_early)
    p.load_kt = lambda a, pinned: kt
    p.load_nlp = lambda a, pinned: nlp
    p.load_warning = lambda a, pinned, checks: (sets, det)
    p.load_early = lambda a, k: early
    try:
        with tempfile.TemporaryDirectory() as d:
            dummy = Path(d) / "x.tsv"
            dummy.write_text("x\n")
            args = [f"--{n}={dummy}" for n in ("executions", "estimators-cells", "frozen-cells",
                                              "pairs", "trajectories", "warning-tsv",
                                              "coverage-tsv", "scores", "gold")]
            results = Path(d) / "RESULTS.md"
            results.write_text("\n".join([x[4] for x in p.E3]
                                         + [v[1] for v in p.D3_QUOTES.values()]) + "\n")
            p.main(args + [f"--results={results}", f"--out={Path(d) / 'paperB_stats'}",
                           "--new-results", "--no-figure"])
            text = (Path(d) / "paperB_stats_report.md").read_text()
            rows = (Path(d) / "paperB_stats.tsv").read_text().splitlines()
    finally:
        p.load_kt, p.load_nlp, p.load_warning, p.load_early = saved
    for h in ("## D1.", "## D2.", "## D3.", "## D4.", "## D5.", "## E3.", "## F1."):
        assert h in text, h
    assert "not applicable (--new-results)" in text
    assert "ASSISTments 2017 is the robust failure" in text
    assert "Algebra 2006 is a near-tie (interval includes zero" in text
    assert text.count("| 12.") + text.count("| 13") >= len(p.E3)
    assert chr(0x2014) not in text
    assert len(rows) > 100 and rows[0].startswith("task\tdomain\testimator\tquantity\tvalue")
    assert all(len(r.split("\t")) == len(rows[0].split("\t")) for r in rows)


def test_main_aborts_on_unpinned_inputs() -> None:
    with tempfile.TemporaryDirectory() as d:
        dummy = Path(d) / "x.tsv"
        dummy.write_text("x\n")
        args = [f"--{n}={dummy}" for n in ("executions", "estimators-cells", "frozen-cells",
                                          "pairs", "trajectories", "warning-tsv",
                                          "coverage-tsv", "scores", "gold", "results")]
        assert raises_exit(p.main, args + [f"--out={Path(d) / 'o'}"])


TESTS = [test_q_rounds_once_half_away_from_zero, test_wilson_reproduces_12_16,
         test_summarize_value_interval_and_leave_one_out, test_kt_gold_means_and_aborts,
         test_d1_kt_pooled_sd_paired_sd_and_wins, test_d1_nlp_flags_copied_sd,
         test_d3_label_and_quoted_interval, test_cov_metric_matches_warning_metrics_coverage,
         test_early_rank_ties_go_to_hscore_order, test_f1_parts_add_up_and_normalize,
         test_compare_wording_follows_the_interval, test_check_quotes_needs_exactly_one_copy, test_main_smoke_on_synthetic_inputs,
         test_main_aborts_on_unpinned_inputs]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
