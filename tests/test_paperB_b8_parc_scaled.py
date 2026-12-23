from __future__ import annotations

import contextlib
import csv
import io
import json
import random
import statistics as st
import tempfile
from decimal import Decimal
from pathlib import Path

from analysis import paperB_b8_parc_scaled as pb
from analysis import task4_evaluate as ta
from analysis.intervals import cluster_ci

REPO = Path(__file__).resolve().parents[1]
TARGETS, SEEDS = pb.pa2.TARGETS, pb.pa2.SEEDS
CANDS = ["scratch"] + [f"edubert_{t}_pretrain_full_encoder.pt" for t in TARGETS]
TASKS = ("agnews", "airline", "mnli", "qnli", "rte")
PATCHED = ("PARC_MD5", "EXECUTIONS_MD5", "NLP_SCORES_MD5", "OLD_SUMMARY_MD5",
           "PARC_SUMMARY_MD5", "NLP_SUMMARY_MD5", "ROWS_1221", "PICKS_1221", "BUILDER_151",
           "evaluate_kt")
KT_COLS = ["estimator", "track", "target", "budget", "seed", "view", "choice", "top1",
           "equivalent", "regret", "norm_regret", "negative_choice", "coverage", "rho", "tau",
           "pair_acc_decisive", "n_decisive", "extract_s", "score_s", "peak_mb"]


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        assert str(e).startswith("ABORT"), e
        return str(e)
    raise AssertionError("no abort")


def write_tsv(path: Path, rows: list[dict], cols: list[str] | None = None) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols or list(rows[0]), delimiter="\t",
                           lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def jsonl(path: Path, recs: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def src(c: str) -> str:
    return "scratch" if c == "scratch" else "src:" + c.split("_")[1]


def kt_cells(scores: dict, gold: dict) -> list[dict]:
    rows = []
    for est, by in scores.items():
        for (t, seed), sc in sorted(by.items()):
            for view in ("pretrained", "practical"):
                keep = {src(c): v for c, v in sc.items() if view == "practical" or c != "scratch"}
                g = {c: gold[t][c] for c in keep}
                choice = max(keep, key=lambda c: keep[c])
                best = max(g, key=g.get)
                rows.append({"estimator": est, "track": "B", "target": t, "budget": "n3000",
                             "seed": seed, "view": view, "choice": choice, "top1": choice == best,
                             "equivalent": choice == best, "regret": g[best] - g[choice],
                             "norm_regret": 0.0, "coverage": f"{len(keep)}/{len(keep)}",
                             "negative_choice": (t, choice) in {("ednet", "src:junyi"),
                                                                ("assist2009", "scratch")},
                             "rho": pb.spearman(keep, g), "tau": 0.1, "pair_acc_decisive": 0.5,
                             "n_decisive": 3, "extract_s": 2.0, "score_s": 1.0, "peak_mb": 0})
    return rows


def kt_summary(cells: list[dict], extract: float = 2.0) -> list[dict]:
    out = []
    for est in sorted({c["estimator"] for c in cells}):
        for view in ("practical", "pretrained"):
            rs = [c for c in cells if c["estimator"] == est and c["view"] == view]
            out.append({"estimator": est, "track": "B", "view": view, "rankings": len(rs),
                        "targets": 7, "rho": st.mean(r["rho"] for r in rs), "tau": 0.1,
                        "pair_acc_decisive": 0.5, "top1": sum(r["top1"] for r in rs),
                        "equivalent": sum(r["equivalent"] for r in rs),
                        "mean_regret": st.mean(r["regret"] for r in rs),
                        "max_regret": max(r["regret"] for r in rs),
                        "negative_choices": sum(r["negative_choice"] for r in rs),
                        "seed_stability_tau": 0.25, "extract_s": extract, "score_s": 1.0})
    return out


def build(tp: Path) -> dict:
    rng = random.Random(5)
    gold = {t: {src(c): rng.random() for c in CANDS} for t in TARGETS}
    kt = {pb.KT_OLD: {}, pb.KT_NEW: {}, "largest source": {}}
    files = {"parc": [], "scaled": []}
    for t in TARGETS:
        recs = {e: [] for e in kt}
        for seed in SEEDS:
            for c in CANDS:
                base = rng.random() + (5.0 if (t, seed, c) == ("junyi", 42, CANDS[1]) else 0)
                sc = {pb.KT_OLD: base, pb.KT_NEW: base + rng.gauss(0, 0.3),
                      "largest source": rng.random()}
                for e in kt:
                    kt[e].setdefault((t, seed), {})[c] = sc[e]
                    recs[e].append({"estimator": e, "target": t, "seed": seed, "candidate": c,
                                    "score": sc[e], "score_direction": "higher_is_better"})
        for e, key in ((pb.KT_OLD, "parc"), (pb.KT_NEW, "scaled")):
            p = tp / f"{key}_{t}.jsonl"
            jsonl(p, recs[e])
            files[key].append(str(p))
    cells_all = kt_cells(kt, gold)
    no_new = [c for c in cells_all if c["estimator"] != pb.KT_NEW]
    write_tsv(tp / "parc_summary.tsv", kt_summary(no_new, extract=9.0))
    other = kt_summary([c for c in no_new if c["estimator"] == "largest source"], 7.0)
    write_tsv(tp / "old_summary.tsv",
              other + [{**r, "estimator": "hscore_kt_causal", "rho": 0.4} for r in other])
    gmodels = ta.load_gold()
    nlp = {pb.NLP_OLD: [], pb.NLP_NEW: []}
    for task in TASKS:
        for pooling in ("cls", "mean"):
            for seed in SEEDS:
                for m in sorted(gmodels[(task, pooling)]):
                    base = rng.random()
                    for e, v in ((pb.NLP_OLD, base), (pb.NLP_NEW, base + rng.gauss(0, 0.2))):
                        nlp[e].append({"estimator": e, "task": task, "model": m,
                                       "pooling": pooling, "seed": seed, "score": v,
                                       "score_direction": "higher_is_better"})
    jsonl(tp / "nlp_parc.jsonl", nlp[pb.NLP_OLD])
    jsonl(tp / "nlp_scaled.jsonl", nlp[pb.NLP_NEW])
    with contextlib.redirect_stdout(io.StringIO()):
        ta.main(["--scores", str(tp / "nlp_parc.jsonl"), "--out", str(tp / "pinned_nlp")])
    (tp / "executions.tsv").write_text("x\n")
    builder = {}
    for view in ("pretrained", "practical"):
        rs = [c for c in cells_all if c["estimator"] == pb.KT_OLD and c["view"] == view]
        builder[view] = sum(c["negative_choice"] for c in rs) + sum(
            (c["target"], c["choice"]) == ("junyi", "src:assist2017") for c in rs)
    return {"files": files, "cells": cells_all, "kt": kt, "builder": builder}


def argv(tp: Path, f: dict, out: Path) -> list[str]:
    return ["--kt-parc", *f["parc"], "--kt-scaled", *f["scaled"], "--executions", str(tp / "executions.tsv"), "--nlp-parc", str(tp / "nlp_parc.jsonl"),
            "--nlp-scaled", str(tp / "nlp_scaled.jsonl"), "--parc-summary",
            str(tp / "parc_summary.tsv"), "--old-summary", str(tp / "old_summary.tsv"),
            "--nlp-summary", str(tp / "pinned_nlp_summary.tsv"), "--code_root", str(REPO),
            "--out", str(out)]


def run(tp: Path, fx: dict, out: Path, cells: list[dict] | None = None) -> str:
    saved = {k: getattr(pb, k) for k in PATCHED}
    nlp_pin = {r["regime"]: r for r in pb.tsv(str(tp / "pinned_nlp_summary.tsv"))}
    kt_pin = {r["view"]: r for r in pb.tsv(str(tp / "parc_summary.tsv"))
              if r["estimator"] == pb.KT_OLD}

    def fake(a, prefix):
        rows = fx["cells"] if cells is None else cells
        write_tsv(Path(f"{prefix}_cells.tsv"), rows, KT_COLS)
        write_tsv(Path(f"{prefix}_summary.tsv"), kt_summary(rows))
    pb.PARC_MD5 = {t: pb.pa.md5(tp / f"parc_{t}.jsonl") for t in TARGETS}
    pb.EXECUTIONS_MD5 = pb.pa.md5(tp / "executions.tsv")
    pb.NLP_SCORES_MD5 = pb.pa.md5(tp / "nlp_parc.jsonl")
    pb.OLD_SUMMARY_MD5 = pb.pa.md5(tp / "old_summary.tsv")
    pb.PARC_SUMMARY_MD5 = pb.pa.md5(tp / "parc_summary.tsv")
    pb.NLP_SUMMARY_MD5 = pb.pa.md5(tp / "pinned_nlp_summary.tsv")
    pb.ROWS_1221 = {**{v: pb.kt_row(r) for v, r in kt_pin.items()},
                    **{g: pb.nlp_row(r) for g, r in nlp_pin.items()}}
    pb.PICKS_1221 = pb.picks_line("PARC", fx["kt"][pb.KT_OLD])
    pb.BUILDER_151 = fx["builder"]
    pb.evaluate_kt = fake
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            pb.main(argv(tp, fx["files"], out))
    finally:
        for k, v in saved.items():
            setattr(pb, k, v)
    return buf.getvalue()


def test_rows_1221_are_in_results() -> None:
    text = (REPO / "RESULTS.md").read_text()
    for row in pb.ROWS_1221.values():
        assert f"\n{row}\n" in text, row
    assert f"\n{pb.PICKS_1221}\n" in text
    assert pb.BUILDER_151 == {"pretrained": 6, "practical": 4}


def test_rounding_and_rows() -> None:
    assert pb.sg("-0.23465") == "-0.2347" and pb.sg("0.23465") == "+0.2347"
    assert pb.sg("-0.00004") == "+0.0000" and pb.u("1.645", 2) == "1.65"
    assert pb.sg(0.03125) == "+0.0313"
    r = {"view": "pretrained", "rankings": "21", "rho": "-0.23471", "tau": "-0.19734",
         "pair_acc_decisive": "0.38009", "top1": "1", "equivalent": "1",
         "mean_regret": "0.006745", "max_regret": "0.01031", "negative_choices": "5",
         "seed_stability_tau": "0.36514"}
    assert pb.kt_row(r) == pb.ROWS_1221["pretrained"]
    n = {"regime": "tuned", "rankings": "30", "rho": "-0.01306", "tau": "-0.00634",
         "pair_acc": "0.51071", "top1": "8", "tied_with_best": "10", "mean_regret": "3.8666",
         "max_regret": "9.996", "seed_stability": "0.63171"}
    assert pb.nlp_row(n) == pb.ROWS_1221["tuned"]


def test_stats_counts_and_reading() -> None:
    recs = [{"group": g, "d": Decimal(x)} for g, x in
            (("a", "0.1"), ("a", "0.3"), ("b", "-0.2"), ("c", "0"), ("c", "0.5"))]
    s = pb.stats(recs, "d")
    assert s["mean"] == Decimal("0.14") and (s["units"], s["n"]) == (3, 5)
    assert s["loo"] == (Decimal("0.2") / 3, Decimal("0.225"))
    fl = [{"group": r["group"], "x": float(r["d"])} for r in recs]
    lo, hi, _ = cluster_ci(fl, "x", lambda q, k: st.mean(r[k] for r in q), 20000, 0)
    assert (s["lo"], s["hi"]) == (lo, hi) and lo <= 0.14 <= hi
    assert pb.counts(recs) == "3 / 1 / 1 of 5"
    assert [pb.side(*x) for x in ((0.01, 0.2), (-0.2, -0.01), (-0.1, 0.1), (0.0, 0.1))] == [
        "above", "below", "spans", "spans"]
    p = pb.paired({("a", "n", "1"): Decimal("0.2")}, {("a", "n", "1"): Decimal("-0.1")}, 0)
    assert p == [{"group": "a", "old": Decimal("0.2"), "new": Decimal("-0.1"),
                  "d": Decimal("-0.3")}]
    assert "different rankings" in aborts(lambda: pb.paired({("a",): 1}, {("b",): 1}, 0))


def test_kt_gate() -> None:
    def row(e, v, rho="0.1", ex="1"):
        return {"estimator": e, "track": "B", "view": v, "rho": rho, "extract_s": ex,
                "score_s": ex}
    other = [row("logme", "pretrained"), row("logme", "practical")]
    parc = [row(pb.KT_OLD, "pretrained"), row(pb.KT_OLD, "practical")]
    new = [row(pb.KT_NEW, "pretrained"), row(pb.KT_NEW, "practical")]
    got, n = pb.kt_gate([*other, *[row(pb.KT_OLD, v, ex="9") for v in ("pretrained", "practical")],
                         *new], parc + other, other)
    assert n == 2 and sorted(got) == sorted((e, v) for e in (pb.KT_OLD, pb.KT_NEW)
                                            for v in ("pretrained", "practical"))
    good = [*other, *parc, *new]
    assert pb.kt_gate(good, parc + other, other + [row("probe", "practical")])[1] == 2
    assert "12.7 summary" in aborts(lambda: pb.kt_gate(good, parc + other + [row("x", "practical")],
                                                       other))
    assert "12.7 summary" in aborts(lambda: pb.kt_gate(good, parc + other, other[:1]))
    assert "parc_estimators_summary" in aborts(lambda: pb.kt_gate(
        [*other, row(pb.KT_OLD, "pretrained", "0.2"), parc[1], *new], parc + other, other))
    assert "12.7 summary" in aborts(lambda: pb.kt_gate(
        [row("logme", "pretrained", "0.3"), other[1], *parc, *new], parc + other, other))
    assert "parc_scaled rows" in aborts(lambda: pb.kt_gate([*other, *parc, new[0]],
                                                           parc + other, other))
    assert "other PARC rows" in aborts(lambda: pb.kt_gate([*other, parc[0], *new],
                                                          parc + other, other))


def test_nlp_gate() -> None:
    def row(e, g, rho="0.1"):
        return {"estimator": e, "regime": g, "rho": rho}
    old = [row("parc", "frozen"), row("parc", "tuned")]
    new = [row("parc_scaled", "frozen"), row("parc_scaled", "tuned")]
    assert len(pb.nlp_gate(old, [dict(r) for r in old], new)) == 4
    assert "does not reproduce" in aborts(lambda: pb.nlp_gate(old, [old[0], row("parc", "tuned",
                                                                                "0.2")], new))
    assert "expected" in aborts(lambda: pb.nlp_gate(old, old, new[:1]))


def test_per_ranking_and_mean_gate() -> None:
    cells = [{"estimator": "e", "track": "B", "view": "pretrained", "target": t, "budget": "n",
              "seed": s, "rho": r} for t, s, r in (("a", "1", "0.1"), ("a", "2", "0.25"),
                                                   ("b", "1", "-0.05"))]
    key = ("target", "budget", "seed")
    got = pb.per_ranking(cells, "e", "view", "pretrained", key, 3)
    assert got[("a", "n", "2")] == Decimal("0.25")
    pb.mean_gate(got, {"rho": "0.1000000001"}, "e")
    assert "summary row" in aborts(lambda: pb.mean_gate(got, {"rho": "0.10006"}, "e"))
    assert "expected 4" in aborts(lambda: pb.per_ranking(cells, "e", "view", "pretrained", key, 4))
    assert "twice" in aborts(lambda: pb.per_ranking(cells + cells[:1], "e", "view", "pretrained",
                                                    key, 3))
    bad = [*cells[:2], {**cells[2], "rho": ""}]
    assert "no rho" in aborts(lambda: pb.per_ranking(bad, "e", "view", "pretrained", key, 3))


def test_picks_tie_rule() -> None:
    sc = {}
    for t in TARGETS:
        for s in SEEDS:
            sc[(t, s)] = {c: 0.0 for c in CANDS}
            sc[(t, s)]["scratch"] = 9.0
    per, own = pb.picks(sc)
    last = max(CANDS[1:]).split("_")[1]
    assert own == 3 and all(v == ["own" if t == last else last] * 3 for t, v in per.items())
    assert pb.picks_line("X", sc).startswith("Own-encoder picks: 3/21. X's top pretrained")


def test_builder_sign_negatives() -> None:
    def c(t, choice, neg, view="pretrained"):
        return {"estimator": "e", "track": "B", "view": view, "target": t, "budget": "n3000",
                "choice": choice, "negative_choice": str(neg)}
    cells = [c("junyi", "src:assist2017", False), c("junyi", "src:assist2017", True),
             c("ednet", "src:junyi", True), c("junyi", "src:ednet", False),
             c("junyi", "src:assist2017", False, "practical")]
    assert pb.negatives(cells, "e") == {"pretrained": (2, 3), "practical": (0, 1)}


def test_within_ranking_agreement() -> None:
    old = {("a", 1): {"scratch": 9, "x": 3, "y": 2, "z": 1, "u": 0, "v": -1, "w": -2, "q": -3}}
    same = pb.within(old, {k: dict(v) for k, v in old.items()})
    assert (same["n"], same["mean"], same["same"], same["change"]) == (1, Decimal("1.0"), 1, 0)
    flip = {k: {**v, "x": 1, "z": 3} for k, v in old.items()}
    w = pb.within(old, flip)
    assert (w["same"], w["change"]) == (0, 1) and w["mean"] < 1
    assert "expected 7" in aborts(lambda: pb.within({("a", 1): {"x": 1, "y": 2}},
                                                    {("a", 1): {"x": 1, "y": 2}}))


def test_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        fx = build(tp)
        log = run(tp, fx, tp / "b8")
        rep = (tp / "b8_report.md").read_text()
        assert rep in log and f"wrote {tp / 'b8_report.md'} md5" in log
        assert "settings: KT 21 rankings per view, NLP 30 per gold" in log
        old, new = ([c for c in fx["cells"] if c["estimator"] == e and c["view"] == "pretrained"]
                    for e in (pb.KT_OLD, pb.KT_NEW))
        d = [Decimal(repr(c2["rho"])) - Decimal(repr(c1["rho"]))
             for c1, c2 in zip(old, new, strict=True)]
        assert f"| KT pretrained | 21 | 7 | {pb.sg(sum(d) / 21)} | [" in rep
        assert rep.count("| NLP tuned | 30 | 5 |") == 1 and "| NLP frozen | 30 |" in rep
        assert f"| {pb.KT_NEW} | pretrained | 21 |" in rep and "| parc_scaled | tuned | 30 |" in rep
        assert "other 2 rows equal the 12.7 summary" in rep
        assert "| KT | 21 |" in rep and "| NLP | 30 |" in rep
        assert all((tp / f"b8_{s}_summary.tsv").exists() for s in ("kt", "nlp_parc",
                                                                    "nlp_scaled"))
        assert "exist" in aborts(lambda: run(tp, fx, tp / "b8"))
        moved = [{**c, "rho": c["rho"] + 0.5} if c["estimator"] == pb.KT_OLD else c
                 for c in fx["cells"]]
        assert "parc_estimators_summary" in aborts(lambda: run(tp, fx, tp / "x", moved))
        jsonl(tp / "nlp_scaled.jsonl", [json.loads(x) for x in
                                        (tp / "nlp_scaled.jsonl").read_text().splitlines()][1:])
        assert "7 models in 30 rankings" in aborts(lambda: run(tp, fx, tp / "y"))


def test_evaluator_commands() -> None:
    seen = []
    saved = pb.run
    pb.run = lambda cmd, repo: seen.append(cmd)
    try:
        a = pb.argparse.Namespace(code_root=str(REPO), executions="e.tsv", processed_root="proc",
                                  kt_parc=[f"p{i}.jsonl" for i in range(7)],
                                  kt_scaled=[f"s{i}.jsonl" for i in range(7)])
        pb.evaluate_kt(a, "pre")
        pb.evaluate_nlp(a, "n.jsonl", "pre2")
    finally:
        pb.run = saved
    kt, nlp = seen
    i, j = kt.index("--scores"), kt.index("--out-prefix")
    want = [str(Path(f).resolve()) for f in [*a.kt_parc, *a.kt_scaled]]
    assert kt[i + 1:j] == want and kt[1].endswith("analysis/evaluate_estimators.py")
    assert "--margin" not in kt and "--boots" not in kt
    assert nlp[1].endswith("analysis/task4_evaluate.py") and nlp[-2:] == [
        "--out", str(Path("pre2").resolve())]


def test_pins() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        fx = build(tp)
        assert "md5" in aborts(lambda: pb.main(argv(tp, fx["files"], tp / "z")))
        assert pb.PARC_SUMMARY_MD5 == "d2a05f591c19c208778469ba542179ff"
        assert pb.NLP_SUMMARY_MD5 == "9f83da2b69115ea0d0d6d6d406ba102b"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e!r}")
            failed += 1
    print(f"{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
