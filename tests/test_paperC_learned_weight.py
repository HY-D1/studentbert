from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
import json
import math
import random
import statistics as st
import sys
import tempfile
from pathlib import Path

import numpy as np
import test_paperC_split_eval as fx

from analysis import paperC_learned_weight as lw
from analysis import paperC_split_eval as pse
from analysis import prior_informed_halving as pih
from analysis import regret_compute as rc

NLP_TASKS, NLP_MODELS = ("agnews", "airline", "mnli", "qnli", "rte"), [f"e/{i}" for i in range(7)]


def made_up(rng: np.random.Generator, models: int, refs: int | None, seeds: int = 2) -> list:
    out = []
    for c in lw.simulate(rng, (1, models, refs, seeds), 0.7)["t0"]:
        late = c.curves[:, 0] + rng.normal(size=models)
        out.append(lw.Case(c.score, np.column_stack([c.curves[:, 0], late]), c.final))
    return out


def by_hand(train: dict) -> tuple[float, float, float, float]:
    rows, weights = [], []
    for cs in train.values():
        for c in cs:
            s = c.score / np.std(c.score, ddof=1)
            v = c.curves[:, 1] / np.std(c.curves[:, 0], ddof=1)
            own = isinstance(c.final, list)
            runs = c.final if own else list(c.final.T)
            sd = np.std([r.mean() for r in runs], ddof=1)
            pairs = list(itertools.combinations(range(len(s)), 2))
            for i, j in pairs:
                of_i, of_j = (list(itertools.permutations(runs[k] / sd, 2)) for k in (i, j))
                picks = list(itertools.product(of_i, of_j) if own else
                             zip(of_i, of_j, strict=True))
                for x, y in picks:
                    rows.append((s[i] - s[j], v[i] - v[j], x[0] - y[0], x[1] - y[1]))
                    weights.append(1 / (len(picks) * len(pairs) * len(cs) * len(train)))
    s, v, f1, f2 = np.array(rows).T

    def mean(x):
        return float(np.dot(x, weights))
    s = s / (mean(s * f1) / mean(f1 * f2))
    v = v / (mean(v * f1) / mean(f1 * f2))
    a, e = mean((s - f1) * (s - f2)), mean((v - f1) * (v - f2))
    c = mean((s - f1) * (v - f2))
    return a, e, c, (e - c) / (a + e - 2 * c)


def test_equals_the_written_steps() -> None:
    for refs in (3, None):
        rng = np.random.default_rng(1)
        train = {f"{n}": made_up(rng, n, refs) for n in (9, 7, 8, 10)}
        w = lw.learn(train, 1, 2)
        assert 0 < w.w < 1, w
        assert np.allclose((w.a, w.e, w.c, w.w), by_hand(train), rtol=1e-9), (w, by_hand(train))


def test_scale_of_the_inputs_does_not_matter() -> None:
    rng = np.random.default_rng(4)
    train = {f"t{i}": made_up(rng, 6, 3) for i in range(4)}
    other = {t: [lw.Case(100 * c.score + 5, c.curves / 9, 3 * c.final - 1) for c in cs]
             for t, cs in train.items()}
    assert abs(lw.learn(train, 1, 2).w - lw.learn(other, 1, 2).w) < 1e-10


def test_reversed_score_gives_zero_and_v_alone() -> None:
    train = lw.simulate(np.random.default_rng(5), (4, 6, 3, 2), 0.9)
    for cs in train.values():
        for c in cs:
            c.score = -c.score
    w = lw.learn(train, 1, 1)
    assert w.w == 0 and "mean(S F1)" in w.note and w.s_scale is None
    c = train["t0"][0]
    assert list(lw.fuse(c, w, "learned", 1, 1)) == list(c.curves[:, 0])
    want = 0.5 * c.score / np.std(c.score, ddof=1) + 0.5 * c.curves[:, 0] / np.std(
        c.curves[:, 0], ddof=1)
    for m in ("fixed 0.5", lw.SIDE):
        assert np.allclose(lw.fuse(c, w, m, 1, 1), want), "no scale in step 4, so step 2"


def test_early_result_against_the_outcome_gives_zero() -> None:
    train = lw.simulate(np.random.default_rng(7), (3, 5, 3, 1), 0.5)
    for cs in train.values():
        for c in cs:
            c.curves = -c.final.mean(0)[:, None]
    w = lw.learn(train, 1, 1)
    assert w.w == 0 and "mean(V F1)" in w.note and w.v_scale is None


def test_score_equal_to_early_result_is_reported() -> None:
    train = lw.simulate(np.random.default_rng(6), (3, 5, 3, 1), 0.5)
    for cs in train.values():
        for c in cs:
            c.score = c.curves[:, 0].copy()
    w = lw.learn(train, 1, 1)
    assert w.w == 0 and w.note == lw.NOT_POSITIVE, w


def test_no_spread_in_the_first_round() -> None:
    rng = np.random.default_rng(8)
    train = {f"t{i}": made_up(rng, 7, 3) for i in range(4)}
    without = {t: list(cs) for t, cs in train.items()}
    flat = made_up(rng, 7, 3, 1)[0]
    flat.curves[:, 0] = 0.1
    without["t0"] = train["t0"][:1]
    train["t0"] = [train["t0"][0], flat]
    w, w0 = lw.learn(train, 1, 2), lw.learn(without, 1, 2)
    assert (w.left_out, w0.left_out) == (1, 0) and w.w == w0.w and w.v_spread == w0.v_spread
    got = lw.fuse(flat, w, lw.SIDE, 1, 2)
    want = 0.5 * flat.score / np.std(flat.score, ddof=1) + 0.5 * flat.curves[:, 1] / w.v_spread
    assert np.allclose(got, want)


def test_one_order_is_enough_without_a_tie_on_a_cut() -> None:
    rng = random.Random(9)
    seen = set()
    for i in range(300):
        cands = [f"m{j}" for j in range(rng.randint(2, 9))]
        curves = {c: [rng.randint(0, 9) / 10 for _ in range(20)] for c in cands}
        d = rc.Decision("quicktune", "t", f"t/{i}", {c: rng.random() for c in cands},
                        {c: rng.random() for c in cands}, curves,
                        {c: [float(e) for e in range(1, 21)] for c in cands}, 0.0, None)
        orders = pih.random_orders([d], 60)[d.key]
        for eta in (2, 3):
            rungs = rc.geometric(1, eta, len(cands), 20)
            got, want = lw.replay(d, rungs, eta, orders), pse.halving(d, rungs, eta, orders)
            assert abs(got[0] - want[0]) < 1e-12 and abs(got[1] - want[2]) < 1e-9
            matters = lw.order_matters(d, rungs, eta)
            seen.add(matters)
            if not matters:
                assert len({pih.halving(d, rungs, eta, o) for o in orders}) == 1
    assert seen == {True, False}


def small_problem(quality: float, seed: int = 10) -> lw.Problem:
    rng = np.random.default_rng(seed)
    ds, cases = [], {}
    for t, cs in lw.simulate(rng, (6, 8, 5, 3), quality).items():
        for s, c in enumerate(cs):
            n = [f"m{j}" for j in range(8)]
            c.curves = c.curves + 0.3 * rng.normal(size=(8, 20))
            out = dict(zip(n, c.final.mean(0).tolist(), strict=True))
            ds.append(rc.Decision("studentbert", t, f"{t}/{s}", out,
                                  dict(zip(n, c.score.tolist(), strict=True)),
                                  dict(zip(n, c.curves.tolist(), strict=True)),
                                  {m: [100.0 * e for e in range(1, 21)] for m in n}, 30.0, None))
            cases[f"{t}/{s}"] = c
    return lw.Problem("studentbert", ds, cases, pih.random_orders(ds, 20))


def test_left_out_task_never_counts() -> None:
    p, q = small_problem(0.7), small_problem(0.7)
    for d in q.ds:
        if d.cluster == "t2":
            c = q.cases[d.key]
            c.final = c.final[:, ::-1].copy()
            d.outcome = dict(zip(d.cands, c.final.mean(0).tolist(), strict=True))
    a, la = lw.evaluate(p, (*lw.METHODS, lw.SIDE))
    b, lb = lw.evaluate(q, (*lw.METHODS, lw.SIDE))
    assert la.weight("t2", 1, 4) == lb.weight("t2", 1, 4)
    assert la.weight("t1", 1, 4) != lb.weight("t1", 1, 4)
    for x, res in a.items():
        for m, v in res.items():
            for k in ("t2/0", "t2/1", "t2/2"):
                assert all(v[k][f] == b[x][m][k][f] for f in ("seconds", "factor", "schedule"))


def test_budget_cost_and_schedule() -> None:
    p = small_problem(0.7)
    out, lr = lw.evaluate(p)
    assert set(out) == set(lw.BUDGETS), "the cheapest schedule takes 14 of 160 epochs"
    for b, res in out.items():
        for m, v in res.items():
            assert set(v) == {d.key for d in p.ds}
            for d in p.ds:
                x = v[d.key]
                cfg = (x["factor"], x["schedule"])
                assert lw.run_one(p, lr, d, m, d.cluster, cfg) == (x["regret"], x["seconds"])
                raw = x["seconds"] - (0.0 if m == "V alone" else 30.0)
                assert raw % 100 == 0 and abs(x["share"] - x["seconds"] / 16000) < 1e-12
                assert x["share"] <= b + 1e-12, "here every decision costs the same"


def test_budget_without_a_schedule_is_not_shown() -> None:
    p = small_problem(0.7)
    for d in p.ds:
        d.static_s = 300.0
    assert set(lw.evaluate(p)[0]) == set(lw.BUDGETS[1:]), "scoring takes the share above 10%"


def test_useless_score_equals_v_alone_but_pays() -> None:
    p = small_problem(0.7)
    for d in p.ds:
        p.cases[d.key].score = -p.cases[d.key].final.mean(0)
    lr = lw.Learner(p)
    for d in p.ds:
        r, s = lw.run_one(p, lr, d, "learned", d.cluster, (2, "start 1"))
        assert (r, s - 30.0) == lw.run_one(p, lr, d, "V alone", d.cluster, (2, "start 1"))


def make_nlp(d: Path, rng: random.Random) -> dict[str, list[str]]:
    a: dict = {"heads": [], "scores": [], "old": [], "new": []}
    for g, seeds in enumerate(((42, 1, 2), (3, 4, 5), (6, 7, 8))):
        heads, scores = [], []
        for t, p, s in itertools.product(NLP_TASKS, ("cls", "mean"), seeds):
            hs = {m: rng.random() for m in NLP_MODELS}
            tuned = {m: 100 * rng.random() for m in NLP_MODELS}
            pick = max(hs, key=hs.get)
            heads += [{"task": t, "pooling": p, "seed": s, "pick": pick, "alternative": m,
                       "tuned_pick": repr(tuned[pick]), "tuned_alt": repr(tuned[m]),
                       "hscore_pick": repr(hs[pick]), "hscore_alt": repr(hs[m])}
                      for m in NLP_MODELS if m != pick]
            for m in NLP_MODELS:
                scores += [{"task": t, "pooling": p, "seed": s, "model": m, "estimator": e,
                            "score": x, "extract_s": 2.0, "scoring_s": c} for e, x, c in
                           (("hscore", hs[m], 0.1), ("logme", rng.random(), 0.4))]
                accs = [rng.randint(300, 900) / 1000 for _ in range(10)]
                rec = {"model": m, "task": t, "pooling": p, "seed": s, "n_train": 10, "n_val": 277,
                       "train_idx_md5": "a", "val_idx_md5": "b", "lr": 5e-5, "batch_size": 32,
                       "max_length": 256, "gpu": "x"}
                for root, n in ((f"old{g}", 3), (f"new{g}", 10)):
                    f = d / root / t / f"{m.replace('/', '__')}_{p}_s{s}.json"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps({**rec, "epochs": [
                        {"epoch": i + 1, "val_acc": x, "epoch_s": 30.0}
                        for i, x in enumerate(accs[:n])]}))
        fx.write_tsv(d / f"heads{g}.tsv", heads)
        fx.write_jsonl(d / f"nscores{g}.jsonl", scores)
        for k, v in (("heads", f"heads{g}.tsv"), ("scores", f"nscores{g}.jsonl"),
                     ("old", f"old{g}"), ("new", f"new{g}")):
            a[k].append(str(d / v))
    return a


def make_all(d: Path) -> tuple[argparse.Namespace, fx.Memory]:
    rng = random.Random(12)
    fx.make_kt(d, random.Random(1))
    pairs = lw.tsv_rows(d / "pairs.tsv")
    lm = {(r["target"], r["est_seed"], c): repr(rng.random()) for r in pairs
          for c in fx.SB_CANDS}
    fx.write_tsv(d / "pairs.tsv", [{**r, **{f"logme_{x}": lm[(r["target"], r["est_seed"],
                                                             r[f"cand_{x}"])] for x in "ab"}}
                                   for r in pairs])
    fx.write_jsonl(d / "layers.jsonl", [
        {"estimator": e, "target": t, "seed": s, "candidate": c, "score": 0.0,
         "feature_extraction_time": 4.0, "scoring_time": 2.0}
        for t in fx.SB_TARGETS for s in (42, 1, 2) for c in fx.SB_CANDS
        for e in (lw.SB_LOGME, lw.SB_LOGME + "_skillrand")])
    n = make_nlp(d, rng)
    root, qt = fx.load_qt(d)
    qs = [json.loads(x) for x in (d / "qs.jsonl").read_text().splitlines()]
    plain = [{"task": c, "model": m, "seed": s, "estimator": "logme", "seconds": 0.2,
              "score": None if c in ("q03", "q04") and m == "m1" and s == 2 else rng.random()}
             for c in fx.CODES for m in fx.MODELS for s in pse.EST_SEEDS]
    fx.write_jsonl(d / "qs.jsonl", qs + plain)
    fx.write_jsonl(d / "pca.jsonl", [{**r, "estimator": "logme_pca128", "score": rng.random()}
                                     for r in plain])
    sb = rc.studentbert(d / "curves.tsv", d / "pairs.tsv", [d / "t2.jsonl"])
    old = rc.nlp(*([Path(x) for x in n[k]] for k in ("heads", "old", "scores")))
    nl, _ = lw.nbe.extend(old, [Path(x) for x in n["new"]], [Path(x) for x in n["old"]], 10)
    u = []
    for ds in (sb, nl):
        orders = pih.random_orders(ds, 20)
        for eta in (2, 3):
            for lab, _ in pih.schedules(ds[0].bench, len(ds[0].cands), eta):
                res = [pih.run_variant(x, "U", lab, eta, orders[x.key]) for x in ds]
                u.append({"benchmark": ds[0].bench, "variant": "U", "factor": eta, "rungs": lab,
                          "regret": repr(float(sum(r for r, _, _ in res) / len(ds))),
                          "compute_gpu_h": repr(st.mean(s for _, s, _ in res) / 3600)})
    fx.write_tsv(d / "halving.tsv", u)
    left = qt.eligible(pse.MIN_RUNS)
    rows = []
    for b, v, ds in (("studentbert", "main", pse.held_out(sb, d / "early.tsv")),
                     ("quicktune", "mean in place of median", qt.decisions(
                         left, "shrunk", qt.corrected(left, 0, agg=st.fmean)))):
        rows += [{"benchmark": b, "variant": v, **r}
                 for r in pse.evaluate(b, {"shrunk": ds}, False, 20)]
    fx.write_tsv(d / "split.tsv", rows)
    a = lw.parser().parse_args([
        "--out", str(d / "o"), "--trajectories", str(d / "curves.tsv"), "--pairs",
        str(d / "pairs.tsv"), "--early", str(d / "early.tsv"), "--recorded-split",
        str(d / "split.tsv"), "--recorded-halving", str(d / "halving.tsv"), "--quicktune",
        "memory", "--qt-scores", str(d / "qs.jsonl"), "--qt-extract-log", str(d / "ext.jsonl"),
        "--qt-logme", str(d / "pca.jsonl"), "--task2", str(d / "t2.jsonl"), "--sb-logme",
        str(d / "layers.jsonl"), "--nlp-heads", *n["heads"], "--nlp-early", *n["old"],
        "--nlp-early-new", *n["new"], "--nlp-scores", *n["scores"], "--orders", "20",
        "--repeats", "20"])
    a.quicktune = root
    return a, root


def check_rows(a: argparse.Namespace, rows: list[dict]) -> None:
    sb = rc.studentbert(a.trajectories, a.pairs, a.task2)
    held = {d.key: d for d in pse.held_out(sb, a.early)}
    n = {"studentbert": 21, "quicktune": 87}
    for r in rows:
        assert float(r["regret"]) >= 0 and 0 < float(r["share"]) < 1
        if r["benchmark"] == "studentbert":
            d = held[r["decision"]]
            full = d.ft_cost({c: 20 for c in d.cands})
            assert abs(float(r["share"]) - float(r["seconds"]) / full) < 1e-12
            raw = float(r["seconds"]) - {"V alone": 0.0}.get(
                r["method"], 48.0)
            assert raw % 60 == 0, r
    size = {}
    for r in rows:
        k = (r["benchmark"], r["score"], r["budget"], r["method"])
        size[k] = size.get(k, 0) + 1
    for (b, s, _, _), c in size.items():
        want = (54 if "without" in s else 90) if b == "nlp" else n[b]
        assert c == (78 if s.startswith("plain LogME") else want), (b, s, c)
    assert len({(b, s) for b, s, _, _ in size}) == 10


def test_whole_run() -> None:
    boot, splits = rc.BOOT, pse.SPLITS
    rc.BOOT, pse.SPLITS = 50, (1, 2)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            a, _ = make_all(d)
            assert "md5" in fx.aborts(lw.run, a), "the pins hold without --no-pin"
            a.no_pin = True
            with contextlib.redirect_stdout(io.StringIO()):
                lw.run(a)
            text = (d / "o_report.md").read_text()
            assert "nan" not in text and "### 2 more random splits" in text
            check_rows(a, list(csv.DictReader((d / "o.tsv").read_text().splitlines(),
                                              delimiter="\t")))
            assert "exists" in fx.aborts(lw.run, a)
            a.out = d / "o2"
            pins, lw.PINS, a.no_pin = lw.PINS, {}, False
            try:
                assert "10-epoch NLP runs have manifest" in fx.aborts(lw.run, a)
            finally:
                lw.PINS, a.no_pin = pins, True
            good = (d / "halving.tsv").read_text()
            bad = lw.tsv_rows(d / "halving.tsv")
            bad[-1]["regret"] = repr(float(bad[-1]["regret"]) + 1e-6)
            fx.write_tsv(d / "halving.tsv", bad)
            assert "12.34 U nlp" in fx.aborts(lw.run, a)
            (d / "halving.tsv").write_text(good)
            bad = lw.tsv_rows(d / "split.tsv")
            for r in bad:
                r["compute_gpu_h"] = repr(float(r["compute_gpu_h"]) + 1e-6)
            fx.write_tsv(d / "split.tsv", bad)
            assert "corrected 12.27" in fx.aborts(lw.run, a)
    finally:
        rc.BOOT, pse.SPLITS = boot, splits


def test_flat_first_rounds_are_counted() -> None:
    p = small_problem(0.7)
    for k in ("t0/0", "t1/2"):
        p.cases[k].curves[:, 0] = 0.1
    rows = [x for x in lw.weight_table(p, lw.Learner(p)) if x.startswith("| 1 | 1 |")]
    assert len(rows) == 1 and rows[0].endswith("| 2/18 |"), rows


def test_missing_score_stops() -> None:
    d = small_problem(0.5).ds[0]
    sc = {c: 1.0 * i for i, c in enumerate(d.cands)}
    assert "missing" in fx.aborts(lw.decision, d, d.outcome, {**sc, "m0": math.nan}, 1.0)
    del sc["m0"]
    assert "missing" in fx.aborts(lw.decision, d, d.outcome, sc, 1.0)


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (Exception, SystemExit) as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
