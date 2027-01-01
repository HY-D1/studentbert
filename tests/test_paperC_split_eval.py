from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import random
import statistics as st
import sys
import tempfile
from pathlib import Path

from analysis import paperC_split_eval as pse
from analysis import regret_compute as rc

SB_TARGETS, SB_CANDS = [f"k{i}" for i in range(7)], [f"c{i}" for i in range(8)]
CODES, MODELS = [f"q{i:02d}" for i in range(30)], ["m0", "m1", "m2", "m3"]


class Memory:
    def __init__(self, files: dict[str, str], name: str = "") -> None:
        self.files, self.name = files, name

    def __truediv__(self, name: str) -> Memory:
        return Memory(self.files, name)

    def open(self) -> io.StringIO:
        return io.StringIO(self.files[self.name])

    def read_bytes(self) -> bytes:
        return self.files[self.name].encode()


def write_tsv(p: Path, rows: list[dict]) -> None:
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_kt(d: Path, rng: random.Random) -> None:
    curves, early, pairs, t2 = [], [], [], []
    for t in SB_TARGETS:
        test = {c: {s: rng.random() for s in pse.GOLD_SEEDS} for c in SB_CANDS}
        gold = {c: st.mean(test[c].values()) for c in SB_CANDS}
        for c in SB_CANDS:
            early += [{"target": t, "candidate": c, "finetune_seed": s, "epoch": e,
                       "test_auc_reference": repr(test[c][s])}
                      for s in pse.GOLD_SEEDS for e in (1, 2)]
        for s in ("42", "1", "2"):
            hs = {c: rng.random() for c in SB_CANDS}
            pick = max(hs, key=hs.get)
            pairs += [{"target": t, "est_seed": s, "frozen_rank_a": "1", "cand_a": pick,
                       "cand_b": c, "gold_a": repr(gold[pick]), "gold_b": repr(gold[c]),
                       "hscore_a": repr(hs[pick]), "hscore_b": repr(hs[c])}
                      for c in SB_CANDS if c != pick]
            for c in SB_CANDS:
                curves += [{"benchmark": "studentbert", "target": t, "seed": s, "candidate": c,
                            "epoch": e, "score": repr(round(rng.random(), 2)),
                            "cumulative_s": repr(60.0 * e)} for e in range(1, 21)]
                t2.append({"target": t, "seed": int(s), "estimator": "hscore_kt_causal",
                           "feature_extraction_time": 5.0, "scoring_time": 1.0})
    write_tsv(d / "curves.tsv", curves)
    write_tsv(d / "pairs.tsv", pairs)
    write_tsv(d / "early.tsv", early)
    write_jsonl(d / "t2.jsonl", t2)


def make_qt(d: Path, rng: random.Random) -> Memory:
    top1, tr, ev, scores, ext = {}, {}, {}, [], []
    table = [",".join(["id", *(f"cat__model_{x}" for x in MODELS)])]
    rid = 0
    for i, code in enumerate(CODES):
        task = f"set/{code}"
        top1[task], tr[task], ev[task] = {}, {}, {}
        for j, m in enumerate(MODELS):
            n = 3 if (i == 0 and j < 3) or (i == 1 and j == 0) else 4 + (i + j) % 4
            for k in range(n + (i == 2)):
                r = f"r{rid}"
                rid += 1
                n_ep = 20 if i == 2 and k == n else 50
                top1[task][r] = [round(100 * rng.random(), 1) for _ in range(n_ep)]
                tr[task][r] = [rng.random() for _ in range(n_ep)]
                ev[task][r] = [rng.random() for _ in range(n_ep)]
                table.append(",".join([r, *(str(float(x == m)) for x in MODELS)]))
            ext.append({"task": code, "model": m, "seconds": 3.0})
            for s in pse.EST_SEEDS:
                scores += [{"task": code, "model": m, "seed": s, "estimator": "hscore",
                            "score": rng.random(), "seconds": 0.5, "info": {"rank": 3}},
                           {"task": code, "model": m, "seed": s, "estimator": "hscore_shrunk",
                            "score": rng.random(), "seconds": 0.7,
                            "info": {"shrinkage": rng.random()}}]
    write_jsonl(d / "qs.jsonl", scores)
    write_jsonl(d / "ext.jsonl", ext)
    return Memory({"eval_top1.json": json.dumps(top1), "train_time.json": json.dumps(tr),
                   "eval_time.json": json.dumps(ev),
                   "unnormalized_args_table.csv": "\n".join(table) + "\n"})


def load_qt(d: Path) -> tuple[Memory, pse.QuickTune]:
    root = make_qt(d, random.Random(11))
    return root, pse.QuickTune(root, d / "qs.jsonl", d / "ext.jsonl")


def aborts(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def test_held_out_leaves_the_decision_seed_out() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        make_kt(d, random.Random(1))
        ds = rc.studentbert(d / "curves.tsv", d / "pairs.tsv", [d / "t2.jsonl"])
        recorded = [dict(x.outcome) for x in ds]
        rows = list(csv.DictReader((d / "early.tsv").read_text().splitlines(), delimiter="\t"))
        for x in pse.held_out(ds, d / "early.tsv"):
            t, s = x.key.split("/")
            for c in x.cands:
                v = {r["finetune_seed"]: float(r["test_auc_reference"]) for r in rows
                     if r["target"] == t and r["candidate"] == c}
                want = st.mean(v[q] for q in v if q != s)
                assert len(v) == 6 and abs(x.outcome[c] - want) < 1e-15
            assert x.best == max(x.outcome.values())
        assert [dict(x.outcome) for x in ds] == recorded, "the recorded decisions are not changed"
        ds[0].outcome[ds[0].cands[0]] += 1e-9
        assert "recorded gold" in aborts(pse.held_out, ds, d / "early.tsv")


def test_loader_reproduces_regret_compute_and_drops_short_models() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        root, qt = load_qt(d)
        before, after = qt.eligible(3), qt.eligible(4)
        built = qt.recorded(before)
        old = rc.quicktune(root, d / "qs.jsonl", d / "ext.jsonl")
        for s, ds in zip(("shrunk", "plain"), old, strict=True):
            assert pse.same(qt.decisions(before, s, built, on_axis=False), ds)
        assert not pse.same(qt.decisions(before, "plain", built, on_axis=False), old[0])
        assert len(before) == 30 and "q00" not in after, "one model left, so the task goes"
        assert after["q01"] == ["m1", "m2", "m3"] and after["q02"] == MODELS


def test_split_cost_and_outcome() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        _, qt = load_qt(Path(tmp))
        after = qt.eligible(4)
        built = qt.corrected(after, 0)
        moved = 0
        for c, ms in after.items():
            for m in ms:
                sel, ref = qt.split(c, m, 0, False)
                assert len(sel) == 2 and len(ref) >= 2 and not set(sel) & set(ref)
                assert set(sel) | set(ref) == set(qt.runs[(c, m)])
                assert (sel, ref) == qt.split(c, m, 0, False), "same split every time"
                moved += set(sel) != set(qt.split(c, m, 1, False)[0])
                curve, cost, out = built[(c, m)]
                assert out == st.median(qt.top1[t][r][49] for t, r in ref)
                assert curve[4] == st.median(qt.top1[t][r][4] for t, r in sel)
                want = sum(qt.secs[x][e] for x in sel for e in range(5))
                assert abs(cost[4] - want) < 1e-9, "both selection runs are charged"
                assert len(qt.split(c, m, 0, True)[0]) == len(qt.runs[(c, m)]) // 2
        assert moved, "another split number draws other runs"
        one, two = (qt.decisions(after, "shrunk", built, q)[0].static_s for q in (1.0, 2.0))
        assert two == 2 * one and abs(one - 3.7 * 3) < 1e-9


def test_regularized_score() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        _, qt = load_qt(d)
        for r in map(json.loads, (d / "qs.jsonl").read_text().splitlines()):
            if r["estimator"] == "hscore_shrunk":
                got = qt.score[("regularized", r["task"], r["seed"])][r["model"]]
                assert got == ((1.0 - r["info"]["shrinkage"]) * r["score"], 3.7)


def test_ties_do_not_use_the_score() -> None:
    curves = {"a": [0.5, 0.5], "b": [0.5, 0.5], "c": [0.1, 0.1]}
    costs = {c: [10.0, 20.0] for c in curves}
    res = []
    for hs in ({"a": 2.0, "b": 1.0, "c": 0.0}, {"a": 1.0, "b": 2.0, "c": 0.0}):
        d = rc.Decision("quicktune", "t", "t/1", {"a": 1.0, "b": 0.0, "c": 0.0}, hs, curves,
                        costs, 5.0, lambda d, a, b, k: 0.0)
        orders = pse.pih.random_orders([d], 400)[d.key]
        res.append((pse.early(d, 1), pse.full(d), pse.halving(d, [1, 2], 2, orders)))
    assert res[0] == res[1], "the score's order changes nothing"
    assert res[0][0] == (0.5, 0.5, 30.0) and res[0][1] == (0.5, 0.5, 60.0)
    reg, zero, sec = res[0][2]
    assert abs(reg - 0.5) < 0.1 and abs(zero - 0.5) < 0.1 and sec == 50.0


def test_ratio_changes_only_scored_methods() -> None:
    rows = [{"method": m, "compute_gpu_h": h} for m, h in
            (("static H-score", 0.2), ("static plain H-score", 0.1), ("override rule", 1.2),
             ("early leader", 1.0))]
    for ratio, want in ((4.0, (0.8, 0.4, 1.8, 1.0)), (0.0, (0.0, 0.0, 1.0, 1.0))):
        got = [r["compute_gpu_h"] for r in pse.at_ratio(rows, 0.2, ratio)]
        assert all(abs(a - b) < 1e-12 for a, b in zip(got, want, strict=True))


def test_whole_run() -> None:
    boot, splits = rc.BOOT, pse.SPLITS
    rc.BOOT, pse.SPLITS = 50, (1, 2)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            make_kt(d, random.Random(1))
            root, _ = load_qt(d)
            sb = rc.studentbert(d / "curves.tsv", d / "pairs.tsv", [d / "t2.jsonl"])
            qt = rc.quicktune(root, d / "qs.jsonl", d / "ext.jsonl")
            rec = rc.evaluate("studentbert", sb) + rc.evaluate("quicktune", *qt)
            write_tsv(d / "rec.tsv", rec)
            a = pse.parser().parse_args([
                "--out", str(d / "o"), "--trajectories", str(d / "curves.tsv"), "--pairs",
                str(d / "pairs.tsv"), "--task2", str(d / "t2.jsonl"), "--early",
                str(d / "early.tsv"), "--recorded", str(d / "rec.tsv"), "--quicktune", "memory",
                "--qt-scores", str(d / "qs.jsonl"), "--qt-extract-log", str(d / "ext.jsonl"),
                "--orders", "20"])
            a.quicktune = root
            assert "md5" in aborts(pse.run, a), "the pins hold without --no-pin"
            a.no_pin = True
            with contextlib.redirect_stdout(io.StringIO()):
                pse.run(a)
            text = (d / "o_report.md").read_text()
            assert "120 in 12.27, 115 kept (at least 4" in text and "1 dropped (q00)" in text
            rows = list(csv.DictReader((d / "o.tsv").read_text().splitlines(), delimiter="\t"))
            assert len({(r["benchmark"], r["variant"]) for r in rows}) == 4
            for r in rows:
                n = {"studentbert": 21, "quicktune": 87 if pse.scored(r["method"]) else 29}
                assert int(r["decisions"]) == n[r["benchmark"]], r
                assert math.isnan(float(r["regret"])) or float(r["regret"]) >= 0
            new = pse.QuickTune(root, d / "qs.jsonl", d / "ext.jsonl")
            left = new.eligible(4)
            want = {"studentbert": pse.held_out(sb, d / "early.tsv"),
                    "quicktune": new.decisions(left, "shrunk", new.corrected(left, 0))}
            for r in rows:
                if (r["method"], r["variant"]) == ("static H-score", "main"):
                    ds = want.pop(r["benchmark"])
                    got = float(r["regret"]), float(r["compute_gpu_h"])
                    assert got == (st.mean(x.regret(x.pick) for x in ds),
                                   st.mean(x.static_s for x in ds) / 3600)
            assert not want
            assert "exists" in aborts(pse.run, a)
            rec[1]["regret"] += 1e-6
            write_tsv(d / "rec.tsv", rec)
            a.out = d / "o2"
            assert "recorded" in aborts(pse.run, a)
    finally:
        rc.BOOT, pse.SPLITS = boot, splits


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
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
