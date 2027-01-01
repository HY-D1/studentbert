from __future__ import annotations

import argparse
import collections
import copy
import csv
import functools
import hashlib
import json
import math
import statistics as st
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_CODE = {_HERE / "paperC_split_eval.py": "46d5f8e472b6b21dd22d31235100d748",
         _HERE / "prior_informed_halving.py": "9e8f31704210e0ef6bf2e8fe6c171200",
         _HERE / "nlp_budget_extension.py": "39d08a0959e4f99f5c01510912b2b840"}
for _p, _m in _CODE.items():
    if hashlib.md5(_p.read_bytes()).hexdigest() != _m:
        sys.exit(f"ABORT: {_p} md5 differs from {_m}")

from analysis import nlp_budget_extension as nbe  # noqa: E402
from analysis import paperC_split_eval as pse  # noqa: E402
from analysis import prior_informed_halving as pih  # noqa: E402
from analysis import regret_compute as rc  # noqa: E402
from analysis import selective_trust as stl  # noqa: E402

PINS = {**stl.PINS, **pse.PINS,
        "paperC_split_eval.tsv": "78b4227f395fb46f5e1f28f9c836d798",
        "prior_informed_halving_r3.tsv": "5a9ce3dccc911e96524e3c2cc692d9c9",
        "tg1_layerdiag7_kt_algebra2005.jsonl": "ecbbf30f57b56f161db30f9c821d8a8f",
        "tg1_layerdiag7_kt_algebra2006.jsonl": "d8cfac6ef74cdf7d0490dff70d263e94",
        "tg1_layerdiag7_kt_assist2009.jsonl": "0a61fd7bc75c508e7dceb64ba404457c",
        "tg1_layerdiag7_kt_assist2017.jsonl": "3c9c8916de6c7d903b4d4cec7cb5b668",
        "tg1_layerdiag7_kt_bridge2006.jsonl": "8cc27fea6b99bced665e313fc9515a16",
        "tg1_layerdiag7_kt_ednet.jsonl": "20320c12174d9dc7e90f707665518caf",
        "tg1_layerdiag7_kt_junyi.jsonl": "29bb71a86174307385c52fbf50bbcefd"}
MANIFEST = "b9301dfc082b1e045459546c26521f56"
SHAPES = {"studentbert": (6, 8, 5, 3), "nlp": (4, 7, 8, 9), "quicktune": (29, 20, None, 3)}
REPEATS, ORDERS, SPLIT_ORDERS = 200, 1000, 100
BUDGETS = (0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
METHODS = ("learned", "V alone", "fixed 0.5")
SIDE = "fixed 0.5, step 2 scale"
SHARED_ROWS = ("rte", "airline")
MIN_PLAIN = 4
SB_LOGME = "logme_kt_causal_L6"
NEGATIVE, NOT_POSITIVE = "no scale in step 4", "A + E - 2C is not positive"


@dataclass
class Case:
    score: np.ndarray
    curves: np.ndarray
    final: np.ndarray | list[np.ndarray]


@dataclass
class Weight:
    w: float
    s_scale: float | None
    v_scale: float | None
    v_spread: float
    a: float = math.nan
    e: float = math.nan
    c: float = math.nan
    left_out: int = 0
    note: str = ""


@dataclass
class Problem:
    bench: str
    ds: list[rc.Decision]
    cases: dict[str, Case]
    orders: dict[str, list[list[str]]]
    alone: dict = field(default_factory=dict)


def width(x: np.ndarray) -> float:
    return 0.0 if np.ptp(x) == 0 else float(np.std(x, ddof=1))


def spread(x: np.ndarray, what: str) -> float:
    sd = width(x)
    if not np.isfinite(sd) or sd <= 0:
        sys.exit(f"ABORT: {what} has no spread across models")
    return sd


def diffs(x: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(x.shape[-1], 1)
    return x[..., i] - x[..., j]


def means(f: np.ndarray | list[np.ndarray]) -> np.ndarray:
    return f.mean(0) if isinstance(f, np.ndarray) else np.array([r.mean() for r in f])


def unlike(a: np.ndarray) -> np.ndarray:
    n = len(a)
    if n < 2:
        sys.exit("ABORT: fewer than two reference runs")
    return (a.sum(0) ** 2 - (a * a).sum(0)) / (n * (n - 1))


def final_product(f: np.ndarray | list[np.ndarray]) -> float:
    if isinstance(f, np.ndarray):
        return float(unlike(diffs(f)).mean())
    own, m = np.array([unlike(r) for r in f]), means(f)
    i, j = np.triu_indices(len(own), 1)
    return float((own[i] + own[j] - 2 * m[i] * m[j]).mean())


def moments(c: Case, start: int, epoch: int) -> np.ndarray | None:
    first = width(c.curves[:, start - 1])
    if first == 0:
        return None
    m = means(c.final)
    sd = spread(m, "the average final result")
    s, v = diffs(c.score / spread(c.score, "the score")), diffs(c.curves[:, epoch - 1] / first)
    f = diffs(m / sd)
    return np.array([x.mean() for x in (s * s, s * v, v * v, s * f, v * f)]
                    + [final_product(c.final) / sd ** 2, first])


def learn(train: dict[str, list[Case]], start: int, epoch: int) -> Weight:
    return solve({t: [moments(c, start, epoch) for c in cs] for t, cs in train.items()})


def solve(parts: dict[str, list[np.ndarray | None]]) -> Weight:
    kept = {t: [p for p in ps if p is not None] for t, ps in parts.items()}
    out = sum(map(len, parts.values())) - sum(map(len, kept.values()))
    tasks = [np.mean(ps, axis=0) for ps in kept.values() if ps]
    if not tasks:
        sys.exit("ABORT: V has no spread in the first round of any training decision")
    ss, sv, vv, sf, vf, ff, first = (float(x) for x in np.mean(tasks, axis=0))
    if min(sf, vf, ff) <= 0:
        names = {"S F1": sf, "V F1": vf, "F1 F2": ff}
        return Weight(0.0, None, None, first, left_out=out, note=NEGATIVE + ": " + ", ".join(
            f"mean({k})" for k, x in names.items() if x <= 0))
    s, v = sf / ff, vf / ff
    a = ss / s ** 2 - 2 * sf / s + ff
    e = vv / v ** 2 - 2 * vf / v + ff
    c = sv / (s * v) - sf / s - vf / v + ff
    den = a + e - 2 * c
    if den <= 1e-12 * (a + e):
        return Weight(0.0, s, v, first, a, e, c, out, NOT_POSITIVE)
    return Weight(min(1.0, max(0.0, (e - c) / den)), s, v, first, a, e, c, out)


def fuse(c: Case, w: Weight, method: str, start: int, epoch: int) -> np.ndarray:
    raw = c.curves[:, epoch - 1]
    if method == "learned" and w.w == 0:
        return raw
    s = c.score / spread(c.score, "the score")
    v = raw / (width(c.curves[:, start - 1]) or w.v_spread)
    if method == "learned":
        return w.w * s / w.s_scale + (1 - w.w) * v / w.v_scale
    if method == SIDE or w.s_scale is None:
        return 0.5 * s + 0.5 * v
    return 0.5 * s / w.s_scale + 0.5 * v / w.v_scale


def order_matters(d: rc.Decision, rungs: list[int], eta: int) -> bool:
    alive = list(d.cands)
    for e in rungs:
        if len(alive) == 1:
            return False
        ranked = sorted(alive, key=lambda c: -d.val(c, e))
        k = math.ceil(len(alive) / eta)
        if k < len(alive) and d.val(ranked[k - 1], e) == d.val(ranked[k], e):
            return True
        alive = ranked[:k]
    return len(alive) > 1 and d.val(alive[0], rungs[-1]) == d.val(alive[1], rungs[-1])


def replay(d: rc.Decision, rungs: list[int], eta: int,
           orders: list[list[str]]) -> tuple[float, float]:
    rungs = [min(e, d.epochs) for e in rungs]
    if not order_matters(d, rungs, eta):
        c, s = pih.halving(d, rungs, eta, orders[0])
        return d.regret(c), s
    r, _, s = pse.halving(d, rungs, eta, orders)
    return r, s


def configs(p: Problem) -> list[tuple[int, str]]:
    return [(eta, lab) for eta in (2, 3)
            for lab, _ in pih.schedules(p.bench, len(p.ds[0].cands), eta)]


def rungs_of(p: Problem, d: rc.Decision, cfg: tuple[int, str]) -> list[int]:
    return dict(pih.schedules(p.bench, len(d.cands), cfg[0]))[cfg[1]]


def full_cost(d: rc.Decision) -> float:
    return d.ft_cost({c: d.epochs for c in d.cands})


class Learner:
    def __init__(self, p: Problem) -> None:
        self.p = p
        self.by: dict[str, list[str]] = collections.defaultdict(list)
        for d in p.ds:
            self.by[d.cluster].append(d.key)
        self.moments = functools.cache(lambda k, s, e: moments(p.cases[k], s, e))
        self.weight = functools.cache(self._weight)

    def _weight(self, left: str, start: int, epoch: int) -> Weight:
        return solve({t: [self.moments(k, start, epoch) for k in ks]
                      for t, ks in self.by.items() if t != left})


def run_one(p: Problem, lr: Learner, d: rc.Decision, method: str, left: str,
            cfg: tuple[int, str]) -> tuple[float, float]:
    rungs = rungs_of(p, d, cfg)
    if method == "V alone":
        key = (d.cluster if p.bench == "quicktune" else d.key, cfg)
        if key not in p.alone:
            p.alone[key] = replay(d, rungs, cfg[0], p.orders[d.key])
        return p.alone[key]
    nd = copy.copy(d)
    nd.curves = {c: [math.nan] * d.epochs for c in d.cands}
    zero = True
    for e in sorted({min(x, d.epochs) for x in rungs}):
        w = lr.weight(left, rungs[0], e)
        zero = zero and method == "learned" and w.w == 0
        for c, x in zip(d.cands, fuse(p.cases[d.key], w, method, rungs[0], e), strict=True):
            nd.curves[c][e - 1] = float(x)
    r, s = (run_one(p, lr, d, "V alone", left, cfg) if zero else
            replay(nd, rungs, cfg[0], p.orders[d.key]))
    return r, s + d.static_s


def task_mean(p: Problem, val: dict[str, float], left: str) -> float:
    by = collections.defaultdict(list)
    for d in p.ds:
        if d.cluster != left:
            by[d.cluster].append(val[d.key])
    return st.mean(st.mean(v) for v in by.values())


def evaluate(p: Problem, methods: tuple[str, ...] = METHODS) -> tuple[dict, Learner]:
    lr, cfgs = Learner(p), configs(p)
    unit = {d.key: spread(means(p.cases[d.key].final), "the average final result") for d in p.ds}
    full = {d.key: full_cost(d) for d in p.ds}
    picks = {}
    for m in methods:
        for left in lr.by:
            res = {cfg: {d.key: run_one(p, lr, d, m, left, cfg) for d in p.ds} for cfg in cfgs}
            crit = [(task_mean(p, {k: r / unit[k] for k, (r, _) in v.items()}, left),
                     task_mean(p, {k: s / full[k] for k, (_, s) in v.items()}, left), cfg)
                    for cfg, v in res.items()]
            for b in BUDGETS:
                ok = [x for x in crit if x[1] <= b]
                if not ok:
                    picks[(m, b, left)] = None
                    continue
                best = min(ok, key=lambda x: x[:2])
                picks[(m, b, left)] = {k: {"regret": res[best[2]][k][0],
                                           "seconds": res[best[2]][k][1],
                                           "share": res[best[2]][k][1] / full[k],
                                           "factor": best[2][0], "schedule": best[2][1]}
                                       for k in lr.by[left]}
    shown = [b for b in BUDGETS if all(picks[(m, b, left)] for m in METHODS for left in lr.by)]
    return {b: {m: {k: x for left in lr.by for k, x in (picks[(m, b, left)] or {}).items()}
                for m in methods} for b in shown}, lr


def summary(p: Problem, res: dict, m: str, versus: str | None = None, ci: bool = True) -> tuple:
    v = [res[m][d.key]["regret"] - (res[versus][d.key]["regret"] if versus else 0.0)
         for d in p.ds]
    return st.mean(v), *(rc.boot_ci(p.ds, v) if ci else (math.nan, math.nan))


def txt(x: tuple, nd: int) -> str:
    return f"{pse.num(x[0], nd)} [{pse.num(x[1], nd)}, {pse.num(x[2], nd)}]"


def regret_and_cost(res: dict, nd: int) -> list[str]:
    regret, seconds, share = (st.mean(r[f] for r in res.values())
                              for f in ("regret", "seconds", "share"))
    return [pse.num(regret, nd), f"{pse.num(seconds / 3600, 3)} ({pse.num(100 * share, 1)}%)"]


def table(p: Problem, out: dict, nd: int) -> list[str]:
    L = [f"{len(p.ds)} decisions, {len({d.cluster for d in p.ds})} tasks, "
         f"{min(len(d.cands) for d in p.ds)} to {max(len(d.cands) for d in p.ds)} models.", "",
         "| budget | " + " | ".join(f"{m}: regret | {m}: GPU-h (share)" for m in METHODS)
         + f" | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | {SIDE}: regret | {SIDE}"
         ": GPU-h (share) | learned - it [95% CI] |", "|---" * 12 + "|"]
    for b, res in out.items():
        cells = [x for m in METHODS for x in regret_and_cost(res[m], nd)]
        cells += [txt(summary(p, res, "learned", v), nd) for v in METHODS[1:]]
        cells += ([*regret_and_cost(res[SIDE], nd), txt(summary(p, res, "learned", SIDE), nd)]
                  if len(res[SIDE]) == len(p.ds) else ["no schedule fits", "", ""])
        L.append(f"| {b:.0%} | " + " | ".join(cells) + " |")
    gone = [f"{b:.0%}" for b in BUDGETS if b not in out]
    return [*L, "", "Budgets without a schedule that fits for all three methods and every "
            f"left-out task: {', '.join(gone) or 'none'}.", ""]


def weight_table(p: Problem, lr: Learner) -> list[str]:
    at = collections.defaultdict(set)
    for d in p.ds:
        for cfg in configs(p):
            r = rungs_of(p, d, cfg)
            at[r[0]] |= {min(x, d.epochs) for x in r}
    L = ["Weight of the score, over the left-out tasks:", "",
         "| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not "
         "positive | decisions without first-round spread |", "|---" * 8 + "|"]
    for s in sorted(at):
        flat = sum(width(c.curves[:, s - 1]) == 0 for c in (p.cases[d.key] for d in p.ds))
        for e in sorted(at[s]):
            ws = [lr.weight(t, s, e) for t in lr.by]
            why = collections.Counter(w.note for w in ws if w.note)
            L.append(f"| {s} | {e} | {pse.num(st.mean(w.w for w in ws), 3)} | "
                     f"{pse.num(min(w.w for w in ws), 3)} | {pse.num(max(w.w for w in ws), 3)} | "
                     f"{sum(w.w == 0 for w in ws)}/{len(ws)} | "
                     + "; ".join(f"{k} ({n})" for k, n in sorted(why.items()))
                     + f" | {flat}/{len(p.ds)} |")
    return [*L, ""]


def simulate(rng: np.random.Generator, shape: tuple, quality: float) -> dict[str, list[Case]]:
    tasks, models, refs, seeds = shape
    out = {}
    for t in range(tasks):
        truth = rng.normal(size=models)
        base = quality * truth + np.sqrt(1 - quality ** 2) * rng.normal(size=models)
        out[f"t{t}"] = []
        for _ in range(seeds):
            early = truth + rng.normal(size=models)
            final = (60 + 5 * (truth + 0.3 * rng.normal(size=(refs, models))) if refs else
                     [60 + 5 * (x + 0.3 * rng.normal(size=rng.integers(2, 8))) for x in truth])
            out[f"t{t}"].append(Case(7 + 30 * (base + 0.1 * rng.normal(size=models)),
                                     early[:, None], final))
    return out


def simulated_check(repeats: int) -> list[str]:
    rng = np.random.default_rng(0)
    L = ["| data shape | score | mean w | 10th to 90th percentile |", "|---|---|---|---|"]
    bad = []
    for name, shape in SHAPES.items():
        for label, q in (("useless", 0.0), ("good", 0.7)):
            w = np.array([learn(simulate(rng, shape, q), 1, 1).w for _ in range(repeats)])
            lo, hi = np.quantile(w, [0.1, 0.9])
            L.append(f"| {name} | {label} | {w.mean():.3f} | {lo:.3f} to {hi:.3f} |")
            if (q == 0 and w.mean() > 0.05) or (q > 0 and lo < 0.1):
                bad.append(f"{name} {label}")
    if bad:
        sys.exit("\n".join([*L, f"ABORT: the weight is not as expected for {bad}"]))
    return [*L, "", f"Passed ({repeats} simulated data sets per row).", ""]


def decision(d: rc.Decision, outcome: dict, score: dict, seconds: float) -> rc.Decision:
    if set(score) != set(d.cands) or not all(math.isfinite(x) for x in score.values()):
        sys.exit(f"ABORT: {d.bench} {d.key}: a score is missing or not finite")
    return rc.Decision(d.bench, d.cluster, d.key, outcome, score, d.curves, d.costs, seconds,
                       d.margin)


def same_record(d: rc.Decision, score: dict, seconds: float) -> None:
    if score[d.pick] != max(score.values()) or abs(seconds - d.static_s) > 1e-9:
        sys.exit(f"ABORT: {d.bench} {d.key}: the H-score record differs from 12.27")


def case(d: rc.Decision, score: dict, final: np.ndarray | list[np.ndarray]) -> Case:
    got = means(final)
    if any(abs(x - d.outcome[c]) > 1e-9 for c, x in zip(d.cands, got, strict=True)):
        sys.exit(f"ABORT: {d.bench} {d.key}: the reference runs do not give the outcome")
    return Case(np.array([score[c] for c in d.cands]), np.array([d.curves[c] for c in d.cands]),
                final)


def shared_orders(ds: list[rc.Decision], n: int) -> dict[str, list[list[str]]]:
    first: dict = {}
    for d in ds:
        first.setdefault(d.cluster if d.bench == "quicktune" else d.key, d)
    got = pih.random_orders(list(first.values()), n)
    return {d.key: got[first[d.cluster if d.bench == "quicktune" else d.key].key] for d in ds}


def tsv_rows(p: Path) -> list[dict]:
    return list(csv.DictReader(p.read_text().splitlines(), delimiter="\t"))


def studentbert(a: argparse.Namespace, recorded: list[rc.Decision]) -> dict[str, Problem]:
    held = pse.held_out(recorded, a.early)
    score: dict = collections.defaultdict(dict)
    for r in tsv_rows(a.pairs):
        if r["frozen_rank_a"] == "1":
            for e in ("hscore", "logme"):
                for x in ("a", "b"):
                    score[(e, r["target"], r["est_seed"])][r[f"cand_{x}"]] = float(r[f"{e}_{x}"])
    secs = collections.defaultdict(list)
    for path in a.sb_logme:
        for r in map(json.loads, path.read_text().splitlines()):
            if r["estimator"] == SB_LOGME:
                secs[(r["target"], str(r["seed"]))].append(
                    r["feature_extraction_time"] + r["scoring_time"])
    test = {(r["target"], r["candidate"], r["finetune_seed"]): float(r["test_auc_reference"])
            for r in tsv_rows(a.early)}
    out = {}
    for name, e in (("plain H-score", "hscore"), ("LogME", "logme")):
        ds, cases = [], {}
        for d in held:
            t, s = d.key.split("/")
            sc = score[(e, t, s)]
            if e == "hscore":
                same_record(d, sc, d.static_s)
                sec = d.static_s
            elif len(secs[(t, s)]) != len(d.cands):
                sys.exit(f"ABORT: {t} seed {s}: {len(secs[(t, s)])} LogME records")
            else:
                sec = math.fsum(secs[(t, s)])
            nd = decision(d, d.outcome, sc, sec)
            ds.append(nd)
            cases[d.key] = case(nd, sc, np.array([[test[(t, c, q)] for c in nd.cands]
                                                  for q in pse.GOLD_SEEDS if q != s]))
        out[name] = Problem("studentbert", ds, cases, shared_orders(ds, a.orders))
    return out


def nlp(a: argparse.Namespace, recorded: list[rc.Decision]) -> dict[str, Problem]:
    rec: dict = collections.defaultdict(dict)
    for path in a.nlp_scores:
        for r in map(json.loads, path.read_text().splitlines()):
            rec[(r["estimator"], f"{r['task']}/{r['pooling']}/{r['seed']}")][r["model"]] = (
                r["score"], r["extract_s"] + r["scoring_s"])
    groups = collections.defaultdict(list)
    for d in recorded:
        groups[d.key.rsplit("/", 1)[0]].append(d)
    if {len(v) for v in groups.values()} != {len(nbe.SEED_GROUP)}:
        sys.exit("ABORT: a task and pooling does not have all nine seeds")
    out = {}
    for name, e in (("plain H-score", "hscore"), ("LogME", "logme")):
        ds, cases = [], {}
        for d in recorded:
            got = rec[(e, d.key)]
            sc = {c: got[c][0] for c in d.cands if c in got}
            sec = sum(got[c][1] for c in d.cands if c in got)
            if e == "hscore":
                same_record(d, sc, sec)
            others = [x for x in groups[d.key.rsplit("/", 1)[0]] if x.key != d.key]
            final = np.array([[100 * x.curves[c][nbe.EPOCHS - 1] for c in d.cands]
                              for x in others])
            nd = decision(d, dict(zip(d.cands, final.mean(0).tolist(), strict=True)), sc, sec)
            ds.append(nd)
            cases[d.key] = case(nd, sc, final)
        out[name] = Problem("nlp", ds, cases, shared_orders(ds, a.orders))
        keep = [d for d in ds if d.cluster not in SHARED_ROWS]
        out[f"{name}, without RTE and Airline"] = Problem("nlp", keep, cases, out[name].orders)
    return out


class QuickTuneScores:
    def __init__(self, a: argparse.Namespace) -> None:
        self.qt = pse.QuickTune(a.quicktune, a.qt_scores, a.qt_extract_log)
        ext = {(r["task"], r["model"]): r["seconds"]
               for r in map(json.loads, a.qt_extract_log.read_text().splitlines())}
        for name, path, est in (("pca", a.qt_logme, "logme_pca128"),
                                ("logme", a.qt_scores, "logme")):
            for r in map(json.loads, path.read_text().splitlines()):
                if r["estimator"] == est and r["score"] is not None:
                    self.qt.score[(name, r["task"], r["seed"])][r["model"]] = (
                        r["score"], ext[(r["task"], r["model"])] + r["seconds"])
        self.models = self.qt.eligible(pse.MIN_RUNS)
        some = {c: [m for m in ms if all(m in self.qt.score[("logme", c, s)]
                                         for s in pse.EST_SEEDS)] for c, ms in self.models.items()}
        self.some = {c: ms for c, ms in some.items() if len(ms) >= MIN_PLAIN}

    def problem(self, score: str, models: dict, split: int, n_orders: int) -> Problem:
        built = self.qt.corrected(models, split, agg=st.fmean)
        ds = self.qt.decisions(models, score, built)
        cases = {}
        for d in ds:
            sc = {m: self.qt.score[(score, d.cluster, int(d.key.split("/")[1]))][m][0]
                  for m in d.cands}
            refs = [self.qt.split(d.cluster, m, split, False)[1] for m in d.cands]
            cases[d.key] = case(d, sc, [np.array([self.qt.top1[t][r][rc.QT_EPOCHS - 1]
                                                  for t, r in ref]) for ref in refs])
        return Problem("quicktune", ds, cases, shared_orders(ds, n_orders))


def close(what: str, got: tuple, want: tuple) -> None:
    if not all(abs(x - y) <= 1e-9 for x, y in zip(got, want, strict=True)):
        sys.exit(f"ABORT: {what}: regret and GPU-h {got}, recorded {want}")


def check_alone(p: Problem, want: dict, what: str) -> None:
    if set(want) != set(configs(p)):
        sys.exit(f"ABORT: {what}: schedules {sorted(want)}, here {configs(p)}")
    lr = Learner(p)
    for cfg, w in want.items():
        res = [run_one(p, lr, d, "V alone", "", cfg) for d in p.ds]
        close(f"{what} {cfg}", (st.mean(r for r, _ in res), st.mean(s for _, s in res) / 3600), w)


def check_recorded(ds: list[rc.Decision], a: argparse.Namespace) -> None:
    p = Problem(ds[0].bench, ds, {}, pih.random_orders(ds, a.orders))
    check_alone(p, {(int(r["factor"]), r["rungs"]): (float(r["regret"]), float(r["compute_gpu_h"]))
                    for r in tsv_rows(a.recorded_halving)
                    if r["benchmark"] == p.bench and r["variant"] == "U"}, f"12.34 U {p.bench}")


def check_corrected(p: Problem, variant: str, a: argparse.Namespace) -> None:
    eta = {"successive halving": 2, "successive halving (factor 3)": 3}
    check_alone(p, {(eta[r["method"]], r["param"]): (float(r["regret"]), float(r["compute_gpu_h"]))
                    for r in tsv_rows(a.recorded_split)
                    if r["benchmark"] == p.bench and r["variant"] == variant
                    and r["method"] in eta}, f"corrected 12.27 {p.bench}")


def split_rows(q: QuickTuneScores, names: dict[str, str], n_orders: int) -> list[str]:
    diff = collections.defaultdict(list)
    for s in pse.SPLITS:
        alone: dict = {}
        for name, key in names.items():
            p = q.problem(key, q.models, s, n_orders)
            p.alone = alone
            for b, res in evaluate(p)[0].items():
                for v in METHODS[1:]:
                    diff[(name, b, v)].append(summary(p, res, "learned", v, ci=False)[0])
    L = [f"### {len(pse.SPLITS)} more random splits", "",
         "| score | budget | difference | splits | lowest | median | highest | below zero |",
         "|---" * 8 + "|"]
    for (name, b, v), x in diff.items():
        L.append(f"| {name} | {b:.0%} | learned - {v} | {len(x)} | {pse.num(min(x), 2)} | "
                 f"{pse.num(st.median(x), 2)} | {pse.num(max(x), 2)} | {sum(y < 0 for y in x)} |")
    return [*L, ""]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    for n in ("out", "trajectories", "pairs", "early", "recorded-split", "recorded-halving",
              "quicktune", "qt-scores", "qt-extract-log", "qt-logme"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    for n in ("task2", "sb-logme"):
        ap.add_argument(f"--{n}", nargs="+", type=Path, required=True)
    for n in ("nlp-heads", "nlp-early", "nlp-early-new", "nlp-scores"):
        ap.add_argument(f"--{n}", nargs=3, type=Path, required=True)
    ap.add_argument("--orders", type=int, default=ORDERS, help="tests only")
    ap.add_argument("--repeats", type=int, default=REPEATS, help="tests only")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    return ap


def pin(paths: list[Path], skip: bool) -> list[str]:
    out = []
    for p in paths:
        h = rc.md5(p)
        if p.name in PINS and h != PINS[p.name] and not skip:
            sys.exit(f"ABORT: {p} md5 {h}, expected {PINS[p.name]}")
        out.append(f"{p.name} {h}")
    return out


def run(a: argparse.Namespace) -> None:
    tsv, rp = (a.out.with_name(a.out.name + x) for x in (".tsv", "_report.md"))
    if tsv.exists() or rp.exists():
        sys.exit(f"ABORT: {tsv} or {rp} exists")
    sim = simulated_check(a.repeats)
    micro = a.quicktune / "micro" / "micro"
    inputs = pin([a.trajectories, a.pairs, a.early, *a.task2, *a.sb_logme, *a.nlp_heads,
                  *a.nlp_scores, a.recorded_split, a.recorded_halving, a.qt_scores,
                  a.qt_extract_log, a.qt_logme,
                  *(micro / n for n in list(pse.PINS)[2:])], a.no_pin)
    sb = rc.studentbert(a.trajectories, a.pairs, a.task2)
    old = rc.nlp(a.nlp_heads, a.nlp_early, a.nlp_scores)
    nbe.check_references(old)
    nl, comps = nbe.extend(old, a.nlp_early_new, a.nlp_early, nbe.EPOCHS)
    man = nbe.manifest(a.nlp_early_new, {c["file"] for c in comps}, nbe.RUNS_PER_GROUP)
    if man != MANIFEST and not a.no_pin:
        sys.exit(f"ABORT: the 10-epoch NLP runs have manifest md5 {man}, expected {MANIFEST}")
    check_recorded(sb, a)
    check_recorded(nl, a)
    q = QuickTuneScores(a)
    names = {"plain H-score": "plain", "regularized H-score": "regularized",
             "LogME on 128 principal components": "pca"}
    probs = {"studentbert": studentbert(a, sb), "nlp": nlp(a, nl), "quicktune": {
        **{n: q.problem(k, q.models, pse.MAIN_SPLIT, a.orders) for n, k in names.items()},
        "plain LogME, models that have it": q.problem("logme", q.some, pse.MAIN_SPLIT, a.orders)}}
    check_corrected(probs["studentbert"]["plain H-score"], "main", a)
    check_corrected(probs["quicktune"]["plain H-score"], "mean in place of median", a)
    L = ["# A score combined with early results, with a weight learned from other tasks", "",
         "Design: docs/paperC_learned_weight_design.md. Checks passed: the simulated data below; V "
         "alone gives the U rows of 12.34 (StudentBERT, NLP) and the halving rows of the corrected "
         "12.27 (StudentBERT, and Quick-Tune with means); the H-score records are those of 12.27; "
         "the 10-epoch NLP runs match their recorded runs; the reference runs give the outcomes. "
         f"Random orders for ties: {a.orders}. Inputs: " + ", ".join(inputs)
         + f"; {len(comps)} NLP 10-epoch runs (manifest md5 {man}).", "",
         "Negative differences favor the learned weight.", "", "## Simulated data", "", *sim]
    rows = []
    unit = {"studentbert": ("test AUC", 4), "nlp": ("validation accuracy at epoch 10, points; "
                                                    "provisional, 12.29", 2),
            "quicktune": ("top-1 points", 2)}
    for bench, ps in probs.items():
        L += [f"## {bench} ({unit[bench][0]})", ""]
        for name, p in ps.items():
            out, lr = evaluate(p, (*METHODS, SIDE))
            L += [f"### {name}", "", *table(p, out, unit[bench][1]), *weight_table(p, lr)]
            rows += [{"benchmark": bench, "score": name, "budget": b, "method": m, "decision": k,
                      **x} for b, res in out.items() for m, v in res.items()
                     for k, x in v.items()]
            print(f"{bench} {name}: done", flush=True)
    L += split_rows(q, names, min(SPLIT_ORDERS, a.orders))
    with tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: repr(x) if isinstance(x, float) else x for k, x in r.items()})
    L.append(f"Files: {tsv.name} {rc.md5(tsv)}")
    rp.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {tsv.name} and {rp.name} md5 {rc.md5(rp)}")


if __name__ == "__main__":
    run(parser().parse_args())
