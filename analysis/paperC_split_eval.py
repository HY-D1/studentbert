from __future__ import annotations

import argparse
import collections
import copy
import csv
import hashlib
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_CODE = {_HERE / "regret_compute.py": "fd4288700ffd9af74fe92911371935ae",
         _HERE / "prior_informed_halving.py": "9e8f31704210e0ef6bf2e8fe6c171200"}
for _p, _m in _CODE.items():
    if hashlib.md5(_p.read_bytes()).hexdigest() != _m:
        sys.exit(f"ABORT: {_p} md5 differs from {_m}")

from analysis import prior_informed_halving as pih  # noqa: E402
from analysis import regret_compute as rc  # noqa: E402
from src.rounding import round_half_up  # noqa: E402

PINS = {"early_ft_epochs.tsv": "602d8f8e997384835453edcc45e8e6da",
        "regret_compute.tsv": "d77242c6243450571be358a5661c5ca6",
        "unnormalized_args_table.csv": "ae6347588476031b1a4c3d7d90ee464a",
        "eval_top1.json": "3a6a9423328d49aa0e24b9ef3a49d839",
        "train_time.json": "9e9a7f4709143249f08ddcaa04081606",
        "eval_time.json": "5deca7e8e41dcf78fdf15a9994641424"}
GOLD_SEEDS = ("1", "2", "3", "4", "5", "42")
EST_SEEDS = (42, 1, 2)
MIN_RUNS, N_SEL, MAIN_SPLIT, SPLITS = 4, 2, 0, tuple(range(1, 21))
RATIOS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
SCORES = {"shrunk": "static H-score", "plain": "static plain H-score",
          "regularized": "static regularized H-score"}
ORDERS = 1000
PAIRS_12_26 = (614, 30)
ND = {"studentbert": 4, "quicktune": 2}


def pin(paths: list[Path], skip: bool) -> list[str]:
    out = []
    for p in paths:
        h = rc.md5(p)
        if p.name in PINS and h != PINS[p.name] and not skip:
            sys.exit(f"ABORT: {p} md5 {h}, expected {PINS[p.name]}")
        out.append(f"{p.name} {h}")
    return out


def held_out(ds: list[rc.Decision], early: Path) -> list[rc.Decision]:
    test: dict = collections.defaultdict(dict)
    for r in csv.DictReader(early.read_text().splitlines(), delimiter="\t"):
        cell = test[(r["target"], r["candidate"])]
        v = float(r["test_auc_reference"])
        if cell.setdefault(r["finetune_seed"], v) != v:
            sys.exit(f"ABORT: two test values for {r['target']} {r['candidate']}")
    out = []
    for d in ds:
        target, seed = d.key.split("/")
        nd = copy.copy(d)
        nd.outcome = {}
        for c in d.cands:
            v = test[(target, c)]
            if tuple(sorted(v, key=int)) != GOLD_SEEDS:
                sys.exit(f"ABORT: {target} {c}: seeds {sorted(v)}")
            if abs(st.mean(v.values()) - d.outcome[c]) > 1e-12:
                sys.exit(f"ABORT: {target} {c}: the six-seed mean is not the recorded gold")
            nd.outcome[c] = st.mean(v[s] for s in GOLD_SEEDS if s != seed)
        nd.best = max(nd.outcome.values())
        out.append(nd)
    return out


class QuickTune:
    def __init__(self, root: Path, scores: Path, extract_log: Path) -> None:
        d = root / "micro" / "micro"
        self.top1, tr, ev = (json.load((d / f"{n}.json").open())
                             for n in ("eval_top1", "train_time", "eval_time"))
        table = list(csv.DictReader((d / "unnormalized_args_table.csv").open()))
        idc = list(table[0])[0]
        task_of = {rid: t for t, runs in self.top1.items() for rid in runs}
        self.runs: dict = collections.defaultdict(list)
        self.secs = {}
        for r in table:
            m = [k[len("cat__model_"):] for k, v in r.items()
                 if k.startswith("cat__model_") and float(v or 0)][0]
            rid = r[idc]
            t = task_of[rid]
            if len(self.top1[t][rid]) >= rc.QT_EPOCHS:
                self.runs[(t.rsplit("/", 1)[1], m)].append((t, rid))
                self.secs[(t, rid)] = [tr[t][rid][e] + ev[t][rid][e]
                                        for e in range(rc.QT_EPOCHS)]
        ext = {(r["task"], r["model"]): r["seconds"]
               for r in map(json.loads, extract_log.read_text().splitlines())}
        self.score: dict = collections.defaultdict(dict)
        for r in map(json.loads, scores.read_text().splitlines()):
            if r["score"] is None or r["estimator"] not in ("hscore", "hscore_shrunk"):
                continue
            key = (r["task"], r["seed"])
            s = ext[(r["task"], r["model"])] + r["seconds"]
            if r["estimator"] == "hscore":
                self.score[("plain", *key)][r["model"]] = (r["score"], s)
            else:
                a = r["info"]["shrinkage"]
                if not 0.0 <= a <= 1.0:
                    sys.exit(f"ABORT: shrinkage {a} for {key}")
                self.score[("shrunk", *key)][r["model"]] = (r["score"], s)
                self.score[("regularized", *key)][r["model"]] = ((1.0 - a) * r["score"], s)

    def eligible(self, min_runs: int) -> dict[str, list[str]]:
        by = collections.defaultdict(list)
        for (code, m), rs in sorted(self.runs.items()):
            if len(rs) >= min_runs:
                by[code].append(m)
        return {c: ms for c, ms in by.items() if len(ms) >= 2}

    def split(self, code: str, m: str, split: int, half: bool) -> tuple[list, list]:
        ids = sorted(self.runs[(code, m)], key=lambda x: x[1])
        random.Random(f"{split}/{code}/{m}").shuffle(ids)
        n = len(ids) // 2 if half else N_SEL
        sel, ref = ids[:n], ids[n:]
        if min(len(sel), len(ref)) < 2 or set(sel) & set(ref):
            sys.exit(f"ABORT: {code} {m}: bad split {len(sel)} and {len(ref)}")
        return sel, ref

    def model(self, sel: list, ref: list, agg, one_run_cost: bool) -> tuple[list, list, float]:
        n = rc.QT_EPOCHS
        curve = [agg(self.top1[t][r][e] for t, r in sel) for e in range(n)]
        per = [(st.median if one_run_cost else math.fsum)([self.secs[x][e] for x in sel])
               for e in range(n)]
        return curve, [sum(per[:e + 1]) for e in range(n)], agg(self.top1[t][r][n - 1]
                                                                 for t, r in ref)

    def decisions(self, models: dict[str, list[str]], score: str, built: dict, ratio: float = 1.0,
                  on_axis: bool = True) -> list[rc.Decision]:
        out = []
        for code, ms in sorted(models.items()):
            for seed in EST_SEEDS:
                sc = self.score[(score, code, seed)]
                if any(m not in sc for m in ms):
                    sys.exit(f"ABORT: {code} seed {seed}: missing {score} H-score")
                out.append(rc.Decision(
                    "quicktune", code, f"{code}/{seed}", {m: built[(code, m)][2] for m in ms},
                    {m: sc[m][0] for m in ms}, {m: built[(code, m)][0] for m in ms},
                    {m: built[(code, m)][1] for m in ms}, ratio * sum(sc[m][1] for m in ms),
                    lambda d, a, b, k: rc.QT_MARGIN, static_on_axis=on_axis))
        return out

    def recorded(self, models: dict[str, list[str]]) -> dict:
        return {(c, m): self.model(self.runs[(c, m)], self.runs[(c, m)], st.median, True)
                for c, ms in models.items() for m in ms}

    def corrected(self, models: dict[str, list[str]], split: int, half: bool = False,
                  agg=st.median) -> dict:
        return {(c, m): self.model(*self.split(c, m, split, half), agg, False)
                for c, ms in models.items() for m in ms}


def same(a: list[rc.Decision], b: list[rc.Decision]) -> bool:
    keys = ("key", "cands", "outcome", "curves", "costs", "order", "static_s", "static_axis")
    return len(a) == len(b) and all(getattr(x, k) == getattr(y, k)
                                    for x, y in zip(a, b, strict=True) for k in keys)


def tied(d: rc.Decision, val: dict) -> tuple[float, float]:
    top = max(val.values())
    regs = [d.regret(c) for c in d.cands if val[c] == top]
    return math.fsum(regs) / len(regs), sum(r == 0 for r in regs) / len(regs)


def early(d: rc.Decision, k: int) -> tuple[float, float, float]:
    return *tied(d, {c: d.val(c, k) for c in d.cands}), d.ft_cost({c: k for c in d.cands})


def full(d: rc.Decision) -> tuple[float, float, float]:
    return (*tied(d, {c: max(d.curves[c]) for c in d.cands}),
            d.ft_cost({c: d.epochs for c in d.cands}))


def halving(d: rc.Decision, rungs: list[int], eta: int,
            orders: list[list[str]]) -> tuple[float, float, float]:
    res = [pih.halving(d, rungs, eta, o) for o in orders]
    regs = [d.regret(c) for c, _ in res]
    n = len(orders)
    return math.fsum(regs) / n, sum(r == 0 for r in regs) / n, math.fsum(s for _, s in res) / n


def choice(d: rc.Decision, fn) -> tuple[float | None, float, float]:
    c, s = fn(d)
    return (None, 0.0, s) if c is None else (d.regret(c), float(d.regret(c) == 0), s)


def row(method: str, param: str, ds: list[rc.Decision], res: list[tuple], ci: bool) -> dict:
    kept = [(d, r[0]) for d, r in zip(ds, res, strict=True) if r[0] is not None]
    regs = [r for _, r in kept]
    lo, hi = rc.boot_ci([d for d, _ in kept], regs) if ci and kept else (math.nan, math.nan)
    return {"method": method, "param": param, "decisions": len(ds), "chosen": len(kept),
            "compute_gpu_h": st.mean(r[2] for r in res) / 3600,
            "regret": st.mean(regs) if regs else math.nan, "ci_low": lo, "ci_high": hi,
            "zero_regret": math.fsum(r[1] for r in res)}


def evaluate(bench: str, by_score: dict[str, list[rc.Decision]], ci: bool = True,
             n_orders: int = ORDERS) -> list[dict]:
    main = next(iter(by_score.values()))
    first: dict = {}
    for d in main:
        first.setdefault(d.cluster if bench == "quicktune" else d.key, d)
    free = list(first.values())
    orders = pih.random_orders(free, n_orders)
    rows = [row(SCORES[s], "", ds, [choice(d, rc.static) for d in ds], ci)
            for s, ds in by_score.items()]
    for k in rc.BUDGETS[bench]:
        p = f"epoch {k}"
        rows.append(row("early leader", p, free, [early(d, k) for d in free], ci))
        for name, fn in (("override rule", rc.override), ("warning, abstain", rc.abstain)):
            rows.append(row(name, p, main,
                            [choice(d, lambda x, fn=fn, k=k: fn(x, k)) for d in main], ci))
    for eta in (2, 3):
        name = "successive halving" + ("" if eta == 2 else " (factor 3)")
        for r in rc.SH_START[bench]:
            rows.append(row(name, f"start {r}", free, [
                halving(d, rc.geometric(r, eta, len(d.cands), d.epochs), eta, orders[d.key])
                for d in free], ci))
    if bench == "studentbert":
        rows.append(row("full fine-tuning", "best validation", free, [full(d) for d in free], ci))
    return rows


def scored(method: str) -> bool:
    return method.startswith("static") or method in ("override rule", "warning, abstain")


def at_ratio(rows: list[dict], scoring_h: float, ratio: float) -> list[dict]:
    return [{**r, "compute_gpu_h": r["compute_gpu_h"] + (ratio - 1.0) * (
        scoring_h if r["method"] in ("override rule", "warning, abstain") else r["compute_gpu_h"])
        if scored(r["method"]) else r["compute_gpu_h"]} for r in rows]


def check_recorded(bench: str, rows: list[dict], tsv: Path) -> dict:
    rec = {(r["method"], r["param"]): r for r in csv.DictReader(
        tsv.read_text().splitlines(), delimiter="\t") if r["benchmark"] == bench}
    got = {(r["method"], r["param"]): r for r in rows}
    if set(rec) != set(got):
        sys.exit(f"ABORT: {bench}: rows differ from {tsv.name}")
    for k, r in rec.items():
        for f in ("chosen", "compute_gpu_h", "regret", "ci_low", "ci_high", "zero_regret"):
            a, b = float(r[f]), float(got[k][f])
            if not (math.isnan(a) and math.isnan(b)) and not abs(a - b) <= 1e-12:
                sys.exit(f"ABORT: {bench} {k} {f}: {b}, recorded {a}")
    return {k: float(r["regret"]) for k, r in rec.items()}


def num(x: float, nd: int) -> str:
    return "none" if math.isnan(x) else str(round_half_up(float(x), nd))


def table(bench: str, rows: list[dict], beside: list[tuple[str, dict]]) -> list[str]:
    nd, front = ND[bench], rc.frontier(rows, False)
    L = ["| method | setting | compute per decision (GPU-h) | chosen | mean regret [95% CI] | "
         "zero regret | on the frontier | " + " | ".join(n for n, _ in beside) + " |",
         "|---" * (7 + len(beside)) + "|"]
    for i, r in enumerate(rows):
        r["frontier"] = i in front
        ci = ("none followed" if math.isnan(r["regret"]) else
              f"{num(r['regret'], nd)} [{num(r['ci_low'], nd)}, {num(r['ci_high'], nd)}]")
        old = [num(v.get((r["method"], r["param"]), math.nan), nd) for _, v in beside]
        L.append(f"| {r['method']} | {r['param']} | {num(r['compute_gpu_h'], 3)} | {r['chosen']}/"
                 f"{r['decisions']} | {ci} | {num(r['zero_regret'], 1)} | "
                 f"{'yes' if i in front else ''} | " + " | ".join(old) + " |")
    return [*L, ""]


def regrets(rows: list[dict]) -> dict:
    return {(r["method"], r["param"]): r["regret"] for r in rows}


def counts(qt: QuickTune, before: dict, after: dict) -> list[str]:
    nb, na = (sum(map(len, x.values())) for x in (before, after))
    per = [len(ms) for ms in after.values()]
    lost = sorted(set(before) - set(after))
    runs = [len(qt.runs[(c, m)]) for c, ms in after.items() for m in ms]
    return [f"Models (model and task pairs): {nb} in 12.27, {na} kept (at least {MIN_RUNS} "
            f"complete runs, in a task with at least 2 such models), {nb - na} dropped. Tasks: {len(before)} in 12.27, {len(after)} kept, "
            f"{len(lost)} dropped{' (' + ', '.join(lost) + ')' if lost else ''}. Models per kept "
            f"task: {min(per)} to {max(per)}. Complete runs per kept pair: median "
            f"{num(st.median(runs), 1)}, {min(runs)} to {max(runs)}; {N_SEL} for selection, the "
            "rest for reference.", ""]


def ratio_part(rows: list[dict], scoring_h: float) -> list[str]:
    L = ["### Scoring cost ratios", "", "Regrets do not depend on the ratio. Ratio: seconds on "
         "Quick-Tune's hardware for one second on the H200.", "",
         "| ratio | " + " | ".join(SCORES.values()) + " (GPU-h) | on the frontier |",
         "|---" * (2 + len(SCORES)) + "|"]
    for q in RATIOS:
        rs = at_ratio(rows, scoring_h, q)
        f = rc.frontier(rs, False)
        st_h = [num(r["compute_gpu_h"], 3) for r in rs if r["method"].startswith("static")]
        L.append(f"| {q:g} | " + " | ".join(st_h) + " | " + "; ".join(
            f"{rs[i]['method']} {rs[i]['param']}".strip() for i in sorted(f)) + " |")
    L.append("")
    free = [r for r in rows if not scored(r["method"])]
    for s in (r for r in rows if r["method"].startswith("static")):
        ok = [r for r in free if r["regret"] <= s["regret"]]
        if not ok:
            L.append(f"- {s['method']} ({num(s['regret'], 2)}): no method without a score has a "
                     "mean regret this low.")
            continue
        b = min(ok, key=lambda r: r["compute_gpu_h"])
        L.append(f"- {s['method']} ({num(s['regret'], 2)}): the cheapest method without a score "
                 f"at or below it is {b['method']} {b['param']} ({num(b['regret'], 2)}) at "
                 f"{num(b['compute_gpu_h'], 3)} GPU-h; scoring costs as much at a ratio of "
                 f"{num(b['compute_gpu_h'] / s['compute_gpu_h'], 1)}.")
    return [*L, ""]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    for n in ("out", "trajectories", "pairs", "early", "recorded", "quicktune", "qt-scores",
              "qt-extract-log"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--task2", nargs="+", type=Path, required=True)
    ap.add_argument("--orders", type=int, default=ORDERS, help="tests only")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    return ap


def run(a: argparse.Namespace) -> None:
    tsv, rp = (a.out.with_name(a.out.name + x) for x in (".tsv", "_report.md"))
    if tsv.exists() or rp.exists():
        sys.exit(f"ABORT: {tsv} or {rp} exists")
    root, qs, ql, rec = a.quicktune, a.qt_scores, a.qt_extract_log, a.recorded
    inputs = rc.pin([a.trajectories, a.pairs, *a.task2, qs, ql], a.no_pin)
    inputs += pin([a.early, rec, *(root / "micro" / "micro" / n for n in list(PINS)[2:])],
                  a.no_pin)
    sb = rc.studentbert(a.trajectories, a.pairs, a.task2)
    sb_old = check_recorded("studentbert", rc.evaluate("studentbert", sb), rec)
    old_s, old_p = rc.quicktune(root, qs, ql)
    qt_old = check_recorded("quicktune", rc.evaluate("quicktune", old_s, old_p), rec)
    qt = QuickTune(root, qs, ql)
    before, after = qt.eligible(rc.QT_MIN_RUNS), qt.eligible(MIN_RUNS)
    n_before = (sum(map(len, before.values())), len(before))
    if n_before != PAIRS_12_26 and not a.no_pin:
        sys.exit(f"ABORT: {n_before} pairs and tasks, expected {PAIRS_12_26}")
    built = qt.recorded(before)
    for s, ds in (("shrunk", old_s), ("plain", old_p)):
        if not same(qt.decisions(before, s, built, on_axis=False), ds):
            sys.exit(f"ABORT: the loader does not reproduce the {s} decisions of 12.27")

    def decide(b: dict) -> dict[str, list[rc.Decision]]:
        return {s: qt.decisions(after, s, b) for s in SCORES}
    kept = regrets(rc.evaluate("quicktune", *(
        qt.decisions(after, s, built, on_axis=False) for s in ("shrunk", "plain"))))
    sb_rows = evaluate("studentbert", {"shrunk": held_out(sb, a.early)}, True, a.orders)
    main_ds = decide(qt.corrected(after, MAIN_SPLIT))
    rows = evaluate("quicktune", main_ds, True, a.orders)
    scoring_h = st.mean(d.static_s for d in main_ds["shrunk"]) / 3600
    side = {"mean in place of median": qt.corrected(after, MAIN_SPLIT, agg=st.fmean),
            "half of the runs": qt.corrected(after, MAIN_SPLIT, half=True)}
    side_rows = {n: evaluate("quicktune", decide(b), True, a.orders) for n, b in side.items()}
    reps = [regrets(evaluate("quicktune", decide(qt.corrected(after, s)), False, a.orders))
            for s in SPLITS]
    L = ["# 12.27 with separate selection and reference runs and every cost counted", "",
         "Design: docs/paperC_evaluation_split_design.md. Checks passed: the recorded rules give "
         "every StudentBERT and Quick-Tune row of 12.27; the new loader gives its Quick-Tune "
         "decisions; the six-seed means give the recorded gold; selection and reference runs never "
         f"overlap. Random orders for ties: {a.orders}. Inputs: " + ", ".join(inputs) + ".", "",
         "## studentbert (test AUC)", "", f"{len(sb)} decisions; outcome: the five seeds other "
         "than the decision's. Static H-score is plain H-score here.", "",
         *table("studentbert", sb_rows, [("12.27", sb_old)]),
         "## quicktune (top-1 points)", "", *counts(qt, before, after),
         f"Main split {MAIN_SPLIT}, scoring at ratio 1. Last columns: mean regret in 12.27, and "
         "under the rules of 12.27 on the models that remain.", "",
         *table("quicktune", rows, [("12.27", qt_old), ("12.27 rules, remaining models", kept)]),
         *ratio_part(rows, scoring_h)]
    for n, rs in side_rows.items():
        L += [f"### Side row: {n}", "", *table("quicktune", rs, [("main split", regrets(rows))])]
    L += [f"### {len(SPLITS)} more random splits (mean regret)", "",
          "| method | setting | main split | lowest | median | highest |", "|---|---|---|---|---|---|"]
    for r in rows:
        k = (r["method"], r["param"])
        v = [x[k] for x in reps if not math.isnan(x[k])]
        r["split_low"], r["split_median"], r["split_high"] = (
            (min(v), st.median(v), max(v)) if v else (math.nan,) * 3)
        L.append(f"| {k[0]} | {k[1]} | {num(r['regret'], 2)} | " + " | ".join(
            num(r[f], 2) for f in ("split_low", "split_median", "split_high")) + " |")
    L.append("")
    fields = ["benchmark", "variant", *rows[0]]
    with tsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", lineterminator="\n", restval="")
        w.writeheader()
        for b, v, rs in (("studentbert", "main", sb_rows), ("quicktune", "main", rows),
                         *(("quicktune", n, x) for n, x in side_rows.items())):
            for r in rs:
                w.writerow({"benchmark": b, "variant": v,
                            **{k: repr(x) if isinstance(x, float) else x for k, x in r.items()}})
    L.append(f"Files: {tsv.name} {rc.md5(tsv)}")
    rp.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {tsv.name} and {rp.name} md5 {rc.md5(rp)}")


if __name__ == "__main__":
    run(parser().parse_args())
