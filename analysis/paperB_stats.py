from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics as st
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

try:
    from analysis import task4_ceiling as tc
    from analysis import task4_evaluate as t4
    from analysis import warning_metrics as wm
    from analysis.evaluate_estimators import load_gold, spearman
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import task4_ceiling as tc
    from analysis import task4_evaluate as t4
    from analysis import warning_metrics as wm
    from analysis.evaluate_estimators import load_gold, spearman

DESIGN = ("docs/paperB_stats_design.md", "276931c150d5bd18d560a5a5dbaa6cc9")
PINNED = {"executions": "92a3e5250b50727f911fe6f09d4b225b",
          "estimators_cells": "3a69311ffa9b0d90befdb7287f4ce632",
          "frozen_cells": "46008bbac2b0e3fba6b62b7f52359d73",
          "pairs": "8f57558d142869b3e34a35ad18d095f7",
          "trajectories": "e93329cbc69ae8a3af843c544d43793b",
          "warning_tsv": "e0f40b73114194830b854e155a47c4b7",
          "coverage_tsv": "4865675cb63b56d50ed18ccb719bb505",
          "scores": "9dfe5d930681ec04d79cb52c149bbc4e",
          "gold": "62dee49cdd471e280430885e28d6dd9d"}
KT_EST = {"hscore": "hscore_kt_causal", "logme": "logme_kt_causal"}
PROXIES = ("fewshot_ft_fit200_e5", "fewshot_ft_fit50_e5")
NLP_EST = ("hscore", "logme")
FAILS = ("assist2017", "algebra2006")
NAMES = {"assist2017": "ASSISTments 2017", "algebra2006": "Algebra 2006"}
EPOCHS = (1, 2, 3)
EIGHT_DROP = "airline"
KT_MARGIN, NLP_MARGIN = 0.001, 0.1
POOL = "NLP, all three seed sets"
NAN = float("nan")

REPRO = {("KT", "hscore", "rho_tuned"): "+0.5221", ("KT", "hscore", "top1"): "11/21",
         ("KT", "hscore", "tied"): "14/21", ("KT", "hscore", "regret"): "0.0012",
         ("KT", "logme", "rho_tuned"): "+0.4507", ("KT", "logme", "top1"): "10/21",
         ("KT", "logme", "tied"): "13/21", ("KT", "logme", "regret"): "0.0017",
         ("KT", "hscore", "rho_frozen"): "+0.8027", ("KT", "logme", "rho_frozen"): "+0.7313",
         ("KT", "oracle", "rho_tuned"): "+0.5510", ("KT", "oracle", "top1"): "5/7",
         ("KT", "oracle", "regret"): "0.0007",
         ("KT", "fewshot_ft_fit200_e5", "rho_tuned"): "+0.3027",
         ("KT", "fewshot_ft_fit50_e5", "rho_tuned"): "+0.2211",
         ("NLP", "hscore", "rho_tuned"): "+0.3429", ("NLP", "hscore", "top1"): "10/30",
         ("NLP", "hscore", "regret"): "2.70", ("NLP", "hscore", "rho_frozen"): "+0.8012",
         ("NLP", "logme", "rho_tuned"): "+0.3405", ("NLP", "logme", "top1"): "13/30",
         ("NLP", "logme", "regret"): "2.46", ("NLP", "logme", "rho_frozen"): "+0.7845",
         ("NLP", "oracle", "rho_tuned"): "+0.5036", ("NLP", "oracle", "top1"): "4/10",
         ("NLP", "oracle", "regret"): "1.85",
         ("NLP8", "hscore", "rho_tuned"): "+0.2098", ("NLP8", "hscore", "top1"): "4/24",
         ("NLP8", "hscore", "regret"): "3.37", ("NLP8", "hscore", "rho_frozen"): "+0.7649",
         ("NLP8", "oracle", "rho_tuned"): "+0.3884", ("NLP8", "oracle", "top1"): "2/8",
         ("NLP8", "oracle", "regret"): "2.31"}
KT_TARGET_REGRET = {"assist2017": "0.002971", "algebra2005": "0.003445",
                    "algebra2006": "0.001727", "bridge2006": "0.000527"}
WILSON_1216 = "18/20 [70%, 97%] | 4/10 [17%, 69%]"
D3_QUOTES = {"algebra2006": ("Junyi", "| test | 131 | 58800 | +0.0017 | [-0.0001, +0.0035] | "
                                      "0.9705 | 6/6 |"),
             "assist2017": ("EdNet", "| assist2017 | EdNet minus in-domain | test | 172 | 63066 "
                                     "| +0.0030 | [+0.0003, +0.0057] | 0.9870 | 6/6 |")}
E3 = [
    ("12.3", "estimator evaluation", "descriptive", "no",
     "includes zero or the gap is within 0.001 AUC (above the largest measured rerun"),
    ("12.4", "own-encoder failure", "post hoc", "no",
     "### 12.4 The repeated failure: preference for the target's own encoder"),
    ("12.5", "budget hypothesis", "post hoc", "no",
     "### 12.5 Budget hypothesis for that failure (not supported)"),
    ("12.6", "exposure test", "designed before the run (rule in committed code, no docs/ file)",
     "no", "analysis/exposure_report.py before any validation score existed; walltimes 6f8c756."),
    ("12.7", "confidence signals and simple rules", "descriptive", "no",
     "Signals from analysis/estimator_signals.py over the 3 estimator seeds of each target"),
    ("12.8", "fine-tuning trajectories", "post hoc", "no",
     "### 12.8 Fine-tuning trajectories and the validation check"),
    ("12.9", "layer and skill-table diagnostic", "post hoc", "no",
     "### 12.9 Layer and skill-table diagnostic on Algebra 2006"),
    ("12.10", "frozen gold", "post hoc", "no",
     "### 12.10 Frozen gold: logistic readouts on the estimators' features"),
    ("12.11", "learner bootstrap, Algebra 2006", "post hoc", "no",
     "### 12.11 Learner-level bootstrap of the Algebra 2006 validation and test splits"),
    ("12.12", "learner bootstrap, other pairs", "post hoc", "no",
     "### 12.12 Learner-level bootstrap of the other two regret-bearing pairs"),
    ("12.13", "signal pipeline v1", "designed before the run (no docs/ file)", "no",
     "risk over the pairs it heads, abstain above 0.5 (fixed before any result)."),
    ("12.14", "signal pipeline v2", "designed before the run (code commit, no docs/ file)", "no",
     "Primary (fixed before results): head: frozen + early + history, noisy-OR risk"),
    ("12.15", "Option 1 NLP test", "pre-specified", "yes",
     "The rule was fixed on 2026-10-13 (analysis/fixed_rule_eval.py), before any"),
    ("12.16", "Option 1 supplement", "post hoc", "no",
     "Added after the 12.15 results were seen; it describes the same decisions"),
    ("12.17", "fixed rule on StudentBERT", "retrospective", "no",
     "_Read: both rows are retrospective, because the rule was suggested by diagnostic D8"),
    ("12.18", "phase 2 primary test", "pre-specified", "yes",
     "docs/phase2_amendment1.md, both committed before the fresh"),
    ("12.18", "phase 2 supplement", "post hoc (part B retrospective)", "no",
     "Supplement, added after the results (analysis/phase2_supplement.py; part B is"),
    ("12.19", "phase 3 primary test", "pre-specified", "yes",
     "The design, the generator and the evaluation were delivered before any"),
    ("12.20", "epoch-3 flags, NLP seeds 42, 1, 2", "pre-specified (through 12.15)", "yes",
     "otherwise abstain\", fixed on 2026-10-13 before any NLP"),
    ("12.20", "detector metrics and matched coverage", "post hoc", "no",
     "Added after the warning results were seen; no rule or decision changes."),
    ("12.21", "PARC baseline", "pre-specified", "yes",
     "Settings fixed in docs/parc_design.md before any score:"),
    ("12.32", "correction to 12.20", "descriptive", "no",
     "seeds' fine-tunes existed. Descriptive; no number changes."),
    ("13", "NLP encoder selection", "designed before the run (tie rule, no docs/ file)", "no",
     "the best within 0.1 points or inside a two-sided 95% interval from the published SDs"),
    ("13.1", "Airline added", "descriptive", "no", "### 13.1 Airline added, SciERC excluded"),
]


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def q(x: float, places: str = "0.0001", sign: bool = False) -> str:
    if x != x:
        return "nan"
    d = Decimal(repr(x)).quantize(Decimal(places), rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    return f"+{d}" if sign and d >= 0 else str(d)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, den = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def m_mean(recs: list[dict], key: str) -> float:
    v = [r[key] for r in recs if r[key] == r[key]]
    return st.mean(v) if v else NAN


def m_ratio(num: str, den: str):
    def metric(recs: list[dict], _key: str) -> float:
        d = m_mean(recs, den)
        return m_mean(recs, num) / d if d else NAN
    return metric


def summarize(recs: list[dict], key, metric=m_mean) -> dict:
    groups = sorted({r["group"] for r in recs})
    lo, hi = wm.cluster_ci(recs, key, metric)
    loo = [metric([r for r in recs if r["group"] != g], key) for g in groups]
    loo = [x for x in loo if x == x]
    return {"value": metric(recs, key), "lo": lo, "hi": hi,
            "loo_lo": min(loo) if loo else NAN, "loo_hi": max(loo) if loo else NAN,
            "units": len(groups), "n": len(recs)}


def kt_gold(cells: dict, targets: list[str]) -> tuple[dict, dict]:
    gold, per_seed = {}, {}
    for t in targets:
        cell = cells.get(("B", t, "n3000"))
        if cell is None:
            sys.exit(f"ABORT: no Track B N=3000 gold for {t}")
        srcs = sorted(c for c in cell if c.startswith("src:"))
        seeds = sorted(set.intersection(*(set(cell[c]) for c in srcs)))
        if len(srcs) != 7 or len(seeds) != 6:
            sys.exit(f"ABORT: {t} has {len(srcs)} sources and {len(seeds)} common seeds")
        per_seed[t] = {c: {s: cell[c][s] for s in seeds} for c in srcs}
        gold[t] = {c: st.mean(per_seed[t][c].values()) for c in srcs}
    return gold, per_seed


def d1_kt(recs: list[dict], per_seed: dict) -> list[dict]:
    out = []
    for r in recs:
        if r["regret"] <= 0:
            continue
        a, b = per_seed[r["group"]][r["choice"]], per_seed[r["group"]][r["best"]]
        pooled = math.sqrt((st.stdev(a.values()) ** 2 + st.stdev(b.values()) ** 2) / 2)
        diffs = [b[s] - a[s] for s in sorted(a)]
        sd_d = st.stdev(diffs)
        out.append({**r, "sd": pooled, "ratio": r["regret"] / pooled if pooled else NAN,
                    "sd_diff": sd_d, "ratio_diff": r["regret"] / sd_d if sd_d else NAN,
                    "wins": sum(d > 0 for d in diffs), "seeds": len(diffs), "flag": ""})
    return out


def d1_nlp(recs: list[dict], gold: dict, copied: set[str]) -> list[dict]:
    out = []
    for r in recs:
        if r["regret"] <= 0:
            continue
        g = gold[r["setting"]]
        pooled = math.sqrt((g[r["choice"]]["tuned"][1] ** 2 + g[r["best"]]["tuned"][1] ** 2) / 2)
        flag = ("copied SD" if r["setting"] == ("mnli", "mean")
                and {r["choice"], r["best"]} & copied else "")
        out.append({**r, "sd": pooled, "ratio": r["regret"] / pooled if pooled else NAN,
                    "flag": flag})
    return out


def d3_label(lo: float, hi: float, wins: int, seeds: int) -> tuple[str, str]:
    excl = lo > 0 or hi < 0
    if excl and wins >= 5:
        return "robust failure", f"interval excludes zero, best ahead on {wins}/{seeds} seeds"
    why = [] if excl else ["interval includes zero"]
    if wins < 5:
        why.append(f"best ahead on only {wins}/{seeds} seeds")
    return "near-tie", ", ".join(why)


def quoted_interval(quote: str) -> tuple[float, float, float]:
    cols = [c.strip() for c in quote.strip().strip("|").split("|")]
    lo, hi = (float(x) for x in cols[-3].strip("[]").split(","))
    return float(cols[-4]), lo, hi


def cov_metric(kind: str):
    def metric(recs: list[dict], k: int) -> float:
        fol = [r for r in recs if not r[f"f{k}"]]
        if not fol:
            return NAN
        rr = st.mean(r["regret"] for r in fol)
        if kind == "always":
            return rr - st.mean(r["regret"] for r in recs)
        top = sorted(recs, key=lambda r: (r["frozen"], r["id"]))[:len(fol)]
        return rr - st.mean(r["regret"] for r in top)
    return metric


def early_rank(dec: dict, gold: dict, k: int) -> dict:
    srcs = sorted(gold)
    val = {c: dec["val"][c][k] for c in srcs}
    lead = min(srcs, key=lambda c: (-val[c], dec["rank"][c]))
    best = max(srcs, key=lambda c: gold[c])
    return {"rho": spearman(val, {c: gold[c] for c in srcs}), "top1": int(lead == best),
            "regret": gold[best] - gold[lead]}


def f1_records(totals: dict, shift: dict, rand: dict, groups: dict) -> list[dict]:
    return [{"group": groups[u], "unit": u, "total": totals[u], "shift": shift[u],
             "est": totals[u] - shift[u], "rand": rand[u]} for u in sorted(totals)]


def check_quotes(text: str, quotes: list[str]) -> None:
    for x in quotes:
        n = text.count(x)
        if n != 1:
            sys.exit(f"ABORT: RESULTS.md holds {n} copies of the quoted line {x[:60]!r}")


def cell(s: dict, places: str, sign: bool = False) -> str:
    return (f"{q(s['value'], places, sign)} [{q(s['lo'], places, sign)}, "
            f"{q(s['hi'], places, sign)}]; {q(s['loo_lo'], places, sign)} to "
            f"{q(s['loo_hi'], places, sign)}")


def as_bool(x: str) -> int:
    if x not in ("True", "False"):
        sys.exit(f"ABORT: expected True or False, got {x!r}")
    return int(x == "True")


def read_tsv(p: str) -> list[dict]:
    return list(csv.DictReader(Path(p).read_text().splitlines(), delimiter="\t"))


def frac(recs: list[dict], key: str) -> str:
    return f"{sum(r[key] for r in recs)}/{len(recs)}"


def compare(s: dict, other: str) -> str:
    v, lo, hi = (q(s[k], "0.01", True) for k in ("value", "lo", "hi"))
    if s["hi"] < 0 or s["lo"] > 0:
        word = "lower" if s["hi"] < 0 else "higher"
        return (f"{word} regret than {other} (paired difference {v} points, 95% interval {lo} "
                f"to {hi})")
    word = "lower" if s["value"] < 0 else "higher"
    return (f"{word} regret than {other} in point estimate only (paired difference {v} points; "
            f"the interval {lo} to {hi} includes zero)")


def figure(rows: list[dict], out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for i, r in enumerate(rows):
        s, e = r["shift"], r["est"]
        ax.bar(i, s, color="#4c72b0", label="frozen-to-fine-tuned shift" if i == 0 else None)
        ax.bar(i, abs(e), bottom=s if e >= 0 else s + e, color="#dd8452",
               hatch="" if e >= 0 else "//",
               label="estimation (hatched: negative)" if i == 0 else None)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["label"] for r in rows])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("regret / random-pick regret")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    paths = [out.with_name(out.name + "_f1.pdf"), out.with_name(out.name + "_f1.png")]
    fig.savefig(paths[0], metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(paths[1], dpi=200)
    plt.close(fig)
    return paths


def load_kt(a, pinned: bool) -> dict:
    est_rows = [r for r in read_tsv(a.estimators_cells) if r["track"] == "B"
                and r["budget"] == "n3000" and r["view"] == "pretrained"]
    targets = sorted({r["target"] for r in est_rows if r["estimator"] == KT_EST["hscore"]})
    cells, _ = load_gold(a.executions)
    gold, per_seed = kt_gold(cells, targets)
    best = {t: max(gold[t], key=gold[t].get) for t in targets}
    kt = {}
    for name in (*KT_EST, *PROXIES):
        est = KT_EST.get(name, name)
        rs = [r for r in est_rows if r["estimator"] == est]
        if len(rs) != 21:
            sys.exit(f"ABORT: {est} has {len(rs)} pretrained-view rankings, expected 21")
        recs = []
        for r in rs:
            t, c = r["target"], r["choice"]
            reg = gold[t][best[t]] - gold[t][c]
            if abs(reg - float(r["regret"])) > 1e-9:
                sys.exit(f"ABORT: {est} {t} seed {r['seed']} regret {r['regret']} != {reg}")
            tied = as_bool(r["equivalent"])
            recs.append({"group": t, "seed": int(r["seed"]), "choice": c, "best": best[t],
                         "regret": reg, "rho": float(r["rho"]), "top1": as_bool(r["top1"]),
                         "tied": tied, "regret_tie0": 0.0 if tied else reg})
        kt[name] = recs
    fz = [r for r in read_tsv(a.frozen_cells)
          if r["readout"] == "frozen_linear" and float(r["lam"]) == 1e-4]
    if sorted(r["target"] for r in fz) != targets:
        sys.exit("ABORT: the frozen gold does not cover the 7 targets")
    oracle = {}
    for r in fz:
        t = r["target"]
        reg = gold[t][best[t]] - gold[t][r["frozen_best"]]
        if abs(reg - float(r["oracle_regret"])) > 1e-9:
            sys.exit(f"ABORT: frozen oracle regret on {t} does not reproduce")
        tied = as_bool(r["oracle_tied"])
        oracle[t] = {"group": t, "rho": float(r["oracle_rho"]), "top1": as_bool(r["oracle_top1"]),
                     "tied": tied, "regret": reg, "regret_tie0": 0.0 if tied else reg,
                     "pick": r["frozen_best"],
                     **{f"{e}_{g}": float(r[f"{e}_rho_{g}"]) for e in KT_EST
                        for g in ("frozen", "tuned")}}
    for t, want in KT_TARGET_REGRET.items():
        got = q(st.mean(r["regret"] for r in kt["hscore"] if r["group"] == t), "0.000001")
        if pinned and got != want:
            sys.exit(f"ABORT: H-score regret on {t} is {got}, 12.12 has {want}")
    return {"targets": targets, "gold": gold, "per_seed": per_seed, "best": best, "est": kt,
            "oracle": oracle}


def load_nlp(a, pinned: bool) -> dict:
    gold = t4.load_gold(Path(a.gold))
    scores = {k: v for k, v in t4.load_scores(a.scores).items() if k[0] in NLP_EST}
    ev, _ = t4.evaluate(scores, gold)
    settings = sorted({(r["task"], r["pooling"]) for r in ev})
    if len(settings) != 10:
        sys.exit(f"ABORT: {len(settings)} NLP settings, expected 10")
    est = {}
    for e in NLP_EST:
        frozen = {(r["task"], r["pooling"], r["seed"]): r for r in ev
                  if r["estimator"] == e and r["regime"] == "frozen"}
        recs = []
        for r in ev:
            if r["estimator"] != e or r["regime"] != "tuned":
                continue
            f = frozen[(r["task"], r["pooling"], r["seed"])]
            tied = int(r["tied_with_best"])
            recs.append({"group": r["task"], "setting": (r["task"], r["pooling"]),
                         "seed": r["seed"], "choice": r["choice"], "best": r["best"],
                         "regret": r["regret"], "rho": r["rho"], "top1": int(r["top1"]),
                         "tied": tied, "regret_tie0": 0.0 if tied else r["regret"],
                         "rho_frozen": f["rho"], "top1_frozen": int(f["top1"]),
                         "regret_frozen": f["regret"], "gap": f["rho"] - r["rho"]})
        if len(recs) != 30:
            sys.exit(f"ABORT: {e} has {len(recs)} NLP rankings, expected 30")
        est[e] = recs
    oracle = {}
    for r in tc.cells({s: gold[s] for s in settings}):
        if r["estimator"] == "frozen_oracle" and r["regime"] == "tuned":
            tied = int(r["tied_with_best"])
            oracle[(r["task"], r["pooling"])] = {
                "group": r["task"], "rho": r["rho"], "top1": int(r["top1"]), "tied": tied,
                "regret": r["regret"], "regret_tie0": 0.0 if tied else r["regret"],
                "pick": r["choice"]}
    sci = gold.get(("scierc", "mean"), {})
    copied = {m for m, v in gold[("mnli", "mean")].items()
              if m in sci and v["tuned"][1] == sci[m]["tuned"][1]}
    if pinned and len(copied) != 4:
        sys.exit(f"ABORT: {len(copied)} MNLI mean-pooled SDs repeat SciERC's, section 13 says 4")
    rand = {}
    for s in settings:
        tuned = [gold[s][m]["tuned"][0] for m in gold[s]]
        rand[s] = max(tuned) - st.mean(tuned)
    return {"gold": gold, "settings": settings, "est": est, "oracle": oracle, "copied": copied,
            "rand": rand}


def load_warning(a, pinned: bool, checks: list[str]) -> tuple[dict, list[dict]]:
    sets = {"StudentBERT": wm.studentbert(a.pairs)}
    for spec in a.nlp:
        prefix, run_root, seeds = spec.split(":")
        sets[seeds] = wm.nlp(prefix, run_root, tuple(int(x) for x in seeds.split(",")))
    for name, recs in sets.items():
        for r in recs:
            for k in EPOCHS:
                r[f"f{k}"] = r[f"n{k}"] if name == "42,1,2" else r[f"s{k}"] > 0
    nlp_sets = [k for k in sets if k != "StudentBERT"]
    if len(nlp_sets) != 3:
        sys.exit(f"ABORT: {len(nlp_sets)} NLP seed sets, expected 3")
    sets[POOL] = [r for k in nlp_sets for r in sets[k]]
    det, cov = [], []
    for name, recs in sets.items():
        det += wm.evaluate(name, recs)[1]
        if name != POOL:
            cov += wm.coverage(name, recs)[1]
    for got, p in ((det, a.warning_tsv), (cov, a.coverage_tsv)):
        mine = [{k: repr(v) if isinstance(v, float) else str(v) for k, v in r.items()}
                for r in got]
        if pinned and mine != read_tsv(p):
            sys.exit(f"ABORT: the recomputed 12.20 rows differ from {p}")
    if pinned:
        checks.append("12.20 warning_metrics.tsv and warning_metrics_coverage.tsv, every row")
    return sets, det


def load_early(a, kt: dict) -> dict:
    pairs: dict = defaultdict(lambda: {"rank": {}, "val": defaultdict(dict)})
    for r in read_tsv(a.pairs):
        d = pairs[(r["target"], int(r["est_seed"]))]
        for side in ("a", "b"):
            c = r[f"cand_{side}"]
            d["rank"][c] = float(r[f"frozen_rank_{side}"])
            for k in EPOCHS:
                d["val"][c][k] = float(r[f"val_e{k}_{side}"])
    traj = {(r["target"], int(r["seed"]), r["candidate"], int(r["epoch"])): float(r["score"])
            for r in read_tsv(a.trajectories)
            if r["benchmark"] == "studentbert" and int(r["epoch"]) in EPOCHS}
    early: dict = {k: [] for k in EPOCHS}
    for (t, s), d in sorted(pairs.items()):
        g = kt["gold"][t]
        for c in g:
            for k in EPOCHS:
                if traj.get((t, s, c, k)) != d["val"][c][k]:
                    sys.exit(f"ABORT: trajectories.tsv and reversal_pairs.tsv differ for {t} "
                             f"seed {s} {c} epoch {k}")
        pick = min(g, key=lambda c, d=d: (d["rank"][c], c))
        hs = [r for r in kt["est"]["hscore"] if r["group"] == t and r["seed"] == s]
        if len(hs) != 1 or hs[0]["choice"] != pick:
            sys.exit(f"ABORT: H-score's pick on {t} seed {s} differs between inputs")
        for k in EPOCHS:
            early[k].append({"group": t, **early_rank(d, g, k)})
    if any(len(v) != 21 for v in early.values()):
        sys.exit("ABORT: D5 needs 21 StudentBERT decisions")
    return early


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    for name in ("executions", "estimators-cells", "frozen-cells", "pairs", "trajectories",
                 "warning-tsv", "coverage-tsv", "scores", "results", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--gold", default=str(t4.GOLD))
    ap.add_argument("--nlp", action="append", default=[], help="head prefix:early-ft dir:seeds")
    ap.add_argument("--new-results", action="store_true")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    if md5(root / DESIGN[0]) != DESIGN[1]:
        sys.exit(f"ABORT: {DESIGN[0]} is not the committed design")
    paths = {k: getattr(a, k) for k in PINNED}
    seen = {k: md5(p) for k, p in paths.items()}
    bad = [k for k in PINNED if seen[k] != PINNED[k]]
    if bad and not a.new_results:
        sys.exit(f"ABORT: inputs differ from the pinned md5s: {bad}")
    pinned = not bad
    checks: list[str] = []
    check_quotes(Path(a.results).read_text(),
                 [x[4] for x in E3] + [v[1] for v in D3_QUOTES.values()])
    kt = load_kt(a, pinned)
    nlp = load_nlp(a, pinned)
    sets, det = load_warning(a, pinned, checks)
    early = load_early(a, kt)
    nlp_sets = [k for k in sets if k not in ("StudentBERT", POOL)]
    rows: list[dict] = []

    def put(task: str, domain: str, est: str, quantity: str, s: dict) -> None:
        rows.append({"task": task, "domain": domain, "estimator": est, "quantity": quantity,
                     **{k: repr(v) if isinstance(v, float) else v for k, v in s.items()}})

    def expect(key: tuple, got: str) -> None:
        if not pinned or key not in REPRO:
            return
        if REPRO[key] != got:
            sys.exit(f"ABORT: {key} gives {got}, RESULTS.md has {REPRO[key]}")
        checks.append(f"{' '.join(key)} {got}")

    L = ["# Paper B tasks D1 to D5, E3 and F1 on the existing results", "",
         f"Design {DESIGN[0]} {DESIGN[1]} (committed before this script). Descriptive: every "
         "number derives from results already recorded. Intervals: cluster bootstrap over "
         "targets (KT) or tasks (NLP), 20,000 resamples, random.Random(0), percentile 95%, "
         "then the leave-one-cluster-out range; cells read value [interval]; range.", "",
         "Inputs: " + ", ".join(f"{Path(paths[k]).name} {seen[k]}" for k in PINNED) + ".", "",
         "Reproduction checks: " + ("all passed (listed at the end)." if pinned else
                                    "not applicable (--new-results).")]

    L += ["", "## D1. Practical significance of each failure", "",
          "Ratio: regret over the pooled seed SD of the pick and the best (KT: sample SD of 6 "
          "fine-tuning seeds; NLP: published SD of 5 seeds). KT also gives the SD of the "
          "per-seed paired differences and the seeds on which the best beats the pick.", "",
          "| domain | estimator | target or setting | seed | pick | best | regret | seed SD | "
          "ratio | paired SD | ratio | best ahead | note |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    d1 = {}
    for e in KT_EST:
        d1[("KT", e)] = d1_kt(kt["est"][e], kt["per_seed"])
        for r in d1[("KT", e)]:
            L.append(f"| KT | {e} | {r['group']} | {r['seed']} | {r['choice']} | {r['best']} | "
                     f"{q(r['regret'])} | {q(r['sd'])} | {q(r['ratio'], '0.01')} | "
                     f"{q(r['sd_diff'])} | {q(r['ratio_diff'], '0.01')} | "
                     f"{r['wins']}/{r['seeds']} | {'tied' if r['tied'] else ''} |")
    for e in NLP_EST:
        d1[("NLP", e)] = d1_nlp(nlp["est"][e], nlp["gold"], nlp["copied"])
        for r in d1[("NLP", e)]:
            note = "; ".join(x for x in ("tied" if r["tied"] else "", r["flag"]) if x)
            L.append(f"| NLP | {e} | {r['setting'][0]} {r['setting'][1]} | {r['seed']} | "
                     f"{r['choice']} | {r['best']} | {q(r['regret'], '0.01')} | "
                     f"{q(r['sd'], '0.01')} | {q(r['ratio'], '0.01')} | | | | {note} |")
    L += ["", "| domain | estimator | rankings | failures | below 1 SD | below 2 SD | mean regret "
          "| mean regret, ties as zero | tie margin |", "|---|---|---|---|---|---|---|---|---|"]
    for (dom, e), fs in d1.items():
        recs = kt["est"][e] if dom == "KT" else nlp["est"][e]
        p = "0.0001" if dom == "KT" else "0.01"
        sr, s0 = summarize(recs, "regret"), summarize(recs, "regret_tie0")
        put("D1", dom, e, "mean_regret", sr)
        put("D1", dom, e, "mean_regret_ties_zero", s0)
        L.append(f"| {dom} | {e} | {len(recs)} | {len(fs)} | {sum(r['ratio'] < 1 for r in fs)} "
                 f"| {sum(r['ratio'] < 2 for r in fs)} | {cell(sr, p)} | {cell(s0, p)} | "
                 f"{KT_MARGIN if dom == 'KT' else NLP_MARGIN} |")
        if dom == "NLP":
            clean = [r for r in fs if not r["flag"]]
            L.append(f"| NLP | {e}, without copied-SD rows | | {len(clean)} | "
                     f"{sum(r['ratio'] < 1 for r in clean)} | "
                     f"{sum(r['ratio'] < 2 for r in clean)} | | | |")
    sd_all = [st.stdev(v.values()) for t in kt["targets"] for v in kt["per_seed"][t].values()]
    L += ["", f"KT median seed SD over the {len(sd_all)} target and source cells: "
          f"{q(st.median(sd_all))} AUC. MNLI mean-pooled models whose published tuned SD repeats "
          f"SciERC's: {', '.join(sorted(nlp['copied'])) or 'none'}. The 12.30 noise floor "
          "(0.0003 AUC, optimistic per 12.31) is quoted, not recomputed."]

    L += ["", "## D2. Effective sample size and intervals for the headline numbers", "",
          "Units: 7 KT targets (21 rankings), 5 NLP tasks (10 settings, 30 rankings); NLP8 drops "
          "Airline (4 tasks, 8 settings, 24 rankings). KT against frozen performance is available "
          "as rank correlation only (12.10 keeps per-target correlations, not per-seed frozen "
          "picks).", "",
          "| domain | selector | quantity | count | value [95% CI]; leave-one-out range | units "
          "| rankings |", "|---|---|---|---|---|---|---|"]

    def head(dom: str, sel: str, quantity: str, recs: list[dict], key: str, places: str,
             sign: bool = False, count: str = "") -> None:
        s = summarize(recs, key)
        put("D2", dom, sel, quantity, s)
        L.append(f"| {dom} | {sel} | {quantity} | {count} | {cell(s, places, sign)} | "
                 f"{s['units']} | {s['n']} |")
        expect((dom, sel, quantity), count or q(s["value"], places, sign))

    for e in KT_EST:
        recs = kt["est"][e]
        head("KT", e, "rho_tuned", recs, "rho", "0.0001", True)
        head("KT", e, "top1", recs, "top1", "0.0001", count=frac(recs, "top1"))
        head("KT", e, "tied", recs, "tied", "0.0001", count=frac(recs, "tied"))
        head("KT", e, "regret", recs, "regret", "0.0001")
        orecs = [{"group": t, "rf": o[f"{e}_frozen"], "gap": o[f"{e}_frozen"] - o[f"{e}_tuned"]}
                 for t, o in sorted(kt["oracle"].items())]
        head("KT", e, "rho_frozen", orecs, "rf", "0.0001", True)
        head("KT", e, "gap_frozen_minus_tuned", orecs, "gap", "0.0001", True)
    for name in PROXIES:
        head("KT", name, "rho_tuned", kt["est"][name], "rho", "0.0001", True)
    orecs = list(kt["oracle"].values())
    head("KT", "oracle", "rho_tuned", orecs, "rho", "0.0001", True)
    head("KT", "oracle", "top1", orecs, "top1", "0.0001", count=frac(orecs, "top1"))
    head("KT", "oracle", "regret", orecs, "regret", "0.0001")
    for dom in ("NLP", "NLP8"):
        for e in NLP_EST:
            recs = [r for r in nlp["est"][e] if dom == "NLP" or r["group"] != EIGHT_DROP]
            head(dom, e, "rho_tuned", recs, "rho", "0.0001", True)
            head(dom, e, "top1", recs, "top1", "0.0001", count=frac(recs, "top1"))
            head(dom, e, "tied", recs, "tied", "0.0001", count=frac(recs, "tied"))
            head(dom, e, "regret", recs, "regret", "0.01")
            head(dom, e, "rho_frozen", recs, "rho_frozen", "0.0001", True)
            head(dom, e, "top1_frozen", recs, "top1_frozen", "0.0001",
                 count=frac(recs, "top1_frozen"))
            head(dom, e, "regret_frozen", recs, "regret_frozen", "0.01")
            head(dom, e, "gap_frozen_minus_tuned", recs, "gap", "0.0001", True)
        orecs = [o for s, o in sorted(nlp["oracle"].items())
                 if dom == "NLP" or s[0] != EIGHT_DROP]
        head(dom, "oracle", "rho_tuned", orecs, "rho", "0.0001", True)
        head(dom, "oracle", "top1", orecs, "top1", "0.0001", count=frac(orecs, "top1"))
        head(dom, "oracle", "regret", orecs, "regret", "0.01")
    L += ["", "Warning rule at epoch 3, Wilson 95% beside the task-cluster interval:", "",
          "| seed set | caught | Wilson | cluster [95% CI]; range | false alarms | Wilson | "
          "cluster [95% CI]; range |", "|---|---|---|---|---|---|---|"]
    wil = {}
    for name in nlp_sets:
        recs = sets[name]
        for r in recs:
            r["c3"] = int(r["f3"]) if r["y"] else NAN
            r["a3"] = int(r["f3"]) if not r["y"] else NAN
        tp, pos = sum(bool(r["f3"] and r["y"]) for r in recs), sum(r["y"] for r in recs)
        fp = sum(bool(r["f3"] and not r["y"]) for r in recs)
        neg = len(recs) - pos
        sc, sa = summarize(recs, "c3"), summarize(recs, "a3")
        put("D2", "NLP", f"warning {name}", "catch_rate_e3", sc)
        put("D2", "NLP", f"warning {name}", "false_alarm_rate_e3", sa)
        wc, wa = wilson(tp, pos), wilson(fp, neg)
        wil[name] = (f"{tp}/{pos} [{q(100 * wc[0], '1')}%, {q(100 * wc[1], '1')}%] | "
                     f"{fp}/{neg} [{q(100 * wa[0], '1')}%, {q(100 * wa[1], '1')}%]")
        L.append(f"| {name} | {tp}/{pos} | {q(wc[0], '0.01')} to {q(wc[1], '0.01')} | "
                 f"{cell(sc, '0.01')} | {fp}/{neg} | {q(wa[0], '0.01')} to {q(wa[1], '0.01')} | "
                 f"{cell(sa, '0.01')} |")
    if pinned:
        if wil.get("42,1,2") != WILSON_1216:
            sys.exit(f"ABORT: Wilson intervals {wil.get('42,1,2')} differ from 12.16")
        checks.append(f"12.16 Wilson, epoch 3: {WILSON_1216}")

    L += ["", "## D3. Which failure target is robust", "",
          "| target | H-score picks (seeds 1, 2, 42) | mean regret | ratio to seed SD | best "
          "ahead | frozen reference pick | its regret | learner bootstrap, test (RESULTS.md) | "
          "reading |", "|---|---|---|---|---|---|---|---|---|"]
    d3 = {}
    for t in FAILS:
        hs = sorted((r for r in d1[("KT", "hscore")] if r["group"] == t), key=lambda r: r["seed"])
        who, quote = D3_QUOTES[t]
        diff, lo, hi = quoted_interval(quote)
        wins = hs[0]["wins"] if hs else 0
        label, why = d3_label(lo, hi, wins, hs[0]["seeds"] if hs else 6)
        d3[t] = (label, why, diff, lo, hi, wins)
        o = kt["oracle"][t]
        L.append(f"| {t} | {', '.join(r['choice'] for r in hs) or 'none wrong'} | "
                 f"{q(st.mean(r['regret'] for r in hs)) if hs else '0'} | "
                 f"{', '.join(q(r['ratio'], '0.01') for r in hs)} | {wins}/6 | {o['pick']} | "
                 f"{q(o['regret'])} | {who} {q(diff, '0.0001', True)} "
                 f"[{q(lo, '0.0001', True)}, {q(hi, '0.0001', True)}] | {label} ({why}) |")
    sent = []
    for t in FAILS:
        label, why, diff, lo, hi, wins = d3[t]
        who = D3_QUOTES[t][0]
        rng = f"{q(lo, '0.0001', True)} to {q(hi, '0.0001', True)}"
        if label == "robust failure":
            tail = (f", although the lower bound is below the {KT_MARGIN} AUC tie margin"
                    if lo < KT_MARGIN else "")
            sent.append(f"{NAMES[t]} is the robust failure: {who} leads the own encoder on "
                        f"{wins} of 6 fine-tuning seeds and by {q(diff, '0.0001', True)} AUC "
                        f"across resampled test learners (95% interval {rng}){tail}.")
        else:
            sent.append(f"{NAMES[t]} is a near-tie ({why}: {who} {q(diff, '0.0001', True)}, "
                        f"95% interval {rng}, ahead on {wins} of 6 seeds), and the frozen "
                        "reference selector's miss there is the same near-tie.")
    L += ["", "Suggested sentence (wording rule of the design): " + " ".join(sent)]

    L += ["", "## D4. The warning signal as a detector, toned down", "",
          "Post hoc and exploratory (12.20, 12.32). Recomputed with analysis/warning_metrics.py; "
          "with the pinned inputs every detector and coverage row equals the 12.20 files.", "",
          "| data | signal | base rate | precision | AUROC [95% CI] |", "|---|---|---|---|---|"]
    for r in det:
        prec = r["precision"]
        L.append(f"| {r['data']} | {r['signal']} | {q(r['prevalence'], '0.01')} | "
                 f"{q(prec, '0.01') if isinstance(prec, float) else '--'} | "
                 f"{q(r['auroc'], '0.01')} [{q(r['auroc_lo'], '0.01')}, "
                 f"{q(r['auroc_hi'], '0.01')}] |")
    L += ["", "Matched coverage: paired differences in mean regret, recomputed in every resample "
          "(following every recommendation is the chance comparison).", "",
          "| data | epoch | followed | always | rule | margin, same number | rule minus always "
          "[95% CI]; range | rule minus margin [95% CI]; range |",
          "|---|---|---|---|---|---|---|---|"]
    d4 = {}
    for name, recs in sets.items():
        p = "0.0001" if name == "StudentBERT" else "0.01"
        for k in EPOCHS:
            fol = [r for r in recs if not r[f"f{k}"]]
            top = sorted(recs, key=lambda r: (r["frozen"], r["id"]))[:len(fol)]
            sa, sm = summarize(recs, k, cov_metric("always")), summarize(recs, k,
                                                                         cov_metric("margin"))
            put("D4", name, f"epoch {k}", "rule_minus_always", sa)
            put("D4", name, f"epoch {k}", "rule_minus_margin", sm)
            d4[(name, k)] = (sa, sm, len(fol))
            L.append(f"| {name} | {k} | {len(fol)}/{len(recs)} | "
                     f"{q(st.mean(r['regret'] for r in recs), p)} | "
                     f"{q(st.mean(r['regret'] for r in fol), p) if fol else 'nan'} | "
                     f"{q(st.mean(r['regret'] for r in top), p) if top else 'nan'} | "
                     f"{cell(sa, p, True)} | {cell(sm, p, True)} |")
    chance = all(r["auroc_lo"] <= 0.5 <= r["auroc_hi"] for r in det
                 if r["data"] != "StudentBERT" and r["signal"].startswith("epoch"))
    pr = next(r for r in det if r["data"] == POOL and r["signal"] == "epoch 3")
    sa, sm, nfol = d4[(POOL, 3)]
    auc = (f"{q(pr['auroc'], '0.01')}, 95% interval {q(pr['auroc_lo'], '0.01')} to "
           f"{q(pr['auroc_hi'], '0.01')}")
    lead = ("The early signal does not separate overtaken recommendations significantly better "
            f"than chance in our sample (pooled AUROC after three epochs {auc}); " if chance else
            f"The early signal's pooled AUROC after three epochs is {auc}; ")
    L += ["", "Suggested sentence (wording rule of the design): " + lead
          + f"the recommendations it lets through ({nfol} of {len(sets[POOL])}) carry "
          + compare(sa, "following every recommendation") + " and "
          + compare(sm, "an equal number chosen by frozen margin") + "."]

    L += ["", "## D5. Why the short proxy ranks poorly while the warning rule works", "",
          "Budgets: the proxy (scripts/fewshot_proxy.py) fine-tunes on 50 or 200 learners of the "
          "training split for 5 epochs under its own warm-up and decay schedule and is scored by "
          "its best epoch on 100 other training learners; the rule reads validation AUC after "
          "epochs 1 to 3 of the full fine-tune (N=3000, or the whole training split on the five "
          "smaller targets) under the 20-epoch schedule. Data size, epochs and schedule differ "
          "together, so this comparison cannot say which of them matters; and the rule answers a "
          "narrower question (keep one pick or not) than ranking all candidates.", "",
          "| ranking from | rho [95% CI]; range | top-1 | regret [95% CI]; range |",
          "|---|---|---|---|"]
    sources = [(n, kt["est"][n]) for n in PROXIES] + [(f"validation, epoch {k}", early[k])
                                                      for k in EPOCHS]
    for label, recs in sources:
        sr, sg = summarize(recs, "rho"), summarize(recs, "regret")
        put("D5", "KT", label, "rho", sr)
        put("D5", "KT", label, "regret", sg)
        L.append(f"| {label} | {cell(sr, '0.0001', True)} | {frac(recs, 'top1')} | "
                 f"{cell(sg, '0.0001')} |")
    sb = sets["StudentBERT"]
    L += ["", "The rule's own question on StudentBERT (does H-score's pick still lead at epoch k): "
          + "; ".join(f"epoch {k}: caught {sum(bool(r[f'f{k}'] and r['y']) for r in sb)} of "
                      f"{sum(r['y'] for r in sb)} overtaken, false alarms "
                      f"{sum(bool(r[f'f{k}'] and not r['y']) for r in sb)} of "
                      f"{sum(not r['y'] for r in sb)}" for k in EPOCHS) + "."]

    L += ["", "## E3. Pre-specified against exploratory analyses (Paper B sections)", "",
          "Classes as fixed in the design; each row's evidence occurs exactly once in RESULTS.md.",
          "", "| section | part | class | pre-specified | evidence in RESULTS.md |",
          "|---|---|---|---|---|"]
    L += [f"| {s} | {part} | {cls} | {pre} | \"{quote}\" |" for s, part, cls, pre, quote in E3]

    L += ["", "## F1. Shift and estimation parts of each estimator's regret (provisional)", "",
          "Shift: the frozen reference selector's regret (KT logistic readout of 12.10; NLP "
          "published frozen means). Estimation: total minus shift. Normalized: divided by the "
          "regret of a random pick over the same candidates. Parts rounded separately need not "
          "add to the rounded total. Sections A1 and A2 of the task list were not received.", "",
          "| domain | estimator | part | raw [95% CI]; range | normalized [95% CI]; range |",
          "|---|---|---|---|---|"]
    targets, gold, best = kt["targets"], kt["gold"], kt["best"]
    kt_rand = {t: gold[t][best[t]] - st.mean(gold[t].values()) for t in targets}
    bars = []
    variants = ([("KT", e, "regret") for e in KT_EST] + [("NLP", e, "regret") for e in NLP_EST]
                + [("NLP8", e, "regret") for e in NLP_EST]
                + [("KT", e, "regret_tie0") for e in KT_EST]
                + [("NLP", e, "regret_tie0") for e in NLP_EST])
    for dom, e, key in variants:
        if dom == "KT":
            tot = {t: st.mean(r[key] for r in kt["est"][e] if r["group"] == t) for t in targets}
            recs = f1_records(tot, {t: kt["oracle"][t][key] for t in targets}, kt_rand,
                              {t: t for t in targets})
            p = "0.0001"
        else:
            use = [s for s in nlp["settings"] if dom == "NLP" or s[0] != EIGHT_DROP]
            tot = {s: st.mean(r[key] for r in nlp["est"][e] if r["setting"] == s) for s in use}
            recs = f1_records(tot, {s: nlp["oracle"][s][key] for s in use}, nlp["rand"],
                              {s: s[0] for s in use})
            p = "0.01"
        tag = "" if key == "regret" else ", ties as zero"
        res = {}
        for part in ("total", "shift", "est"):
            sr, sn = summarize(recs, part), summarize(recs, part, m_ratio(part, "rand"))
            put("F1", dom, e + tag, part, sr)
            put("F1", dom, e + tag, part + "_normalized", sn)
            res[part] = sn["value"]
            L.append(f"| {dom} | {e}{tag} | {part} | {cell(sr, p, part == 'est')} | "
                     f"{cell(sn, '0.01', part == 'est')} |")
        if key == "regret" and dom != "NLP8":
            bars.append({"label": f"{dom} {'H-score' if e == 'hscore' else 'LogME'}",
                         "shift": res["shift"], "est": res["est"]})
        if dom == "KT" and key == "regret":
            L.append(f"| KT | {e} | per target (shift, estimation) | "
                     + "; ".join(f"{r['unit']} {q(r['shift'], '0.000001')}, "
                                 f"{q(r['est'], '0.000001', True)}" for r in recs) + " | |")
    L += ["", f"Random-pick regret: KT {q(st.mean(kt_rand.values()))} AUC, NLP "
          f"{q(st.mean(nlp['rand'].values()), '0.01')} points (10 settings). The frozen "
          "references differ between domains (logistic readout on KT, published frozen results "
          "on NLP; E2)."]

    out = Path(a.out)
    tp = out.with_name(out.name + ".tsv")
    with tp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    files = [tp] + ([] if a.no_figure else figure(bars, out))
    L += ["", "Files: " + ", ".join(f"{f.name} {md5(f)}" for f in files) + "."]
    if checks:
        L += ["", "Reproduction checks passed: " + "; ".join(checks) + "."]
    rp = out.with_name(out.name + "_report.md")
    rp.write_text("\n".join(L) + "\n")
    print(f"wrote {rp.name} md5 {md5(rp)}; {len(checks)} reproduction checks passed")


if __name__ == "__main__":
    main()
