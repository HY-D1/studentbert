from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import difflib
import hashlib
import io
import json
import math
import re
import statistics as st
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from analysis import crosscheck_20261208_paperB as xb
from analysis import crosscheck_20261208_paperC as xc
from analysis import evaluate_estimators as ee
from analysis import nlp_budget_extension as nbe
from analysis import noise_floor as nf
from analysis import prior_informed_halving as pih
from analysis import qt_diagnostics as qd
from analysis import qt_model_level as qml
from analysis import qt_reversal as qr
from analysis import regret_compute as rc
from analysis import selective_trust as stl
from analysis import similarity_baseline as sim
from src.rounding import round_half_up

ROOT = Path(__file__).resolve().parents[1]
SELF = "analysis/hscore_regularized_correction.py"
CODE = "/projects/algl/dai.hany/studentbert/code"
BF = CODE + "/benchmark_final"
QT = "/projects/algl/dai.hany/quicktune"
T4 = "/projects/algl/dai.hany/task4"
TARGETS = ("algebra2005", "algebra2006", "assist2009", "assist2017", "bridge2006", "ednet",
           "junyi")
KT_SHRUNK, KT_PLAIN, QT_SHRUNK = "hscore_shrunk_kt_causal", "hscore_kt_causal", "hscore_shrunk"
KT_COUNT, QT_COUNT = 168, 2022
MARGIN, BOOTS = 0.001, 20000
MODULES = {
    "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314",
    "analysis/crosscheck_20261208_paperB.py": "ee42ec70ba7abd622e26b93d8e39fa2f",
    "analysis/crosscheck_20261208_paperC.py": "98bf5aafc7ca8e36ed2f8aa8b0e34a67",
    "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
    "analysis/frozen_gold_report.py": "4c699da2ebdd7d315c0c0f6e23b31016",
    "analysis/inventory_runs.py": "f8db80af74487c9aafe8890bdf2149fc",
    "analysis/kt_finetune_cost.py": "f0470c7cd0b60990e8955bb9439d846d",
    "analysis/lodo_regime.py": "0ad19e0fe300e5abf29e205df9d529bf",
    "analysis/nlp_budget_extension.py": "39d08a0959e4f99f5c01510912b2b840",
    "analysis/noise_floor.py": "fcc5c16b485fc061a04ff43599851224",
    "analysis/paired_bootstrap_objective.py": "c5949e51867c7a6f0450bc52f46a1338",
    "analysis/paperB_a1a2_reference.py": "6dbc8f4225ad98685531fc5c2704a20f",
    "analysis/paperB_c2_racing.py": "996d64eb9904784b4bcb3e29c18a8199",
    "analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
    "analysis/prior_informed_halving.py": "9e8f31704210e0ef6bf2e8fe6c171200",
    "analysis/qt_diagnostics.py": "8bb9857c7a93b2825c300085d902a585",
    "analysis/qt_model_level.py": "498ccccb5d9ed6de7a71417d1a1c40b2",
    "analysis/qt_reversal.py": "1877ad66cf8d54f28fddf358aa9c2791",
    "analysis/qt_score.py": "3ace18aa5aee44106002d00f7a78defb",
    "analysis/regret_compute.py": "fd4288700ffd9af74fe92911371935ae",
    "analysis/reversal_table.py": "6f56ff64bd2bc6b86637c4a8eb464b51",
    "analysis/selective_trust.py": "561f9d471f9df4686c35bf6f5c7129a0",
    "analysis/similarity_baseline.py": "f962ba559aedebcb69eeab0cbe508809",
    "analysis/task4_ceiling.py": "b6c823404ae81070a38f398e326753ca",
    "analysis/task4_evaluate.py": "bcb74e0ded1b80212dba8e2a3b9d71b5",
    "analysis/trajectory_analysis.py": "4e524cb49c5da4fead0aea6ffa0417ac",
    "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb",
    "src/estimators/hscore.py": "a52aeac0e6fe032547ce04535dd3492a",
    "src/estimators/hscore_regularized.py": "e2f7155ca658f51294ad02466f21bd0b",
    "src/rounding.py": "e1e87995288c37c6fe896e7fc2b28085",
    "tools/compare_ft_epochs.py": "16fbc8a6b27de3bec529729e1dec032e",
}
TASK2 = {"algebra2005": "268ff75c4c59a23b2fa4d9bcc85b60aa",
         "algebra2006": "d0f758940ee42bfdd8275e00ff12fe49",
         "assist2009": "5823dd2999f96921409b9cce5272d924",
         "assist2017": "f8a29e8c85e022e3306350ee159e31ff",
         "bridge2006": "38235d16b5d18d72d97bb9d8b9a9a0e0",
         "ednet": "59096f8a8941896c18ca60515ffdd9f2",
         "junyi": "bc1af53d5d042f25d57057952795dad0"}
INPUTS = {"executions": "92a3e5250b50727f911fe6f09d4b225b",
          "gold_cells": "3e89bb7b7c644ec0c19d95655214c1a7",
          "estimators_summary": "a82f6da1cd995a4d13fd4c6a825969a6",
          "estimators_cells": "3a69311ffa9b0d90befdb7287f4ce632",
          "similarity_summary": "14ef5a915ca203eed44649da767ec66d",
          "similarity_cells": "f1ca3ab393d465df3dab7ef8c6d28ddd",
          "trajectories": "e93329cbc69ae8a3af843c544d43793b",
          "pairs": "8f57558d142869b3e34a35ad18d095f7",
          "qt_scores": "b7f48f2f5c6ee9c45ce17201a6d2f9ea",
          "qt_extract_log": "50ea8a9ba8fd20713c25211fd30c6f8e",
          "qt_model_level": "a83777a3aebb5a13c9a2659f5acf6223",
          "qt_diagnostics_log": "2507c1726127b85679ed7d9729214224"}
RESULTS_PREFIX = (817797, "527e8d889d216a2f8c19fe5f6c9c0572")
NLP_HEADS = ("d023dd9346eb1020afa11d1dacbaf579", "9123ad27c17496af7f5f51cdb1987bc1",
             "9bad0afce43c426c8105473a6b8f918c")
NLP_SCORES = ("9dfe5d930681ec04d79cb52c149bbc4e", "20c403eb43ade91bac987af41538299e",
              "34ef47d06f1e7d155c585547a51f9220")
QT_MICRO = ("unnormalized_args_table.csv", "eval_top1.json", "train_time.json", "eval_time.json")
REPRO = {"qt_reversal.tsv": "9fc1b8f63f4978e6b9728edc2d02a1cf",
         "qt_reversal_report.md": "5b6c386718ae4818c81be9eb4410bf48",
         "regret_compute.tsv": "d77242c6243450571be358a5661c5ca6",
         "regret_compute_report.md": "fe8155d94f0d79572f9df5af382f7908",
         "selective_trust.tsv": "afde26b12e7cf0a30472b35febc94e65",
         "selective_trust_report.md": "6d8abb21cfb3fea5ea23b1c9bd3a7ee3",
         "nlp_budget_extension.tsv": "adb591aa86fbaed5a606da575b2c288f",
         "nlp_budget_extension_references.tsv": "2e655e0112e3d896d70a75f36579b0e0",
         "nlp_budget_extension_report.md": "6737d85651b7bedb453967c3674e1333",
         "noise_floor.tsv": "39a48176dd549371d5b56cd89a781834",
         "noise_floor_report.md": "c0b276810b4dfd6c3fc7ca05e9c996fc",
         "prior_informed_halving_r3.tsv": "5a9ce3dccc911e96524e3c2cc692d9c9",
         "prior_informed_halving_r3_report.md": "58c6ea7833538d026259e1f9b4d1f1d9"}
PC5 = {"C4": ("25.62", Fraction(205, 8)), "C5": ("25.62", Fraction(205, 8)),
       "C6": ("25.62", Fraction(205, 8)), "C8": ("23.62", Fraction(189, 8)),
       "C9": ("0.62", Fraction(5, 8)), "C10": ("0.62", Fraction(5, 8))}
KT_X = ("### 15.1 ",)
QT_X = ("### 12.31 ", "### 15.2 ", "#### F4.", "### 15.7 ")
TABLES = (("12.3 (pretrained and practical views)", ("KT pretrained", "KT practical"),
           ("### 12.3 ", *KT_X)),
          ("12.7 foreign-source view", ("KT foreign",), ("### 12.7 ", *KT_X)),
          ("15.1 PB-1 negative picks", ("KT pretrained", "KT practical", "KT foreign"), KT_X),
          ("12.25 estimators and warning rule", ("Quick-Tune rule A",), ("### 12.25 ", *QT_X)),
          ("12.25 post-hoc diagnostic", ("Quick-Tune rule A",), ("### 12.25 ", *QT_X)),
          ("12.26 raw rows", ("Quick-Tune decisions",), ("### 12.26 ", *QT_X)),
          ("12.27 Quick-Tune block", ("Quick-Tune decisions",), ("### 12.27 ", *QT_X)),
          ("12.28", ("Quick-Tune decisions",), ("### 12.28 ", *QT_X)),
          ("12.29 item 5", ("Quick-Tune decisions",), ("### 12.29 ", *QT_X)),
          ("12.30 Quick-Tune block", ("Quick-Tune decisions",), ("### 12.30 ", *QT_X)),
          ("12.34 Quick-Tune block", ("Quick-Tune decisions",), ("### 12.34 ", *QT_X)),
          ("15.2 PC-5 cells C4 to C6, C8 to C10", ("Quick-Tune rule A", "Quick-Tune decisions"),
           QT_X))
LISTED = ("12.3", "12.7", "15.1", "12.26")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?(?:/\d+)?")
IV = re.compile(r"\[([+-]?\d+(?:\.\d+)?), ([+-]?\d+(?:\.\d+)?)\]")
HEX = re.compile(r"\b[0-9a-f]{32}\b")


def md5(p: Path) -> str:
    if not p.is_file():
        sys.exit(f"ABORT: {p} does not exist")
    return hashlib.md5(p.read_bytes()).hexdigest()


def pin(p: Path, want: str, what: str) -> str:
    h = md5(p)
    if h != want:
        sys.exit(f"ABORT: {what}: {p} md5 {h}, expected {want}")
    return f"{p} {h}"


def check_code() -> list[str]:
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if name.split(".")[0] not in ("analysis", "src", "tools") or not f:
            continue
        rel = Path(f).resolve().relative_to(ROOT).as_posix()
        if rel.endswith("__init__.py") or rel == SELF:
            continue
        if rel not in MODULES:
            sys.exit(f"ABORT: {rel} is imported but not pinned")
    return [pin(ROOT / rel, want, "code") for rel, want in MODULES.items()] + [
        f"{ROOT / SELF} {md5(ROOT / SELF)} (this script)"]


def pin_prefix(p: Path, size: int, want: str) -> str:
    h = md5(p)
    got = hashlib.md5(p.read_bytes()[:size]).hexdigest()
    if got != want:
        sys.exit(f"ABORT: {p}: first {size} bytes md5 {got}, expected {want} (a section was "
                 "changed or inserted before the end; quoted line numbers would not hold)")
    return f"{p} {h} (first {size} bytes {got})"


def check_123(rec: str, res: list[str]) -> str:
    text = " ".join(ln for _, ln in section(res, "### 12.3 ") if not ln.startswith("|"))
    same, *rest = rec.split(": ", 1)[1].split("; ")[:5]
    k, n = same.rsplit(" ", 1)[1].split("/")
    want = [f"in all {n} rankings" if k == n else same, *rest]
    miss = [w for w in want if w not in text]
    if miss:
        sys.exit(f"ABORT: reproduction failed: 12.3 text lacks {miss} (from: {rec})")
    return "12.3 pretrained-view values equal the 12.3 text"


def tsv(p: Path) -> list[dict]:
    return list(csv.DictReader(Path(p).read_text().splitlines(), delimiter="\t"))


def regularize(score: float, alpha: float) -> float:
    return (1.0 - alpha) * score


def alpha_of(r: dict) -> float:
    box = r.get("uncertainty_signals") if "uncertainty_signals" in r else r.get("info")
    if not isinstance(box, dict) or "shrinkage" not in box:
        sys.exit(f"ABORT: {where(r)}: no stored shrinkage")
    return box["shrinkage"]


def where(r: dict) -> str:
    return (f"{r.get('target', r.get('task'))} seed {r.get('seed')} "
            f"{r.get('candidate', r.get('model'))} {r.get('estimator')}")


def finite(x) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


def check_alpha(recs: list[dict], expected: int) -> int:
    if len(recs) != expected:
        sys.exit(f"ABORT: {len(recs)} shrunk records, expected {expected}")
    ones = 0
    for r in recs:
        a = alpha_of(r)
        if not finite(a) or not 0 <= a <= 1:
            sys.exit(f"ABORT: {where(r)}: shrinkage {a!r} is not finite in [0, 1]")
        if not finite(r["score"]):
            sys.exit(f"ABORT: {where(r)}: score {r['score']!r} is not finite")
        ones += a == 1
    return ones


def shrunk(paths: list[Path], est: str) -> list[dict]:
    return [r for p in paths for r in map(json.loads, p.read_text().splitlines())
            if r["estimator"] == est]


def convert(src: Path, dst: Path, est: str) -> int:
    if dst.exists():
        sys.exit(f"ABORT: {dst} exists; refusing to overwrite")
    out, n = [], 0
    for line in src.read_text().splitlines():
        r = json.loads(line)
        if r["estimator"] == est:
            if json.dumps(r) != line:
                sys.exit(f"ABORT: {src}: {where(r)} does not re-serialize to its stored line")
            line = json.dumps({**r, "score": regularize(r["score"], alpha_of(r))})
            n += 1
        out.append(line)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out) + "\n")
    return n


def top1(scores: dict) -> str:
    return min(scores, key=lambda c: (-scores[c], c))


def order_stats(rankings: list[dict]) -> dict:
    changes, rhos, spreads = 0, [], []
    for rk in rankings:
        a = {c: v[0] for c, v in rk.items()}
        b = {c: regularize(*v) for c, v in rk.items()}
        changes += top1(a) != top1(b)
        rhos.append(ee.spearman(a, b))
        al = [v[1] for v in rk.values()]
        spreads.append(max(al) - min(al))
    ok = [x for x in rhos if not math.isnan(x)]
    return {"n": len(rankings), "top1_changes": changes,
            "rho_mean": st.mean(ok) if ok else math.nan, "rho_min": min(ok) if ok else math.nan,
            "below_1": sum(x < 1 for x in ok), "undefined": len(rhos) - len(ok),
            "spread_median": st.median(spreads), "spread_max": max(spreads)}


def kt_rankings(paths: list[Path]) -> dict[str, list[dict]]:
    by: dict = collections.defaultdict(dict)
    for r in shrunk(paths, KT_SHRUNK):
        m = ee.CKPT.match(r["candidate"])
        if r["candidate"] != "scratch" and not m:
            sys.exit(f"ABORT: {where(r)}: unknown candidate name")
        c = "scratch" if r["candidate"] == "scratch" else f"src:{m.group(1)}"
        by[(r["target"], r["seed"])][c] = (r["score"], alpha_of(r))
    out: dict = {"KT pretrained": [], "KT practical": [], "KT foreign": []}
    for (t, _), rk in sorted(by.items()):
        out["KT practical"].append(rk)
        out["KT pretrained"].append({c: v for c, v in rk.items() if c != "scratch"})
        out["KT foreign"].append({c: v for c, v in rk.items() if c not in ("scratch", f"src:{t}")})
    return out


def qt_rankings(a: argparse.Namespace) -> dict[str, list[dict]]:
    sc = {(r["task"], r["seed"], r["model"]): (r["score"], alpha_of(r))
          for r in shrunk([Path(a.qt_scores)], QT_SHRUNK)}
    rule_a: dict = collections.defaultdict(set)
    for r in tsv(Path(a.trajectories)):
        if r["benchmark"] == "quicktune_micro":
            rule_a[r["target"].rsplit("/", 1)[1]].add(r["candidate"])
    ds, _ = rc.quicktune(Path(a.quicktune), Path(a.qt_scores), Path(a.qt_extract_log))
    keys = [(t, s, sorted(ms)) for t, ms in sorted(rule_a.items()) for s in (42, 1, 2)]
    keys2 = [(d.cluster, int(d.key.split("/")[1]), d.cands) for d in ds]
    out = {}
    for name, ks in (("Quick-Tune rule A", keys), ("Quick-Tune decisions", keys2)):
        miss = [(t, s, m) for t, s, ms in ks for m in ms if (t, s, m) not in sc]
        if miss:
            sys.exit(f"ABORT: {name}: no shrunk record for {miss[:3]}")
        out[name] = [{m: sc[(t, s, m)] for m in ms} for t, s, ms in ks]
    return out


def kt_eval(executions: Path, paths: list[Path], prefix: Path, margin: float,
            boots: int) -> dict:
    cells, _ = ee.load_gold(str(executions))
    stats, views, rows = {}, {}, []
    for (est, tgt, budget), by_seed in ee.logme_scores([str(p) for p in paths]).items():
        cell = ("B", tgt, budget)
        if cell not in cells or len(cells[cell]) < 2:
            continue
        if cell not in stats:
            stats[cell] = ee.annotate(cells[cell], margin, boots)
        s = stats[cell]
        for seed, cand in by_seed.items():
            sc = {c: v[0] for c, v in cand.items()}
            cost = {"extract_s": st.mean(v[1]["feature_extraction_time"] for v in cand.values()),
                    "score_s": st.mean(v[1]["scoring_time"] for v in cand.values()),
                    "peak_mb": max(v[1]["peak_memory_mb"] or 0 for v in cand.values())}
            for view in ("pretrained", "practical"):
                cands = [c for c in s if view == "practical" or c != "scratch"]
                keep = {c: v for c, v in sc.items() if c in cands}
                if (view == "practical" and "scratch" not in keep) or not keep or len(cands) < 2:
                    continue
                vkey = (cell, frozenset(cands))
                if vkey not in views:
                    views[vkey] = ee.annotate({c: cells[cell][c] for c in cands}, margin, boots)
                rows.append({"estimator": est, "track": "B", "target": tgt, "budget": budget,
                             "seed": seed, "view": view,
                             **ee.judge(keep, views[vkey], s, margin, True), "_scores": keep,
                             **cost})
    by = collections.defaultdict(list)
    for r in rows:
        if r["seed"] != "-" and "rho" in r:
            by[(r["estimator"], r["track"], r["target"], r["budget"], r["view"])].append(
                r["_scores"])
    stab = []
    for (est, _t, tgt, _b, view), orders in by.items():
        if len(orders) < 2:
            continue
        common = sorted(set.intersection(*(set(o) for o in orders)))
        taus = [ee.kendall_tau_b([x[c] for c in common], [y[c] for c in common])
                for i, x in enumerate(orders) for y in orders[i + 1:]]
        stab.append({"estimator": est, "target": tgt, "view": view, "seed_tau_mean": st.mean(taus)})
    cols = ["estimator", "track", "target", "budget", "seed", "view", "choice", "top1",
            "equivalent", "regret", "norm_regret", "negative_choice", "coverage", "rho", "tau",
            "pair_acc_decisive", "n_decisive", "extract_s", "score_s", "peak_mb"]
    with open(f"{prefix}_cells.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = []
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["estimator"], r["track"], r["view"])].append(r)
    for (est, track, view), rs in sorted(groups.items()):
        def m(k, rs=rs):
            v = [r[k] for r in rs if k in r and not (isinstance(r[k], float) and math.isnan(r[k]))]
            return st.mean(v) if v else ""
        stb = [s["seed_tau_mean"] for s in stab if s["estimator"] == est and s["view"] == view]
        summary.append({"estimator": est, "track": track, "view": view, "rankings": len(rs),
                        "targets": len({(r["target"], r["budget"]) for r in rs}),
                        "rho": m("rho"), "tau": m("tau"),
                        "pair_acc_decisive": m("pair_acc_decisive"),
                        "top1": sum(r["top1"] for r in rs),
                        "equivalent": sum(r["equivalent"] for r in rs),
                        "mean_regret": m("regret"), "max_regret": max(r["regret"] for r in rs),
                        "negative_choices": sum(r["negative_choice"] for r in rs),
                        "seed_stability_tau": st.mean(stb) if stb else "",
                        "extract_s": m("extract_s"), "score_s": m("score_s")})
    with open(f"{prefix}_summary.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    return stats


def same_rows(mine: Path, recorded: Path, keys: tuple, ests: tuple, what: str) -> int:
    a = {tuple(r[k] for k in keys): r for r in tsv(mine) if r["estimator"] in ests}
    b = {tuple(r[k] for k in keys): r for r in tsv(recorded) if r["estimator"] in ests}
    if not b or a != b:
        bad = sorted(set(a) ^ set(b)) or [k for k in a if a[k] != b[k]]
        sys.exit(f"ABORT: reproduction failed: {what}: rows differ from {recorded}, e.g. {bad[:3]}")
    return len(a)


def sgn(s: str) -> str:
    return s if s.startswith("-") else f"+{s}"


def kt_lines(prefix: Path, sprefix: Path, ev: dict, bd: dict) -> dict[str, list[str]]:
    summ = {(r["estimator"], r["view"]): r for r in tsv(Path(f"{prefix}_summary.tsv"))}
    cells = {(r["estimator"], r["target"], r["budget"], r["seed"], r["view"]): r["choice"]
             for r in tsv(Path(f"{prefix}_cells.tsv"))}
    out: dict = {"12.3": [], "12.7": [], "15.1": []}
    for view in ("pretrained", "practical"):
        s, n = summ[(KT_SHRUNK, view)], summ[(KT_SHRUNK, view)]["rankings"]
        same = sum(c == cells[(KT_PLAIN, *k[1:])] for k, c in cells.items()
                   if k[0] == KT_SHRUNK and k[4] == view)
        out["12.3"].append(
            f"{view} view: same pick as hscore_kt_causal {same}/{n}; rho {sgn(ee.q4(s['rho']))}; "
            f"top-1 {s['top1']}/{n}; tied with best {s['equivalent']}/{n}; regret "
            f"{ee.q4(s['mean_regret'])} / {ee.q4(s['max_regret'])}; negative picks "
            f"{s['negative_choices']}")
    f = {r["estimator"]: r for r in tsv(Path(f"{sprefix}_summary.tsv"))}[KT_SHRUNK]
    rs = [r for r in tsv(Path(f"{sprefix}_cells.tsv")) if r["estimator"] == KT_SHRUNK]
    top = max(float(r["regret"]) for r in rs)
    out["12.7"] += [
        f"| {KT_SHRUNK} | {f['rankings']} | {sgn(sim.fmt(float(f['rho'])))} | "
        f"{f['top1']}/{f['rankings']} | {f['equivalent']}/{f['rankings']} | "
        f"{sim.fmt(float(f['mean_regret']))} / {sim.fmt(float(f['max_regret']))} | "
        f"{f['negative_choices']} |",
        f"foreign-view maximum regret {sim.fmt(top)}: " + "; ".join(
            f"{r['target']} seed {r['seed']} picks {r['choice']}" for r in rs
            if float(r["regret"]) == top)]
    for name, p in (("estimators_cells.tsv", Path(f"{prefix}_cells.tsv")),
                    ("similarity_cells.tsv", Path(f"{sprefix}_cells.tsv"))):
        cnt = xb.count_negatives([r for r in xb.b3000_rows(p) if r["estimator"] == KT_SHRUNK],
                                 ev, bd)
        out["15.1"] += [f"| {name} | {est} | {view} | {v[0]} | {v[1]} | {v[2]} | {v[3]} | "
                        f"{'yes' if v[2] != v[3] else ''} |" for (est, view), v in sorted(cnt.items())]
    return out


def signs(stats: dict, gold: Path) -> tuple[dict, dict]:
    g = {(r["track"], r["target"], r["budget"], r["candidate"]): r["transfer_sign"]
         for r in tsv(gold)}
    ev, bd = {}, {}
    for t in TARGETS:
        cell = stats.get(("B", t, "n3000"))
        if cell is None:
            sys.exit(f"ABORT: no Track B n3000 cell for {t}")
        for c, r in cell.items():
            if ("B", t, "n3000", c) not in g:
                sys.exit(f"ABORT: gold_cells.tsv has no row B {t} n3000 {c}")
            ev[(t, c)], bd[(t, c)] = r["transfer_sign"], g[("B", t, "n3000", c)]
    return ev, bd


def run_kt(a: argparse.Namespace, paths: list[Path], out: Path) -> dict[str, list[str]]:
    stats = kt_eval(Path(a.executions), paths, out / "estimators", MARGIN, BOOTS)
    call(sim.main, ["--executions", a.executions, "--scores", *map(str, paths), "--margin",
                    str(MARGIN), "--boots", str(BOOTS), "--out", str(out / "similarity")],
         out / "logs" / "similarity_baseline.log")
    ev, bd = signs(stats, Path(a.gold_cells))
    return kt_lines(out / "estimators", out / "similarity", ev, bd)


def call(fn, argv: list[str], log: Path) -> None:
    with open(log, "w") as fh, contextlib.redirect_stdout(fh):
        fn(argv)


@contextlib.contextmanager
def converted_pins(name: str, h: str, t0: dict):
    pins, was = dict(stl.PINS), stl.EXPECTED_T0["quicktune"]
    del stl.PINS["qt_scores.jsonl"]
    stl.PINS[name] = h
    stl.EXPECTED_T0["quicktune"] = t0
    try:
        yield
    finally:
        stl.PINS.clear()
        stl.PINS.update(pins)
        stl.EXPECTED_T0["quicktune"] = was


def abstain_rows(p: Path) -> dict:
    out = {}
    for r in tsv(p):
        if r["benchmark"] == "quicktune" and r["method"] == "warning, abstain":
            out[int(r["param"].split()[1])] = (int(r["chosen"]), f"{float(r['regret']):.2f}")
    if sorted(out) != sorted(rc.BUDGETS["quicktune"]):
        sys.exit(f"ABORT: {p}: Quick-Tune abstention rows {sorted(out)}")
    return out


def qml_raw(a: argparse.Namespace, scores: str, out: Path) -> list[str]:
    outc, _, _ = qml.outcomes(Path(a.quicktune))
    cands = collections.defaultdict(list)
    for t, m in sorted(outc):
        cands[t].append(m)
    dims = {json.loads(x)["model"]: json.loads(x)["dim"]
            for x in Path(a.qt_extract_log).read_text().splitlines()}
    raw = {}
    for line in Path(scores).read_text().splitlines():
        r = json.loads(line)
        if (r["task"], r["model"]) in outc:
            raw[(r["estimator"], r["task"], r["seed"], r["model"])] = r["score"]
    if any((qml.PRIMARY, t, qml.SEEDS[0], m) not in raw for t, m in outc):
        sys.exit("ABORT: 12.26: included models lack raw scores")
    rows = qml.summarize({"raw": raw}, outc, dims, cands)
    with (out / "qt_model_level_raw.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})

    def fmt(x: float) -> str:
        return "n/a" if math.isnan(x) else f"{x:+.2f}"
    L = []
    for o in qml.OUTCOMES:
        L += [f"outcome {o}"] + [
            f"| {r['variant']} | {r['estimator']} | {r['rankings']} | {fmt(r['spearman'])} | "
            f"{fmt(r['partial'])} | {fmt(r['score_vs_dim'])} | {r['top1']}/{r['rankings']} | "
            f"{r['regret']:.2f} |" for r in rows if r["outcome"] == o]
    return L


def pc5(a: argparse.Namespace, scores: str, out: Path) -> list[tuple]:
    final = {(r["target"].rsplit("/", 1)[1], r["candidate"]): float(r["score"])
             for r in tsv(Path(a.trajectories))
             if r["benchmark"] == "quicktune_micro" and r["epoch"] == "50"}
    best: dict = {}
    for (t, _), v in final.items():
        best[t] = max(best.get(t, v), v)
    rows, cells = tsv(out / "qt_reversal.tsv"), []
    for k in (1, 2, 3):
        fol = [r for r in rows if r[f"flag_e{k}"] == "False"]
        if not fol:
            cells.append((f"C{3 + k}", None, None))
            continue
        cells.append((f"C{3 + k}", st.mean(float(r["regret"]) for r in fol),
                      xc.mean([Fraction(best[r["task"]]) - Fraction(final[(r["task"], r["pick"])])
                               for r in fol])))
    ds, _ = rc.quicktune(Path(a.quicktune), Path(scores), Path(a.qt_extract_log))
    for cid, f, k, i in (("C8", rc.override, 1, 0), ("C9", rc.early, 30, 1),
                         ("C10", rc.override, 30, 1)):
        _, ci, _, xci = xc.rc_row(ds, lambda d, f=f, k=k: f(d, k), stl.regret)
        cells.append((cid, ci[i], xci[i]))
    return cells


def pc5_lines(cells: list[tuple]) -> list[str]:
    return [f"| {c} | none followed |" if s is None else
            f"| {c} | stored {s!r} | printed {s:.2f} | exact {x} | record's rule {xc.dec(x, 2)} | "
            f"exact tie at 2 places {'yes' if xc.is_tie(x, 2) else 'no'} |" for c, s, x in cells]


def run_qt(a: argparse.Namespace, scores: str, out: Path, converted: bool) -> tuple[dict, list]:
    logs = out / "logs"
    call(qr.main, ["--trajectories", a.trajectories, "--scores", scores, "--extract-log",
                   a.qt_extract_log, "--out", str(out / "qt_reversal")], logs / "qt_reversal.log")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        qd.main(["--trajectories", a.trajectories, "--scores", scores, "--extract-log",
                 a.qt_extract_log])
    (out / "qt_diagnostics.txt").write_text(buf.getvalue())
    base = ["--trajectories", a.trajectories, "--pairs", a.pairs, "--task2", *a.kt_scores,
            "--nlp-heads", *a.nlp_heads, "--nlp-early", *a.nlp_early, "--nlp-scores",
            *a.nlp_scores, "--quicktune", a.quicktune, "--qt-scores", scores,
            "--qt-extract-log", a.qt_extract_log]
    new = ["--nlp-early-new", *a.nlp_early_new]
    call(rc.main, base + ["--out", str(out / "regret_compute")], logs / "regret_compute.log")
    ctx = (converted_pins(Path(scores).name, md5(Path(scores)),
                          abstain_rows(out / "regret_compute.tsv"))
           if converted else contextlib.nullcontext())
    with ctx:
        call(stl.main, base + ["--out", str(out / "selective_trust")],
             logs / "selective_trust.log")
        call(nbe.main, base + new + ["--out", str(out / "nlp_budget_extension")],
             logs / "nlp_budget_extension.log")
        call(nf.main, base + new + ["--executions", a.executions, "--out",
                                    str(out / "noise_floor")], logs / "noise_floor.log")
        call(pih.main, base + new + ["--out", str(out / "prior_informed_halving_r3")],
             logs / "prior_informed_halving.log")
    cells = pc5(a, scores, out)
    names = {"12.25 estimators and warning rule": "qt_reversal_report.md",
             "12.25 post-hoc diagnostic": "qt_diagnostics.txt",
             "12.27 Quick-Tune block": "regret_compute_report.md",
             "12.28": "selective_trust_report.md",
             "12.29 item 5": "nlp_budget_extension_report.md",
             "12.30 Quick-Tune block": "noise_floor_report.md",
             "12.34 Quick-Tune block": "prior_informed_halving_r3_report.md"}
    tabs = {k: (out / n).read_text().splitlines() for k, n in names.items()}
    tabs["12.26 raw rows"] = qml_raw(a, scores, out)
    tabs["15.2 PC-5 cells C4 to C6, C8 to C10"] = pc5_lines(cells)
    return tabs, cells


def check_qt_repro(a: argparse.Namespace, rep: Path, cells: list) -> list[str]:
    done = [pin(rep / n, h, f"reproduction failed: {n}") for n, h in REPRO.items()]
    if (rep / "qt_diagnostics.txt").read_text().rstrip("\n") != \
            Path(a.qt_diagnostics_log).read_text().rstrip("\n"):
        sys.exit("ABORT: reproduction failed: qt_diagnostics output differs from its log")
    raw = [ln for i, ln in enumerate(Path(a.qt_model_level).read_text().splitlines())
           if i == 0 or ln.startswith("raw\t")]
    if (rep / "qt_model_level_raw.tsv").read_text().splitlines() != raw:
        sys.exit("ABORT: reproduction failed: raw rows differ from qt_model_level.tsv")
    for c, s, x in cells:
        if s is None or (f"{s:.2f}", x) != PC5[c]:
            sys.exit(f"ABORT: reproduction failed: PC-5 {c} gives {s!r} {x}, 15.2 has {PC5[c]}")
    return done + ["qt_diagnostics output equals its log", "12.26 raw rows equal",
                   "PC-5 C4 to C6, C8 to C10 equal 15.2"]


def line_pairs(a: list[str], b: list[str]) -> list[tuple[str, str]]:
    if len(a) == len(b):
        return [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag != "equal":
            out += [(a[i1 + k] if i1 + k < i2 else "", b[j1 + k] if j1 + k < j2 else "")
                    for k in range(max(i2 - i1, j2 - j1))]
    return out


def changed_values(pairs: list[tuple[str, str]]) -> set[str]:
    out: set[str] = set()
    for x, y in pairs:
        u, v = NUM.findall(x), NUM.findall(y)
        out |= {p for p, q in zip(u, v, strict=True) if p != q} if len(u) == len(v) else \
            set(u) - set(v)
    return out


def variants(v: str) -> set[str]:
    out = {v}
    if "/" in v:
        k, n = v.split("/")
        out |= {f"{k} of {n}"} | ({f"all {n}"} if k == n else set())
    elif "." in v and len(v.split(".")[1]) >= 2:
        out.add(sgn_like(v, str(round_half_up(Decimal(v), len(v.split(".")[1]) - 1))))
    return out | {w.lstrip("+-") for w in out}


def sgn_like(v: str, w: str) -> str:
    return f"+{w}" if v.startswith("+") and not w.startswith("-") else w


def zero_changes(pairs: list[tuple[str, str]]) -> list[str]:
    out = []
    for x, y in pairs:
        u = [Decimal(lo) <= 0 <= Decimal(hi) for lo, hi in IV.findall(x)]
        v = [Decimal(lo) <= 0 <= Decimal(hi) for lo, hi in IV.findall(y)]
        if len(u) == len(v) and u != v:
            out.append(f"interval includes zero {u} -> {v}: {y}")
    return out


def section(lines: list[str], head: str) -> list[tuple[int, str]]:
    hits = [i for i, ln in enumerate(lines) if ln.startswith(head)]
    if len(hits) != 1:
        sys.exit(f"ABORT: RESULTS.md has {len(hits)} headings starting {head!r}, expected 1")
    level = len(head.split()[0])
    end = next((j for j in range(hits[0] + 1, len(lines))
                if re.match(rf"#{{1,{level}}}\s", lines[j])), len(lines))
    return list(enumerate(lines[hits[0]:end], start=hits[0] + 1))


def quoted(lines: list[str], heads: tuple, values: set[str]) -> dict[int, tuple[str, list]]:
    hits: dict = {}
    for head in heads:
        for n, ln in section(lines, head):
            if ln.startswith("|"):
                continue
            found = sorted({v for v in values for w in variants(v)
                            if re.search(rf"(?<![\d.+-]){re.escape(w)}(?!\d|\.\d)", ln)})
            if found:
                hits[n] = (ln, found)
    return hits


def reading(stats: list[dict], changed: int) -> str:
    if any(s["top1_changes"] for s in stats):
        return "picks change"
    if any(s["below_1"] for s in stats):
        return "order changes, picks do not"
    return "unchanged" if not changed else "UNCLASSIFIED: numbers differ with no order change"


def fx(x: float, places: int) -> str:
    return "n/a" if math.isnan(x) else str(round_half_up(x, places))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=BF + "/hscore_regularized_stage1")
    ap.add_argument("--kt-scores", nargs=7, default=[f"{CODE}/tg1_task2_kt_{t}.jsonl"
                                                     for t in TARGETS])
    ap.add_argument("--executions", default=BF + "/executions.tsv")
    ap.add_argument("--gold-cells", default=BF + "/gold_cells.tsv")
    ap.add_argument("--estimators-summary", default=BF + "/estimators_summary.tsv")
    ap.add_argument("--estimators-cells", default=BF + "/estimators_cells.tsv")
    ap.add_argument("--similarity-summary", default=BF + "/similarity_summary.tsv")
    ap.add_argument("--similarity-cells", default=BF + "/similarity_cells.tsv")
    ap.add_argument("--trajectories", default=BF + "/trajectories.tsv")
    ap.add_argument("--pairs", default=BF + "/reversal_pairs.tsv")
    ap.add_argument("--nlp-heads", nargs=3, default=[f"{BF}/{n}_head_pairs.tsv"
                                                     for n in ("nlp", "p2", "p3")])
    ap.add_argument("--nlp-early", nargs=3, default=[f"{T4}/early_ft{s}"
                                                     for s in ("", "_fresh", "_p3")])
    ap.add_argument("--nlp-early-new", nargs=3, default=[f"{T4}/early_ft10{s}"
                                                         for s in ("", "_fresh", "_p3")])
    ap.add_argument("--nlp-scores", nargs=3, default=[f"{T4}/task4_scores{s}.jsonl"
                                                      for s in ("", "_fresh", "_p3")])
    ap.add_argument("--quicktune", default=QT)
    ap.add_argument("--qt-scores", default=QT + "/qt_scores.jsonl")
    ap.add_argument("--qt-extract-log", default=QT + "/features/extract_log.jsonl")
    ap.add_argument("--qt-model-level", default=BF + "/qt_model_level.tsv")
    ap.add_argument("--qt-diagnostics-log", default=BF + "/qt_diagnostics_11809464.log")
    ap.add_argument("--results", default=CODE + "/RESULTS.md")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; refusing to overwrite, give a new --out-dir")
    code = check_code()
    kt = [Path(p) for p in a.kt_scores]
    inputs = [pin(p, TASK2[t], "input") for t in TARGETS
              for p in kt if p.name == f"tg1_task2_kt_{t}.jsonl"]
    if len(inputs) != 7:
        sys.exit("ABORT: --kt-scores must name tg1_task2_kt_<target>.jsonl for the 7 targets")
    inputs += [pin(Path(getattr(a, k)), h, "input") for k, h in INPUTS.items()]
    inputs.append(pin_prefix(Path(a.results), *RESULTS_PREFIX))
    inputs += [pin(Path(p), h, "input") for p, h in zip(a.nlp_heads, NLP_HEADS, strict=True)]
    inputs += [pin(Path(p), h, "input") for p, h in zip(a.nlp_scores, NLP_SCORES, strict=True)]
    unpinned = [f"{p} {md5(p)} (no recorded md5)"
                for p in (Path(a.quicktune) / "micro" / "micro" / n for n in QT_MICRO)]
    for d in (*a.nlp_early, *a.nlp_early_new):
        if not Path(d).is_dir():
            sys.exit(f"ABORT: {d} is not a directory")
    print("Code (md5):\n  " + "\n  ".join(code) + "\nInputs (md5):\n  " + "\n  ".join(
        inputs + unpinned) + f"\nSettings: KT margin {MARGIN}, {BOOTS} resamples; recorded "
        f"scripts at their defaults; out {out}", flush=True)
    kt_recs, qt_recs = shrunk(kt, KT_SHRUNK), shrunk([Path(a.qt_scores)], QT_SHRUNK)
    ones = (check_alpha(kt_recs, KT_COUNT), check_alpha(qt_recs, QT_COUNT))
    ranks = {**kt_rankings(kt), **qt_rankings(a)}
    rep, reg, conv = out / "repro", out / "regularized", out / "converted"
    for d in (rep / "logs", reg / "logs"):
        d.mkdir(parents=True)
    kt_rec = run_kt(a, kt, rep)
    res = Path(a.results).read_text().splitlines()
    checks = [check_123(kt_rec["12.3"][0], res)]
    for n, keys in (("estimators_summary", ("estimator", "track", "view")),
                    ("estimators_cells", ("estimator", "track", "target", "budget", "seed",
                                          "view")),
                    ("similarity_summary", ("estimator",)),
                    ("similarity_cells", ("estimator", "target", "budget", "seed"))):
        k = same_rows(rep / f"{n}.tsv", Path(getattr(a, n)), keys, (KT_PLAIN, KT_SHRUNK), n)
        checks.append(f"{k} {KT_PLAIN} and {KT_SHRUNK} rows of {n}.tsv equal")
    qt_rec, cells = run_qt(a, a.qt_scores, rep, False)
    checks += check_qt_repro(a, rep, cells)
    print("Reproduction passed:\n  " + "\n  ".join(checks), flush=True)
    kt_conv = [conv / f"{p.stem}_regularized.jsonl" for p in kt]
    qt_conv = conv / "qt_scores_regularized.jsonl"
    n_conv = sum(convert(p, q, KT_SHRUNK) for p, q in zip(kt, kt_conv, strict=True))
    n_conv_qt = convert(Path(a.qt_scores), qt_conv, QT_SHRUNK)
    kt_new = run_kt(a, kt_conv, reg)
    qt_new, _ = run_qt(a, str(qt_conv), reg, True)
    tabs ={"12.3 (pretrained and practical views)": (kt_rec["12.3"], kt_new["12.3"]),
            "12.7 foreign-source view": (kt_rec["12.7"], kt_new["12.7"]),
            "15.1 PB-1 negative picks": (kt_rec["15.1"], kt_new["15.1"]),
            **{k: (v, qt_new[k]) for k, v in qt_rec.items()}}
    ostat = {k: order_stats(v) for k, v in ranks.items()}
    L = ["# Shrunk H-score against the regularized H-score, Stage 1 route (a)", "",
         "Design: docs/hscore_regularized_correction_design.md. Regularized: H_alpha = "
         "(1.0 - shrinkage) * score on each stored shrunk record (src/estimators/"
         "hscore_regularized.py line 12); recorded estimator names kept; every other value and "
         "every recorded script unchanged. Files under regularized/ are the recorded scripts' "
         "outputs on the converted (regularized) inputs, under the recorded file names.", "",
         "Evidence class: pre-specified (the design was committed to docs/ before this script was "
         "written); no part was run on real data before that commit. While writing, only the 12.3 "
         "text gate, the RESULTS.md pin and the quoted-text search were tried on recorded files; "
         "no regularized value was computed before this run.", "",
         f"Settings: KT evaluator margin {MARGIN}, {BOOTS} resamples; every recorded script at "
         "its own defaults; outputs under " + str(out) + ".", "",
         "Code (md5): " + "; ".join(code), "", "Inputs (md5): " + "; ".join(inputs), "",
         "Inputs not pinned (no recorded md5; their use is checked by the reproduction): "
         + "; ".join(unpinned), "",
         f"Checks: {len(kt_recs)} KT and {len(qt_recs)} Quick-Tune shrunk records, each with a "
         f"finite shrinkage in [0, 1]; shrinkage = 1 (H_alpha = 0): KT {ones[0]}, Quick-Tune "
         f"{ones[1]}. Reproduction on the unconverted inputs, before any conversion: "
         + "; ".join(checks) + f". Converted: {n_conv} KT and {n_conv_qt} Quick-Tune records.",
         "", "## 1. Order change per ranking (descriptive)", "",
         "Top-1: the highest score, ties to the candidate name (regret_compute.py line 81). "
         "Spearman between the two forms over the ranking's candidates, average ranks for ties. "
         "Alpha spread: largest minus smallest shrinkage in the ranking.", "",
         "| rankings | n | top-1 changes | Spearman mean | Spearman min | below 1 | undefined | "
         "alpha spread median | alpha spread max |", "|---|---|---|---|---|---|---|---|---|"]
    for k, s in ostat.items():
        L.append(f"| {k} | {s['n']} | {s['top1_changes']}/{s['n']} | {fx(s['rho_mean'], 4)} | "
                 f"{fx(s['rho_min'], 4)} | {s['below_1']} | {s['undefined']} | "
                 f"{fx(s['spread_median'], 6)} | {fx(s['spread_max'], 6)} |")
    L += ["", "## 2 and 3. Recomputed numbers and readings", "",
          "Each changed line: recorded (the reproduction, equal to the recorded outputs), then "
          "regularized, at the recorded rounding. Lines that carry input md5s or file names are "
          "counted apart and are not results."]
    quotes: dict = {}
    for name, sets, heads in TABLES:
        old, nw = tabs[name]
        pairs = line_pairs(old, nw)
        prov = [p for p in pairs if HEX.search(p[0]) or HEX.search(p[1])]
        pairs = [p for p in pairs if p not in prov]
        L += ["", f"### {name}", "",
              f"Reading: {reading([ostat[s] for s in sets], len(pairs))} (rankings: "
              f"{', '.join(sets)}; changed result lines {len(pairs)}; provenance lines "
              f"{len(prov)})."]
        if name.split()[0] in LISTED:
            for x in filter(str.strip, old):
                hit = [str(i + 1) for i, ln in enumerate(res) if ln == x]
                L.append(f"- recorded {x} (RESULTS.md line {', '.join(hit) or 'none verbatim'})")
        for x, y in pairs:
            L += [f"- recorded: {x}", f"  regularized: {y}"]
        L += [f"- {z}" for z in zero_changes(pairs)]
        for n, v in quoted(res, heads, changed_values(pairs)).items():
            quotes.setdefault(n, (v[0], set()))[1].update(v[1])
    L += ["", "## 4. Recorded text that quotes a number that changed", "",
          "Lines (not table rows) of each table's own sections, 15.1 for the KT tables and "
          "12.31, 15.2, 15.5 F4 and 15.7 for the Quick-Tune tables, that hold a changed recorded "
          "value, also searched with the sign dropped, k/n as \"k of n\" (and \"all n\" when k = "
          "n) and one decimal fewer. A listed line may use the same number for something else, "
          "and a sentence that states a changed number in other words (a sum no report prints) "
          "is not found: read the sections in full before writing any correction. Listed once; "
          "whether a conclusion changes is not judged here.", ""]
    L += [f"- line {n} ({', '.join(sorted(v[1]))}): {v[0]}" for n, v in sorted(quotes.items())]
    if not quotes:
        L.append("- none found by this search")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    L += ["", "Files (md5): " + "; ".join(f"{p.relative_to(out)} {md5(p)}" for p in files)]
    rp = out / "hscore_regularized_correction_report.md"
    rp.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {rp} md5 {md5(rp)}")


if __name__ == "__main__":
    main()
