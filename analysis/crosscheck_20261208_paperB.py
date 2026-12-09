from __future__ import annotations

import argparse
import csv
import hashlib
import random
import statistics as st
import sys
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from analysis import build_transfer_benchmark as btb
from analysis import evaluate_estimators as ee
from analysis import paperB_a1a2_reference as a1
from analysis import paperB_c2_racing as c2
from analysis import paperB_stats as pb
from analysis import regret_compute as rc
from analysis import selective_trust as stl
from analysis import warning_metrics as wm

ROOT = Path(__file__).resolve().parents[1]
MODULES = {"analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314",
           "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
           "analysis/frozen_gold_report.py": "4c699da2ebdd7d315c0c0f6e23b31016",
           "analysis/inventory_runs.py": "f8db80af74487c9aafe8890bdf2149fc",
           "analysis/lodo_regime.py": "0ad19e0fe300e5abf29e205df9d529bf",
           "analysis/paired_bootstrap_objective.py": "c5949e51867c7a6f0450bc52f46a1338",
           "analysis/paperB_a1a2_reference.py": "6dbc8f4225ad98685531fc5c2704a20f",
           "analysis/paperB_c2_racing.py": "996d64eb9904784b4bcb3e29c18a8199",
           "analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
           "analysis/regret_compute.py": "fd4288700ffd9af74fe92911371935ae",
           "analysis/selective_trust.py": "561f9d471f9df4686c35bf6f5c7129a0",
           "analysis/task4_ceiling.py": "b6c823404ae81070a38f398e326753ca",
           "analysis/task4_evaluate.py": "bcb74e0ded1b80212dba8e2a3b9d71b5",
           "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb"}
TARGETS = ("algebra2005", "algebra2006", "assist2009", "assist2017", "bridge2006", "ednet",
           "junyi")
HEADS = (("nlp_head", "early_ft", "task4_scores.jsonl", "42,1,2"),
         ("p2_head", "early_ft_fresh", "task4_scores_fresh.jsonl", "3,4,5"),
         ("p3_head", "early_ft_p3", "task4_scores_p3.jsonl", "6,7,8"))
BF = "benchmark_final/"
FROZEN = {"algebra2005": "d2b9dff9d51114b5232304cafddab7c6",
          "algebra2006": "c11120a2e80b69d6e030e4e5ceefd2e9",
          "assist2009": "27fb1091d9a0994b938fbb1e148c9ae6",
          "assist2017": "5c1d61f903a88adb7bd35aff2e997246",
          "bridge2006": "01b7cd3d047132267f764a4a61a788da",
          "ednet": "8e45b3dd341e4ea416532968d8fd01d5",
          "junyi": "90b0fcd329daad8938041bc272c10fc3"}
PINNED = {("code", BF + "executions.tsv"): "92a3e5250b50727f911fe6f09d4b225b",
          ("code", BF + "gold_cells.tsv"): "3e89bb7b7c644ec0c19d95655214c1a7",
          ("code", BF + "estimators_cells.tsv"): "3a69311ffa9b0d90befdb7287f4ce632",
          ("code", BF + "parc_estimators_cells.tsv"): "00cca942dace2762c6bd4a224116f0af",
          ("code", BF + "similarity_cells.tsv"): "f1ca3ab393d465df3dab7ef8c6d28ddd",
          ("code", BF + "best_average_cells.tsv"): "37a2d6d02d2232da2d06b73248b19596",
          ("code", BF + "frozen_gold_cells.tsv"): "46008bbac2b0e3fba6b62b7f52359d73",
          ("code", BF + "reversal_pairs.tsv"): "8f57558d142869b3e34a35ad18d095f7",
          ("code", BF + "trajectories.tsv"): "e93329cbc69ae8a3af843c544d43793b",
          ("code", BF + "warning_metrics.tsv"): "e0f40b73114194830b854e155a47c4b7",
          ("code", BF + "warning_metrics_coverage.tsv"): "4865675cb63b56d50ed18ccb719bb505",
          ("code", BF + "nlp_head_pairs.tsv"): "d023dd9346eb1020afa11d1dacbaf579",
          ("code", BF + "p2_head_pairs.tsv"): "9123ad27c17496af7f5f51cdb1987bc1",
          ("code", BF + "p3_head_pairs.tsv"): "9bad0afce43c426c8105473a6b8f918c",
          ("code", BF + "nlp_head_recs.tsv"): "e533ea40073f9ff4926af3194570008c",
          ("code", BF + "p2_head_recs.tsv"): "a776f71b11a673d815dc6f486e4eb668",
          ("code", BF + "p3_head_recs.tsv"): "1aaaca3159db41dc1ad1deffcc6d3245",
          ("code", BF + "nlp_head_report.md"): "53933ddb37d9d6f3b1157aae42e30d36",
          ("code", BF + "p2_head_report.md"): "62702fa6156404a02f6d5f34cf856d1d",
          ("code", BF + "p3_head_report.md"): "84b62b7cbdc4bb91b17cbd4b008367a7",
          ("code", "tg1_task2_kt_algebra2005.jsonl"): "268ff75c4c59a23b2fa4d9bcc85b60aa",
          ("code", "tg1_task2_kt_algebra2006.jsonl"): "d0f758940ee42bfdd8275e00ff12fe49",
          ("code", "tg1_task2_kt_assist2009.jsonl"): "5823dd2999f96921409b9cce5272d924",
          ("code", "tg1_task2_kt_assist2017.jsonl"): "f8a29e8c85e022e3306350ee159e31ff",
          ("code", "tg1_task2_kt_bridge2006.jsonl"): "38235d16b5d18d72d97bb9d8b9a9a0e0",
          ("code", "tg1_task2_kt_ednet.jsonl"): "59096f8a8941896c18ca60515ffdd9f2",
          ("code", "tg1_task2_kt_junyi.jsonl"): "bc1af53d5d042f25d57057952795dad0",
          ("code", "configs/task4/bassignana2022_table2.tsv"): "62dee49cdd471e280430885e28d6dd9d",
          ("task4", "task4_scores.jsonl"): "9dfe5d930681ec04d79cb52c149bbc4e",
          ("task4", "task4_scores_fresh.jsonl"): "20c403eb43ade91bac987af41538299e",
          ("task4", "task4_scores_p3.jsonl"): "34ef47d06f1e7d155c585547a51f9220",
          **{("frozen", f"frozen_gold_kt_{t}.jsonl"): h for t, h in FROZEN.items()}}
UNCITED = {BF + n for n in ("gold_cells.tsv", "parc_estimators_cells.tsv", "nlp_head_report.md",
                            "p2_head_report.md", "p3_head_report.md")}
TREES = {"early_ft": "4ff75abf863008c8eb39b142fb15fa84",
         "early_ft_fresh": "504209a597936eb9760b54a621156ab7",
         "early_ft_p3": "81a5a7e50625787e0a5c73bfd52858c3"}
BOOTS = 20000
GOLD_COLS = ("gain_ci", "transfer_sign", "top_equivalent", "gain_k_of_n")
SIGN_CELL = ("junyi", "src:assist2017")
COUNT_FILES = ("estimators_cells.tsv", "parc_estimators_cells.tsv", "similarity_cells.tsv",
               "best_average_cells.tsv")
F1_PRINTED = {("KT", "hscore", "per ranking"): ("0.0012", "0.0011", "+0.0002",
                                                "0.19", "0.16", "+0.02"),
              ("KT", "logme", "per ranking"): ("0.0017", "0.0011", "+0.0006",
                                               "0.25", "0.16", "+0.09"),
              ("KT", "hscore", "seed mean"): ("0.0012", "0.0007", "+0.0006",
                                              "0.19", "0.10", "+0.09"),
              ("KT", "logme", "seed mean"): ("0.0017", "0.0007", "+0.0010",
                                             "0.25", "0.10", "+0.15"),
              ("NLP", "hscore", "setting mean"): ("2.70", "1.85", "+0.85", "0.80", "0.55", "+0.25"),
              ("NLP", "logme", "setting mean"): ("2.46", "1.85", "+0.61", "0.73", "0.55", "+0.18")}
C2_PRINTED = {(3, "epoch 2"): "-0.0004 [-0.0009, -0.0000]",
              (10, "epoch 5"): "+0.0011 [-0.0009, +0.0032]",
              (20, "epoch 5"): "+0.0011 [-0.0009, +0.0032]"}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def check_modules() -> list[str]:
    loaded = sorted(str(Path(m.__file__).resolve().relative_to(ROOT)) for n, m in
                    list(sys.modules.items()) if n.startswith("analysis.") and
                    getattr(m, "__file__", None) and not n.endswith("crosscheck_20261208_paperB"))
    if loaded != sorted(MODULES):
        sys.exit(f"ABORT: loaded analysis modules {loaded} differ from MODULES")
    for rel, want in MODULES.items():
        got = md5(ROOT / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")
    return [f"{Path(rel).name} {want}" for rel, want in MODULES.items()]


def check_pins(files: list[tuple[str, Path, str]], no_pin: bool) -> list[str]:
    out = []
    for label, p, want in files:
        if not p.is_file():
            sys.exit(f"ABORT: missing input {label}")
        got = md5(p)
        if not no_pin and got != want:
            sys.exit(f"ABORT: {label} md5 {got}, expected {want}")
        out.append(f"{label} {got}")
    return out


def read_tsv(p: Path) -> list[dict]:
    return list(csv.DictReader(p.read_text().splitlines(), delimiter="\t"))


def tree_files(pairs: Path) -> list[str]:
    rel = set()
    for r in read_tsv(pairs):
        for m in (r["pick"], r["alternative"]):
            rel.add(f"{r['task']}/{m.replace('/', '__')}_{r['pooling']}_s{r['seed']}.json")
    return sorted(rel)


def tree_md5(early: Path, rel: list[str]) -> str:
    lines = []
    for r in rel:
        p = early / r
        if not p.is_file():
            sys.exit(f"ABORT: missing early fine-tune file {early.name}/{r}")
        lines.append(f"{r} {md5(p)}\n")
    return hashlib.md5("".join(lines).encode()).hexdigest()


def exact_dec(x: Fraction) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = 200
        return Decimal(x.numerator) / Decimal(x.denominator)


def rnd(x: Fraction, dp: int, sign: bool = False) -> str:
    with localcontext() as ctx:
        ctx.prec = 200
        d = exact_dec(Fraction(x)).quantize(Decimal(1).scaleb(-dp), rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)
    return f"+{d}" if sign and d >= 0 else str(d)


def is_tie(x: Fraction, dp: int) -> bool:
    return (Fraction(x) * 10 ** dp).denominator == 2


def auroc_exact(recs: list[dict], key: str) -> Fraction:
    pos = [r[key] for r in recs if r["y"]]
    neg = [r[key] for r in recs if not r["y"]]
    wins = sum(2 * (p > n) + (p == n) for p in pos for n in neg)
    return Fraction(wins, 2 * len(pos) * len(neg))


def loo(recs: list[dict], key, metric) -> dict:
    groups = sorted({r["group"] for r in recs})
    vals = {g: metric([r for r in recs if r["group"] != g], key) for g in groups}
    return {g: v for g, v in vals.items() if v == v}


def extreme(vals: dict, end: str) -> tuple[str, Fraction]:
    g = (min if end == "lower" else max)(vals, key=lambda k: vals[k])
    return g, vals[g]


def close(a, b, what: str) -> None:
    if abs(float(a) - float(b)) > 1e-9:
        sys.exit(f"ABORT: {what}: exact {float(a)!r} against recorded {float(b)!r}")


def fmean(xs) -> Fraction:
    xs = list(xs)
    return sum(xs, Fraction(0)) / len(xs)


def nlp_tuned(path: Path) -> dict:
    out: dict = defaultdict(dict)
    with path.open(newline="") as fh:
        for r in csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t"):
            out[(r["dataset"], r["pooling"])][r["model"]] = Fraction(r["tuned_mean"])
    return out


def nlp_regret(tuned: dict, setting: tuple, model: str) -> Fraction:
    g = tuned[setting]
    return max(g.values()) - g[model]


def kt_exact(executions: Path, cells: dict) -> dict:
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in read_tsv(executions):
        if (r["valid_for_primary_analysis"] == "yes" and r["track"] == "B"
                and r["budget"] == "n3000" and r["metric"] == btb.TRACK_METRIC["B"]):
            out[r["target_dataset"]][r["candidate"]][int(r["finetune_seed"])] = Fraction(r["value"])
    for t in TARGETS:
        cell = cells[("B", t, "n3000")]
        if {c: set(v) for c, v in out[t].items()} != {c: set(v) for c, v in cell.items()} or any(
                float(out[t][c][s]) != cell[c][s] for c in cell for s in cell[c]):
            sys.exit(f"ABORT: exact KT values for {t} differ from evaluate_estimators.load_gold")
    return out


def kt_gold_exact(vals: dict) -> dict:
    gold = {}
    for t in TARGETS:
        srcs = sorted(c for c in vals[t] if c.startswith("src:"))
        seeds = sorted(set.intersection(*(set(vals[t][c]) for c in srcs)))
        gold[t] = {c: fmean(vals[t][c][s] for s in seeds) for c in srcs}
    return gold


def kt_regret(gold: dict, t: str, c: str) -> Fraction:
    return max(gold[t].values()) - gold[t][c]


def count_negatives(rows: list[dict], ev_sign: dict, bd_sign: dict) -> dict:
    cnt: dict = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        if r["negative_choice"] not in ("True", "False"):
            sys.exit(f"ABORT: negative_choice {r['negative_choice']!r}")
        key = (r["target"], r["choice"])
        c = cnt[(r["estimator"], r.get("view", "foreign"))]
        c[0] += 1
        c[1] += r["negative_choice"] == "True"
        c[2] += ev_sign[key] == "negative"
        c[3] += bd_sign[key] == "negative"
    for k, v in cnt.items():
        if v[1] != v[2]:
            sys.exit(f"ABORT: {k}: stored negative picks {v[1]}, evaluator sign gives {v[2]}")
    return dict(cnt)


def b3000_rows(path: Path) -> list[dict]:
    out = []
    for r in read_tsv(path):
        if "track" in r and (r["track"], r["budget"]) != ("B", "n3000"):
            continue
        if r.get("budget", "n3000") != "n3000" or r["target"] not in TARGETS:
            sys.exit(f"ABORT: {path.name} holds a row outside the seven N=3000 cells")
        out.append(r)
    return out


def pb1(cells: dict, vals: dict, paths: dict) -> list[str]:
    gold = read_tsv(paths["gold_cells.tsv"])
    gkey = {(r["track"], r["target"], r["budget"], r["candidate"]): r for r in gold}
    rng = random.Random(0)
    builder, ncell = {}, 0
    for key, v in sorted(cells.items()):
        ncell += 1
        for r in btb.cell_stats(v, BOOTS, rng):
            g = gkey.get((*key, r["candidate"]))
            if g is None:
                sys.exit(f"ABORT: builder row {key} {r['candidate']} has no gold_cells.tsv row")
            for col in GOLD_COLS:
                if str(r[col]) != g[col]:
                    sys.exit(f"ABORT: builder {key} {r['candidate']} {col} {r[col]} differs "
                             f"from gold_cells.tsv {g[col]}")
            builder[(*key, r["candidate"])] = r
    if len(builder) != len(gold):
        sys.exit(f"ABORT: builder gives {len(builder)} rows, gold_cells.tsv {len(gold)}")
    ev, ev_sign, bd_sign, diff = {}, {}, {}, []
    for t in TARGETS:
        ev[t] = ee.annotate(cells[("B", t, "n3000")], pb.KT_MARGIN, BOOTS)
        for c, r in ev[t].items():
            b = builder[("B", t, "n3000", c)]
            ev_sign[(t, c)], bd_sign[(t, c)] = r["transfer_sign"], b["transfer_sign"]
            if r["transfer_sign"] != b["transfer_sign"]:
                diff.append((t, c, r["gain_ci"], r["transfer_sign"], b["gain_ci"],
                             b["transfer_sign"]))
    t, c = SIGN_CELL
    e, b = ev[t][c], builder[("B", t, "n3000", c)]
    d = [vals[t][c][s] - vals[t]["scratch"][s]
         for s in sorted(set(vals[t][c]) & set(vals[t]["scratch"]))]
    gain = fmean(d)
    close(gain, e["gain_vs_scratch"], "PB-1 gain")
    L = ["## PB-1. Negative-transfer sign: evaluator against builder", "",
         "Builder pass (build_transfer_benchmark.cell_stats, one random.Random(0) stream over "
         f"the {ncell} cells in sorted order, {BOOTS} resamples) reproduces gold_cells.tsv on "
         f"{', '.join(GOLD_COLS)} for all {len(builder)} candidate rows. Evaluator pass "
         "(evaluate_estimators.annotate, a fresh random.Random(0) per cell, "
         f"{BOOTS} resamples) on the seven Track B N=3000 cells.", "",
         f"{t} n3000 {c} minus scratch, {len(d)} seeds: gain {rnd(gain, 6, True)} "
         f"(exact {gain}; {rnd(gain, 10, True)} to 10 dp).", "",
         "| source | interval | seeds toward the gain | sign |", "|---|---|---|---|",
         f"| evaluator (annotate) | {e['gain_ci']} | {e['gain_k_of_n']} | {e['transfer_sign']} |",
         f"| builder (gold_cells.tsv) | {b['gain_ci']} | {b['gain_k_of_n']} | "
         f"{b['transfer_sign']} |", "",
         f"Cells of the seven N=3000 targets whose sign differs between the sources: {len(diff)}.",
         "", "| target | candidate | evaluator interval | evaluator sign | builder interval | "
         "builder sign |", "|---|---|---|---|---|---|"]
    L += [f"| {x[0]} | {x[1]} | {x[2]} | {x[3]} | {x[4]} | {x[5]} |" for x in diff]
    L += ["", "Negative picks per estimator and view, Track B N=3000: stored (negative_choice, "
          "checked equal to the evaluator sign), under the evaluator sign and under the builder "
          "sign (gold_cells.tsv). similarity_cells.tsv is the 12.7 foreign-source view.", "",
          "| file | estimator | view | rankings | stored | evaluator sign | builder sign | "
          "changes |", "|---|---|---|---|---|---|---|---|"]
    changed = []
    for name in COUNT_FILES:
        cnt = count_negatives(b3000_rows(paths[name]), ev_sign, bd_sign)
        for (est, view), v in sorted(cnt.items()):
            ch = "yes" if v[2] != v[3] else ""
            if ch:
                changed.append((name, est, view))
            L.append(f"| {name} | {est} | {view} | {v[0]} | {v[1]} | {v[2]} | {v[3]} | {ch} |")
    L += ["", f"Rows whose count changes with the sign source: {len(changed)}.", "",
          f"check: PB-1 evaluator interval {e['gain_ci']} ({e['transfer_sign']}); builder "
          f"interval {b['gain_ci']} ({b['transfer_sign']}); {len(diff)} cell differs; "
          f"{len(changed)} estimator and view rows change", ""]
    return L


def tie_row(item: str, section: str, table: str, row: str, column: str, exact: Fraction,
            computed, printed: str, expected: str, sign: bool = False, note: str = "") -> dict:
    where = f"{item} {section} {row} {column}"
    if printed != expected:
        sys.exit(f"ABORT: {where}: the recording code prints {printed}, RESULTS.md {expected}")
    close(exact, computed, where)
    if not is_tie(exact, 2):
        sys.exit(f"ABORT: {where} is not an exact tie at 2 dp (exact {exact})")
    rule = rnd(exact, 2, sign)
    if rule == printed:
        sys.exit(f"ABORT: {where} prints {printed}, which already follows the rule")
    return {"item": item, "section": section, "table": table, "row": row, "column": column,
            "exact": exact, "computed": float(computed), "printed": printed, "rule": rule,
            "sign": sign, "note": note}


def tie_table(rows: list[dict]) -> list[str]:
    L = ["| section | table | row | column | exact (fraction) | exact, 6 dp | value the recording "
         "code rounds (float repr) | printed | by the rule | note |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['section']} | {r['table']} | {r['row']} | {r['column']} | {r['exact']} | "
                 f"{rnd(r['exact'], 6, r['sign'])} | {r['computed']!r} | {r['printed']} | "
                 f"{r['rule']} | {r['note']} |")
    return L


def followed(recs: list[dict], k: int) -> list[dict]:
    return [r for r in recs if not r[f"f{k}"]]


def by_margin(recs: list[dict], n: int) -> list[dict]:
    return sorted(recs, key=lambda r: (r["frozen"], r["id"]))[:n]


def f1_recs(nlp: dict, e: str, key: str, use: list) -> list[dict]:
    tot = {u: st.mean(r[key] for r in nlp["est"][e] if r["setting"] == u) for u in use}
    return pb.f1_records(tot, {u: nlp["oracle"][u][key] for u in use}, nlp["rand"],
                         {u: u[0] for u in use})


def pb56(data: dict) -> tuple[list[str], list[str]]:
    sets, ex = data["sets"], data["sets_exact"]
    rows5, rows6 = [], []
    for key, label, want in (("s3", "epoch 3", "0.81"), ("frozen", "frozen margin", "0.71")):
        a = wm.m_auroc(sets["6,7,8"], key)
        rows5.append(tie_row("PB-5", "12.20", "detector (warning_metrics.tsv)",
                             f"NLP, seeds 6, 7, 8, {label}", "AUROC",
                             auroc_exact(sets["6,7,8"], key), a, f"{a:.2f}", want,
                             note="listed in 14.8"))
    cov = {(r["data"], r["epoch"]): r for name in ("3,4,5", "6,7,8")
           for r in wm.coverage(name, sets[name])[1]}
    for name, k, want in (("3,4,5", 2, "4.05"), ("6,7,8", 1, "3.08")):
        fl = cov[(name, k)]["margin_regret"]
        n = len(followed(sets[name], k))
        if st.mean(r["regret"] for r in by_margin(sets[name], n)) != fl:
            sys.exit(f"ABORT: frozen-margin set of {name} epoch {k} differs from coverage()")
        rows5.append(tie_row("PB-5", "12.20", "matched coverage (warning_metrics_coverage.tsv)",
                             f"NLP, seeds {name.replace(',', ', ')}, epoch {k}",
                             "frozen margin, same number",
                             fmean(r["regret"] for r in by_margin(ex[name], n)), fl,
                             f"{fl:.2f}", want, note="not listed in 14.8"))
    nlp, nlpx = data["nlp"], data["nlp_exact"]
    f8 = [r for r in nlp["est"]["hscore"] if r["group"] != pb.EIGHT_DROP]
    x8 = [r for r in nlpx["est"]["hscore"] if r["group"] != pb.EIGHT_DROP]
    s = pb.summarize(f8, "regret")
    g, v = extreme(loo(x8, "regret", pb.m_mean), "lower")
    rows6.append(tie_row("PB-6", "14.2", "D2", "NLP8 / hscore / regret",
                         "leave-one-out range, lower end", v, s["loo_lo"],
                         pb.q(s["loo_lo"], "0.01"), "2.88", note=f"left out: {g}"))
    use8 = [u for u in nlp["settings"] if u[0] != pb.EIGHT_DROP]
    s = pb.summarize(f1_recs(nlp, "hscore", "regret", use8), "total")
    g, v = extreme(loo(f1_recs(nlpx, "hscore", "regret", use8), "total", pb.m_mean), "lower")
    rows6.append(tie_row("PB-6", "14.7", "F1", "NLP8 / hscore / total",
                         "raw, leave-one-out lower end", v, s["loo_lo"],
                         pb.q(s["loo_lo"], "0.01"), "2.88", note=f"left out: {g}"))
    for sec, label in (("14.7", "{e}, ties as zero / shift"),
                       ("14.9", "{e} / ties as zero / shift")):
        for e in pb.NLP_EST:
            fr = f1_recs(nlp, e, "regret_tie0", nlp["settings"])
            xr = f1_recs(nlpx, e, "regret_tie0", nlp["settings"])
            if sec == "14.9":
                s = a1.f1({u["unit"]: u["total"] for u in fr}, {u["unit"]: u["shift"] for u in fr},
                          nlp["rand"], {u["unit"]: u["group"] for u in fr})["shift"][0]
            else:
                s = pb.summarize(fr, "shift")
            g, v = extreme(loo(xr, "shift", pb.m_mean), "upper")
            rows6.append(tie_row("PB-6", sec, "F1" if sec == "14.7" else "Outcome 4 (F1)",
                                 "NLP / " + label.format(e=e), "raw, leave-one-out upper end", v,
                                 s["loo_hi"], pb.q(s["loo_hi"], "0.01"), "2.03",
                                 note=f"left out: {g}"))
    for name, k, col, want in (("42,1,2", 1, "lower", "-5.82"), ("42,1,2", 2, "upper", "-1.72"),
                               ("6,7,8", 2, "lower", "-5.82")):
        s = pb.summarize(sets[name], k, pb.cov_metric("margin"))
        fv = s["loo_lo"] if col == "lower" else s["loo_hi"]
        g, v = extreme(loo(ex[name], k, pb.cov_metric("margin")), col)
        rows6.append(tie_row("PB-6", "14.4", "matched coverage", f"{name} / epoch {k}",
                             f"rule minus margin, leave-one-out {col} end", v, fv,
                             pb.q(fv, "0.01", True), want, sign=True, note=f"left out: {g}"))
    for name, k, col, want in (("3,4,5", 2, "margin, same number", "4.05"),
                               ("6,7,8", 1, "margin, same number", "3.08"),
                               (pb.POOL, 2, "rule", "0.90")):
        n = len(followed(sets[name], k))
        if col.startswith("margin"):
            fsel, xsel = by_margin(sets[name], n), by_margin(ex[name], n)
        else:
            fsel, xsel = followed(sets[name], k), followed(ex[name], k)
        fv = st.mean(r["regret"] for r in fsel)
        rows6.append(tie_row("PB-6", "14.4", "matched coverage", f"{name} / epoch {k}", col,
                             fmean(r["regret"] for r in xsel), fv, pb.q(fv, "0.01"), want))
    nl, xr = data["c2_nlp"], data["c2_nlp_exact"]
    row = next(r for r in data["c2_nlp_rows"] if (r["method"], r["param"]) ==
               ("warning, abstain", "epoch 2"))
    xs = [xr[(d.key, d.pick)] for d, o in zip(nl, row["outs"], strict=True) if o["chosen"]]
    rows6.append(tie_row("PB-6", "14.10", "nlp", "warning, abstain / epoch 2", "mean regret",
                         fmean(xs), row["regret"], stl.dec(row["regret"], 2), "0.90"))
    agree = [d for d in nl if rc.abstain(d, 2)[0] is not None]
    fv = c2.mean([stl.regret(d, d.pick) for d in agree])
    rows6.append(tie_row("PB-6", "14.10", "nlp agreement diagnostic", "epoch 2",
                         "H-score regret, agree", fmean(xr[(d.key, d.pick)] for d in agree), fv,
                         c2.agreement("nlp", nl, 2)[1].split(" ")[0], "0.90"))
    n144 = sum(r["section"] == "14.4" for r in rows6)
    L5 = ["## PB-5. Exact ties in 12.20", "",
          "12.20 prints with Python's format of the stored binary value. Exact value: from the "
          "decimal inputs (AUROC: twice the pairs won plus the tied pairs, over twice the pairs; "
          "regret: published means).", ""]
    L5 += tie_table(rows5)
    L5 += ["", f"Cells of 14.4 among the PB-6 rows that are exact ties printed toward zero: "
           f"{n144}.", "", f"check: PB-5 {len(rows5)} exact ties in 12.20, "
           f"{sum(r['note'] == 'not listed in 14.8' for r in rows5)} not listed in 14.8; "
           + "; ".join(f"{r['row']} {r['column']} {rnd(r['exact'], 3)} printed {r['printed']}, "
                       f"by the rule {r['rule']}" for r in rows5), ""]
    L6 = ["## PB-6. Exact ties in section 14", "",
          "14.1 to 14.9 print with paperB_stats.q (Decimal of the float repr), 14.10 with "
          "selective_trust.dec of a Fraction of float inputs. Exact value: the same statistic "
          "recomputed in Fractions from the decimal inputs; leave-one-out ends are the minimum "
          "or maximum of the exact leave-one-out values.", ""]
    L6 += tie_table(rows6)
    vals = sorted({rnd(r["exact"], 3, r["sign"]) for r in rows6}, key=Decimal)
    L6 += ["", f"check: PB-6 {len(rows6)} exact ties printed toward zero ({n144} in 14.4); "
           f"exact values {', '.join(vals)}", ""]
    return L5, L6


def split_cells(recs: list[dict], dp: int) -> tuple[str, ...]:
    raw = tuple(rnd(pb.m_mean(recs, p), dp, p == "est") for p in ("total", "shift", "est"))
    return raw + tuple(rnd(pb.m_ratio(p, "rand")(recs, p), 2, p == "est")
                       for p in ("total", "shift", "est"))


def pb9(data: dict) -> list[str]:
    nlp, nlpx = data["nlp"], data["nlp_exact"]
    L = ["## PB-9. Shift and estimation parts", "",
         "Definitions of 14.7 (paperB_stats F1): shift, the frozen reference selector's regret; "
         "estimation, total minus shift; normalized, divided by the random-pick regret. Exact "
         "values, rounded once.", "", "### NLP, per setting (regret in points)", "",
         "| estimator | setting | total | shift | estimation | estimation, 6 dp |",
         "|---|---|---|---|---|---|"]
    neg = []
    for e in pb.NLP_EST:
        fr = {u["unit"]: u for u in f1_recs(nlp, e, "regret", nlp["settings"])}
        for u in f1_recs(nlpx, e, "regret", nlp["settings"]):
            close(u["est"], fr[u["unit"]]["est"], f"PB-9 {e} {u['unit']}")
            name = f"{u['unit'][0]} {u['unit'][1]}"
            L.append(f"| {e} | {name} | {rnd(u['total'], 2)} | {rnd(u['shift'], 2)} | "
                     f"{rnd(u['est'], 2, True)} | {rnd(u['est'], 6, True)} |")
            if u["est"] < 0:
                neg.append(f"{e} {name} {rnd(u['est'], 2, True)}")
    L += ["", "Settings with a negative estimation part: " + ("; ".join(neg) or "none") + ".", "",
          "### Means, and the KT split by ranking", "",
          "KT per ranking: the frozen reference on the same ranking (14.9, "
          "paperB_a1a2_reference); KT seed mean: the reference on the seed-mean readout (14.7); "
          "NLP: the mean over the 10 settings (14.7). Regret in AUC on KT, points on NLP.", "",
          "| domain | estimator | split | total | shift | estimation | normalized total | "
          "normalized shift | normalized estimation | shift larger than estimation |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    splits = {("KT", e, s): recs for (e, s), recs in data["kt_splits"].items()}
    for e in pb.NLP_EST:
        splits[("NLP", e, "setting mean")] = f1_recs(nlpx, e, "regret", nlp["settings"])
    for key, want in F1_PRINTED.items():
        recs = splits[key]
        got = split_cells(recs, 4 if key[0] == "KT" else 2)
        if got != want:
            sys.exit(f"ABORT: {key} gives {got}, RESULTS.md prints {want}")
        bigger = "yes" if pb.m_mean(recs, "shift") > pb.m_mean(recs, "est") else "no"
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | " + " | ".join(got) + f" | {bigger} |")
    lk = split_cells(splits[("KT", "logme", "per ranking")], 4)
    L += ["", "Every value in this table equals the value printed in 14.7 or 14.9.", "",
          "check: PB-9 negative NLP estimation parts: " + ("; ".join(neg) or "none")
          + f"; KT per ranking logme shift {lk[1]}, estimation {lk[2]}", ""]
    return L


def pb12_13(ds: list[rc.Decision], rows: list[dict]) -> tuple[list[str], list[str]]:
    def row(m: str, p: str) -> dict:
        return next(r for r in rows if (r["method"], r["param"]) == (m, p))

    def diff(k: int, el: str) -> tuple:
        m, (lo, hi) = c2.paired(ds, row("override rule", f"epoch {k}"), row("early leader", el))
        got = c2.cell(m, (lo, hi), 4, sign=True)
        if got != C2_PRINTED[(k, el)]:
            sys.exit(f"ABORT: rule epoch {k} minus early leader {el} prints {got}, RESULTS.md "
                     f"{C2_PRINTED[(k, el)]}")
        return m, lo, hi, got

    def show(k: int, el: str, x: tuple) -> str:
        m, lo, hi, got = x
        return (f"| override rule epoch {k} minus early leader {el} | {rnd(m, 6, True)} | "
                f"[{rnd(lo, 6, True)}, {rnd(hi, 6, True)}] | {rnd(m, 12, True)} | "
                f"[{rnd(lo, 12, True)}, {rnd(hi, 12, True)}] | {got} |")

    head = ["| difference (StudentBERT, 21 decisions) | mean, 6 dp | 95% CI, 6 dp | mean, 12 dp | "
            "95% CI, 12 dp | printed in 14.10 |", "|---|---|---|---|---|---|"]
    intro = ("Computed with analysis/paperB_c2_racing (evaluate, paired; cluster bootstrap over "
             "targets, 10,000 resamples, random.Random(0)) at the full precision of that "
             "computation, rounded once.")
    x3 = diff(3, "epoch 2")
    excl = x3[2] < 0 or x3[1] > 0
    L12 = ["## PB-12. Rule epoch 3 minus early leader epoch 2", "", intro, ""] + head
    L12 += [show(3, "epoch 2", x3), "",
            f"The interval excludes zero: {'yes' if excl else 'no'} (upper end "
            f"{rnd(x3[2], 6, True)}).", "",
            f"check: PB-12 rule epoch 3 minus early leader epoch 2 {rnd(x3[0], 6, True)} "
            f"[{rnd(x3[1], 6, True)}, {rnd(x3[2], 6, True)}]; the interval "
            f"{'excludes' if excl else 'includes'} zero", ""]
    x10, x20 = diff(10, "epoch 5"), diff(20, "epoch 5")
    r10, r20 = row("override rule", "epoch 10"), row("override rule", "epoch 20")
    by_choice = [d.key for d in ds if rc.override(d, 10)[0] != rc.override(d, 20)[0]]
    by_regret = [d.key for d, a, b in zip(ds, r10["outs"], r20["outs"], strict=True)
                 if a["regret"] != b["regret"]]
    L13 = ["## PB-13. Rule epochs 10 and 20 minus early leader epoch 5", "", intro, ""] + head
    L13 += [show(10, "epoch 5", x10), show(20, "epoch 5", x20), "",
            "Decisions on which the epoch 10 and epoch 20 rules choose differently: "
            f"{len(by_choice)} ({', '.join(by_choice)}); with a different regret: "
            f"{len(by_regret)} ({', '.join(by_regret)}).", "",
            f"check: PB-13 epoch 10 {rnd(x10[0], 6, True)} [{rnd(x10[1], 6, True)}, "
            f"{rnd(x10[2], 6, True)}]; epoch 20 {rnd(x20[0], 6, True)} [{rnd(x20[1], 6, True)}, "
            f"{rnd(x20[2], 6, True)}]; the rules differ on {len(by_regret)} decisions", ""]
    return L12, L13


def exact_nlp_recs(nlp: dict, tuned: dict) -> dict:
    est = {}
    for e, recs in nlp["est"].items():
        out = []
        for r in recs:
            x = nlp_regret(tuned, r["setting"], r["choice"])
            close(x, r["regret"], f"NLP {e} {r['setting']} seed {r['seed']}")
            out.append({**r, "regret": x, "regret_tie0": Fraction(0) if r["tied"] else x})
        est[e] = out
    oracle = {}
    for s, o in nlp["oracle"].items():
        x = nlp_regret(tuned, s, o["pick"])
        close(x, o["regret"], f"NLP oracle {s}")
        oracle[s] = {**o, "regret": x, "regret_tie0": Fraction(0) if o["tied"] else x}
    rand = {s: max(tuned[s].values()) - fmean(tuned[s].values()) for s in nlp["settings"]}
    for s in rand:
        close(rand[s], nlp["rand"][s], f"NLP random pick {s}")
    return {**nlp, "est": est, "oracle": oracle, "rand": rand}


def exact_sets(sets: dict, code: Path, tuned: dict) -> dict:
    by_id = {}
    for prefix, _, _, _ in HEADS:
        for r in read_tsv(code / f"{BF}{prefix}_recs.tsv"):
            s = (r["task"], r["pooling"])
            if tuned[s][r["best"]] != max(tuned[s].values()):
                sys.exit(f"ABORT: {prefix} {s} seed {r['seed']}: best is not the top mean")
            x = nlp_regret(tuned, s, r["pick"])
            close(x, r["regret_points"], f"{prefix} {s} seed {r['seed']}")
            by_id[f"{r['task']} {r['pooling']} seed {r['seed']}"] = x
    return {name: [{**r, "regret": by_id[r["id"]]} for r in recs]
            for name, recs in sets.items() if name != "StudentBERT"}


def kt_splits(kt: dict, cells: dict, gold_x: dict, frozen: list[str]) -> dict:
    ref = a1.load_reference(frozen, cells, kt["targets"])
    a1.check_mean(ref, kt["oracle"])
    rand = {t: max(gold_x[t].values()) - fmean(gold_x[t].values()) for t in TARGETS}
    out = {}
    for e in pb.KT_EST:
        per, mean = [], []
        for t in TARGETS:
            tot = []
            for r in (r for r in kt["est"][e] if r["group"] == t):
                x = kt_regret(gold_x, t, r["choice"])
                close(x, r["regret"], f"KT {e} {t} seed {r['seed']}")
                rf = ref[t]["seeds"][r["seed"]]
                sh = kt_regret(gold_x, t, rf["pick"])
                close(sh, rf["regret"], f"KT reference {t} seed {r['seed']}")
                per.append({"group": t, "total": x, "shift": sh, "est": x - sh, "rand": rand[t]})
                tot.append(x)
            sh = kt_regret(gold_x, t, kt["oracle"][t]["pick"])
            close(sh, kt["oracle"][t]["regret"], f"KT oracle {t}")
            mean.append({"group": t, "total": fmean(tot), "shift": sh, "est": fmean(tot) - sh,
                         "rand": rand[t]})
        out[(e, "per ranking")], out[(e, "seed mean")] = per, mean
    return out


def exact_c2_nlp(nl: list[rc.Decision], tuned: dict) -> dict:
    out = {}
    for d in nl:
        t, p, _ = d.key.split("/")
        for c in d.cands:
            if d.outcome[c] != float(tuned[(t, p)][c]):
                sys.exit(f"ABORT: {d.key} {c}: head-pair mean differs from the published table")
            x = nlp_regret(tuned, (t, p), c)
            close(x, stl.regret(d, c), f"14.10 {d.key} {c}")
            out[(d.key, c)] = x
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-root", required=True, help="cluster code root (benchmark_final/)")
    ap.add_argument("--task4-root", required=True)
    ap.add_argument("--frozen-root", required=True, help="frozen_gold_kt_*.jsonl (12.10)")
    ap.add_argument("--out", required=True, help="report path; must not exist")
    ap.add_argument("--no-pin", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out.name} exists; use a new --out")
    code_md5 = check_modules()
    roots = {"code": Path(a.code_root), "task4": Path(a.task4_root),
             "frozen": Path(a.frozen_root)}
    label = {"code": "code root", "task4": "task4 root", "frozen": "frozen root"}
    files = [(f"{label[r]} {rel}" + (" (UNCITED)" if rel in UNCITED else ""), roots[r] / rel, h)
             for (r, rel), h in PINNED.items()]
    inputs = check_pins(files, a.no_pin)
    code, t4r = roots["code"], roots["task4"]
    for prefix, early, _, _ in HEADS:
        rel = tree_files(code / f"{BF}{prefix}_pairs.tsv")
        h = tree_md5(t4r / early, rel)
        if not a.no_pin and h != TREES[early]:
            sys.exit(f"ABORT: {early}/ digest {h}, expected {TREES[early]}")
        inputs.append(f"task4 root {early}/ ({len(rel)} JSON files read, digest) {h} (UNCITED)")
    pinned = not a.no_pin
    ns = SimpleNamespace(
        executions=str(code / BF / "executions.tsv"),
        estimators_cells=str(code / BF / "estimators_cells.tsv"),
        frozen_cells=str(code / BF / "frozen_gold_cells.tsv"),
        pairs=str(code / BF / "reversal_pairs.tsv"),
        warning_tsv=str(code / BF / "warning_metrics.tsv"),
        coverage_tsv=str(code / BF / "warning_metrics_coverage.tsv"),
        scores=str(t4r / "task4_scores.jsonl"),
        gold=str(code / "configs/task4/bassignana2022_table2.tsv"),
        nlp=[f"{code / BF / prefix}:{t4r / early}:{seeds}" for prefix, early, _, seeds in HEADS])
    tuned = nlp_tuned(Path(ns.gold))
    cells, _ = ee.load_gold(ns.executions)
    vals = kt_exact(Path(ns.executions), cells)
    gold_x = kt_gold_exact(vals)
    kt = pb.load_kt(ns, pinned)
    for t in TARGETS:
        if max(gold_x[t], key=gold_x[t].get) != kt["best"][t]:
            sys.exit(f"ABORT: exact best source on {t} differs from paperB_stats")
    nlp = pb.load_nlp(ns, pinned)
    sets, _ = pb.load_warning(ns, pinned, [])
    nl = rc.nlp([code / BF / f"{h[0]}_pairs.tsv" for h in HEADS], [t4r / h[1] for h in HEADS],
                [t4r / h[2] for h in HEADS])
    sb = rc.studentbert(code / BF / "trajectories.tsv", code / BF / "reversal_pairs.tsv",
                        [code / f"tg1_task2_kt_{t}.jsonl" for t in TARGETS])
    data = {"sets": sets, "sets_exact": exact_sets(sets, code, tuned), "nlp": nlp,
            "nlp_exact": exact_nlp_recs(nlp, tuned), "c2_nlp": nl,
            "c2_nlp_exact": exact_c2_nlp(nl, tuned), "c2_nlp_rows": c2.evaluate("nlp", nl),
            "kt_splits": kt_splits(kt, cells, gold_x,
                                   [str(roots["frozen"] / f"frozen_gold_kt_{t}.jsonl")
                                    for t in TARGETS])}
    L = ["# Paper B: diagnostic for the results cross-check of 2026-12-08", "",
         "Post-hoc diagnostic for the cross-check of 2026-12-08; it changes no rule and no "
         "result. Exact values are Fractions of the decimal strings in the inputs (KT test AUC "
         "in executions.tsv, NLP published means in bassignana2022_table2.tsv), rounded once "
         "with ROUND_HALF_UP on the exact Decimal (ties half away from zero). Intervals come "
         "from the repo functions that define the recorded intervals. Blocks are headed by the "
         "fix-list identifiers; each ends with a check line.", ""]
    if not pinned:
        L += ["UNPINNED TEST RUN: input md5s were not checked.", ""]
    L += ["Inputs (md5; UNCITED: not cited in RESULTS.md, pinned to the md5-verified copy of the "
          "cluster files; early fine-tune folders: md5 of the sorted lines \"<file> <md5>\" over "
          "the JSON files the loaders read):", ""] + [f"- {x}" for x in inputs]
    L += ["", "Code (md5): " + ", ".join(code_md5) + ".", ""]
    paths = {k: code / BF / k for k in ("gold_cells.tsv", *COUNT_FILES)}
    L += pb1(cells, vals, paths)
    L5, L6 = pb56(data)
    L += L5 + L6 + pb9(data)
    L12, L13 = pb12_13(sb, c2.evaluate("studentbert", sb))
    L += L12 + L13
    out.write_text("\n".join(L))
    print(f"{out.name} {md5(out)}")
    print("done: " + ("pinned run" if pinned else "unpinned test run"))


if __name__ == "__main__":
    main()
