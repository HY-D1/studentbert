from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import random
import re
import statistics as st
import sys
from fractions import Fraction
from pathlib import Path

from analysis import kt_finetune_cost as kt
from analysis import nlp_budget_extension as nbe
from analysis import noise_floor as nf
from analysis import qt_reversal as qr
from analysis import regret_compute as rc
from analysis import selective_trust as stl
from analysis import trajectory_analysis as ta

_ROOT = Path(__file__).resolve().parent.parent
MODULES = {"analysis/regret_compute.py": "fd4288700ffd9af74fe92911371935ae",
           "analysis/selective_trust.py": "561f9d471f9df4686c35bf6f5c7129a0",
           "analysis/noise_floor.py": "fcc5c16b485fc061a04ff43599851224",
           "analysis/nlp_budget_extension.py": "39d08a0959e4f99f5c01510912b2b840",
           "analysis/reversal_table.py": "6f56ff64bd2bc6b86637c4a8eb464b51",
           "tools/compare_ft_epochs.py": "16fbc8a6b27de3bec529729e1dec032e",
           "analysis/trajectory_analysis.py": "4e524cb49c5da4fead0aea6ffa0417ac",
           "analysis/kt_finetune_cost.py": "f0470c7cd0b60990e8955bb9439d846d",
           "analysis/qt_reversal.py": "1877ad66cf8d54f28fddf358aa9c2791",
           "analysis/qt_model_level.py": "498ccccb5d9ed6de7a71417d1a1c40b2",
           "analysis/qt_diagnostics.py": "8bb9857c7a93b2825c300085d902a585"}
NO_RESAMPLING = ("analysis/trajectory_analysis.py", "analysis/qt_reversal.py",
                 "analysis/qt_model_level.py", "analysis/qt_diagnostics.py")
TARGETS = ("algebra2005", "algebra2006", "assist2009", "assist2017", "bridge2006", "ednet",
           "junyi")
BF = "benchmark_final"
FILES = {"trajectories": ("code", f"{BF}/trajectories.tsv", "e93329cbc69ae8a3af843c544d43793b"),
         "pairs": ("code", f"{BF}/reversal_pairs.tsv", "8f57558d142869b3e34a35ad18d095f7"),
         "executions": ("code", f"{BF}/executions.tsv", "92a3e5250b50727f911fe6f09d4b225b"),
         "head0": ("code", f"{BF}/nlp_head_pairs.tsv", "d023dd9346eb1020afa11d1dacbaf579"),
         "head1": ("code", f"{BF}/p2_head_pairs.tsv", "9123ad27c17496af7f5f51cdb1987bc1"),
         "head2": ("code", f"{BF}/p3_head_pairs.tsv", "9bad0afce43c426c8105473a6b8f918c"),
         "rc_tsv": ("code", f"{BF}/regret_compute.tsv", "d77242c6243450571be358a5661c5ca6"),
         "nf_tsv": ("code", f"{BF}/noise_floor.tsv", "39a48176dd549371d5b56cd89a781834"),
         "st_tsv": ("code", f"{BF}/selective_trust.tsv", "afde26b12e7cf0a30472b35febc94e65"),
         "ta_tsv": ("code", f"{BF}/trajectory_analysis.tsv", "b6fb4d2fb7d63ce1b2aa8ee7f57e5a85"),
         "kt_tsv": ("code", f"{BF}/kt_finetune_cost.tsv", "8d48cdbf826faab22a1cccce4fd81d89"),
         "qr_tsv": ("code", f"{BF}/qt_reversal.tsv", "9fc1b8f63f4978e6b9728edc2d02a1cf"),
         "task2_algebra2005": ("code", "tg1_task2_kt_algebra2005.jsonl",
                               "268ff75c4c59a23b2fa4d9bcc85b60aa"),
         "task2_algebra2006": ("code", "tg1_task2_kt_algebra2006.jsonl",
                               "d0f758940ee42bfdd8275e00ff12fe49"),
         "task2_assist2009": ("code", "tg1_task2_kt_assist2009.jsonl",
                              "5823dd2999f96921409b9cce5272d924"),
         "task2_assist2017": ("code", "tg1_task2_kt_assist2017.jsonl",
                              "f8a29e8c85e022e3306350ee159e31ff"),
         "task2_bridge2006": ("code", "tg1_task2_kt_bridge2006.jsonl",
                              "38235d16b5d18d72d97bb9d8b9a9a0e0"),
         "task2_ednet": ("code", "tg1_task2_kt_ednet.jsonl", "59096f8a8941896c18ca60515ffdd9f2"),
         "task2_junyi": ("code", "tg1_task2_kt_junyi.jsonl", "bc1af53d5d042f25d57057952795dad0"),
         "scores0": ("task4", "task4_scores.jsonl", "9dfe5d930681ec04d79cb52c149bbc4e"),
         "scores1": ("task4", "task4_scores_fresh.jsonl", "20c403eb43ade91bac987af41538299e"),
         "scores2": ("task4", "task4_scores_p3.jsonl", "34ef47d06f1e7d155c585547a51f9220"),
         "qt_scores": ("qt", "qt_scores.jsonl", "b7f48f2f5c6ee9c45ce17201a6d2f9ea"),
         "extract_log": ("qt", "features/extract_log.jsonl", "50ea8a9ba8fd20713c25211fd30c6f8e"),
         "qt_table": ("qt", "micro/micro/unnormalized_args_table.csv",
                      "ae6347588476031b1a4c3d7d90ee464a"),
         "qt_top1": ("qt", "micro/micro/eval_top1.json", "3a6a9423328d49aa0e24b9ef3a49d839"),
         "qt_train": ("qt", "micro/micro/train_time.json", "9e9a7f4709143249f08ddcaa04081606"),
         "qt_eval": ("qt", "micro/micro/eval_time.json", "5deca7e8e41dcf78fdf15a9994641424")}
OLD_DIRS = ("early_ft", "early_ft_fresh", "early_ft_p3")
NEW_DIRS = ("early_ft10", "early_ft10_fresh", "early_ft10_p3")
RUN_MANIFESTS = {"early_ft": "276749db158d4e289dd9a66c154968f2",
                 "early_ft_fresh": "cc28bb00ad46807d18523f285fa97eea",
                 "early_ft_p3": "e7cefaa9a159a781f016c9a2ef3894f4",
                 "early_ft10": "03722c008cfa70adbf8a91c592a8ba68",
                 "early_ft10_fresh": "1163176cc8046a6fc1ed9ed5470da142",
                 "early_ft10_p3": "95b2925aae20af771c20a6cbcdf86061"}
FLOOR_RECORDED = "0.0003"
REPRO_1230 = {("early leader", "epoch 1"): "-0.95 [-2.53, 0.47]",
              ("early leader", "epoch 2"): "-1.37 [-2.93, 0.16]",
              ("early leader", "epoch 3"): "-1.59 [-3.21, -0.17]",
              ("override rule", "epoch 1"): "-0.57 [-2.13, 0.59]",
              ("override rule", "epoch 2"): "-0.46 [-2.40, 1.52]",
              ("override rule", "epoch 3"): "-0.99 [-2.71, 0.38]",
              ("successive halving", "rungs 1,2,3"): "-1.24 [-2.96, 0.43]",
              ("successive halving (factor 3)", "rungs 1,2,3"): "-1.03 [-2.84, 0.70]"}
RESULTS_MD5 = "9d78685f46477fb34dd6c65d3403d076"
CLOSE = 1e-9
USAGE = ("PYTHONPATH=. python analysis/crosscheck_20261208_paperC.py --code-root . "
         "--task4-root /projects/algl/dai.hany/task4 "
         "--quicktune-root /projects/algl/dai.hany/quicktune "
         "--out benchmark_final/crosscheck_20261208_paperC_report.md")


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def check_modules(root: Path, modules: dict[str, str]) -> list[str]:
    out = []
    for rel, want in modules.items():
        p = root / rel
        if not p.is_file():
            sys.exit(f"ABORT: module {rel} is missing")
        h = md5(p)
        if h != want:
            sys.exit(f"ABORT: {rel} md5 {h}, expected {want}")
        out.append(f"{Path(rel).name} {h}")
    return out


def check_inputs(paths: dict[str, Path], pins: dict[str, tuple[str, str]],
                 no_pin: bool) -> list[str]:
    out = []
    for key, p in paths.items():
        if not p.is_file():
            sys.exit(f"ABORT: input {pins[key][0]} is missing")
        h = md5(p)
        if not no_pin and h != pins[key][1]:
            sys.exit(f"ABORT: {pins[key][0]} md5 {h}, expected {pins[key][1]}")
        out.append(f"{pins[key][0]} {h}")
    return out


def manifest(root: Path, files: list[Path]) -> str:
    lines = sorted(f"{root.name}/{f.relative_to(root)}\t{md5(f)}" for f in set(files))
    return hashlib.md5("\n".join(lines).encode()).hexdigest()


def dec(x: Fraction | float, nd: int) -> str:
    return stl.dec(Fraction(x), nd)


def is_tie(x: Fraction | float, nd: int) -> bool:
    y = abs(Fraction(x)) * 10 ** nd
    return y - math.floor(y) == Fraction(1, 2)


def decimal_input(x: float, nd: int = 2) -> Fraction:
    v = Fraction(repr(x))
    if (v * 10 ** nd).denominator != 1:
        sys.exit(f"ABORT: {x!r} is not a {nd}-place decimal")
    return v


def nlp_regret(d: rc.Decision, c: str) -> Fraction:
    return decimal_input(d.best) - decimal_input(d.outcome[c])


def mean(xs: list[Fraction]) -> Fraction:
    return sum(xs, Fraction(0)) / len(xs)


def exact_boot_ci(ds: list[rc.Decision], vals: list[Fraction]) -> tuple[Fraction, Fraction]:
    by: dict[str, list[Fraction]] = collections.defaultdict(list)
    for d, v in zip(ds, vals, strict=True):
        by[d.cluster].append(Fraction(v))
    keys = sorted(by)
    den = math.lcm(*[Fraction(v).denominator for v in vals])
    agg = {k: (sum(int(v * den) for v in by[k]), len(by[k])) for k in keys}
    rng = random.Random(0)
    means = []
    for _ in range(rc.BOOT):
        s = n = 0
        for k in (rng.choice(keys) for _ in keys):
            s += agg[k][0]
            n += agg[k][1]
        means.append(Fraction(s, n * den))
    means.sort()
    return means[int(0.025 * rc.BOOT)], means[int(0.975 * rc.BOOT) - 1]


def interval(m: Fraction, ci: tuple, nd: int) -> str:
    return f"{dec(m, nd)} [{dec(ci[0], nd)}, {dec(ci[1], nd)}]"


def excludes_zero(ci: tuple) -> bool:
    return ci[0] > 0 or ci[1] < 0


def tsv_rows(p: Path) -> list[dict]:
    return list(csv.DictReader(p.read_text().splitlines(), delimiter="\t"))


def tsv_value(rows: list[dict], match: dict, col: str, what: str) -> str:
    hit = [r for r in rows if all(r[k] == v for k, v in match.items())]
    if len(hit) != 1:
        sys.exit(f"ABORT: {what}: {len(hit)} matching rows in the recorded table, expected 1")
    return hit[0][col]


def same_float(got: float | Fraction, want: str, what: str) -> None:
    if repr(float(got)) != want:
        sys.exit(f"ABORT: {what}: recomputed {float(got)!r}, the recorded table has {want}")


def pc1_rows(sb: list[rc.Decision]) -> list[dict]:
    out = []
    for d in sb:
        best_val = {c: max(d.curves[c]) for c in d.cands}
        top = max(best_val.values())
        p_h = rc.full_best_val(d)[0]
        p_n = nf.argmax_by_name(best_val)
        out.append({"key": d.key, "seed": int(d.key.split("/")[1]), "top": top,
                    "tied": sorted(c for c in d.cands if best_val[c] == top),
                    "pick_h": p_h, "reg_h": stl.regret(d, p_h),
                    "pick_n": p_n, "reg_n": stl.regret(d, p_n)})
    return out


def pc1(sb: list[rc.Decision], traj: Path) -> tuple[list[str], str]:
    rows = pc1_rows(sb)
    floor = nf.full_floor(sb)
    if any(floor[r["key"]] != r["reg_h"] for r in rows):
        sys.exit("ABORT: PC-1 the H-score-order regrets differ from noise_floor.full_floor")
    spread = nf.sb_spread(sb, nf.sb_seed_curves(traj))
    for s in sorted({r["seed"] for r in rows}):
        if mean([r["reg_n"] for r in rows if r["seed"] == s]) != spread[s]:
            sys.exit(f"ABORT: PC-1 name-order regrets at seed {s} differ from noise_floor.sb_spread")
    m_h, m_n = mean([r["reg_h"] for r in rows]), mean([r["reg_n"] for r in rows])
    if dec(m_h, 4) != FLOOR_RECORDED:
        sys.exit(f"ABORT: PC-1 floor by H-score order is {dec(m_h, 4)}, RESULTS.md 12.30 records "
                 f"{FLOOR_RECORDED}")
    z_h, z_n = sum(r["reg_h"] == 0 for r in rows), sum(r["reg_n"] == 0 for r in rows)
    diff = [r for r in rows if r["pick_h"] != r["pick_n"]]
    L = ["## 1. PC-1: the StudentBERT floor and its tie-breaking rule (RESULTS.md 12.30)", "",
         f"{len(rows)} decisions (7 targets x estimator seeds 42, 1, 2). Best validation AUC: the "
         "highest validation AUC of each candidate over its 20 epochs at the decision's seed. "
         "Rule F, the floor's rule: regret_compute.full_best_val, ties by H-score order. Rule N, "
         "the rule of the per-seed spread: noise_floor.argmax_by_name, ties by candidate name. "
         "Regret in test AUC, exact, shown at 6 places.", "",
         "| decision | best validation AUC | candidates at the top | pick, rule F | regret, rule F "
         "| pick, rule N | regret, rule N | picks differ |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['key']} | {r['top']!r} | {', '.join(r['tied'])} | {r['pick_h']} | "
                 f"{dec(r['reg_h'], 6)} | {r['pick_n']} | {dec(r['reg_n'], 6)} | "
                 f"{'yes' if r['pick_h'] != r['pick_n'] else ''} |")
    keys = ", ".join(r["key"] for r in diff)
    L += ["", f"Decisions whose picks differ: {len(diff)} of {len(rows)} ({keys}); each has "
          f"{min(len(r['tied']) for r in diff) if diff else 0} or more candidates tied at the top.",
          "", "| rule | mean regret over the 21 decisions (exact, 9 places) | rounded once (4 "
          "places) | zero regret |", "|---|---|---|---|",
          f"| F, H-score order (the floor) | {dec(m_h, 9)} | {dec(m_h, 4)} | {z_h} of {len(rows)} |",
          f"| N, candidate name | {dec(m_n, 9)} | {dec(m_n, 4)} | {z_n} of {len(rows)} |", "",
          "| estimator seed | floor, rule F (mean over its 7 decisions) | per-seed spread, rule N "
          "(mean over the 7 targets) |", "|---|---|---|"]
    for s in (1, 2, 42):
        fh = mean([r["reg_h"] for r in rows if r["seed"] == s])
        L.append(f"| {s} | {dec(fh, 9)} ({dec(fh, 4)}) | {dec(spread[s], 9)} "
                 f"({dec(spread[s], 4)}) |")
    m3 = (spread[1] + spread[2] + spread[42]) / 3
    if m3 != m_n:
        sys.exit("ABORT: PC-1 the mean spread at seeds 1, 2, 42 differs from the rule N mean")
    L += ["", f"Mean of the per-seed spread at seeds 1, 2, 42: {dec(m3, 9)} ({dec(m3, 4)}), equal "
          "to the rule N mean above.", ""]
    check = (f"check: PC-1 floor by H-score order {dec(m_h, 4)} ({dec(m_h, 9)}), by candidate name "
             f"{dec(m_n, 4)} ({dec(m_n, 9)}); zero regret {z_h} and {z_n} of {len(rows)}; "
             f"{len(diff)} decisions differ ({keys})")
    return L + [check, ""], check


def pc2_methods() -> list[tuple[str, str, object]]:
    out = [("early leader", f"epoch {k}", lambda d, k=k: rc.early(d, k)[0]) for k in (1, 2, 3)]
    out += [("override rule", f"epoch {k}", lambda d, k=k: rc.override(d, k)[0])
            for k in (1, 2, 3)]
    out += [("successive halving", "rungs 1,2,3", lambda d: rc.halving(d, [1, 2, 3], 2)[0]),
            ("successive halving (factor 3)", "rungs 1,2,3",
             lambda d: rc.halving(d, [1, 2, 3], 3)[0])]
    return out


def vs_static(ds: list[rc.Decision], fn) -> dict:
    ch = [fn(d) for d in ds]
    vb = [stl.regret(d, c) - stl.regret(d, d.pick) for d, c in zip(ds, ch, strict=True)]
    vx = [nlp_regret(d, c) - nlp_regret(d, d.pick) for d, c in zip(ds, ch, strict=True)]
    ci_b = rc.boot_ci(ds, [float(x) for x in vb])
    ci_x = exact_boot_ci(ds, vx)
    if any(abs(float(a) - b) > CLOSE for a, b in zip(ci_x, ci_b, strict=True)):
        sys.exit("ABORT: PC-2 the exact bootstrap does not reproduce rc.boot_ci")
    return {"text": interval(mean(vb), ci_b, 2), "exact": interval(mean(vx), ci_x, 2),
            "ci": ci_x}


def pc2(old: list[rc.Decision], nl: list[rc.Decision]) -> tuple[list[str], str]:
    L = ["## 2. PC-2: difference from the static H-score choice on the recorded 3-epoch NLP runs "
         "(the 12.27 campaign)", "",
         "90 decisions on the recorded runs of 12.27 (curves to epoch 3). Difference: the method's "
         "regret minus the static choice's regret, in points (negative: the method has lower "
         "regret). Interval as in 12.30: regret_compute.boot_ci, cluster bootstrap over the 5 "
         "tasks, 10,000 resamples, random.Random(0), percentile 95%. The last column is the same "
         "computation on the 10-epoch reruns of 12.30 (it reproduces 12.30).", "",
         "| method | setting | recorded 3-epoch runs [95% CI] | interval excludes zero | "
         "10-epoch reruns (12.30) [95% CI] |", "|---|---|---|---|---|"]
    excl, agree = [], True
    for name, param, fn in pc2_methods():
        r_old, r_new = vs_static(old, fn), vs_static(nl, fn)
        if r_new["text"] != REPRO_1230[(name, param)]:
            sys.exit(f"ABORT: PC-2 {name} {param} on the 10-epoch reruns gives {r_new['text']}, "
                     f"RESULTS.md 12.30 prints {REPRO_1230[(name, param)]}")
        agree = agree and r_old["text"] == r_old["exact"] and r_new["text"] == r_new["exact"]
        ex = excludes_zero(r_old["ci"])
        if ex:
            excl.append(f"{name} {param} {r_old['exact']}")
        L.append(f"| {name} | {param} | {r_old['exact']} | {'yes' if ex else 'no'} | "
                 f"{r_new['exact']} |")
    L += ["", "Exact decimal arithmetic and the 12.30 path (binary values, regret_compute.boot_ci "
          "floats) " + ("print the same text in every cell." if agree else
                        "differ in at least one cell; the table shows the exact values."), ""]
    check = (f"check: PC-2 on the recorded 3-epoch runs {len(excl)} of 8 intervals exclude zero: "
             + ("; ".join(excl) if excl else "none"))
    return L + [check, ""], check


def pc4(traj: Path, qt_scores: Path, extract_log: Path) -> tuple[list[str], str]:
    pairs = {(r["target"].rsplit("/", 1)[1], r["candidate"]) for r in tsv_rows(traj)
             if r["benchmark"] == "quicktune_micro" and r["epoch"] == "1"}
    dims = {}
    for line in extract_log.read_text().splitlines():
        r = json.loads(line)
        dims[(r["task"], r["model"])] = r["dim"]
    lm = [r for line in qt_scores.read_text().splitlines()
          if (r := json.loads(line))["estimator"] == "logme" and (r["task"], r["model"]) in pairs]
    if any(dims.get((r["task"], r["model"])) != r["dim"] for r in lm):
        sys.exit("ABORT: PC-4 a score's feature dimension differs from the extraction log")
    big = [r for r in lm if r["dim"] >= r["n"]]
    und_big = [r for r in big if r["score"] is None]
    und_small = [r for r in lm if r["dim"] < r["n"] and r["score"] is None]
    exc = collections.defaultdict(list)
    for r in big:
        if r["score"] is not None:
            exc[(r["model"], r["task"], r["dim"], r["n"])].append(r["seed"])
    ex_txt = "; ".join(f"{m} on {t} (dimension {dm}, {n} images; seeds "
                       f"{', '.join(str(s) for s in sorted(ss))})"
                       for (m, t, dm, n), ss in sorted(exc.items())) or "none"
    L = ["## 3. PC-4: LogME and the number of images on Quick-Tune micro (RESULTS.md 12.25)", "",
         f"Rule A candidates: {len(pairs)} (task, model) pairs; LogME scores on them: {len(lm)} "
         "(3 seeds). Number of images: the field n of each score record (the images scored); "
         "feature dimension: its field dim, equal to the extraction log for every score.", "",
         "| LogME scores | count |", "|---|---|",
         f"| all | {len(lm)} |",
         f"| feature dimension at least the number of images | {len(big)} |",
         f"| of these, LogME undefined | {len(und_big)} |",
         f"| of these, LogME defined | {len(big) - len(und_big)} |",
         f"| LogME undefined with feature dimension below the number of images | "
         f"{len(und_small)} |", "",
         f"Defined although the feature dimension is at least the number of images: {ex_txt}.", ""]
    check = (f"check: PC-4 {len(big)} of {len(lm)} LogME scores have feature dimension at least "
             f"the number of images; LogME undefined for {len(und_big)} of them, defined for "
             f"{len(big) - len(und_big)} ({ex_txt}); undefined with dimension below the image "
             f"count {len(und_small)}")
    return L + [check, ""], check


def cell(cid: str, section: str, row: str, column: str, nd: int, printed: str,
         stored: float | Fraction, shown: str, exact: Fraction, note: str = "") -> dict:
    if shown != printed:
        sys.exit(f"ABORT: PC-5 {cid}: the section's formatter gives {shown}, RESULTS.md prints "
                 f"{printed}")
    if abs(float(exact) - float(stored)) > CLOSE:
        sys.exit(f"ABORT: PC-5 {cid}: exact {float(exact)!r} is not the stored {float(stored)!r}")
    if not is_tie(exact, nd):
        sys.exit(f"ABORT: PC-5 {cid} ({section}, {row}, {column}): {exact} is not an exact tie at "
                 f"{nd} places")
    return {"id": cid, "section": section, "row": row, "column": column, "nd": nd,
            "printed": printed, "stored": float(stored), "exact": exact,
            "rule": dec(exact, nd), "note": note}


def c1222(executions: Path, kt_tsv: Path) -> dict:
    groups = collections.defaultdict(list)
    for r in tsv_rows(executions):
        if r["track"] == "B" and r["task"] == "kt" and r["valid_for_primary_analysis"] == "yes" \
                and r["config_epochs"] == "20" and r["budget"] in ("n3000", "full_split") \
                and r["elapsed"] and r["target_dataset"] == "junyi":
            groups[(r["candidate"], r["finetune_seed"])].append(kt.seconds(r["elapsed"]))
    if len(groups) != 48 or any(x != int(x) for v in groups.values() for x in v):
        sys.exit("ABORT: PC-5 12.22 junyi: expected 48 runs with whole-second elapsed times")
    stored = min(st.median(v) / 60 for v in groups.values())
    same_float(stored, tsv_value(tsv_rows(kt_tsv), {"target": "junyi"},
                                 "minutes_per_fine_tune_min", "12.22 junyi"), "12.22 junyi")
    exact = min(st.median([Fraction(int(x)) for x in v]) / 60 for v in groups.values())
    return cell("C1", "12.22", "junyi", "minutes per fine-tune, lower end", 1, "6.5", stored,
                f"{stored:.1f}", exact, "elapsed times in whole seconds")


def c1224_sb(traj: Path, pairs: Path) -> dict:
    tr = ta.load_traj(traj)
    epoch_s = collections.defaultdict(dict)
    for r in tsv_rows(traj):
        if r["benchmark"] == "studentbert":
            epoch_s[(r["target"], r["seed"], r["candidate"])][int(r["epoch"])] = Fraction(
                r["epoch_s"])
    heads = collections.defaultdict(list)
    for r in tsv_rows(pairs):
        if r["frozen_rank_a"] == "1":
            heads[(r["target"], r["est_seed"])].append(r)
    sh_f, sh_x = [], []
    for (t, s), rs in sorted(heads.items()):
        pick = rs[0]["cand_a"]
        if any(r["label_main"] == "reversal" for r in rs):
            continue
        cands = [pick] + [r["cand_b"] for r in rs]
        cv = tr[("studentbert", t, s)]
        flags = [max(cv[c][k][0] for c in cands if c != pick) > cv[pick][k][0]
                 for k in range(1, 21)]
        k = ta.settle(flags, False)
        if not k:
            continue
        comp = [sum(cv[c][e][1] for c in cands) for e in range(1, 21)]
        sh_f.append(comp[k - 1] / comp[-1])
        cum = [sum((sum((epoch_s[(t, s, c)][j] for j in range(1, e + 1)), Fraction(0))
                    for c in cands), Fraction(0)) for e in range(1, 21)]
        sh_x.append(cum[k - 1] / cum[-1])
    stored = st.median(sh_f)
    lines, _ = ta.studentbert(tr, pairs)
    line = next(x for x in lines if x.startswith("- not overtaken"))
    if f"median {stored:.2f}," not in line:
        sys.exit("ABORT: PC-5 12.24 the not-overtaken median differs from trajectory_analysis")
    return cell("C2", "12.24 StudentBERT", "not overtaken (14)",
                "compute at settling as a share of 20 epochs, median", 2, "0.52", stored,
                f"{stored:.2f}", st.median(sh_x),
                "exact cumulative compute: the running sum of the recorded per-epoch cost "
                "epoch_s; the stored cumulative_s is that sum in floating point")


def c1224_qt(traj: Path, ta_tsv: Path) -> dict:
    tr = ta.load_traj(traj)
    _, rows = ta.quicktune(tr)
    stored = next(r["leader_regret"] for r in rows
                  if r["benchmark"] == "quicktune_mini" and r["budget"] == 40)
    same_float(stored, tsv_value(tsv_rows(ta_tsv), {"benchmark": "quicktune_mini", "budget": "40"},
                                 "leader_regret", "12.24 mini 40"), "12.24 mini 40")
    regs = []
    for (b, _t, _s), cv in sorted(tr.items()):
        if b != "quicktune_mini":
            continue
        final = {c: Fraction(e[50][0]) for c, e in cv.items()}
        sc = {c: e[40][0] for c, e in cv.items()}
        lead = min(c for c in sc if sc[c] == max(sc.values()))
        regs.append(max(final.values()) - final[lead])
    return cell("C3", "12.24 Quick-Tune mini", "budget 40", "early leader regret (points)", 2,
                "0.07", stored, f"{stored:.2f}", mean(regs))


def c1225(traj: Path, qt_scores: Path, qr_tsv: Path) -> list[dict]:
    cv = collections.defaultdict(dict)
    for r in tsv_rows(traj):
        if r["benchmark"] == "quicktune_micro":
            cv[(r["target"].rsplit("/", 1)[1], r["candidate"])][int(r["epoch"])] = float(r["score"])
    cands = collections.defaultdict(list)
    for t, c in cv:
        cands[t].append(c)
    scores = collections.defaultdict(dict)
    for line in qt_scores.read_text().splitlines():
        r = json.loads(line)
        if r["score"] is not None:
            scores[(r["estimator"], r["task"], r["seed"])][r["model"]] = r["score"]
    seeds = sorted({k[2] for k in scores})
    recs = []
    for t in sorted(cands):
        final = {c: cv[(t, c)][50] for c in cands[t]}
        for s in seeds:
            sc = scores[(qr.PRIMARY, t, s)]
            pick = min(c for c in sc if sc[c] == max(sc.values()))
            flags = [max(cv[(t, c)][k] for c in cands[t] if c != pick) > cv[(t, pick)][k]
                     for k in range(1, 51)]
            recs.append({"task": t, "seed": s, "reg": max(final.values()) - final[pick],
                         "x": Fraction(max(final.values())) - Fraction(final[pick]),
                         "flags": flags})
    rec_tsv = tsv_rows(qr_tsv)
    if len(rec_tsv) != len(recs) or any(
            (a["task"], int(a["seed"]), a["regret"], a["flag_e1"], a["flag_e2"], a["flag_e3"])
            != (b["task"], b["seed"], repr(b["reg"]), *(str(f) for f in b["flags"][:3]))
            for a, b in zip(rec_tsv, recs, strict=True)):
        sys.exit("ABORT: PC-5 12.25 the recommendations differ from qt_reversal.tsv")
    out = []
    for k in (1, 2, 3):
        fol = [r for r in recs if not r["flags"][k - 1]]
        stored = st.mean(r["reg"] for r in fol)
        out.append(cell(f"C{3 + k}", "12.25 warning rule on shrunk H-score's choice",
                        f"budget {k}", "regret of followed (points)", 2, "25.62", stored,
                        f"{stored:.2f}", mean([r["x"] for r in fol]),
                        "an exact binary value; Python's format rounds the half to even"))
    return out


def rc_row(ds: list[rc.Decision], fn, exact) -> tuple[float, tuple, Fraction, tuple]:
    fol = [(d, c) for d in ds if (c := fn(d)[0]) is not None]
    regs = [d.regret(c) for d, c in fol]
    lo, hi = rc.boot_ci([d for d, _ in fol], regs)
    xs = [exact(d, c) for d, c in fol]
    return st.mean(regs), (lo, hi), mean(xs), exact_boot_ci([d for d, _ in fol], xs)


def c1227(old: list[rc.Decision], qt: list[rc.Decision], rc_tsv: Path) -> list[dict]:
    rows = tsv_rows(rc_tsv)

    def rec(bench: str, method: str, param: str, col: str) -> str:
        return tsv_value(rows, {"benchmark": bench, "method": method, "param": param}, col,
                         f"12.27 {bench} {method} {param}")
    m, _, xm, _ = rc_row(old, lambda d: rc.abstain(d, 2), nlp_regret)
    same_float(m, rec("nlp", "warning, abstain", "epoch 2", "regret"), "12.27 nlp abstain 2")
    out = [cell("C7", "12.27 nlp (points)", "warning, abstain, epoch 2", "mean regret", 2,
                "0.90", m, f"{m:.2f}", xm)]
    specs = (("C8", "override rule", 1, 0, "lower", "23.62", rc.override),
             ("C9", "early leader", 30, 1, "upper", "0.62", rc.early),
             ("C10", "override rule", 30, 1, "upper", "0.62", rc.override))
    for cid, method, k, i, end, printed, f in specs:
        _, ci, _, xci = rc_row(qt, lambda d, f=f, k=k: f(d, k), stl.regret)
        same_float(ci[i], rec("quicktune", method, f"epoch {k}", ("ci_low", "ci_high")[i]),
                   f"12.27 quicktune {method} {k}")
        out.append(cell(cid, "12.27 quicktune (top-1 points)", f"{method}, epoch {k}",
                        f"mean regret 95% cluster CI, {end} end", 2, printed, ci[i],
                        f"{ci[i]:.2f}", xci[i],
                        "an exact binary value; Python's format rounds the half to even"))
    return out


def c1228_1229(old: list[rc.Decision], nl: list[rc.Decision], st_tsv: Path) -> list[dict]:
    p = stl.point(old, 2, Fraction(0), stl.normalizer(old))
    tr = [d for d in old if stl.is_trusted(d, 2, Fraction(0))]
    x = mean([nlp_regret(d, d.pick) for d in tr])
    same_float(p["regret"], tsv_value(tsv_rows(st_tsv), {"benchmark": "nlp", "budget": "2",
                                                         "threshold": "0.00"}, "regret",
                                      "12.28 nlp 2"), "12.28 nlp 2")
    out = [cell("C11", "12.28 nlp (points)", "epoch 2 (t = 0)", "selective regret", 2, "0.90",
                p["regret"], stl.dec(p["regret"], 2), x),
           cell("C12", "12.29 the new runs against the recorded 3-epoch runs", "epoch 2",
                "RESULTS.md 12.28", 2, "0.90", p["regret"], stl.EXPECTED_T0["nlp"][2][1], x,
                "the 12.28 value, printed from selective_trust.EXPECTED_T0")]
    raw = stl.intervals({}, "nlp", nl, 10, Fraction(0), stl.normalizer(nl))[1]
    tr = [d for d in nl if stl.is_trusted(d, 10, Fraction(0))]
    xci = exact_boot_ci(tr, [nlp_regret(d, d.pick) for d in tr])
    out.append(cell("C13", "12.29 1. Per budget", "epoch 10 (t = 0)",
                    "selective regret 95% CI, upper end", 2, "1.81", raw[1],
                    stl.dec(raw[1], 2), xci[1]))
    return out


def c1230(nl: list[rc.Decision], nf_tsv: Path) -> list[dict]:
    fb = nf.full_floor(nl)
    fx = {d.key: nlp_regret(d, rc.full_best_val(d)[0]) for d in nl}
    seeds = sorted({int(d.key.split("/")[2]) for d in nl})
    per_b = {s: mean([fb[d.key] for d in nl if d.key.endswith(f"/{s}")]) for s in seeds}
    per_x = {s: mean([fx[d.key] for d in nl if d.key.endswith(f"/{s}")]) for s in seeds}
    lo_b, lo_x = min(per_b.values()), min(per_x.values())
    out = [cell("C14", "12.30 nlp (points)", "spread over the 9 estimator seeds", "seed 6", 2,
                "0.33", per_b[6], stl.dec(per_b[6], 2), per_x[6]),
           cell("C15", "12.30 nlp (points)", "spread over the 9 estimator seeds",
                "range, lower end", 2, "0.33", lo_b, stl.dec(lo_b, 2), lo_x)]
    by = {d.key: d for d in nl}
    want = [("static H-score", ""), ("early leader", "epoch 2"), ("warning, abstain", "epoch 2"),
            ("successive halving (factor 3)", "start 2")]
    methods = [m for m in nf.method_list("nlp", nbe.BUDGETS) if (m[0], m[1]) in want]
    rows = {(r["method"], r["param"]): r for r in nf.run_methods(nl, methods)}
    static = rows[("static H-score", "")]["choices"]
    rec = tsv_rows(nf_tsv)

    def rel(method: str, param: str) -> dict:
        ch = rows[(method, param)]["choices"]
        keys = [k for k in by if k in ch]
        fd = [by[k] for k in keys]
        diff_b = [stl.regret(by[k], ch[k]) - fb[k] for k in keys]
        diff_x = [nlp_regret(by[k], ch[k]) - fx[k] for k in keys]
        vs_b = [stl.regret(by[k], ch[k]) - stl.regret(by[k], static[k]) for k in keys]
        vs_x = [nlp_regret(by[k], ch[k]) - nlp_regret(by[k], static[k]) for k in keys]
        r = {"ex_b": mean(diff_b), "ex_x": mean(diff_x),
             "ex_ci_b": rc.boot_ci(fd, [float(v) for v in diff_b]),
             "ex_ci_x": exact_boot_ci(fd, diff_x),
             "vs_ci_b": rc.boot_ci(fd, [float(v) for v in vs_b]),
             "vs_ci_x": exact_boot_ci(fd, vs_x)}
        for col, v in (("excess", r["ex_b"]), ("excess_low", r["ex_ci_b"][0])):
            same_float(v, tsv_value(rec, {"benchmark": "nlp", "method": method, "param": param},
                                    col, f"12.30 {method} {param}"), f"12.30 {method} {param}")
        return r
    el, wa, sh = rel(*want[1]), rel(*want[2]), rel(*want[3])
    out += [cell("C16", "12.30 nlp (points)", "early leader, epoch 2",
                 "excess over the floor 95% CI, lower end", 2, "-0.15", el["ex_ci_b"][0],
                 stl.dec(el["ex_ci_b"][0], 2), el["ex_ci_x"][0]),
            cell("C17", "12.30 nlp (points)", "warning, abstain, epoch 2", "excess over the floor",
                 2, "0.24", wa["ex_b"], stl.dec(wa["ex_b"], 2), wa["ex_x"]),
            cell("C18", "12.30 nlp (points)", "warning, abstain, epoch 2",
                 "excess over the floor 95% CI, lower end", 2, "-0.20", wa["ex_ci_b"][0],
                 stl.dec(wa["ex_ci_b"][0], 2), wa["ex_ci_x"][0]),
            cell("C19", "12.30 nlp (points)", "successive halving (factor 3), start 2",
                 "difference from the static choice 95% CI, lower end", 2, "-2.97",
                 sh["vs_ci_b"][0], stl.dec(sh["vs_ci_b"][0], 2), sh["vs_ci_x"][0]),
            cell("C20", "12.31", "NLP floor sentence (over the 9 seeds)",
                 "range, lower end", 2, "0.33", lo_b, stl.dec(lo_b, 2), lo_x,
                 "the 12.30 range, repeated")]
    return out


def resampling_free(root: Path) -> list[str]:
    pat = re.compile(r"\bimport random\b|\brandom\.|boot_ci|paired_boot")
    hit = [rel for rel in NO_RESAMPLING if pat.search((root / rel).read_text())]
    if hit:
        sys.exit(f"ABORT: {hit} draw resamples; their intervals would need a scan")
    return [Path(r).name for r in NO_RESAMPLING]


def pc5(cells: list[dict], free: list[str]) -> tuple[list[str], str]:
    L = ["## 4. PC-5: exact decimal ties printed toward zero (RESULTS.md 12.22 to 12.31)", "",
         "Each value is recomputed from the inputs in exact arithmetic: NLP outcomes as the "
         "2-place decimals they are, Quick-Tune values as their exact binary values, elapsed "
         "times as whole seconds, StudentBERT compute as the exact sum of the recorded per-epoch "
         "costs; interval endpoints are the exact means of the same regret_compute.boot_ci "
         "resamples. Stored: the value the section's code formats, as a float. Printed: the "
         "section's formatter applied to the stored value; it equals the text of RESULTS.md (md5 "
         f"{RESULTS_MD5}) in every cell. Record's rule: the exact value rounded once, ties half "
         "away from zero. Every listed cell is an exact tie at its printed precision.", "",
         "| cell | section | row | column | exact (Fraction) | exact (6 places) | stored | "
         "printed | record's rule | note |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        L.append(f"| {c['id']} | {c['section']} | {c['row']} | {c['column']} | {c['exact']} | "
                 f"{dec(c['exact'], 6)} | {c['stored']!r} | {c['printed']} | {c['rule']} | "
                 f"{c['note']} |")
    n_toward = sum(abs(Fraction(c["printed"])) < abs(Fraction(c["rule"])) for c in cells)
    L += ["", f"Cells: {len(cells)}; printed one unit toward zero in {n_toward} of them.", "",
          "Bootstrap intervals of 12.24 to 12.26: these sections print none (their modules, "
          f"{', '.join(free)}, draw no resamples), so there were no interval cells to scan. "
          "Interval cells of 12.27 to 12.30 other than those listed were not scanned by this "
          "script.", ""]
    check = (f"check: PC-5 {len(cells)} exact-tie cells, {n_toward} printed toward zero; "
             + "; ".join(f"{c['id']} {c['section']}, {c['row']}, {c['column']}: "
                         f"{c['printed']} -> {c['rule']}" for c in cells))
    return L + [check, ""], check


def resolve(a: argparse.Namespace) -> dict[str, Path]:
    roots = {"code": Path(a.code_root), "task4": Path(a.task4_root),
             "qt": Path(a.quicktune_root)}
    return {k: roots[r] / rel for k, (r, rel, _) in FILES.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Post-hoc diagnostic for the cross-check of "
                                 "2026-12-08, Paper C items PC-1, PC-2, PC-4 and PC-5. " + USAGE)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--task4-root", required=True)
    ap.add_argument("--quicktune-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the input md5 pins")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out.name} already exists; use a new --out")
    code = check_modules(_ROOT, MODULES)
    p = resolve(a)
    inputs = check_inputs(p, {k: (rel, m) for k, (_, rel, m) in FILES.items()}, a.no_pin)
    t4 = Path(a.task4_root)
    task2 = [p[f"task2_{t}"] for t in TARGETS]
    heads = [p["head0"], p["head1"], p["head2"]]
    scores = [p["scores0"], p["scores1"], p["scores2"]]
    old_dirs, new_dirs = [t4 / n for n in OLD_DIRS], [t4 / n for n in NEW_DIRS]

    sb = rc.studentbert(p["trajectories"], p["pairs"], task2)
    old = rc.nlp(heads, old_dirs, scores)
    nl, _ = nbe.extend(old, new_dirs, old_dirs, nbe.EPOCHS)
    qt, _ = rc.quicktune(Path(a.quicktune_root), p["qt_scores"], p["extract_log"])
    runs = []
    for i, (od, nd_) in enumerate(zip(old_dirs, new_dirs, strict=True)):
        group = [d for d in old if nbe.SEED_GROUP[int(d.key.split("/")[2])] == i]
        for root in (od, nd_):
            h = manifest(root, [nbe.run_file(root, d, m) for d in group for m in d.cands])
            if not a.no_pin and h != RUN_MANIFESTS[root.name]:
                sys.exit(f"ABORT: run folder {root.name} manifest md5 {h}, expected "
                         f"{RUN_MANIFESTS[root.name]}")
            runs.append(f"{root.name} {h}")

    l1, k1 = pc1(sb, p["trajectories"])
    l2, k2 = pc2(old, nl)
    l4, k4 = pc4(p["trajectories"], p["qt_scores"], p["extract_log"])
    cells = [c1222(p["executions"], p["kt_tsv"]), c1224_sb(p["trajectories"], p["pairs"]),
             c1224_qt(p["trajectories"], p["ta_tsv"]),
             *c1225(p["trajectories"], p["qt_scores"], p["qr_tsv"]),
             *c1227(old, qt, p["rc_tsv"]), *c1228_1229(old, nl, p["st_tsv"]),
             *c1230(nl, p["nf_tsv"])]
    l5, k5 = pc5(cells, resampling_free(_ROOT))

    L = ["# Paper C items of the results cross-check (2026-12-08)", "",
         "Post-hoc diagnostic for the cross-check of 2026-12-08; it changes no rule and no result.",
         "", "Evidence class: post hoc, descriptive. Fix-list items PC-1, PC-2, PC-4 and PC-5 "
         "(PC-3 needs no computation). Rounding: exact Fractions, rounded once, ties half away "
         "from zero (Decimal ROUND_HALF_UP). Intervals: regret_compute.boot_ci, cluster bootstrap "
         "over targets or tasks, 10,000 resamples, random.Random(0), percentile 95%.", "",
         "Inputs: " + ", ".join(inputs) + ".", "",
         "NLP run folders (manifest md5 over the run files the 90 decisions read): "
         + ", ".join(runs) + ".", "",
         "Code: " + ", ".join(code) + ".", ""]
    if a.no_pin:
        L[2:2] = ["UNPINNED TEST RUN: input md5s were not checked.", ""]
    L += l1 + l2 + l4 + l5 + ["## Check lines", "", k1, k2, k4, k5, ""]
    out.write_text("\n".join(L) + "\n")
    print(f"{out.name} {md5(out)}")
    print("done: " + ("unpinned test run" if a.no_pin else "pinned run"))


if __name__ == "__main__":
    main()
