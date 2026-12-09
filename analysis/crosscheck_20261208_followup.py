from __future__ import annotations

import argparse
import collections
import csv
import json
import statistics as st
import sys
from fractions import Fraction
from pathlib import Path

from analysis import crosscheck_20261208_other as co
from analysis import crosscheck_20261208_paperC as cp
from analysis import noise_floor as nf
from analysis import regret_compute as rc
from analysis import selective_trust as stl

_ROOT = Path(__file__).resolve().parent.parent
MODULES = {"analysis/crosscheck_20261208_paperC.py": "98bf5aafc7ca8e36ed2f8aa8b0e34a67",
           "analysis/crosscheck_20261208_other.py": "f5948fae3972890f81d1d9bc4003be60",
           **{k: cp.MODULES[k] for k in ("analysis/regret_compute.py",
                                         "analysis/selective_trust.py",
                                         "analysis/noise_floor.py",
                                         "analysis/trajectory_analysis.py",
                                         "analysis/qt_reversal.py")}}
BF = "benchmark_final"
FILES = {**{k: cp.FILES[k] for k in ("trajectories", "pairs", "executions", "rc_tsv", "ta_tsv",
                                     "qr_tsv", "scores0", "scores1", "scores2", "qt_scores",
                                     "extract_log", "qt_table", "qt_top1", "qt_train", "qt_eval")},
         **{f"task2_{t}": cp.FILES[f"task2_{t}"] for t in cp.TARGETS},
         "early_ft": ("code", f"{BF}/early_ft_epochs.tsv", "602d8f8e997384835453edcc45e8e6da"),
         "wandb": ("code", "wandb_by_id.jsonl", "5e75c932fc9e133b3283502d9f700623"),
         "mini_top1": ("qt", "mini/mini/eval_top1.json", "9dfcec45df4f9204a09519b8c29bac58")}
SIX = {"42", "1", "2", "3", "4", "5"}
SPREAD_1230 = {1: "0.0004", 2: "0.0009", 3: "0.0001", 4: "0.0001", 5: "0.0004", 42: "0.0003"}
PRINTED_MAX_11 = "0.0700"
FULL_SOURCE = "W&B full precision"
TOL = 1e-5
NMAX = 20000
USAGE = ("PYTHONPATH=. python analysis/crosscheck_20261208_followup.py --code-root . "
         "--task4-root /projects/algl/dai.hany/task4 "
         "--quicktune-root /projects/algl/dai.hany/quicktune "
         "--out benchmark_final/crosscheck_20261208_followup_report.md")


def abort(msg: str) -> None:
    sys.exit(f"ABORT: {msg}")


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def seed_key(s: str) -> tuple[bool, int]:
    return (not s.isdigit(), int(s) if s.isdigit() else 0)


def execution(r: dict) -> tuple[str, str, str]:
    return (r["run_id"], r["log_file"], r["slurm_job_id"])


def f1(executions: Path, nlp_scores: list[Path], qt_scores: Path,
       task2: list[Path]) -> tuple[list[str], str]:
    rows = cp.tsv_rows(executions)
    valid = [r for r in rows if r["valid_for_primary_analysis"] == "yes"]
    excluded = [r for r in rows if r["valid_for_primary_analysis"] != "yes"]
    if not valid:
        abort("F1: executions.tsv has no valid rows")
    by_seed = collections.Counter(r["finetune_seed"] or "(none)" for r in valid)
    ex_seed: dict[str, set] = collections.defaultdict(set)
    for r in valid:
        ex_seed[r["finetune_seed"] or "(none)"].add(execution(r))
    extra_rows = [r for r in valid if r["finetune_seed"] and r["finetune_seed"] not in SIX]
    extra = collections.Counter((r["campaign"], r["track"], r["task"], r["finetune_seed"])
                                for r in extra_rows)
    extra_ex: dict[tuple, set] = collections.defaultdict(set)
    for r in extra_rows:
        extra_ex[(r["campaign"], r["track"], r["task"], r["finetune_seed"])].add(execution(r))
    n_ex = len({execution(r) for r in valid})
    L = ["## F1. Section 0: seeds used by the recorded runs", "",
         "StudentBERT executions (benchmark_final/executions.tsv, tasks "
         f"{', '.join(sorted({r['task'] for r in valid}))}; rows with valid_for_primary_analysis = "
         f"yes: {len(valid)} rows, one per metric, of {n_ex} executions; an execution is a "
         "(run_id, log_file, slurm_job_id) triple), by fine-tuning seed:", "",
         "| fine-tuning seed | executions | rows |", "|---|---|---|"]
    L += [f"| {s} | {len(ex_seed[s])} | {by_seed[s]} |" for s in sorted(by_seed, key=seed_key)]
    L += ["", "Executions with a fine-tuning seed outside 42, 1, 2, 3, 4, 5:", "",
          "| campaign | track | task | seed | executions | rows |", "|---|---|---|---|---|---|"]
    L += [f"| {c} | {t} | {k} | {s} | {len(extra_ex[(c, t, k, s)])} | {n} |"
          for (c, t, k, s), n in sorted(extra.items())]
    off = [r for r in excluded if r["finetune_seed"] and r["finetune_seed"] not in SIX]
    off_ex: dict[tuple, set] = collections.defaultdict(set)
    for r in off:
        off_ex[(r["campaign"], r["track"], r["task"], r["finetune_seed"],
                r["exclusion_reason"])].add(execution(r))
    L += ["", f"Rows outside the primary analysis (valid_for_primary_analysis not yes): "
          f"{len(excluded)} rows of {len({execution(r) for r in excluded})} executions; those "
          "with a fine-tuning seed outside the six:", "",
          "| campaign | track | task | seed | exclusion reason | executions |",
          "|---|---|---|---|---|---|"]
    L += [f"| {c} | {t} | {k} | {s} | {e} | {len(v)} |"
          for (c, t, k, s, e), v in sorted(off_ex.items())]
    L += ["", "NLP estimator scores (each NLP short fine-tune uses its estimator seed):", "",
          "| file | seeds | records |", "|---|---|---|"]
    nlp_all: set[int] = set()
    for p in nlp_scores:
        rs = jsonl(p)
        seeds = sorted({int(r["seed"]) for r in rs})
        nlp_all |= set(seeds)
        L.append(f"| {p.name} | {', '.join(map(str, seeds))} | {len(rs)} |")
    qs = sorted({int(r["seed"]) for r in jsonl(qt_scores)})
    ks = sorted({int(r["seed"]) for p in task2 for r in jsonl(p)})
    L += ["", f"Quick-Tune estimator seeds (qt_scores.jsonl): {', '.join(map(str, qs))}. "
          f"StudentBERT estimator seeds (the {len(task2)} tg1_task2_kt files): "
          f"{', '.join(map(str, ks))}.", ""]
    kt = sorted(int(s) for s in by_seed if s.isdigit())
    check = (f"check: F1 StudentBERT fine-tuning seeds {', '.join(map(str, kt))}; outside the six: "
             + "; ".join(f"{c} {t} {k} seed {s} {len(extra_ex[(c, t, k, s)])} executions"
                         for (c, t, k, s), _ in sorted(extra.items()))
             + f"; NLP estimator seeds {', '.join(map(str, sorted(nlp_all)))}"
             + f"; Quick-Tune estimator seeds {', '.join(map(str, qs))}"
             + f"; StudentBERT estimator seeds {', '.join(map(str, ks))}"
             + f"; outside the primary analysis {len(excluded)} rows, seeds outside the six in "
             + f"{len({execution(r) for r in off})} executions")
    return L + [check, ""], check


def full_best(eft: Path) -> dict[tuple[str, str, str], str]:
    out: dict[tuple[str, str, str], str] = {}
    for r in cp.tsv_rows(eft):
        if r["best_val_source"] != FULL_SOURCE:
            abort(f"F2: {r['target']} {r['candidate']} seed {r['finetune_seed']}: "
                  f"best_val_source {r['best_val_source']!r}")
        key = (r["target"], r["finetune_seed"], r["candidate"])
        if out.setdefault(key, r["best_val_auc"]) != r["best_val_auc"]:
            abort(f"F2: {key}: two best_val_auc values")
    return out


def f2(sb: list[rc.Decision], eft: Path, traj: Path, floor_recorded: str = cp.FLOOR_RECORDED,
       spread_recorded: dict | None = None) -> tuple[list[str], str]:
    fb = full_best(eft)
    rows = cp.pc1_rows(sb)
    recs = []
    for d, r in zip(sb, rows, strict=True):
        t, s = d.key.split("/")
        full = {}
        for c in d.cands:
            if (t, s, c) not in fb:
                abort(f"F2: {d.key} {c}: no full-precision best validation AUC")
            full[c] = co.frac(fb[(t, s, c)])
            if co.rhu(full[c], 4) != co.rhu(co.frac(max(d.curves[c])), 4):
                abort(f"F2: {d.key} {c}: full precision {fb[(t, s, c)]} does not round to the "
                      f"4 dp maximum {max(d.curves[c])!r}")
        top = max(full.values())
        at_top = [c for c in d.cands if full[c] == top]
        recs.append({"key": d.key, "full": full, "text": {c: fb[(t, s, c)] for c in d.cands},
                     "at_top": at_top, "row": r, "reg": stl.regret(d, at_top[0])})
    uniq = sum(len(x["at_top"]) == 1 for x in recs)
    same_f = sum(x["at_top"] == [x["row"]["pick_h"]] for x in recs)
    same_n = sum(x["at_top"] == [x["row"]["pick_n"]] for x in recs)
    m = cp.mean([Fraction(x["reg"]) for x in recs])
    m_f = cp.mean([Fraction(x["row"]["reg_h"]) for x in recs])
    if cp.dec(m_f, 4) != floor_recorded:
        abort(f"F2: the floor by rule F is {cp.dec(m_f, 4)}, RESULTS.md 12.30 records "
              f"{floor_recorded}")
    zero = sum(x["reg"] == 0 for x in recs)
    tied = [x for x in recs if len(x["row"]["tied"]) > 1]
    L = ["## F2. PC-1: the decisions tied at 4 dp, at full precision", "",
         f"{len(recs)} StudentBERT decisions (regret_compute.studentbert). Full precision: "
         "best_val_auc of benchmark_final/early_ft_epochs.tsv (source \"W&B full precision\", the "
         "W&B best/val_auc), which rounds to the 4 dp maximum of the stored validation AUC for "
         "every candidate of every decision. Rule F: the floor's rule (ties by H-score order); "
         "rule N: ties by candidate name.", "",
         "| decision | candidates tied at 4 dp | full-precision best validation AUC | higher at "
         "full precision | gap (higher minus the next) | pick, rule F | pick, rule N |",
         "|---|---|---|---|---|---|---|"]
    for x in tied:
        vals = "; ".join(f"{c} {x['text'][c]}" for c in x["row"]["tied"])
        tv = sorted((x["full"][c] for c in x["row"]["tied"]), reverse=True)
        L.append(f"| {x['key']} | {', '.join(x['row']['tied'])} | {vals} | "
                 f"{', '.join(x['at_top'])} | {float(tv[0] - tv[1]):.2g} | {x['row']['pick_h']} | "
                 f"{x['row']['pick_n']} |")
    L += ["", f"Decisions with a single maximum at full precision: {uniq} of {len(recs)}. The "
          f"full-precision maximum is the pick of rule F in {same_f} of {len(recs)} and the pick "
          f"of rule N in {same_n} of {len(recs)}.", "",
          f"Floor with the full-precision maximum as the pick: mean regret {cp.dec(m, 9)}, "
          f"rounded once {cp.dec(m, 4)}, zero regret {zero} of {len(recs)}; rule F gives "
          f"{cp.dec(m_f, 9)} ({cp.dec(m_f, 4)}).", ""]
    sl, sk = f2_spread(sb, fb, traj, SPREAD_1230 if spread_recorded is None else spread_recorded)
    check = (f"check: F2 {len(tied)} decisions tied at 4 dp, {uniq} of {len(recs)} with a single "
             f"maximum at full precision; full-precision pick equals rule F in {same_f} and rule "
             f"N in {same_n} of {len(recs)}; floor {cp.dec(m, 4)} ({cp.dec(m, 9)}), zero regret "
             f"{zero} of {len(recs)}; {sk}")
    return L + sl + [check, ""], check


def f2_spread(sb: list[rc.Decision], fb: dict, traj: Path,
              recorded: dict) -> tuple[list[str], str]:
    curves = nf.sb_seed_curves(traj)
    spread4 = nf.sb_spread(sb, curves)
    if {s: cp.dec(v, 4) for s, v in spread4.items()} != recorded:
        abort("F2: the recorded-rule spread differs from the values RESULTS.md 12.30 prints")
    targets = {d.cluster: d for d in sb}
    seeds = sorted({s for _, s in curves})
    full_sp, tied, moved, multi = {}, [], [], []
    for s in seeds:
        regs = []
        for t, d in sorted(targets.items()):
            cv = curves[(t, s)]
            best4 = {c: max(cv[c].values()) for c in cv}
            full = {}
            for c in cv:
                if (t, str(s), c) not in fb:
                    abort(f"F2: {t} seed {s} {c}: no full-precision best validation AUC")
                full[c] = co.frac(fb[(t, str(s), c)])
                if co.rhu(full[c], 4) != co.rhu(co.frac(best4[c]), 4):
                    abort(f"F2: {t} seed {s} {c}: full precision does not round to the 4 dp "
                          "maximum")
            at4 = [c for c in cv if best4[c] == max(best4.values())]
            atf = sorted(c for c in cv if full[c] == max(full.values()))
            if len(at4) > 1:
                tied.append(f"{t}/{s}")
            if len(atf) > 1:
                multi.append(f"{t}/{s}")
            if atf[0] != nf.argmax_by_name(best4):
                moved.append(f"{t}/{s}")
            regs.append(stl.regret(d, atf[0]))
        full_sp[s] = cp.mean([Fraction(r) for r in regs])
    n = len(seeds) * len(targets)
    L = ["Spread over the fine-tuning seeds (12.30: each seed's pick by best validation AUC, mean "
         "regret over the 7 targets). Recorded rule: the 4 dp stored values, ties to the "
         "candidate name (noise_floor.sb_spread); full precision: the W&B best validation AUC.",
         "", "| fine-tuning seed | spread, recorded rule (4 places) | spread, full precision (9 "
         "places) | rounded once |", "|---|---|---|---|"]
    for s in seeds:
        L.append(f"| {s} | {cp.dec(spread4[s], 4)} | {cp.dec(full_sp[s], 9)} | "
                 f"{cp.dec(full_sp[s], 4)} |")
    r4 = f"{cp.dec(min(spread4.values()), 4)} to {cp.dec(max(spread4.values()), 4)}"
    rf = f"{cp.dec(min(full_sp.values()), 4)} to {cp.dec(max(full_sp.values()), 4)}"
    L += ["", f"Target-seed cells: {n}; tied at 4 dp: {len(tied)} ({', '.join(tied)}); with more "
          f"than one maximum at full precision: {len(multi)}; pick changed at full precision: "
          f"{len(moved)} ({', '.join(moved)}). Range of the spread: recorded rule {r4}, full "
          f"precision {rf}.", ""]
    check = (f"spread cells tied at 4 dp {len(tied)} of {n}, picks changed {len(moved)}; spread "
             f"range recorded rule {r4}, full precision {rf}")
    return L, check


def f3(copies: list[co.Copy], printed: dict | None = None,
       printed_max: str = PRINTED_MAX_11) -> tuple[list[str], str]:
    pairs: dict[tuple[str, int, int], list[co.Copy]] = collections.defaultdict(list)
    for c in copies:
        m = co.N1366.match(c.name)
        if m:
            pairs[(m.group(1), int(m.group(3)), int(m.group(4)))].append(c)
    res = {}
    for tgt in ("assist2017", "junyi"):
        for dr in (1, 2):
            db, dw = [], []
            for s in co.SEEDS6:
                v = pairs.get((tgt, dr, s), [])
                if len(v) != 2:
                    abort(f"F3: {tgt} d{dr} seed {s} has {len(v)} executions, expected 2")
                db.append(abs(v[0].banner - v[1].banner))
                dw.append(abs(v[0].wandb - v[1].wandb))
            db.sort()
            dw.sort()
            res[(tgt, dr)] = ((db[2] + db[3]) / 2, db[-1], (dw[2] + dw[3]) / 2, dw[-1])
    L = ["## F3. Section 11, the 1,366 row: duplicate-execution medians on both bases", "",
         f"{len(copies)} executions joined (log View run id to the W&B export; every 4 dp log "
         "banner equals its W&B test/auc rounded to 4 dp). Per target and pretraining draw: the "
         "median and the largest absolute difference over the 6 seed pairs. Exact values, then "
         "rounded once to 4 dp (ties half away from zero).", "",
         "| target, draw | median, banners (exact) | rounded | median, W&B full precision (9 "
         "places) | rounded | max, banners | max, W&B (6 places) |",
         "|---|---|---|---|---|---|---|"]
    for (tgt, dr), (mb, xb, mw, xw) in res.items():
        L.append(f"| {tgt} d{dr} | {co.exact_str(mb)} | {co.fmt(mb, 4)} | {co.fmt(mw, 9)} | "
                 f"{co.fmt(mw, 4)} | {co.exact_str(xb, places=4)} | {co.fmt(xw, 6)} |")
    for key, pr in (co.PRINTED_11 if printed is None else printed).items():
        mb = res[key][0]
        ok = {co.fmt(mb, 4), co.fmt_tz(mb, 4, sign=False)} if co.is_tie(mb, 4) else {co.fmt(mb, 4)}
        if pr not in ok:
            abort(f"F3: {key} banner median {co.exact_str(mb)}, section 11 prints {pr}")
    if co.exact_str(max(v[1] for v in res.values()), places=4) != printed_max:
        abort(f"F3: the largest banner difference is not the printed {printed_max}")
    mbs = [v[0] for v in res.values()]
    mws = [v[2] for v in res.values()]
    xb = max(v[1] for v in res.values())
    xw = max(v[3] for v in res.values())
    rng_b = f"{co.fmt(min(mbs), 4)} to {co.fmt(max(mbs), 4)}"
    rng_w = f"{co.fmt(min(mws), 4)} to {co.fmt(max(mws), 4)}"
    L += ["", f"Range of the medians: banners {rng_b}, largest difference "
          f"{co.exact_str(xb, places=4)}; W&B full precision {rng_w}, largest difference "
          f"{co.fmt(xw, 4)}.", ""]
    check = (f"check: F3 duplicate medians, banners {rng_b} (max {co.exact_str(xb, places=4)}); "
             f"W&B full precision {rng_w} (max {co.fmt(xw, 4)}); assist2017 d2 "
             f"{co.fmt(res[('assist2017', 2)][2], 9)} at full precision")
    return L + [check, ""], check


def smallest_n(vals: list[float]) -> int:
    for n in range(1, NMAX + 1):
        if all(abs(v - 100 * round(v * n / 100) / n) <= TOL for v in vals):
            return n
    abort(f"F4: no evaluation-set size up to {NMAX} fits the values {vals[:3]}")
    return 0


def snap(v: float, n: int) -> Fraction:
    return Fraction(100 * round(Fraction(v) * n / 100), n)


def snap_runs(top1: dict) -> tuple[dict[str, list[Fraction]], dict[str, int]]:
    out: dict[str, list[Fraction]] = {}
    n_of: dict[str, int] = {}
    for runs in top1.values():
        for rid, vals in runs.items():
            n_of[rid] = smallest_n(vals)
            out[rid] = [snap(v, n_of[rid]) for v in vals]
    return out, n_of


def run_stats(rids: set[str], top1: dict, S: dict, n_of: dict) -> dict:
    vals = {rid: v for runs in top1.values() for rid, v in runs.items() if rid in rids}
    task = {rid: t for t, runs in top1.items() for rid in runs if rid in rids}
    if set(vals) != rids:
        abort("F4: a run the cells read is not in eval_top1.json")
    pairs = [(v, s) for rid in rids for v, s in zip(vals[rid], S[rid], strict=True)]
    top_n: dict[str, int] = {}
    for rid in rids:
        top_n[task[rid]] = max(top_n.get(task[rid], 0), n_of[rid])
    return {"runs": len(rids), "values": len(pairs), "tasks": len(top_n),
            "nearest": sum(float(s) == v for v, s in pairs),
            "dev": max(abs(Fraction(v) - s) for v, s in pairs),
            "max_n": max(top_n.values()),
            "nondiv": sum(top_n[task[rid]] % n_of[rid] != 0 for rid in rids),
            "const": sum(len(set(vals[rid])) == 1 for rid in rids),
            "min_n_varying": min((n_of[rid] for rid in rids if len(set(vals[rid])) > 1),
                                 default=0),
            "n": collections.Counter(n_of[rid] for rid in rids)}


def traj_runs(traj: Path, bench: str) -> set[str]:
    return {r["run_id"] for r in cp.tsv_rows(traj) if r["benchmark"] == bench}


def traj_curves(traj: Path, bench: str, S: dict) -> dict:
    cv: dict = collections.defaultdict(dict)
    for r in cp.tsv_rows(traj):
        if r["benchmark"] != bench:
            continue
        raw, e = float(r["score"]), int(r["epoch"])
        s = S[r["run_id"]][e - 1]
        if abs(Fraction(raw) - s) > Fraction(TOL):
            abort(f"F4: {bench} {r['run_id']} epoch {e}: stored {raw!r} is not its snapped value")
        cv[(r["target"], r["candidate"])][e] = (raw, s)
    return cv


def c3_kn(traj: Path, S: dict, exact: Fraction) -> dict:
    cv = traj_curves(traj, "quicktune_mini", S)
    tasks = sorted({t for t, _ in cv})
    reg_b, reg_s, moved = [], [], 0
    for t in tasks:
        cs = sorted(c for tt, c in cv if tt == t)
        lead = {}
        for i in (0, 1):
            sc = {c: cv[(t, c)][40][i] for c in cs}
            lead[i] = min(c for c in sc if sc[c] == max(sc.values()))
        moved += lead[0] != lead[1]
        fin_b = {c: Fraction(cv[(t, c)][50][0]) for c in cs}
        fin_s = {c: cv[(t, c)][50][1] for c in cs}
        reg_b.append(max(fin_b.values()) - fin_b[lead[0]])
        reg_s.append(max(fin_s.values()) - fin_s[lead[1]])
    if cp.mean(reg_b) != exact:
        abort("F4: C3 the binary recomputation differs from the cross-check's exact value")
    return {"id": "C3", "binary": exact, "kn": cp.mean(reg_s),
            "note": f"{len(tasks)} tasks; leader changes on the snapped values: {moved}"}


def c456_kn(traj: Path, qt_scores: Path, S: dict, exact: dict[int, Fraction]) -> list[dict]:
    cv = traj_curves(traj, "quicktune_micro", S)
    cands = collections.defaultdict(list)
    for t, c in cv:
        cands[t].append(c)
    scores: dict = collections.defaultdict(dict)
    for r in jsonl(qt_scores):
        if r["score"] is not None:
            scores[(r["estimator"], r["task"], r["seed"])][r["model"]] = r["score"]
    seeds = sorted({k[2] for k in scores})
    recs = []
    for t in sorted(cands):
        code = t.rsplit("/", 1)[1]
        for s in seeds:
            sc = scores[(cp.qr.PRIMARY, code, s)]
            pick = min(c for c in sc if sc[c] == max(sc.values()))
            rec: dict = {"key": (code, s), "flags": {}, "reg": {}}
            for i in (0, 1):
                rec["flags"][i] = [max(cv[(t, c)][k][i] for c in cands[t] if c != pick)
                                   > cv[(t, pick)][k][i] for k in (1, 2, 3)]
                fin = {c: Fraction(cv[(t, c)][50][i]) for c in cands[t]}
                rec["reg"][i] = max(fin.values()) - fin[pick]
            recs.append(rec)
    out = []
    for k in (1, 2, 3):
        fb = [r for r in recs if not r["flags"][0][k - 1]]
        fs = [r for r in recs if not r["flags"][1][k - 1]]
        if cp.mean([r["reg"][0] for r in fb]) != exact[k]:
            abort(f"F4: C{3 + k} the binary recomputation differs from the cross-check")
        same = [r["key"] for r in fb] == [r["key"] for r in fs]
        out.append({"id": f"C{3 + k}", "binary": exact[k],
                    "kn": cp.mean([r["reg"][1] for r in fs]),
                    "note": f"budget {k}; followed {len(fb)}, on the snapped values {len(fs)} "
                            f"({'the same' if same else 'a different'} set)"})
    return out


def qt_snapped(qt: list[rc.Decision], qt_root: Path,
               S: dict) -> tuple[list[rc.Decision], set[str]]:
    d0 = qt_root / "micro" / "micro"
    with (d0 / "unnormalized_args_table.csv").open() as fh:
        table = list(csv.DictReader(fh))
    idc = list(table[0])[0]
    top1 = json.load((d0 / "eval_top1.json").open())
    task_of = {rid: t for t, runs in top1.items() for rid in runs}
    runs: dict = collections.defaultdict(list)
    for r in table:
        m = [k[len("cat__model_"):] for k, v in r.items()
             if k.startswith("cat__model_") and float(v or 0)]
        if len(top1[task_of[r[idc]]][r[idc]]) >= rc.QT_EPOCHS:
            runs[(task_of[r[idc]].rsplit("/", 1)[1], m[0])].append(r[idc])
    kept = {k: rs for k, rs in runs.items() if len(rs) >= rc.QT_MIN_RUNS}
    curves = {k: [st.median(S[rid][e] for rid in rs) for e in range(rc.QT_EPOCHS)]
              for k, rs in kept.items()}
    out = []
    for d in qt:
        cv = {c: curves[(d.cluster, c)] for c in d.cands}
        for c in d.cands:
            if any(abs(Fraction(a) - b) > Fraction(TOL)
                   for a, b in zip(d.curves[c], cv[c], strict=True)):
                abort(f"F4: {d.key} {c}: a snapped curve value is not within {TOL} of the stored")
        hs = {c: -i for i, c in enumerate(d.order)}
        n = rc.Decision(d.bench, d.cluster, d.key, {c: cv[c][-1] for c in d.cands}, hs, cv,
                        d.costs, d.static_s, d.margin, static_on_axis=False)
        if n.order != d.order:
            abort(f"F4: {d.key}: the H-score order changed")
        out.append(n)
    return out, {rid for rs in kept.values() for rid in rs}


def c8_10_kn(qt: list[rc.Decision], qs: list[rc.Decision], rc_tsv: Path) -> list[dict]:
    rows = cp.tsv_rows(rc_tsv)
    out = []
    for cid, method, k, i, f in (("C8", "override rule", 1, 0, rc.override),
                                 ("C9", "early leader", 30, 1, rc.early),
                                 ("C10", "override rule", 30, 1, rc.override)):
        _, ci, _, xci = cp.rc_row(qt, lambda d, f=f, k=k: f(d, k), stl.regret)
        cp.same_float(ci[i], cp.tsv_value(rows, {"benchmark": "quicktune", "method": method,
                                                 "param": f"epoch {k}"},
                                          ("ci_low", "ci_high")[i], f"F4 {cid}"), f"F4 {cid}")
        ch_b = [f(d, k)[0] for d in qt]
        ch_s = [f(d, k)[0] for d in qs]
        kci = cp.exact_boot_ci(qs, [d.best - d.outcome[c] for d, c in zip(qs, ch_s, strict=True)])
        moved = sum(a != b for a, b in zip(ch_b, ch_s, strict=True))
        out.append({"id": cid, "binary": xci[i], "kn": kci[i],
                    "note": f"{method}, epoch {k}, CI {('lower', 'upper')[i]} end; choices "
                            f"changed on the snapped values: {moved} of {len(qt)}"})
    return out


def f4(cells: list[dict], stats: dict[str, dict]) -> tuple[list[str], str]:
    L = ["## F4. PC-5: the Quick-Tune ties on the snapped accuracies", "",
         "Snapped accuracy: 100 k / n with n the smallest evaluation-set size (up to "
         f"{NMAX}) for which all 50 stored values of the run lie within {TOL} of a multiple of "
         "100 / n; n is inferred from the values, not read from Quick-Tune's split code. Cells "
         "C3 to C10 of PC-5 are recomputed exactly on the snapped values, with the same rules "
         "and the same regret_compute.boot_ci resamples. The statistics below cover only the "
         "runs those cells read. Largest n: the largest inferred n over the runs read; runs whose "
         "n does not divide the largest n of their task: a run on a different evaluation set "
         "would show here. A run whose 50 values are all equal fits the coarsest grid that holds "
         "its value, so for a constant run n is not an evaluation-set size.", "",
         "| runs read | runs | tasks | values | stored value is the nearest double of the snapped "
         "value | largest deviation | largest n | runs whose n does not divide their task's "
         "largest n | constant runs | smallest n of a non-constant run | inferred n (runs) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in stats.items():
        ns = ", ".join(f"{n} ({c})" for n, c in sorted(s["n"].items()))
        L.append(f"| {name} | {s['runs']} | {s['tasks']} | {s['values']} | {s['nearest']} | "
                 f"{float(s['dev']):.3g} | {s['max_n']} | {s['nondiv']} | {s['const']} | "
                 f"{s['min_n_varying']} | {ns} |")
    L += ["", "| cell | exact on the stored binary values | exact on the snapped values | equal "
          "| exact tie at 2 places | record's rule | note |", "|---|---|---|---|---|---|---|"]
    for c in cells:
        L.append(f"| {c['id']} | {c['binary']} | {c['kn']} | "
                 f"{'yes' if c['binary'] == c['kn'] else 'no'} | "
                 f"{'yes' if cp.is_tie(c['kn'], 2) else 'no'} | {cp.dec(c['kn'], 2)} | "
                 f"{c['note']} |")
    same = sum(c["binary"] == c["kn"] for c in cells)
    ties = sum(cp.is_tie(c["kn"], 2) for c in cells)
    dev = max(s["dev"] for s in stats.values())
    max_n = max(s["max_n"] for s in stats.values())
    nondiv = sum(s["nondiv"] for s in stats.values())
    spacing = Fraction(100, max_n)
    L += ["", f"Cells: {len(cells)}; equal on both readings {same}; exact ties at 2 places on "
          f"the snapped values {ties}. Largest deviation of a value read {float(dev):.3g}, "
          f"against the tolerance {TOL} and the smallest grid spacing 100 / {max_n} = "
          f"{float(spacing):.3g}; runs off their task's grid: {nondiv}.", ""]
    check = (f"check: F4 {len(cells)} Quick-Tune cells, {same} equal on the stored and the "
             f"snapped values, {ties} exact ties at 2 places on the snapped values; largest "
             f"deviation of a value read {float(dev):.3g} (tolerance {TOL}, smallest spacing "
             f"{float(spacing):.3g}); runs off their task's grid {nondiv}; "
             + "; ".join(f"{c['id']} {cp.dec(c['kn'], 2)}" for c in cells))
    return L + [check, ""], check


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Post-hoc diagnostic: the open items of the "
                                 "2026-12-08 cross-check (section 0 seeds, PC-1 at full "
                                 "precision, section 11 duplicate medians, PC-5 on snapped "
                                 "accuracies). " + USAGE)
    ap.add_argument("--code-root", required=True)
    ap.add_argument("--task4-root", required=True)
    ap.add_argument("--quicktune-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the input md5 pins")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        abort(f"{out.name} already exists; use a new --out")
    code = cp.check_modules(_ROOT, MODULES)
    roots = {"code": Path(a.code_root), "task4": Path(a.task4_root),
             "qt": Path(a.quicktune_root)}
    p = {k: roots[r] / rel for k, (r, rel, _) in FILES.items()}
    inputs = cp.check_inputs(p, {k: (rel, m) for k, (_, rel, m) in FILES.items()}, a.no_pin)
    logs, h = co.log_group(roots["code"], "s11_n1366", a.no_pin)
    inputs.append(f"log group s11_n1366 ({' + '.join(co.LOG_GROUPS['s11_n1366'])}): "
                  f"{len(logs)} files, manifest md5 {h}")

    l1, k1 = f1(p["executions"], [p["scores0"], p["scores1"], p["scores2"]], p["qt_scores"],
                [p[f"task2_{t}"] for t in cp.TARGETS])
    sb = rc.studentbert(p["trajectories"], p["pairs"], [p[f"task2_{t}"] for t in cp.TARGETS])
    l2, k2 = f2(sb, p["early_ft"], p["trajectories"])
    wb = co.load_wandb(p["wandb"])
    copies = co.join(logs, wb, co.KT_HEAD, co.AUC_LINE, lambda n: bool(co.N1366.match(n)))
    l3, k3 = f3(copies)

    top_micro = json.load(p["qt_top1"].open())
    top_mini = json.load(p["mini_top1"].open())
    s_micro, n_micro = snap_runs(top_micro)
    s_mini, n_mini = snap_runs(top_mini)
    c3 = cp.c1224_qt(p["trajectories"], p["ta_tsv"])
    c456 = cp.c1225(p["trajectories"], p["qt_scores"], p["qr_tsv"])
    qt, _ = rc.quicktune(roots["qt"], p["qt_scores"], p["extract_log"])
    qs, curve_runs = qt_snapped(qt, roots["qt"], s_micro)
    cells = [c3_kn(p["trajectories"], s_mini, c3["exact"]),
             *c456_kn(p["trajectories"], p["qt_scores"], s_micro,
                      {int(c["row"].split()[1]): c["exact"] for c in c456}),
             *c8_10_kn(qt, qs, p["rc_tsv"])]
    stats = {"mini, trajectories.tsv (C3)":
             run_stats(traj_runs(p["trajectories"], "quicktune_mini"), top_mini, s_mini, n_mini),
             "micro, trajectories.tsv (C4 to C6)":
             run_stats(traj_runs(p["trajectories"], "quicktune_micro"), top_micro, s_micro,
                       n_micro),
             "micro, the median curves of regret_compute.quicktune (C8 to C10)":
             run_stats(curve_runs, top_micro, s_micro, n_micro)}
    l4, k4 = f4(cells, stats)

    L = ["# Follow-up to the results cross-check (2026-12-08)", "",
         "Post-hoc diagnostic for the cross-check of 2026-12-08; it changes no rule and no "
         "result.", "",
         "Evidence class: post hoc, descriptive. Items: F1 section 0 seeds; F2 PC-1 at full "
         "precision; F3 section 11 duplicate medians; F4 PC-5 on snapped Quick-Tune accuracies. "
         "Rounding: exact Fractions, rounded once, ties half away from zero.", "",
         "Inputs: " + ", ".join(inputs) + ".", "",
         "Code: " + ", ".join(code) + ".", ""]
    if a.no_pin:
        L[2:2] = ["UNPINNED TEST RUN: input md5s were not checked.", ""]
    L += l1 + l2 + l3 + l4 + ["## Check lines", "", k1, k2, k3, k4, ""]
    out.write_text("\n".join(L) + "\n")
    print(f"{out.name} {cp.md5(out)}")
    print("done: " + ("unpinned test run" if a.no_pin else "pinned run"))


if __name__ == "__main__":
    main()
