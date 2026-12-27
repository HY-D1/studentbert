from __future__ import annotations

import argparse
import csv
import functools
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import rankdata

from analysis import paperB_c1_skill_table as c1
from analysis import paperB_c3_layer_mean as c3
from analysis import paperB_stats as pb
from analysis import task4_evaluate as t4
from analysis.evaluate_estimators import load_gold

ROOT = Path(__file__).resolve().parents[1]
CODE = {"docs/paperB_seed_noise_and_checks_design.md": "9315bc2d3355d072827d152c3278a0af",
        "analysis/paperB_c3_layer_mean.py": "57d9c6ff99f8941d0fd286dde38c7085",
        "analysis/paperB_c6_vision.py": "78e40705383c134c0124ff3aef0dcf02",
        **c3.MODULES}
FILES = {"executions": c1.EXECUTIONS_MD5, "frozen_cells": c3.FROZEN_CELLS_MD5,
         "scores": c3.NLP_SCORES_MD5, "gold": c3.NLP_GOLD_MD5,
         "kt_tuned": "ecbbd013a7cfff0a9f72cb0bca6dcf5c",
         "nlp_own": "5378abdb25a8c498b45492f9e25b5e51",
         "c6_gold": "b5bdd82cc27c71dd81628bf9d213e63d",
         "c6_table": "3428cf54656de1aa72feeb2f663dfbcf"}
ESTS = c3.PRIMARY
DRAWS, REPEATS = 2000, 500
TOL = 1e-12
ALPHA, SIZE_LIMIT, POWER_LIMIT = 0.05, 0.07, 0.80
MIN_R = 0.5
SIZES = {"knowledge tracing": (7, 6, 7, False), "NLP": (7, 5, 5, True),
         "standard zoo": (11, 3, 7, False), "heterogeneous zoo": (12, 3, 7, False)}
CORRS, RELS = (1.0, 0.8, 0.5), (0.3, 0.6, 0.9)
NOISY_FACTOR, NOISY_TARGETS, NOISY_CORRS = 10.0, (0, 1, 2), (1.0, 0.5)
ZOO_NAMES = {"standard": "standard zoo", "hetero": "heterogeneous zoo"}
NOISY_MODEL = "convnextv2_base.fcmae"
TUNED_GAPS = {("KT four-rate", "hscore"): "+0.2942", ("KT four-rate", "logme"): "+0.2925",
              ("NLP 5e-5", "hscore"): "+0.2988", ("NLP 5e-5", "logme"): "+0.2500"}
OLD_TARGETS = ("cifar100", "pets", "eurosat", "bloodmnist")
NEW_TARGETS = ("dermamnist_c", "aircraft", "dtd")


@functools.cache
def f_quantile(p: float, dfn: int, dfd: int) -> float:
    return float(f_dist.ppf(p, dfn, dfd))


def reliability(means: np.ndarray, mse: float, seeds: int, df: int) -> dict:
    msb = seeds * float(np.var(means, ddof=1))
    if not (msb > 0 and mse > 0):
        sys.exit(f"ABORT: MSB {msb!r} and MSE {mse!r} must be positive")
    k = len(means) - 1
    r = 1 - mse / msb
    lo, hi = (1 - f_quantile(p, k, df) * mse / msb for p in (0.975, 0.025))
    return {"mse": mse, "msb": msb, "S": seeds, "df": df, "R": r, "lo": lo, "hi": hi,
            "reliable": r >= MIN_R and lo > 0}


def unit_ranks(x: np.ndarray) -> np.ndarray:
    r = rankdata(x, axis=-1)
    r = r - r.mean(axis=-1, keepdims=True)
    norm = np.sqrt((r * r).sum(axis=-1, keepdims=True))
    if not (norm > 0).all():
        sys.exit("ABORT: a constant ranking has no Spearman correlation")
    return r / norm


def target(name: str, frozen, ests: dict, means: np.ndarray, noise: dict, models=()) -> dict:
    m = len(means)
    for what, x in (("frozen", frozen), *((e, r) for e, rs in ests.items() for r in rs or ())):
        if len(x) != m or not np.isfinite(x).all():
            sys.exit(f"ABORT: {name} {what} does not hold {m} finite values")
    uf, um = unit_ranks(np.asarray(frozen, float)), unit_ranks(means)
    out = {"name": name, "frozen": np.asarray(frozen, float), "means": means,
           "models": tuple(models), **noise, "ests": {}}
    for e, rs in ests.items():
        if rs is None:
            out["ests"][e] = None
            continue
        u = np.stack([unit_ranks(np.asarray(r, float)) for r in rs])
        out["ests"][e] = {"units": u, "rho_frozen": float((u @ uf).mean()),
                          "rho_each": u @ um, "gap": float((u @ uf - u @ um).mean())}
    return out


def from_seeds(name: str, y, frozen, ests: dict, means=None, models=()) -> dict:
    y = np.asarray(y, float)
    m, s = y.shape
    if s < 2 or not np.isfinite(y).all():
        sys.exit(f"ABORT: {name} needs finite scores of at least 2 seeds for every model")
    means = np.array([st.mean(r) for r in y.tolist()]) if means is None else np.asarray(means, float)
    if abs(means - y.mean(axis=1)).max() > 1e-9:
        sys.exit(f"ABORT: {name} model means differ from the mean over their seeds")
    c = y - y.mean(axis=0, keepdims=True)
    left = c - c.mean(axis=1, keepdims=True)
    df = (m - 1) * (s - 1)
    noise = reliability(means, float((left**2).sum()) / df, s, df)
    return target(name, frozen, ests, means, noise, models)


def from_sds(name: str, means, sds, seeds: int, frozen, ests: dict, models=()) -> dict:
    means, sds = np.asarray(means, float), np.asarray(sds, float)
    noise = reliability(means, float((sds**2).mean()), seeds, len(means) * (seeds - 1))
    return target(name, frozen, ests, means, noise, models)


def fake_means(t: dict, draws: int, rng: np.random.Generator) -> np.ndarray:
    m = len(t["means"])
    place = rankdata(t["frozen"], method="dense")
    if place.max() == m:
        base = np.sort(t["means"])[place - 1][None, :]
    else:
        order = (place + rng.random((draws, m))).argsort(axis=1).argsort(axis=1)
        base = np.sort(t["means"])[order]
    avg = t["means"].mean()
    shrunk = avg + math.sqrt(max(t["R"], 0.0)) * (base - avg)
    return shrunk + math.sqrt(t["mse"] / t["S"]) * rng.standard_normal((draws, m))


def noise_test(targets: list[dict], draws: int = DRAWS, rng=None) -> dict:
    rng = np.random.default_rng(0) if rng is None else rng
    ests = list(targets[0]["ests"]) if targets else []
    fake = {e: np.zeros(draws) for e in ests}
    for t in targets:
        u = unit_ranks(fake_means(t, draws, rng))
        for e in ests:
            v = t["ests"][e]
            if v is not None:
                fake[e] += v["rho_frozen"] - u @ v["units"].mean(axis=0)
    out = {}
    for e in ests:
        gaps = [t["ests"][e]["gap"] for t in targets if t["ests"][e] is not None]
        if gaps:
            gap = math.fsum(gaps) / len(gaps)
            g = fake[e] / len(gaps)
            out[e] = {"targets": len(gaps), "gap": gap, "fake_mean": float(g.mean()),
                      "fake_95": float(np.quantile(g, 0.95)),
                      "p": (1 + int((g >= gap - TOL).sum())) / (draws + 1)}
    return out


def corrected(targets: list[dict], est: str) -> dict | None:
    rows = [t for t in targets if t["reliable"] and t["ests"][est] is not None]
    if not rows:
        return None
    out = {"targets": len(rows), "gap": st.mean(t["ests"][est]["gap"] for t in rows)}
    for k in ("R", "hi"):
        out[f"gap_{k}"] = st.mean(
            t["ests"][est]["rho_frozen"]
            - float(np.clip(t["ests"][est]["rho_each"].mean() / math.sqrt(t[k]), -1, 1))
            for t in rows)
    return out


def holm(ps: dict) -> dict:
    out, top = {}, 0.0
    for i, k in enumerate(sorted(ps, key=lambda k: (ps[k], k))):
        top = max(top, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = top
    return out


def sim_target(m: int, s: int, sds_only: bool, corr: float, rel: float,
               rng: np.random.Generator, noisy: bool = False) -> dict:
    f = rng.standard_normal(m)
    e = 0.8 * f + 0.6 * rng.standard_normal(m)
    true = corr * f + math.sqrt(1 - corr**2) * rng.standard_normal(m)
    sd = np.full(m, math.sqrt(s * (1 - rel) / rel))
    if noisy:
        sd[0] *= NOISY_FACTOR
    y = true[:, None] + sd[:, None] * rng.standard_normal((m, s))
    if sds_only:
        return from_sds("sim", y.mean(axis=1), y.std(axis=1, ddof=1), s, f, {"est": [e]})
    y = y + rng.standard_normal((1, s))
    return from_seeds("sim", y, f, {"est": [e]}, means=y.mean(axis=1))


def sim_case(size: tuple, corr: float, rel: float, repeats: int, draws: int, seed: list[int],
             noisy: int = 0) -> dict:
    m, s, n, sds_only = size
    data, fakes = (np.random.default_rng([*seed, k]) for k in (0, 1))
    hits = rel_hits = rel_runs = 0
    for _ in range(repeats):
        ts = [sim_target(m, s, sds_only, corr, rel, data, i < noisy) for i in range(n)]
        hits += noise_test(ts, draws, fakes)["est"]["p"] < ALPHA
        kept = [t for t in ts if t["reliable"]]
        if kept:
            rel_runs += 1
            rel_hits += noise_test(kept, draws, fakes)["est"]["p"] < ALPHA
    return {"models": m, "seeds": s, "targets": n, "corr": corr, "R": rel, "noisy": noisy,
            "repeats": repeats, "draws": draws, "hits": hits, "reliable_runs": rel_runs,
            "reliable_hits": rel_hits}


def sim_verdict(rows: list[dict]) -> tuple[bool, bool]:
    main = [r for r in rows if r["table"] == "main"]
    null = [r for r in main if r["corr"] == 1.0]
    high = [r for r in main if r["corr"] == 0.5 and r["R"] == 0.9]
    if (len(null), len(high)) != (12, 4):
        sys.exit(f"ABORT: {len(null)} null and {len(high)} power cases, expected 12 and 4")
    return (all(r["hits"] / r["repeats"] <= SIZE_LIMIT for r in null),
            all(r["hits"] / r["repeats"] >= POWER_LIMIT for r in high))


def pct(k: int, n: int) -> str:
    return f"{pb.q(100 * k / n, '0.1')}%" if n else "none"


def write_tsv(path: Path, rows: list[dict]) -> str:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    return pb.md5(path)


def new_file(stem: str, suffix: str) -> Path:
    p = Path(stem + suffix)
    if not p.parent.is_dir():
        sys.exit(f"ABORT: folder {p.parent} does not exist")
    if p.exists():
        sys.exit(f"ABORT: {p} exists; give a new --out")
    return p


def simulate(a: argparse.Namespace) -> None:
    md, tsv = new_file(a.out, ".md"), new_file(a.out, ".tsv")
    full = (a.repeats, a.draws) == (REPEATS, DRAWS)
    rows = []
    for i, (name, size) in enumerate(SIZES.items()):
        for j, corr in enumerate(CORRS):
            for k, rel in enumerate(RELS):
                rows.append({"table": "main", "size": name,
                             **sim_case(size, corr, rel, a.repeats, a.draws, [i, j, k])})
                print(rows[-1], flush=True)
    for j, corr in enumerate(NOISY_CORRS):
        for n in NOISY_TARGETS:
            rows.append({"table": "one noisy model", "size": "heterogeneous zoo",
                         **sim_case(SIZES["heterogeneous zoo"], corr, 0.9, a.repeats, a.draws,
                                    [9, j, n], noisy=n)})
            print(rows[-1], flush=True)
    size_ok, power_ok = sim_verdict(rows)
    cells = "| {size} | {models} | {seeds} | {targets} | {corr} | {R} |"
    L = ["# Paper B experiment 5d: the seed-noise test on simulated data", "",
         f"Script md5 {pb.md5(__file__)}. Settings: {a.repeats} repeats, {a.draws} fake draws, "
         f"p below {ALPHA}.{'' if full else ' TRIAL: not the settings of the design.'}", "",
         "Simulated data only. The last two columns use the reliable targets of each repeat; repeats "
         "without one are left out of the share.", "",
         "| size | models | seeds | targets | correlation of true and frozen quality | R | "
         "p below 0.05 | repeats with a reliable target | p below 0.05, reliable targets only |",
         "|---|---|---|---|---|---|---|---|---|"]
    tail = " {} | {} | {} |"
    for r in rows:
        if r["table"] == "main":
            L.append(cells.format(**r) + tail.format(pct(r["hits"], r["repeats"]), r["reliable_runs"],
                                                     pct(r["reliable_hits"], r["reliable_runs"])))
    L += ["", f"One model at {NOISY_FACTOR:g} times the seed SD on some targets, R 0.9 for the rest "
          "(12 models, 3 seeds, 7 targets; for information, no pass rule):", "",
          "| targets with the noisy model | correlation | p below 0.05 | repeats with a reliable "
          "target | p below 0.05, reliable targets only |", "|---|---|---|---|---|"]
    L += [f"| {r['noisy']} | {r['corr']} |" + tail.format(
        pct(r["hits"], r["repeats"]), r["reliable_runs"], pct(r["reliable_hits"], r["reliable_runs"]))
          for r in rows if r["table"] != "main"]
    L += ["", f"Part 1 (without a shift, at most {SIZE_LIMIT:.0%} in each of 12 cases): "
          f"{'pass' if size_ok else 'FAIL'}.",
          f"Part 2 (correlation 0.5, R 0.9, at least {POWER_LIMIT:.0%} in each of 4 sizes): "
          f"{'pass' if power_ok else 'FAIL'}.", "", f"Table md5 {write_tsv(tsv, rows)}.", "",
          f"SIMULATION {'PASS' if size_ok and power_ok else 'FAIL'}"]
    md.write_text("\n".join(L) + "\n")
    print(md.read_text())


def read_simulation(stem: str, pinned: bool) -> tuple[str, dict]:
    md, tsv = Path(stem + ".md"), Path(stem + ".tsv")
    if not (md.is_file() and tsv.is_file()):
        sys.exit(f"ABORT: run and save 5d first; {md} or {tsv} is missing")
    text = md.read_text()
    if pb.md5(tsv) not in text:
        sys.exit(f"ABORT: {md} does not name the md5 of {tsv}")
    if pinned and (f"Script md5 {pb.md5(__file__)}." not in text or "TRIAL" in text):
        sys.exit(f"ABORT: {md} is a trial or was written by another version of this script")
    power: dict = {}
    for r in pb.read_tsv(str(tsv)):
        if r["table"] == "main" and r["corr"] != "1.0":
            power.setdefault(r["size"], []).append(
                f"{pct(int(r['hits']), int(r['repeats']))} at correlation {r['corr']} and R {r['R']}")
    return text.strip().splitlines()[-1], power


def kt_targets(gold: dict, scores: dict, frozen: dict, means: dict | None = None) -> list[dict]:
    out = []
    for t in c3.TARGETS:
        seeds = {tuple(sorted(gold[t][c])) for c in c3.SOURCES}
        if len(seeds) != 1:
            sys.exit(f"ABORT: the sources of {t} do not share the same seeds")
        ss = seeds.pop()
        out.append(from_seeds(
            t, [[gold[t][c][s] for s in ss] for c in c3.SOURCES], [frozen[t][c] for c in c3.SOURCES],
            {e: [[scores[e][t][s][c] for c in c3.SOURCES] for s in c3.SEEDS] for e in ESTS},
            means=means and [means[t][c] for c in c3.SOURCES], models=c3.SOURCES))
    return out


def nlp_ests(scores: dict, task: str, pool: str, models: list[str]) -> dict:
    return {e: [[scores[(e, task, pool)][s][m] for m in models] for s in c3.SEEDS] for e in ESTS}


def nlp_targets(gold: dict, scores: dict) -> list[dict]:
    out = []
    for task in c3.NLP_TASKS:
        for pool in c3.POOLINGS:
            g = gold[(task, pool)]
            ms = sorted(g)
            out.append(from_sds(f"{task} {pool}", [g[m]["tuned"][0] for m in ms],
                                [g[m]["tuned"][1] for m in ms], t4.N_SEEDS,
                                [g[m]["frozen"][0] for m in ms], nlp_ests(scores, task, pool, ms), ms))
    return out


def tuned_kt(path: str) -> dict:
    gold: dict = {t: {c: {} for c in c3.SOURCES} for t in c3.TARGETS}
    for r in pb.read_tsv(path):
        if r["four_rate_choice"] == "1":
            cell = gold[r["target"]][f"src:{r['source']}"]
            if int(r["seed"]) in cell:
                sys.exit(f"ABORT: two chosen rates for {r['target']} {r['source']}")
            cell[int(r["seed"])] = float(r["test_auc"])
    if any(sorted(v) != sorted(c3.SEEDS) for g in gold.values() for v in g.values()):
        sys.exit("ABORT: the four-rate gold is not 7 x 7 pairs at 3 seeds")
    return gold


def own_nlp(path: str, gold: dict, scores: dict, seeds: tuple[int, ...]) -> list[dict]:
    acc: dict = {}
    for r in pb.read_tsv(path):
        if r["rate"] == "5e-5" and int(r["seed"]) in seeds:
            key = (r["task"], r["pooling"], r["model"], int(r["seed"]))
            if key in acc or r["status"] != "finished":
                sys.exit(f"ABORT: {key} is repeated or not finished")
            acc[key] = 100 * int(r["correct"]) / int(r["n_val"])
    out = []
    for task in c3.NLP_TASKS:
        for pool in c3.POOLINGS:
            g = gold[(task, pool)]
            ms = sorted(g)
            if any((task, pool, m, s) not in acc for m in ms for s in seeds):
                sys.exit(f"ABORT: {task} {pool} lacks a 5e-5 run")
            out.append(from_seeds(f"{task} {pool}", [[acc[(task, pool, m, s)] for s in seeds]
                                                     for m in ms],
                                  [g[m]["frozen"][0] for m in ms], nlp_ests(scores, task, pool, ms),
                                  models=ms))
    return out


def mean_gap(targets: list[dict], e: str) -> str:
    return pb.q(st.mean(t["ests"][e]["gap"] for t in targets), "0.0001", True)


def expect(what: str, got: str, want: str) -> str:
    if got != want:
        sys.exit(f"ABORT: {what} is {got}, the record has {want}")
    return f"{what} {got}"


def drop_model(targets: list[dict], model: str) -> list[dict]:
    out = []
    for t in targets:
        keep = [i for i, m in enumerate(t["models"]) if m != model]
        if len(keep) != len(t["models"]) - 1:
            sys.exit(f"ABORT: {t['name']} does not hold {model} once")
        out.append(from_seeds(t["name"], t["y"][keep], t["frozen"][keep],
                              {e: rs and [np.asarray(r)[keep] for r in rs]
                               for e, rs in t["raw"].items()},
                              means=t["means"][keep], models=[t["models"][i] for i in keep]))
    return out


def vision_target(name: str, rows: list[dict], cell: dict, models: list[str], keys: dict) -> dict:
    by = {r["model"]: r for r in rows}
    if len(by) != len(rows) or set(by) != set(models) or set(cell) != set(models):
        sys.exit(f"ABORT: {name} models differ from the zoo")
    y = np.array([[float(by[m][f"gold_seed{s}"]) for s in c3.SEEDS] for m in models])
    raw = {}
    for e, k in keys.items():
        v = [cell[m][k] for m in models]
        raw[e] = [v] if all(math.isfinite(x) for x in v) else None
    t = from_seeds(name, y, [cell[m]["ref"] for m in models], raw,
                   means=[float(by[m]["gold_mean"]) for m in models], models=models)
    return {**t, "y": y, "raw": raw}


def new_cell(folder: str, zoo: str, target: str) -> dict:
    out, path = {}, Path(folder) / f"c6x_frozen_{zoo}_{target}.tsv"
    for r in pb.read_tsv(str(path)):
        if (r["zoo"], r["target"]) != (zoo, target):
            sys.exit(f"ABORT: {path} holds a row of {r['zoo']} {r['target']}")
        cell = {"ref": float(r["ref_test_acc_pts"])}
        for k in (*ESTS, *(f"{e}_trainval" for e in ESTS)):
            cell[k] = float(r[k]) if r[f"{k}_status"] == "ok" else math.nan
        if r["model"] in out:
            sys.exit(f"ABORT: {path} repeats {r['model']}")
        out[r["model"]] = cell
    return out


def rel_rows(setting: str, targets: list[dict]) -> list[dict]:
    return [{"setting": setting, "target": t["name"], "models": len(t["means"]), "seeds": t["S"],
             "msb": t["msb"], "mse": t["mse"], "df": t["df"], "R": t["R"], "lo": t["lo"],
             "hi": t["hi"], "reliable": int(t["reliable"]),
             **{f"{e}_gap": t["ests"][e]["gap"] if t["ests"][e] else math.nan for e in ESTS}}
            for t in targets]


def test_rows(setting: str, version: str, targets: list[dict]) -> list[dict]:
    res = noise_test(targets)
    return [{"setting": setting, "version": version, "estimator": e, **res[e]}
            for e in ESTS if e in res]


def corr_rows(setting: str, targets: list[dict]) -> list[dict]:
    return [{"setting": setting, "estimator": e, **c} for e in ESTS
            if (c := corrected(targets, e))]


def report(title: str, a: argparse.Namespace, checks: list[str], verdict: str, power: dict,
           rel: list[dict], tests: list[dict], corr: list[dict], inputs: dict,
           first: tuple = ()) -> None:
    main = {(r["setting"], r["estimator"]): float(r["p"]) for r in (*first, *tests)
            if r["version"] == "all targets"}
    if first and len(main) != 8:
        sys.exit(f"ABORT: {len(main)} main tests, expected 8")
    md = new_file(a.out, ".md")
    outs = {k: new_file(a.out, f"_{k}.tsv") for k in ("reliability", "tests", "corrected")}
    sums = {k: write_tsv(p, rows) for (k, p), rows in zip(outs.items(), (rel, tests, corr),
                                                          strict=True) if rows}
    q4 = functools.partial(pb.q, places="0.0001")
    L = [f"# {title}", "", f"Design docs/paperB_seed_noise_and_checks_design.md "
         f"{CODE['docs/paperB_seed_noise_and_checks_design.md']}. Script md5 {pb.md5(__file__)}. "
         f"5d: {verdict} ({a.simulation}.md, saved before this run).", "",
         "Inputs: " + ", ".join(f"{k} {v}" for k, v in inputs.items()) + ".", "",
         "Reproduced before the test: " + "; ".join(checks) + ".", "",
         "## 5a. Reliability of the fine-tuned ranking", "",
         f"Reliable: R at least {MIN_R} and the lower limit above 0. nan: the score is not defined "
         "on that target, which then enters 5a only.", "",
         "| setting | target | models | seeds | R [95% limits] | reliable | gap, H-score | "
         "gap, LogME |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['setting']} | {r['target']} | {r['models']} | {r['seeds']} | {q4(r['R'])} "
          f"[{q4(r['lo'])}, {q4(r['hi'])}] | {'yes' if r['reliable'] else 'no'} | "
          f"{q4(r['hscore_gap'], sign=True)} | {q4(r['logme_gap'], sign=True)} |" for r in rel]
    L += ["", "## 5b. The gap against seed noise alone", "",
          f"{DRAWS} fake draws. p: share of fake mean gaps at least as large as the real one. Only "
          "the rows \"all targets\" are the main result; the others do not replace it.", "",
          "| setting | version | estimator | targets | gap | mean fake gap | 95th percentile of "
          "fake gaps | p |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['setting']} | {r['version']} | {r['estimator']} | {r['targets']} | "
          f"{q4(r['gap'], sign=True)} | {q4(r['fake_mean'], sign=True)} | "
          f"{q4(r['fake_95'], sign=True)} | {q4(r['p'])} |" for r in tests]
    have = {(r["setting"], r["version"], r["estimator"]) for r in tests}
    if lost := [f"{s}, {e}" for s, v, e in sorted(have)
                if v == "all targets" and (s, "reliable targets only", e) not in have]:
        L += ["", f"No reliable target with a score, so no such row here and none in 5c: "
              f"{'; '.join(lost)}."]
    if verdict != "SIMULATION PASS":
        L += ["", "5d failed. By the design, 5b is then not used in the main text and only the "
              "table of 5a remains."]
    L += ["", "Reading of the main tests:", ""]
    for r in tests:
        if r["version"] != "all targets":
            continue
        if r["p"] < ALPHA:
            word = "larger than seed noise alone would give"
        else:
            word = ("could be seed noise, which is not evidence that there is no gap; power in 5d: "
                    + ", ".join(power[r["setting"]]))
        L.append(f"- {r['setting']}, {r['estimator']}: {word}.")
    L += ["", "## 5c. Corrected gap (appendix only, no test and no reading)", "",
          "Reliable targets. The rho_tuned of a target (mean over the estimator seeds) is divided by "
          "sqrt(R), or by the square root of the upper limit of R, and limited to between -1 and 1.", "",
          "| setting | estimator | targets | gap | corrected by R | corrected by the upper limit |",
          "|---|---|---|---|---|---|"]
    L += [f"| {r['setting']} | {r['estimator']} | {r['targets']} | {q4(r['gap'], sign=True)} | "
          f"{q4(r['gap_R'], sign=True)} | {q4(r['gap_hi'], sign=True)} |" for r in corr]
    if first:
        L += ["", "Holm-adjusted p over the 8 main tests (for information, not part of the rule):",
              "", "| setting | estimator | p | Holm |", "|---|---|---|---|"]
        L += [f"| {s} | {e} | {q4(main[(s, e)])} | {q4(h)} |" for (s, e), h in holm(main).items()]
    L += ["", "Tables (md5): " + ", ".join(f"{outs[k].name} {v}" for k, v in sums.items()) + "."]
    md.write_text("\n".join(L) + "\n")
    print(md.read_text())


def check_files(a: argparse.Namespace, names: tuple[str, ...]) -> dict:
    seen = {}
    for k in names:
        p = getattr(a, k)
        seen[Path(p).name] = pb.md5(p)
        if not a.no_pin and seen[Path(p).name] != FILES[k]:
            sys.exit(f"ABORT: {p} md5 {seen[Path(p).name]}, expected {FILES[k]}")
    return seen


def kt_nlp(a: argparse.Namespace) -> None:
    verdict, power = read_simulation(a.simulation, not a.no_pin)
    inputs = check_files(a, ("executions", "frozen_cells", "scores", "gold", "kt_tuned", "nlp_own"))
    inputs |= {Path(p).name: pb.md5(p) for p in (*a.frozen_kt, *a.layers)}
    kt_scores, _ = c1.load_scores(a.layers, not a.no_pin)
    frozen = c3.load_frozen_kt(a.frozen_kt, not a.no_pin)
    kt_mean, per_seed = pb.kt_gold(load_gold(a.executions)[0], list(c3.TARGETS))
    kt = kt_targets(per_seed, kt_scores, frozen, kt_mean)
    gold = t4.load_gold(Path(a.gold))
    scores = c3.nlp_complete(t4.load_scores(a.scores), gold, "NLP scores")
    nlp = nlp_targets(gold, scores)
    four = kt_targets(tuned_kt(a.kt_tuned), kt_scores, frozen)
    own = own_nlp(a.nlp_own, gold, scores, c1.FT_SEEDS)
    checks = []
    if not a.no_pin:
        cells = {r["target"]: r for r in pb.read_tsv(a.frozen_cells)
                 if r["readout"] == "frozen_linear" and float(r["lam"]) == 1e-4}
        for t in kt:
            for e in ESTS:
                want = float(cells[t["name"]][f"{e}_rho_frozen"]) - float(
                    cells[t["name"]][f"{e}_rho_tuned"])
                if abs(t["ests"][e]["gap"] - want) > 1e-9:
                    sys.exit(f"ABORT: {t['name']} {e} gap {t['ests'][e]['gap']!r}, 12.10 has {want!r}")
        three = own_nlp(a.nlp_own, gold, scores, c3.SEEDS)
        for e in ESTS:
            checks += [expect(f"14.2 KT {e}", mean_gap(kt, e), c3.GAP_142[("KT", e)]),
                       expect(f"14.2 NLP {e}", mean_gap(nlp, e), c3.GAP_142[("NLP", e)]),
                       expect(f"14.27 KT four-rate {e}", mean_gap(four, e),
                              TUNED_GAPS[("KT four-rate", e)]),
                       expect(f"14.25 NLP 5e-5, seeds 42, 1, 2 {e}", mean_gap(three, e),
                              TUNED_GAPS[("NLP 5e-5", e)])]
    names = ("knowledge tracing", "NLP")
    rel, tests, corr = [], [], []
    for name, ts in zip(names, (kt, nlp), strict=True):
        rel += rel_rows(name, ts)
        tests += test_rows(name, "all targets", ts)
        tests += test_rows(name, "reliable targets only", [t for t in ts if t["reliable"]])
        corr += corr_rows(name, ts)
    tests += test_rows("NLP", "without MNLI mean pooling", [t for t in nlp if t["name"] != "mnli mean"])
    for name, version, ts in (("knowledge tracing", "four-rate tuned gold (14.27), 3 seeds", four),
                              ("NLP", "own runs at 5e-5 (14.25), 6 seeds", own)):
        rel += rel_rows(f"{name}, {version}", ts)
        tests += test_rows(name, version, ts)
    report("Paper B experiments 5a to 5c: knowledge tracing and NLP", a, checks or ["none (tests)"],
           verdict, power, rel, tests, corr, inputs)


def vision(a: argparse.Namespace) -> None:
    from analysis import paperB_c6_vision as cv
    if len(set(a.new_targets)) != len(a.new_targets):
        sys.exit(f"ABORT: --new-targets repeats a target: {a.new_targets}")
    verdict, power = read_simulation(a.simulation, not a.no_pin)
    inputs = check_files(a, ("c6_gold", "c6_table"))
    inputs |= {Path(p).name: pb.md5(p) for p in (a.final_gold, a.first + "_tests.tsv")}
    if pb.md5(a.first + "_tests.tsv") not in Path(a.first + ".md").read_text():
        sys.exit(f"ABORT: {a.first}.md does not name the md5 of {a.first}_tests.tsv")
    frozen = cv.load_frozen(Path(a.c6_frozen), not a.no_pin)
    side = {}
    for z in cv.ZOOS:
        for t in a.new_targets:
            side[(z, t)] = new_cell(a.frozen, z, t)
            name = f"c6x_frozen_{z}_{t}.tsv"
            inputs[name] = pb.md5(Path(a.frozen) / name)

    def build(gold: str, names: list[str]) -> dict:
        rows = pb.read_tsv(gold)
        if {r["target"] for r in rows} != set(names):
            sys.exit(f"ABORT: {gold} does not cover exactly {names}")
        return {z: [vision_target(t, [r for r in rows if (r["zoo"], r["target"]) == (z, t)],
                                  frozen.get((z, t)) or side[(z, t)], list(ms),
                                  {e: e for e in ESTS}) for t in names]
                for z, ms in cv.ZOOS.items()}

    recorded = {(r["zoo"], r["target"]): r for r in pb.read_tsv(a.c6_table) if r["gold"] == "mean"}
    for z, ts in build(a.c6_gold, list(OLD_TARGETS)).items():
        for t in ts:
            for e in ESTS:
                want = float(recorded[(z, t["name"])][f"{e}_gap"])
                if abs(t["ests"][e]["gap"] - want) > 1e-9:
                    sys.exit(f"ABORT: {z} {t['name']} {e} gap {t['ests'][e]['gap']!r}, 14.14 has "
                             f"{want!r}")
    checks = ["the 16 gaps of 14.14 on the old gold, within 1e-9"]
    final = build(a.final_gold, [*OLD_TARGETS, *a.new_targets])
    rel, tests, corr = [], [], []
    for z, ts in final.items():
        name = ZOO_NAMES[z]
        rel += rel_rows(name, ts)
        tests += test_rows(name, "all targets", ts)
        tests += test_rows(name, "reliable targets only", [t for t in ts if t["reliable"]])
        tests += test_rows(name, "without BloodMNIST", [t for t in ts if t["name"] != "bloodmnist"])
        corr += corr_rows(name, ts)
    less = drop_model(final["hetero"], NOISY_MODEL)
    rel += rel_rows(f"heterogeneous zoo without {NOISY_MODEL}", less)
    tests += test_rows("heterogeneous zoo", f"without {NOISY_MODEL}", less)
    if "dtd" in a.new_targets:
        rows = [r for r in pb.read_tsv(a.final_gold) if (r["zoo"], r["target"]) == ("standard", "dtd")]
        dtd = vision_target("dtd", rows, side[("standard", "dtd")], list(cv.ZOOS["standard"]),
                            {e: f"{e}_trainval" for e in ESTS})
        tests += test_rows("standard zoo", "DTD scored on training and validation images",
                           [dtd if t["name"] == "dtd" else t for t in final["standard"]])
    report("Paper B experiments 5a to 5c: vision", a, checks, verdict, power, rel, tests, corr,
           inputs, tuple(pb.read_tsv(a.first + "_tests.tsv")))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("simulate")
    p.add_argument("--repeats", type=int, default=REPEATS)
    p.add_argument("--draws", type=int, default=DRAWS)
    k = sub.add_parser("kt-nlp")
    for name in ("executions", "frozen-cells", "scores", "kt-tuned", "nlp-own"):
        k.add_argument(f"--{name}", required=True)
    k.add_argument("--gold", default=str(t4.GOLD))
    k.add_argument("--layers", nargs="+", required=True, help="tg1_layerdiag7_kt_<target>.jsonl")
    k.add_argument("--frozen-kt", nargs="+", required=True, help="frozen_gold_kt_<target>.jsonl")
    v = sub.add_parser("vision")
    v.add_argument("--c6-frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    v.add_argument("--c6-gold", required=True)
    v.add_argument("--c6-table", required=True, help="paperB_c6_vision.tsv")
    v.add_argument("--frozen", required=True, help="folder of c6x_frozen_<zoo>_<target>.tsv")
    v.add_argument("--final-gold", required=True)
    v.add_argument("--new-targets", nargs="+", required=True, choices=NEW_TARGETS)
    v.add_argument("--first", required=True, help="--out of the kt-nlp step")
    for s in (p, k, v):
        s.add_argument("--out", required=True)
        s.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
        if s is not p:
            s.add_argument("--simulation", required=True, help="--out of the simulate step")
    a = ap.parse_args(argv)
    if not a.no_pin:
        for rel, want in CODE.items():
            if pb.md5(ROOT / rel) != want:
                sys.exit(f"ABORT: {rel} md5 {pb.md5(ROOT / rel)}, expected {want}")
    {"simulate": simulate, "kt-nlp": kt_nlp, "vision": vision}[a.step](a)


if __name__ == "__main__":
    main()
