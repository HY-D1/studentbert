from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis import paperB_b9_nlp_lr_sweep as b9
from analysis import paperB_c1_skill_table as c1
from analysis import paperB_c3_layer_mean as c3
from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from analysis import paperB_stats as pb
from analysis import paperB_stats_new as ps
from analysis import paperB_vision_checks as ck
from analysis import paperB_vision_extension as vx
from analysis import paperB_vision_five_seeds as v5
from analysis import task4_evaluate as t4
from analysis.evaluate_estimators import load_gold
from scripts import c6x_cases as cs

DESIGN = "docs/paperB_final_tasks_design.md"
CODE = {**b9.PINNED, **v5.CODE, DESIGN: "f1b5433bd120f5895931d41fbf847d29",
        "analysis/paperB_b9_nlp_lr_sweep.py": "d121f2228f6481774051c6a1d8ab4819",
        "analysis/paperB_vision_five_seeds.py": "0e94efb52de07ed6f80ff6ff2d7c5bf8"}
RECORD = {"kt_nlp": ("paperB_seed_noise/kt_nlp.md", "1f153d00a611a1ae7a7952841c7320b0"),
          "five": ("paperB_additional/6_vision_five_seeds.md", "96afdc9f3f8562877c7e93886e0aa1c2"),
          "five_gold": ("paperB_additional/6_vision_five_seeds_gold.tsv", "5c3deec2eef0897abb8af9b0529a954c"),
          "tuned": ("paperB_c4x/lower_edge_nlp.md", "b3adb7b5fdcedba7b15980f7975aecff"),
          "sweep": ("paperB_b9/nlp_lr_sweep_values.tsv", "5378abdb25a8c498b45492f9e25b5e51"),
          "lower": ("paperB_c4x/lower_edge_nlp_values.tsv", "28c8d312896ecf3838ab0b83b9d7f0b4")}
REF, SEEDS, SIX = b9.REF, c3.SEEDS, c1.FT_SEEDS
THREE = b9.RATES
FOUR = ("5e-6", *THREE)
SETTINGS = [(t, p) for t in c3.NLP_TASKS for p in c3.POOLINGS]
KT, PUB, OWN, TUNED = "knowledge tracing", "NLP", "NLP, own runs at 5e-5", "NLP, own runs at the tuned rate"
STD, HET = sn.ZOO_NAMES["standard"], sn.ZOO_NAMES["hetero"]
OWN_RECORDED = "own runs at 5e-5 (14.25), 6 seeds"
ALL = "all targets"
RELIABLE = "reliable settings only"
NAMES = {"hscore": "H-score", "logme": "LogME"}
LEFT_OUT = ("bloodmnist", "eurosat")
SIM_SIZES = {OWN: (7, 6, 10, False), TUNED: (7, 3, 10, False)}
SIM_SEED = 30
RHO = "0.0001"


def q4(x: float, sign: bool = False) -> str:
    return pb.q(x, RHO, sign)


def load_runs(paths: list[Path]) -> tuple[dict, set, dict]:
    values: dict = {}
    collapsed, near = set(), {}
    for p in paths:
        for r in pb.read_tsv(str(p)):
            key = (r["task"], r["pooling"], r["model"], r["rate"], int(r["seed"]))
            if key in values or r["status"] != "finished":
                sys.exit(f"ABORT: {p} run {key} is repeated or not finished")
            k, n, most = int(r["correct"]), int(r["n_val"]), float(r["val_majority"])
            if (k / n <= most) != (r["collapsed"] == "1"):
                sys.exit(f"ABORT: {p} run {key} is marked {r['collapsed']!r}, the rule says {k / n <= most}")
            values[key] = Fraction(100 * k, n)
            if k / n <= most:
                collapsed.add(key)
            else:
                near[r["rate"]] = min(near.get(r["rate"], 100.0), 100 * (k / n - most))
    want = {(*s, m, r, seed) for s in SETTINGS for m in b9.MODELS for r in FOUR
            for seed in (SIX if r == REF else SEEDS)}
    if set(values) != want:
        sys.exit(f"ABORT: {len(values)} runs, not the {len(want)} of the grid")
    return values, collapsed, near


def picks(values: dict, rates: tuple[str, ...], in_sample: bool = False) -> dict:
    out = {}
    with patch.object(b9, "RATES", rates):
        for s in SETTINGS:
            for m in b9.MODELS:
                x = b9.tune({r: {k: values[(*s, m, r, k)] for k in SEEDS} for r in rates})
                out[(*s, m)] = list(zip([x.in_sample] * len(SEEDS) if in_sample else x.picks, SEEDS, strict=True))
    return out


def fixed(seeds: tuple[int, ...]) -> dict:
    return {(*s, m): [(REF, k) for k in seeds] for s in SETTINGS for m in b9.MODELS}


def unbalanced(name: str, y, frozen, ests: dict, models=()) -> dict:
    y = np.asarray(y, float)
    ran = np.isfinite(y)
    m, s = y.shape
    i, j = np.nonzero(ran)
    x = np.hstack([np.eye(m)[i], np.eye(s)[j]])
    if not ran.any(axis=1).all() or np.linalg.matrix_rank(x) != m + s - 1:
        sys.exit(f"ABORT: {name} has an encoder without runs, or seeds that share no encoder")
    b = np.linalg.lstsq(x, y[ran], rcond=None)[0]
    left = y[ran] - x @ b
    df = len(i) - m - s + 1
    means = np.round(b[:m] + b[m:].mean(), 9)
    noise = sn.reliability(means, float(left @ left) / df, m / float((1 / ran.sum(axis=1)).sum()), df)
    return sn.target(name, frozen, ests, means, noise, models)


def own(values: dict, gold: dict, scores: dict, chosen: dict, without: set = frozenset()) -> list[dict]:
    out = []
    for task, pool in SETTINGS:
        g = gold[(task, pool)]
        ms = sorted(g)
        runs = [[(task, pool, m, *c) for c in chosen[(task, pool, m)]] for m in ms]
        y = [[float("nan") if k in without else float(values[k]) for k in row] for row in runs]
        build = unbalanced if without & {k for row in runs for k in row} else sn.from_seeds
        out.append(build(f"{task} {pool}", y, [g[m]["frozen"][0] for m in ms], sn.nlp_ests(scores, task, pool, ms),
                         models=ms))
    return out


def fake_gaps(targets: list[dict]) -> dict:
    rng = np.random.default_rng(0)
    fake = {e: [] for e in sn.ESTS}
    for t in targets:
        u = sn.unit_ranks(sn.fake_means(t, sn.DRAWS, rng))
        for e in sn.ESTS:
            if (v := t["ests"][e]) is not None:
                fake[e].append(v["rho_frozen"] - u @ v["units"].mean(axis=0))
    return {e: sum(g) / len(g) for e, g in fake.items() if g}


def test_rows(setting: str, version: str, targets: list[dict]) -> list[dict]:
    res, fake, out = sn.noise_test(targets), fake_gaps(targets) if targets else {}, []
    for e, r in res.items():
        g = fake[e]
        again = (float(g.mean()), float(np.quantile(g, 0.95)), (1 + int((g >= r["gap"] - sn.TOL).sum())) / (len(g) + 1))
        if max(abs(a - r[k]) for a, k in zip(again, ("fake_mean", "fake_95", "p"), strict=True)) > sn.TOL:
            sys.exit(f"ABORT: the fake gaps of {setting}, {version}, {e} are not those of the test")
        out.append({"setting": setting, "version": version, "estimator": e, **r, "fake_low": float(g.min()),
                    "agrees": int((r["gap"] > r["fake_95"]) == (r["p"] < sn.ALPHA))})
    return out


def recs(targets: list[dict], e: str) -> list[dict]:
    return [{"group": t["name"].split()[0], "gap": v["gap"], "rho_frozen": v["rho_frozen"],
             "rho_tuned": float(v["rho_each"].mean())} for t in targets if (v := t["ests"][e]) is not None]


def interval_rows(setting: str, version: str, targets: list[dict], keys: tuple[str, ...]) -> list[dict]:
    out = []
    for k in keys:
        for e in sn.ESTS:
            s = ps.summarize(recs(targets, e), k)
            out.append({"setting": setting, "version": version, "quantity": k, "estimator": e, "targets": s["n"],
                        "groups": s["units"], **{x: s[x] for x in ("value", "lo", "hi", "loo_lo", "loo_hi")}})
    return out


def agreement(targets: list[dict], gold: dict) -> dict:
    out = {}
    for s, t in zip(SETTINGS, targets, strict=True):
        ours, paper = (sn.unit_ranks(np.asarray(x, float)) for x in (
            t["means"], [gold[s][m]["tuned"][0] for m in t["models"]]))
        out[s] = float(ours @ paper)
    return out


def test_line(r: dict, first: str, setting: str, version: str) -> str:
    return (f"{first}| {setting} | {version} | {r['estimator']} | {r['targets']} | {q4(r['gap'], True)} | "
            f"{q4(r['fake_mean'], True)} | {q4(r['fake_95'], True)} | {q4(r['p'])} |")


def rel_line(r: dict, first: str = "", setting: str = "") -> str:
    seeds = r["S"] if "S" in r else r["seeds"]
    return (f"{first}| {setting or r['setting']} | {r['target']} | {r['models']} | "
            f"{seeds if seeds == int(seeds) else pb.q(seeds, '0.01')} | {q4(r['R'])} [{q4(r['lo'])}, "
            f"{q4(r['hi'])}] | {'yes' if r['reliable'] else 'no'} | {q4(r['hscore_gap'], True)} | "
            f"{q4(r['logme_gap'], True)} |")


def bridge(text: str) -> dict:
    rows = text.split("| setting | (b): tau-b | Spearman |")[1].splitlines()[2:2 + len(SETTINGS)]
    cells = [r.strip("| ").split(" | ") for r in rows]
    return {c[0]: (c[2], c[5]) for c in cells}


def reproduce(files: dict, sets: dict, tests: list[dict], rel: list[dict], three: list[dict],
              agree: dict) -> str:
    text = {k: files[k].read_text() for k in ("kt_nlp", "five", "tuned")}
    want = {k: [] for k in text}
    where = {KT: ("kt_nlp", "", KT, ALL), PUB: ("kt_nlp", "", PUB, ALL), OWN: ("kt_nlp", "", PUB, OWN_RECORDED),
             STD: ("five", "| 5 ", STD, ALL), HET: ("five", "| 5 ", HET, ALL)}
    for r in tests:
        if r["setting"] in where and r["version"] == ALL:
            k, first, setting, version = where[r["setting"]]
            want[k].append(test_line(r, first, setting, version))
    for r in rel:
        if r["setting"] in where:
            k, first, setting, _ = where[r["setting"]]
            want[k].append(rel_line(r, first, f"NLP, {OWN_RECORDED}" if r["setting"] == OWN else setting))
    for z, name in sn.ZOO_NAMES.items():
        for e in sn.ESTS:
            s = ps.summarize(recs(sets[name], e), "gap")
            want["five"].append(f"| 5 | {z} | {e} | {s['units']} | {ps.interval(s, RHO, True)} | {vx.verdict(s)} |")
    for g, ts in (("(b) 5e-5", three), ("(c) tuned", sets[TUNED])):
        for e in sn.ESTS:
            s = ps.summarize(recs(ts, e), "gap")
            want["tuned"].append(f"| {g} | {e} | {b9.GAP} |  | {ps.interval(s, RHO, True)} | {b9.spans(s)} | "
                                 f"{len(ts)} of 10 | {len(ts) * len(SEEDS)} of 30 |")
    for k, lines in want.items():
        have = set(text[k].splitlines())
        if lost := [x for x in lines if x not in have]:
            sys.exit(f"ABORT: {len(lost)} of {len(lines)} recorded lines are not in {files[k]}, first: {lost[0]}")
    old = bridge(text["tuned"])
    new = {b9.label(s): (q4(agree["three"][s], True), q4(agree[TUNED][s], True)) for s in SETTINGS}
    if old != new:
        bad = next(s for s in new if old.get(s) != new[s])
        sys.exit(f"ABORT: agreement with the published ranking on {bad} is {new[bad]}, recorded {old.get(bad)}")
    n = {k: len(v) for k, v in want.items()}
    return (f"{n['kt_nlp']} lines of 14.28 (tests and reliability), {n['five']} of 14.35 (tests, reliability, mean "
            f"gaps), {n['tuned']} gap intervals and {2 * len(new)} agreement values of 14.27")


def simulate(repeats: int, draws: int) -> tuple[list[dict], bool]:
    rows = [{"table": "main", "size": name, **sn.sim_case(size, corr, rel, repeats, draws, [SIM_SEED + i, j, k])}
            for i, (name, size) in enumerate(SIM_SIZES.items()) for j, corr in enumerate(sn.CORRS)
            for k, rel in enumerate(sn.RELS)]
    return rows, all(v5.sim_verdict(rows))


def table_1b(sets: dict, agree: dict, collapsed: set, chosen: dict) -> list[dict]:
    out = []
    for i, (task, pool) in enumerate(SETTINGS):
        row = {"setting": f"{task} {pool}"}
        for name, key in ((PUB, "published"), (OWN, "own_5e-5"), (TUNED, "own_tuned")):
            t = sets[name][i]
            row |= {f"{key}_{e}_gap": t["ests"][e]["gap"] for e in sn.ESTS} | {f"{key}_seeds": t["S"]}
        runs = [(task, pool, m, *c) for m in b9.MODELS for c in chosen[(task, pool, m)]]
        at_ref = [(task, pool, m, REF, k) for m in b9.MODELS for k in SIX]
        row |= {"agreement_5e-5": agree[OWN][(task, pool)], "agreement_tuned": agree[TUNED][(task, pool)],
                "collapsed_5e-5": len(collapsed & set(at_ref)), "runs_5e-5": len(at_ref),
                "collapsed_tuned": len(collapsed & set(runs)), "runs_tuned": len(runs)}
        out.append(row)
    return out


def lines_1b(rows: list[dict]) -> list[str]:
    keys = [f"{g}_{e}_gap" for g in ("published", "own_5e-5", "own_tuned") for e in sn.ESTS]
    keys += ["agreement_5e-5", "agreement_tuned"]
    L = ["| setting | published gap, H-score | LogME | gap at 5e-5, H-score | LogME | gap at the tuned rate, H-score | "
         "LogME | agreement with the published fine-tuned ranking, 5e-5 | tuned | collapsed runs, 5e-5 | tuned |",
         "|---|" + "---|" * 10]
    for r in rows:
        L.append(f"| {r['setting']} | " + " | ".join(q4(r[k], True) for k in keys)
                 + f" | {r['collapsed_5e-5']} of {r['runs_5e-5']} | {r['collapsed_tuned']} of {r['runs_tuned']} |")
    total = {k: sum(r[k] for r in rows) for k in ("collapsed_5e-5", "runs_5e-5", "collapsed_tuned", "runs_tuned")}
    return [*L, "| mean | " + " | ".join(q4(sum(r[k] for r in rows) / len(rows), True) for k in keys)
            + f" | {total['collapsed_5e-5']} of {total['runs_5e-5']} | {total['collapsed_tuned']} of "
              f"{total['runs_tuned']} |"]


def lines_tests(rows: list[dict]) -> list[str]:
    return ["| setting | version | estimator | targets | gap | mean fake gap | 95% point of fake gaps | p | lowest fake "
            "gap |", "|---|---|---|---|---|---|---|---|---|",
            *(f"{test_line(r, '', r['setting'], r['version'])} {q4(r['fake_low'], True)} |" for r in rows)]


def lines_intervals(rows: list[dict]) -> list[str]:
    return ["| setting | version | quantity | estimator | settings or targets | value [95% interval]; leave-one-group-out "
            "range |", "|---|---|---|---|---|---|",
            *(f"| {r['setting']} | {r['version']} | {r['quantity']} | {r['estimator']} | {r['targets']} | "
              f"{ps.interval(r, RHO, True)} |" for r in rows)]


def report(a: argparse.Namespace, got: dict) -> list[str]:
    tests, rel, sim = got["tests"], got["rel"], got["sim"]
    main = {(r["setting"], r["estimator"]): r for r in tests if r["version"] == ALL}
    rule = main[(TUNED, "hscore")]
    covers = rule["p"] < sn.ALPHA
    off = [f"{r['setting']}, {r['version']}, {r['estimator']}" for r in tests if not r["agrees"]]
    lost = {r: sum(k[3] == r for k in got["collapsed"]) for r in FOUR}
    runs = {r: len(SETTINGS) * len(b9.MODELS) * len(SIX if r == REF else SEEDS) for r in FOUR}
    at_ref = sorted(k for k in got["collapsed"] if k[3] == REF)
    full = (a.repeats, a.draws) == (sn.REPEATS, sn.DRAWS)
    L = ["## Simulated check: 7 models, 10 settings, 6 and 3 seeds", "",
         f"Simulated data only. {a.repeats} repeats, {a.draws} fake draws, share with p below {sn.ALPHA}."
         f"{'' if full else ' TRIAL: not the settings of the design.'}", "",
         "| size | seeds | correlation of true and frozen quality | R | p below 0.05 |", "|---|---|---|---|---|",
         *(f"| {r['size']} | {r['seeds']} | {r['corr']} | {r['R']} | {sn.pct(r['hits'], r['repeats'])} |" for r in sim),
         "", f"Simulated check: {'pass' if got['passed'] else 'FAIL'} (at most {sn.SIZE_LIMIT:.0%} without a shift, at "
         f"least {sn.POWER_LIMIT:.0%} at correlation 0.5 and R 0.9).", "",
         "## Task 1a: the seed-noise test on our own NLP runs", "",
         "Seeds per setting: 3 (42, 1, 2) at the tuned rate, 6 at 5e-5; the published results have 5. Only the rows "
         "\"all targets\" are main results."
         + ("" if any(r["version"] == RELIABLE for r in tests) else
            f" No row \"{RELIABLE}\": no setting is reliable at the tuned rate."), "",
         *lines_tests([r for r in tests if r["setting"] in (PUB, OWN, TUNED)]), "",
         f"Rule (H-score, tuned rate, all 10 settings, p below {sn.ALPHA}): p = {q4(rule['p'])}, so the NLP claim "
         f"{'also covers our own runs' if covers else 'covers only the published results'}. "
         + ("The gap is larger than seed noise alone would give." if covers else
            "The gap could be seed noise, which is not evidence that there is no gap.")
         + ("" if got["passed"] else " The simulated check above FAILED, so no p-value is used before this is settled."), "",
         f"Chosen rates (setting, encoder, held-out seed): {got['rates']}.", "",
         "## Task 1b: per setting", "", *lines_1b(got["table"]), "",
         "## Task 1c: collapsed runs", "",
         "Rule: validation accuracy after epoch 10 at or below the accuracy of always predicting the largest class of the "
         "validation rows. Written in docs/paperB_b9_c4_nlp_design.md, outcome 4, before the runs.", "",
         "| rate | collapsed | nearest other run above the line (points) |", "|---|---|---|",
         *(f"| {r} | {lost[r]} of {runs[r]} | {pb.q(got['near'][r], '0.01')} |" for r in FOUR), "",
         f"At {REF}: {'; '.join(f'{b9.names([m])} on {t} {p}, seed {s}' for t, p, m, _, s in at_ref) or 'none'}.", "",
         "Side check, 5e-5 without these runs: the row \"without collapsed runs\" of Task 1a.", "",
         "## Task 1d: frozen ranking", "",
         "Our own runs use the published frozen means (configs/task4/bassignana2022_table2.tsv).", "",
         "## Tasks 4a, 4d and 4e: intervals", "",
         "95% cluster bootstrap over the targets, for NLP over the 5 tasks (20,000 resamples). An interval that spans zero "
         "is inconclusive. rho_frozen and rho_tuned: mean Spearman correlation with the frozen and the fine-tuned "
         "ranking. The row without BloodMNIST and EuroSAT was chosen after the results were read and is descriptive.", "",
         *lines_intervals(got["intervals"]), "",
         "## Tasks 4b, 4c and 5: every setting of the figure", "",
         *lines_tests([r for r in tests if r["version"] == ALL]), "",
         f"The gap is above the 95% point exactly when p is below {sn.ALPHA}: {len(tests) - len(off)} of {len(tests)} rows"
         f"{'; NOT in ' + '; '.join(off) if off else ''}.", "",
         "## Task 4f: reliability of the fine-tuned ranking", "",
         f"Reliable: R at least {sn.MIN_R} and the lower limit above 0. nan: the score is not defined on that target. In "
         "rows without collapsed runs the seeds are the harmonic mean over the encoders.", "",
         "| setting | target | models | seeds | R [95% limits] | reliable | gap, H-score | gap, LogME |",
         "|---|---|---|---|---|---|---|---|", *map(rel_line, rel)]
    return L


def run(a: argparse.Namespace) -> None:
    md = sn.new_file(a.out, ".md")
    outs = {k: sn.new_file(a.out, f"_{k}.tsv") for k in ("tests", "settings", "intervals", "reliability", "simulation")}
    files = {k: Path(a.record) / rel for k, (rel, _) in RECORD.items()}
    side = {k: Path(a.frozen) / f"c6x_frozen_{k[0]}_{k[1]}.tsv" for k in v5.FROZEN_MD5}
    pins = [*((files[k], want) for k, (_, want) in RECORD.items()),
            *((side[k], want) for k, want in v5.FROZEN_MD5.items()),
            (Path(a.executions), sn.FILES["executions"]), (Path(a.scores), sn.FILES["scores"]),
            (Path(a.gold), sn.FILES["gold"])]
    for p, want in pins:
        if not a.no_pin and pb.md5(p) != want:
            sys.exit(f"ABORT: {p} md5 {pb.md5(p)}, expected {want}")
    kt_scores, _ = c1.load_scores(a.layers, not a.no_pin)
    kt_mean, per_seed = pb.kt_gold(load_gold(a.executions)[0], list(c3.TARGETS))
    gold = t4.load_gold(Path(a.gold))
    scores = c3.nlp_complete(t4.load_scores(a.scores), gold, "NLP scores")
    values, collapsed, near = load_runs([files["sweep"], files["lower"]])
    old = cv.load_frozen(Path(a.c6_frozen), not a.no_pin)
    frozen = {(z, t): old[(z, t)] if t in vx.OLD else vx.new_frozen(Path(a.frozen), z, t)
              for z in cv.ZOOS for t in cs.ORDER}
    with v5.use(v5.ALL_SEEDS):
        vision = ck.vision_targets(str(files["five_gold"]), list(cs.ORDER), frozen)
        ck.check_ties(vision, str(files["five_gold"]))
    chosen, three = picks(values, FOUR), own(values, gold, scores, fixed(SEEDS))
    sets = {KT: sn.kt_targets(per_seed, kt_scores, c3.load_frozen_kt(a.frozen_kt, not a.no_pin), kt_mean),
            PUB: sn.nlp_targets(gold, scores), OWN: own(values, gold, scores, fixed(SIX)),
            TUNED: own(values, gold, scores, chosen), STD: vision["standard"], HET: vision["hetero"]}
    agree = {"three": agreement(three, gold), OWN: agreement(sets[OWN], gold), TUNED: agreement(sets[TUNED], gold)}
    less = own(values, gold, scores, fixed(SIX), collapsed)
    sides = [(TUNED, RELIABLE, [t for t in sets[TUNED] if t["reliable"]]),
             (TUNED, "one rate per encoder, chosen in sample", own(values, gold, scores, picks(values, FOUR, True))),
             (TUNED, "three rates, without 5e-6 (14.25)", own(values, gold, scores, picks(values, THREE))),
             (OWN, "seeds 42, 1, 2 only", three), (OWN, "without collapsed runs", less)]
    rel = [r for name, ts in sets.items() for r in sn.rel_rows(name, ts)]
    tests = [r for name, ts in sets.items() if name != TUNED for r in test_rows(name, ALL, ts)]
    done = "none (tests)" if a.no_pin else reproduce(files, sets, tests, rel, three, agree)
    sim, passed = simulate(a.repeats, a.draws)
    i = next(i for i, r in enumerate(tests) if r["setting"] == STD)
    tests[i:i] = test_rows(TUNED, ALL, sets[TUNED])
    tests += [r for name, version, ts in sides for r in test_rows(name, version, ts)]
    rel += sn.rel_rows(f"{OWN}, without collapsed runs", less)
    keys = ("gap", "rho_frozen", "rho_tuned")
    intervals = [*interval_rows(OWN, ALL, sets[OWN], keys[:1]), *interval_rows(TUNED, ALL, sets[TUNED], keys[:1]),
                 *(r for z in (STD, HET) for r in interval_rows(z, ALL, sets[z], keys)),
                 *interval_rows(HET, "without BloodMNIST and EuroSAT",
                                [t for t in sets[HET] if t["name"] not in LEFT_OUT], keys[:1])]
    table = table_1b(sets, agree, collapsed, chosen)
    with patch.object(b9, "RATES", FOUR):
        rates = b9.rate_counts([r for c in chosen.values() for r, _ in c])
    body = report(a, {"tests": tests, "rel": rel, "sim": sim, "passed": passed, "collapsed": collapsed, "near": near,
                      "table": table, "intervals": intervals, "rates": rates})
    sums = {outs[k].name: sn.write_tsv(outs[k], rows) for k, rows in (
        ("tests", tests), ("settings", table), ("intervals", intervals), ("reliability", rel), ("simulation", sim))}
    inputs = {p.name: pb.md5(p) for p in (*(p for p, _ in pins), *map(Path, (*a.layers, *a.frozen_kt)))}
    L = ["# Paper B final tasks: seed-noise test at the tuned rate, missing numbers, figure data", "",
         f"Design {DESIGN} {CODE[DESIGN]}. Script md5 {pb.md5(__file__)}. Evidence class: the rows \"{ALL}\" are recorded "
         "in 14.28 and 14.35 and printed again, except those at the tuned rate. The tests at the tuned rate and the "
         "other rows of Task 1a were fixed after the recorded gaps were read and before any of their p-values was "
         "computed.", "",
         f"Inputs: {', '.join(f'{k} {v}' for k, v in inputs.items())}.", "",
         f"Reproduced before the new tests: {done}.", "", *body, "",
         f"Tables (md5): {', '.join(f'{k} {v}' for k, v in sums.items())}."]
    md.write_text("\n".join(L) + "\n")
    print(md.read_text() + f"wrote {md} md5 {pb.md5(md)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--executions", required=True)
    ap.add_argument("--scores", required=True, help="task4_scores.jsonl")
    ap.add_argument("--gold", default=str(t4.GOLD))
    ap.add_argument("--layers", nargs="+", required=True, help="tg1_layerdiag7_kt_<target>.jsonl")
    ap.add_argument("--frozen-kt", nargs="+", required=True, help="frozen_gold_kt_<target>.jsonl")
    ap.add_argument("--c6-frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--frozen", required=True, help="folder of c6x_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--record", default=str(cv.REPO / "benchmark_final"), help="folder of the recorded reports")
    ap.add_argument("--repeats", type=int, default=sn.REPEATS)
    ap.add_argument("--draws", type=int, default=sn.DRAWS, help="draws of the simulated check only")
    ap.add_argument("--out", required=True, help="output stem; existing outputs are refused")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins and the reproduction")
    a = ap.parse_args(argv)
    if not a.no_pin:
        for rel, want in CODE.items():
            if pb.md5(cv.REPO / rel) != want:
                sys.exit(f"ABORT: {rel} md5 {pb.md5(cv.REPO / rel)}, expected {want}")
    run(a)


if __name__ == "__main__":
    main()
