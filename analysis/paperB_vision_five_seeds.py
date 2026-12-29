from __future__ import annotations

import argparse
import contextlib
import math
import statistics as st
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from analysis import paperB_c3_layer_mean as c3
from analysis import paperB_c6_posthoc as ph
from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from analysis import paperB_stats as pb
from analysis import paperB_stats_new as ps
from analysis import paperB_vision_checks as ck
from analysis import paperB_vision_extension as vx
from scripts import c6_extract as ex
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx

DESIGN = "docs/paperB_vision_five_seeds_design.md"
CODE = {**vx.CODE, **ck.CODE, DESIGN: "788dc89bc8a583d87f07cc62ee02dca4",
        "analysis/paperB_vision_extension.py": "e6b141ebfc2bf217226416789b08c83d",
        "analysis/paperB_vision_checks.py": "8a3274b7cbc7dddfcea913d1f1af1fbd"}
RECORD = {
    "gold": ("paperB_additional/vision_extension_gold.tsv", "07ecaa327e1340033894ead822caf5d1"),
    "extension": ("paperB_additional/vision_extension.md", "02c445712670fddbcfb95885a8b2f910"),
    "noise": ("paperB_seed_noise/vision.md", "d5a79f9dfb9605c328bc92772135b541"),
    "checks": ("paperB_additional/4ab_vision.md", "93029b5a3205947467b056258f63ae13"),
    "first": ("paperB_seed_noise/kt_nlp_tests.tsv", "4222f0a63b06efe2783ce3178eced817"),
    "reliability": ("paperB_seed_noise/vision_reliability.tsv", "42f3cb1b1b09e8c48a46fbcfbf5d195b"),
    "tests": ("paperB_seed_noise/vision_tests.tsv", "1430ad456a85c5ea3bbb2ead8ee85314"),
    "corrected": ("paperB_seed_noise/vision_corrected.tsv", "e3aa703dc2cb5df8d6bd0965449d0317"),
    "left_out": ("paperB_additional/4ab_vision_left_out.tsv", "d31d0ef0792f0f35639f9fcc8f5314e3"),
    "fixed": ("paperB_additional/4ab_vision_fixed.tsv", "4720bb4800a119e8a348e0c20f91a3e1"),
    "fixed_means": ("paperB_additional/4ab_vision_fixed_means.tsv", "644a2a4c8919daa260966d3bf78572dd")}
TABLES = ("reliability", "tests", "corrected", "left_out", "fixed", "fixed_means")
FROZEN_MD5 = {("hetero", "aircraft"): "d7315f264e81c6f7e680f75aca60577b",
              ("hetero", "dermamnist_c"): "bf99f818f19a7991a06b0b1281759a06",
              ("hetero", "dtd"): "6b6abf8052a97bf0c7c2f154b492decb",
              ("standard", "aircraft"): "82745e9717ff262023835fed5214a720",
              ("standard", "dermamnist_c"): "48de9c8af21d171a433294fa482ef7a7",
              ("standard", "dtd"): "9aa280757bcf29dec8edeb325b31cfa1"}
OLD_SEEDS, NEW_SEEDS = (42, 1, 2), (3, 4)
ALL_SEEDS = (*OLD_SEEDS, *NEW_SEEDS)
SIZES = {"standard zoo": (11, 5, 7, False), "heterogeneous zoo": (12, 5, 7, False)}
SIM_SEED, NOISY_SEED = 20, 29
RHO, POINTS = vx.RHO, vx.POINTS


@contextlib.contextmanager
def use(seeds: tuple[int, ...]):
    with patch.object(cv, "SEEDS", seeds), patch.object(cv, "GOLDS", ("mean", *seeds)), \
            patch.object(c3, "SEEDS", seeds):
        yield


def sim_job(job: tuple) -> dict:
    table, name, corr, rel, noisy, seed, repeats, draws = job
    return {"table": table, "size": name,
            **sn.sim_case(SIZES[name], corr, rel, repeats, draws, seed, noisy=noisy)}


def sim_verdict(rows: list[dict]) -> tuple[bool, bool]:
    main = [r for r in rows if r["table"] == "main"]
    null = [r for r in main if r["corr"] == 1.0]
    high = [r for r in main if r["corr"] == 0.5 and r["R"] == 0.9]
    if (len(null), len(high)) != (6, 2):
        sys.exit(f"ABORT: {len(null)} null and {len(high)} power cases, expected 6 and 2")
    return (all(r["hits"] / r["repeats"] <= sn.SIZE_LIMIT for r in null),
            all(r["hits"] / r["repeats"] >= sn.POWER_LIMIT for r in high))


def simulate(a: argparse.Namespace) -> None:
    md, tsv = sn.new_file(a.out, ".md"), sn.new_file(a.out, ".tsv")
    size = (a.repeats, a.draws)
    jobs = [("main", name, corr, rel, 0, [SIM_SEED + i, j, k], *size)
            for i, name in enumerate(SIZES) for j, corr in enumerate(sn.CORRS)
            for k, rel in enumerate(sn.RELS)]
    jobs += [("one noisy model", "heterogeneous zoo", corr, 0.9, n, [NOISY_SEED, j, n], *size)
             for j, corr in enumerate(sn.NOISY_CORRS) for n in sn.NOISY_TARGETS]
    rows = [sim_job(job) for job in jobs]
    size_ok, power_ok = sim_verdict(rows)
    trial = "" if size == (sn.REPEATS, sn.DRAWS) else " TRIAL: not the settings of the design."
    L = ["# Paper B experiment 6: the seed-noise test on simulated data with 5 seeds", "",
         f"Design {DESIGN} {CODE[DESIGN]}. Script md5 {pb.md5(__file__)}. Settings: {a.repeats} "
         f"repeats, {a.draws} fake draws, p below {sn.ALPHA}.{trial}", "",
         "Simulated data only. The last two columns use the reliable targets of each repeat; repeats "
         "without one are left out of the share. In the rows \"one noisy model\" one of the models has "
         f"{sn.NOISY_FACTOR:g} times the seed SD on some targets and R is that of the rest (for "
         "information, no pass rule).", "",
         "| table | size | models | seeds | targets | targets with the noisy model | correlation of "
         "true and frozen quality | R | p below 0.05 | repeats with a reliable target | p below 0.05, "
         "reliable targets only |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['table']} | {r['size']} | {r['models']} | {r['seeds']} | {r['targets']} | "
          f"{r['noisy']} | {r['corr']} | {r['R']} | {sn.pct(r['hits'], r['repeats'])} | "
          f"{r['reliable_runs']} | {sn.pct(r['reliable_hits'], r['reliable_runs'])} |" for r in rows]
    L += ["", f"Part 1 (without a shift, at most {sn.SIZE_LIMIT:.0%} in each of 6 cases): "
          f"{'pass' if size_ok else 'FAIL'}.",
          f"Part 2 (correlation 0.5, R 0.9, at least {sn.POWER_LIMIT:.0%} in each of 2 sizes): "
          f"{'pass' if power_ok else 'FAIL'}.", "", f"Table md5 {sn.write_tsv(tsv, rows)}.", "",
          f"SIMULATION {'PASS' if size_ok and power_ok else 'FAIL'}"]
    md.write_text("\n".join(L) + "\n")
    print(md.read_text() + f"wrote {md} md5 {pb.md5(md)}")


def read_simulation(stem: str, pinned: bool) -> tuple[bool, dict]:
    verdict, power = sn.read_simulation(stem, False)
    text = Path(stem + ".md").read_text()
    if pinned and (f"Script md5 {pb.md5(__file__)}." not in text or "TRIAL" in text):
        sys.exit(f"ABORT: {stem}.md is a trial or was written by another version of this script")
    if verdict not in ("SIMULATION PASS", "SIMULATION FAIL") or set(power) != set(SIZES):
        sys.exit(f"ABORT: {stem}.md is not a finished simulation of the sizes {list(SIZES)}")
    return verdict == "SIMULATION PASS", power


def recorded_cases(path: Path, frozen: dict) -> dict:
    out = {}
    for r in pb.read_tsv(str(path)):
        z, t, m = key = r["zoo"], r["target"], r["model"]
        if key in out or m not in frozen.get((z, t), {}):
            sys.exit(f"ABORT: {path} row {key} is unknown or repeated")
        n = frozen[(z, t)][m]["n_val"], frozen[(z, t)][m]["n_test"]
        by = {s: float(r[f"gold_seed{s}"]) for s in OLD_SEEDS}
        k = sum(vx.hits(x, n[1], f"{t} {m}") for x in by.values())
        out[key] = {"n": n, "after": {
            "lr": float(r["lr"]), "edge": r["edge"] == "1", "val": float(r["val_mean"]),
            "rates": [float(x) for x in r["rates"].split(",")], "hits": k,
            "mean": 100 * k / (len(OLD_SEEDS) * n[1]), **by}}
    if len(out) != sum(map(len, frozen.values())):
        sys.exit(f"ABORT: {path} holds {len(out)} cases, expected {sum(map(len, frozen.values()))}")
    return out


def new_runs(root: Path, cases: dict, splits: list[str]) -> dict:
    labels = {t: {s: [y for _, _, y in by[s]] for s in ("val", "test")}
              for p in splits for t, by in ex.read_splits(Path(p)).items()}
    if set(labels) != set(cs.ORDER):
        sys.exit(f"ABORT: the splits files hold {sorted(labels)}, expected {sorted(cs.ORDER)}")
    for (_, t, m), c in cases.items():
        if c["n"] != tuple(len(labels[t][s]) for s in ("val", "test")):
            sys.exit(f"ABORT: {t} {m} image counts differ between the splits and the frozen table")
    runs = vx.add_runs({}, root, cs.ORDER, labels)
    want = {(t, m, c["after"]["lr"], s) for (_, t, m), c in cases.items() for s in NEW_SEEDS}
    if set(runs) != want:
        miss, extra = sorted(want - set(runs)), sorted(set(runs) - want)
        sys.exit(f"ABORT: {len(runs)} new runs, expected {len(want)}; missing {len(miss)} "
                 f"({miss[:3]}), unexpected {len(extra)} ({extra[:3]})")
    return runs


def five_seed_cases(cases: dict, runs: dict) -> dict:
    out = {}
    for (z, t, m), c in cases.items():
        g, n = c["after"], c["n"][1]
        by = {s: runs[(t, m, g["lr"], s)]["test"] for s in NEW_SEEDS}
        k = sum(vx.hits(x, n, f"{t} {m}") for x in by.values())
        out[(z, t, m)] = {**c, "new": 100 * k / (len(NEW_SEEDS) * n), "after": {
            **g, "hits": g["hits"] + k, "mean": 100 * (g["hits"] + k) / (len(ALL_SEEDS) * n), **by}}
    return out


def noise_tables(final: dict, dtd: dict, tested: bool) -> dict:
    out: dict = {"reliability": [], "tests": [], "corrected": []}

    def test(name: str, version: str, ts: list[dict]) -> None:
        if tested:
            out["tests"] += sn.test_rows(name, version, ts)

    for z, ts in final.items():
        name = sn.ZOO_NAMES[z]
        out["reliability"] += sn.rel_rows(name, ts)
        test(name, "all targets", ts)
        test(name, "reliable targets only", [t for t in ts if t["reliable"]])
        test(name, "without BloodMNIST", [t for t in ts if t["name"] != "bloodmnist"])
        out["corrected"] += sn.corr_rows(name, ts)
    less = sn.drop_model(final["hetero"], sn.NOISY_MODEL)
    out["reliability"] += sn.rel_rows(f"heterogeneous zoo without {sn.NOISY_MODEL}", less)
    test("heterogeneous zoo", f"without {sn.NOISY_MODEL}", less)
    test("standard zoo", "DTD scored on training and validation images",
         [dtd if t["name"] == "dtd" else t for t in final["standard"]])
    return out


def noise_lines(tables: dict) -> dict[str, list[str]]:
    def q4(x: float, sign: bool = False) -> str:
        return pb.q(x, RHO, sign)

    return {
        "5a": ["| setting | target | models | seeds | R [95% limits] | reliable | gap, H-score | gap, "
               "LogME |", "|---|---|---|---|---|---|---|---|",
               *(f"| {r['setting']} | {r['target']} | {r['models']} | {r['seeds']} | {q4(r['R'])} "
                 f"[{q4(r['lo'])}, {q4(r['hi'])}] | {'yes' if r['reliable'] else 'no'} | "
                 f"{q4(r['hscore_gap'], True)} | {q4(r['logme_gap'], True)} |"
                 for r in tables["reliability"])],
        "5b": ["| setting | version | estimator | targets | gap | mean fake gap | 95th percentile of "
               "fake gaps | p |", "|---|---|---|---|---|---|---|---|",
               *(f"| {r['setting']} | {r['version']} | {r['estimator']} | {r['targets']} | "
                 f"{q4(r['gap'], True)} | {q4(r['fake_mean'], True)} | {q4(r['fake_95'], True)} | "
                 f"{q4(r['p'])} |" for r in tables["tests"])],
        "5c": ["| setting | estimator | targets | gap | corrected by R | corrected by the upper limit |",
               "|---|---|---|---|---|---|",
               *(f"| {r['setting']} | {r['estimator']} | {r['targets']} | {q4(r['gap'], True)} | "
                 f"{q4(r['gap_R'], True)} | {q4(r['gap_hi'], True)} |" for r in tables["corrected"])]}


def main_tests(tests: list[dict], first: list[dict]) -> dict:
    out = {(r["setting"], r["estimator"]): float(r["p"]) for r in (*first, *tests)
           if r["version"] == "all targets"}
    if len(out) != 8:
        sys.exit(f"ABORT: {len(out)} main tests, expected 8")
    return out


def measure(cases: dict, frozen: dict, gold: Path, acc: dict, tested: bool) -> dict:
    res = vx.final_outcomes(cases, frozen)
    for r in (r for by in res.values() for one in by.values() for r in one.values() if r):
        r["gap"] = 0.0 if abs(r["gap"]) <= sn.TOL else r["gap"]
    golds = {k: c["after"] for k, c in cases.items()}
    cols = ["| zoo | target | rho_ref | estimator | rho_frozen | rho_tuned | gap | pick | top-1 | "
            "regret |", "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [x for (z, t), r in res.items() for x in vx.outcome_rows(
        z, t, r, vx.MAIN if t in vx.OLD else (*vx.MAIN, *vx.OTHERS), vx.seeds(r, "ref", "rho_tuned"))]
    t, z = vx.SIDE
    cell = {m: {**c, **{e: c[f"{e}_trainval"] for e in vx.MAIN}} for m, c in frozen[(z, t)].items()}
    side = vx.judge_all(cell, {m: golds[(z, t, m)] for m in cell}, vx.MAIN, f"{z} {t} train and val")
    spread = ["| zoo | target | lowest | highest | range | SD across models | mean seed SD | ratio |",
              "|---|---|---|---|---|---|---|---|"]
    for zz, tt in res:
        s = ph.spread(golds, zz, tt)
        spread.append(f"| {zz} | {tt} | " + " | ".join(pb.q(s[k], POINTS) for k in (
            "low", "high", "range", "across", "seed_sd", "ratio")) + " |")
    means = ["| zoo | estimator | targets | mean gap | interval |", "|---|---|---|---|---|"]
    for zz in cv.ZOOS:
        for e in vx.MAIN:
            for ts, what in ((cs.ORDER, ""), ([x for x in cs.ORDER if x != "bloodmnist"],
                                              ", without BloodMNIST")):
                s = ps.summarize(vx.mean_rows(res, zz, ts, e), "gap")
                means.append(f"| {zz} | {e} | {s['units']}{what} | {ps.interval(s, RHO, True)} | "
                             f"{vx.verdict(s)} |")
    final = ck.vision_targets(str(gold), list(cs.ORDER), frozen)
    ck.check_ties(final, str(gold))
    dtd = sn.vision_target(t, [r for r in pb.read_tsv(str(gold)) if (r["zoo"], r["target"]) == (z, t)],
                           frozen[(z, t)], list(cv.ZOOS[z]), {e: f"{e}_trainval" for e in sn.ESTS})
    tables = noise_tables(final, dtd, tested)
    left, tables["left_out"] = ck.part_4a(final)
    fixed, tables["fixed"], tables["fixed_means"] = ck.part_4b(final["standard"], acc)
    return {"res": res, "tables": tables, "outcomes": [*cols, *rows],
            "side": [*cols, *vx.outcome_rows(z, t, side, vx.MAIN, vx.seeds(side, "ref", "rho_tuned"))],
            "spread": spread, "means": means, **noise_lines(tables), "4a": left, "4b": fixed,
            "rule": vx.reading(res, list(vx.NEW), [])[3:],
            "below": {(zz, tt): sum(vx.below(cases[(zz, tt, m)], c["ref"], f"{tt} {m}")
                                    for m, c in frozen[(zz, tt)].items()) for zz, tt in res}}


def data_rows(lines: list[str]) -> list[str]:
    rows = [x for x in lines if x.startswith("|")]
    heads = {i for i in range(len(rows) - 1) if rows[i + 1].startswith("|---")}
    return [x for i, x in enumerate(rows) if i not in heads and not x.startswith("|---")]


def equal(x: object, text: str) -> bool:
    if not isinstance(x, float):
        return str(x) == text
    y = float(text)
    return math.isnan(x) and math.isnan(y) or abs(x - y) <= vx.TIE


def same_table(name: str, got: list[dict], path: Path) -> None:
    want = pb.read_tsv(str(path))
    if len(got) != len(want):
        sys.exit(f"ABORT: {name} has {len(got)} rows, {path} has {len(want)}")
    for i, (g, w) in enumerate(zip(got, want, strict=True), 1):
        if bad := [k for k in w if k not in g or not equal(g[k], w[k])] or sorted(set(g) - set(w)):
            sys.exit(f"ABORT: {name} row {i} {bad[0]} is {g.get(bad[0])!r}, {path} has "
                     f"{w.get(bad[0])!r}")


def reproduce(three: dict, holm: list[str], files: dict[str, Path]) -> str:
    for k in TABLES:
        same_table(k, three["tables"][k], files[k])
    old = [f"| {z} | {t} | after | {vx.seeds(r, 'ref', 'rho_tuned')} | {e} | "
           f"{vx.seeds(r, e, 'rho_tuned')} | {vx.seeds(r, e, 'gap')} | {vx.shares(r, e)} | "
           f"{vx.seeds(r, e, 'regret', POINTS, False)} |"
           for (z, t), r in three["res"].items() if t in vx.OLD for e in vx.MAIN]
    new = [x for k in ("outcomes", "spread") for x in data_rows(three[k])
           if x.split(" | ")[1] in vx.NEW]
    printed = {"extension": [*old, *new, *data_rows([*three["side"], *three["means"]]), *three["rule"]],
               "noise": [*data_rows([*three["5a"], *three["5b"], *three["5c"]]), *holm],
               "checks": data_rows([*three["4a"], *three["4b"]])}
    for k, lines in printed.items():
        have = set(files[k].read_text().splitlines())
        if lost := [x for x in lines if x not in have]:
            sys.exit(f"ABORT: {len(lost)} of {len(lines)} lines with three seeds are not in {files[k]}, "
                     f"first: {lost[0]}")
    return (f"the gold table byte for byte, the {len(TABLES)} tables of experiments 4a, 4b and 5a to 5c "
            f"within {vx.TIE:g}, and {sum(map(len, printed.values()))} lines of the three reports")


def beside(three: list[str], five: list[str]) -> list[str]:
    out = []
    for i, (a, b) in enumerate(zip(three, five, strict=True)):
        head = a.startswith("|") and three[i + 1:i + 2] and three[i + 1].startswith("|---")
        if a.startswith("|") and not head and not a.startswith("|---"):
            out += [f"| {len(OLD_SEEDS)} {a}", f"| {len(ALL_SEEDS)} {b}"]
            continue
        if a != b:
            sys.exit(f"ABORT: the text of a section changes with the seeds: {a!r} and {b!r}")
        out.append(f"| gold seeds {a}" if head else f"|---{a}" if a.startswith("|") else a)
    return out


def holm_lines(p: dict) -> list[str]:
    return [f"| {s} | {e} | {pb.q(p[(s, e)], RHO)} | {pb.q(h, RHO)} |"
            for (s, e), h in sn.holm(p).items()]


def seed_words(line: str) -> str:
    for a, b in ((" of 3 seeds)", f" of {len(ALL_SEEDS)} seeds)"),
                 (" of 3 single-seed golds", f" of {len(ALL_SEEDS)} single-seed golds")):
        line = line.replace(a, b)
    return line


def report(cases: tuple[dict, dict], got: tuple[dict, dict], p: tuple[dict, dict | None],
           power: dict) -> list[str]:
    (old, new), (three, five) = cases, got
    L = ["Rows marked 3 use the gold over seeds 42, 1, 2, as recorded; rows marked 5 use the gold over "
         "seeds 42, 1, 2, 3, 4 at the same rates. In parentheses: the range over the single-seed golds.",
         "", "## Outcome 1. New seeds against the recorded ones (test points)", "",
         "Per case: mean test accuracy over seeds 3 and 4 minus the recorded mean over seeds 42, 1, 2. "
         "No rule.", "", "| target | cases | mean | median |", "|---|---|---|---|"]
    for t in cs.ORDER:
        d = [c["new"] - old[k]["after"]["mean"] for k, c in new.items() if k[1] == t]
        L.append(f"| {t} | {len(d)} | {pb.q(st.mean(d), POINTS, True)} | "
                 f"{pb.q(st.median(d), POINTS, True)} |")
    L += ["", "## Outcome 2. The gold with three and with five seeds", "",
          "| zoo | target | tau-b of the two golds | best model, 3 seeds | 5 seeds | below the frozen "
          "reference, 3 seeds | 5 seeds |", "|---|---|---|---|---|---|---|"]
    for z, t in five["res"]:
        g3, g5 = ([c[(z, t, m)]["after"] for m in cv.ZOOS[z]] for c in (old, new))
        L.append(f"| {z} | {t} | {vx.versus(g3, g5)[1]} | {vx.tops(z, g3)} | {vx.tops(z, g5)} | "
                 f"{three['below'][(z, t)]} of {len(g3)} | {five['below'][(z, t)]} of {len(g5)} |")
    L += ["", "Seed spread against model spread (test points):", "",
          *beside(three["spread"], five["spread"]), "",
          "## Outcome 3. Correlations and picks per target", "",
          "Models tied at rank 1 of a score share its top-1 and regret.", "",
          *beside(three["outcomes"], five["outcomes"]), "",
          "Secondary, in no mean: the standard zoo on DTD scored on training plus validation images.", "",
          *beside(three["side"], five["side"]), "", "## Outcome 4. Mean gap per zoo", "",
          "95% cluster bootstrap over the targets (20,000 resamples, random.Random(0)), then the "
          "leave-one-target-out range. A target on which a score is not defined enters no mean of that "
          "score. An interval that spans zero is inconclusive.", "",
          *beside(three["means"], five["means"]), "", "## Outcome 5. The gap against seed noise", "",
          "### 5a. Reliability of the fine-tuned ranking", "",
          f"Reliable: R at least {sn.MIN_R} and the lower limit above 0. nan: the score is not defined on "
          "that target, which then enters 5a only.", "", *beside(three["5a"], five["5a"]), "",
          "### 5b. The gap against seed noise alone", ""]
    if p[1] is None:
        L += ["The simulated check with 5 seeds failed, so by the design 5b with five seeds is not used. "
              "The recorded result with three seeds:", "", *three["5b"]]
    else:
        L += [f"{sn.DRAWS} fake draws. p: share of fake mean gaps at least as large as the real one. "
              "Only the rows \"all targets\" are main results. none: no such row, because no target is "
              "reliable.", "", *pair_rows(three["5b"], five["5b"], 3), "", "Reading of the main tests, five seeds:", ""]
        for r in five["tables"]["tests"]:
            if r["version"] == "all targets":
                word = ("larger than seed noise alone would give" if r["p"] < sn.ALPHA else
                        "could be seed noise, which is not evidence that there is no gap; power on "
                        "simulated data: " + ", ".join(power[r["setting"]]))
                L.append(f"- {r['setting']}, {r['estimator']}: {word}.")
        h3, h5 = map(sn.holm, p)
        L += ["", "Holm-adjusted p over the 8 main tests (for information; knowledge tracing and NLP as "
              "recorded):", "", "| setting | estimator | p, 3 seeds | Holm, 3 seeds | p, 5 seeds | Holm, "
              "5 seeds |", "|---|---|---|---|---|---|"]
        L += [f"| {s} | {e} | " + " | ".join(pb.q(x[(s, e)], RHO) for x in (p[0], h3, p[1], h5)) + " |"
              for s, e in p[0]]
    L += ["", "### 5c. Corrected gap (appendix only, no test and no reading)", "",
          "Reliable targets. The rho_tuned of a target is divided by sqrt(R), or by the square root of "
          "the upper limit of R, and limited to between -1 and 1.", "",
          *pair_rows(three["5c"], five["5c"], 2), "", "## Outcome 6. 4a and 4b", ""]
    for k in ("4a", "4b"):
        L += [*(f"#{x}" if x.startswith("## ") else x for x in beside(three[k], five[k])), ""]
    return [*L, "## Reading rule (H-score, heterogeneous zoo, mean gold)", "",
            "Three seeds, the decision, as recorded:", "", *three["rule"][:3], "",
            "Five seeds, not the decision:", "", *map(seed_words, five["rule"][:3])]


def pair_rows(three: list[str], five: list[str], keys: int) -> list[str]:
    def by(lines: list[str]) -> dict:
        return {tuple(x.strip("| ").split(" | ")[:keys]): x for x in lines[2:]}

    a, b = by(three), by(five)
    out = [f"| gold seeds {three[0]}", f"|---{three[1]}"]
    empty = " | ".join(["none"] * (three[0].count("|") - 1 - keys))
    for k in dict.fromkeys([*a, *b]):
        out += [f"| {n} {x.get(k) or '| ' + ' | '.join(k) + ' | ' + empty + ' |'}"
                for n, x in ((len(OLD_SEEDS), a), (len(ALL_SEEDS), b))]
    return out


def analyze(a: argparse.Namespace) -> None:
    md = sn.new_file(a.out, ".md")
    outs = {k: sn.new_file(a.out, f"_{k}.tsv") for k in ("gold", *TABLES)}
    files = {k: Path(a.record) / rel for k, (rel, _) in RECORD.items()}
    new_frozen = {k: Path(a.frozen) / f"c6x_frozen_{k[0]}_{k[1]}.tsv" for k in FROZEN_MD5}
    pins = [*((files[k], want) for k, (_, want) in RECORD.items()),
            *((new_frozen[k], want) for k, want in FROZEN_MD5.items()),
            (Path(a.c6_splits), fx.SPLITS_MD5["old"]), (Path(a.c6x_splits), fx.SPLITS_MD5["new"])]
    for p, want in pins:
        if not a.no_pin and pb.md5(p) != want:
            sys.exit(f"ABORT: {p} md5 {pb.md5(p)}, expected {want}")
    passed, power = read_simulation(a.simulation, not a.no_pin)
    acc = ck.read_imagenet(a.imagenet, not a.no_pin)
    old_frozen = cv.load_frozen(Path(a.c6_frozen), not a.no_pin)
    frozen = {(z, t): old_frozen[(z, t)] if t in vx.OLD else vx.new_frozen(Path(a.frozen), z, t)
              for z in cv.ZOOS for t in cs.ORDER}
    first = pb.read_tsv(str(files["first"]))
    cases = recorded_cases(files["gold"], frozen)
    with tempfile.TemporaryDirectory() as tmp:
        with use(OLD_SEEDS):
            again = Path(tmp) / "three.tsv"
            if vx.write_gold(again, cases, frozen) != pb.md5(files["gold"]):
                sys.exit(f"ABORT: the gold with three seeds is not {files['gold']} byte for byte")
            three = measure(cases, frozen, files["gold"], acc, True)
            p3 = main_tests(three["tables"]["tests"], first)
            checked = reproduce(three, holm_lines(p3), files)
        runs = new_runs(Path(a.runs), cases, [a.c6_splits, a.c6x_splits])
        final = five_seed_cases(cases, runs)
        with use(ALL_SEEDS):
            gold = Path(tmp) / "five.tsv"
            vx.write_gold(gold, final, frozen)
            five = measure(final, frozen, gold, acc, passed)
        p5 = main_tests(five["tables"]["tests"], first) if passed else None
        body = report((cases, final), (three, five), (p3, p5), power)
        outs["gold"].write_bytes(gold.read_bytes())
    sums = {outs["gold"].name: pb.md5(outs["gold"])}
    sums |= {outs[k].name: sn.write_tsv(outs[k], five["tables"][k]) for k in TABLES
             if five["tables"][k]}
    inputs = {Path(p).name: pb.md5(p) for p in (
        *(p for p, _ in pins), a.imagenet, a.simulation + ".md")}
    L = ["# Paper B experiment 6: vision with five seeds", "",
         f"Design {DESIGN} {CODE[DESIGN]}. Script md5 {pb.md5(__file__)}. Evidence class: pre-specified "
         "follow-up after the three-seed results were read; three of the five seeds are the ones "
         "already read, so this is not an independent test.", "",
         f"Inputs: {', '.join(f'{k} {v}' for k, v in inputs.items())}. New runs: {len(runs)}, seeds 3 "
         "and 4; every accuracy recomputed from the saved predictions.", "",
         f"Reproduced first, with three seeds: {checked}.", "",
         f"Simulated check of 5b with 5 seeds: {'pass' if passed else 'FAIL'}.", "", *body, "",
         f"Tables with five seeds (md5): {', '.join(f'{k} {v}' for k, v in sums.items())}. In the gold "
         "table val_mean is the validation accuracy over seeds 42, 1, 2 that chose the rate."]
    md.write_text("\n".join(L) + "\n")
    print(md.read_text() + f"wrote {md} md5 {pb.md5(md)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--repeats", type=int, default=sn.REPEATS)
    s.add_argument("--draws", type=int, default=sn.DRAWS)
    v = sub.add_parser("analyze")
    v.add_argument("--record", default=str(cv.REPO / "benchmark_final"),
                   help="folder of the recorded reports and tables")
    v.add_argument("--c6-frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    v.add_argument("--frozen", required=True, help="folder of c6x_frozen_<zoo>_<target>.tsv")
    v.add_argument("--c6-splits", required=True, help="splits file of the 4 old targets")
    v.add_argument("--c6x-splits", required=True, help="splits file of the 3 new targets")
    v.add_argument("--imagenet", required=True, help="imagenet_top1.tsv")
    v.add_argument("--runs", required=True, help="the c6x_seeds.py train --out folder")
    v.add_argument("--simulation", required=True, help="--out of the simulate step")
    for p in (s, v):
        p.add_argument("--out", required=True, help="output stem; existing outputs are refused")
        p.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    if not a.no_pin:
        for rel, want in CODE.items():
            if pb.md5(cv.REPO / rel) != want:
                sys.exit(f"ABORT: {rel} md5 {pb.md5(cv.REPO / rel)}, expected {want}")
    {"simulate": simulate, "analyze": analyze}[a.step](a)


if __name__ == "__main__":
    main()
