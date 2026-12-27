from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np

from analysis import paperB_b8_parc_scaled as b8
from analysis import paperB_c3_layer_mean as c3
from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from analysis import paperB_stats as pb
from analysis import paperB_stats_new as ps
from analysis import task4_evaluate as t4
from analysis.evaluate_estimators import load_gold
from analysis.reversal_table import cand_of

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "docs/paperB_seed_noise_and_checks_design.md"
CODE = {**sn.CODE, **cv.CODE, **b8.CODE,
        "analysis/paperB_seed_noise.py": "a9f254f845608d488ff4c9b55748032f",
        "analysis/paperB_b8_parc_scaled.py": "051e3717ebcce8647f345a8935c07ef2",
        "analysis/paperB_stats_new.py": "996127d97961d2065f16060c79bf3772",
        "docs/paperB_vision_extension_design.md": "bec1021f6dab82bc4758ef137861b6a3",
        "docs/paperB_vision_extension_amendment1.md": "41d69a735d3b86f02c1aa14f9e315c2b"}
IMAGENET_MD5 = "9e8c13fd40f9de8b06ee62b9cf0fa309"
PARC_KT_MD5 = {"algebra2005": "d662b9733c1c77b2434841aac4f7e70b",
               "algebra2006": "ab74aa7693e92225c7fe573391ec94e6",
               "assist2009": "c434d8d4cba040902dcdb300dc194484",
               "assist2017": "41486db878b99588546a3d54603c5419",
               "bridge2006": "23623d131d33f355c6d03076d28a0cd9",
               "ednet": "e827cf10c154d4d15aa991de25776622",
               "junyi": "b879adb427bea181d71d98fe2f06d3c0"}
PARC_NLP_MD5 = "9b965b23e40e834572116c1880e36e07"
TORCHVISION = "0.20.1"
ESTS = sn.ESTS
QUANTITIES = ("rho_frozen", "rho_tuned", "gap", "top1", "regret")
MAIN_READOUT = ("frozen_linear", 1e-4)
READOUTS = (MAIN_READOUT, ("frozen_linear_skillbias", 1e-4), ("frozen_linear_skillbias", 1e-2))
SINGH = ("resnet152", "densenet201", "resnet101", "densenet169", "resnet50", "densenet121",
         "resnet34", "googlenet", "inception_v3", "mobilenet_v2", "mnasnet1_0")
FIXED = {"imagenet": "ImageNet-1K top-1", "singh": "Singh et al. order"}
RECORD_1518 = {("KT", "rho_tuned"): "-0.1395 [-0.2942, -0.0187]; -0.1706 to -0.0694",
               ("KT", "top1"): "4/21", ("KT", "regret"): "0.0062",
               ("NLP", "rho_tuned"): "+0.1274 [-0.1595, +0.4869]; -0.0476 to +0.2217",
               ("NLP", "rho_frozen"): "+0.5405", ("NLP", "top1"): "6/30",
               ("NLP", "regret"): "3.33"}
RHO, POINTS, TIE = "0.0001", "0.01", 1e-9
INTERVALS = ("Intervals: 95% cluster bootstrap over {} (analysis/intervals.py cluster_ci, 20,000 "
             "resamples, random.Random(0)), then the leave-one-out range.")


def word(s: dict) -> str:
    return "above zero" if s["lo"] > 0 else "below zero" if s["hi"] < 0 else "inconclusive"


def show(s: dict, quantity: str, regret_places: str = POINTS) -> str:
    places = {"regret": regret_places, "top1": POINTS}.get(quantity, RHO)
    return ps.interval(s, places, quantity not in ("regret", "top1"))


def out_files(a: argparse.Namespace, *names: str) -> tuple[Path, dict]:
    return sn.new_file(a.out, ".md"), {k: sn.new_file(a.out, f"_{k}.tsv") for k in names}


def save(md: Path, tsvs: dict, tables: dict, title: str, kind: str, inputs: dict,
         body: list[str]) -> None:
    sums = {p.name: sn.write_tsv(p, tables[k]) for k, p in tsvs.items()}
    named = [", ".join(f"{k} {v}" for k, v in d.items()) for d in (inputs, sums)]
    md.write_text("\n".join([f"# {title}", "", f"Design {DESIGN} {CODE[DESIGN]}. Script md5 "
                             f"{pb.md5(__file__)}. Evidence class: {kind}.", "",
                             f"Inputs: {named[0]}.", "", *body, "", f"Tables (md5): {named[1]}."])
                  + "\n")
    print(md.read_text())


def imagenet(a: argparse.Namespace) -> None:
    import torchvision

    version = torchvision.__version__.split("+")[0]
    if not a.no_pin and version != TORCHVISION:
        sys.exit(f"ABORT: torchvision {version}, the design names {TORCHVISION}")
    rows = []
    for m in cv.STANDARD:
        w = torchvision.models.get_model_weights(m).IMAGENET1K_V1
        rows.append({"model": m, "weights": str(w), "torchvision": version,
                     "acc1": float(w.meta["_metrics"]["ImageNet-1K"]["acc@1"])})
    out = sn.new_file(a.out, ".tsv")
    md5 = sn.write_tsv(out, rows)
    print(out.read_text() + f"wrote {out} md5 {md5}")


def read_imagenet(path: str, pinned: bool) -> dict:
    if pinned and pb.md5(path) != IMAGENET_MD5:
        sys.exit(f"ABORT: {path} md5 {pb.md5(path)}, expected {IMAGENET_MD5}")
    rows = pb.read_tsv(path)
    acc = {r["model"]: float(r["acc1"]) for r in rows}
    if len(rows) != len(acc) or set(acc) != set(cv.STANDARD) or not all(
            map(math.isfinite, acc.values())):
        sys.exit(f"ABORT: {path} does not hold one accuracy for each of the 11 standard models")
    return acc


def judged(t: dict, scores: dict, what: str) -> dict:
    ref, gold = (dict(zip(t["models"], t[k].tolist(), strict=True)) for k in ("frozen", "means"))
    if set(scores) != set(gold):
        sys.exit(f"ABORT: {what} does not rank the models of {t['name']}")
    best, high = max(gold.values()), max(scores.values())
    picks = [m for m in scores if scores[m] == high]
    rf, rt = cv.rho(scores, ref, what), cv.rho(scores, gold, what)
    return {"rho_frozen": rf, "rho_tuned": rt, "gap": rf - rt,
            "top1": st.mean(float(gold[m] == best) for m in picks),
            "regret": st.mean(best - gold[m] for m in picks)}


def estimator(t: dict, e: str) -> dict | None:
    return t["raw"][e] and dict(zip(t["models"], t["raw"][e][0], strict=True))


def vision_targets(gold: str, names: list[str], frozen: dict) -> dict:
    rows = pb.read_tsv(gold)
    if {r["target"] for r in rows} != set(names):
        sys.exit(f"ABORT: {gold} does not cover exactly {names}")
    return {z: [sn.vision_target(t, [r for r in rows if (r["zoo"], r["target"]) == (z, t)],
                                 frozen[(z, t)], list(ms), {e: e for e in ESTS}) for t in names]
            for z, ms in cv.ZOOS.items()}


def check_1414(old: dict, table: str) -> None:
    recorded = {(r["zoo"], r["target"]): r for r in pb.read_tsv(table) if r["gold"] == "mean"}
    for z, ts in old.items():
        for t in ts:
            for e in ESTS:
                got = judged(t, estimator(t, e), f"{z} {t['name']} {e}")
                rec = recorded[(z, t["name"])]
                want = {k: ps.as_bool(rec[f"{e}_{k}"]) if k == "top1" else float(rec[f"{e}_{k}"])
                        for k in QUANTITIES}
                bad = [k for k in QUANTITIES if abs(got[k] - want[k]) > TIE]
                if bad:
                    sys.exit(f"ABORT: {z} {t['name']} {e} {bad[0]} is {got[bad[0]]!r}, 14.14 has "
                             f"{want[bad[0]]!r}")


def check_ties(final: dict, path: str) -> None:
    for z, ts in final.items():
        for t in ts:
            d = np.diff(np.sort(t["means"]))
            if ((d > 0) & (d < TIE)).any():
                sys.exit(f"ABORT: {path} {z} {t['name']} has golds that differ by less than {TIE}; "
                         "amendment 1 asks for equal values")


def sign(x: float) -> int:
    return 0 if abs(x) <= sn.TOL else 1 if x > 0 else -1


def mean_gap(targets: list[dict], e: str) -> float:
    return math.fsum(t["ests"][e]["gap"] for t in targets) / len(targets)


def leave_one_out(targets: list[dict], e: str) -> dict:
    ts = [t for t in targets if t["ests"][e] is not None]
    if len(ts) < 2:
        sys.exit(f"ABORT: {e} is defined on {len(ts)} targets, leaving one out needs 2")
    return {"targets": len(ts), "full": mean_gap(ts, e),
            "target": {t["name"]: mean_gap([x for x in ts if x is not t], e) for t in ts},
            "model": {m: mean_gap(sn.drop_model(ts, m), e) for m in ts[0]["models"]}}


def extreme(values: dict, pick) -> str:
    x = pick(values.values())
    who = [k for k, v in values.items() if abs(v - x) <= sn.TOL]
    return f"{pb.q(x, RHO, True)} ({', '.join(who)})"


def part_4a(final: dict) -> tuple[list[str], list[dict]]:
    L = ["## 4a. Mean gap with one target or one model left out", "",
         "Gap: rho_frozen minus rho_tuned. With one model left out, every correlation is computed "
         "again on the remaining models. A target on which a score is not defined enters no mean of "
         "that score. In parentheses: what was left out. Sign changes: the cases in which the mean "
         "does not keep the sign of the full mean.", "",
         "| zoo | estimator | targets | mean gap | left out | smallest | largest | sign changes |",
         "|---|---|---|---|---|---|---|---|"]
    rows = []
    for z, ts in final.items():
        for version, kept in (("all", ts), ("without BloodMNIST",
                                            [t for t in ts if t["name"] != "bloodmnist"])):
            for e in ESTS:
                r = leave_one_out(kept, e)
                base = {"zoo": z, "estimator": e, "version": version, "targets": r["targets"]}
                rows.append({**base, "left_out": "none", "name": "", "mean_gap": r["full"]})
                for kind in ("target", "model"):
                    v = r[kind]
                    rows += [{**base, "left_out": kind, "name": k, "mean_gap": x}
                             for k, x in v.items()]
                    flips = [k for k, x in v.items() if sign(x) != sign(r["full"])]
                    L.append(f"| {z} | {e} | {r['targets']}, {version} | "
                             f"{pb.q(r['full'], RHO, True)} | one {kind} | {extreme(v, min)} | "
                             f"{extreme(v, max)} | {', '.join(flips) or 'none'} |")
    return L, rows


def part_4b(targets: list[dict], acc: dict) -> tuple[list[str], list[dict], list[dict]]:
    fixed = {"imagenet": acc, "singh": {m: -float(i) for i, m in enumerate(SINGH)}}
    names = {**FIXED, **{e: e for e in ESTS}}
    per: dict = {k: [] for k in names}
    for t in targets:
        for k in names:
            scores = fixed[k] if k in fixed else estimator(t, k)
            if scores:
                per[k].append({"group": t["name"], **judged(t, scores, f"{t['name']} {k}")})
    L = ["## 4b. Two fixed rankings of the standard zoo", "",
         f"ImageNet-1K top-1: published by torchvision {TORCHVISION} for the IMAGENET1K_V1 weights. "
         "Singh et al.: arXiv 2510.06448, section 5.2, by model size and family. Neither uses the "
         "target. Models tied at rank 1 share top-1 and regret. Regret in accuracy points.", "",
         "| target | ranking | rho_frozen | rho_tuned | gap | top-1 | regret |",
         "|---|---|---|---|---|---|---|"]
    for t in targets:
        for k, name in names.items():
            r = next((r for r in per[k] if r["group"] == t["name"]), None)
            L.append(f"| {t['name']} | {name} | " + ("score not defined | | | | |" if r is None else
                     " | ".join([*(pb.q(r[x], RHO, True) for x in QUANTITIES[:3]),
                                 {1.0: "yes", 0.0: "no"}.get(r["top1"]) or pb.q(r["top1"], POINTS),
                                 pb.q(r["regret"], POINTS)]) + " |"))
    L += ["", "Means over the targets. " + INTERVALS.format("the targets")
          + " An interval that spans zero is inconclusive.", "",
          "| ranking | targets | rho_frozen | rho_tuned | gap | top-1 share | regret |",
          "|---|---|---|---|---|---|---|"]
    means = []
    for k, name in names.items():
        s = {x: ps.summarize(per[k], x) for x in QUANTITIES}
        means += [{"ranking": k, "minus": "", "quantity": x, **v} for x, v in s.items()]
        L.append(f"| {name} | {len(per[k])} | " + " | ".join(show(s[x], x) for x in QUANTITIES)
                 + " |")
    L += ["", "Paired difference in rho_tuned, fixed ranking minus estimator, over the targets on "
          "which the estimator is defined. An interval that spans zero is inconclusive.", "",
          "| fixed ranking | minus | targets | mean difference | interval |", "|---|---|---|---|---|"]
    for k, name in FIXED.items():
        mine = {r["group"]: r["rho_tuned"] for r in per[k]}
        for e in ESTS:
            s = ps.summarize([{"group": r["group"], "d": mine[r["group"]] - r["rho_tuned"]}
                              for r in per[e]], "d")
            means.append({"ranking": k, "minus": e, "quantity": "rho_tuned", **s})
            L.append(f"| {name} | {e} | {s['units']} | {show(s, 'd')} | {word(s)} |")
    rows = [{"target": r["group"], "ranking": k, **{x: r[x] for x in QUANTITIES}}
            for k in names for r in per[k]]
    return L, rows, means


def vision(a: argparse.Namespace) -> None:
    if len(set(a.new_targets)) != len(a.new_targets):
        sys.exit(f"ABORT: --new-targets repeats a target: {a.new_targets}")
    md, tsvs = out_files(a, "left_out", "fixed", "fixed_means")
    inputs = sn.check_files(a, ("c6_gold", "c6_table"))
    acc = read_imagenet(a.imagenet, not a.no_pin)
    frozen = cv.load_frozen(Path(a.c6_frozen), not a.no_pin)
    inputs |= {Path(p).name: pb.md5(p) for p in (a.final_gold, a.imagenet)}
    for z in cv.ZOOS:
        for t in a.new_targets:
            frozen[(z, t)] = sn.new_cell(a.frozen, z, t)
            name = f"c6x_frozen_{z}_{t}.tsv"
            inputs[name] = pb.md5(Path(a.frozen) / name)
    check_1414(vision_targets(a.c6_gold, list(sn.OLD_TARGETS), frozen), a.c6_table)
    final = vision_targets(a.final_gold, [*sn.OLD_TARGETS, *a.new_targets], frozen)
    check_ties(final, a.final_gold)
    left, left_rows = part_4a(final)
    fixed, fixed_rows, means = part_4b(final["standard"], acc)
    save(md, tsvs, {"left_out": left_rows, "fixed": fixed_rows, "fixed_means": means},
         "Paper B experiments 4a and 4b: vision checks", "descriptive", inputs,
         ["Reproduced first, on the old gold: rho_frozen, rho_tuned, gap, top-1 and regret of 14.14 "
          "(2 zoos, 4 targets, 2 estimators), within 1e-9.", "", *left, "", *fixed])


def kt_readout(a: argparse.Namespace) -> None:
    md, tsvs = out_files(a, "targets", "means")
    inputs = sn.check_files(a, ("frozen_cells",))
    cells = pb.read_tsv(a.frozen_cells)
    per, means = [], []
    for name, lam in READOUTS:
        rows = [r for r in cells if r["readout"] == name and float(r["lam"]) == lam]
        if sorted(r["target"] for r in rows) != sorted(c3.TARGETS):
            sys.exit(f"ABORT: {a.frozen_cells} {name} {lam:g} does not cover the 7 targets once each")
        for e in ESTS:
            recs = [{"group": r["target"], "readout": name, "lam": lam, "estimator": e,
                     "rho_frozen": float(r[f"{e}_rho_frozen"]),
                     "rho_tuned": float(r[f"{e}_rho_tuned"])} for r in rows]
            for r in recs:
                r["gap"] = r["rho_frozen"] - r["rho_tuned"]
                if not math.isfinite(r["gap"]):
                    sys.exit(f"ABORT: {r['group']} {name} {e} has no finite gap")
            per += recs
            means += [{"readout": name, "lam": lam, "estimator": e, "quantity": k,
                       **ps.summarize(recs, k)} for k in QUANTITIES[:3]]
    tuned: dict = {}
    for r in per:
        if tuned.setdefault((r["group"], r["estimator"]), r["rho_tuned"]) != r["rho_tuned"]:
            sys.exit(f"ABORT: {r['group']} {r['estimator']} rho_tuned changes with the readout")
    s = {(m["readout"], m["lam"], m["estimator"], m["quantity"]): m for m in means}
    checks = [] if a.no_pin else [
        sn.expect(f"14.2 KT {e}", pb.q(s[(*MAIN_READOUT, e, "gap")]["value"], RHO, True),
                  c3.GAP_142[("KT", e)]) for e in ESTS]
    L = [f"Reproduced first, main readout: {'; '.join(checks) or 'none (tests)'}.", "",
         "The frozen reference is the next-skill readout (frozen_linear_skillbias), first with L2 "
         "1e-4, then with 1e-2 as sensitivity. The recorded main readout (frozen_linear, 1e-4) is "
         "printed beside it. Values of 12.10, mean over the 3 estimator seeds; the fine-tuned side is "
         "the same in every row.", "",
         "| target | estimator | rho_tuned | "
         + " | ".join(f"gap, {n} {lam:g}" for n, lam in READOUTS) + " |",
         "|---|---|---|---|---|---|"]
    for t in c3.TARGETS:
        for e in ESTS:
            g = {(r["readout"], r["lam"]): r["gap"] for r in per
                 if (r["group"], r["estimator"]) == (t, e)}
            L.append(f"| {t} | {e} | {pb.q(tuned[(t, e)], RHO, True)} | "
                     + " | ".join(pb.q(g[k], RHO, True) for k in READOUTS) + " |")
    L += ["", "Means over the 7 targets. " + INTERVALS.format("the targets")
          + " An interval that spans zero is inconclusive.", "",
          "| readout | L2 | estimator | rho_frozen | gap | interval of the gap |",
          "|---|---|---|---|---|---|"]
    L += [f"| {n} | {lam:g} | {e} | {show(s[(n, lam, e, 'rho_frozen')], 'rho_frozen')} | "
          f"{show(s[(n, lam, e, 'gap')], 'gap')} | {word(s[(n, lam, e, 'gap')])} |"
          for n, lam in READOUTS for e in ESTS]
    save(md, tsvs, {"targets": [{"target": r.pop("group"), **r} for r in per], "means": means},
         "Paper B experiment 4c: knowledge tracing against the next-skill readout", "retrospective",
         inputs, L)


def parc_kt(paths: list[str], pinned: bool) -> dict:
    raw = b8.load_kt(paths, b8.KT_NEW, PARC_KT_MD5 if pinned else None)
    out: dict = {t: {} for t in c3.TARGETS}
    for (t, s), cell in raw.items():
        out[t][s] = {cand_of(c): float(v) for c, v in cell.items() if c != "scratch"}
        if sorted(out[t][s]) != list(c3.SOURCES) or not all(map(math.isfinite, out[t][s].values())):
            sys.exit(f"ABORT: parc_scaled {t} seed {s} is not 7 sources with finite scores")
    return out


def parc_nlp(path: str, gold: dict, pinned: bool) -> dict:
    if pinned and pb.md5(path) != PARC_NLP_MD5:
        sys.exit(f"ABORT: {path} md5 {pb.md5(path)}, expected {PARC_NLP_MD5}")
    raw = b8.load_nlp(path, b8.NLP_NEW)
    want = {(t, p, s) for t in c3.NLP_TASKS for p in c3.POOLINGS for s in c3.SEEDS}
    if set(raw) != want or any(set(c) != set(gold[k[:2]]) or not all(map(math.isfinite, c.values()))
                               for k, c in raw.items()):
        sys.exit(f"ABORT: {path} is not 7 models with finite scores in the 30 rankings")
    return {(b8.NLP_NEW, t, p): {s: raw[(t, p, s)] for s in c3.SEEDS}
            for t in c3.NLP_TASKS for p in c3.POOLINGS}


def check_1518(cells: dict) -> str:
    for k, want in RECORD_1518.items():
        if not f"{cells[k]} ".startswith(f"{want} "):
            sys.exit(f"ABORT: parc_scaled {k[0]} {k[1]} is {cells[k]}, 15.18 has {want}")
    return f"{len(RECORD_1518)} values of 15.18, two of them with interval and range"


def parc(a: argparse.Namespace) -> None:
    md, tsvs = out_files(a, "groups", "means")
    inputs = sn.check_files(a, ("executions", "gold"))
    inputs |= {Path(p).name: pb.md5(p) for p in (*a.frozen_kt, *a.kt_scaled, a.nlp_scaled)}
    frozen = c3.load_frozen_kt(a.frozen_kt, not a.no_pin)
    kt_gold, _ = pb.kt_gold(load_gold(a.executions)[0], list(c3.TARGETS))
    recs, units = c3.kt_recs(parc_kt(a.kt_scaled, not a.no_pin), kt_gold, frozen)
    gold = t4.load_gold(Path(a.gold))
    nlp = c3.nlp_recs(parc_nlp(a.nlp_scaled, gold, not a.no_pin), gold, b8.NLP_NEW)
    sets = {"KT": {k: units if k in ("rho_frozen", "gap") else recs for k in QUANTITIES},
            "NLP": dict.fromkeys(QUANTITIES, nlp)}
    means, groups, cells = [], [], {}
    for dom, by in sets.items():
        for k, rs in by.items():
            col = "rho" if k == "rho_tuned" and rs is not units else k
            s = ps.summarize(rs, col)
            means.append({"domain": dom, "quantity": k, **s})
            cells[(dom, k)] = show(s, k, c3.REGRET_PLACES[dom])
            if k == "top1":
                cells[(dom, k)] = f"{sum(r['top1'] for r in rs)}/{len(rs)} ({cells[(dom, k)]})"
            if k == "gap":
                gap_word = word(s)
        for g in dict.fromkeys(r["group"] for r in by["rho_tuned"]):
            groups.append({"domain": dom, "group": g, **{
                k: st.mean(r["rho" if k == "rho_tuned" and rs is not units else k] for r in rs
                           if r["group"] == g) for k, rs in by.items()}})
        cells[(dom, "word")] = gap_word
    check = "none (tests)" if a.no_pin else check_1518(cells)
    L = [f"Reproduced first: {check}.", "",
         "parc_scaled: PARC with standardized PCA components (15.18), in place of the recorded scores "
         "of 12.21, which stay as recorded. Knowledge tracing: 7 pretrained sources, 7 targets, 3 "
         "estimator seeds, six-seed gold, frozen reference frozen_linear L2 1e-4. NLP: 7 encoders, 5 "
         "tasks, 2 inputs, 3 estimator seeds, published means. Regret in AUC for knowledge tracing "
         "and in points for NLP. " + INTERVALS.format("the 7 targets or the 5 tasks")
         + " An interval that spans zero is inconclusive.", "",
         "| domain | rho_frozen | rho_tuned | gap | top-1 (share) | regret | interval of the gap |",
         "|---|---|---|---|---|---|---|"]
    L += [f"| {dom} | " + " | ".join(cells[(dom, k)] for k in (*QUANTITIES, "word")) + " |"
          for dom in sets]
    L += ["", "Per target or task, mean over its rankings:", "",
          "| domain | target or task | rho_frozen | rho_tuned | gap | top-1 share | regret |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {r['domain']} | {r['group']} | "
          + " | ".join(pb.q(r[k], RHO, True) for k in QUANTITIES[:3])
          + f" | {pb.q(r['top1'], POINTS)} | {pb.q(r['regret'], c3.REGRET_PLACES[r['domain']])} |"
          for r in groups]
    save(md, tsvs, {"groups": groups, "means": means},
         "Paper B experiment 4d: PARC with standardized components", "retrospective", inputs, L)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    i = sub.add_parser("imagenet")
    v = sub.add_parser("vision")
    v.add_argument("--c6-frozen", required=True, help="folder of c6_frozen_<zoo>_<target>.tsv")
    v.add_argument("--c6-gold", required=True)
    v.add_argument("--c6-table", required=True, help="paperB_c6_vision.tsv")
    v.add_argument("--frozen", required=True, help="folder of c6x_frozen_<zoo>_<target>.tsv")
    v.add_argument("--final-gold", required=True)
    v.add_argument("--new-targets", nargs="+", required=True, choices=sn.NEW_TARGETS)
    v.add_argument("--imagenet", required=True, help="the .tsv of the imagenet step")
    k = sub.add_parser("kt-readout")
    k.add_argument("--frozen-cells", required=True, help="frozen_gold_cells.tsv")
    p = sub.add_parser("parc")
    p.add_argument("--executions", required=True)
    p.add_argument("--frozen-kt", nargs="+", required=True, help="frozen_gold_kt_<target>.jsonl")
    p.add_argument("--kt-scaled", nargs="+", required=True, help="tg1_parc_scaled_kt_<target>.jsonl")
    p.add_argument("--nlp-scaled", required=True, help="task4_parc_scaled_scores.jsonl")
    p.add_argument("--gold", default=str(t4.GOLD))
    for s in (i, v, k, p):
        s.add_argument("--out", required=True)
        s.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    if not a.no_pin:
        for rel, want in CODE.items():
            if pb.md5(ROOT / rel) != want:
                sys.exit(f"ABORT: {rel} md5 {pb.md5(ROOT / rel)}, expected {want}")
    {"imagenet": imagenet, "vision": vision, "kt-readout": kt_readout, "parc": parc}[a.step](a)


if __name__ == "__main__":
    main()
