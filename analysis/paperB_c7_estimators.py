from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from pathlib import Path

from scipy.stats import weightedtau

from analysis import paperB_c6_vision as c6
from scripts.c6_extract import REPO, TARGETS, md5
from scripts.c6_finetune import SEEDS

CODE = {"analysis/paperB_c6_vision.py": "78e40705383c134c0124ff3aef0dcf02",
        "docs/paperB_c7_estimators_design.md": "8866ba38d76ad7bd8fde9d265a5a09e5",
        "docs/paperB_c7_amendment1_ped_rescaling.md": "eca3f5a88997c6fdfbd92ace6146fcc7",
        "docs/paperB_c7_amendment2_sources.md": "2bf65324f24f2a77e97ac69abf722b96",
        "docs/paperB_c7_amendment3_lead_and_analysis.md": "6d9d2a4d0adcb48a50db5ddd652e897a",
        "scripts/c7_score.py": "286144b7ae4f1598732945955a1615e4",
        "configs/c7/published_tauw.tsv": "4c0dfac215263eadb8b0355446004257"}
PUBLISHED_ACC = "configs/c6/logme2021_table5.tsv"
PUBLISHED_TAUW = "configs/c7/published_tauw.tsv"
C6_TABLE_MD5 = "3428cf54656de1aa72feeb2f663dfbcf"
C6_GOLD_MD5 = "b5bdd82cc27c71dd81628bf9d213e63d"
NEW = ("sfda", "ped", "transrate", "gbc", "lead")
ALL = ("hscore", "logme", *NEW)
SCORE_FILES = {(z, e): f"c7r2_{z}_{e}.tsv" for z in c6.ZOOS for e in NEW if e != "lead"} | {
    (z, "lead"): f"c7lead_{z}.tsv" for z in c6.ZOOS}
SCORE_MD5 = {("standard", "sfda"): "f81e3580b1755c082e308ebd94e80a5e",
             ("standard", "ped"): "f45db3245313a31d774477885e853c8b",
             ("standard", "transrate"): "1c29dc8633aa0845a2088c450f4b43c7",
             ("standard", "gbc"): "5d7202b6a177da7a2e3058aa5a412403",
             ("standard", "lead"): "a5dfc01cd4f2758c01455a730a814dd4",
             ("hetero", "sfda"): "b79220cd64db77dfe13d3c9a06b5ad88",
             ("hetero", "ped"): "4bd9d5675109f394cb7021616cc023a6",
             ("hetero", "transrate"): "b2a051a81cf3db93b0fdb96ca4a05526",
             ("hetero", "gbc"): "196f4f653f87dcd6b3b0f8e8b35128ba",
             ("hetero", "lead"): "dde3fcd0db81488b1988f38c863496ab"}
LEAD_LOGS = {"standard": ("c7lead_standard_12713268.log", "3b15c9de67c14d32ffda74c11e83c9d0"),
             "hetero": ("c7lead_hetero_12713269.log", "6cf8f42a22a341bc91248d131b32c3c6")}
SOURCES = {"sfda": "official", "ped": "official, run B (not the authors' rescaling)",
           "transrate": "authors' listing", "gbc": "authors' code transcribed", "lead": "ours"}
SCORE_LINE = re.compile(r"^(\S+) (\S+) lead: (\S+) \((\S+), ")
CK_LINE = re.compile(r"^lead c_k (\S+): min \S+ median (\S+) max \S+$")


def pinned(p: Path, want: str, pin: bool) -> Path:
    if pin and md5(p) != want:
        sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {want}")
    return p


def check_code(repo: Path) -> None:
    c6.check_code(repo)
    for rel, want in CODE.items():
        pinned(repo / rel, want, True)


def tsv(p: Path) -> list[dict]:
    return list(csv.DictReader([x for x in p.read_text().splitlines() if not x.startswith("#")],
                               delimiter="\t"))


def load_gold(p: Path, pin: bool) -> dict:
    gold = {}
    for r in tsv(pinned(p, C6_GOLD_MD5, pin)):
        key = (r["zoo"], r["target"], r["model"])
        if key in gold:
            sys.exit(f"ABORT: {p} repeats {key}")
        gold[key] = {"mean": float(r["gold_mean"]), **{s: float(r[f"gold_seed{s}"]) for s in SEEDS}}
    want = {(z, t, m) for z, ms in c6.ZOOS.items() for t in TARGETS for m in ms}
    if set(gold) != want:
        sys.exit(f"ABORT: {p} has {len(gold)} gold rows, expected {len(want)} for the two zoos")
    return gold


def gold_of(gold: dict, z: str, t: str, g: object) -> dict:
    return {m: gold[(z, t, m)][g] for m in c6.ZOOS[z]}


def reproduce_c6(frozen: dict, gold: dict, p: Path, pin: bool) -> dict:
    rows = {(r["zoo"], r["target"], r["gold"]): r for r in tsv(pinned(p, C6_TABLE_MD5, pin))}
    res = {}
    for z in c6.ZOOS:
        for t in TARGETS:
            for g in c6.GOLDS:
                r = c6.outcomes(frozen[(z, t)], gold_of(gold, z, t, g), f"{z} {t} gold {g}")
                row = rows.get((z, t, str(g)))
                if row is None or any(str(v) != row[k] for k, v in r.items()):
                    sys.exit(f"ABORT: C6 values of {z} {t} gold {g} not reproduced from {p}")
                res[(z, t, g)] = r
    if len(rows) != len(res):
        sys.exit(f"ABORT: {p} has {len(rows)} rows, expected {len(res)}")
    return res


def load_scores(folder: Path, pin: bool) -> tuple[dict, dict, dict]:
    scores, dropped, seconds, feats = {}, {}, {}, {}
    for (z, e), name in SCORE_FILES.items():
        p = pinned(folder / name, SCORE_MD5[(z, e)], pin)
        rows = tsv(p)
        keys = [(r["target"], r["model"]) for r in rows]
        want = {(t, m) for t in TARGETS for m in c6.ZOOS[z]}
        if len(set(keys)) != len(keys) or set(keys) != want:
            sys.exit(f"ABORT: {p} rows differ from the {z} zoo times the targets")
        dropped[(z, e)], seconds[(z, e)] = [], []
        for r in rows:
            t, m = r["target"], r["model"]
            if (r["zoo"], r["estimator"]) != (z, e):
                sys.exit(f"ABORT: {p} row {t} {m} is {r['zoo']} {r['estimator']}")
            if feats.setdefault((z, t, m), r["features_md5"]) != r["features_md5"]:
                sys.exit(f"ABORT: {p} {t} {m} features md5 differs from another estimator's")
            if r["status"] != "ok":
                dropped[(z, e)].append(f"{t} {m} ({r['status']})")
                continue
            s = float(r["score"])
            if not math.isfinite(s):
                sys.exit(f"ABORT: {p} {t} {m} status ok but score {r['score']!r}")
            scores.setdefault((z, e, t), {})[m] = s
            seconds[(z, e)].append(float(r["seconds"]))
    return scores, dropped, seconds


def tau_w(sc: dict, gold: dict) -> float:
    ms = sorted(sc)
    v = weightedtau([sc[m] for m in ms], [gold[m] for m in ms])[0]
    if math.isnan(v):
        sys.exit("ABORT: weighted tau undefined (a constant ranking)")
    return float(v)


def judge(sc: dict, ref: dict, gold: dict, what: str) -> dict:
    best = max(gold.values())
    p = c6.pick(sc, what)
    sub = {m: gold[m] for m in sc}
    out = {"n": len(sc), "rho_frozen": c6.rho(sc, {m: ref[m] for m in sc}, what),
           "rho_tuned": c6.rho(sc, sub, what), "pick": p, "top1": gold[p] == best,
           "regret": best - gold[p], "tau_w": tau_w(sc, sub)}
    out["gap"] = out["rho_frozen"] - out["rho_tuned"]
    return out


def all_outcomes(frozen: dict, gold: dict, scores: dict, res6: dict) -> dict:
    res = {}
    for z in c6.ZOOS:
        for t in TARGETS:
            ref = {m: v["ref"] for m, v in frozen[(z, t)].items()}
            for g in c6.GOLDS:
                gd = gold_of(gold, z, t, g)
                for e in ALL:
                    what = f"{z} {t} gold {g} {e}"
                    sc = ({m: v[e] for m, v in frozen[(z, t)].items()} if e in c6.ESTIMATORS
                          else scores.get((z, e, t), {}))
                    if len(sc) < 3:
                        sys.exit(f"ABORT: {what} has {len(sc)} scorable candidates")
                    r = judge(sc, ref, gd, what)
                    if e in c6.ESTIMATORS:
                        r6 = res6[(z, t, g)]
                        if any(r[k] != r6[f"{e}_{k}"] for k in
                               ("rho_frozen", "rho_tuned", "gap", "pick", "top1", "regret")):
                            sys.exit(f"ABORT: {what} differs from the C6 value")
                    res[(z, t, g, e)] = r
    return res


def reading(res: dict, e: str) -> dict:
    cells = [(z, t) for z in c6.ZOOS for t in TARGETS]
    n = sum(res[(z, t, "mean", e)]["gap"] > 0 for z, t in cells)
    word = "the gap holds" if n >= 6 else "no gap" if n <= 2 else "mixed"
    return {"word": word, "n": n, "cells": len(cells),
            "seeds": {s: sum(res[(z, t, s, e)]["gap"] > 0 for z, t in cells) for s in SEEDS}}


def comparisons(res: dict, e: str) -> dict[str, list[dict]]:
    pairs = {"H1": [("hetero", t, "standard", t) for t in TARGETS]}
    for z in c6.ZOOS:
        pairs[f"H2 {z}"] = [(z, s, z, n) for n in c6.NATURAL for s in c6.SHIFTED]
    out = {}
    for name, ps in pairs.items():
        out[name] = [{"a": f"{za} {ta}", "b": f"{zb} {tb}",
                      **c6.holds({g: res[(za, ta, g, e)]["gap"] for g in c6.GOLDS},
                                 {g: res[(zb, tb, g, e)]["gap"] for g in c6.GOLDS})}
                     for za, ta, zb, tb in ps]
    return out


def load_tauw(p: Path) -> list[dict]:
    rows, seen = tsv(p), set()
    for r in rows:
        key = (r["estimator"], r["target"], r["paper"])
        if r["estimator"] not in ALL or r["target"] not in TARGETS or key in seen:
            sys.exit(f"ABORT: {p} row {key} is unknown or repeated")
        if not all(r[k].strip() for k in ("paper", "table", "page")):
            sys.exit(f"ABORT: {p} row {key} lacks paper, table or page")
        if not math.isfinite(float(r["tau_w"])):
            sys.exit(f"ABORT: {p} row {key} tau_w {r['tau_w']!r}")
        seen.add(key)
    return rows


def published(frozen: dict, scores: dict, acc: list[dict], pub: list[dict]) -> list[dict]:
    out = []
    for t in TARGETS:
        g = {r["model"]: float(r["acc_pts"]) for r in acc if r["target"] == t}
        if not g:
            continue
        for e in ALL:
            sc = ({m: frozen[("standard", t)][m][e] for m in g} if e in c6.ESTIMATORS
                  else {m: v for m, v in scores.get(("standard", e, t), {}).items() if m in g})
            theirs = [f"{r['tau_w']} ({r['paper']}, {r['table']}, p. {r['page']})"
                      for r in pub if (r["estimator"], r["target"]) == (e, t)]
            out.append({"target": t, "estimator": e, "n": len(sc), "of": len(g),
                        "ours": tau_w(sc, {m: g[m] for m in sc}), "theirs": theirs})
    return out


def lead_log(p: Path, z: str, scores: dict) -> dict:
    out, ck, warn = {}, None, 0
    for line in p.read_text().splitlines():
        if "ConvergenceWarning" in line:
            warn += 1
        elif (c := CK_LINE.match(line)) is not None:
            ck = (c.group(1), float(c.group(2)))
        elif (s := SCORE_LINE.match(line)) is not None:
            t, m = s.group(1), s.group(2)
            if s.group(4) == "ok":
                if ck is None or ck[0] != t:
                    sys.exit(f"ABORT: {p} {t} {m} has no c_k line before its score")
                if float(s.group(3)) != scores[(z, "lead", t)][m]:
                    sys.exit(f"ABORT: {p} {t} {m} score differs from the score file")
                out[(t, m)] = {"ck": ck[1], "warnings": warn}
            ck, warn = None, 0
    if warn or len(out) != sum(len(scores.get((z, "lead", t), {})) for t in TARGETS):
        sys.exit(f"ABORT: {p} lines do not match the {z} LEAD scores")
    return out


def lead_notes(logs: dict) -> list[str]:
    L = []
    for z, d in logs.items():
        for t in TARGETS:
            cell = {m: v["ck"] for (tt, m), v in d.items() if tt == t}
            lo = min(cell, key=lambda m: (cell[m], m))
            L.append(f"| {z} | {t} | {c6.q(cell[lo], 4)} ({lo}) | "
                     f"{c6.q(statistics.median(cell.values()), 4)} | {c6.q(max(cell.values()), 4)} |")
    return L


def report(res: dict, res6: dict, dropped: dict, seconds: dict, pubrows: list[dict],
           logs: dict, inputs: dict) -> list[str]:
    L = ["# C7: SFDA, PED, TransRate, GBC and LEAD on the C6 vision benchmark", "",
         "PED main run is run B (general_X = the candidate's own training features), not the "
         "authors' rescaling (amendment 2: ImageNet validation images unavailable).", "",
         "Design docs/paperB_c7_estimators_design.md with amendments 1 to 3 (pre-specified; "
         "amendment 3 was written after the c7r2 scores existed and before any C7 correlation with "
         "a gold). Golds, frozen reference, H-score and LogME from C6 "
         "(benchmark_final/paperB_c6_vision*.tsv, reproduced exactly). Spearman with average "
         "ranks; weighted tau is scipy.stats.weightedtau(score, gold) with its defaults; a rank-1 "
         "tie stops the script. Top-1 and regret are against the best gold in the whole zoo.", "",
         "## Settings and inputs", "",
         "- Sources: " + "; ".join(f"{e} {s}" for e, s in SOURCES.items()) + ".",
         f"- Seeds {', '.join(map(str, SEEDS))}; targets {', '.join(TARGETS)}.",
         "- Not scorable (dropped, never imputed): " + "; ".join(
             f"{z} {e} {len(v)}" + (f" ({', '.join(v)})" if v else "")
             for (z, e), v in dropped.items()) + ".",
         f"- Command: {' '.join(sys.argv)}", "- Input md5s:"]
    L += [f"  - {k}: {v}" for k, v in sorted(inputs.items())]

    L += ["", "## Reading (design rule: gap > 0 on at least 6 of 8 cells, the gap holds; at most "
          "2, no gap; otherwise mixed; mean gold)", "",
          "| estimator | cells with gap > 0 | reading | single-seed counts (seeds 42, 1, 2) |",
          "|---|---|---|---|"]
    for e in ALL:
        r = reading(res, e)
        L.append(f"| {e} | {r['n']} of {r['cells']} | {r['word']} | "
                 f"{', '.join(str(r['seeds'][s]) for s in SEEDS)} |")
    L += ["", "H-score and LogME rows apply the same rule to the C6 values, for comparison."]

    L += ["", "## Outcomes 1 and 2. Against the frozen reference and the gold (mean gold)", "",
          "| zoo | target | estimator | n | rho_frozen | rho_tuned | gap (single-seed range) | "
          "tau_w | pick | top-1 | regret |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for z in c6.ZOOS:
        for t in TARGETS:
            for e in ALL:
                r = res[(z, t, "mean", e)]
                ss = [res[(z, t, s, e)]["gap"] for s in SEEDS]
                L.append(f"| {z} | {t} | {e} | {r['n']} | {c6.q(r['rho_frozen'], 4, True)} | "
                         f"{c6.q(r['rho_tuned'], 4, True)} | {c6.q(r['gap'], 4, True)} "
                         f"({c6.q(min(ss), 4, True)} to {c6.q(max(ss), 4, True)}) | "
                         f"{c6.q(r['tau_w'], 4, True)} | {r['pick']} | "
                         f"{'yes' if r['top1'] else 'no'} | {c6.q(r['regret'], 2)} |")
    L += ["", "Frozen reference against the gold (C6 Outcome 1, oracle rho on the mean gold): " +
          "; ".join(f"{z} {t} {c6.q(res6[(z, t, 'mean')]['rho_ref'], 4)}"
                    for z in c6.ZOOS for t in TARGETS) + "."]

    L += ["", "## Outcome 3. C6 hypothesis comparisons on the gap, per added estimator", "",
          "A comparison holds if the larger gap is where predicted on the mean gold and in at least "
          "2 of 3 single-seed golds (C6 rule); opposite, the reverse. Counts, not a significance "
          "claim.", "", "| estimator | H1 holds | H1 opposite | H2 standard holds | "
          "H2 standard opposite | H2 hetero holds | H2 hetero opposite |",
          "|---|---|---|---|---|---|---|"]
    for e in NEW:
        cmp = comparisons(res, e)
        L.append(f"| {e} | " + " | ".join(
            f"{sum(r[k] for r in cmp[h])}/4" for h in ("H1", "H2 standard", "H2 hetero")
            for k in ("holds", "opposite")) + " |")

    L += ["", "## Outcome 4. Weighted tau against the LogME Table 5 golds (standard zoo; "
          "descriptive, not a gate)", "",
          "Our scores against the published fine-tuned accuracies over the models those golds "
          "cover, next to the published weighted tau. Their zoos and fine-tuning differ from ours. "
          "PED values here are not the authors' rescaling.", "",
          "| target | estimator | models | ours | published |", "|---|---|---|---|---|"]
    L += [f"| {r['target']} | {r['estimator']} | {r['n']} of {r['of']} | "
          f"{c6.q(r['ours'], 4, True)} | {'; '.join(r['theirs']) or 'none'} |" for r in pubrows]

    L += ["", "## Outcome 5. Seconds per score (CPU, scoring only)", "",
          "| zoo | estimator | scores | median seconds |", "|---|---|---|---|"]
    L += [f"| {z} | {e} | {len(v)} | {c6.q(statistics.median(v), 1)} |"
          for (z, e), v in sorted(seconds.items())]

    L += ["", "## LEAD diagnostics (from the pinned LEAD logs)", "",
          "c_k near 1 leaves the SVM cross-entropy alone; near 0 pulls every sample to its label, "
          "so the score is near 0 whatever the SVM fit.", "",
          "| zoo | target | lowest c_k median (model) | median of c_k medians | highest |",
          "|---|---|---|---|---|", *lead_notes(logs), ""]
    warned = [f"{z} {t} {m} ({v['warnings']})" for z, d in logs.items()
              for (t, m), v in d.items() if v["warnings"]]
    L.append(f"liblinear ConvergenceWarnings (LinearSVC default iteration limit, as amendment 3 "
             f"fixes it): {sum(v['warnings'] for d in logs.values() for v in d.values())}, in "
             f"{'; '.join(warned) or 'none'}.")
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True, help="folder with the 8 c6_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--c6-table", required=True, help="benchmark_final/paperB_c6_vision.tsv")
    ap.add_argument("--gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
    ap.add_argument("--scores", required=True, help="folder with the 10 C7 score files")
    ap.add_argument("--lead-logs", required=True, help="folder with the two LEAD job logs")
    ap.add_argument("--out", required=True, help="output prefix; existing outputs are refused")
    ap.add_argument("--repo", default=str(REPO), help="tests only: where the configs are read")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out, pin, repo = Path(a.out), not a.no_pin, Path(a.repo)
    paths = [out.with_name(out.name + s) for s in ("_report.md", ".tsv")]
    if any(p.exists() for p in paths):
        sys.exit(f"ABORT: an output of {out} exists; use a new --out")
    if pin:
        check_code(repo)
    frozen = c6.load_frozen(Path(a.frozen), pin)
    gold = load_gold(Path(a.gold), pin)
    res6 = reproduce_c6(frozen, gold, Path(a.c6_table), pin)
    scores, dropped, seconds = load_scores(Path(a.scores), pin)
    res = all_outcomes(frozen, gold, scores, res6)
    acc = c6.load_published(repo / PUBLISHED_ACC, pin)
    pubrows = published(frozen, scores, acc, load_tauw(repo / PUBLISHED_TAUW))
    logs = {z: lead_log(pinned(Path(a.lead_logs) / n, h, pin), z, scores)
            for z, (n, h) in LEAD_LOGS.items()}
    inputs = {**{rel: md5(REPO / rel) for rel in CODE}, PUBLISHED_ACC: md5(repo / PUBLISHED_ACC),
              PUBLISHED_TAUW: md5(repo / PUBLISHED_TAUW),
              **{f"c6_frozen_{z}_{t}.tsv": md5(Path(a.frozen) / f"c6_frozen_{z}_{t}.tsv")
                 for z in c6.ZOOS for t in TARGETS},
              "c6 table": md5(a.c6_table), "c6 gold": md5(a.gold),
              **{n: md5(Path(a.scores) / n) for n in SCORE_FILES.values()},
              **{n: md5(Path(a.lead_logs) / n) for n, _ in LEAD_LOGS.values()}}
    out.parent.mkdir(parents=True, exist_ok=True)
    paths[0].write_text("\n".join(report(res, res6, dropped, seconds, pubrows, logs, inputs)) + "\n")
    rows = [{"zoo": z, "target": t, "gold": g, "estimator": e, **r}
            for (z, t, g, e), r in res.items()]
    with paths[1].open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for p in paths:
        print(f"wrote {p} {md5(p)}")
    for e in ALL:
        r = reading(res, e)
        print(f"{e}: {r['word']} ({r['n']}/{r['cells']} cells gap > 0; seeds "
              f"{', '.join(str(r['seeds'][s]) for s in SEEDS)})")


if __name__ == "__main__":
    main()
