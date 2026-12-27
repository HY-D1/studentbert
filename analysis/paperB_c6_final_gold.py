from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from unittest.mock import patch

from analysis import paperB_c6_posthoc as ph
from analysis import paperB_c6_vision as cv
from analysis import paperB_c7_estimators as c7
from analysis import paperB_e1_partb as e1
from analysis import paperB_stats_new as ps
from analysis.evaluate_estimators import spearman
from scripts import c6x_adapt as ad

DESIGN = "docs/paperB_vision_extension_design.md"
CODE = {**ad.CODE, **cv.CODE, **c7.CODE, **e1.CODE, **ps.DESIGN,
        "analysis/paperB_c6_posthoc.py": "d258ffae6ac0d66e91ee71e32465dc2e",
        "analysis/paperB_e1_partb.py": "788c03100557dc9ec884af8eda51eccf",
        "analysis/paperB_stats_new.py": "996127d97961d2065f16060c79bf3772",
        "scripts/c6x_adapt.py": "e84eb59d3cf870967cfec7203cdb0837",
        "scripts/c6x_parc_scaled.py": "8dba45690757d71c844de19cb00d9e06"}
TABLES = {"14.15": "132385ca3301550900b08613eb0556b6", "14.19": "853d78a0dc72772e29caabca00316e58",
          "14.20": "2ebb7bacdd07229c636c7a7109f07b9c"}
KEYS = {"14.14": ("zoo", "target", "gold"), "14.15": ("zoo", "target", "gold", "estimator"),
        "14.19": ("outcome", "target", "variant", "paper"),
        "14.20": ("task", "result", "unit", "estimator", "quantity")}
SCALED, TOL = "parc_scaled", 1e-9


def flat(section: str, rows: list[dict]) -> dict[tuple, str]:
    out = {}
    for r in rows:
        for k, v in r.items():
            if k not in KEYS[section]:
                key = (section, " ".join(str(r[x]) for x in KEYS[section] if str(r[x])), k)
                if key in out:
                    sys.exit(f"ABORT: {key} is repeated")
                out[key] = str(v)
    return out


def same(a: str, b: str) -> bool:
    try:
        x, y = float(a), float(b)
    except ValueError:
        return a == b
    return abs(x - y) <= TOL or (math.isnan(x) and math.isnan(y))


def reproduced(got: dict, want: dict, section: str) -> int:
    bad = [k for k in got.keys() | want.keys() if k not in got or k not in want or not same(got[k], want[k])]
    if bad:
        k = min(bad)
        sys.exit(f"ABORT: {len(bad)} values of {section} are not reproduced, first {k}: {got.get(k)}, "
                 f"recorded {want.get(k)}")
    return len(got)


def final_gold(p: Path, recorded: dict, rates: dict) -> dict:
    ad.read_final(p)
    out = {}
    for r in c7.tsv(p):
        k = (r["zoo"], r["target"], r["model"])
        if k in recorded:
            seeds = {s: float(r[f"gold_seed{s}"]) for s in cv.SEEDS}
            g = {"mean": float(r["gold_mean"]), **seeds}
            if abs(g["mean"] - sum(seeds.values()) / len(seeds)) > TOL:
                sys.exit(f"ABORT: {p} {k} gold_mean is not the mean of its seeds")
            if float(r["lr"]) == rates[k] and any(abs(g[x] - recorded[k][x]) > TOL for x in g):
                sys.exit(f"ABORT: {p} {k} differs from the recorded gold at an unchanged rate")
            out[k] = {**g, "lr": float(r["lr"]), "edge": r["edge"] == "1"}
    return out


def scaled_scores(p: Path, recorded: Path, scores: dict) -> dict:
    old = {(r["target"], r["model"], r["variant"]): r for f in sorted(recorded.glob("e1_*.tsv")) for r in c7.tsv(f)}
    rows = {(r["target"], r["model"], r["variant"]): r for r in c7.tsv(p)}
    want = {(t, m, v) for t in e1.TARGETS for m in cv.STANDARD for v in ("parc_ours", SCALED)}
    if set(rows) != want or any(r["status"] != "ok" for r in rows.values()):
        sys.exit(f"ABORT: {p} is not one finished parc_ours and {SCALED} row per model and target")
    for (t, m, v), r in rows.items():
        o = old[(t, m, "parc_ours")]
        if r["features_md5"] != o["features_md5"]:
            sys.exit(f"ABORT: {p} {t} {m} features differ from those of 14.19")
        if v == "parc_ours" and not same(r["score"], o["score"]):
            sys.exit(f"ABORT: {p} {t} {m} parc_ours is {r['score']}, 14.19 has {o['score']}")
    return {**scores, **{(t, SCALED): {m: float(rows[(t, m, SCALED)]["score"]) for m in cv.STANDARD}
                         for t in e1.TARGETS}}


def c6_part(res: dict, gold: dict) -> tuple[list[dict], list[dict], list[dict]]:
    table = [{"zoo": z, "target": t, "gold": str(g), **{k: str(v) for k, v in r.items()}}
             for (z, t, g), r in res.items()]
    rows, cells = ps.c6_d1(table, [{"zoo": z, "target": t, "model": m, "gold_mean": repr(g["mean"]), **{
        f"gold_seed{s}": repr(g[s]) for s in cv.SEEDS}} for (z, t, m), g in gold.items()])
    by_zoo = {("C6", z): {t: c for (zz, t), c in cells.items() if zz == z} for z in cv.ZOOS}
    return rows, ps.d1_summary(rows, by_zoo), ps.c6_d2(table)


def everything(gold: dict, frozen: dict, scores7: dict, scores19: dict, acc: list[dict], pub19: list[dict]
               ) -> dict:
    res6 = {(z, t, g): cv.outcomes(frozen[(z, t)], c7.gold_of(gold, z, t, g), f"{z} {t} gold {g}")
            for z in cv.ZOOS for t in cv.TARGETS for g in cv.GOLDS}
    res7 = c7.all_outcomes(frozen, gold, scores7, res6)
    res19 = e1.outcomes(scores19, gold, acc, pub19)
    d1, summary, d2 = c6_part(res6, gold)
    return {"6": res6, "7": res7, "19": res19, "d1": d1, "summary": summary, "d2": d2, "flat": {
        "14.14": flat("14.14", [{"zoo": z, "target": t, "gold": g, **r} for (z, t, g), r in res6.items()]),
        "14.15": flat("14.15", [{"zoo": z, "target": t, "gold": g, "estimator": e, **r}
                                for (z, t, g, e), r in res7.items()]),
        "14.19": flat("14.19", e1.table_rows(res19, pub19)),
        "14.20": flat("14.20", ps.tsv_rows(summary, d2))}}


def cut(text: list[str], start: str, stop: str = "\0") -> list[str]:
    lines = "\n".join(text).splitlines()
    a = next(i for i, x in enumerate(lines) if x.startswith(start))
    b = next((i for i, x in enumerate(lines[a:], a) if x.startswith(stop)), len(lines))
    return [f"#{x}" if x.startswith("#") else x for x in lines[a:b]]


def posthoc(frozen: dict, gold: dict) -> list[str]:
    refs = {(z, t, m): frozen[(z, t)][m]["ref"] for z, t, m in gold}
    ties = {k: {**g, "mean": 2 * refs[k] - g["mean"]} for k, g in gold.items() if 0 < refs[k] - g["mean"] <= TOL}
    plain, exact = ph.report(frozen, gold, {}), ph.report(frozen, {**gold, **ties}, {})
    return [*cut(plain, "## 1.", "## 3."), *cut(exact, "## 3.", "## 4."), *cut(plain, "## 4.")]


def verdict(res6: dict, name: str) -> str:
    word, ns, ng, no = cv.reading(cv.comparisons(res6)[name])
    return f"{word} (shift {ns}/4, gap {ng}/8, opposite shift {no}/4)"


def report_19(old: dict, new: dict, scores: dict, pub: list[dict]) -> list[str]:
    q = cv.q
    L = ["The published golds and scores do not change, so outcomes 1 and 3 and the reading of 14.19 stay. "
         f"{SCALED} is PARC with standardized PCA components (15.18).", "",
         "### Outcome 2: weighted tau against the C6 gold", "",
         "| target | variant | n | recorded gold | final gold |", "|---|---|---|---|---|"]
    L += [f"| {t} | {v} | {n} | {q(old['19']['o2'][(t, v)][1], 4, True)} | {q(x, 4, True)} |"
          for (t, v), (n, x) in sorted(new["19"]["o2"].items())]
    L += ["", f"### {SCALED} beside the recorded PARC, by the rules of outcomes 1 and 3", "",
          "| target | variant | tau_w against the LogME Table 5 golds | published (difference) | Spearman with "
          "parc_ours | Spearman with parc_repo |", "|---|---|---|---|---|---|"]
    for t in e1.TARGETS:
        for v in ("parc_ours", SCALED, "parc_repo"):
            if (t, v) not in scores:
                L.append(f"| {t} | {v} | not scorable | | | |")
                continue
            x = new["19"]["o1"][(t, v)][1]
            refs = "; ".join(f"{r['paper']} {r['tau_w']} ({q(x - float(r['tau_w']), 4, True)})" for r in pub
                             if (r["estimator"], r["target"]) == ("parc", t))
            with_ = [q(spearman(scores[(t, v)], scores[(t, o)]), 4, True) if (t, o) in scores else ""
                     for o in ("parc_ours", "parc_repo")]
            L.append(f"| {t} | {v} | {q(x, 4, True)} | {refs} | {' | '.join(with_)} |")
    L.append("")
    for (v, p), d in sorted(new["19"]["verdict"].items()):
        if v == SCALED:
            L.append(f"- {v} against {p}: {'within' if d['within'] else 'not within'} {e1.MARGIN} on both targets.")
    return L


def report(old: dict, new: dict, gold: dict, frozen: dict, taus: tuple, scores: dict, pub: list[dict],
           extra: tuple) -> list[str]:
    q = cv.q
    L = ["## 14.14 on the final gold", "", "| comparison | recorded gold | final gold |", "|---|---|---|"]
    L += [f"| {n} | {verdict(old['6'], n)} | {verdict(new['6'], n)} |" for n in cv.comparisons(new["6"])]
    L += ["", *cut(cv.report({}, frozen, gold, new["6"], cv.comparisons(new["6"]), taus[1], {}), "## Outcome 1."),
          "", "Outcome 5 on the recorded gold: " + "; ".join(
              f"{r['target']} {q(r['tau_b'], 4, True)}" for r in taus[0]) + ".",
          "", "### Post-hoc diagnostics of 14.14 (not pre-specified there)", "",
          *(f"#{x}" if x.startswith("#") else x for x in posthoc(frozen, gold))]
    L += ["", "## 14.15 on the final gold", "",
          "Published weighted tau, seconds and the LEAD diagnostics do not use the gold and stay.", "",
          "| estimator | recorded gold: cells with gap > 0 | final gold: cells with gap > 0 |", "|---|---|---|"]
    for e in c7.ALL:
        a, b = (c7.reading(x["7"], e) for x in (old, new))
        L.append(f"| {e} | {a['n']} of {a['cells']}, {a['word']} | {b['n']} of {b['cells']}, {b['word']} |")
    L += ["", *cut(c7.report(new["7"], new["6"], *extra, [], {}, {}), "## Reading", "## Outcome 4.")]
    L += ["", "## 14.19 on the final gold", "", *report_19(old, new, scores, pub)]
    stats = ps.report(new["d1"], new["summary"], new["d2"], []).splitlines()
    L += ["", "## 14.20 on the final gold (the C6 part; knowledge tracing does not change)", "",
          *cut(stats, "## D1.", "### D3 context"), *cut(stats, "## D2 on C6"), "",
          "### Recorded and final values", "",
          "| task | zoo | estimator | quantity | recorded gold | final gold |", "|---|---|---|---|---|---|"]
    for k, v in new["flat"]["14.20"].items():
        if k[2] == "value":
            task, _, zoo, e, name = k[1].split(" ")
            counts = name in ("failures", "below1", "below2")
            places = 2 if "regret" in name else 4
            a, b = (x if counts else q(float(x), places, name.startswith(("rho", "gap")))
                    for x in (old["flat"]["14.20"][k], v))
            L.append(f"| {task} | {zoo} | {e} | {name} | {a} | {b} |")
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-gold", required=True, help="the paperB_vision_extension.py gold table")
    ap.add_argument("--gold", required=True, help="benchmark_final/paperB_c6_vision_gold.tsv")
    ap.add_argument("--c6-table", required=True, help="benchmark_final/paperB_c6_vision.tsv")
    ap.add_argument("--frozen", required=True, help="folder with the 8 c6_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--c7-scores", required=True, help="folder with the 10 C7 score files")
    ap.add_argument("--c7-table", required=True, help="benchmark_final/paperB_c7_estimators.tsv")
    ap.add_argument("--e1-scores", required=True, help="benchmark_final/e1_partb")
    ap.add_argument("--e1-table", required=True, help="benchmark_final/paperB_e1_partb_report.tsv")
    ap.add_argument("--parc-scaled", required=True, help="the c6x_parc_scaled.py table")
    ap.add_argument("--stats-table", required=True, help="benchmark_final/paperB_stats_new.tsv")
    ap.add_argument("--out", required=True, help="stem: <stem>.md and <stem>.tsv")
    ap.add_argument("--repo", default=str(cv.REPO), help="tests only: where the configs are read")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    md, tsv, pin, repo = Path(f"{a.out}.md"), Path(f"{a.out}.tsv"), not a.no_pin, Path(a.repo)
    if md.exists() or tsv.exists():
        sys.exit(f"ABORT: {md} or {tsv} exists; choose a new --out")
    if pin:
        for rel, want in {**CODE, **dict((e1.PUBLISHED_ACC, e1.PUBLISHED_TAUW))}.items():
            c7.pinned(cv.REPO / rel, want, True)
    frozen, recorded = cv.load_frozen(Path(a.frozen), pin), c7.load_gold(Path(a.gold), pin)
    rates = {(r["zoo"], r["target"], r["model"]): float(r["lr"]) for r in c7.tsv(Path(a.gold))}
    gold = final_gold(Path(a.final_gold), recorded, rates)
    c7.reproduce_c6(frozen, recorded, Path(a.c6_table), pin)
    scores7, dropped, seconds = c7.load_scores(Path(a.c7_scores), pin)
    acc, pub19 = c7.tsv(repo / e1.PUBLISHED_ACC[0]), c7.tsv(repo / e1.PUBLISHED_TAUW[0])
    scores19 = e1.load_scores(Path(a.e1_scores))[0]
    tables = {"14.14": c7.tsv(Path(a.c6_table))} | {s: c7.tsv(c7.pinned(Path(p), TABLES[s], pin)) for s, p in (
        ("14.15", a.c7_table), ("14.19", a.e1_table), ("14.20", a.stats_table))}
    tables["14.20"] = [r for r in tables["14.20"] if r["result"] == "C6"]
    plain = everything(recorded, frozen, scores7, scores19, acc, pub19)
    counts = {s: reproduced(plain["flat"][s], flat(s, rows), s) for s, rows in tables.items()}
    scores = scaled_scores(Path(a.parc_scaled), Path(a.e1_scores), scores19)
    with patch.object(e1, "VARIANTS", (*e1.VARIANTS, SCALED)):
        old, new = (everything(g, frozen, scores7, scores, acc, pub19) for g in (recorded, gold))
    published = cv.load_published(repo / c7.PUBLISHED_ACC, pin)
    taus = tuple(cv.published_tau(published, g) for g in (recorded, gold))
    moved = [f"{z} {t} {m} {rates[(z, t, m)]:g} to {g['lr']:g}" for (z, t, m), g in gold.items()
             if g["lr"] != rates[(z, t, m)]]
    inputs = [a.final_gold, a.gold, a.c6_table, a.c7_table, a.e1_table, a.stats_table, a.parc_scaled]
    L = ["# Paper B experiment 3c: the analyses that use the C6 gold, on the final gold", "",
         f"Design {DESIGN} {CODE[DESIGN]}. Script md5 {cv.md5(__file__)}. Evidence class: pre-specified "
         "rerun with the recorded definitions; each analysis keeps the evidence class of its section. "
         "14.18 on the final gold is in the report of paperB_vision_adapt.py.", "",
         f"Inputs: {', '.join(f'{Path(p).name} {cv.md5(p)}' for p in inputs)}.", "",
         "Reproduced first from the recorded gold: " + ", ".join(f"{s} {n} values" for s, n in counts.items())
         + ".", "", f"Cases with another rate than in the recorded gold: {len(moved)} of {len(gold)}"
         + (f" ({'; '.join(moved)})" if moved else "") + ".", "",
         *report(old, new, gold, frozen, taus, scores, pub19, (dropped, seconds))]
    with tsv.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["section", "row", "quantity", "recorded_gold", "final_gold"])
        w.writerows([*k, old["flat"][s][k], v] for s, d in new["flat"].items() for k, v in d.items())
    L += ["", f"Every value, recorded and final: {tsv.name} {cv.md5(tsv)}."]
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L) + f"\nwrote {md} md5 {cv.md5(md)}")


if __name__ == "__main__":
    main()
