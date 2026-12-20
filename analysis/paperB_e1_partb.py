from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

from analysis import paperB_c7_estimators as c7
from analysis.evaluate_estimators import spearman
from analysis.paperB_c6_vision import q
from scripts.c6_extract import STANDARD, md5
from scripts.e1_score import TARGETS, VARIANTS

REPO = Path(__file__).resolve().parents[1]
CODE = {"docs/paperB_e1_nleep_parc_check_design.md": "ecfa8b8a21127b9c2bb1f6fcb828e081",
        "docs/paperB_e1_amendment1_partB.md": "45f7a3bcffd33efc822863d0d3a2d82c",
        "docs/paperB_e1_amendment2_parc_source.md": "8839179576cf3b1cc552d1ad614ed102",
        "scripts/e1_score.py": "1db52561687780762dbf133c0fd6a3ec",
        "analysis/paperB_c7_estimators.py": "929c4aebe7ba7121c994350821a6ae82",
        "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22"}
PUBLISHED_ACC = ("configs/c6/logme2021_table5.tsv", "9ed0efc5cc9c381bb906638eb4d26618")
PUBLISHED_TAUW = ("configs/e1/e1_published_tauw.tsv", "fd92e491e0f143fdfa7877dd000ae83f")
MARGIN = 0.1
PAIRS = (("nleep_ours_pub", "nleep_repo"), ("parc_ours", "parc_repo"))
COLS = ("outcome", "target", "variant", "n", "value", "reference", "paper")


def family(v: str) -> str:
    return v.split("_")[0]


def check_code(repo: Path) -> None:
    for rel, want in CODE.items():
        c7.pinned(repo / rel, want, True)
    for rel, want in (PUBLISHED_ACC, PUBLISHED_TAUW):
        c7.pinned(repo / rel, want, True)


def load_scores(folder: Path) -> tuple[dict, dict, dict]:
    files = sorted(folder.glob("e1_*.tsv"))
    if not files:
        sys.exit(f"ABORT: no e1_*.tsv in {folder}")
    rows, feats, seen = {}, {}, {}
    for p in files:
        for r in c7.tsv(p):
            key = (r["target"], r["model"], r["variant"])
            if key in seen:
                sys.exit(f"ABORT: {key} in both {seen[key]} and {p.name}")
            seen[key] = p.name
            if feats.setdefault(key[:2], r["features_md5"]) != r["features_md5"]:
                sys.exit(f"ABORT: {p.name} {key} features md5 differs from another variant's")
            if r["status"] == "ok" and not math.isfinite(float(r["score"])):
                sys.exit(f"ABORT: {p.name} {key} status ok but score {r['score']!r}")
            rows[key] = r
    want = {(t, m, v) for t in TARGETS for m in STANDARD for v in VARIANTS}
    if set(rows) != want:
        sys.exit(f"ABORT: {len(rows)} score rows, expected the full grid of {len(want)}; "
                 f"missing {sorted(want - set(rows))[:3]}, extra {sorted(set(rows) - want)[:3]}")
    scores, dropped = {}, {}
    for t in TARGETS:
        for v in VARIANTS:
            bad = [f"{m} ({rows[(t, m, v)]['status']})" for m in STANDARD
                   if rows[(t, m, v)]["status"] != "ok"]
            if bad:
                dropped[(t, v)] = bad
            else:
                scores[(t, v)] = {m: float(rows[(t, m, v)]["score"]) for m in STANDARD}
    return scores, dropped, {p.name: md5(p) for p in files}


def outcomes(scores: dict, gold: dict, acc: list[dict], pub: list[dict]) -> dict:
    res = {"o1": {}, "o2": {}, "o3": {}}
    for (t, v), sc in scores.items():
        g = {r["model"]: float(r["acc_pts"]) for r in acc if r["target"] == t}
        res["o1"][(t, v)] = (len(g), c7.tau_w({m: sc[m] for m in g}, g))
        g6 = c7.gold_of(gold, "standard", t, "mean")
        res["o2"][(t, v)] = (len(g6), c7.tau_w(sc, g6))
    for t in TARGETS:
        for a, b in PAIRS:
            if (t, a) in scores and (t, b) in scores:
                res["o3"][(t, a, b)] = spearman(scores[(t, a)], scores[(t, b)])
        if (t, "parc_ours") in scores and (t, "parc_repo") in scores:
            res["o3"][(t, "parc_absdiff")] = max(
                abs(scores[(t, "parc_ours")][m] - scores[(t, "parc_repo")][m] / 100)
                for m in STANDARD)
    res["verdict"] = verdicts(res["o1"], pub)
    return res


def verdicts(o1: dict, pub: list[dict]) -> dict:
    out = {}
    papers = sorted({(r["estimator"], r["paper"]) for r in pub})
    for v in VARIANTS:
        for e, paper in papers:
            if e != family(v):
                continue
            ref = {r["target"]: float(r["tau_w"]) for r in pub
                   if (r["estimator"], r["paper"]) == (e, paper)}
            if set(ref) != set(TARGETS):
                sys.exit(f"ABORT: {paper} {e} lacks a target")
            if any((t, v) not in o1 for t in TARGETS):
                out[(v, paper)] = {"within": None, "diff": {}}
                continue
            diff = {t: o1[(t, v)][1] - ref[t] for t in TARGETS}
            out[(v, paper)] = {"within": all(abs(d) <= MARGIN for d in diff.values()),
                               "diff": diff}
    return out


def pair_reading(vd: dict, ours: str, repo: str, paper: str) -> str:
    a, b = vd[(ours, paper)]["within"], vd[(repo, paper)]["within"]
    if a is None or b is None:
        return f"{ours} or {repo} not scorable on a target; no reading against {paper}"
    if b and not a:
        return (f"{repo} within {MARGIN} of {paper} and {ours} not: our settings or "
                f"implementation differ from that paper's in a way that changes the ranking")
    if not a and not b:
        return (f"neither {ours} nor {repo} within {MARGIN} of {paper}: the difference lies in "
                f"inputs or golds; Part B cannot judge our implementation")
    if a and b:
        return (f"both {ours} and {repo} within {MARGIN} of {paper}: Part B finds no sign of an "
                f"implementation difference")
    return (f"{ours} within {MARGIN} of {paper} and {repo} not: a case the reading rule does not "
            f"cover; reported only")


def table_rows(res: dict, pub: list[dict]) -> list[dict]:
    out = []
    for (t, v), (n, x) in sorted(res["o1"].items()):
        refs = [r for r in pub if (r["estimator"], r["target"]) == (family(v), t)]
        for r in refs or [{"tau_w": "", "paper": ""}]:
            out.append({"outcome": "1", "target": t, "variant": v, "n": n, "value": repr(x),
                        "reference": r["tau_w"], "paper": r["paper"]})
    for (t, v), (n, x) in sorted(res["o2"].items()):
        out.append({"outcome": "2", "target": t, "variant": v, "n": n, "value": repr(x),
                    "reference": "", "paper": ""})
    for key, x in sorted(res["o3"].items()):
        out.append({"outcome": "3", "target": key[0], "variant": " vs ".join(key[1:]),
                    "n": len(STANDARD), "value": repr(x), "reference": "", "paper": ""})
    return out


def report(res: dict, dropped: dict, pub: list[dict], md5s: dict, gold_md5: str) -> str:
    papers = sorted({r["paper"] for r in pub})
    L = ["# E1 Part B: NLEEP and PARC on the C6 standard zoo", "",
         "Pre-specified: docs/paperB_e1_nleep_parc_check_design.md, amendments 1 (Part B) and 2 "
         "(repo PARC from the PED clone), committed before any vision NLEEP or PARC score. "
         "Weighted tau is scipy.stats.weightedtau with defaults (paperB_c7_estimators.tau_w). "
         "Part B alone does not establish that our code computes the published estimator; that "
         "needs Part A, which is not run.", "",
         "## Inputs", ""]
    L += [f"- {name} md5 {h}" for name, h in sorted(md5s.items())]
    L += [f"- C6 gold md5 {gold_md5}", "", "## Not scorable", ""]
    L += ([f"- {t} {v}: {', '.join(b)} (left out of {t})" for (t, v), b in sorted(dropped.items())]
          or ["- none"])
    L += ["", "## Outcome 1: weighted tau vs the LogME Table 5 golds", "",
          "| target | variant | n | tau_w | " + " | ".join(papers) + " |",
          "|---|---|---|---|" + "---|" * len(papers)]
    for (t, v), (n, x) in sorted(res["o1"].items()):
        cells = []
        for p in papers:
            r = [r for r in pub if (r["estimator"], r["target"], r["paper"]) == (family(v), t, p)]
            cells.append(f"{r[0]['tau_w']} (diff {q(x - float(r[0]['tau_w']), 4, True)})"
                         if r else "")
        L.append(f"| {t} | {v} | {n} | {q(x, 4, True)} | " + " | ".join(cells) + " |")
    L += ["", "## Outcome 2: weighted tau vs the C6 gold (mean of seeds 42, 1, 2), descriptive", "",
          "| target | variant | n | tau_w |", "|---|---|---|---|"]
    L += [f"| {t} | {v} | {n} | {q(x, 4, True)} |" for (t, v), (n, x) in sorted(res["o2"].items())]
    L += ["", "## Outcome 3: ours vs the repository code on identical inputs, descriptive", ""]
    for key, x in sorted(res["o3"].items()):
        what = ("largest abs(parc_ours - parc_repo / 100)" if key[1] == "parc_absdiff"
                else f"Spearman {key[1]} vs {key[2]}")
        L.append(f"- {key[0]} {what}: {q(x, 4, key[1] != 'parc_absdiff')}")
    L += ["", f"## Reading (within {MARGIN} on both targets)", ""]
    for (v, p), d in sorted(res["verdict"].items()):
        if d["within"] is None:
            L.append(f"- {v} vs {p}: not scorable on a target")
            continue
        diffs = ", ".join(f"{t} {q(x, 4, True)}" for t, x in sorted(d["diff"].items()))
        word = "within" if d["within"] else "not within"
        L.append(f"- {v} vs {p}: {word} {MARGIN} (diff {diffs})")
    L.append("")
    for ours, repo in PAIRS:
        for p in papers:
            if (ours, p) in res["verdict"]:
                L.append(f"- {pair_reading(res['verdict'], ours, repo, p)}")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="folder with the e1_*.tsv score files")
    ap.add_argument("--gold", default="benchmark_final/paperB_c6_vision_gold.tsv")
    ap.add_argument("--repo", default=str(REPO), help="code root (configs)")
    ap.add_argument("--out", required=True, help="output stem: <out>.md and <out>.tsv")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    md_out, tsv_out = Path(f"{a.out}.md"), Path(f"{a.out}.tsv")
    if md_out.exists() or tsv_out.exists():
        sys.exit(f"ABORT: {md_out} or {tsv_out} exists; choose a new --out")
    repo = Path(a.repo)
    if not a.no_pin:
        check_code(repo)
    gold = c7.load_gold(Path(a.gold), not a.no_pin)
    acc = c7.tsv(repo / PUBLISHED_ACC[0])
    pub = c7.tsv(repo / PUBLISHED_TAUW[0])
    if {r["estimator"] for r in pub} != {"nleep", "parc"}:
        sys.exit("ABORT: the published file must hold nleep and parc rows only")
    scores, dropped, md5s = load_scores(Path(a.scores))
    print(f"settings: targets {list(TARGETS)}, variants {list(VARIANTS)}, {len(STANDARD)} models, "
          f"margin {MARGIN}, LogME golds {len(acc)} rows, published {len(pub)} rows, "
          f"score files {md5s}, gold md5 {md5(a.gold)}", flush=True)
    res = outcomes(scores, gold, acc, pub)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(report(res, dropped, pub, md5s, md5(a.gold)))
    with tsv_out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(table_rows(res, pub))
    print(f"wrote {md_out} md5 {md5(md_out)}")
    print(f"wrote {tsv_out} md5 {md5(tsv_out)}")


if __name__ == "__main__":
    main()
