from __future__ import annotations

import argparse
import json
import os
import statistics as st
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from analysis import paperB_e1_parta as pa
from analysis import paperB_e1_parta2 as pa2
from analysis.evaluate_estimators import spearman
from analysis.intervals import cluster_ci
from analysis.parc_report import OLD_MD5, SKIP, tsv
from src.rounding import round_half_up

CODE = {"docs/paperB_b8_parc_standardized_design.md": "35e1f427db9cc4f3d797e42a7ac266d9",
        "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
        "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314",
        "analysis/lodo_regime.py": "0ad19e0fe300e5abf29e205df9d529bf",
        "analysis/task4_evaluate.py": "bcb74e0ded1b80212dba8e2a3b9d71b5",
        "configs/task4/bassignana2022_table2.tsv": "62dee49cdd471e280430885e28d6dd9d",
        "analysis/intervals.py": "967f98569941d0c66223244dd6698543",
        "analysis/parc_report.py": "2aeaf5ec71a244dccb7418d04cd0e331",
        "analysis/paperB_e1_parta.py": "5528b5cd4dcb5e18b152db15b61e9f8b",
        "analysis/paperB_e1_parta2.py": "5417d9ad609d2d079e7bb09506c0e0a1",
        "src/rounding.py": "e1e87995288c37c6fe896e7fc2b28085",
        "src/estimators/nleep.py": "dd97910f0fc28f03ac70eacbfc339c99",
        "src/estimators/parc.py": "7a0cc68bd4b9392c70070b31190badc5",
        "src/estimators/parc_scaled.py": "bc44ab07fab6d4ea9589f5e8e31db218"}
PARC_MD5 = pa2.PARC_MD5
EXECUTIONS_MD5 = pa2.EXECUTIONS_MD5
NLP_SCORES_MD5 = pa.NLP_SCORES_MD5
OLD_SUMMARY_MD5 = OLD_MD5
PARC_SUMMARY_MD5 = "d2a05f591c19c208778469ba542179ff"
NLP_SUMMARY_MD5 = "9f83da2b69115ea0d0d6d6d406ba102b"
KT_OLD, KT_NEW = "parc_kt_causal", "parc_scaled_kt_causal"
NLP_OLD, NLP_NEW = "parc", "parc_scaled"
BOOTS, BOOT_SEED = 20000, 0
N_KT, N_NLP = 21, 30
JUNYI_CELL = ("junyi", "n3000", "src:assist2017")
BUILDER_151 = {"pretrained": 6, "practical": 4}
ROWS_1221 = {
    "pretrained": "| pretrained | 21 | -0.2347 | -0.1973 | 0.3801 | 1/21 | 1/21 | 0.0067 | 0.0103 | "
                  "5 | 0.3651 |",
    "practical": "| practical | 21 | -0.2596 | -0.2075 | 0.3520 | 1/21 | 1/21 | 0.0092 | 0.0369 | "
                 "3 | 0.3878 |",
    "frozen": "| frozen | 30 | +0.2821 | +0.1968 | 0.6360 | 10/30 | 14/30 | 1.65 | 5.00 | 0.6317 |",
    "tuned": "| tuned | 30 | -0.0131 | -0.0063 | 0.5107 | 8/30 | 10/30 | 3.87 | 10.00 | 0.6317 |"}
PICKS_1221 = ("Own-encoder picks: 2/21. PARC's top pretrained candidate per target at seeds 42, 1 "
              "and 2: algebra2005 ednet, bridge2006, assist2017; algebra2006 algebra2005, ednet, "
              "ednet; assist2009 ednet, assist2017, assist2017; assist2017 own, own, ednet; "
              "bridge2006 ednet, algebra2005, ednet; ednet bridge2006, bridge2006, algebra2005; "
              "junyi algebra2005, algebra2005, assist2017.")
O1_READ = {"above": "wholly above zero: on this benchmark the standardization raises PARC's "
                    "agreement with the fine-tuned gold",
           "below": "wholly below zero: on this benchmark the standardization lowers PARC's "
                    "agreement with the fine-tuned gold",
           "spans": "spans zero: inconclusive, no difference is claimed"}
O2_READ = {"below": "wholly below zero: the negative ranking of 12.21 does not come from the "
                    "omitted standardization",
           "spans": "spans zero: inconclusive",
           "above": "wholly above zero: reported as found"}


def sg(x) -> str:
    d = round_half_up(x)
    return f"{abs(d) if d == 0 else d:+}"


def u(x, places: int = 4) -> str:
    return str(round_half_up(x, places))


def dmean(xs: list[Decimal]) -> Decimal:
    return sum(xs, Decimal(0)) / Decimal(len(xs))


def side(lo: float, hi: float) -> str:
    return "above" if lo > 0 else "below" if hi < 0 else "spans"


def kt_row(r: dict) -> str:
    n = r["rankings"]
    return (f"| {r['view']} | {n} | {sg(r['rho'])} | {sg(r['tau'])} | "
            f"{u(r['pair_acc_decisive'])} | {r['top1']}/{n} | {r['equivalent']}/{n} | "
            f"{u(r['mean_regret'])} | {u(r['max_regret'])} | {r['negative_choices']} | "
            f"{u(r['seed_stability_tau'])} |")


def nlp_row(r: dict) -> str:
    n = r["rankings"]
    return (f"| {r['regime']} | {n} | {sg(r['rho'])} | {sg(r['tau'])} | {u(r['pair_acc'])} | "
            f"{r['top1']}/{n} | {r['tied_with_best']}/{n} | {u(r['mean_regret'], 2)} | "
            f"{u(r['max_regret'], 2)} | {u(r['seed_stability'])} |")


def one_target(p: str) -> tuple[str, list[dict]]:
    recs = [json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip()]
    ts = {r.get("target") for r in recs}
    if len(ts) != 1:
        sys.exit(f"ABORT: {p} holds targets {sorted(map(str, ts))}, expected one")
    return ts.pop(), recs


def load_kt(paths: list[str], est: str, md5s: dict | None) -> dict:
    out, seen = {}, set()
    for p in paths:
        t, recs = one_target(p)
        if t in seen:
            sys.exit(f"ABORT: two {est} files for {t}")
        seen.add(t)
        if md5s is not None:
            pa.pinned(Path(p), md5s[t], True)
        for r in recs:
            if r["estimator"] != est or r["score_direction"] != "higher_is_better":
                sys.exit(f"ABORT: {p} holds {r['estimator']} {r['score_direction']}")
            cell = out.setdefault((t, r["seed"]), {})
            if r["candidate"] in cell:
                sys.exit(f"ABORT: {p} scores {r['candidate']} twice at seed {r['seed']}")
            cell[r["candidate"]] = r["score"]
    if (seen != set(pa2.TARGETS) or {s for _, s in out} != set(pa2.SEEDS) or len(out) != N_KT
            or any(len(c) != 8 or "scratch" not in c for c in out.values())):
        sys.exit(f"ABORT: {est} files do not hold 8 candidates at 3 seeds on the 7 targets")
    return out


def load_nlp(path: str, est: str) -> dict:
    out = {}
    for ln in Path(path).read_text().splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r["estimator"] != est or r["score_direction"] != "higher_is_better":
            sys.exit(f"ABORT: {path} holds {r['estimator']} {r['score_direction']}")
        cell = out.setdefault((r["task"], r["pooling"], r["seed"]), {})
        if r["model"] in cell:
            sys.exit(f"ABORT: {path} scores {r['model']} twice in {r['task']} {r['pooling']}")
        cell[r["model"]] = r["score"]
    if len(out) != N_NLP or any(len(c) != 7 for c in out.values()):
        sys.exit(f"ABORT: {path} does not hold 7 models in 30 rankings")
    return out


def same_cases(old: dict, new: dict, what: str) -> None:
    if set(old) != set(new) or any(set(old[k]) != set(new[k]) for k in old):
        sys.exit(f"ABORT: the {what} parc and parc_scaled files score different cases")


def run(cmd: list[str], repo: Path) -> None:
    done = subprocess.run(cmd, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)},
                          capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"ABORT: {Path(cmd[1]).name} failed: {done.stderr[-2000:]}")


def evaluate_kt(a, prefix: str) -> None:
    repo = Path(a.code_root).resolve()
    run([sys.executable, str(repo / "analysis/evaluate_estimators.py"), "--executions",
         str(Path(a.executions).resolve()), "--scores",
         *[str(Path(p).resolve()) for p in [*a.kt_parc, *a.kt_scaled]],
         "--out-prefix", str(Path(prefix).resolve()), "--processed-root",
         str(Path(a.processed_root).resolve())], repo)


def evaluate_nlp(a, scores: str, prefix: str) -> None:
    repo = Path(a.code_root).resolve()
    run([sys.executable, str(repo / "analysis/task4_evaluate.py"), "--scores",
         str(Path(scores).resolve()), "--out", str(Path(prefix).resolve())], repo)


def kt_gate(summary: list[dict], parc: list[dict], old: list[dict]) -> tuple[dict, int]:
    def key(r):
        return r["estimator"], r["track"], r["view"]

    def strip(r):
        return {c: v for c, v in r.items() if c not in SKIP}
    new = {key(r): r for r in summary}
    ref = {key(r): r for r in parc}
    prev = {key(r): r for r in old}
    mine = {k for k in new if k[0] == KT_NEW}
    if mine != {(KT_NEW, "B", "pretrained"), (KT_NEW, "B", "practical")} or len(new) != len(summary):
        sys.exit(f"ABORT: the KT evaluation has parc_scaled rows {sorted(mine)}")
    recorded = {k for k in ref if k[0] == KT_OLD}
    if recorded != {k for k in new if k[0] == KT_OLD} or len(recorded) != 2:
        sys.exit("ABORT: the KT evaluation and parc_estimators_summary.tsv hold other PARC rows")
    bad = [k for k in recorded if strip(new[k]) != strip(ref[k])]
    if bad:
        sys.exit(f"ABORT: PARC rows differ from parc_estimators_summary.tsv (12.21): {bad}")
    others = {k for k in new if k[0] not in (KT_OLD, KT_NEW)}
    if (others != set(ref) - recorded or not others <= set(prev)
            or any(strip(new[k]) != strip(prev[k]) for k in others)):
        sys.exit("ABORT: the other rows of the KT evaluation differ from the 12.7 summary")
    return {(k[0], k[2]): new[k] for k in recorded | mine}, len(others)


def nlp_gate(old_summary: list[dict], pinned_rows: list[dict], new_summary: list[dict]) -> dict:
    if old_summary != pinned_rows:
        sys.exit("ABORT: the NLP evaluator on the recorded file does not reproduce "
                 "task4_parc_summary.tsv (12.21)")
    out = {(r["estimator"], r["regime"]): r for r in old_summary + new_summary}
    want = {(e, g) for e in (NLP_OLD, NLP_NEW) for g in ("frozen", "tuned")}
    if set(out) != want or len(out) != len(old_summary) + len(new_summary):
        sys.exit(f"ABORT: the NLP summaries hold {sorted(out)}, expected {sorted(want)}")
    return out


def per_ranking(cells: list[dict], est: str, col: str, val: str, key: tuple, n: int) -> dict:
    out = {}
    for c in cells:
        if c["estimator"] != est or c[col] != val or c.get("track", "B") != "B":
            continue
        k = tuple(c[x] for x in key)
        if k in out:
            sys.exit(f"ABORT: {est} {val} ranking {k} appears twice")
        rho = Decimal(c["rho"]) if c["rho"] else Decimal("NaN")
        if rho.is_nan():
            sys.exit(f"ABORT: {est} {val} ranking {k} has no rho")
        out[k] = rho
    if len(out) != n:
        sys.exit(f"ABORT: {est} {val} has {len(out)} rankings, expected {n}")
    return out


def mean_gate(rhos: dict, row: dict, what: str) -> None:
    if round_half_up(dmean(list(rhos.values()))) != round_half_up(row["rho"]):
        sys.exit(f"ABORT: {what} mean rho from the cells differs from its summary row")


def stats(recs: list[dict], key: str) -> dict:
    fl = [{"group": r["group"], "x": float(r[key])} for r in recs]
    lo, hi, _ = cluster_ci(fl, "x", lambda s, k: st.mean(r[k] for r in s), BOOTS, BOOT_SEED)
    groups = sorted({r["group"] for r in recs})
    loo = [dmean([r[key] for r in recs if r["group"] != g]) for g in groups]
    return {"mean": dmean([r[key] for r in recs]), "lo": lo, "hi": hi, "loo": (min(loo), max(loo)),
            "units": len(groups), "n": len(recs)}


def paired(old: dict, new: dict, gi: int) -> list[dict]:
    if set(old) != set(new):
        sys.exit("ABORT: parc and parc_scaled were judged on different rankings")
    return [{"group": k[gi], "old": old[k], "new": new[k], "d": new[k] - old[k]}
            for k in sorted(old)]


def counts(recs: list[dict]) -> str:
    up = sum(r["d"] > 0 for r in recs)
    down = sum(r["d"] < 0 for r in recs)
    return f"{up} / {down} / {len(recs) - up - down} of {len(recs)}"


def ci(s: dict) -> str:
    return f"[{sg(s['lo'])}, {sg(s['hi'])}]"


def loo(s: dict) -> str:
    return f"{sg(s['loo'][0])} to {sg(s['loo'][1])}"


def picks(scores: dict) -> tuple[dict, int]:
    per, own = {}, 0
    for t in sorted({t for t, _ in scores}):
        row = []
        for s in pa2.SEEDS:
            pre = {k: v for k, v in scores[(t, s)].items() if k != "scratch"}
            top = max(pre, key=lambda k: (pre[k], k))
            src = top.removeprefix("edubert_").removesuffix("_pretrain_full_encoder.pt")
            row.append("own" if src == t else src)
            own += src == t
        per[t] = row
    return per, own


def picks_line(name: str, scores: dict) -> str:
    per, own = picks(scores)
    return (f"Own-encoder picks: {own}/{len(scores)}. {name}'s top pretrained candidate per target "
            "at seeds 42, 1 and 2: " + "; ".join(f"{t} {', '.join(v)}" for t, v in per.items())
            + ".")


def negatives(cells: list[dict], est: str) -> dict:
    out = {}
    for view in ("pretrained", "practical"):
        rs = [c for c in cells if c["estimator"] == est and c["track"] == "B" and c["view"] == view]
        ev = sum(c["negative_choice"] == "True" for c in rs)
        extra = sum(c["negative_choice"] == "False"
                    and (c["target"], c["budget"], c["choice"]) == JUNYI_CELL for c in rs)
        out[view] = (ev, ev + extra)
    return out


def within(old: dict, new: dict) -> dict:
    rs, same, change = [], 0, 0
    for k in sorted(old):
        a = {c: v for c, v in old[k].items() if c != "scratch"}
        b = {c: new[k][c] for c in a}
        if len(a) != 7:
            sys.exit(f"ABORT: ranking {k} has {len(a)} encoders, expected 7")
        r = Decimal(repr(spearman(a, b)))
        if r.is_nan():
            sys.exit(f"ABORT: ranking {k} has constant scores")
        rs.append(r)
        same += sorted(a, key=lambda c: (-a[c], c)) == sorted(b, key=lambda c: (-b[c], c))
        change += max(a, key=lambda c: (a[c], c)) != max(b, key=lambda c: (b[c], c))
    return {"n": len(rs), "mean": dmean(rs), "lo": min(rs), "hi": max(rs), "same": same,
            "change": change}


def report(kt: dict, nlp: dict, o: dict, info: dict) -> list[str]:
    L = ["# Paper B B8: PARC with standardized features", "",
         "Design docs/paperB_b8_parc_standardized_design.md (outcomes fixed before any parc_scaled "
         "ranking was judged). parc_scaled differs from the recorded parc only by standardizing "
         "the PCA components (src/estimators/parc_scaled.py lines 23 and 24); same features, "
         "probe rows, PCA, gold and evaluators. Means in Decimal from full-precision values, "
         "rounded once to 4 dp half away from zero. Intervals: 95% cluster bootstrap, equal-tail, "
         f"{BOOTS} resamples, seed {BOOT_SEED}, clusters the 7 KT targets or the 5 NLP tasks; "
         "range: leave one cluster out. k of n: above / below / equal zero.", "",
         "## Inputs (md5)", ""] + [f"- {k} {v}" for k, v in info["inputs"]] + [
         "", "## Checks", "",
         f"- KT: the PARC rows of the evaluation equal parc_estimators_summary.tsv (12.21) apart "
         f"from timing, and the other {info['others']} rows equal the 12.7 summary.",
         "- NLP: the evaluator on the recorded file reproduces task4_parc_summary.tsv (12.21).",
         "- Mean rho from the cells equals each summary row at 4 dp (8 of 8); the four PARC rows "
         "and the own-encoder line equal 12.21.",
         "- Builder-sign rule (15.1): recorded PARC negative picks 6 (pretrained) and 4 "
         "(practical).", "",
         "## O1 (primary): paired difference rho(parc_scaled) minus rho(parc)", "",
         "| domain | rankings | clusters | mean difference | 95% interval | leave-one-out range | "
         "above / below / equal | reading |", "|---|---|---|---|---|---|---|---|"]
    for name, s, recs in o["O1"]:
        L.append(f"| {name} | {s['n']} | {s['units']} | {sg(s['mean'])} | "
                 f"{ci(s)} | {loo(s)} | {counts(recs)} | {O1_READ[side(s['lo'], s['hi'])]} |")
    L += ["", "## O2 (secondary): mean rho of each variant on the same rankings", "",
          "| domain | estimator | rankings | mean rho | 95% interval | leave-one-out range |",
          "|---|---|---|---|---|---|"]
    for name, est, s in o["O2"]:
        L.append(f"| {name} | {est} | {s['n']} | {sg(s['mean'])} | {ci(s)} | {loo(s)} |")
    L += [""] + [f"- {name}, parc_scaled: {O2_READ[side(s['lo'], s['hi'])]}."
                 for name, est, s in o["O2"] if est in (KT_NEW, NLP_NEW)]
    L += ["- O2 says nothing about the PCA solver, the probe size or the features, which both "
          "variants share.", "",
          "## O3 (descriptive): paired difference on the other view and gold", "",
          "| domain | rankings | mean difference | 95% interval | leave-one-out range | "
          "above / below / equal |", "|---|---|---|---|---|---|"]
    for name, s, recs in o["O3"]:
        L.append(f"| {name} | {s['n']} | {sg(s['mean'])} | {ci(s)} | {loo(s)} | "
                 f"{counts(recs)} |")
    L += ["", "## O4 (descriptive): full rows", "", "### KT (7 targets x 3 estimator seeds)", "",
          "| estimator | view | rankings | rho | tau | decisive pairs | top-1 | tied with best | "
          "mean regret | max regret | negative picks (evaluator sign) | seed stability |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for est in (KT_OLD, KT_NEW):
        for view in ("pretrained", "practical"):
            L.append(f"| {est} {kt_row(kt[(est, view)])}")
    L += [""]
    for est in (KT_OLD, KT_NEW):
        neg = o["neg"][est]
        L.append(f"- {est} negative picks, evaluator sign / builder sign: pretrained "
                 f"{neg['pretrained'][0]} / {neg['pretrained'][1]}, practical "
                 f"{neg['practical'][0]} / {neg['practical'][1]}.")
    L += [f"- {o['picks'][KT_OLD]}", f"- {o['picks'][KT_NEW]}", "",
          "### NLP (10 settings x 3 seeds)", "",
          "| estimator | gold | rankings | rho | tau | pairwise | top-1 | tied with best | "
          "mean regret | max regret | seed stability |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for est in (NLP_OLD, NLP_NEW):
        for g in ("frozen", "tuned"):
            L.append(f"| {est} {nlp_row(nlp[(est, g)])}")
    L += ["", "## O5 (descriptive): agreement of parc and parc_scaled within each ranking", "",
          "| domain | rankings | mean Spearman | lowest | highest | same order | top pick changes |",
          "|---|---|---|---|---|---|---|"]
    for name, w in o["O5"]:
        L.append(f"| {name} | {w['n']} | {sg(w['mean'])} | {sg(w['lo'])} | {sg(w['hi'])} | "
                 f"{w['same']}/{w['n']} | {w['change']}/{w['n']} |")
    L += ["", "KT rankings use the 7 encoders (scratch left out); top pick: highest score, ties "
          "broken by candidate name."]
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper B B8: parc_scaled against the recorded PARC "
                                 "(docs/paperB_b8_parc_standardized_design.md)")
    ap.add_argument("--kt-parc", nargs="+", required=True)
    ap.add_argument("--kt-scaled", nargs="+", required=True)
    ap.add_argument("--executions", default="benchmark_final/executions.tsv")
    ap.add_argument("--processed-root", default="../processed")
    ap.add_argument("--nlp-parc", default="/projects/algl/dai.hany/task4/task4_parc_scores.jsonl")
    ap.add_argument("--nlp-scaled",
                    default="/projects/algl/dai.hany/task4/task4_parc_scaled_scores.jsonl")
    ap.add_argument("--parc-summary", default="benchmark_final/parc_estimators_summary.tsv")
    ap.add_argument("--old-summary", default="benchmark_final/estimators_summary.tsv")
    ap.add_argument("--nlp-summary", default="benchmark_final/task4_parc_summary.tsv")
    ap.add_argument("--code_root", default=".")
    ap.add_argument("--out", default="benchmark_final/b8/b8_parc_scaled")
    a = ap.parse_args(argv)
    out = Path(f"{a.out}_report.md")
    pre = {"kt": f"{a.out}_kt", "nlp_old": f"{a.out}_nlp_parc", "nlp_new": f"{a.out}_nlp_scaled"}
    if out.exists() or any(Path(f"{p}_summary.tsv").exists() for p in pre.values()):
        sys.exit(f"ABORT: outputs for {a.out} exist; choose a new --out")
    root = Path(a.code_root)
    for rel, want in CODE.items():
        pa.pinned(root / rel, want, True)
    pa.pinned(Path(a.executions), EXECUTIONS_MD5, True)
    for p, want in ((a.nlp_parc, NLP_SCORES_MD5), (a.parc_summary, PARC_SUMMARY_MD5),
                    (a.old_summary, OLD_SUMMARY_MD5), (a.nlp_summary, NLP_SUMMARY_MD5)):
        pa.pinned(Path(p), want, True)
    if len(a.kt_parc) != 7 or len(a.kt_scaled) != 7:
        sys.exit("ABORT: give 7 parc and 7 parc_scaled KT files")
    kt_old = load_kt(a.kt_parc, KT_OLD, PARC_MD5)
    kt_new = load_kt(a.kt_scaled, KT_NEW, None)
    same_cases(kt_old, kt_new, "KT")
    nlp_old, nlp_new = load_nlp(a.nlp_parc, NLP_OLD), load_nlp(a.nlp_scaled, NLP_NEW)
    same_cases(nlp_old, nlp_new, "NLP")
    inputs = [(p, pa.md5(p)) for p in [*a.kt_parc, *a.kt_scaled, a.executions,
                                        a.nlp_parc, a.nlp_scaled, a.parc_summary, a.old_summary,
                                        a.nlp_summary]]
    print(f"settings: KT {N_KT} rankings per view, NLP {N_NLP} per gold; evaluator defaults "
          f"(margin 0.001, 20000 resamples); bootstrap {BOOTS} resamples seed {BOOT_SEED}; "
          "clusters 7 targets, 5 tasks", flush=True)
    for p, m in inputs:
        print(f"input {p} {m}")
    out.parent.mkdir(parents=True, exist_ok=True)
    evaluate_kt(a, pre["kt"])
    evaluate_nlp(a, a.nlp_parc, pre["nlp_old"])
    evaluate_nlp(a, a.nlp_scaled, pre["nlp_new"])
    kt, others = kt_gate(tsv(f"{pre['kt']}_summary.tsv"), tsv(a.parc_summary), tsv(a.old_summary))
    nlp = nlp_gate(tsv(f"{pre['nlp_old']}_summary.tsv"), tsv(a.nlp_summary),
                   tsv(f"{pre['nlp_new']}_summary.tsv"))
    kc = tsv(f"{pre['kt']}_cells.tsv")
    nc = tsv(f"{pre['nlp_old']}_cells.tsv") + tsv(f"{pre['nlp_new']}_cells.tsv")
    rk = {}
    for est in (KT_OLD, KT_NEW):
        for view in ("pretrained", "practical"):
            rk[(est, view)] = per_ranking(kc, est, "view", view, ("target", "budget", "seed"), N_KT)
            mean_gate(rk[(est, view)], kt[(est, view)], f"{est} {view}")
    for est in (NLP_OLD, NLP_NEW):
        for g in ("frozen", "tuned"):
            rk[(est, g)] = per_ranking(nc, est, "regime", g, ("task", "pooling", "seed"), N_NLP)
            mean_gate(rk[(est, g)], nlp[(est, g)], f"{est} {g}")
    for k in ("pretrained", "practical"):
        if kt_row(kt[(KT_OLD, k)]) != ROWS_1221[k]:
            sys.exit(f"ABORT: the PARC {k} row is {kt_row(kt[(KT_OLD, k)])}, 12.21 prints "
                     f"{ROWS_1221[k]}")
    for g in ("frozen", "tuned"):
        if nlp_row(nlp[(NLP_OLD, g)]) != ROWS_1221[g]:
            sys.exit(f"ABORT: the PARC {g} row is {nlp_row(nlp[(NLP_OLD, g)])}, 12.21 prints "
                     f"{ROWS_1221[g]}")
    pk = {KT_OLD: picks_line("PARC", kt_old), KT_NEW: picks_line("parc_scaled", kt_new)}
    if pk[KT_OLD] != PICKS_1221:
        sys.exit(f"ABORT: the PARC picks are {pk[KT_OLD]}, 12.21 prints {PICKS_1221}")
    neg = {est: negatives(kc, est) for est in (KT_OLD, KT_NEW)}
    for est in (KT_OLD, KT_NEW):
        for view in ("pretrained", "practical"):
            if neg[est][view][0] != int(kt[(est, view)]["negative_choices"]):
                sys.exit(f"ABORT: {est} {view} negative picks differ from the summary")
    if {v: neg[KT_OLD][v][1] for v in BUILDER_151} != BUILDER_151:
        sys.exit(f"ABORT: the builder-sign rule gives PARC {neg[KT_OLD]}, 15.1 records "
                 f"{BUILDER_151}")
    pairs = {"KT pretrained": paired(rk[(KT_OLD, "pretrained")], rk[(KT_NEW, "pretrained")], 0),
             "NLP tuned": paired(rk[(NLP_OLD, "tuned")], rk[(NLP_NEW, "tuned")], 0),
             "KT practical": paired(rk[(KT_OLD, "practical")], rk[(KT_NEW, "practical")], 0),
             "NLP frozen": paired(rk[(NLP_OLD, "frozen")], rk[(NLP_NEW, "frozen")], 0)}
    o = {"O1": [(n, stats(pairs[n], "d"), pairs[n]) for n in ("KT pretrained", "NLP tuned")],
         "O3": [(n, stats(pairs[n], "d"), pairs[n]) for n in ("KT practical", "NLP frozen")],
         "O2": [(n, est, stats(pairs[n], col)) for n, olde, newe in
                (("KT pretrained", KT_OLD, KT_NEW), ("NLP tuned", NLP_OLD, NLP_NEW))
                for est, col in ((olde, "old"), (newe, "new"))],
         "neg": neg, "picks": pk,
         "O5": [("KT", within(kt_old, kt_new)), ("NLP", within(nlp_old, nlp_new))]}
    text = "\n".join(report(kt, nlp, o, {"inputs": inputs, "others": others})) + "\n"
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {pa.md5(out)}")


if __name__ == "__main__":
    main()
