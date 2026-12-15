from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

try:
    from analysis import evaluate_estimators as ee
    from analysis import paperB_c1_skill_table as c1
    from analysis import paperB_stats as pb
    from analysis import task4_evaluate as t4
    from analysis.reversal_table import cand_of
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import evaluate_estimators as ee
    from analysis import paperB_c1_skill_table as c1
    from analysis import paperB_stats as pb
    from analysis import task4_evaluate as t4
    from analysis.reversal_table import cand_of

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ("docs/paperB_c3_layer_mean_design.md", "40bdded33e5dc3668e06eec02248294a")
MODULES = {"analysis/paperB_c1_skill_table.py": "8d97cfa3f70ff8be48a2cb68b0410224",
           "analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
           "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
           "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb",
           "analysis/task4_evaluate.py": "bcb74e0ded1b80212dba8e2a3b9d71b5",
           "analysis/task4_ceiling.py": "b6c823404ae81070a38f398e326753ca",
           "analysis/reversal_table.py": "6f56ff64bd2bc6b86637c4a8eb464b51",
           "analysis/finetune_trajectories.py": "07ecf82208ecfe8296952b8fd186b8e2",
           "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314"}
SCRIPTS = ("scripts/c3_layer_mean_kt.py", "scripts/c3_layer_mean_nlp_extract.py",
           "scripts/c3_layer_mean_nlp_score.py")
FROZEN_KT_MD5 = {"algebra2005": "d2b9dff9d51114b5232304cafddab7c6",
                 "algebra2006": "c11120a2e80b69d6e030e4e5ceefd2e9",
                 "assist2009": "27fb1091d9a0994b938fbb1e148c9ae6",
                 "assist2017": "5c1d61f903a88adb7bd35aff2e997246",
                 "bridge2006": "01b7cd3d047132267f764a4a61a788da",
                 "ednet": "8e45b3dd341e4ea416532968d8fd01d5",
                 "junyi": "90b0fcd329daad8938041bc272c10fc3"}
FROZEN_CELLS_MD5 = "46008bbac2b0e3fba6b62b7f52359d73"
NLP_SCORES_MD5 = "9dfe5d930681ec04d79cb52c149bbc4e"
NLP_GOLD_MD5 = "62dee49cdd471e280430885e28d6dd9d"
TARGETS = c1.TARGETS
SOURCES = tuple(sorted(f"src:{t}" for t in TARGETS))
SEEDS = (42, 1, 2)
FEATURES = ("last", "lmean", "lmean0")
ESTS = ("hscore", "logme", "hscore_shrunk")
PRIMARY = ("hscore", "logme")
NLP_TASKS = ("agnews", "airline", "mnli", "qnli", "rte")
POOLINGS = ("cls", "mean")
REL_TOL = 1e-4
GAP_142 = {("KT", "hscore"): "+0.2806", ("KT", "logme"): "+0.2806",
           ("NLP", "hscore"): "+0.4583", ("NLP", "logme"): "+0.4440"}
REGRET_PLACES = {"KT": "0.0001", "NLP": "0.01"}
RHO = "0.0001"


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def check_code() -> None:
    for rel, want in (DESIGN, *MODULES.items()):
        if md5(ROOT / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(ROOT / rel)}, expected {want}")


def read_jsonl(p: str | Path) -> list[dict]:
    return [json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip()]


def one_target(rows: list[dict], p: str, seen: set) -> str:
    ts = {r["target"] for r in rows}
    if len(ts) != 1:
        sys.exit(f"ABORT: {p} holds targets {sorted(ts)}, expected one")
    t = ts.pop()
    if t not in TARGETS or t in seen:
        sys.exit(f"ABORT: {p} is for {t}, unknown or given twice")
    seen.add(t)
    return t


def load_c3_kt(paths: list[str]) -> dict:
    names = {f"{e}_kt_causal_{f}": (f, e) for f in FEATURES for e in ESTS}
    new: dict = {f: {e: {} for e in ESTS} for f in FEATURES}
    seen: set = set()
    for p in paths:
        rows = read_jsonl(p)
        t = one_target(rows, p, seen)
        for r in rows:
            if r["estimator"] not in names:
                sys.exit(f"ABORT: {p} has estimator {r['estimator']}")
            f, e = names[r["estimator"]]
            c, s = cand_of(r["candidate"]), int(r["seed"])
            if c not in SOURCES or s not in SEEDS:
                sys.exit(f"ABORT: {p} has candidate {c} seed {s}")
            cell = new[f][e].setdefault(t, {}).setdefault(s, {})
            if c in cell:
                sys.exit(f"ABORT: two {r['estimator']} rows for {t} seed {s} {c}")
            cell[c] = float(r["score"])
    if seen != set(TARGETS):
        sys.exit(f"ABORT: C3 KT files for {sorted(seen)}, expected the 7 targets")
    for f in FEATURES:
        for e in ESTS:
            for t in TARGETS:
                for s in SEEDS:
                    if sorted(new[f][e].get(t, {}).get(s, {})) != list(SOURCES):
                        sys.exit(f"ABORT: C3 KT {e} {f} {t} seed {s} lacks the 7 sources")
    return new


def load_frozen_kt(paths: list[str], pinned: bool) -> dict:
    fz: dict = {}
    seen: set = set()
    for p in paths:
        rows = read_jsonl(p)
        t = one_target(rows, p, seen)
        if pinned and md5(p) != FROZEN_KT_MD5[t]:
            sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {FROZEN_KT_MD5[t]}")
        vals: dict = {}
        for r in rows:
            c = cand_of(r["candidate"])
            if r["readout"] != "frozen_linear" or float(r["lam"]) != 1e-4 or c == "scratch":
                continue
            s = int(r["seed"])
            if s in vals.get(c, {}):
                sys.exit(f"ABORT: two frozen readouts for {t} {c} seed {s}")
            vals.setdefault(c, {})[s] = float(r["frozen_test_auc"])
        if sorted(vals) != list(SOURCES) or any(sorted(v) != sorted(SEEDS) for v in vals.values()):
            sys.exit(f"ABORT: frozen readouts for {t} are not the 7 sources at seeds {SEEDS}")
        fz[t] = {c: st.mean(vals[c][s] for s in SEEDS) for c in SOURCES}
    if seen != set(TARGETS):
        sys.exit(f"ABORT: frozen readout files for {sorted(seen)}, expected the 7 targets")
    return fz


def load_c3_nlp(path: str) -> dict:
    new: dict = {f: {} for f in FEATURES}
    for r in read_jsonl(path):
        f, e = r["feature"], r["estimator"]
        if f not in FEATURES or e not in ESTS:
            sys.exit(f"ABORT: C3 NLP row with feature {f} estimator {e}")
        s = r["score"] if r["score_direction"] == "higher_is_better" else -r["score"]
        cell = new[f].setdefault((e, r["task"], r["pooling"]), {}).setdefault(r["seed"], {})
        if r["model"] in cell:
            sys.exit(f"ABORT: two C3 NLP rows for {f} {e} {r['task']} {r['pooling']} "
                     f"seed {r['seed']} {r['model']}")
        cell[r["model"]] = s
    return new


def nlp_complete(sc: dict, gold: dict, label: str) -> dict:
    want = {(e, t, p) for e in ESTS for t in NLP_TASKS for p in POOLINGS}
    got = {k: v for k, v in sc.items() if k in want}
    if set(got) != want:
        sys.exit(f"ABORT: {label} lacks {sorted(want - set(got))[:3]}")
    for (e, t, p), by_seed in got.items():
        if sorted(by_seed) != sorted(SEEDS) or any(
                set(v) != set(gold[(t, p)]) for v in by_seed.values()):
            sys.exit(f"ABORT: {label} {e} {t} {p} is not 7 models at seeds {SEEDS}")
    return got


def check_rel(new: dict, old: dict, label: str) -> float:
    worst = 0.0
    for k, ov in old.items():
        nv = new[k]
        if isinstance(ov, dict):
            worst = max(worst, check_rel(nv, ov, f"{label} {k}"))
            continue
        rel = abs(nv - ov) / abs(ov) if ov else abs(nv)
        if rel > REL_TOL:
            sys.exit(f"ABORT: {label} {k}: new last layer {nv!r} vs recorded {ov!r}, relative "
                     f"{rel:.2e} > {REL_TOL}")
        worst = max(worst, rel)
    return worst


def pearson(sc: dict, gold: dict) -> float:
    keys = sorted(gold)
    return st.correlation([sc[k] for k in keys], [gold[k] for k in keys])


def kt_recs(scores: dict, gold: dict, fz: dict) -> tuple[list[dict], list[dict]]:
    recs, per_t = [], []
    for t in TARGETS:
        rf = []
        for s in SEEDS:
            sc = scores[t][s]
            j = c1.judge(sc, gold[t])
            recs.append({"group": t, "setting": t, "seed": s, "pick": j["pick"],
                         "top1": j["top1"], "regret": j["regret"], "rho": j["rho"],
                         "pearson": pearson(sc, gold[t])})
            rf.append(ee.spearman({c: sc[c] for c in SOURCES}, fz[t]))
        rt = st.mean(r["rho"] for r in recs if r["group"] == t)
        per_t.append({"group": t, "rho_frozen": st.mean(rf), "rho_tuned": rt,
                      "gap": st.mean(rf) - rt})
    return recs, sorted(per_t, key=lambda r: r["group"])


def nlp_recs(sc: dict, gold: dict, est: str) -> list[dict]:
    mine = {k: v for k, v in sc.items() if k[0] == est}
    ev, _ = t4.evaluate(mine, gold)
    frozen = {(r["task"], r["pooling"], r["seed"]): r for r in ev if r["regime"] == "frozen"}
    recs = []
    for r in ev:
        if r["regime"] != "tuned":
            continue
        f = frozen[(r["task"], r["pooling"], r["seed"])]
        g = gold[(r["task"], r["pooling"])]
        recs.append({"group": r["task"], "setting": f"{r['task']}/{r['pooling']}",
                     "seed": r["seed"], "pick": r["choice"], "top1": int(r["top1"]),
                     "regret": r["regret"], "rho": r["rho"], "rho_frozen": f["rho"],
                     "gap": f["rho"] - r["rho"],
                     "pearson": pearson(mine[(est, r["task"], r["pooling"])][r["seed"]],
                                        {m: g[m]["tuned"][0] for m in g})})
    if len(recs) != 30:
        sys.exit(f"ABORT: {est} has {len(recs)} NLP rankings, expected 30")
    return recs


def paired(recs: dict, feature: str) -> list[dict]:
    base = {(r["setting"], r["seed"]): r for r in recs["last"]}
    out = []
    for r in recs[feature]:
        b = base[(r["setting"], r["seed"])]
        out.append({"group": r["group"], "d": r["rho"] - b["rho"]})
    if len(out) != len(base):
        sys.exit(f"ABORT: {feature} and last cover different rankings")
    return out


def verdict(d: dict, gap: float) -> str:
    if gap <= 0:
        sys.exit(f"ABORT: recorded gap {gap!r} is not positive; the reading rule is undefined")
    if d["lo"] > 0:
        if d["value"] >= gap / 2:
            return "closes much of the gap"
        return "improves, but closes less than half of the gap"
    if d["hi"] < 0:
        return "worse"
    return "no clear change (inconclusive)"


def domain_results(dom: str, recs: dict, units: dict) -> dict:
    res: dict = {}
    for e in ESTS:
        for f in FEATURES:
            rs = recs[e][f]
            gap_units = units[e][f]
            res[(e, f)] = {"rho": pb.summarize(rs, "rho"), "regret": pb.summarize(rs, "regret"),
                           "top1": f"{sum(r['top1'] for r in rs)}/{len(rs)}",
                           "pearson": st.mean(r["pearson"] for r in rs),
                           "rho_frozen": pb.summarize(gap_units, "rho_frozen"),
                           "gap": pb.summarize(gap_units, "gap")}
            if f != "last":
                res[(e, f)]["d"] = pb.summarize(paired(recs[e], f), "d")
    return res


def check_recorded_kt(recs: dict, units: dict, frozen_cells: str) -> None:
    c1.check_123([{"estimator": e, "rho_orig": r["rho"], "top1_orig": r["top1"],
                   "regret_orig": r["regret"]} for e in PRIMARY for r in recs[e]["last"]],
                 c1.REPRO_123)
    rows = [r for r in pb.read_tsv(frozen_cells)
            if r["readout"] == "frozen_linear" and float(r["lam"]) == 1e-4]
    if sorted(r["target"] for r in rows) != sorted(TARGETS):
        sys.exit("ABORT: the frozen gold cells do not cover the 7 targets once each")
    for r in rows:
        for e in PRIMARY:
            u = next(x for x in units[e]["last"] if x["group"] == r["target"])
            for g in ("frozen", "tuned"):
                if abs(u[f"rho_{g}"] - float(r[f"{e}_rho_{g}"])) > 1e-9:
                    sys.exit(f"ABORT: {e} {r['target']} rho {g} {u[f'rho_{g}']!r} from the new "
                             f"last layer, frozen_gold_cells has {r[f'{e}_rho_{g}']}")


def check_recorded(dom: str, res: dict) -> None:
    for e in PRIMARY:
        r = res[(e, "last")]
        got = {"rho_tuned": pb.q(r["rho"]["value"], RHO, True), "top1": r["top1"],
               "regret": pb.q(r["regret"]["value"], REGRET_PLACES[dom]),
               "rho_frozen": pb.q(r["rho_frozen"]["value"], RHO, True)}
        for k, v in got.items():
            if pb.REPRO[(dom, e, k)] != v:
                sys.exit(f"ABORT: {dom} {e} {k} is {v} from the new last layer, 14.2 has "
                         f"{pb.REPRO[(dom, e, k)]}")
        g = pb.q(r["gap"]["value"], RHO, True)
        if g != GAP_142[(dom, e)]:
            sys.exit(f"ABORT: {dom} {e} gap is {g} from the new last layer, 14.2 has "
                     f"{GAP_142[(dom, e)]}")


def cell(s: dict, places: str = RHO, sign: bool = True) -> str:
    return pb.cell(s, places, sign)


def outcome_rows(dom: str, res: dict, ests, feats) -> list[str]:
    L = []
    for e in ests:
        for f in feats:
            r = res[(e, f)]
            d = cell(r["d"]) if "d" in r else ""
            L.append(f"| {dom} | {e} | {f} | {cell(r['rho'])} | {r['top1']} | "
                     f"{cell(r['regret'], REGRET_PLACES[dom], False)} | {d} |")
    return L


def gap_rows(dom: str, res: dict, ests, feats) -> list[str]:
    L = []
    for e in ests:
        rec_gap = res[(e, "last")]["gap"]["value"]
        for f in feats:
            r = res[(e, f)]
            share = "" if "d" not in r else (pb.q(r["d"]["value"] / rec_gap, "0.01")
                                             if rec_gap else "n/a")
            L.append(f"| {dom} | {e} | {f} | {cell(r['rho_frozen'])} | {cell(r['gap'])} | "
                     f"{pb.q(rec_gap, RHO, True)} | {share} |")
    return L


def report(results: dict, head: list[str]) -> list[str]:
    o1 = ["| domain | estimator | feature | rho_tuned [95% CI]; range | top-1 | regret | "
          "layer mean minus last, paired [95% CI]; range |", "|---|---|---|---|---|---|---|"]
    o2 = ["| domain | estimator | feature | rho_frozen | gap (rho_frozen minus rho_tuned) | "
          "recorded gap (last layer) | share of the recorded gap closed |",
          "|---|---|---|---|---|---|---|"]
    o3a, o3b, o4, read = list(o1[:2]), list(o2[:2]), list(o1[:2]), []
    o3c = ["| domain | estimator | last layer | layer mean |", "|---|---|---|---|"]
    o5 = ["| domain | estimator | last | lmean | lmean0 |", "|---|---|---|---|---|"]
    for dom, res in results.items():
        o1 += outcome_rows(dom, res, PRIMARY, ("last", "lmean"))
        o2 += gap_rows(dom, res, PRIMARY, ("last", "lmean"))
        o3a += outcome_rows(dom, res, ("hscore_shrunk",), ("last", "lmean"))
        o3b += gap_rows(dom, res, ("hscore_shrunk",), ("last", "lmean"))
        for e, label in (("hscore", "plain H-score"), ("hscore_shrunk", "shrunk H-score")):
            o3c.append(f"| {dom} | {label} | {pb.q(res[(e, 'last')]['rho']['value'], RHO, True)} | "
                       f"{pb.q(res[(e, 'lmean')]['rho']['value'], RHO, True)} |")
        o4 += outcome_rows(dom, res, ESTS, ("lmean0",))
        for e in ESTS:
            o5.append(f"| {dom} | {e} | " + " | ".join(
                pb.q(res[(e, f)]["pearson"], RHO, True) for f in FEATURES) + " |")
        for e in PRIMARY:
            v = verdict(res[(e, "lmean")]["d"], res[(e, "last")]["gap"]["value"])
            read.append(f"- {dom}, {e}: {v} (increase "
                        f"{pb.q(res[(e, 'lmean')]['d']['value'], RHO, True)}, recorded gap "
                        f"{pb.q(res[(e, 'last')]['gap']['value'], RHO, True)}).")
    return [*head, "", "## Outcome 1: fine-tuned rank correlation, last layer and layer mean", "",
            *o1, "", "## Outcome 2: the gap on layer-mean scores", "", *o2, "",
            "## Reading (rule fixed in the design)", "", *read, "",
            "## Outcome 3: shrunk H-score (secondary, no verdict)", "", *o3a, "", *o3b, "",
            "Mean rho_tuned, plain or shrunk by last layer or layer mean:", "", *o3c, "",
            "## Outcome 4: layer mean with the embedding output (secondary, no verdict)", "",
            *o4, "", "## Outcome 5: Pearson correlation with the fine-tuned values "
            "(descriptive, the paper's metric)", "", *o5]


def summary_rows(results: dict) -> list[dict]:
    rows = []
    for dom, res in results.items():
        for (e, f), r in res.items():
            for k in ("rho", "regret", "rho_frozen", "gap", "d"):
                if k in r:
                    s = r[k]
                    rows.append({"domain": dom, "estimator": e, "feature": f, "quantity": k,
                                 **{x: repr(s[x]) for x in ("value", "lo", "hi", "loo_lo",
                                                            "loo_hi")},
                                 "units": s["units"], "n": s["n"]})
    return rows


def write_tsv(path: Path, rows: list[dict]) -> str:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return md5(path)


def header(a, pinned: bool, worst: dict) -> list[str]:
    files = [a.executions, a.frozen_cells, *a.frozen_kt, *a.layers, *a.c3_kt, a.nlp_scores,
             a.gold, a.c3_nlp]
    code = [*(r for r, _ in (DESIGN, *MODULES.items())), *SCRIPTS]
    return ["# C3: layer-mean features for H-score and LogME", "",
            f"Design {DESIGN[0]} ({DESIGN[1]}, committed before any C3 code). Evidence class: "
            "pre-specified. " + ("Inputs pinned; recorded numbers reproduced from the new "
                                 "last-layer scores." if pinned else
                                 "TEST MODE (--no-pin): no input pins, no RESULTS.md checks."),
            f"Settings: KT 7 sources x 7 targets x seeds {SEEDS}, gold six-seed Track B N=3000 "
            "test AUC, frozen gold frozen_linear lambda 1e-4 (seed mean); NLP 5 tasks x 2 "
            "poolings x 3 seeds against the published results with the section 13 tie rule. "
            "Features: last (L6 or the last hidden state), lmean (layers 1 to last), lmean0 "
            "(layers 0 to last). Intervals: cluster bootstrap over targets (KT) or tasks (NLP), "
            "20,000 resamples, random.Random(0), then the leave-one-out range.",
            "Last layer against the recorded scores, largest relative difference: "
            + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()) + f" (tolerance {REL_TOL}).",
            "Inputs: " + ", ".join(f"{Path(p).name} {md5(p)}" for p in files) + ".",
            "Code: " + ", ".join(f"{Path(r).name} {md5(ROOT / r)}" for r in code) + "."]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--executions", required=True)
    ap.add_argument("--frozen-cells", required=True, help="benchmark_final/frozen_gold_cells.tsv")
    ap.add_argument("--frozen-kt", nargs="+", required=True, help="frozen_gold_kt_<target>.jsonl")
    ap.add_argument("--layers", nargs="+", required=True, help="tg1_layerdiag7_kt_<target>.jsonl")
    ap.add_argument("--c3-kt", nargs="+", required=True, help="C3 KT score files, one per target")
    ap.add_argument("--nlp-scores", required=True, help="task4_scores.jsonl (section 14)")
    ap.add_argument("--gold", default=str(t4.GOLD))
    ap.add_argument("--c3-nlp", required=True, help="C3 NLP score file")
    ap.add_argument("--out", required=True, help="stem: <stem>_report.md, _rankings.tsv, "
                                                 "_summary.tsv")
    ap.add_argument("--no-pin", action="store_true",
                    help="tests only: skip the code and input pins and the RESULTS.md checks")
    a = ap.parse_args(argv)
    pinned = not a.no_pin
    out = Path(a.out)
    paths = {k: out.with_name(out.name + k) for k in ("_report.md", "_rankings.tsv",
                                                       "_summary.tsv")}
    if any(p.exists() for p in paths.values()):
        sys.exit(f"ABORT: an output of {out} exists; give a new --out")
    if pinned:
        check_code()
        for p, want in ((a.executions, c1.EXECUTIONS_MD5), (a.frozen_cells, FROZEN_CELLS_MD5),
                        (a.nlp_scores, NLP_SCORES_MD5), (a.gold, NLP_GOLD_MD5)):
            if md5(p) != want:
                sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {want}")

    cells, _ = ee.load_gold(a.executions)
    gold, _ = pb.kt_gold(cells, list(TARGETS))
    for t in TARGETS:
        if sorted(gold[t]) != list(SOURCES):
            sys.exit(f"ABORT: {t} gold is not the 7 sources")
    rec_kt, _ = c1.load_scores(a.layers, pinned)
    new_kt = load_c3_kt(a.c3_kt)
    fz = load_frozen_kt(a.frozen_kt, pinned)
    worst = {f"KT {e}": check_rel(new_kt["last"][e],
                                  {t: {s: {c: rec_kt[e][t][s][c] for c in SOURCES} for s in SEEDS}
                                   for t in TARGETS}, f"KT {e}") for e in PRIMARY}

    nlp_gold = t4.load_gold(Path(a.gold))
    rec_nlp = nlp_complete(t4.load_scores(a.nlp_scores), nlp_gold, "task4 scores")
    new_raw = load_c3_nlp(a.c3_nlp)
    new_nlp = {f: nlp_complete(new_raw[f], nlp_gold, f"C3 NLP {f}") for f in FEATURES}
    for e in ESTS:
        worst[f"NLP {e}"] = check_rel({k: v for k, v in new_nlp["last"].items() if k[0] == e},
                                      {k: v for k, v in rec_nlp.items() if k[0] == e}, "NLP")

    recs: dict = {"KT": {e: {} for e in ESTS}, "NLP": {e: {} for e in ESTS}}
    units: dict = {"KT": {e: {} for e in ESTS}, "NLP": {e: {} for e in ESTS}}
    for e in ESTS:
        for f in FEATURES:
            recs["KT"][e][f], units["KT"][e][f] = kt_recs(new_kt[f][e], gold, fz)
            recs["NLP"][e][f] = nlp_recs(new_nlp[f], nlp_gold, e)
            units["NLP"][e][f] = recs["NLP"][e][f]
    if pinned:
        check_recorded_kt(recs["KT"], units["KT"], a.frozen_cells)
    results = {dom: domain_results(dom, recs[dom], units[dom]) for dom in ("KT", "NLP")}
    if pinned:
        for dom in results:
            check_recorded(dom, results[dom])

    L = report(results, header(a, pinned, worst))
    rank_rows = [{"domain": dom, "estimator": e, "feature": f, "setting": r["setting"],
                  "seed": r["seed"], "pick": r["pick"], "top1": r["top1"],
                  "regret": repr(r["regret"]), "rho": repr(r["rho"]),
                  "pearson": repr(r["pearson"]),
                  "rho_frozen": repr(r["rho_frozen"]) if "rho_frozen" in r else ""}
                 for dom in recs for e in ESTS for f in FEATURES for r in recs[dom][e][f]]
    m_r = write_tsv(paths["_rankings.tsv"], rank_rows)
    m_s = write_tsv(paths["_summary.tsv"], summary_rows(results))
    L += ["", f"Files: {paths['_rankings.tsv'].name} {m_r}, {paths['_summary.tsv'].name} {m_s}"]
    text = "\n".join(L) + "\n"
    if chr(0x2014) in text:
        sys.exit("ABORT: em dash in the report")
    paths["_report.md"].write_text(text)
    print(text)
    print(f"wrote {paths['_report.md'].name} md5 {md5(paths['_report.md'])}")


if __name__ == "__main__":
    main()
