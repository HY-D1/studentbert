from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

try:
    from analysis import evaluate_estimators as ee
    from analysis import paperB_c1_skill_table as c1
    from analysis import paperB_stats as pb
    from analysis.reversal_table import cand_of
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import evaluate_estimators as ee
    from analysis import paperB_c1_skill_table as c1
    from analysis import paperB_stats as pb
    from analysis.reversal_table import cand_of

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ("docs/paperB_d6_readout_design.md", "aebc2b98912cb4abf7509712bae62dc4")
AMENDMENT = ("docs/paperB_d6_readout_amendment1.md", "728b70aa7c22b00cc25c3905c3b247ff")
MODULES = {"analysis/paperB_c1_skill_table.py": "8d97cfa3f70ff8be48a2cb68b0410224",
           "analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
           "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
           "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb",
           "analysis/task4_evaluate.py": "bcb74e0ded1b80212dba8e2a3b9d71b5",
           "analysis/task4_ceiling.py": "b6c823404ae81070a38f398e326753ca",
           "analysis/reversal_table.py": "6f56ff64bd2bc6b86637c4a8eb464b51",
           "analysis/finetune_trajectories.py": "07ecf82208ecfe8296952b8fd186b8e2",
           "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314"}
SCRIPT = "scripts/d6_readout_kt.py"
FROZEN_KT_MD5 = {"algebra2005": "d2b9dff9d51114b5232304cafddab7c6",
                 "algebra2006": "c11120a2e80b69d6e030e4e5ceefd2e9",
                 "assist2009": "27fb1091d9a0994b938fbb1e148c9ae6",
                 "assist2017": "5c1d61f903a88adb7bd35aff2e997246",
                 "bridge2006": "01b7cd3d047132267f764a4a61a788da",
                 "ednet": "8e45b3dd341e4ea416532968d8fd01d5",
                 "junyi": "90b0fcd329daad8938041bc272c10fc3"}
TARGETS = c1.TARGETS
SOURCES = tuple(sorted(f"src:{t}" for t in TARGETS))
SEEDS = (42, 1, 2)
READOUTS = ("r0", "r1", "r2")
LABEL = {"r0": "R0 logistic, L2 1e-4 (12.10)", "r1": "R1 tuned logistic", "r2": "R2 MLP"}
EST = ("hscore", "logme")
BOOTS = 20000
# amendment 1: half a unit of the printed 4th decimal; relative 1e-4 as the C3 reproductions
AUC_TOL = 5e-5
HS_REL = 1e-4
OLD_TOL = 1e-6
REPRO_149 = {"per seed": ("+0.5289", "15/21", "0.0011"),
             "seed mean": ("+0.5510", "5/7", "0.0007")}
GAP_142 = "+0.2806"
ROBUST = "assist2017"
NEAR_TIE = "algebra2006"
RHO, AUC = "0.0001", "0.0001"


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def check_code() -> None:
    for rel, want in (DESIGN, AMENDMENT, *MODULES.items()):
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


def complete(table: dict, label: str) -> None:
    for t in TARGETS:
        if sorted(table.get(t, {})) != list(SOURCES) or any(
                sorted(table[t][c]) != sorted(SEEDS) for c in SOURCES):
            sys.exit(f"ABORT: {label} for {t} are not the 7 sources at seeds {SEEDS}")


def load_d6(paths: list[str]) -> dict:
    d6: dict = {}
    seen: set = set()
    for p in paths:
        rows = read_jsonl(p)
        t = one_target(rows, p, seen)
        for r in rows:
            c, s = cand_of(r["candidate"]), int(r["seed"])
            if s in d6.setdefault(t, {}).setdefault(c, {}):
                sys.exit(f"ABORT: two D6 records for {t} {c} seed {s}")
            d6[t][c][s] = r
    complete(d6, "D6 records")
    return d6


def load_frozen(paths: list[str], pinned: bool) -> tuple[dict, dict]:
    auc: dict = {}
    hs: dict = {}
    seen: set = set()
    for p in paths:
        rows = read_jsonl(p)
        t = one_target(rows, p, seen)
        if pinned and md5(p) != FROZEN_KT_MD5[t]:
            sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {FROZEN_KT_MD5[t]}")
        for r in rows:
            c, s = cand_of(r["candidate"]), int(r["seed"])
            if r["readout"] != "frozen_linear" or float(r["lam"]) != 1e-4 or c == "scratch":
                continue
            if s in auc.setdefault(t, {}).setdefault(c, {}):
                sys.exit(f"ABORT: two frozen readouts for {t} {c} seed {s}")
            auc[t][c][s] = float(r["frozen_test_auc"])
            hs.setdefault(t, {}).setdefault(c, {})[s] = float(r["details"]["hscore_on_train_features"])
    complete(auc, "12.10 frozen readouts")
    return auc, hs


def check_r0(d6: dict, fz: dict, hs: dict) -> tuple[float, float, int, int]:
    worst_auc = worst_hs = 0.0
    n_auc = n_hs = 0
    for t in TARGETS:
        for c in SOURCES:
            for s in SEEDS:
                r = d6[t][c][s]
                da = abs(r["r0"]["test_auc"] - fz[t][c][s])
                old = hs[t][c][s]
                dh = abs(r["details"]["hscore_on_train_features"] - old) / max(abs(old), 1e-300)
                worst_auc, worst_hs = max(worst_auc, da), max(worst_hs, dh)
                n_auc += da > OLD_TOL
                n_hs += dh > OLD_TOL
    if worst_auc > AUC_TOL:
        sys.exit(f"ABORT: R0 test AUC differs from 12.10 by {worst_auc:.2e} (tolerance {AUC_TOL})")
    if worst_hs > HS_REL:
        sys.exit(f"ABORT: H-score on the D6 features differs from 12.10 by relative "
                 f"{worst_hs:.2e} (tolerance {HS_REL})")
    return worst_auc, worst_hs, n_auc, n_hs


def auc_table(d6: dict, ro: str) -> dict:
    return {t: {c: {s: float(d6[t][c][s][ro]["test_auc"]) for s in SEEDS} for c in SOURCES}
            for t in TARGETS}


def seed_mean(A: dict) -> dict:
    return {t: {c: st.mean(A[t][c][s] for s in SEEDS) for c in SOURCES} for t in TARGETS}


def views(cells: dict) -> dict:
    out = {}
    for t in TARGETS:
        cell = cells.get(("B", t, "n3000"))
        if cell is None or sorted(c for c in cell if c.startswith("src:")) != list(SOURCES):
            sys.exit(f"ABORT: {t} lacks the Track B N=3000 gold for the 7 sources")
        out[t] = (ee.annotate({c: cell[c] for c in SOURCES}, pb.KT_MARGIN, BOOTS),
                  ee.annotate(cell, pb.KT_MARGIN, BOOTS))
    return out


def ref_rec(scores: dict, t: str, seed: int | None, vw: dict) -> dict:
    view, full = vw[t]
    j = ee.judge({c: scores[c] for c in SOURCES}, view, full, pb.KT_MARGIN)
    return {"group": t, "seed": seed, "pick": j["choice"], "rho": j["rho"],
            "top1": int(j["top1"]), "tied": int(j["equivalent"]), "regret": j["regret"]}


def ref_recs(A: dict, vw: dict) -> tuple[list[dict], list[dict]]:
    M = seed_mean(A)
    per = [ref_rec({c: A[t][c][s] for c in SOURCES}, t, s, vw) for t in TARGETS for s in SEEDS]
    return per, [ref_rec(M[t], t, None, vw) for t in TARGETS]


def est_recs(scores: dict, gold: dict) -> dict:
    out = {}
    for e in EST:
        rs = []
        for t in TARGETS:
            for s in SEEDS:
                j = c1.judge({c: scores[e][t][s][c] for c in SOURCES}, gold[t])
                rs.append({"group": t, "seed": s, **j})
        out[e] = rs
    return out


def side(scores: dict, est: dict, M: dict) -> dict:
    out = {}
    for e in EST:
        units = []
        for t in TARGETS:
            rf = st.mean(ee.spearman({c: scores[e][t][s][c] for c in SOURCES}, M[t])
                         for s in SEEDS)
            rt = st.mean(r["rho"] for r in est[e] if r["group"] == t)
            units.append({"group": t, "rho_frozen": rf, "rho_tuned": rt, "gap": rf - rt})
        out[e] = {"units": units, "rho_frozen": pb.summarize(units, "rho_frozen"),
                  "rho_tuned": st.mean(u["rho_tuned"] for u in units),
                  "gap": pb.summarize(units, "gap")}
    return out


def f1(est_rs: list[dict], ref_rs: list[dict], rand: dict) -> dict:
    by = {(r["group"], r["seed"]): r["regret"] for r in ref_rs}
    tot = {(r["group"], r["seed"]): r["regret"] for r in est_rs}
    if sorted(by) != sorted(tot):
        sys.exit("ABORT: estimator and reference rankings do not pair one to one")
    recs = pb.f1_records(tot, by, {u: rand[u[0]] for u in tot}, {u: u[0] for u in tot})
    return {part: (pb.summarize(recs, part), pb.summarize(recs, part, pb.m_ratio(part, "rand")))
            for part in ("total", "shift", "est")}


def strength(A: dict, A0: dict) -> dict:
    units = []
    for t in TARGETS:
        m = st.mean(A[t][c][s] for c in SOURCES for s in SEEDS)
        m0 = st.mean(A0[t][c][s] for c in SOURCES for s in SEEDS)
        units.append({"group": t, "auc": m, "d": m - m0})
    M, M0 = seed_mean(A), seed_mean(A0)
    rho = {t: ee.spearman(M[t], M0[t]) for t in TARGETS}
    return {"units": units, "auc": pb.summarize(units, "auc"), "d": pb.summarize(units, "d"),
            "rho_r0": rho}


def reading(res: dict, ro: str) -> list[str]:
    fails = []
    if not all(res["side"][ro][e]["gap"]["lo"] > 0 for e in EST):
        fails.append("gap")
    if not all(res["f1"][ro][e]["shift"][1]["value"] >= 0.5 * res["f1"][ro][e]["total"][1]["value"]
               for e in EST):
        fails.append("shift share")
    if not all(r["top1"] == 0 for r in res["ref"][ro][0] if r["group"] == ROBUST):
        fails.append("robust failure")
    return fails


def check_recorded(res: dict, est: dict) -> list[str]:
    c1.check_123([{"estimator": e, "rho_orig": r["rho"], "top1_orig": r["top1"],
                   "regret_orig": r["regret"]} for e in EST for r in est[e]], c1.REPRO_123)
    done = ["12.3 estimator rho, top-1 and regret"]
    for kind, rs in zip(("per seed", "seed mean"), res["ref"]["r0"], strict=True):
        got = (pb.q(st.mean(r["rho"] for r in rs), RHO, True), pb.frac(rs, "top1"),
               pb.q(st.mean(r["regret"] for r in rs), AUC))
        if got != REPRO_149[kind]:
            sys.exit(f"ABORT: R0 {kind} reference gives {got}, 14.9 has {REPRO_149[kind]}")
        done.append(f"14.9 {kind} reference {' '.join(got)}")
    for e in EST:
        s = res["side"]["r0"][e]
        rf, gap = pb.q(s["rho_frozen"]["value"], RHO, True), pb.q(s["gap"]["value"], RHO, True)
        if rf != pb.REPRO[("KT", e, "rho_frozen")] or gap != GAP_142:
            sys.exit(f"ABORT: R0 {e} rho_frozen {rf} gap {gap}, 14.2 has "
                     f"{pb.REPRO[('KT', e, 'rho_frozen')]} and {GAP_142}")
        done.append(f"14.2 {e} rho_frozen {rf} gap {gap}")
    return done


def cell(s: dict, places: str = RHO, sign: bool = True) -> str:
    return pb.cell(s, places, sign)


def short(c: str) -> str:
    return c.removeprefix("src:")


def report(res: dict, d6: dict, head: list[str]) -> list[str]:
    L = [*head, "", "## Outcome 1: readout strength", "",
         "Mean frozen test AUC over the 7 candidates and 3 seeds per target, then over targets; "
         "the difference from R0 per target; Spearman of each readout's seed-mean ranking with "
         "R0's.", "",
         "| readout | mean frozen test AUC | minus R0 | Spearman with R0 (mean over targets) |",
         "|---|---|---|---|"]
    for ro in READOUTS:
        s = res["strength"][ro]
        L.append(f"| {LABEL[ro]} | {cell(s['auc'], AUC, False)} | "
                 f"{cell(s['d'], AUC) if ro != 'r0' else ''} | "
                 f"{pb.q(st.mean(s['rho_r0'].values()), RHO, True)} |")
    lam = Counter(f'{d6[t][c][s]["r1"]["lam"]:g}' for t in TARGETS for c in SOURCES
                  for s in SEEDS)
    wd = Counter(f'{d6[t][c][s]["r2"]["weight_decay"]:g}' for t in TARGETS
                 for c in SOURCES for s in SEEDS)
    ep = [d6[t][c][s]["r2"]["epochs"] for t in TARGETS for c in SOURCES for s in SEEDS]
    L += ["", "R1 penalties chosen (of 147): " + ", ".join(f"{k} x{v}" for k, v in sorted(lam.items()))
          + ". R2 weight decays chosen: " + ", ".join(f"{k} x{v}" for k, v in sorted(wd.items()))
          + f"; epochs chosen: median {st.median(ep)}, range {min(ep)} to {max(ep)}.", "",
          "| target | R1 Spearman with R0 | R2 Spearman with R0 |", "|---|---|---|"]
    L += [f"| {t} | {pb.q(res['strength']['r1']['rho_r0'][t], RHO, True)} | "
          f"{pb.q(res['strength']['r2']['rho_r0'][t], RHO, True)} |" for t in TARGETS]

    L += ["", "## Outcome 2: the frozen reference selector against the fine-tuned gold", "",
          "| readout | rankings | rho | top-1 | tied | regret |", "|---|---|---|---|---|---|"]
    for ro in READOUTS:
        for kind, rs in zip(("per seed", "seed mean"), res["ref"][ro], strict=True):
            L.append(f"| {LABEL[ro]}, {kind} | {len(rs)} | {cell(pb.summarize(rs, 'rho'))} | "
                     f"{pb.frac(rs, 'top1')} | {pb.frac(rs, 'tied')} | "
                     f"{cell(pb.summarize(rs, 'regret'), AUC, False)} |")
    L += ["", "| target | " + " | ".join(f"{LABEL[ro]} picks (seeds 42 1 2)" for ro in READOUTS)
          + " |", "|---|" + "---|" * len(READOUTS)]
    for t in TARGETS:
        L.append(f"| {t} | " + " | ".join(
            ", ".join(short(r["pick"]) for r in res["ref"][ro][0] if r["group"] == t)
            for ro in READOUTS) + " |")

    L += ["", "## Outcome 3: estimator side (rho_frozen and gap)", "",
          "Per target: rho_frozen is the mean over estimator seeds of the Spearman correlation "
          "with the readout's seed-mean frozen test AUC; gap is rho_frozen minus rho_tuned.", "",
          "| readout | estimator | rho_tuned | rho_frozen | gap |", "|---|---|---|---|---|"]
    for ro in READOUTS:
        for e in EST:
            s = res["side"][ro][e]
            L.append(f"| {LABEL[ro]} | {e} | {pb.q(s['rho_tuned'], RHO, True)} | "
                     f"{cell(s['rho_frozen'])} | {cell(s['gap'])} |")

    L += ["", "## Outcome 4: F1 per ranking (21)", "",
          "Shift: the readout's reference regret on the same ranking. Estimation: total minus "
          "shift. Normalized: divided by the random-pick regret (gold best minus gold mean). "
          "Parts rounded separately need not add to the rounded total.", "",
          "| readout | estimator | part | raw | normalized |", "|---|---|---|---|---|"]
    for ro in READOUTS:
        for e in EST:
            for part, (sr, sn) in res["f1"][ro][e].items():
                L.append(f"| {LABEL[ro]} | {e} | {part} | {cell(sr, AUC, part == 'est')} | "
                         f"{cell(sn, '0.01', part == 'est')} |")

    m = res["ref"]["r2"][1]
    L += ["", "## Outcome 5: E2, the MLP reference next to the NLP reference", "",
          "| domain | reference | rho | top-1 | regret |", "|---|---|---|---|---|",
          f"| KT | R2 MLP, seed mean | {pb.q(st.mean(r['rho'] for r in m), RHO, True)} | "
          f"{pb.frac(m, 'top1')} | {pb.q(st.mean(r['regret'] for r in m), AUC)} AUC |",
          f"| NLP | published frozen result (14.2, 14.9; not recomputed) | "
          f"{pb.REPRO[('NLP', 'oracle', 'rho_tuned')]} | {pb.REPRO[('NLP', 'oracle', 'top1')]} | "
          f"{pb.REPRO[('NLP', 'oracle', 'regret')]} points |"]

    L += ["", "## Reading rule (design)", ""]
    fails = {ro: reading(res, ro) for ro in ("r1", "r2")}
    for ro, f in fails.items():
        L.append(f"- {LABEL[ro]}: " + ("gap, shift share and robust failure all hold." if not f
                                       else "fails " + ", ".join(f) + "."))
    if not any(fails.values()):
        L.append("- All three checks hold for R1 and R2: the reference-dependent results do not "
                 "depend on the weak-probe choice.")
    picks = "; ".join(f"{LABEL[ro]} " + ", ".join(short(r["pick"]) for r in res["ref"][ro][0]
                                                  if r["group"] == NEAR_TIE) for ro in READOUTS)
    L.append(f"- Algebra 2006 picks (reported, no rule; a near tie): {picks}.")
    return L


def write_tsv(path: Path, rows: list[dict]) -> str:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({k: repr(v) if isinstance(v, float) else v for k, v in r.items()}
                    for r in rows)
    return md5(path)


def summary_rows(res: dict) -> list[dict]:
    rows = []

    def put(sec: str, ro: str, e: str, qty: str, s: dict) -> None:
        rows.append({"section": sec, "readout": ro, "estimator": e, "quantity": qty,
                     **{k: s[k] for k in ("value", "lo", "hi", "loo_lo", "loo_hi", "units", "n")}})

    for ro in READOUTS:
        put("strength", ro, "", "auc", res["strength"][ro]["auc"])
        put("strength", ro, "", "d_auc", res["strength"][ro]["d"])
        for kind, rs in zip(("per_seed", "seed_mean"), res["ref"][ro], strict=True):
            for k in ("rho", "top1", "tied", "regret"):
                put("reference", ro, kind, k, pb.summarize(rs, k))
        for e in EST:
            for k in ("rho_frozen", "gap"):
                put("side", ro, e, k, res["side"][ro][e][k])
            for part, (sr, sn) in res["f1"][ro][e].items():
                put("f1", ro, e, part, sr)
                put("f1", ro, e, f"{part}_normalized", sn)
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--executions", required=True)
    ap.add_argument("--frozen-kt", nargs="+", required=True, help="frozen_gold_kt_<target>.jsonl")
    ap.add_argument("--layers", nargs="+", required=True, help="tg1_layerdiag7_kt_<target>.jsonl")
    ap.add_argument("--d6", nargs="+", required=True, help="D6 readout files, one per target")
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
        if md5(a.executions) != c1.EXECUTIONS_MD5:
            sys.exit(f"ABORT: {a.executions} md5 {md5(a.executions)}, expected "
                     f"{c1.EXECUTIONS_MD5}")

    cells, _ = ee.load_gold(a.executions)
    gold, _ = pb.kt_gold(cells, list(TARGETS))
    vw = views(cells)
    scores, _ = c1.load_scores(a.layers, pinned)
    d6 = load_d6(a.d6)
    fz, hs = load_frozen(a.frozen_kt, pinned)
    worst = check_r0(d6, fz, hs)
    est = est_recs(scores, gold)
    rand = {t: max(gold[t].values()) - st.mean(gold[t].values()) for t in TARGETS}
    tables = {ro: auc_table(d6, ro) for ro in READOUTS}
    res: dict = {"ref": {}, "side": {}, "f1": {}, "strength": {}}
    for ro in READOUTS:
        res["ref"][ro] = ref_recs(tables[ro], vw)
        res["side"][ro] = side(scores, est, seed_mean(tables[ro]))
        res["f1"][ro] = {e: f1(est[e], res["ref"][ro][0], rand) for e in EST}
        res["strength"][ro] = strength(tables[ro], tables["r0"])
    done = check_recorded(res, est) if pinned else []

    files = [a.executions, *a.frozen_kt, *a.layers, *a.d6]
    head = ["# D6 and E2: tuned logistic and MLP frozen readouts on knowledge tracing", "",
            f"Design {DESIGN[0]} ({DESIGN[1]}, committed before any D6 code) and its amendment 1 "
            f"{AMENDMENT[0]} ({AMENDMENT[1]}, R0 check tolerances, written after the first run "
            "stopped at that check, before any outcome was computed). Evidence class: "
            "pre-specified. " + ("Inputs pinned; recorded numbers reproduced from R0."
                                 if pinned else
                                 "TEST MODE (--no-pin): no input pins, no RESULTS.md checks."),
            f"Settings: 7 sources x 7 targets x estimator seeds {SEEDS}; gold six-seed Track B "
            "N=3000 test AUC, tie margin 0.001 AUC; R1 penalty grid 1e-6 to 1, R2 two hidden "
            "layers of 256, Adam 1e-3, batch 1,024, up to 30 epochs, weight decay 0 to 1e-3, both "
            "tuned on 20% of the train learners then refit; scored on the 12.10 test learners. "
            "Intervals: cluster bootstrap over targets, 20,000 resamples, random.Random(0), then "
            "the leave-one-target-out range.",
            f"R0 against 12.10: largest test AUC difference {worst[0]:.2e} (tolerance {AUC_TOL}), "
            f"{worst[2]} of 147 records above {OLD_TOL}; largest relative H-score difference "
            f"{worst[1]:.2e} (tolerance {HS_REL}), {worst[3]} of 147 records above {OLD_TOL}.",
            *(["Reproduced: " + "; ".join(done) + "."] if done else []),
            "Inputs: " + ", ".join(f"{Path(p).name} {md5(p)}" for p in files) + ".",
            "Code: " + ", ".join(f"{Path(r).name} {md5(ROOT / r)}"
                                 for r in (DESIGN[0], AMENDMENT[0], *MODULES, SCRIPT)) + "."]
    L = report(res, d6, head)
    rank_rows = [{"readout": ro, "kind": kind, "target": r["group"],
                  "seed": "" if r["seed"] is None else r["seed"], "pick": r["pick"],
                  "rho": r["rho"], "top1": r["top1"], "tied": r["tied"], "regret": r["regret"]}
                 for ro in READOUTS for kind, rs in zip(("per_seed", "seed_mean"), res["ref"][ro],
                                                    strict=True)
                 for r in rs]
    m_r = write_tsv(paths["_rankings.tsv"], rank_rows)
    m_s = write_tsv(paths["_summary.tsv"], summary_rows(res))
    L += ["", f"Files: {paths['_rankings.tsv'].name} {m_r}, {paths['_summary.tsv'].name} {m_s}"]
    text = "\n".join(L) + "\n"
    if chr(0x2014) in text:
        sys.exit("ABORT: em dash in the report")
    paths["_report.md"].write_text(text)
    print(text)
    print(f"wrote {paths['_report.md'].name} md5 {md5(paths['_report.md'])}")


if __name__ == "__main__":
    main()
