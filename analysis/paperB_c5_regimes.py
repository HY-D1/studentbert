from __future__ import annotations

import argparse
import hashlib
import math
import statistics as st
import sys
from pathlib import Path

try:
    from analysis import evaluate_estimators as ee
    from analysis import intervals as iv
    from analysis import paperB_c1_skill_table as c1
    from analysis import paperB_c4_lr_sweep as c4
    from analysis import paperB_d6_readout as d6
    from analysis import paperB_stats as pb
    from tools import c5_pilot_gate as g
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from analysis import evaluate_estimators as ee
    from analysis import intervals as iv
    from analysis import paperB_c1_skill_table as c1
    from analysis import paperB_c4_lr_sweep as c4
    from analysis import paperB_d6_readout as d6
    from analysis import paperB_stats as pb
    from tools import c5_pilot_gate as g

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ("docs/paperB_c5_adaptation_regimes_design.md", "eb8f232fc096b22c42421839869e5788")
MODULES = {"analysis/paperB_stats.py": "ac3eefdebfc1b37130fc8a3374f6fe49",
           "analysis/paperB_c1_skill_table.py": "8d97cfa3f70ff8be48a2cb68b0410224",
           "analysis/paperB_c4_lr_sweep.py": "9ad747fb86114845430d3eaa5eac25e7",
           "analysis/paperB_d6_readout.py": "fc40995baa056d3a88c04c90acde3dcd",
           "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
           "analysis/warning_metrics.py": "fb52474862374e4eadc13f2890ac21cb",
           "analysis/intervals.py": "967f98569941d0c66223244dd6698543",
           "analysis/reversal_table.py": "6f56ff64bd2bc6b86637c4a8eb464b51",
           "analysis/finetune_trajectories.py": "07ecf82208ecfe8296952b8fd186b8e2",
           "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314",
           "tools/c5_pilot_gate.py": "00b737064aea2152c50c74121d40b2ff"}
TARGETS = c1.TARGETS
SOURCES = d6.SOURCES
SEEDS = d6.SEEDS
RUN_REGIMES = g.REGIMES
REGIMES = (*RUN_REGIMES, "full3", "full6")
LABEL = {"probe": "P (probe)", "block": "B (last block)", "lpft": "LP-FT",
         "full3": "F (seeds 42, 1, 2)", "full6": "F, six seeds (12.3)"}
N_RUNS = len(RUN_REGIMES) * len(TARGETS) * len(SOURCES) * len(SEEDS)
EST = tuple(c1.EST)
QUANTS = ("shift", *(f"gap_{e}" for e in EST))
PREDICTED = {"shift": -1, **{f"gap_{e}": 1 for e in EST}}
RULE_PAIRS = (("B minus P", "block", "probe"), ("F minus B", "full3", "block"))
LPFT_PAIRS = (("F minus LP-FT", "full3", "lpft"), ("LP-FT minus P", "lpft", "probe"))
AUC_LOG_TOL = 5e-5
RHO_TOL = 1e-12
RHO = AUC = "0.0001"
OUTS = ("_report.md", "_runs.tsv", "_targets.tsv", "_summary.tsv")


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def short(c: str) -> str:
    return c.removeprefix("src:")


def check_code() -> None:
    for rel, want in (DESIGN, *MODULES.items()):
        if md5(ROOT / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(ROOT / rel)}, expected {want}")


def run_fails(p: Path, r: str, t: str, c: str, s: int) -> tuple[list[str], dict | None]:
    lg = g.parse_log(p.read_text(errors="replace"))
    res, cfg = lg["result"], lg["settings"]
    if res is None or cfg is None:
        return ["not exactly one c5 settings line and one c5 result line"], None
    want = {**g.RECIPE, "seed": s, "regime": r, "run_type": g.run_type(r, t, short(c), s)}
    fails = [f"setting {k} {cfg.get(k)!r}, expected {v!r}" for k, v in want.items()
             if cfg.get(k) != v]
    if not str(cfg.get("encoder_ckpt", "")).endswith(f"edubert_{short(c)}_pretrain_full_encoder.pt"):
        fails.append(f"encoder {cfg.get('encoder_ckpt')!r} is not the {short(c)} encoder")
    if Path(str(cfg.get("processed_dir", ""))).name != t:
        fails.append(f"processed_dir {cfg.get('processed_dir')!r} is not {t}")
    if res.get("run") != g.run_name(r, t, short(c), s) or res.get("regime") != r:
        fails.append(f"result names run {res.get('run')!r} regime {res.get('regime')!r}")
    if lg["traceback"]:
        fails.append("a traceback in the log")
    if not lg["finite"]:
        fails.append("a non-finite training loss or validation AUC")
    if lg["epochs"] != list(range(1, g.EPOCHS + 1)):
        fails.append(f"{len(lg['epochs'])} epoch lines, expected 1 to {g.EPOCHS}")
    want_lp = list(range(1, g.LP_EPOCHS + 1)) if r == "lpft" else []
    if lg["lp_epochs"] != want_lp:
        fails.append(f"{len(lg['lp_epochs'])} lp_epoch lines, expected {len(want_lp)}")
    fails += g.result_fails(res, r)
    auc = res.get("test_auc")
    if not isinstance(auc, float) or not math.isfinite(auc) or not 0 < auc <= 1:
        fails.append(f"test AUC {auc!r} is not finite in (0, 1]")
    elif lg["test_auc"] is None or abs(auc - lg["test_auc"]) > AUC_LOG_TOL:
        fails.append(f"result test AUC {auc!r} differs from the log line {lg['test_auc']!r}")
    return fails, res


def load_c5(logdir: str) -> dict:
    runs: dict = {}
    fails: list[str] = []
    matched: set[str] = set()
    for r in RUN_REGIMES:
        for t in TARGETS:
            for c in SOURCES:
                for s in SEEDS:
                    stem = g.run_type(r, t, short(c), s)
                    found = sorted(Path(logdir).glob(f"{stem}_*.log"))
                    matched.update(p.name for p in found)
                    if len(found) != 1:
                        fails.append(f"{stem}: {len(found)} logs, expected 1")
                        continue
                    bad, res = run_fails(found[0], r, t, c, s)
                    fails += [f"{found[0].name}: {x}" for x in bad]
                    if not bad:
                        runs.setdefault(r, {}).setdefault(t, {}).setdefault(c, {})[s] = {
                            **res, "log": found[0].name, "md5": md5(found[0])}
    extra = sorted(p.name for p in Path(logdir).glob("c5_*_n3000_seed*_*.log")
                   if p.name not in matched)
    fails += [f"{x}: outside the design's grid" for x in extra]
    for f in fails:
        print(f"FAIL: {f}")
    n = sum(len(v) for by_t in runs.values() for by_c in by_t.values() for v in by_c.values())
    if fails or n != N_RUNS:
        sys.exit(f"ABORT: {len(fails)} failed run checks; {n} of {N_RUNS} C5 runs complete")
    return runs


def full_gold(executions: str) -> tuple[dict, dict, dict]:
    cells, _ = ee.load_gold(executions)
    gold6, per_seed = pb.kt_gold(cells, list(TARGETS))
    for t in TARGETS:
        if sorted(gold6[t]) != list(SOURCES) or any(not set(SEEDS) <= set(v)
                                                    for v in per_seed[t].values()):
            sys.exit(f"ABORT: the recorded gold of {t} lacks the 7 sources at seeds {SEEDS}")
    full3 = {t: {c: st.mean(per_seed[t][c][s] for s in SEEDS) for c in SOURCES} for t in TARGETS}
    return full3, gold6, per_seed


def oracle_rhos(path: str) -> dict:
    return {r["target"]: float(r["oracle_rho"]) for r in pb.read_tsv(path)
            if r["readout"] == "frozen_linear" and float(r["lam"]) == 1e-4}


def check_reference(ref: dict, gold6: dict, oracle: dict) -> dict:
    rhos = {t: ee.spearman(ref[t], gold6[t]) for t in TARGETS}
    bad = [t for t in TARGETS if not abs(rhos[t] - oracle.get(t, math.nan)) <= RHO_TOL]
    if bad:
        sys.exit(f"ABORT: the seed-mean R0 reference against the six-seed gold does not reproduce "
                 f"the 12.10 oracle rho of frozen_gold_cells.tsv on {bad}")
    return rhos


def check_recorded(scores: dict, gold6: dict, frozen: dict, ref6: dict) -> list[str]:
    recs = c4.rank_recs(scores, gold6)
    c4.check_recorded(recs, c4.headline(recs, frozen), frozen)
    got = pb.q(st.mean(ref6.values()), RHO, True)
    want = pb.REPRO[("KT", "oracle", "rho_tuned")]
    if got != want:
        sys.exit(f"ABORT: the seed-mean R0 reference gives rho {got}, 12.10 and 14.9 have {want}")
    return ["12.3 " + "; ".join(f"{e} {c1.REPRO_123[(e, 'rho_tuned')]}, "
                                f"{c1.REPRO_123[(e, 'top1')]}, {c1.REPRO_123[(e, 'regret')]}"
                                for e in EST),
            "each target's fine-tuned rank correlation equals frozen_gold_cells.tsv",
            "14.2 KT cells rho_tuned, top1, regret, rho_frozen and gap for both estimators, with "
            "the interval code that recorded them (" + "; ".join(
                f"{e} rho_frozen {c4.REPRO_142[(e, 'rho_frozen')]}, gap {c4.REPRO_142[(e, 'gap')]}"
                for e in EST) + ")",
            f"12.10 and 14.9 seed-mean reference rho {got}"]


def summarize(recs: list[dict], key: str) -> dict:
    s = pb.summarize(recs, key)
    lo, hi, dropped = iv.cluster_ci(recs, key, pb.m_mean)
    return {**s, "lo": lo, "hi": hi, "dropped": dropped}


def verdict(pair: list[dict], sign: int) -> str:
    if not all(sign * d["value"] > RHO_TOL for d in pair):
        return "Not supported"
    if all((d["lo"] if sign > 0 else -d["hi"]) > RHO_TOL for d in pair):
        return "Supported"
    return "Partly supported"


def outcomes(golds: dict, ref: dict, scores: dict, frozen: dict) -> dict:
    shift = {r: {t: ee.spearman(ref[t], golds[r][t]) for t in TARGETS} for r in REGIMES}
    side = {}
    for r in REGIMES:
        recs = c4.rank_recs(scores, golds[r])
        for e in EST:
            rs = [x for x in recs if x["estimator"] == e]
            rho_t = {t: st.mean(x["rho"] for x in rs if x["group"] == t) for t in TARGETS}
            side[r, e] = {"recs": rs, "rho_t": rho_t,
                          "gap_t": {t: frozen[t][e]["frozen"] - rho_t[t] for t in TARGETS}}
    vals = {"shift": shift, **{f"gap_{e}": {r: side[r, e]["gap_t"] for r in REGIMES} for e in EST}}
    bad = [(q, r, t) for q in QUANTS for r in REGIMES for t in TARGETS
           if not math.isfinite(vals[q][r][t])]
    if bad:
        sys.exit(f"ABORT: undefined rank correlations (a constant ranking) at {bad[:5]}")
    diffs = {(lab, q): summarize([{"group": t, "d": vals[q][a][t] - vals[q][b][t]}
                                  for t in TARGETS], "d")
             for lab, a, b in (*RULE_PAIRS, *LPFT_PAIRS) for q in QUANTS}
    best = {r: {t: c4.tops(golds[r][t]) for t in TARGETS} for r in REGIMES}
    return {"vals": vals, "side": side, "diffs": diffs, "best": best,
            "mean_auc": {r: {t: st.mean(golds[r][t].values()) for t in TARGETS} for r in REGIMES},
            "rho_frozen": {e: st.mean(frozen[t][e]["frozen"] for t in TARGETS) for e in EST},
            "verdicts": {q: verdict([diffs[lab, q] for lab, _, _ in RULE_PAIRS], PREDICTED[q])
                         for q in QUANTS}}


def differs(res: dict, r: str) -> list[str]:
    return [t for t in TARGETS if res["best"][r][t] != res["best"]["full3"][t]]


def mean_t(d: dict) -> float:
    return st.mean(d[t] for t in TARGETS)


def report(res: dict, head: list[str]) -> list[str]:
    vals, side = res["vals"], res["side"]
    L = [*head, "", "## Outcome 1: shift, estimator-free", "",
         "Spearman correlation between the 12.10 R0 reference and the gold of each regime, per "
         "target, then the mean over targets. Lower means a larger shift.", "",
         "| regime | mean over targets | " + " | ".join(TARGETS) + " |",
         "|---|---|" + "---|" * len(TARGETS)]
    L += [f"| {LABEL[r]} | {pb.q(mean_t(vals['shift'][r]), RHO, True)} | "
          + " | ".join(pb.q(vals["shift"][r][t], RHO, True) for t in TARGETS) + " |"
          for r in REGIMES]

    L += ["", "## Outcome 2: estimators against the gold of each regime", "",
          "rho_tuned: mean of the 21 rankings' Spearman correlations with the gold (estimator "
          "seeds 42, 1, 2); rho_frozen per target from frozen_gold_cells.tsv as 14.2; gap: "
          "rho_frozen minus the target's mean rho_tuned, mean over targets; top-1 and regret "
          "over the 21 rankings.", "",
          "| regime | estimator | rho_tuned | rho_frozen | gap | top-1 | regret |",
          "|---|---|---|---|---|---|---|"]
    for r in REGIMES:
        for e in EST:
            rs = side[r, e]["recs"]
            L.append(f"| {LABEL[r]} | {e} | {pb.q(st.mean(x['rho'] for x in rs), RHO, True)} | "
                     f"{pb.q(res['rho_frozen'][e], RHO, True)} | "
                     f"{pb.q(mean_t(side[r, e]['gap_t']), RHO, True)} | {pb.frac(rs, 'top1')} | "
                     f"{pb.q(st.mean(x['regret'] for x in rs), AUC)} |")

    L += ["", "## Outcome 3: paired differences over targets", "",
          "Per target, the regime difference of the shift correlation and of each estimator's "
          "gap; value [equal-tail 95% cluster-bootstrap interval over the 7 targets]; "
          "leave-one-target-out range. Predicted direction: shift correlation lower (negative), "
          "gap larger (positive).", "",
          "| comparison | quantity | predicted | value [95% CI]; range | resamples dropped |",
          "|---|---|---|---|---|"]
    for lab, _, _ in (*RULE_PAIRS, *LPFT_PAIRS):
        for q in QUANTS:
            s = res["diffs"][lab, q]
            L.append(f"| {lab} | {q} | {'negative' if PREDICTED[q] < 0 else 'positive'} | "
                     f"{pb.cell(s, RHO, True)} | {s['dropped']} |")

    L += ["", "## Reading rule (design; B minus P and F minus B, F at seeds 42, 1, 2)", "",
          "Supported: both differences in the predicted direction with intervals wholly on that "
          "side of zero. Partly supported: both point estimates in the predicted direction, at "
          "least one interval includes zero (inconclusive). Not supported: either point estimate "
          "in the opposite direction; a point estimate of exactly zero counts as not in the "
          f"predicted direction, and so does one within {RHO_TOL} of zero (floating-point "
          "residue of an exact zero); interval ends are compared the same way.", ""]
    for q in QUANTS:
        parts = "; ".join(f"{lab} {pb.cell(res['diffs'][lab, q], RHO, True)}"
                          for lab, _, _ in RULE_PAIRS)
        L.append(f"- {q}: {res['verdicts'][q]} ({parts}).")
    L.append("- LP-FT: F minus LP-FT and LP-FT minus P are reported in Outcome 3 without a rule.")

    L += ["", "## Outcome 4: descriptive", "",
          "Mean test AUC over the 7 sources per target (the regime's gold), then over targets; "
          "targets whose best source differs from F's (seeds 42, 1, 2; tied tops compared as "
          "sets).", "",
          "| regime | mean test AUC | " + " | ".join(TARGETS) + " | best differs from F |",
          "|---|---|" + "---|" * len(TARGETS) + "---|"]
    for r in REGIMES:
        dt = differs(res, r)
        L.append(f"| {LABEL[r]} | {pb.q(mean_t(res['mean_auc'][r]), AUC)} | "
                 + " | ".join(pb.q(res["mean_auc"][r][t], AUC) for t in TARGETS)
                 + f" | {len(dt)}/{len(TARGETS)}" + (f" ({', '.join(dt)})" if dt else "") + " |")
    L += ["", "| target | " + " | ".join(f"{LABEL[r]} best" for r in REGIMES) + " |",
          "|---|" + "---|" * len(REGIMES)]
    L += [f"| {t} | " + " | ".join(", ".join(map(short, res["best"][r][t])) for r in REGIMES)
          + " |" for t in TARGETS]
    L += ["", "Vision subset: not covered here (after C6, a later section per the design)."]
    return L


def run_rows(runs: dict, per_seed: dict) -> list[dict]:
    rows = []
    for r in RUN_REGIMES:
        for t in TARGETS:
            for c in SOURCES:
                for s in SEEDS:
                    x = runs[r][t][c][s]
                    rows.append({"regime": r, "target": t, "source": short(c), "seed": s,
                                 "test_auc": x["test_auc"], "best_val_auc": x["val"],
                                 "best_epoch": x["best_epoch"], "trained": x["trained"],
                                 "wall_seconds": x["wall_seconds"], "log": x["log"],
                                 "log_md5": x["md5"]})
    rows += [{"regime": "full", "target": t, "source": short(c), "seed": s,
              "test_auc": per_seed[t][c][s], "log": "executions.tsv"}
             for t in TARGETS for c in SOURCES for s in sorted(per_seed[t][c])]
    return rows


def target_rows(res: dict) -> list[dict]:
    rows = []
    for r in REGIMES:
        for t in TARGETS:
            row = {"regime": r, "target": t, "mean_auc": res["mean_auc"][r][t],
                   "best": " ".join(map(short, res["best"][r][t])),
                   "best_differs_from_F": int(t in differs(res, r)),
                   "shift_rho": res["vals"]["shift"][r][t]}
            for e in EST:
                sd = res["side"][r, e]
                rs = [x for x in sd["recs"] if x["group"] == t]
                row |= {f"{e}_rho_tuned": sd["rho_t"][t], f"{e}_gap": sd["gap_t"][t],
                        f"{e}_top1": sum(x["top1"] for x in rs),
                        f"{e}_regret": st.mean(x["regret"] for x in rs)}
            rows.append(row)
    return rows


def summary_rows(res: dict) -> list[dict]:
    rows = []
    rule = [lab for lab, _, _ in RULE_PAIRS]

    def put(sec: str, what: str, q: str, value, s: dict | None = None, pred: str = "") -> None:
        rows.append({"section": sec, "regime_or_comparison": what, "quantity": q, "value": value,
                     **{k: "" if s is None else s[k] for k in ("lo", "hi", "loo_lo", "loo_hi",
                                                               "units", "n", "dropped")},
                     "predicted": pred,
                     "verdict": res["verdicts"][q] if sec == "outcome3" and what in rule else ""})

    for r in REGIMES:
        put("outcome1", r, "shift", mean_t(res["vals"]["shift"][r]))
        for e in EST:
            rs = res["side"][r, e]["recs"]
            put("outcome2", r, f"{e}_rho_tuned", st.mean(x["rho"] for x in rs))
            put("outcome2", r, f"{e}_rho_frozen", res["rho_frozen"][e])
            put("outcome2", r, f"{e}_gap", mean_t(res["side"][r, e]["gap_t"]))
            put("outcome2", r, f"{e}_top1", pb.frac(rs, "top1"))
            put("outcome2", r, f"{e}_regret", st.mean(x["regret"] for x in rs))
        put("outcome4", r, "mean_auc", mean_t(res["mean_auc"][r]))
        put("outcome4", r, "best_differs_from_F", f"{len(differs(res, r))}/{len(TARGETS)}")
    for lab, _, _ in (*RULE_PAIRS, *LPFT_PAIRS):
        for q in QUANTS:
            s = res["diffs"][lab, q]
            put("outcome3", lab, q, s["value"], s, "negative" if PREDICTED[q] < 0 else "positive")
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="C5 knowledge tracing: Outcomes 1 to 4 and the "
                                             "reading rule of the design")
    ap.add_argument("--c5-logdir", required=True,
                    help="folder holding c5_<regime>_<target>_from<source>_n3000_seed<s>_<job>.log")
    ap.add_argument("--executions", required=True, help="benchmark_final/executions.tsv")
    ap.add_argument("--frozen-cells", required=True, help="benchmark_final/frozen_gold_cells.tsv")
    ap.add_argument("--frozen-kt", nargs="+", required=True, help="frozen_gold_kt_<target>.jsonl")
    ap.add_argument("--layers", nargs="+", required=True, help="tg1_layerdiag7_kt_<target>.jsonl")
    ap.add_argument("--out", required=True,
                    help="stem: <stem>_report.md, _runs.tsv, _targets.tsv, _summary.tsv")
    ap.add_argument("--no-pin", action="store_true",
                    help="tests only: skip the code and input pins and the RESULTS.md checks")
    a = ap.parse_args(argv)
    pinned = not a.no_pin
    out = Path(a.out)
    paths = {k: out.with_name(out.name + k) for k in OUTS}
    if any(p.exists() for p in paths.values()):
        sys.exit(f"ABORT: an output of {out} exists; give a new --out")
    if pinned:
        check_code()
        for p, k in ((a.executions, "executions"), (a.frozen_cells, "frozen_cells")):
            if md5(p) != pb.PINNED[k]:
                sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {pb.PINNED[k]}")

    full3, gold6, per_seed = full_gold(a.executions)
    scores, _ = c1.load_scores(a.layers, pinned)
    fz, _ = d6.load_frozen(a.frozen_kt, pinned)
    ref = d6.seed_mean(fz)
    frozen = c4.frozen_rhos(a.frozen_cells)
    ref6 = check_reference(ref, gold6, oracle_rhos(a.frozen_cells))
    done = check_recorded(scores, gold6, frozen, ref6) if pinned else []
    runs = load_c5(a.c5_logdir)
    golds = {**{r: {t: {c: st.mean(runs[r][t][c][s]["test_auc"] for s in SEEDS)
                        for c in SOURCES} for t in TARGETS} for r in RUN_REGIMES},
             "full3": full3, "full6": gold6}
    res = outcomes(golds, ref, scores, frozen)

    recipe = ", ".join(f"{k} {v}" for k, v in g.RECIPE.items() if k != "seed")
    head = ["# C5: the frozen-to-fine-tuned gap by adaptation regime, knowledge tracing", "",
            f"Design {DESIGN[0]} ({DESIGN[1]}, committed before any C5 code or run). Evidence "
            "class: pre-specified. " + ("Code and inputs pinned; recorded numbers reproduced."
                                        if pinned else
                                        "TEST MODE (--no-pin): no code or input pins, no "
                                        "RESULTS.md checks."),
            f"Runs: {N_RUNS} C5 logs ({', '.join(RUN_REGIMES)} x {len(TARGETS)} targets x "
            f"{len(SOURCES)} sources x seeds {', '.join(map(str, SEEDS))}), one per run and none "
            "outside the grid; each has one c5 settings line with the recipe ("
            f"{recipe}), its regime, target and source encoder, one c5 result line naming the "
            f"run, {g.EPOCHS} epoch lines ({g.LP_EPOCHS} lp_epoch lines first for LP-FT) with "
            "finite values, frozen tensors checked unchanged, no traceback, and a full-precision "
            f"test AUC within {AUC_LOG_TOL} of its 4-decimal log line.",
            "Gold of a regime: per target and source, the mean test AUC over seeds "
            f"{', '.join(map(str, SEEDS))}. F: the recorded Track B N=3000 runs of executions.tsv "
            "at those seeds; the six-seed gold of 12.3 is shown next to it and does not enter the "
            "reading rule.",
            "Frozen reference: 12.10 R0 (frozen_linear, L2 1e-4), the mean frozen test AUC over "
            f"seeds {', '.join(map(str, SEEDS))}; against the six-seed gold it reproduces the "
            f"12.10 oracle rho of frozen_gold_cells.tsv on every target within {RHO_TOL}.",
            "Intervals: cluster bootstrap over the 7 targets, 20,000 resamples, random.Random(0), "
            "equal-tail 95% (analysis/intervals.py; RESULTS.md 15.9), then the leave-one-target-"
            "out range (paperB_stats.summarize). Means and correlations at full float precision, "
            "rounded once for display (half up).",
            *(["Reproduced: " + "; ".join(done) + "."] if done else []),
            "Inputs: " + ", ".join(f"{Path(p).name} {md5(p)}" for p in
                                   [a.executions, a.frozen_cells, *a.frozen_kt, *a.layers]) + ".",
            "Code: " + ", ".join(f"{Path(r).name} {md5(ROOT / r)}"
                                 for r in (DESIGN[0], *MODULES)) + "."]
    L = report(res, head)
    sums = {}
    for k, rows in (("_runs.tsv", run_rows(runs, per_seed)), ("_targets.tsv", target_rows(res)),
                    ("_summary.tsv", summary_rows(res))):
        sums[k] = d6.write_tsv(paths[k], rows)
        print(f"wrote {paths[k].name} md5 {sums[k]}")
    L += ["", "Files: " + ", ".join(f"{paths[k].name} {sums[k]}" for k in sums) + "."]
    text = "\n".join(L) + "\n"
    if chr(0x2014) in text:
        sys.exit("ABORT: em dash in the report")
    paths["_report.md"].write_text(text)
    print(text)
    print(f"wrote {paths['_report.md'].name} md5 {md5(paths['_report.md'])}")


if __name__ == "__main__":
    main()
