from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from analysis import paperB_c6_vision as pv
from scripts.c6_extract import HETERO, REPO, md5
from scripts.c6_finetune import SEEDS

CODE = {"docs/paperB_c5_adaptation_regimes_design.md": "eb8f232fc096b22c42421839869e5788",
        "docs/paperB_c5_vision_amendment1.md": "ff689d52efd9864e0a9dca4d2d96abcd",
        "scripts/c5_vision.py": "ac64e41ecab1e4ee8db98ed67ffdf608",
        "analysis/paperB_c6_vision.py": "78e40705383c134c0124ff3aef0dcf02"}
TARGETS = ("cifar100", "eurosat")
RUN_REGIMES = ("block", "lpft")
REGIMES = ("probe", "block", "lpft", "full")
LABEL = {"probe": "P (frozen reference)", "block": "B (last block)", "lpft": "LP-FT",
         "full": "F (C6 gold)"}
GOLDS = ("mean", *SEEDS)
QUANTS = (("shift", "rho_ref", -1), ("gap hscore", "hscore_gap", 1),
          ("gap logme", "logme_gap", 1))
RULE_PAIRS = (("B minus P", "block", "probe"), ("F minus B", "full", "block"))
OTHER_PAIRS = (("F minus LP-FT", "full", "lpft"), ("LP-FT minus P", "lpft", "probe"))
TOL = 1e-12
RECORDED = {("cifar100", "rho_ref"): "0.8741", ("eurosat", "rho_ref"): "0.7123",
            ("cifar100", "hscore_gap"): "+0.0350", ("eurosat", "hscore_gap"): "+0.4110",
            ("cifar100", "logme_gap"): "-0.0140", ("eurosat", "logme_gap"): "+0.3516"}
OUTS = ("_report.md", ".tsv")


def check_code() -> None:
    for rel, want in CODE.items():
        got = md5(REPO / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")
    pv.check_code(REPO)


def load_c5(root: Path, rates: dict, heads: dict, script_md5: str | None,
            models: tuple = HETERO) -> dict:
    stray = sorted(str(p) for pat in ("*.part.json", "*.part.npz", "*.error.txt")
                   for p in root.rglob(pat))
    if stray:
        sys.exit(f"ABORT: {len(stray)} unfinished or failed run files, first {stray[0]}")
    runs = {}
    for p in sorted(root.rglob("seed*.json")):
        r = json.loads(p.read_text())
        key = (r["regime"], r["target"], r["model"], int(r["seed"]))
        if p != root / r["regime"] / r["target"] / r["model"] / f"seed{r['seed']}.json":
            sys.exit(f"ABORT: {p} holds the record of {key}")
        npz = p.with_suffix(".npz")
        if md5(npz) != r["preds_md5"]:
            sys.exit(f"ABORT: {npz} md5 differs from the record's preds_md5")
        with np.load(npz) as z:
            for s in ("val", "test"):
                acc = 100.0 * float((z[f"{s}_preds"] == z[f"{s}_labels"]).mean())
                if acc != r[f"{s}_acc_pts"] or len(z[f"{s}_labels"]) != r[f"n_{s}"]:
                    sys.exit(f"ABORT: {p} {s} accuracy or count differs from its predictions")
        if script_md5 is not None and r["script_md5"] != script_md5:
            sys.exit(f"ABORT: {p} script_md5 {r['script_md5']}, expected {script_md5}")
        if float(r["lr"]) != rates[(r["target"], r["model"])]:
            sys.exit(f"ABORT: {p} rate {r['lr']}, the C6 gold chose "
                     f"{rates[(r['target'], r['model'])]}")
        if r["regime"] == "block" and not 0 < r["trainable_params"] < r["total_params"]:
            sys.exit(f"ABORT: {p} last-block run trains {r['trainable_params']} parameters")
        if r["regime"] == "lpft" and (r["trainable_params"] != r["total_params"]
                                      or r["readout_md5"] != heads.get((r["target"], r["model"]))):
            sys.exit(f"ABORT: {p} LP-FT run is not full or its readout md5 differs from the log")
        runs[key] = r
    want = {(g, t, m, s) for g in RUN_REGIMES for t in TARGETS for m in models for s in SEEDS}
    if set(runs) != want:
        miss, extra = sorted(want - set(runs)), sorted(set(runs) - want)
        sys.exit(f"ABORT: {len(runs)} records, expected {len(want)}; missing {len(miss)} "
                 f"({miss[:2]}), unexpected {len(extra)} ({extra[:2]})")
    return runs


def golds(frozen: dict, full: dict, c5: dict, models: tuple = HETERO) -> dict:
    out = {}
    for t in TARGETS:
        ref = {m: frozen[("hetero", t)][m]["ref"] for m in models}
        out[(t, "probe")] = {g: dict(ref) for g in GOLDS}
        out[(t, "full")] = {g: {m: full[(t, m)][g] for m in models} for g in GOLDS}
        for r in RUN_REGIMES:
            seed = {s: {m: c5[(r, t, m, s)]["test_acc_pts"] for m in models} for s in SEEDS}
            mean = {m: sum(seed[s][m] for s in SEEDS) / len(SEEDS) for m in models}
            out[(t, r)] = {"mean": mean, **seed}
    return out


def outcomes(frozen: dict, gold: dict, models: tuple = HETERO) -> dict:
    return {(t, r, g): pv.outcomes({m: frozen[("hetero", t)][m] for m in models}, gold[(t, r)][g],
                                   f"{t} {r} {g}")
            for t in TARGETS for r in REGIMES for g in GOLDS}


def check_recorded(res: dict) -> list[str]:
    bad = [f"{t} {k} {pv.q(res[(t, 'full', 'mean')][k], 4, k != 'rho_ref')} (14.14: {want})"
           for (t, k), want in RECORDED.items()
           if pv.q(res[(t, "full", "mean")][k], 4, k != "rho_ref") != want]
    if bad:
        sys.exit(f"ABORT: F rows do not reproduce RESULTS.md 14.14: {'; '.join(bad)}")
    return [f"{t} {k} {want}" for (t, k), want in RECORDED.items()]


def direction(d: float, sign: int) -> str:
    return "yes" if sign * d > TOL else "opposite" if sign * d < -TOL else "equal"


def directions(res: dict) -> list[dict]:
    rows = []
    for name, a, b in RULE_PAIRS + OTHER_PAIRS:
        rule = (name, a, b) in RULE_PAIRS
        for kind, key, sign in QUANTS:
            for t in TARGETS:
                d = {g: res[(t, a, g)][key] - res[(t, b, g)][key] for g in GOLDS}
                rows.append({"pair": name, "rule": rule, "kind": kind, "target": t,
                             "diff": d["mean"],
                             "mean": direction(d["mean"], sign) if rule else "",
                             "k": sum(direction(d[s], sign) == "yes" for s in SEEDS),
                             "seed_diffs": [d[s] for s in SEEDS]})
    return rows


def best(gold: dict) -> list[str]:
    top = max(gold.values())
    return sorted(m for m, v in gold.items() if v == top)


def report(res: dict, gold: dict, dirs: list[dict], c5: dict, head: list[str]) -> list[str]:
    q = pv.q
    L = head + ["", "## Outcome 1 and 2. Shift and estimator gaps per regime (mean gold)", "",
                "| target | regime | rho_ref | gap hscore | gap logme | reference regret | "
                "hscore regret | logme regret |", "|---|---|---|---|---|---|---|---|"]
    for t in TARGETS:
        for r in REGIMES:
            x = res[(t, r, "mean")]
            L.append(f"| {t} | {LABEL[r]} | {q(x['rho_ref'], 4)} | "
                     f"{q(x['hscore_gap'], 4, True)} | {q(x['logme_gap'], 4, True)} | "
                     f"{q(x['ref_regret'], 2)} | {q(x['hscore_regret'], 2)} | "
                     f"{q(x['logme_regret'], 2)} |")
    L += ["", "## Directions (descriptive; the C5 design's vision rule)", "",
          "Predicted: the shift correlation is lower and each gap higher for the deeper regime. "
          "A difference within 1e-12 of zero counts as equal. B minus P and F minus B carry the "
          "prediction; F minus LP-FT and LP-FT minus P are reported without one. Seeds: the "
          "same difference on the single-seed golds (P is the same in every seed).", "",
          "| pair | quantity | target | difference, mean gold | predicted direction | "
          "seeds in the predicted direction (k of 3) | single-seed differences |",
          "|---|---|---|---|---|---|---|"]
    for d in dirs:
        L.append(f"| {d['pair']} | {d['kind']} | {d['target']} | {q(d['diff'], 4, True)} | "
                 f"{d['mean'] or 'no prediction'} | {d['k'] if d['rule'] else ''} | "
                 f"{', '.join(q(x, 4, True) for x in d['seed_diffs'])} |")
    L += ["", "Counts over the 2 targets (mean gold):", ""]
    for name, _, _ in RULE_PAIRS:
        for kind, _, _ in QUANTS:
            k = sum(d["mean"] == "yes" for d in dirs if d["pair"] == name and d["kind"] == kind)
            L.append(f"- {name}, {kind}: predicted direction on {k} of {len(TARGETS)} targets.")
    L += ["", "## Accuracy by regime and best candidate", "",
          "| target | regime | mean test accuracy over models | best candidate | same as F's |",
          "|---|---|---|---|---|"]
    for t in TARGETS:
        fb = best(gold[(t, "full")]["mean"])
        for r in REGIMES:
            g = gold[(t, r)]["mean"]
            b = best(g)
            L.append(f"| {t} | {LABEL[r]} | {q(sum(g.values()) / len(g), 2)} | {', '.join(b)} | "
                     f"{'yes' if b == fb else 'no'} |")
    nf = sum(r["nonfinite_losses"] > 0 for r in c5.values())
    gaps = [abs(r["init_val_acc_pts"] - r["ref_val_acc_pts"]) for r in c5.values()
            if r["regime"] == "lpft"]
    L += ["", "## Run checks", "",
          f"- C5 vision runs: {len(c5)}; with a non-finite loss: {nf}; LP-FT start accuracy "
          f"within {q(max(gaps), 2)} points of the frozen reference validation accuracy (largest "
          f"of {len(gaps)}); last-block runs with frozen tensors checked unchanged: "
          f"{sum(r['regime'] == 'block' and r['frozen_checked'] > 0 for r in c5.values())}."]
    return L


def tsv_rows(res: dict) -> list[dict]:
    keys = ("rho_ref", "ref_regret", "hscore_rho_tuned", "hscore_gap", "hscore_regret",
            "logme_rho_tuned", "logme_gap", "logme_regret")
    return [{"target": t, "regime": r, "gold": g, **{k: repr(res[(t, r, g)][k]) for k in keys}}
            for t in TARGETS for r in REGIMES for g in GOLDS]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c6-runs", required=True, help="the C6 runs folder (828 records)")
    ap.add_argument("--frozen", required=True, help="folder of the C6 c6_frozen_*.tsv files")
    ap.add_argument("--runs", required=True, help="the C5 vision runs folder")
    ap.add_argument("--readouts", required=True, help="the C5 vision readouts folder")
    ap.add_argument("--out", required=True, help="output stem")
    a = ap.parse_args(argv)
    outs = [Path(f"{a.out}{s}") for s in OUTS]
    for p in outs:
        if p.exists():
            sys.exit(f"ABORT: {p} exists; choose a new --out")
    check_code()
    runs6 = pv.load_runs(Path(a.c6_runs))
    frozen = pv.load_frozen(Path(a.frozen), True)
    full = {(t, m): pv.gold_cell(runs6, t, m, "hetero") for t in TARGETS for m in HETERO}
    rates = {k: v["lr"] for k, v in full.items()}
    log = Path(a.readouts) / "readout_log.jsonl"
    if not log.is_file():
        sys.exit(f"ABORT: {log} missing")
    heads = {(r["target"], r["model"]): r["md5"]
             for r in map(json.loads, log.read_text().splitlines())}
    c5 = load_c5(Path(a.runs), rates, heads, CODE["scripts/c5_vision.py"])
    gold = golds(frozen, full, c5)
    res = outcomes(frozen, gold)
    repro = check_recorded(res)
    dirs = directions(res)
    inputs = {rel: md5(REPO / rel) for rel in CODE} | {"readout_log.jsonl": md5(log)}
    head = ["# C5 vision subset: adaptation regimes on the heterogeneous zoo", "",
            "Design docs/paperB_c5_adaptation_regimes_design.md (pre-specified) and its amendment "
            "docs/paperB_c5_vision_amendment1.md (fixed after RESULTS.md 14.14 and 14.16, before "
            "any vision run). Golds: P the C6 frozen logistic reference test accuracy; F the C6 "
            "gold (rate by mean validation accuracy, mean test accuracy over seeds 42, 1, 2); B "
            "and LP-FT the mean test accuracy over seeds 42, 1, 2 at F's rate. Outcomes from "
            "analysis/paperB_c6_vision.py outcomes(); Spearman with average ranks; a rank-1 tie "
            "in any selector stops the script. Two targets: descriptive.", "",
            "## Settings and inputs", "",
            f"- Targets {', '.join(TARGETS)}; {len(HETERO)} heterogeneous models; regimes "
            f"{', '.join(LABEL[r] for r in REGIMES)}; seeds {', '.join(map(str, SEEDS))}.",
            f"- C6 records: {len(runs6)} (checked by paperB_c6_vision.load_runs); C5 vision "
            f"records: {len(c5)}, accuracy recomputed from the saved predictions and equal in "
            "all, rate equal to the C6 gold's in all, LP-FT readout md5 equal to the log in all.",
            f"- F rows reproduce RESULTS.md 14.14: {', '.join(repro)}.",
            f"- Command: {' '.join(sys.argv)}", "- Input md5s:"]
    head += [f"  - {k}: {v}" for k, v in sorted(inputs.items())]
    rows = tsv_rows(res)
    outs[1].parent.mkdir(parents=True, exist_ok=True)
    with outs[1].open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    L = report(res, gold, dirs, c5, head) + ["", f"Table: {outs[1].name} md5 {md5(outs[1])}."]
    outs[0].write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"report md5 {md5(outs[0])}")


if __name__ == "__main__":
    main()
