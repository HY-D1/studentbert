from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis.build_transfer_benchmark import kendall_tau_b
from analysis.evaluate_estimators import spearman
from scripts.c6_extract import HETERO, REPO, STANDARD, TARGETS, md5
from scripts.c6_finetune import LRS, SEEDS
from src.rounding import round_half_up

CODE = {"docs/paperB_c6_vision_design.md": "1dfd7a9a1e64637f21b9ac53f50b0c19",
        "docs/paperB_c6_finetune_protocol.md": "85992c3e3c7bc74ba9cf0392f0cb5455",
        "docs/paperB_c6_amendment_bn_momentum.md": "f6142a4bf7299375d033ce56158830a7",
        "scripts/c6_finetune.py": "fb6e5c78eaef09be8754e08b8274d887",
        "scripts/c6_extract.py": "f7f34fdfe323a4ad196ef53c1873a63a",
        "scripts/c6_score.py": "4da39bbcda099dbc8bf311ba2658363c",
        "analysis/evaluate_estimators.py": "932d47edb25ee618c9af0b241e77eb22",
        "analysis/build_transfer_benchmark.py": "ca042b4d9df9b9c5ea73bb787ec95314",
        "src/rounding.py": "e1e87995288c37c6fe896e7fc2b28085"}
FROZEN_MD5 = {("hetero", "bloodmnist"): "75afefa37463cabd26800046b3b62fb6",
              ("hetero", "cifar100"): "f7d4074df8557e8a090776718d64b23b",
              ("hetero", "eurosat"): "2034d18e144a23cd6bcae116e5b4922d",
              ("hetero", "pets"): "2a4f91876ccbd5cb7b42aa1c259852c3",
              ("standard", "bloodmnist"): "8d48b66eb30503d6d5efd8a1276cb654",
              ("standard", "cifar100"): "063858014bc8df2df6a09d70fba9f771",
              ("standard", "eurosat"): "2591fd9eaacf8c762120c4e4124941fb",
              ("standard", "pets"): "92c15817d886738b49dfe55dd0bf493a"}
PUBLISHED_MD5: str | None = "9ed0efc5cc9c381bb906638eb4d26618"
GOLD_SCRIPT_MD5 = CODE["scripts/c6_finetune.py"]
ZOOS = {"standard": STANDARD, "hetero": HETERO}
NATURAL, SHIFTED = ("cifar100", "pets"), ("eurosat", "bloodmnist")
ESTIMATORS = ("hscore", "logme")
GOLDS = ("mean", *SEEDS)
PRE_AMENDMENT = {("cifar100", m, lr, 42)
                 for m, z in (("resnet152", "standard"), ("vit_base_patch14_dinov2.lvd142m", "hetero"),
                              ("convnext_base.fb_in1k", "hetero"))
                 for lr in LRS[z]}
REF_PREFIX = "val_acc_pts_C"


def check_code(repo: Path) -> None:
    for rel, want in CODE.items():
        got = md5(repo / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")


def q(x: float, places: int, sign: bool = False) -> str:
    s = str(round_half_up(x, places))
    return ("+" + s) if sign and not s.startswith("-") else s


def lrs(x: float) -> str:
    return f"{x:g}"


def load_runs(root: Path) -> dict:
    stray = sorted(str(p) for pat in ("*.part.json", "*.part.npz", "*.error.txt")
                   for p in root.rglob(pat))
    if stray:
        sys.exit(f"ABORT: {len(stray)} unfinished or failed run files, first {stray[0]}")
    runs = {}
    for p in sorted(root.rglob("lr*_seed*.json")):
        r = json.loads(p.read_text())
        key = (r["target"], r["model"], float(r["lr"]), int(r["seed"]))
        if p != root / r["target"] / r["model"] / f"lr{lrs(r['lr'])}_seed{r['seed']}.json":
            sys.exit(f"ABORT: {p} holds the record of {key}")
        if key in runs:
            sys.exit(f"ABORT: two records for {key}")
        npz = p.with_suffix(".npz")
        if md5(npz) != r["preds_md5"]:
            sys.exit(f"ABORT: {npz} md5 differs from the record's preds_md5")
        with np.load(npz) as z:
            for s in ("val", "test"):
                y = z[f"{s}_labels"]
                acc = 100.0 * float((z[f"{s}_preds"] == y).mean())
                if acc != r[f"{s}_acc_pts"] or len(y) != r[f"n_{s}"]:
                    sys.exit(f"ABORT: {p} {s} accuracy or count differs from its predictions")
        sm = r.get("script_md5")
        if key in PRE_AMENDMENT and sm is not None:
            sys.exit(f"ABORT: {p} is a kept pilot run but carries script_md5 {sm}")
        if key not in PRE_AMENDMENT and sm != GOLD_SCRIPT_MD5:
            sys.exit(f"ABORT: {p} script_md5 {sm}, expected {GOLD_SCRIPT_MD5}")
        runs[key] = {"val": r["val_acc_pts"], "test": r["test_acc_pts"], "zoo": r["zoo"],
                     "nonfinite": r["nonfinite_losses"], "n_val": r["n_val"],
                     "n_test": r["n_test"]}
    want = {(t, m, lr, s) for z, ms in ZOOS.items() for m in ms for t in TARGETS
            for lr in LRS[z] for s in SEEDS}
    if set(runs) != want:
        miss, extra = sorted(want - set(runs)), sorted(set(runs) - want)
        sys.exit(f"ABORT: {len(runs)} records, expected {len(want)}; missing {len(miss)} "
                 f"({miss[:2]}), unexpected {len(extra)} ({extra[:2]})")
    return runs


def load_frozen(folder: Path, pin: bool) -> dict:
    frozen = {}
    for z, ms in ZOOS.items():
        for t in TARGETS:
            p = folder / f"c6_frozen_{z}_{t}.tsv"
            if pin and md5(p) != FROZEN_MD5[(z, t)]:
                sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {FROZEN_MD5[(z, t)]}")
            rows = list(csv.DictReader(p.read_text().splitlines(), delimiter="\t"))
            names = [r["model"] for r in rows]
            if len(set(names)) != len(names) or set(names) != set(ms):
                sys.exit(f"ABORT: {p} models differ from the {z} zoo")
            cell = {}
            for r in rows:
                if (r["zoo"], r["target"]) != (z, t):
                    sys.exit(f"ABORT: {p} row {r['model']} is {r['zoo']} {r['target']}")
                val = {float(k[len(REF_PREFIX):]): float(v) for k, v in r.items()
                       if k.startswith(REF_PREFIX)}
                c = min(val, key=lambda x: (-val[x], x))
                if float(r["ref_C"]) != c or float(r["ref_val_acc_pts"]) != val[c]:
                    sys.exit(f"ABORT: {p} {r['model']} ref_C is not the validation argmax")
                cell[r["model"]] = {"ref": float(r["ref_test_acc_pts"]),
                                    "hscore": float(r["hscore"]), "logme": float(r["logme"]),
                                    "logme_converged": r["logme_converged"] == "True",
                                    "ref_converged": r["ref_converged"] == "True",
                                    "n_val": int(r["n_val"]), "n_test": int(r["n_test"])}
            frozen[(z, t)] = cell
    return frozen


def load_published(p: Path, pin: bool) -> list[dict]:
    if pin and (PUBLISHED_MD5 is None or md5(p) != PUBLISHED_MD5):
        sys.exit(f"ABORT: {p} md5 {md5(p)}, expected {PUBLISHED_MD5}")
    lines = [x for x in p.read_text().splitlines() if not x.startswith("#")]
    rows = list(csv.DictReader(lines, delimiter="\t"))
    seen = set()
    for r in rows:
        key = (r["model"], r["target"])
        if r["model"] not in STANDARD or r["target"] not in TARGETS or key in seen:
            sys.exit(f"ABORT: {p} row {key} is unknown or repeated")
        if not all(r[k].strip() for k in ("paper", "table", "page")):
            sys.exit(f"ABORT: {p} row {key} lacks paper, table or page")
        if not math.isfinite(float(r["acc_pts"])):
            sys.exit(f"ABORT: {p} row {key} accuracy {r['acc_pts']!r}")
        seen.add(key)
    return rows


def gold_cell(runs: dict, t: str, m: str, z: str) -> dict:
    val = {lr: sum(runs[(t, m, lr, s)]["val"] for s in SEEDS) / len(SEEDS) for lr in LRS[z]}
    lr = min(val, key=lambda x: (-val[x], x))
    test = {s: runs[(t, m, lr, s)]["test"] for s in SEEDS}
    return {"lr": lr, "val": val, "edge": lr in (min(LRS[z]), max(LRS[z])),
            "mean": sum(test[s] for s in SEEDS) / len(SEEDS), **test}


def pick(scores: dict, what: str) -> str:
    top = max(scores.values())
    tied = sorted(c for c, v in scores.items() if v == top)
    if len(tied) > 1:
        sys.exit(f"ABORT: rank-1 tie in {what} between {tied}; the design has no rule for it")
    return tied[0]


def rho(a: dict, b: dict, what: str) -> float:
    r = spearman(a, b)
    if math.isnan(r):
        sys.exit(f"ABORT: Spearman undefined (a constant ranking) in {what}")
    return r


def outcomes(cell: dict, gold: dict, what: str) -> dict:
    best = max(gold.values())
    rand = best - sum(gold.values()) / len(gold)
    if rand <= 0:
        sys.exit(f"ABORT: all golds equal in {what}, random regret is zero")
    ref = {m: v["ref"] for m, v in cell.items()}
    rp = pick(ref, f"{what} frozen reference")
    out = {"rho_ref": rho(ref, gold, what), "ref_pick": rp, "ref_top1": gold[rp] == best,
           "ref_regret": best - gold[rp], "rand_regret": rand}
    out["shift_norm"] = out["ref_regret"] / rand
    for e in ESTIMATORS:
        sc = {m: v[e] for m, v in cell.items()}
        p = pick(sc, f"{what} {e}")
        out[f"{e}_rho_frozen"] = rho(sc, ref, what)
        out[f"{e}_rho_tuned"] = rho(sc, gold, what)
        out[f"{e}_gap"] = out[f"{e}_rho_frozen"] - out[f"{e}_rho_tuned"]
        out[f"{e}_pick"], out[f"{e}_top1"] = p, gold[p] == best
        out[f"{e}_regret"] = best - gold[p]
        out[f"{e}_est"] = out[f"{e}_regret"] - out["ref_regret"]
        out[f"{e}_est_norm"] = out[f"{e}_est"] / rand
    return out


def holds(a: dict, b: dict) -> dict:
    up = sum(a[s] > b[s] for s in SEEDS)
    down = sum(a[s] < b[s] for s in SEEDS)
    return {"mean_ok": a["mean"] > b["mean"], "k": up, "holds": a["mean"] > b["mean"] and up >= 2,
            "opposite": a["mean"] < b["mean"] and down >= 2}


def comparisons(res: dict) -> dict[str, list[dict]]:
    def series(z: str, t: str, key: str, sign: int) -> dict:
        return {g: sign * res[(z, t, g)][key] for g in GOLDS}

    pairs = {"H1": [("hetero", t, "standard", t) for t in TARGETS]}
    for z in ZOOS:
        pairs[f"H2 {z}"] = [(z, s, z, n) for n in NATURAL for s in SHIFTED]
    out = {}
    for name, ps in pairs.items():
        rows = []
        for za, ta, zb, tb in ps:
            for kind, key, sign in [("shift", "rho_ref", -1)] + [
                    (f"gap {e}", f"{e}_gap", 1) for e in ESTIMATORS]:
                h = holds(series(za, ta, key, sign), series(zb, tb, key, sign))
                rows.append({"kind": kind, "a": f"{za} {ta}", "b": f"{zb} {tb}", **h})
        out[name] = rows
    return out


def reading(rows: list[dict]) -> tuple[str, int, int, int]:
    shift = [r for r in rows if r["kind"] == "shift"]
    gap = [r for r in rows if r["kind"] != "shift"]
    if len(shift) != 4 or len(gap) != 8:
        sys.exit(f"ABORT: {len(shift)} shift and {len(gap)} gap comparisons, expected 4 and 8")
    ns, ng, no = (sum(r["holds"] for r in shift), sum(r["holds"] for r in gap),
                  sum(r["opposite"] for r in shift))
    word = "Supported" if ns == 4 and ng >= 6 else "Contradicted" if no == 4 else "Mixed"
    return word, ns, ng, no


def published_tau(pub: list[dict], golds: dict) -> list[dict]:
    out = []
    for t in TARGETS:
        rows = {r["model"]: r for r in pub if r["target"] == t}
        if not rows:
            continue
        ms = sorted(rows)
        x = [golds[("standard", t, m)]["mean"] for m in ms]
        y = [float(rows[m]["acc_pts"]) for m in ms]
        out.append({"target": t, "n": len(ms), "tau_b": kendall_tau_b(x, y),
                    "sources": sorted({f"{r['paper']} {r['table']} p. {r['page']}"
                                       for r in rows.values()})})
    return out


def report(runs: dict, frozen: dict, golds: dict, res: dict, comp: dict, tau: list[dict],
           inputs: dict) -> list[str]:
    nf = sum(r["nonfinite"] > 0 for r in runs.values())
    fz = [v for c in frozen.values() for v in c.values()]
    L = ["# C6 vision benchmark: fine-tuned gold, shift and estimator gaps", "",
         "Design docs/paperB_c6_vision_design.md (pre-specified, committed before any C6 code or "
         "run), protocol docs/paperB_c6_finetune_protocol.md, BatchNorm amendment "
         "docs/paperB_c6_amendment_bn_momentum.md. Gold: the rate with the highest mean "
         "validation accuracy over seeds 42, 1, 2 (smaller rate on a tie), scored by the mean test "
         "accuracy at that rate, in accuracy points; single-seed golds are seed s at that rate. "
         "Frozen reference: logistic readout test accuracy. Spearman with average ranks; a rank-1 "
         "tie in any selector stops the script.", "",
         "## Settings and inputs", "",
         f"- Rates: standard {', '.join(map(lrs, LRS['standard']))}; heterogeneous "
         f"{', '.join(map(lrs, LRS['hetero']))}. Seeds {', '.join(map(str, SEEDS))}. Targets "
         f"{', '.join(TARGETS)} (natural {', '.join(NATURAL)}; shifted {', '.join(SHIFTED)}).",
         f"- Run records: {len(runs)}; accuracy recomputed from the saved predictions and equal in "
         f"all; prediction md5s equal the records; script md5 {GOLD_SCRIPT_MD5} in "
         f"{len(runs) - len(PRE_AMENDMENT)}, none in the {len(PRE_AMENDMENT)} kept pilot runs "
         f"(amendment); runs with a non-finite loss: {nf}.",
         f"- Frozen reference rule (validation argmax C, smaller on a tie) rechecked in {len(fz)} "
         f"rows; LogME not converged in {sum(not v['logme_converged'] for v in fz)}, reference "
         f"fit not converged in {sum(not v['ref_converged'] for v in fz)}.",
         f"- Command: {' '.join(sys.argv)}", "- Input md5s:"]
    L += [f"  - {k}: {v}" for k, v in sorted(inputs.items())]

    L += ["", "## Gold rates", "", "| zoo | target | rate counts | at a grid edge |",
          "|---|---|---|---|"]
    for z, ms in ZOOS.items():
        for t in TARGETS:
            cnt = {lr: sum(golds[(z, t, m)]["lr"] == lr for m in ms) for lr in LRS[z]}
            edge = sum(golds[(z, t, m)]["edge"] for m in ms)
            L.append(f"| {z} | {t} | {', '.join(f'{lrs(k)} x{v}' for k, v in cnt.items())} | "
                     f"{edge} of {len(ms)} |")

    L += ["", "## Outcome 1. Frozen-to-fine-tuned shift (oracle rho; lower is a larger shift)", "",
          "| zoo | target | rho_ref, mean gold | single-seed range | reference pick | top-1 | "
          "regret (points) | random-pick regret |", "|---|---|---|---|---|---|---|---|"]
    for z in ZOOS:
        for t in TARGETS:
            r = res[(z, t, "mean")]
            ss = [res[(z, t, s)]["rho_ref"] for s in SEEDS]
            L.append(f"| {z} | {t} | {q(r['rho_ref'], 4)} | {q(min(ss), 4)} to {q(max(ss), 4)} | "
                     f"{r['ref_pick']} | {'yes' if r['ref_top1'] else 'no'} | "
                     f"{q(r['ref_regret'], 2)} | {q(r['rand_regret'], 2)} |")

    L += ["", "## Outcome 2. Estimators against the frozen reference and the gold (mean gold)", "",
          "| zoo | target | estimator | rho_frozen | rho_tuned | gap (single-seed range) | pick | "
          "top-1 | regret |", "|---|---|---|---|---|---|---|---|---|"]
    for z in ZOOS:
        for t in TARGETS:
            r = res[(z, t, "mean")]
            for e in ESTIMATORS:
                ss = [res[(z, t, s)][f"{e}_gap"] for s in SEEDS]
                L.append(f"| {z} | {t} | {e} | {q(r[f'{e}_rho_frozen'], 4, True)} | "
                         f"{q(r[f'{e}_rho_tuned'], 4, True)} | {q(r[f'{e}_gap'], 4, True)} "
                         f"({q(min(ss), 4, True)} to {q(max(ss), 4, True)}) | {r[f'{e}_pick']} | "
                         f"{'yes' if r[f'{e}_top1'] else 'no'} | {q(r[f'{e}_regret'], 2)} |")

    L += ["", "## Outcome 3. Hypothesis comparisons", "",
          "A comparison holds if the predicted direction holds on the mean gold and in at least 2 "
          "of the 3 single-seed golds. Supported: 4 of 4 shift and at least 6 of 8 gap comparisons "
          "hold. Contradicted: the opposite direction holds in 4 of 4 shift comparisons. Mixed: "
          "anything else. A direction count, not a significance claim.", ""]
    for name, rows in comp.items():
        word, ns, ng, no = reading(rows)
        L += [f"### {name}: {word} (shift {ns}/4, gap {ng}/8, opposite shift {no}/4)", "",
              "| kind | larger expected | than | mean gold | seeds (k of 3) | holds | opposite |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {r['kind']} | {r['a']} | {r['b']} | {'yes' if r['mean_ok'] else 'no'} | "
              f"{r['k']} | {'yes' if r['holds'] else 'no'} | {'yes' if r['opposite'] else 'no'} |"
              for r in rows]
        L.append("")

    L += ["## Outcome 4. F1 vision bars (mean gold; definition of RESULTS.md 14.7)", "",
          "Shift part: regret of the frozen reference pick. Estimation part: estimator regret "
          "minus the shift part. Normalized: divided by the mean regret of a uniformly random "
          "pick on the same target. Parts rounded separately need not add to the rounded total.",
          "", "| zoo | target | estimator | shift | estimation | shift normalized | "
          "estimation normalized |", "|---|---|---|---|---|---|---|"]
    for z in ZOOS:
        for t in TARGETS:
            r = res[(z, t, "mean")]
            for e in ESTIMATORS:
                L.append(f"| {z} | {t} | {e} | {q(r['ref_regret'], 2)} | "
                         f"{q(r[f'{e}_est'], 2, True)} | {q(r['shift_norm'], 4)} | "
                         f"{q(r[f'{e}_est_norm'], 4, True)} |")

    L += ["", "## Outcome 5. Standard-zoo gold against published accuracies (descriptive)", "",
          "Kendall tau-b over the models both cover; recipes differ, so this is not a gate.", "",
          "| target | models | tau_b | sources |", "|---|---|---|---|"]
    L += [f"| {r['target']} | {r['n']} | {q(r['tau_b'], 4, True)} | {'; '.join(r['sources'])} |"
          for r in tau] or ["| none | 0 | | no published target overlaps |"]
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="the c6_finetune.py output folder")
    ap.add_argument("--frozen", required=True, help="folder with the 8 c6_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--published", required=True, help="pinned TSV of published accuracies")
    ap.add_argument("--out", required=True, help="output prefix; existing outputs are refused")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out = Path(a.out)
    paths = [out.with_name(out.name + s) for s in ("_report.md", ".tsv", "_gold.tsv")]
    if any(p.exists() for p in paths):
        sys.exit(f"ABORT: an output of {out} exists; use a new --out")
    if not a.no_pin:
        check_code(REPO)
    frozen = load_frozen(Path(a.frozen), not a.no_pin)
    pub = load_published(Path(a.published), not a.no_pin)
    runs = load_runs(Path(a.runs))
    for (t, m, _, _), r in runs.items():
        f = frozen[(r["zoo"], t)][m]
        if (f["n_val"], f["n_test"]) != (r["n_val"], r["n_test"]):
            sys.exit(f"ABORT: {t} {m} split sizes differ between the frozen table and the runs")
    golds = {(z, t, m): gold_cell(runs, t, m, z) for z, ms in ZOOS.items() for t in TARGETS
             for m in ms}
    res = {(z, t, g): outcomes(frozen[(z, t)], {m: golds[(z, t, m)][g] for m in ms},
                               f"{z} {t} gold {g}")
           for z, ms in ZOOS.items() for t in TARGETS for g in GOLDS}
    comp = comparisons(res)
    tau = published_tau(pub, golds)
    inputs = {**{rel: md5(REPO / rel) for rel in CODE},
              **{f"c6_frozen_{z}_{t}.tsv": md5(Path(a.frozen) / f"c6_frozen_{z}_{t}.tsv")
                 for z in ZOOS for t in TARGETS},
              "published": md5(a.published)}
    out.parent.mkdir(parents=True, exist_ok=True)
    paths[0].write_text("\n".join(report(runs, frozen, golds, res, comp, tau, inputs)) + "\n")
    rows = [{"zoo": z, "target": t, "gold": g, **r} for (z, t, g), r in res.items()]
    with paths[1].open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with paths[2].open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["zoo", "target", "model", "lr", "edge", "val_mean_rate1", "val_mean_rate2",
                    "val_mean_rate3", "gold_mean", *[f"gold_seed{s}" for s in SEEDS]])
        for (z, t, m), g in golds.items():
            w.writerow([z, t, m, lrs(g["lr"]), int(g["edge"]), *[repr(g["val"][x]) for x in LRS[z]],
                        repr(g["mean"]), *[repr(g[s]) for s in SEEDS]])
    for p in paths:
        print(f"wrote {p} {md5(p)}")
    for name, rs in comp.items():
        word, ns, ng, no = reading(rs)
        print(f"{name}: {word} (shift {ns}/4, gap {ng}/8, opposite shift {no}/4)")


if __name__ == "__main__":
    main()
