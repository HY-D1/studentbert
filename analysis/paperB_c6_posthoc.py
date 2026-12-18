from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

from analysis import paperB_c6_vision as c6

CODE = {"analysis/paperB_c6_vision.py": "78e40705383c134c0124ff3aef0dcf02"}
GOLD_MD5 = "b5bdd82cc27c71dd81628bf9d213e63d"
DROP = "convnextv2_base.fcmae"
TITLE = "# C6 post-hoc diagnostics (not pre-specified)"


def load_gold(p: Path, pin: bool) -> dict:
    if pin and c6.md5(p) != GOLD_MD5:
        sys.exit(f"ABORT: {p} md5 {c6.md5(p)}, expected {GOLD_MD5}")
    rows = list(csv.DictReader(p.read_text().splitlines(), delimiter="\t"))
    golds = {}
    for r in rows:
        g = {s: float(r[f"gold_seed{s}"]) for s in c6.SEEDS}
        mean = sum(g[s] for s in c6.SEEDS) / len(c6.SEEDS)
        if mean != float(r["gold_mean"]):
            sys.exit(f"ABORT: {p} {r['zoo']} {r['target']} {r['model']} gold_mean is not the seed mean")
        golds[(r["zoo"], r["target"], r["model"])] = {"mean": mean, **g}
    want = {(z, t, m) for z, ms in c6.ZOOS.items() for t in c6.TARGETS for m in ms}
    if len(rows) != len(want) or set(golds) != want:
        sys.exit(f"ABORT: {p} holds {len(rows)} rows, expected one per model and target ({len(want)})")
    return golds


def results(frozen: dict, golds: dict, drop: tuple[str, ...] = ()) -> dict:
    return {(z, t, g): c6.outcomes({m: v for m, v in frozen[(z, t)].items() if m not in drop},
                                   {m: golds[(z, t, m)][g] for m in ms if m not in drop},
                                   f"{z} {t} gold {g}")
            for z, ms in c6.ZOOS.items() for t in c6.TARGETS for g in c6.GOLDS}


def spread(golds: dict, z: str, t: str) -> dict:
    ms = c6.ZOOS[z]
    means = sorted((golds[(z, t, m)]["mean"] for m in ms), reverse=True)
    seed_sd = st.mean(st.stdev([golds[(z, t, m)][s] for s in c6.SEEDS]) for m in ms)
    across = st.pstdev(means)
    return {"low": means[-1], "high": means[0], "range": means[0] - means[-1], "across": across,
            "top_gap": means[0] - means[1],
            "seed_sd": seed_sd, "ratio": seed_sd / across}


def seed_range(res: dict, z: str, t: str, key: str, places: int, sign: bool) -> str:
    v = [res[(z, t, s)][key] for s in c6.SEEDS]
    return (f"{c6.q(res[(z, t, 'mean')][key], places, sign)} ({c6.q(min(v), places, sign)} to "
            f"{c6.q(max(v), places, sign)})")


def report(frozen: dict, golds: dict, inputs: dict) -> list[str]:
    full, cut = results(frozen, golds), results(frozen, golds, (DROP,))
    L = [TITLE, "",
         "Post hoc: written after the C6 analysis (analysis/paperB_c6_vision.py) was run and read. "
         "It changes no rule and no result of docs/paperB_c6_vision_design.md; every number here is "
         "descriptive. Definitions of rho_ref, gap, top-1, regret and the reading rule are those of "
         "analysis/paperB_c6_vision.py (outcomes(), holds(), comparisons(), reading()).", "",
         "## Inputs", ""]
    L += [f"- {k}: {v}" for k, v in sorted(inputs.items())]

    L += ["", f"## 1. Heterogeneous zoo without {DROP} (11 models)", "",
          f"{DROP} is the one model whose CIFAR-100 gold is far below its frozen reference (section "
          "3). Mean gold, with the single-seed range in parentheses. The standard zoo is unchanged.", "",
          "| target | rho_ref, 12 models | rho_ref, 11 models | hscore gap, 12 | hscore gap, 11 | "
          "logme gap, 12 | logme gap, 11 |", "|---|---|---|---|---|---|---|"]
    for t in c6.TARGETS:
        L.append(f"| {t} | {seed_range(full, 'hetero', t, 'rho_ref', 4, False)} | "
                 f"{seed_range(cut, 'hetero', t, 'rho_ref', 4, False)} | "
                 f"{seed_range(full, 'hetero', t, 'hscore_gap', 4, True)} | "
                 f"{seed_range(cut, 'hetero', t, 'hscore_gap', 4, True)} | "
                 f"{seed_range(full, 'hetero', t, 'logme_gap', 4, True)} | "
                 f"{seed_range(cut, 'hetero', t, 'logme_gap', 4, True)} |")
    L.append("")
    for label, res in (("12 models", full), ("11 models", cut)):
        comp = c6.comparisons(res)
        for name in ("H1", "H2 hetero"):
            word, ns, ng, no = c6.reading(comp[name])
            L.append(f"- {name}, {label}: {word} (shift {ns}/4, gap {ng}/8, opposite shift {no}/4).")

    L += ["", "## 2. Seed spread against the spread of the gold across models", "",
          "Lowest, highest, range and SD across models use the mean gold of each model (SD across "
          "models is the population SD); best minus second is the lead of the best model; mean seed "
          "SD is the sample SD of the 3 single-seed golds of a model, averaged over the zoo's "
          "models; ratio is mean seed SD divided by the SD across models. Accuracy points.", "",
          "| zoo | target | lowest | highest | range | SD across models | best minus second | "
          "mean seed SD | ratio |",
          "|---|---|---|---|---|---|---|---|---|"]
    for z in c6.ZOOS:
        for t in c6.TARGETS:
            s = spread(golds, z, t)
            L.append(f"| {z} | {t} | {c6.q(s['low'], 2)} | {c6.q(s['high'], 2)} | "
                     f"{c6.q(s['range'], 2)} | {c6.q(s['across'], 2)} | "
                     f"{c6.q(s['top_gap'], 2)} | {c6.q(s['seed_sd'], 2)} | {c6.q(s['ratio'], 2)} |")

    L += ["", "## 3. Fine-tuned gold below the frozen reference", "",
          "| zoo | target | models (mean gold against frozen reference test accuracy) |",
          "|---|---|---|"]
    n = 0
    for z, ms in c6.ZOOS.items():
        for t in c6.TARGETS:
            below = [m for m in ms if golds[(z, t, m)]["mean"] < frozen[(z, t)][m]["ref"]]
            n += len(below)
            txt = "; ".join(f"{m} {c6.q(golds[(z, t, m)]['mean'], 2)} against "
                            f"{c6.q(frozen[(z, t)][m]['ref'], 2)}" for m in below) or "none"
            L.append(f"| {z} | {t} | {txt} |")
    L += ["", f"Models below their frozen reference: {n} of {len(golds)}."]

    est = [(z, t, s, e) for z in c6.ZOOS for t in c6.TARGETS for s in c6.SEEDS
           for e in c6.ESTIMATORS]
    pos = [k for k in est if full[k[:3]][f"{k[3]}_est"] > 0]
    L += ["", "## 4. Estimation part on single-seed golds", "",
          "Estimation part as in outcome 4 (estimator regret minus the regret of the frozen reference "
          "pick), computed on each single-seed gold.", "",
          f"Single-seed rows with a positive estimation part: {len(pos)} of {len(est)}"
          + (": " + "; ".join(f"{z} {t} seed {s} {e}" for z, t, s, e in pos) if pos else "") + "."]
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, help="paperB_c6_vision_gold.tsv")
    ap.add_argument("--frozen", required=True, help="folder with the 8 c6_frozen_<zoo>_<target>.tsv")
    ap.add_argument("--out", required=True, help="report path; an existing file is refused")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; use a new --out")
    if not a.no_pin:
        for rel, want in CODE.items():
            got = c6.md5(c6.REPO / rel)
            if got != want:
                sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")
        c6.check_code(c6.REPO)
    frozen = c6.load_frozen(Path(a.frozen), not a.no_pin)
    golds = load_gold(Path(a.gold), not a.no_pin)
    inputs = {**{rel: c6.md5(c6.REPO / rel) for rel in (*CODE, "analysis/paperB_c6_posthoc.py")},
              "paperB_c6_vision_gold.tsv": c6.md5(a.gold),
              **{f"c6_frozen_{z}_{t}.tsv": c6.md5(Path(a.frozen) / f"c6_frozen_{z}_{t}.tsv")
                 for z in c6.ZOOS for t in c6.TARGETS}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report(frozen, golds, inputs)) + "\n")
    print(f"wrote {out} {c6.md5(out)}")


if __name__ == "__main__":
    main()
