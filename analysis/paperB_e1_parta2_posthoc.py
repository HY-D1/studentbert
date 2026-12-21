from __future__ import annotations

import argparse
import csv
import math
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from analysis import paperB_e1_parta2 as a2

pa = a2.pa
TABLE_MD5 = "ae426bc12d84bdc144b4f908ffc1a808"
CELLS_MD5 = "d6509aba1bf4683bea7ec029d579756f"
TITLE = "# E1 Part A2 post-hoc diagnostics (not pre-specified)"
NAMES = [n for k in a2.KS for n in (f"nleep_k{k}_kt_causal", f"nleep_ref_k{k}_kt_causal")]


def load(p: Path, want: str, pin: bool) -> list[dict]:
    pa.pinned(p, want, pin)
    with p.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def dmean(xs: list) -> Decimal:
    return sum(Decimal(repr(float(x))) for x in xs) / len(xs)


def fmt(x) -> str:
    d = x if isinstance(x, Decimal) else Decimal(repr(float(x)))
    return f"{d.quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP):+}"


def within(table: list[dict]) -> dict[int, list[float]]:
    want = {(t, f"s{s}") for t in a2.TARGETS for s in a2.SEEDS}
    encoders = {f"src:{t}" for t in a2.TARGETS}
    out = {}
    for k in a2.KS:
        groups: dict = {}
        for r in table:
            if r["check"] != "L2" or r["k"] != str(k):
                continue
            target, *cand, seed = r["case"].split(":")
            enc = ":".join(cand)
            if enc == "scratch":
                continue
            g = groups.setdefault((target, seed), {})
            if enc in g:
                sys.exit(f"ABORT: K={k}: {r['case']} appears twice")
            g[enc] = (float(r["ours"]), float(r["reference"]))
        if set(groups) != want or any(set(g) != encoders for g in groups.values()):
            sys.exit(f"ABORT: K={k}: the L2 rows do not form the 21 rankings of 7 encoders")
        out[k] = [pa.rho([o for o, _ in g.values()], [f for _, f in g.values()])
                  for g in groups.values()]
        if any(math.isnan(x) for x in out[k]):
            sys.exit(f"ABORT: K={k}: a ranking has no Spearman (constant scores)")
    return out


def judged(cells: list[dict], name: str) -> list[dict]:
    return [r for r in cells
            if r["estimator"] == name and r["track"] == "B" and r["view"] == "pretrained"]


def per_target(cells: list[dict]) -> dict[str, dict[str, Decimal]]:
    out = {}
    for name in NAMES:
        by_t: dict = {}
        for r in judged(cells, name):
            by_t.setdefault(r["target"], {})[r["seed"]] = r["rho"]
        n = len(judged(cells, name))
        if (set(by_t) != set(a2.TARGETS) or n != len(a2.TARGETS) * len(a2.SEEDS)
                or any(set(v) != {str(s) for s in a2.SEEDS} or "" in v.values()
                       for v in by_t.values())):
            sys.exit(f"ABORT: {name} lacks 3 judged rankings on each of the 7 targets")
        out[name] = {t: dmean(list(v.values())) for t, v in by_t.items()}
    for k in a2.KS:
        got = fmt(dmean([r["rho"] for r in judged(cells, f"nleep_k{k}_kt_causal")]))
        if got != a2.RECORDED_123[k][0]:
            sys.exit(f"ABORT: our NLEEP K={k} mean is {got}, 12.3 records "
                     f"{a2.RECORDED_123[k][0]}; not the 12.3 cells")
    return out


def report(table_p: Path, cells_p: Path, w: dict, pt: dict) -> list[str]:
    L = [TITLE, "",
         "Post hoc: written after the Part A2 report (analysis/paperB_e1_parta2.py) and its "
         "independent review were read; it changes no check, bar or verdict of Part A2. Inputs: "
         f"{table_p.name} {pa.md5(table_p)} and {cells_p.name} {pa.md5(cells_p)}. Spearman as "
         "analysis/paperB_e1_parta.py rho() computes it; means over full-precision values, "
         "rounded once.", "",
         "## Within-ranking agreement of our NLEEP and the reference (L2 rows)", "",
         "A ranking is one target at one seed (7 targets at seeds 42, 1 and 2) over the 7 "
         "encoders, scratch left out, as in the 12.3 rankings.", "",
         f"| K | rankings | mean Spearman | lowest | highest | below {pa.MIN_RHO} |",
         "|---|---|---|---|---|---|"]
    for k, v in w.items():
        L.append(f"| {k} | {len(v)} | {fmt(dmean(v))} | {fmt(min(v))} | {fmt(max(v))} | "
                 f"{sum(x < pa.MIN_RHO for x in v)} of {len(v)} |")
    L += ["", "## Mean Spearman per target (12.3 judging, pretrained view, 3 seeds each)", "",
          "| target | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
    for t in a2.TARGETS:
        L.append(f"| {t} | " + " | ".join(fmt(pt[n][t]) for n in NAMES) + " |")
    L.append("| targets with a mean below 0 | "
             + " | ".join(f"{sum(v < 0 for v in pt[n].values())} of {len(a2.TARGETS)}"
                          for n in NAMES) + " |")
    return L


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="benchmark_final/e1_parta/e1_parta_a2.tsv")
    ap.add_argument("--cells", default="benchmark_final/e1_parta/e1_parta_a2_eval_cells.tsv")
    ap.add_argument("--out", default="benchmark_final/e1_parta/e1_parta_a2_posthoc.md")
    ap.add_argument("--no-pin", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; choose a new --out")
    pin = not a.no_pin
    table_p, cells_p = Path(a.table), Path(a.cells)
    w = within(load(table_p, TABLE_MD5, pin))
    pt = per_target(load(cells_p, CELLS_MD5, pin))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report(table_p, cells_p, w, pt)) + "\n")
    print(f"wrote {out} md5 {pa.md5(out)}")


if __name__ == "__main__":
    main()
