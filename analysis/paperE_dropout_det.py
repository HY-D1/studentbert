from __future__ import annotations

import argparse
import hashlib
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from analysis.intervals import boot_ci

PINNED = {"analysis/intervals.py": "967f98569941d0c66223244dd6698543"}
BOOTS = 20000
COLLAPSE = Decimal("0.5200")
SPREAD = Decimal("0.0435")
DET_LINE = "deterministic=True cublas=:4096:8"
TITLE = "# Paper E: dropout reproducibility under deterministic GPU settings"
B1_CONDS = ("scratch", "indomain", "ednet", "junyi")
B1_K = (5, 10, 20, 50)
B1_SEEDS = ("42", "1", "2")
B2_CELLS = (("scratch", 5), ("indomain", 5), ("scratch", 10), ("fromjunyi", 10))
B2_SEEDS = ("1", "2", "3", "4", "5", "6", "7", "42")
SRC81 = {"scratch": None, "indomain": "assist2017", "ednet": "ednet", "junyi": "junyi"}
SRC82 = {"scratch": None, "indomain": "ednet", "fromjunyi": "junyi"}
A_CELLS = (("8.1 indomain K=50 seed 42", "det_r{}_indomain_dropout_k50_seed42", "assist2017", 30,
            "assist2017"),
           ("8.2 fromassist k5 seed 6", "det_r{}_drop_ednet_fromassist_k5_n3000_seed6", "ednet", 15,
            "assist2017"))
REC81 = {5: ("-0.0376", "-0.0541", "-0.0264"), 10: ("-0.0456", "-0.0597", "-0.0350"),
         20: ("-0.0390", "-0.0748", "-0.0190"), 50: ("-0.0373", "-0.0651", "+0.0007")}
REC82 = {("indomain", 5): ("+0.0902", "+0.0153", "+0.1601",
                           "- indomain k5: mean +0.0902 [+0.0153, +0.1601], 4/6 seeds positive"),
         ("fromjunyi", 10): ("+0.0952", "+0.0569", "+0.1315",
                             "fromJunyi K=10 +0.0952 [+0.0569,+0.1315] 8/8")}
LOG_NAME = re.compile(r"(det_[a-z0-9_]+_seed\d+)_(\d+)\.log")
TEST_AUC = re.compile(r"^test AUC\s*:\s*([0-9.]+)\s*$", re.M)
EPOCH = re.compile(r"^epoch\s+\d+\s", re.M)
VAL = re.compile(r"^epoch\s+(\d+)\s+loss=\S+\s+val_AUC=(\S+)\s*$", re.M)
NSTUD = "--n_students=3000 is IGNORED"


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_pins(root: Path) -> None:
    for rel, want in PINNED.items():
        got = md5(root / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, pinned {want}")


def q4(x: Decimal) -> Decimal:
    return x.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def signed(x: Decimal) -> str:
    v = q4(x)
    return f"+{v}" if v >= 0 else f"{v}"


def mean(xs: list[Decimal]) -> Decimal:
    return sum(xs) / len(xs)


def b1(cond: str, k: int, s: str) -> str:
    return f"det_{cond}_dropout_k{k}_seed{s}"


def b2(cond: str, k: int, s: str) -> str:
    return f"det_drop_ednet_{cond}_k{k}_n3000_seed{s}"


def expected(stage: str) -> dict:
    out = {}
    for _, pat, ds, epochs, src in A_CELLS:
        for r in (1, 2):
            out[pat.format(r)] = ("A", ds, epochs, src)
    if stage == "A":
        return out
    for k in B1_K:
        for c in B1_CONDS:
            for s in B1_SEEDS:
                out[b1(c, k, s)] = ("B1", "assist2017", 30, SRC81[c])
    for c, k in B2_CELLS:
        for s in B2_SEEDS:
            out[b2(c, k, s)] = ("B2", "ednet", 15, SRC82[c])
    return out


def parse(path: Path, rt: str, spec: tuple) -> tuple[Decimal, list[str]]:
    _, ds, epochs, src = spec
    text = path.read_text(errors="replace")
    if DET_LINE not in text.splitlines():
        sys.exit(f"ABORT: {path.name}: no line {DET_LINE!r}")
    aucs = TEST_AUC.findall(text)
    if len(aucs) != 1:
        sys.exit(f"ABORT: {path.name}: {len(aucs)} test AUC banners, want 1 (move a failed log aside)")
    init = "scratch" if src is None else "pretrained"
    seed = rt.rsplit("_seed", 1)[1]
    for need in (f"=== dropout (edubert_{ds}_{rt}, init={init}) ===",
                 f"run=edubert_{ds}_{rt}  init={init}  seed={seed}\n"):
        if need not in text:
            sys.exit(f"ABORT: {path.name}: missing {need!r}")
    loaded = re.findall(r"encoder tensors from (\S+)", text)
    want = [] if src is None else [f"../checkpoints/edubert_{src}_pretrain_full_encoder.pt"]
    if loaded != want:
        sys.exit(f"ABORT: {path.name}: encoder loaded from {loaded}, want {want}")
    if (NSTUD in text) != (ds == "ednet"):
        sys.exit(f"ABORT: {path.name}: n_students warning present={NSTUD in text}, dataset {ds}")
    vals = VAL.findall(text)
    if len(EPOCH.findall(text)) != epochs or [int(e) for e, _ in vals] != list(range(1, epochs + 1)):
        sys.exit(f"ABORT: {path.name}: epoch lines do not run 1 to {epochs}")
    return Decimal(aucs[0]), [v for _, v in vals]


def read_logs(root: Path, spec: dict) -> dict:
    found = {}
    for p in sorted(root.glob("det_*.log")):
        m = LOG_NAME.fullmatch(p.name)
        if not m or m[1] not in spec:
            sys.exit(f"ABORT: unexpected log {p.name}")
        if m[1] in found:
            sys.exit(f"ABORT: two logs for {m[1]}: {found[m[1]][2]} and {p.name}")
        auc, vals = parse(p, m[1], spec[m[1]])
        found[m[1]] = (auc, vals, p.name)
    missing = [rt for rt in spec if rt not in found]
    if missing:
        sys.exit(f"ABORT: {len(missing)} runs have no log, first {missing[:3]}")
    return found


def recorded(results: Path) -> dict:
    text = results.read_text()
    for k, (m, lo, hi) in REC81.items():
        anchor = f"{m} [{lo},{hi}] at K={k}"
        if text.count(anchor) != 1:
            sys.exit(f"ABORT: RESULTS.md holds {anchor!r} {text.count(anchor)} times, want 1")
    for *_, anchor in REC82.values():
        if text.count(anchor) != 1:
            sys.exit(f"ABORT: RESULTS.md holds {anchor!r} {text.count(anchor)} times, want 1")
    lines = text.splitlines()
    t81 = span(lines, "### 8.1 ASSIST dropout K-sweep", "---")
    t82 = span(lines, "### 8.2 EdNet dropout at n3000", "## 9.")
    rec = {}
    for k in B1_K:
        cells = row(t81, f"| {k} |")
        for c, cell in zip(B1_CONDS, cells[1:5], strict=True):
            rec[("8.1", c, k)] = Decimal(cell.strip("*").split()[0])
    for c, k in B2_CELLS:
        cells = row(t82, f"| {c} | {k} |")
        rec[("8.2", c, k)] = Decimal(cells[-1].split()[0])
    return rec


def span(lines: list[str], start: str, stop: str) -> list[str]:
    starts = [i for i, ln in enumerate(lines) if ln.startswith(start)]
    if len(starts) != 1:
        sys.exit(f"ABORT: RESULTS.md has {len(starts)} lines starting {start!r}, want 1")
    i = starts[0] + 1
    j = next((k for k in range(i, len(lines)) if lines[k].startswith(stop)), None)
    if j is None:
        sys.exit(f"ABORT: RESULTS.md: no {stop!r} after {start!r}")
    return lines[i:j]


def row(block: list[str], prefix: str) -> list[str]:
    hits = [ln for ln in block if ln.startswith(prefix)]
    if len(hits) != 1:
        sys.exit(f"ABORT: RESULTS.md: {len(hits)} rows starting {prefix!r}, want 1")
    return [c.strip() for c in hits[0].strip().strip("|").split("|")]


def side(lo: Decimal, hi: Decimal) -> str:
    return "below" if hi < 0 else "above" if lo > 0 else "spans"


def verdict(s: str) -> str:
    return {"below": "wholly below zero", "above": "wholly above zero",
            "spans": "spans zero (inconclusive)"}[s]


def reading(rec: str, new: str, det_ok: bool) -> str:
    if not det_ok:
        return "no reading (deterministic setting not achieved)"
    if rec == "spans":
        return "holds" if new == "spans" else f"outside the rule (recorded spans zero, new {verdict(new)})"
    return "holds" if new == rec else "not reproduced" if new == "spans" else "reversed"


def outcome1(found: dict) -> tuple[list[str], bool]:
    out = ["## Outcome 1: determinism (stage A)", "",
           "| cell | repeat 1 test AUC | repeat 2 test AUC | epoch val_AUC lines identical | result |",
           "|---|---|---|---|---|"]
    ok = True
    for label, pat, _, epochs, _ in A_CELLS:
        (a1, v1, _), (a2, v2, _) = found[pat.format(1)], found[pat.format(2)]
        same = sum(x == y for x, y in zip(v1, v2, strict=True))
        ident = a1 == a2 and v1 == v2
        ok = ok and ident
        out.append(f"| {label} | {a1} | {a2} | {same} of {epochs} | "
                   f"{'identical' if ident else 'differ'} |")
    out += ["", "- Outcome 1: " + ("pass, both cells identical." if ok else
                                   "FAIL, deterministic setting not achieved."), ""]
    return out, ok


def per_seed(found: dict) -> list[str]:
    out = ["## Per-seed test AUC", "", "8.1 grid (ASSIST2017, 30 epochs):", "",
           "| K | condition | s42 | s1 | s2 | mean |", "|---|---|---|---|---|---|"]
    for k in B1_K:
        for c in B1_CONDS:
            v = [found[b1(c, k, s)][0] for s in B1_SEEDS]
            out.append(f"| {k} | {c} | " + " | ".join(str(x) for x in v) + f" | {q4(mean(v))} |")
    out += ["", "8.2 cells (EdNet, 15 epochs):", "",
            "| condition | K | " + " | ".join(f"s{s}" for s in B2_SEEDS) + " | mean |",
            "|---|---|" + "---|" * (len(B2_SEEDS) + 1)]
    for c, k in B2_CELLS:
        v = [found[b2(c, k, s)][0] for s in B2_SEEDS]
        out.append(f"| {c} | {k} | " + " | ".join(str(x) for x in v) + f" | {q4(mean(v))} |")
    return out + [""]


def contrast(found: dict, name, cond: str, k: int, seeds: tuple) -> tuple:
    d = [found[name(cond, k, s)][0] - found[name("scratch", k, s)][0] for s in seeds]
    lo, hi = boot_ci(d, BOOTS)
    return mean(d), Decimal(lo), Decimal(hi), sum(x > 0 for x in d), len(d)


def outcome2(found: dict, det_ok: bool) -> list[str]:
    out = ["## Outcome 2: paired differences, condition minus scratch, by seed", ""]
    if not det_ok:
        out += ["Deterministic setting not achieved (outcome 1); values reported, no reading.", ""]
    out += ["| grid | contrast | K | mean | 95% interval | interval | k of n positive | recorded | "
            "reading |", "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for c in ("indomain", "ednet", "junyi"):
        for k in B1_K:
            rec = REC81.get(k) if c == "indomain" else None
            rows.append(("8.1", b1, c, k, B1_SEEDS, rec))
    for c, k in (("indomain", 5), ("fromjunyi", 10)):
        rows.append(("8.2", b2, c, k, B2_SEEDS, REC82[(c, k)][:3]))
    for grid, name, c, k, seeds, rec in rows:
        m, lo, hi, pos, n = contrast(found, name, c, k, seeds)
        new = side(lo, hi)
        if rec:
            rtext = f"{rec[0]} [{rec[1]}, {rec[2]}]"
            rd = reading(side(Decimal(rec[1]), Decimal(rec[2])), new, det_ok)
        else:
            rtext, rd = "none", "reported as found"
        out.append(f"| {grid} | {c} - scratch | {k} | {signed(m)} | [{signed(lo)}, {signed(hi)}] | "
                   f"{verdict(new)} | {pos} of {n} | {rtext} | {rd} |")
    return out + ["", f"Intervals: {BOOTS} resamples over seeds, seed 0, equal-tail 95%.", ""]


def outcome3(found: dict, rec: dict) -> list[str]:
    out = ["## Outcome 3: cell means against the recorded tables (descriptive)", "",
           "| grid | condition | K | deterministic mean | recorded mean | difference | "
           f"within {SPREAD} |", "|---|---|---|---|---|---|---|"]
    cells = [("8.1", b1, c, k, B1_SEEDS) for k in B1_K for c in B1_CONDS]
    cells += [("8.2", b2, c, k, B2_SEEDS) for c, k in B2_CELLS]
    within = 0
    for grid, name, c, k, seeds in cells:
        m = mean([found[name(c, k, s)][0] for s in seeds])
        r = rec[(grid, c, k)]
        ok = abs(m - r) <= SPREAD
        within += ok
        out.append(f"| {grid} | {c} | {k} | {q4(m)} | {r} | {signed(m - r)} | "
                   f"{'yes' if ok else 'no'} |")
    return out + ["", f"- Outcome 3: {within} of {len(cells)} cell means within {SPREAD} of the "
                  "recorded mean.", ""]


def outcome4(found: dict, spec: dict) -> list[str]:
    out = [f"## Outcome 4: collapse count (test AUC at or below {COLLAPSE})", "",
           "| stage | cell | collapsed |", "|---|---|---|"]
    groups: dict = {}
    for rt, (st, *_) in spec.items():
        cell = re.sub(r"^det_(r[12]_)?|_seed\d+$", "", rt)
        groups.setdefault((st, cell), []).append(found[rt][0])
    totals: dict = {}
    for (st, cell), v in groups.items():
        k = sum(x <= COLLAPSE for x in v)
        t = totals.setdefault(st, [0, 0])
        t[0] += k
        t[1] += len(v)
        out.append(f"| {st} | {cell} | {k} of {len(v)} |")
    out.append("")
    out += [f"- Stage {st}: {k} of {n} runs collapsed." for st, (k, n) in totals.items()]
    return out + [""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper E dropout reproducibility report "
                                 "(docs/paperE_dropout_reproducibility_design.md)")
    ap.add_argument("--logs", default="dropdet_logs")
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--out", default="benchmark_final/paperE_dropout_det/paperE_dropout_det.md")
    ap.add_argument("--stage", choices=("A", "all"), default="all")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    check_pins(Path(a.code_root))
    spec = expected(a.stage)
    found = read_logs(Path(a.logs), spec)
    lines = [TITLE, "",
             f"Logs det_*_<job>.log in {a.logs}: {len(found)} runs, one completed log each, every "
             f"log with the line `{DET_LINE}`. Per-seed values are the 4 dp log banners.", "",
             f"Settings: stage {a.stage}; metric test AUC; {BOOTS} bootstrap resamples, seed 0; "
             f"collapse at or below {COLLAPSE}; recorded same-seed spread {SPREAD}. Inputs: RESULTS.md "
             f"{md5(Path(a.results))}, " + ", ".join(f"{k} {v}" for k, v in PINNED.items()) + ".", ""]
    o1, det_ok = outcome1(found)
    lines += o1
    if a.stage == "all":
        lines += per_seed(found) + outcome2(found, det_ok) + outcome3(found, recorded(Path(a.results)))
    lines += outcome4(found, spec)
    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {hashlib.md5(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
