from __future__ import annotations

import argparse
import hashlib
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from analysis.intervals import boot_ci

DATASETS = (("assist2017", "ASSIST2017"), ("algebra2006", "Algebra2006"))
MODELS = ("saint", "saint_shifted")
SEEDS = ("42", "1", "2", "3", "4", "5")
EPOCHS = 30
BOOTS = 20000
REPRO_TOL = Decimal("0.005")
TITLE = "# Paper D: SAINT+ with the response-time stream shifted"
PINNED = {"analysis/intervals.py": "967f98569941d0c66223244dd6698543"}
NAME = re.compile(r"base3_(saint|saint_shifted)_([a-z0-9]+)_seed(\d+)_(\d+)\.log")
EPOCH = re.compile(r"^epoch\s+\d+\s", re.M)
TEST_AUC = re.compile(r"^test AUC\s*:\s*([0-9.]+)\s*$", re.M)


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


def read_logs(root: Path) -> tuple[dict, list[str]]:
    vals, incomplete = {}, []
    for p in sorted(root.glob("base3_*.log")):
        m = NAME.fullmatch(p.name)
        if not m:
            continue
        model, ds, seed = m[1], m[2], m[3]
        text = p.read_text(errors="replace")
        banner = f"=== {model.upper()} on {ds} ==="
        aucs = TEST_AUC.findall(text)
        if banner not in text or len(aucs) != 1:
            incomplete.append(p.name)
            continue
        epochs = len(EPOCH.findall(text))
        if epochs != EPOCHS:
            sys.exit(f"ABORT: {p.name}: {epochs} epoch lines, want {EPOCHS}")
        key = (model, ds, seed)
        if key in vals:
            sys.exit(f"ABORT: two completed logs for {key}: {vals[key][1]} and {p.name}")
        vals[key] = (Decimal(aucs[0]), p.name)
    for ds, _ in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                if (model, ds, seed) not in vals:
                    sys.exit(f"ABORT: no completed log for base3_{model}_{ds}_seed{seed}")
    return vals, incomplete


def span(lines: list[str], start: str, stop: str) -> list[str]:
    starts = [i for i, ln in enumerate(lines) if ln.startswith(start)]
    if len(starts) != 1:
        sys.exit(f"ABORT: RESULTS.md has {len(starts)} lines starting {start!r}, want 1")
    i = starts[0] + 1
    j = next((k for k in range(i, len(lines)) if lines[k].startswith(stop)), None)
    if j is None:
        sys.exit(f"ABORT: RESULTS.md: no {stop!r} after {start!r}")
    return lines[i:j]


def row(block: list[str], label: str) -> list[str]:
    hits = [ln for ln in block if ln.startswith(f"| {label} |")]
    if len(hits) != 1:
        sys.exit(f"ABORT: RESULTS.md: {len(hits)} rows for {label!r}, want 1")
    return [c.strip().strip("*") for c in hits[0].strip().strip("|").split("|")]


def recorded(results: Path) -> dict:
    lines = results.read_text().splitlines()
    sec1 = span(lines, "## 1. Baseline table", "### 1.1 ")
    sec11 = span(lines, "### 1.1 SAINT+ per-seed", "---")
    rec = {}
    for ds, label in DATASETS:
        r1 = row(sec1, label)
        r11 = row(sec11, ds)
        rec[ds] = {"DKT": Decimal(r1[1]), "AKT": Decimal(r1[2]), "SAINT+": Decimal(r1[3]),
                   "seeds": dict(zip(SEEDS, (Decimal(v) for v in r11[1:7]), strict=True))}
    return rec


def mean(xs: list[Decimal]) -> Decimal:
    return sum(xs) / len(xs)


def dataset_block(ds: str, label: str, vals: dict, rec: dict) -> list[str]:
    a = [vals[("saint", ds, s)][0] for s in SEEDS]
    b = [vals[("saint_shifted", ds, s)][0] for s in SEEDS]
    r = [rec["seeds"][s] for s in SEEDS]
    d = [y - x for x, y in zip(a, b, strict=True)]
    repro = [x - z for x, z in zip(a, r, strict=True)]
    lo, hi = boot_ci(d, BOOTS)
    below = sum(x < 0 for x in d)
    if hi < 0:
        verdict = "wholly below zero"
    elif lo > 0:
        verdict = "wholly above zero"
    else:
        verdict = "spans zero (inconclusive)"
    mb = mean(b)
    ranks = sorted([("DKT", rec["DKT"]), ("AKT", rec["AKT"]), ("SAINT+", rec["SAINT+"]),
                    ("SAINT+ shifted", mb)], key=lambda t: t[1], reverse=True)
    rank = [n for n, _ in ranks].index("SAINT+ shifted") + 1
    worst = max(abs(x) for x in repro)
    out = [f"## {label} ({ds})", "",
           "| seed | SAINT+ rerun (A) | SAINT+ shifted (B) | B - A | SAINT+ recorded (1.1) | A - recorded |",
           "|---|---|---|---|---|---|"]
    for s, x, y, z in zip(SEEDS, a, b, r, strict=True):
        out.append(f"| {s} | {x} | {y} | {signed(y - x)} | {z} | {signed(x - z)} |")
    out += ["",
            f"- Outcome 1: mean B - A {signed(mean(d))}, 95% bootstrap interval "
            f"[{signed(lo)}, {signed(hi)}] ({BOOTS} resamples over 6 seeds), {verdict}; "
            f"B below A in {below} of 6 seeds.",
            f"- Outcome 2: SAINT+ shifted mean {q4(mb)}; section 1 row: DKT {rec['DKT']}, AKT "
            f"{rec['AKT']}, SAINT+ {rec['SAINT+']}; the shifted mean ranks {rank} of 4.",
            f"- Outcome 3: SAINT+ rerun mean {q4(mean(a))} against recorded {q4(mean(r))}, mean "
            f"difference {signed(mean(repro))}, largest absolute difference {q4(worst)}; "
            + ("reproduces within 0.005." if worst <= REPRO_TOL
               else "does NOT reproduce within 0.005 (current code or hardware)."),
            ""]
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper D SAINT+ time-shift report "
                                 "(docs/paperD_saint_time_shift_design.md)")
    ap.add_argument("--logs", default="saintshift_logs")
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--out", default="benchmark_final/paperD_saint_shift/paperD_saint_shift.md")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    check_pins(Path(a.code_root))
    vals, incomplete = read_logs(Path(a.logs))
    rec = recorded(Path(a.results))
    lines = [TITLE, "",
             "Logs base3_{saint,saint_shifted}_{assist2017,algebra2006}_seed<S>_<job>.log, one completed "
             f"log each ({EPOCHS} epochs, seeds 42, 1, 2, 3, 4, 5). Per-seed values are the 4 dp log "
             "banners. Incomplete logs ignored: " + (", ".join(incomplete) or "none") + ".", "",
             f"Settings: metric test AUC; {BOOTS} bootstrap resamples, seed 0; reproduction tolerance "
             f"{REPRO_TOL}. Inputs: RESULTS.md {md5(Path(a.results))}, "
             + ", ".join(f"{k} {v}" for k, v in PINNED.items()) + ".", ""]
    for ds, label in DATASETS:
        lines += dataset_block(ds, label, vals, rec[ds])
    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {hashlib.md5(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
