from __future__ import annotations

import argparse
import hashlib
import sys
from decimal import Decimal
from pathlib import Path

from analysis import paperD_saint_shift as s1
from analysis.intervals import boot_ci

DATASETS = (("ednet", "EdNet"), ("junyi", "Junyi"), ("algebra2005", "Algebra2005"),
            ("bridge2006", "Bridge2006"), ("assist2009", "ASSIST2009"))
ORDER = ("assist2017", "ednet", "junyi", "algebra2005", "bridge2006", "assist2009", "algebra2006")
TITLE = "# Paper D: SAINT+ with the response-time stream shifted, stage 2 (five datasets)"
PINNED = {"analysis/intervals.py": "967f98569941d0c66223244dd6698543",
          "analysis/paperD_saint_shift.py": "6d0dc4790bb4caa1997ecd9b441da575"}
STAGE1_REPORT_MD5 = "b8f798bdcc85fd7ef09da0985d2c28cd"
VERDICTS = ("wholly below zero", "spans zero (inconclusive)", "wholly above zero")


def check_pins(root: Path) -> None:
    for rel, want in PINNED.items():
        got = s1.md5(root / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, pinned {want}")


def read_logs(root: Path) -> tuple[dict, list[str]]:
    names = {ds for ds, _ in DATASETS}
    vals, incomplete = {}, []
    for p in sorted(root.glob("base3_*.log")):
        m = s1.NAME.fullmatch(p.name)
        if not m:
            continue
        model, ds, seed = m[1], m[2], m[3]
        if ds not in names:
            sys.exit(f"ABORT: {p.name}: {ds} is not a stage 2 dataset")
        text = p.read_text(errors="replace")
        aucs = s1.TEST_AUC.findall(text)
        if f"=== {model.upper()} on {ds} ===" not in text or len(aucs) != 1:
            incomplete.append(p.name)
            continue
        epochs = len(s1.EPOCH.findall(text))
        if epochs != s1.EPOCHS:
            sys.exit(f"ABORT: {p.name}: {epochs} epoch lines, want {s1.EPOCHS}")
        key = (model, ds, seed)
        if key in vals:
            sys.exit(f"ABORT: two completed logs for {key}: {vals[key][1]} and {p.name}")
        vals[key] = (Decimal(aucs[0]), p.name)
    for ds, _ in DATASETS:
        for model in s1.MODELS:
            for seed in s1.SEEDS:
                if (model, ds, seed) not in vals:
                    sys.exit(f"ABORT: no completed log for base3_{model}_{ds}_seed{seed}")
    return vals, incomplete


def recorded(results: Path, datasets: tuple) -> dict:
    lines = results.read_text().splitlines()
    sec1 = s1.span(lines, "## 1. Baseline table", "### 1.1 ")
    sec11 = s1.span(lines, "### 1.1 SAINT+ per-seed", "---")
    rec = {}
    for ds, label in datasets:
        r1 = s1.row(sec1, label)
        r11 = s1.row(sec11, ds)
        rec[ds] = {"DKT": Decimal(r1[1]), "AKT": Decimal(r1[2]), "SAINT+": Decimal(r1[3]),
                   "seeds": dict(zip(s1.SEEDS, (Decimal(v) for v in r11[1:7]), strict=True))}
    return rec


def reading(ds: str, vals: dict, block: str) -> tuple[Decimal, Decimal, Decimal, str]:
    d = [vals[("saint_shifted", ds, s)][0] - vals[("saint", ds, s)][0] for s in s1.SEEDS]
    lo, hi = boot_ci(d, s1.BOOTS)
    verdict = VERDICTS[0] if hi < 0 else VERDICTS[2] if lo > 0 else VERDICTS[1]
    key = f"[{s1.signed(lo)}, {s1.signed(hi)}] ({s1.BOOTS} resamples over 6 seeds), {verdict};"
    if key not in block:
        sys.exit(f"ABORT: {ds}: summary reading {key!r} not in its outcome 1 line")
    return s1.mean(d), lo, hi, verdict


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper D SAINT+ time-shift report, stage 2 "
                                 "(docs/paperD_saint_time_shift_amendment1_stage2.md)")
    ap.add_argument("--logs", default="saintshift2_logs")
    ap.add_argument("--stage1_logs", default="saintshift_logs")
    ap.add_argument("--stage1_report",
                    default="benchmark_final/paperD_saint_shift/paperD_saint_shift.md")
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--out",
                    default="benchmark_final/paperD_saint_shift/paperD_saint_shift_stage2.md")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    check_pins(Path(a.code_root))
    rep1 = Path(a.stage1_report)
    if not rep1.is_file() or s1.md5(rep1) != STAGE1_REPORT_MD5:
        sys.exit(f"ABORT: {rep1} missing or not md5 {STAGE1_REPORT_MD5}")
    text1 = rep1.read_text()
    results = Path(a.results)
    vals1, _ = s1.read_logs(Path(a.stage1_logs))
    rec1 = recorded(results, s1.DATASETS)
    vals2, incomplete = read_logs(Path(a.logs))
    rec2 = recorded(results, DATASETS)
    rows, body = {}, []
    for ds, label in s1.DATASETS:
        block = "\n".join(s1.dataset_block(ds, label, vals1, rec1[ds]))
        if block not in text1:
            sys.exit(f"ABORT: the {ds} block recomputed from {a.stage1_logs} is not in {rep1}")
        rows[ds] = (label, "1", *reading(ds, vals1, block))
    for ds, label in DATASETS:
        block = s1.dataset_block(ds, label, vals2, rec2[ds])
        body += block
        rows[ds] = (label, "2", *reading(ds, vals2, "\n".join(block)))
    lines = [TITLE, "",
             "Logs base3_{saint,saint_shifted}_<dataset>_seed<S>_<job>.log for ednet, junyi, "
             "algebra2005, bridge2006 and assist2009, one completed log each "
             f"({s1.EPOCHS} epochs, seeds 42, 1, 2, 3, 4, 5). Per-seed values are the 4 dp log "
             "banners. Incomplete logs ignored: " + (", ".join(incomplete) or "none") + ".", "",
             f"Settings: metric test AUC; {s1.BOOTS} bootstrap resamples, seed 0; reproduction "
             f"tolerance {s1.REPRO_TOL}. Inputs: RESULTS.md {s1.md5(results)}, "
             + ", ".join(f"{k} {v}" for k, v in PINNED.items())
             + f", stage 1 report {rep1.name} {STAGE1_REPORT_MD5}.", "",
             f"Stage 1 check: the ASSIST2017 and Algebra2006 blocks recomputed from {a.stage1_logs} "
             "equal the stage 1 report.", ""]
    lines += body
    lines += ["## Outcome 1 reading, all seven datasets", "",
              "| dataset | stage | mean B - A | 95% bootstrap interval | reading |",
              "|---|---|---|---|---|"]
    for ds in ORDER:
        label, stage, m, lo, hi, verdict = rows[ds]
        lines.append(f"| {label} | {stage} | {s1.signed(m)} | [{s1.signed(lo)}, {s1.signed(hi)}] "
                     f"| {verdict} |")
    counts = [sum(r[5] == v for r in rows.values()) for v in VERDICTS]
    lines += ["", f"Datasets by reading (of 7): wholly below zero {counts[0]}, spans zero "
              f"{counts[1]}, wholly above zero {counts[2]}. No pooled mean over datasets.", ""]
    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {hashlib.md5(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
