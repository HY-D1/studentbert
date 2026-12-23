from __future__ import annotations

import argparse
import hashlib
import re
import sys
from decimal import Decimal
from pathlib import Path

from analysis.intervals import boot_ci
from analysis.paperE_dropout_det import DET_LINE, mean, q4, row, side, signed, span, verdict
from analysis.paperE_leakage_check import load_dataset

PINNED = {"analysis/intervals.py": "967f98569941d0c66223244dd6698543",
          "analysis/paperE_dropout_det.py": "ab37637a65812a0a25e8ac907dfa756c",
          "analysis/paperE_leakage_check.py": "be4b8a3c569d2670399bb4aa6043cc08",
          "scripts/downstream_edubert.py": "c0c5e229037a045ae1e056510f204923",
          "scripts/downstream_edubert_det.py": "a3590ea0f75a23b797d81b51b6ba4f37"}
INPUTS = {"sequences.npz": "0006239d1f187ebaccfee00f6329ae2e",
          "splits.json": "9868cd385233334a521209428434c105",
          "dropout_labels.json": "818fb85ca429e396c065d30bace9f7b7"}
ENCODERS = {"edubert_assist2017_pretrain_full_encoder.pt": "e44d549fe95b71a49607f77808796286",
            "edubert_ednet_pretrain_full_encoder.pt": "aa1f3f581b7a37c689f742fc9cc99e44",
            "edubert_junyi_pretrain_full_encoder.pt": "df122098183e4ab48963872d9b2a1a54"}
ELIGIBLE = {"train": 1366, "val": 170, "test": 172}
BELOW = {20: {"train": (3, 3), "val": (0, 0), "test": (0, 0)},
         50: {"train": (10, 10), "val": (0, 0), "test": (1, 1)}}
SPLITS = ("train", "val", "test")
BOOTS = 20000
COLLAPSE = Decimal("0.5200")
EPOCHS = 30
KS = (20, 50)
CONDS = ("scratch", "indomain", "ednet", "junyi")
SEEDS = ("42", "1", "2")
SRC = {"scratch": None, "indomain": "assist2017", "ednet": "ednet", "junyi": "junyi"}
REC81 = {20: ("-0.0390", "-0.0748", "-0.0190"), 50: ("-0.0373", "-0.0651", "+0.0007")}
TITLE = "# Paper E: ASSIST2017 dropout at K = 20 and 50 with window censoring"
LOG_NAME = re.compile(r"(detc_[a-z0-9_]+_seed\d+)_(\d+)\.log")
TEST_AUC = re.compile(r"^test AUC\s*:\s*([0-9.]+)\s*$", re.M)
EPOCH = re.compile(r"^epoch\s+\d+\s", re.M)
VAL = re.compile(r"^epoch\s+(\d+)\s+loss=\S+\s+val_AUC=(\S+)\s*$", re.M)
CENSOR = re.compile(r"^window_censor: kept (\d+)/(\d+) students with total_len > (\d+)\s*$", re.M)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_pins(root: Path, data_dir: Path, ckpt: Path) -> None:
    for rel, want in PINNED.items():
        got = md5(root / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, pinned {want}")
    for name, want in INPUTS.items():
        got = md5(data_dir / name)
        if got != want:
            sys.exit(f"ABORT: {data_dir / name} md5 {got}, pinned {want} (15.15 inputs)")
    for name, want in ENCODERS.items():
        got = md5(ckpt / name)
        if got != want:
            sys.exit(f"ABORT: {ckpt / name} md5 {got}, pinned {want} (design encoders)")


def rt(cond: str, k: int, s: str) -> str:
    return f"detc_{cond}_dropout_k{k}_seed{s}"


def expected() -> dict:
    return {rt(c, k, s): (k, SRC[c]) for k in KS for c in CONDS for s in SEEDS}


def censor_counts(data: dict, k: int) -> dict:
    out = {}
    for split in SPLITS:
        members = [s for s in data["splits"][split] if s in data["totals"] and s in data["labels"]]
        below = [s for s in members if data["totals"][s] < k]
        equal = [s for s in members if data["totals"][s] == k]
        out[split] = {"eligible": len(members), "kept": len(members) - len(below) - len(equal),
                      "below": len(below), "below_l1": sum(data["labels"][s] == 1 for s in below),
                      "equal": len(equal), "equal_l1": sum(data["labels"][s] == 1 for s in equal)}
    return out


def parse(path: Path, name: str, spec: tuple, counts: dict) -> Decimal:
    k, src = spec
    text = path.read_text(errors="replace")
    if DET_LINE not in text.splitlines():
        sys.exit(f"ABORT: {path.name}: no line {DET_LINE!r}")
    aucs = TEST_AUC.findall(text)
    if len(aucs) != 1:
        sys.exit(f"ABORT: {path.name}: {len(aucs)} test AUC banners, want 1 (move a failed log aside)")
    init = "scratch" if src is None else "pretrained"
    seed = name.rsplit("_seed", 1)[1]
    for need in (f"=== dropout (edubert_assist2017_{name}, init={init}) ===",
                 f"run=edubert_assist2017_{name}  init={init}  seed={seed}\n"):
        if need not in text:
            sys.exit(f"ABORT: {path.name}: missing {need!r}")
    loaded = re.findall(r"encoder tensors from (\S+)", text)
    want = [] if src is None else [f"../checkpoints/edubert_{src}_pretrain_full_encoder.pt"]
    if loaded != want:
        sys.exit(f"ABORT: {path.name}: encoder loaded from {loaded}, want {want}")
    vals = VAL.findall(text)
    if len(EPOCH.findall(text)) != EPOCHS or [int(e) for e, _ in vals] != list(range(1, EPOCHS + 1)):
        sys.exit(f"ABORT: {path.name}: epoch lines do not run 1 to {EPOCHS}")
    got = [(int(x), int(y), int(kk)) for x, y, kk in CENSOR.findall(text)]
    want_c = [(counts[s]["kept"], counts[s]["eligible"], k) for s in SPLITS]
    if got != want_c:
        sys.exit(f"ABORT: {path.name}: window_censor lines {got}, want {want_c} (train, val, test)")
    return Decimal(aucs[0])


def read_logs(root: Path, spec: dict, counts: dict) -> dict:
    found = {}
    for p in sorted(root.glob("detc_*.log")):
        m = LOG_NAME.fullmatch(p.name)
        if not m or m[1] not in spec:
            sys.exit(f"ABORT: unexpected log {p.name}")
        if m[1] in found:
            sys.exit(f"ABORT: two logs for {m[1]}: {found[m[1]][1]} and {p.name}")
        found[m[1]] = (parse(p, m[1], spec[m[1]], counts[spec[m[1]][0]]), p.name)
    missing = [name for name in spec if name not in found]
    if missing:
        sys.exit(f"ABORT: {len(missing)} runs have no log, first {missing[:3]}")
    return {name: v[0] for name, v in found.items()}


def uncensored(results: Path) -> dict:
    lines = results.read_text().splitlines()
    sec = span(lines, "### 15.13 ", "### 15.14 ")
    vals = {}
    for k in KS:
        for c in CONDS:
            cells = row(sec, f"| {k} | {c} |")
            v = [Decimal(x) for x in cells[2:5]]
            if q4(mean(v)) != Decimal(cells[5]):
                sys.exit(f"ABORT: 15.13 row K={k} {c}: mean of {cells[2:5]} is not {cells[5]}")
            vals.update({(c, k, s): x for s, x in zip(SEEDS, v, strict=True)})
    for k in KS:
        for c in CONDS[1:]:
            d = [vals[(c, k, s)] - vals[("scratch", k, s)] for s in SEEDS]
            lo, hi = boot_ci(d, BOOTS)
            cells = row(sec, f"| 8.1 | {c} - scratch | {k} |")
            got = (signed(mean(d)), f"[{signed(lo)}, {signed(hi)}]")
            if got != (cells[3], cells[4]):
                sys.exit(f"ABORT: 15.13 outcome 2 {c} K={k}: recomputed {got}, recorded {cells[3:5]}")
    text = "\n".join(lines)
    for k, (m, lo, hi) in REC81.items():
        anchor = f"{m} [{lo},{hi}] at K={k}"
        if text.count(anchor) != 1:
            sys.exit(f"ABORT: RESULTS.md holds {anchor!r} {text.count(anchor)} times, want 1")
    return vals


def reading(old: str, new: str) -> str:
    if old == new:
        return "holds"
    if old == "spans":
        return "new side"
    return "not reproduced" if new == "spans" else "reversed"


def outcome1(counts: dict) -> list[str]:
    out = ["## Outcome 1: censoring counts (learners with total <= K removed, every split)", "",
           "| K | split | eligible | kept | removed, below K | of them label 1 | removed, equal to K "
           "| of them label 1 |", "|---|---|---|---|---|---|---|---|"]
    for k in KS:
        for s in SPLITS:
            c = counts[k][s]
            out.append(f"| {k} | {s} | {c['eligible']} | {c['kept']} | {c['below']} | {c['below_l1']} | "
                       f"{c['equal']} | {c['equal_l1']} |")
    return out + [""]


def per_seed(cen: dict) -> list[str]:
    out = ["## Per-seed test AUC, censored (ASSIST2017, 30 epochs)", "",
           "| K | condition | s42 | s1 | s2 | mean |", "|---|---|---|---|---|---|"]
    for k in KS:
        for c in CONDS:
            v = [cen[rt(c, k, s)] for s in SEEDS]
            out.append(f"| {k} | {c} | " + " | ".join(str(x) for x in v) + f" | {q4(mean(v))} |")
    return out + [""]


def outcome2(cen: dict, unc: dict) -> list[str]:
    out = ["## Outcome 2: condition minus scratch under censoring, by seed (primary)", "",
           "| contrast | K | mean | 95% interval | interval | k of n positive | uncensored (15.13) | "
           "recorded 8.1 | reading |", "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS[1:]:
        for k in KS:
            d = [cen[rt(c, k, s)] - cen[rt("scratch", k, s)] for s in SEEDS]
            lo, hi = boot_ci(d, BOOTS)
            du = [unc[(c, k, s)] - unc[("scratch", k, s)] for s in SEEDS]
            ulo, uhi = boot_ci(du, BOOTS)
            new, old = side(lo, hi), side(ulo, uhi)
            r81 = f"{REC81[k][0]} [{REC81[k][1]}, {REC81[k][2]}]" if c == "indomain" else "none"
            out.append(f"| {c} - scratch | {k} | {signed(mean(d))} | [{signed(lo)}, {signed(hi)}] | "
                       f"{verdict(new)} | {sum(x > 0 for x in d)} of {len(d)} | {signed(mean(du))} "
                       f"[{signed(ulo)}, {signed(uhi)}] | {r81} | {reading(old, new)} |")
    return out + ["", f"Intervals: {BOOTS} resamples over seeds, seed 0, equal-tail 95%. Reading against "
                  "the 15.13 uncensored interval: holds (same side, or both span zero), not reproduced "
                  "(it excludes zero, censored spans), reversed (opposite sides), new side (it spans "
                  "zero, censored excludes).", ""]


def outcome3(cen: dict, unc: dict) -> list[str]:
    out = ["## Outcome 3: censored minus uncensored (15.13), per cell (descriptive)", "",
           "| K | condition | s42 | s1 | s2 | mean |", "|---|---|---|---|---|---|"]
    for k in KS:
        for c in CONDS:
            d = [cen[rt(c, k, s)] - unc[(c, k, s)] for s in SEEDS]
            out.append(f"| {k} | {c} | " + " | ".join(signed(x) for x in d) + f" | {signed(mean(d))} |")
    return out + ["", "No interval and no reading: censoring also changes the evaluated learners "
                  "(outcome 1).", ""]


def outcome4(cen: dict) -> list[str]:
    out = [f"## Outcome 4: collapse count (test AUC at or below {COLLAPSE})", "",
           "| K | condition | collapsed |", "|---|---|---|"]
    total = 0
    for k in KS:
        for c in CONDS:
            n = sum(cen[rt(c, k, s)] <= COLLAPSE for s in SEEDS)
            total += n
            out.append(f"| {k} | {c} | {n} of {len(SEEDS)} |")
    return out + ["", f"- {total} of {len(cen)} runs collapsed.", ""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper E censored dropout report "
                                 "(docs/paperE_dropout_censored_design.md)")
    ap.add_argument("--logs", default="dropcens_logs")
    ap.add_argument("--data", default="../processed/assist2017")
    ap.add_argument("--checkpoints", default="../checkpoints")
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--out", default="benchmark_final/paperE_dropout_censored/paperE_dropout_censored.md")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    data_dir = Path(a.data)
    check_pins(Path(a.code_root), data_dir, Path(a.checkpoints))
    data = load_dataset(data_dir)
    counts = {k: censor_counts(data, k) for k in KS}
    for k in KS:
        got = {s: counts[k][s]["eligible"] for s in SPLITS}
        if got != ELIGIBLE:
            sys.exit(f"ABORT: eligible split sizes {got}, 15.15 L1 has {ELIGIBLE}")
        got_b = {s: (counts[k][s]["below"], counts[k][s]["below_l1"]) for s in SPLITS}
        if got_b != BELOW[k]:
            sys.exit(f"ABORT: K={k}: (below K, of them label 1) {got_b}, 15.15 L1 has {BELOW[k]}")
    unc = uncensored(Path(a.results))
    cen = read_logs(Path(a.logs), expected(), counts)
    lines = [TITLE, "",
             f"Logs detc_*_<job>.log in {a.logs}: {len(cen)} runs, one completed log each, every log "
             f"with the line `{DET_LINE}` and three window_censor lines equal to the counts below. "
             "Per-seed values are the 4 dp log banners; uncensored values are the 15.13 per-seed rows.",
             "",
             f"Settings: K {list(KS)}; conditions {list(CONDS)}; seeds {list(SEEDS)}; {EPOCHS} epochs; "
             f"metric test AUC; {BOOTS} bootstrap resamples, seed 0; collapse at or below {COLLAPSE}. "
             f"Inputs: RESULTS.md {md5(Path(a.results))}, "
             + ", ".join(f"{k} {v}" for k, v in INPUTS.items()) + ", "
             + ", ".join(f"{k} {v}" for k, v in ENCODERS.items()) + ", "
             + ", ".join(f"{k} {v}" for k, v in PINNED.items()) + ". Eligible split sizes and the "
             "below-K counts (all and label 1) equal 15.15 L1 at both K.", ""]
    lines += outcome1(counts) + per_seed(cen) + outcome2(cen, unc) + outcome3(cen, unc) + outcome4(cen)
    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {hashlib.md5(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
