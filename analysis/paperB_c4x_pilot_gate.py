from __future__ import annotations

import argparse
import csv
import importlib
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from analysis import paperB_b9_pilot_gate as pg
from tools import c4_pilot_gate as kt
from tools.ft_rerun_gap_s2 import q

PINNED = pg.PINNED | {
    "docs/paperB_c4_lower_edge_design.md": "38ebe04ca534a85ce39c36bd130ea239",
    "analysis/paperB_b9_pilot_gate.py": "75177c820d9771bd72544721280d6895",
    "scripts/finetune_edubert.py": "6e2f70315b430e873c2e94f032309aed",
    "tools/c4_pilot_gate.py": "3713dc4472906d4ad900e5a0325a2d9d"}
KT_VALUES_MD5 = "65b306fe583090d1ee44b51dddacf2db"
NLP_NEW, NLP_RERUN = "5e-6", pg.RATES[0]
KT_NEW, KT_RERUN = "1e-4", "3e-4"
MARGIN = Decimal("0.001")
GPU = "gpu=Tesla V100-SXM2"
EXIT = re.compile(r"c4x_exit=(\d+) run=(\S+)")
KT_EXIT = re.compile(r"^run_exit=(\d|[1-9]\d|1[01]\d|12[0-7])$", re.M)
HIDDEN = re.compile(r"val_|AUC|ECE")
STORAGE = "OSError before training"
SECONDS = re.compile(r"^run_seconds=(\d+)$", re.M)
TITLE = "# Paper B C4 lower edge: pilot gate, {} (docs/paperB_c4_lower_edge_design.md)"


def nlp_id(folder: str, c: pg.Cell) -> str:
    return pg.ft.out_path(folder, c.task, c.model, c.pooling, c.seed).as_posix()


NLP_GRID = {nlp_id(f"b9x_lr{NLP_NEW}", c): c for c in (
    pg.Cell(NLP_NEW, m, t, p, s) for m in pg.MODELS for t in pg.TASKS for p in pg.POOLINGS for s in pg.SEEDS)}
NLP_RERUNS = {nlp_id(f"b9x_rerun_lr{NLP_RERUN}", c): c for c in (
    pg.Cell(NLP_RERUN, m, "rte", "cls", 42) for m in pg.MODELS)}
NLP_PILOT = NLP_RERUNS | {k: c for k, c in NLP_GRID.items() if (c.task, c.pooling, c.seed) == ("rte", "cls", 42)}


def exception_of(lines: list[str]) -> type | None:
    start = max((i for i, x in enumerate(lines) if x.startswith('File "')), default=-1)
    for x in lines[start + 1:]:
        if m := re.match(r"([A-Za-z_][\w.]*)(?::|$)", x):
            module, _, name = m[1].rpartition(".")
            try:
                found = getattr(importlib.import_module(module or "builtins"), name, None)
            except (ImportError, ValueError):
                continue
            if isinstance(found, type) and issubclass(found, BaseException):
                return found
    return None


def stop_of(lines: list[str], log: str) -> pg.Stop:
    lines = lines or ["no message"]
    if issubclass(exception_of(lines) or object, OSError) and not any(x.startswith("epoch") for x in lines):
        return pg.Stop(STORAGE, lines[-1], log)
    return pg.Stop(pg.kind_of(lines), lines[-1], log)


def history(name: str, stops: list[pg.Stop], finished: bool) -> tuple[list[str], list[str]]:
    if [s.kind for s in stops] == [STORAGE]:
        if finished:
            return [], [f"- finished on its one resubmission after an {STORAGE}: {name} ({stops[0].log})"]
        sys.exit(f"ABORT: {name} stopped on an {STORAGE} ({stops[0].log}); resubmit it once, with RETRY")
    return [f"{s.kind} ({s.log}): {'message withheld' if HIDDEN.search(s.text) else s.text}" for s in stops], []


def read_stops(t4: Path) -> dict[str, list[pg.Stop]]:
    stops: dict[str, list[pg.Stop]] = {}
    for log in sorted(t4.glob("b9x_*/logs/*.log")):
        since: list[str] = []
        for line in log.read_text(errors="replace").splitlines():
            m = EXIT.fullmatch(line)
            if not m:
                since += [line.strip()] if line.strip() else []
                continue
            if m[2] not in NLP_GRID and m[2] not in NLP_RERUNS:
                sys.exit(f"ABORT: {log.name}: {m[2]} is outside the grid")
            if 1 <= int(m[1]) <= 127:
                stops.setdefault(m[2], []).append(stop_of(since, log.name))
            since = []
    return stops


def recorded_run(t4: Path, c: pg.Cell) -> dict:
    path = t4 / pg.run_id(c._replace(rate=NLP_RERUN))
    record = pg.read_run(path)
    if record is None:
        sys.exit(f"ABORT: no recorded run {path}")
    return record


def nlp_problems(record: dict, ref: dict, c: pg.Cell) -> list[str]:
    out = pg.problems(record, ref, c)
    if record.get("train_fingerprint") != ref["train_fingerprint"]:
        out.append(f"train_fingerprint {record.get('train_fingerprint')!r}, want {ref['train_fingerprint']!r}")
    return out


def nlp(t4: Path) -> tuple[list[str], list[str], str]:
    stops = read_stops(t4)
    runs = pg.load_runs(t4, NLP_PILOT, stops)
    rows, notes, retried, same = [], [], [], 0
    for name, c in NLP_PILOT.items():
        got, ref = runs[name], recorded_run(t4, c)
        rerun = ""
        finished = not isinstance(got, pg.Stop)
        why, note = history(name, stops.get(name, []), finished)
        retried += note
        if finished:
            why += nlp_problems(got, ref, c)
        if name in NLP_RERUNS and not why:
            gaps = [abs(a["val_acc"] - b["val_acc"]) for a, b in zip(got["epochs"], ref["epochs"], strict=True)]
            equal = gaps.count(0)
            same += equal == pg.EPOCHS
            rerun = f"{equal} of {pg.EPOCHS} epochs equal, largest gap {q(max(gaps))}"
        notes += [f"- FAIL: {name}: {x}" for x in why]
        seconds = q(got["total_s"], 1) if finished else "none"
        rows.append(f"| {c.model} | {c.rate} | {'FAIL' if why else 'pass'} | {seconds} | {rerun} |")
    lines = ["RTE, [CLS] input, seed 42.", "", "| encoder | rate | settings | total_s | rerun against 14.25 |",
             "|---|---|---|---|---|", *rows, "", *(notes or ["No failed run."]), *retried]
    fails = [f"{len({n.split(': ')[1] for n in notes})} runs fail"] if notes else []
    if same != len(NLP_RERUNS):
        fails.append("rerun check failed")
    return lines, fails, f"{same} of {len(NLP_RERUNS)} reruns repeat the recorded run"


def kt_run_type(target: str, source: str, seed: int) -> str:
    return f"c4x_{target}_from{source}_lr{KT_NEW}_n3000_seed{seed}"


def kt_rerun_type(source: str) -> str:
    return f"c4x_rerun_{kt.TARGET}_from{source}_lr{KT_RERUN}_n3000_seed{kt.SEED}"


def kt_logs(logs: Path, run_type: str) -> tuple[Path | None, list[pg.Stop]]:
    good, stops = [], []
    for p in sorted(logs.glob(f"{run_type}_[0-9]*.log")):
        text = p.read_text(errors="replace")
        m = KT_EXIT.search(text)
        if m and m[1] == "0":
            good.append(p)
        elif m:
            stops.append(stop_of([x.strip() for x in text.splitlines() if x.strip() and not x.startswith("run_")],
                                 p.name))
    if len(good) > 1:
        sys.exit(f"ABORT: {len(good)} finished logs of {run_type}")
    if not good and not stops:
        sys.exit(f"ABORT: {run_type} is missing, killed or interrupted without a script error; resubmit its job")
    return (good[0] if good else None), stops


def kt_values(text: str) -> dict[str, Decimal]:
    return {"test AUC": Decimal(kt.TEST_AUC.findall(text)[-1]),
            "best validation AUC": max(Decimal(v) for _, _, v in kt.EPOCH.findall(text))}


def kt_recorded(path: Path) -> dict[str, dict[str, Decimal]]:
    with path.open(newline="") as fh:
        out = {r["source"]: {"test AUC": Decimal(r["test_auc"]), "best validation AUC": Decimal(r["best_val_auc"])}
               for r in csv.DictReader(fh, delimiter="\t")
               if (r["target"], r["rate"], r["seed"]) == (kt.TARGET, KT_RERUN, str(kt.SEED))}
    if set(out) != set(kt.SOURCES):
        sys.exit(f"ABORT: {path} has {len(out)} recorded runs of {kt.TARGET} at {KT_RERUN}, seed {kt.SEED}")
    return out


def signed(x: Decimal | Fraction, places: int = 4) -> str:
    return f"{q(Fraction(x), places):+}"


def rerun_check(diffs: dict[str, dict[str, Decimal]]) -> tuple[list[str], bool]:
    lines, ok = [], True
    for k in ("test AUC", "best validation AUC"):
        m = sum(Fraction(d[k]) for d in diffs.values()) / len(diffs)
        within = abs(m) <= Fraction(MARGIN)
        ok &= within
        lines.append(f"- Rerun minus recorded, {k}: mean {signed(m, 5)} over {len(diffs)} sources, "
                     f"{'within' if within else 'beyond'} {MARGIN}.")
    return lines, ok


def knowledge_tracing(logs: Path, ckpt_dir: Path, values: Path) -> tuple[list[str], list[str], str]:
    recorded = kt_recorded(values)
    rows, notes, retried, diffs = [], [], [], {}
    for source in kt.SOURCES:
        for run_type, rate in ((kt_rerun_type(source), KT_RERUN), (kt_run_type(kt.TARGET, source, kt.SEED), KT_NEW)):
            log, stops = kt_logs(logs, run_type)
            why, note = history(run_type, stops, log is not None)
            retried += note
            text = log.read_text(errors="replace") if log else ""
            if log:
                why += kt.check_run(f"edubert_{kt.TARGET}_{run_type}", [log], ckpt_dir, source, rate)[1]
                if GPU not in text:
                    why.append(f"{log.name}: the log does not name a {GPU.partition('=')[2]}")
            cells = ["", ""]
            if rate == KT_RERUN and not why:
                got = kt_values(text)
                diffs[source] = {k: got[k] - recorded[source][k] for k in got}
                cells = [signed(x) for x in diffs[source].values()]
            notes += [f"- FAIL: {run_type}: {x}" for x in why]
            seconds = SECONDS.search(text)
            rows.append(f"| {source} | {rate} | {'FAIL' if why else 'pass'} | {seconds[1] if seconds else 'none'} | "
                        f"{' | '.join(cells)} |")
    lines = [f"{kt.TARGET}, seed {kt.SEED}.", "", "| source | rate | settings | seconds | rerun minus recorded test AUC "
             "| rerun minus recorded best validation AUC |", "|---|---|---|---|---|---|", *rows, "",
             *(notes or ["No failed run."]), *retried]
    fails = [f"{len({n.split(': ')[1] for n in notes})} runs fail"] if notes else []
    if len(diffs) < len(kt.SOURCES):
        return lines, [*fails, "rerun check not computed"], f"{len(diffs)} of {len(kt.SOURCES)} reruns usable"
    check, ok = rerun_check(diffs)
    return [*lines, "", *check], fails if ok else [*fails, "rerun check failed"], "both mean rerun differences printed"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="C4 lower-edge pilot gate (docs/paperB_c4_lower_edge_design.md)")
    ap.add_argument("benchmark", choices=("nlp", "kt"))
    ap.add_argument("--t4", default=pg.T4)
    ap.add_argument("--logs", default="c4x_logs")
    ap.add_argument("--ckpt_dir", default="../checkpoints")
    ap.add_argument("--kt_values", default="benchmark_final/c4_lr_sweep_values.tsv")
    ap.add_argument("--out", help="default benchmark_final/paperB_c4x/pilot_gate_<benchmark>.md")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out or f"benchmark_final/paperB_c4x/pilot_gate_{a.benchmark}.md")
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    pins = {Path(a.code_root) / k: v for k, v in PINNED.items()}
    if a.benchmark == "kt":
        pins[Path(a.kt_values)] = KT_VALUES_MD5
    pg.check_pins(pins)
    if a.benchmark == "nlp":
        name = "NLP"
        lines, fails, reruns = nlp(Path(a.t4))
    else:
        name = "knowledge tracing"
        lines, fails, reruns = knowledge_tracing(Path(a.logs), Path(a.ckpt_dir), Path(a.kt_values))
    text = "\n".join([TITLE.format(name), "", *lines, "", "Code and inputs (md5): "
                      + ", ".join(f"{p.name} {v}" for p, v in pins.items()) + ".", "",
                      f"GATE: {'FAIL' if fails else 'pass'} ({'; '.join([*fails, reruns])})", ""])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {pg.md5(out)}")
    if fails:
        sys.exit(f"ABORT: the {name} pilot gate failed; no more of its runs until an amendment")


if __name__ == "__main__":
    main()
