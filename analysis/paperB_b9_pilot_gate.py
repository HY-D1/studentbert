from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

from scripts import task4_early_ft as ft
from tools.ft_rerun_gap_s2 import CUBLAS, q

PINNED = {"docs/paperB_b9_c4_nlp_design.md": "35ca007b1b544d3b98ec78fb042f857d",
          "scripts/task4_early_ft.py": "9c87a401c955fc90aca772e5c17cbf08",
          "scripts/task4_early_ft_det.py": "9a6487a5ec294ea2b50b77b6d471fa73",
          "scripts/task4_extract.py": "ba2d74375ac4e58924838e11bb457b4e",
          "src/rounding.py": "e1e87995288c37c6fe896e7fc2b28085",
          "tools/compare_ft_epochs.py": "16fbc8a6b27de3bec529729e1dec032e",
          "tools/ft_rerun_gap.py": "efcf95e7f1350328ae1edbc62eeb0f94",
          "tools/ft_rerun_gap_s2.py": "a4ab591f3c8549dfcf6e22d87967adaf"}
T4 = "/projects/algl/dai.hany/task4"
REF = "5e-5"
RATES = ("1.5e-5", REF, "1.5e-4")
MODELS = ft.ex.MODELS
TASKS = ("agnews", "mnli", "qnli", "rte", "airline")
POOLINGS = ("cls", "mean")
SEEDS = (42, 1, 2)
NOISE_SEEDS = (3, 4, 5)
EPOCHS = 10
ENVIRONMENT = {"gpu": "Tesla V100-SXM2-32GB", "torch": "2.5.1+cu121", "transformers": "4.46.3"}
SAME_AS_REFERENCE = ("n_train", "n_val", "train_idx_md5", "val_idx_md5", "batch_size", "max_length")
EXIT = re.compile(r"b9_exit=(\d+) run=(\S+)")
DETERMINISM = re.compile(r"RuntimeError: .*use_deterministic_algorithms\(True\)")
NAN_LOSS = re.compile(r"ValueError: bad epoch record .*'train_loss': nan")
TITLE = "# Paper B B9: pilot gate of the NLP learning-rate sweep (docs/paperB_b9_c4_nlp_design.md)"


class Cell(NamedTuple):
    rate: str
    model: str
    task: str
    pooling: str
    seed: int


class Stop(NamedTuple):
    kind: str
    text: str
    log: str


def run_id(c: Cell) -> str:
    return ft.out_path(f"b9_lr{c.rate}", c.task, c.model, c.pooling, c.seed).as_posix()


GRID = {run_id(c): c for c in (Cell(r, m, t, p, s) for r in RATES for m in MODELS for t in TASKS
                               for p in POOLINGS for s in SEEDS + (NOISE_SEEDS if r == REF else ()))}
PILOT = {k: c for k, c in GRID.items() if (c.task, c.pooling, c.seed) == ("rte", "cls", 42)}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_pins(files: dict[Path, str]) -> None:
    for path, want in files.items():
        got = md5(path)
        if got != want:
            sys.exit(f"ABORT: {path} md5 {got}, pinned {want}")


def kind_of(lines: list[str]) -> str:
    if any(DETERMINISM.match(x) for x in lines):
        return "determinism error"
    return "NaN training loss" if NAN_LOSS.match(lines[-1]) else "script error"


def read_stops(t4: Path) -> dict[str, list[Stop]]:
    stops: dict[str, list[Stop]] = {}
    for log in sorted(t4.glob("b9_lr*/logs/*.log")):
        since: list[str] = []
        for line in log.read_text(errors="replace").splitlines():
            m = EXIT.fullmatch(line)
            if not m:
                since += [line.strip()] if line.strip() else []
                continue
            if m[2] not in GRID:
                sys.exit(f"ABORT: {log.name}: {m[2]} is outside the grid")
            if 1 <= int(m[1]) <= 127:
                since = since or ["no message"]
                stops.setdefault(m[2], []).append(Stop(kind_of(since), since[-1], log.name))
            since = []
    return stops


def read_run(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    return record if "deterministic" in record else None


def load_runs(t4: Path, cells: dict[str, Cell], stops: dict) -> dict[str, dict | Stop]:
    runs, open_runs = {}, []
    for name in cells:
        record = read_run(t4 / name)
        if record is not None:
            runs[name] = record
        elif name in stops and not (t4 / name).exists():
            runs[name] = stops[name][-1]
        else:
            open_runs.append(name)
    if open_runs:
        sys.exit(f"ABORT: {len(open_runs)} runs are missing, killed or interrupted without a script error; "
                 f"resubmit their jobs, first {open_runs[:3]}")
    return runs


def reference(t4: Path, c: Cell) -> dict:
    folder = "early_ft10" if c.seed in SEEDS else "early_ft10_fresh"
    path = ft.out_path(str(t4 / folder), c.task, c.model, c.pooling, c.seed)
    if not path.is_file():
        sys.exit(f"ABORT: no 12.29 run {path}")
    return json.loads(path.read_text())


def problems(record: dict, ref: dict, c: Cell) -> list[str]:
    want = {**c._asdict(), "lr": float(c.rate), "deterministic": True, "cublas_workspace": CUBLAS,
            **ENVIRONMENT, **{k: ref[k] for k in SAME_AS_REFERENCE}}
    del want["rate"]
    out = [f"{k} {record.get(k)!r}, want {v!r}" for k, v in want.items() if record.get(k) != v]
    try:
        ft.check_epochs(record, EPOCHS)
    except (KeyError, ValueError):
        out.append(f"the epochs are not 1 to {EPOCHS} with valid values")
    return out


def verdict(c: Cell, got: dict | Stop, ref: dict) -> tuple[str, list[str]]:
    if isinstance(got, Stop):
        if got.kind == "NaN training loss":
            return ("numerical failure" if c.rate == RATES[-1] else "FAIL"), [f"{got.kind} ({got.log})"]
        text = "message withheld, it holds an accuracy" if "val_acc" in got.text else got.text
        return "FAIL", [f"{got.kind} ({got.log}): {text}"]
    bad = problems(got, ref, c)
    return ("FAIL" if bad else "pass"), bad


def report(t4: Path) -> tuple[list[str], bool]:
    runs = load_runs(t4, PILOT, read_stops(t4))
    rows, notes, results = [], [], []
    for name, c in PILOT.items():
        got, ref = runs[name], reference(t4, c)
        result, why = verdict(c, got, ref)
        results.append(result)
        notes += [f"- {result}: {name}: {x}" for x in why]
        seconds = "none" if isinstance(got, Stop) else q(got["total_s"], 1)
        rows.append(f"| {c.model} | {c.rate} | {result} | {seconds} | "
                    f"{q(ref['total_s'], 1) if c.rate == REF else ''} |")
    passed = "FAIL" not in results
    lines = ["| encoder | rate | result | total_s | total_s of the 12.29 run |", "|---|---|---|---|---|",
             *rows, "", *(notes or ["No failed run."]), "",
             f"GATE: {'pass' if passed else 'FAIL'} ({results.count('pass')} of {len(results)} runs pass, "
             f"{results.count('numerical failure')} numerical failures at {RATES[-1]}, "
             f"{results.count('FAIL')} failed)"]
    return lines, passed


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="B9 pilot gate (docs/paperB_b9_c4_nlp_design.md)")
    ap.add_argument("--t4", default=T4)
    ap.add_argument("--out", default="benchmark_final/paperB_b9/pilot_gate.md")
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    check_pins({Path(a.code_root) / k: v for k, v in PINNED.items()})
    lines, passed = report(Path(a.t4))
    text = "\n".join([TITLE, "", "RTE, [CLS] input, seed 42, all encoders and rates. Code: "
                      + ", ".join(f"{k} {v}" for k, v in PINNED.items()) + ".", "", *lines, ""])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {md5(out)}")
    if not passed:
        sys.exit("ABORT: the pilot gate failed; nothing more is generated until an amendment")


if __name__ == "__main__":
    main()
