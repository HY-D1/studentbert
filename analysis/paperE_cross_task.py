from __future__ import annotations

import argparse
import hashlib
import re
import shlex
import sys
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

from analysis.intervals import boot_ci
from analysis.paperE_dropout_det import DET_LINE, NSTUD, mean, q4, row, side, span
from analysis.section5_rerun import (
    BOOTS,
    EXIT,
    GPU,
    NOT_READ,
    SECONDS,
    TEST_AUC,
    interval_text,
    md5,
    minus,
    signed,
    state,
    stats,
    where,
)

PINNED = {"analysis/intervals.py": "967f98569941d0c66223244dd6698543",
          "analysis/paperE_dropout_det.py": "ab37637a65812a0a25e8ac907dfa756c",
          "analysis/section5_rerun.py": "d8f5812405770915c1bfc90806d3376f",
          "scripts/downstream_edubert.py": "c0c5e229037a045ae1e056510f204923",
          "scripts/downstream_edubert_det.py": "a3590ea0f75a23b797d81b51b6ba4f37",
          "src/models/edubert.py": "3c3f4ea6f150a642f3d4557499585b3b",
          "src/data/dataset.py": "5ce5e5f6bf3b95a7c0cd6f3d12ea7daa",
          "src/eval/metrics.py": "96cb03f51327c33d2afb8965c8f714bd",
          "src/estimators/features.py": "a3f9c3d09388dee858712e5b93605484",
          "src/utils.py": "3b844382de8b06fd4d4c7fa006b37f82"}
INPUTS = {"assist2017/sequences.npz": "0006239d1f187ebaccfee00f6329ae2e",
          "assist2017/splits.json": "9868cd385233334a521209428434c105",
          "assist2017/dropout_labels.json": "818fb85ca429e396c065d30bace9f7b7",
          "ednet/sequences.npz": "8940a5e000c447179f4c73d4e9069dd6",
          "ednet/splits.json": "f6f76ac0cc6e05b57318d6947707b8bb",
          "ednet/dropout_labels.json": "0edf72be3f86bcb8f87bdbf0c27429d6",
          "junyi/sequences.npz": "e9024e20c1885f5fed75aaabb0d311ab",
          "junyi/splits.json": "53f5374a399eb9369af2350acff7779a",
          "junyi/dropout_labels.json": "62e6bc5b93a033fd5f551570accb5240"}
ENCODERS = {"assist2017": "e44d549fe95b71a49607f77808796286", "ednet": "aa1f3f581b7a37c689f742fc9cc99e44",
            "junyi": "df122098183e4ab48963872d9b2a1a54"}
SECTIONS = {"KT": ("### 2.1 ", "### 2.2 ", "e7b60e83aee4ab4a13d4afd8e3ec03af"),
            "next-skill": ("### 2.2 ", "## 3. ", "73a42d53b9d650fdeaf4c8cf0fe5d0e1")}
TARGETS = ("assist2017", "ednet", "junyi")
SOURCES = ("ednet", "junyi", "assist2017")
SHORT = {"assist2017": "assist", "ednet": "ednet", "junyi": "junyi"}
EPOCHS = {"assist2017": 30, "ednet": 15, "junyi": 30}
KS = (5, 10)
SEEDS = ("42", "1", "2", "3", "4", "5")
EXTRA_SEEDS = ("6", "7")
OLD_SEEDS = ("42", "1", "2")
REUSED_EDNET = (("scratch", 5), ("ednet", 5), ("scratch", 10), ("junyi", 10))
CHECKS = {"det_re_indomain_dropout_k5_seed42": "det_indomain_dropout_k5_seed42",
          "det_re_drop_ednet_fromjunyi_k10_n3000_seed2": "det_drop_ednet_fromjunyi_k10_n3000_seed2"}
COLLAPSE = Decimal("0.5200")
TOLERANCE = Decimal("0.0002")
TITLE = "# Paper E: matched dropout grid and cross-task consistency"
CELL = re.compile(r"\(([+-]\d\.\d{4}) \[([+-]\d\.\d{4}),([+-]\d\.\d{4})\] \d/6\)")
EPOCH = re.compile(r"^epoch\s+(\d+)\s+loss=\S+\s+val_AUC=(\S+)\s*$", re.M)
LOADED = re.compile(r"encoder tensors from (\S+)")
NEXT_SKILL = {"top-1": re.compile(r"^test top-1 acc\s*:\s*([0-9.]+)\s*$", re.M),
              "macro-top-1": re.compile(r"^test macro-top1\s*:\s*([0-9.]+) ", re.M),
              "macro-OVR AUC": re.compile(r"^test macro-OVR AUC\s*:\s*([0-9.]+) ", re.M)}


class Run(NamedTuple):
    target: str
    source: str
    k: int
    seed: str
    reused: bool


class Result(NamedTuple):
    auc: Decimal | None
    vals: list[str]
    best_val: Decimal | None
    seconds: int


class Recorded(NamedTuple):
    gain: Decimal
    lo: Decimal
    hi: Decimal


def check_pins(root: Path, data: Path, ckpt: Path) -> None:
    files = [(root / rel, want) for rel, want in PINNED.items()]
    files += [(data / rel, want) for rel, want in INPUTS.items()]
    files += [(ckpt / f"edubert_{s}_pretrain_full_encoder.pt", want) for s, want in ENCODERS.items()]
    for path, want in files:
        got = md5(path)
        if got != want:
            sys.exit(f"ABORT: {path} md5 {got}, pinned {want}")


def seeds_of(target: str) -> tuple:
    return SEEDS + EXTRA_SEEDS if target == "ednet" else SEEDS


def condition(target: str, source: str) -> str:
    if source in ("scratch", target):
        return "scratch" if source == "scratch" else "indomain"
    return source if target == "assist2017" else f"from{SHORT[source]}"


def run_name(target: str, source: str, k: int, seed: str) -> str:
    cond = condition(target, source)
    if target == "assist2017":
        return f"det_{cond}_dropout_k{k}_seed{seed}"
    return f"det_drop_{target}_{cond}_k{k}_n3000_seed{seed}"


def grid() -> dict[str, Run]:
    out = {}
    for t in TARGETS:
        for k in KS:
            for src in ("scratch", *SOURCES):
                for s in seeds_of(t):
                    reused = s in OLD_SEEDS if t == "assist2017" else t == "ednet" and (src, k) in REUSED_EDNET
                    out[run_name(t, src, k, s)] = Run(t, src, k, s, reused)
    return out


def arguments(name: str, run: Run) -> str:
    init = "--init scratch"
    if run.source != "scratch":
        init = f"--init pretrained --encoder_ckpt ../checkpoints/edubert_{run.source}_pretrain_full_encoder.pt"
    extra = "" if run.target == "assist2017" else "--n_students 3000 "
    return (f"--task dropout --processed_dir ../processed/{run.target} {init} --k_prefix {run.k} {extra}"
            f"--seed {run.seed} --epochs {EPOCHS[run.target]} --run_type {name}")


def parse(path: Path, name: str, run: Run, new: bool) -> Result:
    text = path.read_text(errors="replace")
    lines = text.splitlines()
    if DET_LINE not in lines:
        sys.exit(f"ABORT: {path.name}: no line {DET_LINE!r}")
    if new:
        args = [shlex.split(ln[6:]) for ln in lines if ln.startswith("args: ")]
        if args != [shlex.split(arguments(name, run))]:
            sys.exit(f"ABORT: {path.name}: args {args}, want {arguments(name, run)}")
        if GPU not in lines[0]:
            sys.exit(f"ABORT: {path.name}: first line {lines[0]!r} does not name a {GPU} GPU")
    init = "scratch" if run.source == "scratch" else "pretrained"
    start = [ln for ln in lines if ln.startswith("device=")]
    tail = f"run=edubert_{run.target}_{name}  init={init}  seed={run.seed}"
    if len(start) != 1 or not start[0].startswith("device=cuda  task=dropout") or not start[0].endswith(tail):
        sys.exit(f"ABORT: {path.name}: device line {start}, want cuda, dropout and {tail!r}")
    want = [] if init == "scratch" else [f"../checkpoints/edubert_{run.source}_pretrain_full_encoder.pt"]
    if LOADED.findall(text) != want:
        sys.exit(f"ABORT: {path.name}: encoder loaded from {LOADED.findall(text)}, want {want}")
    if (NSTUD in text) != (run.target != "assist2017"):
        sys.exit(f"ABORT: {path.name}: n_students warning present={NSTUD in text}, target {run.target}")
    aucs, epochs, secs = TEST_AUC.findall(text), EPOCH.findall(text), SECONDS.findall(text)
    if len(aucs) != 1 or len(secs) != int(new):
        sys.exit(f"ABORT: {path.name}: {len(aucs)} test AUC and {len(secs)} run_seconds lines")
    if [int(e) for e, _ in epochs] != list(range(1, EPOCHS[run.target] + 1)):
        sys.exit(f"ABORT: {path.name}: epoch lines do not run 1 to {EPOCHS[run.target]}")
    return Result(Decimal(aucs[0]), [v for _, v in epochs], max(Decimal(v) for _, v in epochs),
                  int(secs[0]) if new else 0)


def read_new(root: Path, spec: dict[str, Run]) -> tuple[dict[str, Result], list[str]]:
    found, notes = {}, []
    for name, run in spec.items():
        logs: dict[str, list[Path]] = {"completed": [], "failed": [], "killed": []}
        for p in sorted(root.glob(f"{name}_[0-9]*.log")):
            logs[state(p)].append(p)
        ended = logs["completed"] + logs["failed"]
        if len(ended) != 1:
            sys.exit(f"ABORT: {name}: {len(ended)} logs of a finished run ({[p.name for p in ended]}), want 1")
        if logs["completed"]:
            found[name] = parse(ended[0], name, run, True)
        else:
            found[name] = Result(None, [], None, 0)
            notes.append(f"- {ended[0].name}: stopped on a script error; its contrasts are not read.")
        notes += [f"- {p.name}: killed before the end, resubmitted, not used." for p in logs["killed"]]
    return found, notes


def read_reused(root: Path, spec: dict[str, Run]) -> dict[str, Result]:
    found = {}
    for name, run in spec.items():
        logs = [p for p in sorted(root.glob(f"{name}_[0-9]*.log"))
                if TEST_AUC.search(p.read_text(errors="replace"))]
        if len(logs) != 1:
            sys.exit(f"ABORT: {name}: {len(logs)} completed 15.13 logs, want 1")
        if EXIT.search(logs[0].read_text(errors="replace")):
            sys.exit(f"ABORT: {logs[0].name}: has a run_exit line, so it is not a 15.13 log")
        found[name] = parse(logs[0], name, run, False)
    return found


def check_recorded_1513(results: Path, found: dict[str, Result], spec: dict[str, Run]) -> None:
    lines = span(results.read_text().splitlines(), "### 15.13 ", "### 15.14 ")
    order = {"assist2017": OLD_SEEDS, "ednet": ("1", "2", "3", "4", "5", "6", "7", "42")}
    for name, run in spec.items():
        cond = condition(run.target, run.source)
        prefix = f"| {run.k} | {cond} |" if run.target == "assist2017" else f"| {cond} | {run.k} |"
        cells = row(lines, prefix)
        want = Decimal(cells[2 + order[run.target].index(run.seed)])
        if found[name].auc != want:
            sys.exit(f"ABORT: {name}: test AUC {found[name].auc}, RESULTS.md 15.13 has {want}")


def recorded_gains(results: Path, task: str) -> dict[tuple[str, str], Recorded]:
    start, stop, want = SECTIONS[task]
    lines = span(results.read_text().splitlines(), start, stop)
    got = hashlib.md5("\n".join(lines).encode()).hexdigest()
    if got != want:
        sys.exit(f"ABORT: RESULTS.md {start.strip('# ')} text md5 {got}, pinned {want}")
    out = {}
    for t in TARGETS:
        cells = row(lines, f"| {t} ")
        for src, cell in zip(SOURCES, cells[3:6], strict=True):
            m = CELL.search(cells[2] if src == t else cell)
            if not m:
                sys.exit(f"ABORT: RESULTS.md {task}: no gain in the cell of {src} to {t}")
            out[(t, src)] = Recorded(*(Decimal(x) for x in m.groups()))
    return out


def gain(found: dict, target: str, source: str, k: int, seeds: tuple = SEEDS) -> list[Decimal] | None:
    a, b = ([found[run_name(target, s, k, x)].auc for x in seeds] for s in (source, "scratch"))
    return None if None in a or None in b else minus(a, b)


SIGN = {"above": "+", "below": "-", "spans": "0", "not read": "not read"}


def both_signs(a: str, b: str) -> str:
    if "0" in (a, b):
        return "0"
    if "not read" in (a, b):
        return "not read"
    return a if a == b else "0"


def consistency(signs: list[str]) -> str:
    if "+" in signs and "-" in signs:
        return "opposite"
    if "not read" in signs:
        return NOT_READ
    return "same direction" if len(set(signs)) == 1 and signs[0] != "0" else "not settled"


def pairs() -> list[tuple[str, str]]:
    return [(t, s) for t in TARGETS for s in SOURCES]


def pair_label(target: str, source: str) -> str:
    return f"{source} to {target}" + (" (in-domain)" if source == target else "")


def reuse_check(new: dict[str, Result], old: dict[str, Result]) -> list[str]:
    out = ["## Reuse check", "", "| run | new test AUC | 15.13 test AUC | val_AUC lines identical | seconds | "
           "result |", "|---|---|---|---|---|---|"]
    ok = True
    for name, before in CHECKS.items():
        a, b = new[name], old[before]
        same = a.auc == b.auc and a.vals == b.vals
        ok = ok and same
        hits = sum(x == y for x, y in zip(a.vals, b.vals, strict=False))
        out.append(f"| {before} | {a.auc or 'error'} | {b.auc} | {hits} of {len(b.vals)} | {a.seconds} | "
                   f"{'identical' if same else 'differ'} |")
    return out + ["", "- Reuse check: " + ("pass, both runs identical; the 15.13 runs are reused." if ok else
                                           "FAIL, nothing else is generated until an amendment."), ""]


def outcome1(found: dict) -> list[str]:
    head = ["| pair | K | mean | 95% interval | seeds positive | reading |", "|---|---|---|---|---|---|"]
    out = ["## Outcome 1: dropout gain, condition minus scratch by seed (primary, 6 seeds)", ""] + head
    counts = dict.fromkeys(("above", "below", "spans", "not read"), 0)
    strict = 0
    for t, s in pairs():
        for k in KS:
            d = gain(found, t, s, k)
            w = where(d)
            counts[w] += 1
            strict += w in ("above", "below") and (all(x > 0 for x in d) or all(x < 0 for x in d))
            out.append(f"| {pair_label(t, s)} | {k} | {stats(d)} | {interval_text(w)} |")
    out += ["", f"- Outcome 1: of 18 contrasts, {counts['above']} wholly above zero, {counts['below']} wholly "
            f"below, {counts['spans']} inconclusive, {counts['not read']} not read.",
            f"- Strict count (interval excludes zero and all seeds share the sign): {strict} of 18.", "",
            "Secondary, EdNet on its eight seeds:", ""] + head
    for s in SOURCES:
        for k in KS:
            d = gain(found, "ednet", s, k, SEEDS + EXTRA_SEEDS)
            out.append(f"| {pair_label('ednet', s)} | {k} | {stats(d)} | {interval_text(where(d))} |")
    return out + [""]


def outcome2(title: str, kt: dict, ns: dict, ns_label: str, found: dict) -> list[str]:
    out = [f"## {title}", "", f"| pair | KT | {ns_label} | dropout K = 5 | dropout K = 10 | dropout | "
           "reading |", "|---|---|---|---|---|---|---|"]
    counts: dict[str, int] = {"same direction": 0, "opposite": 0, "not settled": 0}
    for p in pairs():
        drop = [SIGN[where(gain(found, *p, k))] for k in KS]
        signs = [kt[p], ns[p], both_signs(*drop)]
        reading = consistency(signs)
        counts[reading] = counts.get(reading, 0) + 1
        out.append(f"| {pair_label(*p)} | {signs[0]} | {signs[1]} | {drop[0]} | {drop[1]} | {signs[2]} | "
                   f"{reading} |")
    return out + ["", "- Of 9 pairs: " + ", ".join(f"{n} {name}" for name, n in counts.items()) + ".", ""]


def outcome3(found: dict) -> list[str]:
    out = ["## Outcome 3: source scale on dropout, larger minus smaller foreign source by seed", "",
           "| target | larger - smaller | K | mean | 95% interval | seeds positive | KT order |",
           "|---|---|---|---|---|---|---|"]
    verdicts = {"above": "carries", "below": "reversed", "spans": "inconclusive", "not read": NOT_READ}
    for t in TARGETS:
        big, small = [s for s in SOURCES if s != t]
        for k in KS:
            d = minus(gain(found, t, big, k), gain(found, t, small, k))
            out.append(f"| {t} | {big} - {small} | {k} | {stats(d)} | {verdicts[where(d)]} |")
    return out + [""]


def ranking(gains: dict[str, Decimal]) -> str:
    text, last = "", None
    for s in sorted(gains, key=lambda x: -gains[x]):
        text += s if last is None else f" {'=' if gains[s] == last else '>'} {s}"
        last = gains[s]
    return text


def same_order(a: dict[str, Decimal], b: dict[str, Decimal]) -> int:
    return sum((a[x] - a[y]) * (b[x] - b[y]) > 0 for x, y in combinations(SOURCES, 2))


def outcome4(found: dict, kt: dict, ns: dict) -> list[str]:
    columns = ("KT", "next-skill", "dropout K = 5", "dropout K = 10")
    out = ["## Outcome 4: source order by mean gain (descriptive)", "",
           "| target | " + " | ".join(columns) + " |", "|---|---|---|---|---|"]
    agree = ["", "Source pairs (of 3) ordered the same way by two columns (a tie counts as not the same):", "",
             "| target | " + " | ".join(f"{a} / {b}" for a, b in combinations(columns, 2)) + " |",
             "|---|" + "---|" * 6]
    for t in TARGETS:
        orders = [{s: rec[(t, s)].gain for s in SOURCES} for rec in (kt, ns)]
        for k in KS:
            d = {s: gain(found, t, s, k) for s in SOURCES}
            orders.append(None if None in d.values() else {s: mean(v) for s, v in d.items()})
        out.append(f"| {t} | " + " | ".join("not read" if o is None else ranking(o) for o in orders) + " |")
        agree.append(f"| {t} | " + " | ".join("not read" if None in (a, b) else str(same_order(a, b))
                                              for a, b in combinations(orders, 2)) + " |")
    return out + agree + [""]


def outcome5(found: dict) -> list[str]:
    out = [f"## Outcome 5: failed training (at or below {COLLAPSE}; descriptive, runs stay in every outcome)",
           "", "| target | K | condition | test AUC | best validation AUC | runs |", "|---|---|---|---|---|---|"]

    def listed(hit: list[str]) -> str:
        return f"{len(hit)}{' (seed ' + ', '.join(hit) + ')' if hit else ''}"

    for t in TARGETS:
        for k in KS:
            for src in ("scratch", *SOURCES):
                runs = {s: found[run_name(t, src, k, s)] for s in seeds_of(t)}
                done = {s: r for s, r in runs.items() if r.auc is not None}
                out.append(f"| {t} | {k} | {condition(t, src)} | "
                           f"{listed([s for s, r in done.items() if r.auc <= COLLAPSE])} | "
                           f"{listed([s for s, r in done.items() if r.best_val <= COLLAPSE])} | {len(done)} |")
    return out + [""]


def recorded_junyi(root: Path) -> dict[tuple[str, int, str], Decimal]:
    out = {}
    for k in KS:
        logs = sorted(root.glob(f"w6_drop_junyi_k{k}_[0-9]*.log"))
        if len(logs) != 1:
            sys.exit(f"ABORT: {len(logs)} recorded logs w6_drop_junyi_k{k}_*.log, want 1")
        text = logs[0].read_text(errors="replace")
        for src in ("scratch", *SOURCES):
            for s in OLD_SEEDS:
                name = f"edubert_junyi_drop_junyi_{condition('junyi', src)}_k{k}_n3000_seed{s}"
                m = re.findall(rf"^=== dropout \({name}, init=\w+\) ===\ntest AUC\s*:\s*([0-9.]+)\s*$", text, re.M)
                if len(m) != 1:
                    sys.exit(f"ABORT: {logs[0].name}: {len(m)} test AUC banners of {name}, want 1")
                out[(src, k, s)] = Decimal(m[0])
    return out


def outcome6(found: dict, rec: dict) -> list[str]:
    out = ["## Outcome 6: Junyi, new minus recorded test AUC at the same seed (descriptive)", "",
           "| K | condition | s42 | s1 | s2 |", "|---|---|---|---|---|"]
    diffs = []
    for k in KS:
        for src in ("scratch", *SOURCES):
            new = [found[run_name("junyi", src, k, s)].auc for s in OLD_SEEDS]
            d = [None if a is None else a - rec[(src, k, s)] for a, s in zip(new, OLD_SEEDS, strict=True)]
            diffs += [abs(x) for x in d if x is not None]
            out.append(f"| {k} | {condition('junyi', src)} | "
                       + " | ".join("error" if x is None else signed(x) for x in d) + " |")
    return out + ["", f"- Equal at 4 dp: {sum(x == 0 for x in diffs)} of {len(diffs)}; largest absolute "
                  f"difference {max(diffs)}.", ""]


def read_next_skill(root: Path) -> dict[tuple[str, str, str], dict[str, Decimal]]:
    out = {}
    for t in TARGETS:
        for src in ("scratch", *SOURCES):
            cond = "scratch" if src == "scratch" else "indomain" if src == t else f"from{SHORT[src]}"
            for s in SEEDS:
                stem = f"ns_{SHORT[t]}_{cond}_n3000_seed{s}"
                logs = sorted(root.glob(f"{stem}_[0-9]*.log"))
                if len(logs) != 1:
                    sys.exit(f"ABORT: {len(logs)} logs {stem}_*.log, want 1")
                text = logs[0].read_text(errors="replace")
                init = "scratch" if src == "scratch" else "pretrained"
                if f"=== next_skill (edubert_{t}_{stem}, init={init}) ===" not in text:
                    sys.exit(f"ABORT: {logs[0].name}: no next_skill banner of {stem}, init={init}")
                values = {m: rx.findall(text) for m, rx in NEXT_SKILL.items()}
                if any(len(v) != 1 for v in values.values()):
                    sys.exit(f"ABORT: {logs[0].name}: metric lines {values}, want one of each")
                out[(t, src, s)] = {m: Decimal(v[0]) for m, v in values.items()}
    return out


def next_skill_gain(ns: dict, metric: str, target: str, source: str) -> list[Decimal]:
    return [ns[(target, source, s)][metric] - ns[(target, "scratch", s)][metric] for s in SEEDS]


def check_next_skill(ns: dict, rec: dict) -> None:
    for p in pairs():
        d = next_skill_gain(ns, "macro-OVR AUC", *p)
        got = (mean(d), *boot_ci(d, BOOTS))
        if any(abs(a - b) > TOLERANCE for a, b in zip(got, rec[p], strict=True)):
            sys.exit(f"ABORT: next-skill {p}: macro-OVR gain {[str(q4(x)) for x in got]} from the logs, RESULTS.md "
                     f"2.2 has {[str(x) for x in rec[p]]} (tolerance {TOLERANCE})")


def outcome7(ns: dict, kt_signs: dict, found: dict) -> list[str]:
    out = ["## Outcome 7: next-skill at N = 3000 on top-1 and macro-top-1 (retrospective, existing runs)", "",
           "| metric | pair | mean | 95% interval | seeds positive | reading |", "|---|---|---|---|---|---|"]
    signs = {}
    for metric in ("top-1", "macro-top-1"):
        for p in pairs():
            d = next_skill_gain(ns, metric, *p)
            signs[(metric, p)] = SIGN[where(d)]
            out.append(f"| {metric} | {pair_label(*p)} | {stats(d)} | {interval_text(where(d))} |")
    macro = {p: signs[("macro-top-1", p)] for p in pairs()}
    return out + [""] + outcome2("Outcome 7, cross-task consistency with next-skill read on macro-top-1", kt_signs,
                                 macro, "next-skill (macro-top-1)", found)


def per_seed(found: dict, spec: dict[str, Run]) -> list[str]:
    out = ["## Per-seed test AUC", "", "Values marked * are reused from 15.13.", "",
           "| target | K | condition | " + " | ".join(f"s{s}" for s in SEEDS + EXTRA_SEEDS) + " | mean of 6 |",
           "|---|---|---|" + "---|" * 9]
    for t in TARGETS:
        for k in KS:
            for src in ("scratch", *SOURCES):
                cells, primary = [], []
                for s in SEEDS + EXTRA_SEEDS:
                    if s not in seeds_of(t):
                        cells.append("n/a")
                        continue
                    name = run_name(t, src, k, s)
                    v = found[name].auc
                    cells.append("error" if v is None else f"{v}{'*' if spec[name].reused else ''}")
                    primary += [v] if s in SEEDS else []
                m = "not read" if None in primary else q4(mean(primary))
                out.append(f"| {t} | {k} | {condition(t, src)} | " + " | ".join(cells) + f" | {m} |")
    return out + [""]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper E cross-task report (docs/paperE_dropout_matched_design.md)")
    ap.add_argument("--stage", choices=("check", "all"), required=True)
    ap.add_argument("--logs", default="dropgrid_logs")
    ap.add_argument("--reused_logs", default="dropdet_logs")
    ap.add_argument("--recorded_logs", default=".")
    ap.add_argument("--data", default="../processed")
    ap.add_argument("--checkpoints", default="../checkpoints")
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--out", default=None)
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    name = "reuse_check" if a.stage == "check" else "paperE_cross_task"
    out = Path(a.out or f"benchmark_final/paperE_cross_task/{name}.md")
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    check_pins(Path(a.code_root), Path(a.data), Path(a.checkpoints))
    results, logs = Path(a.results), Path(a.logs)
    spec = grid()
    checks = {n: spec[old] for n, old in CHECKS.items()}
    old_spec = {n: r for n, r in spec.items() if r.reused}
    new_spec = {n: r for n, r in spec.items() if not r.reused} if a.stage == "all" else {}
    known = set(checks) | set(new_spec)
    stray = [p.name for p in sorted(logs.glob("det_*.log")) if re.sub(r"_\d+\.log$", "", p.name) not in known]
    if stray:
        sys.exit(f"ABORT: unexpected logs {stray[:3]}")
    new, notes = read_new(logs, checks | new_spec)
    old = read_reused(Path(a.reused_logs), old_spec)
    check_recorded_1513(results, old, old_spec)
    pins = [f"RESULTS.md {md5(results)}"] + [f"{k} {v}" for k, v in (PINNED | INPUTS).items()]
    pins += [f"edubert_{k}_pretrain_full_encoder.pt {v}" for k, v in ENCODERS.items()]
    lines = [TITLE, "", f"Stage {a.stage}. New runs: {len(new)} in {a.logs}, one finished log each, with the line "
             f"`{DET_LINE}`, a {GPU} GPU and exactly the arguments of the design. Reused runs: {len(old)} in "
             f"{a.reused_logs}, test AUCs equal to the per-seed tables of RESULTS.md 15.13.", "",
             f"Settings: metric test AUC (4 dp log banners); primary seeds {', '.join(SEEDS)}, EdNet also "
             f"{', '.join(EXTRA_SEEDS)}; {BOOTS} bootstrap resamples over seeds, seed 0, equal-tail 95%. "
             f"Inputs: {', '.join(pins)}.", "",
             f"GPU time of the completed new runs: {sum(r.seconds for r in new.values())} seconds.", ""]
    lines += notes + [""] if notes else ["No failed or killed run.", ""]
    check = reuse_check(new, old)
    if a.stage == "all" and not any(x.startswith("- Reuse check: pass") for x in check):
        sys.exit("ABORT: the reuse check fails, so the 15.13 runs are not reused; an amendment is needed")
    lines += check
    if a.stage == "all":
        found = old | new
        kt, ns_rec = recorded_gains(results, "KT"), recorded_gains(results, "next-skill")
        ns = read_next_skill(Path(a.recorded_logs))
        check_next_skill(ns, ns_rec)
        kt_signs, ns_signs = ({p: SIGN[side(r.lo, r.hi)] for p, r in rec.items()} for rec in (kt, ns_rec))
        lines += outcome1(found)
        lines += outcome2("Outcome 2: cross-task consistency", kt_signs, ns_signs, "next-skill (macro-OVR AUC)", found)
        lines += outcome3(found) + outcome4(found, kt, ns_rec) + outcome5(found)
        lines += outcome6(found, recorded_junyi(Path(a.recorded_logs))) + outcome7(ns, kt_signs, found)
        lines += per_seed(found, spec)
    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {md5(out)}")


if __name__ == "__main__":
    main()
