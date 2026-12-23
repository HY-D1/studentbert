from __future__ import annotations

import argparse
import ast
import hashlib
import re
import shlex
import sys
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

from analysis.intervals import boot_ci
from analysis.paperE_dropout_det import DET_LINE, mean, q4, row, side, span, verdict
from scripts.finetune_edubert_det import load_target

PINNED = {"analysis/intervals.py": "967f98569941d0c66223244dd6698543",
          "analysis/paperE_dropout_det.py": "ab37637a65812a0a25e8ac907dfa756c",
          "scripts/finetune_edubert.py": "6e2f70315b430e873c2e94f032309aed",
          "scripts/finetune_edubert_det.py": "87d4d09036e5c0727002756d3dbbdfbf",
          "src/data/dataset.py": "5ce5e5f6bf3b95a7c0cd6f3d12ea7daa",
          "src/models/edubert.py": "3c3f4ea6f150a642f3d4557499585b3b",
          "src/eval/metrics.py": "96cb03f51327c33d2afb8965c8f714bd",
          "src/estimators/features.py": "a3f9c3d09388dee858712e5b93605484",
          "src/utils.py": "3b844382de8b06fd4d4c7fa006b37f82"}
INPUTS = {"sequences.npz": "0006239d1f187ebaccfee00f6329ae2e",
          "splits.json": "9868cd385233334a521209428434c105"}
ENCODERS = {"full": ("edubert_ednet_pretrain_full_encoder.pt", "aa1f3f581b7a37c689f742fc9cc99e44"),
            "skill_only": ("edubert_ednet_pretrain_ednet_skill_only_encoder.pt",
                           "94fd45c0d67f3a3793736c754930a908"),
            "correct_only": ("edubert_ednet_pretrain_ednet_correct_only_encoder.pt",
                             "9ddc8cde9969645329410b3e6493c5c2")}
CONDS = ("full", "skill_only", "correct_only", "scratch")
SEEDS = ("42", "1", "2", "3", "4", "5")
KS = (10, 20, 40, 80, 160, 320, 512)
SIZES = {36: (660, 10), 144: (220, 40)}
KEPT = {10: 13660, 20: 27303, 40: 54528, 80: 108463, 160: 210048, 320: 376117, 512: 518536}
LEARNERS = 1366
FULL_K = 512
EPOCHS = 30
BOOTS = 20000
PILOT = (("full", "k10"), ("skill_only", "k512"))
GPU = "V100-SXM2"
VOCAB = ("skill_emb.", "skill_head.")
TITLE = "# Section 5 truncation rerun with the pretrained positional table kept"
NOT_READ = "not read (a run stopped on a script error)"
LOG_NAME = re.compile(r"(s5r_[a-z0-9_]+?_seed\d+(?:_rep2)?)_(\d+)\.log")
TEST_AUC = re.compile(r"^test AUC\s*:\s*([0-9.]+)\s*$", re.M)
EPOCH = re.compile(r"^(epoch\s+(\d+)\s+train_loss=\S+\s+val_AUC=\S+)\s*$", re.M)
EXIT = re.compile(r"^run_exit=(\d+)\s*$", re.M)
SECONDS = re.compile(r"^run_seconds=(\d+)\s*$", re.M)
LOADED = re.compile(r"^loaded \d+/\d+ tensors from (\S+)", re.M)
SKIPPED = re.compile(r"^\s*skipped \d+ vocab-specific tensors \(cross-dataset\): (\[.*\])\s*$", re.M)


class Run(NamedTuple):
    cond: str
    epochs: int
    learners: int
    args: str


class Result(NamedTuple):
    auc: Decimal | None
    epoch_lines: list[str]
    seconds: int
    log: str


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_pins(root: Path, data_dir: Path, ckpt: Path) -> None:
    files = [(root / rel, want) for rel, want in PINNED.items()]
    files += [(data_dir / name, want) for name, want in INPUTS.items()]
    files += [(ckpt / name, want) for name, want in ENCODERS.values()]
    for path, want in files:
        got = md5(path)
        if got != want:
            sys.exit(f"ABORT: {path} md5 {got}, pinned {want}")


def signed(x: Decimal) -> str:
    v = q4(x)
    return f"+{abs(v)}" if v >= 0 else str(v)


def run_name(cond: str, cell: str, seed: str, rep: str = "") -> str:
    return f"s5r_{cond}_{cell}_seed{seed}{rep}"


def make_run(cond: str, cell: str, seed: str, rep: str = "") -> Run:
    size = int(cell[1:])
    if cell[0] == "k":
        epochs, learners, window = EPOCHS, LEARNERS, f"--max_seq_len {size} --epochs {EPOCHS}"
    else:
        epochs, learners = SIZES[size][0], size
        window = f"--max_seq_len {FULL_K} --n_students {size} --epochs {epochs}"
    init = "--init scratch"
    if cond in ENCODERS:
        init = f"--init pretrained --encoder_ckpt ../checkpoints/{ENCODERS[cond][0]}"
    return Run(cond, epochs, learners,
               f"--processed_dir ../processed/assist2017 {init} {window} --model_max_len {FULL_K} "
               f"--seed {seed} --ckpt_dir ../checkpoints/section5_rerun "
               f"--run_type {run_name(cond, cell, seed, rep)}")


def expected(stage: str) -> dict[str, Run]:
    out = {run_name(c, cell, "42", rep): make_run(c, cell, "42", rep)
           for c, cell in PILOT for rep in ("", "_rep2")}
    if stage == "all":
        cells = [f"k{k}" for k in KS] + [f"n{n}" for n in SIZES]
        out |= {run_name(c, cell, s): make_run(c, cell, s) for cell in cells for c in CONDS for s in SEEDS}
    return out


def state(path: Path) -> str:
    codes = EXIT.findall(path.read_text(errors="replace"))
    if len(codes) > 1:
        sys.exit(f"ABORT: {path.name}: {len(codes)} run_exit lines, want at most 1")
    if not codes or int(codes[0]) > 127:
        return "killed"
    return "completed" if codes[0] == "0" else "failed"


def check_setup(path: Path, name: str, spec: Run) -> None:
    lines = path.read_text(errors="replace").splitlines()
    seed = re.search(r"_seed(\d+)", name)[1]
    init = "pretrained" if spec.cond in ENCODERS else "scratch"
    if not lines or GPU not in lines[0]:
        sys.exit(f"ABORT: {path.name}: first line {lines[:1]} does not name a {GPU} GPU")
    if DET_LINE not in lines:
        sys.exit(f"ABORT: {path.name}: no line {DET_LINE!r}")
    args = [shlex.split(ln[6:]) for ln in lines if ln.startswith("args: ")]
    if args != [shlex.split(spec.args)]:
        sys.exit(f"ABORT: {path.name}: args {args}, want {spec.args}")
    want_md5 = [f"encoder_md5={ENCODERS[spec.cond][1]}"] if spec.cond in ENCODERS else []
    got_md5 = [ln for ln in lines if ln.startswith("encoder_md5=")]
    if got_md5 != want_md5:
        sys.exit(f"ABORT: {path.name}: {got_md5}, want {want_md5}")
    start = [ln for ln in lines if ln.startswith("device=")]
    tail = f"run=edubert_assist2017_{name}  init={init}  train_students={spec.learners}  seed={seed}"
    if len(start) != 1 or not start[0].startswith("device=cuda") or not start[0].endswith(tail):
        sys.exit(f"ABORT: {path.name}: device line {start}, want cuda and {tail!r}")


def parse(path: Path, name: str, spec: Run) -> Result:
    check_setup(path, name, spec)
    text = path.read_text(errors="replace")
    aucs, secs, epochs = TEST_AUC.findall(text), SECONDS.findall(text), EPOCH.findall(text)
    if len(aucs) != 1 or len(secs) != 1:
        sys.exit(f"ABORT: {path.name}: {len(aucs)} test AUC and {len(secs)} run_seconds lines, want 1 each")
    if [int(e) for _, e in epochs] != list(range(1, spec.epochs + 1)):
        sys.exit(f"ABORT: {path.name}: epoch lines do not run 1 to {spec.epochs}")
    want = [f"../checkpoints/{ENCODERS[spec.cond][0]}"] if spec.cond in ENCODERS else []
    if LOADED.findall(text) != want:
        sys.exit(f"ABORT: {path.name}: tensors loaded from {LOADED.findall(text)}, want {want}")
    dropped = [t for part in SKIPPED.findall(text) for t in ast.literal_eval(part)]
    shared = [t for t in dropped if not t.startswith(VOCAB)]
    if shared:
        sys.exit(f"ABORT: {path.name}: shared tensors not loaded: {shared}")
    return Result(Decimal(aucs[0]), [line for line, _ in epochs], int(secs[0]), path.name)


def read_logs(root: Path, spec: dict[str, Run]) -> tuple[dict[str, Result], list[str]]:
    by_run: dict[str, dict[str, list[Path]]] = {}
    for p in sorted(root.glob("s5r_*.log")):
        m = LOG_NAME.fullmatch(p.name)
        if not m or m[1] not in spec:
            sys.exit(f"ABORT: unexpected log {p.name}")
        by_run.setdefault(m[1], {}).setdefault(state(p), []).append(p)
    found, notes = {}, []
    for name, run in spec.items():
        logs = by_run.get(name, {})
        ended = logs.get("completed", []) + logs.get("failed", [])
        if len(ended) != 1:
            sys.exit(f"ABORT: {name}: {len(ended)} logs of a finished run ({[p.name for p in ended]}), want 1")
        if logs.get("completed"):
            found[name] = parse(ended[0], name, run)
        else:
            found[name] = Result(None, [], 0, ended[0].name)
            notes.append(f"- {ended[0].name}: stopped on a script error; its cell is not read.")
        notes += [f"- {p.name}: killed before the end, resubmitted, not used." for p in logs.get("killed", [])]
    return found, notes


def cell_values(found: dict, cond: str, cell: str) -> list[Decimal] | None:
    v = [found[run_name(cond, cell, s)].auc for s in SEEDS]
    return None if None in v else v


def minus(a: list | None, b: list | None) -> list[Decimal] | None:
    return None if a is None or b is None else [x - y for x, y in zip(a, b, strict=True)]


def order_gap(found: dict, cell: str) -> list[Decimal] | None:
    return minus(cell_values(found, "correct_only", cell), cell_values(found, "skill_only", cell))


def where(d: list | None) -> str:
    return "not read" if d is None else side(*boot_ci(d, BOOTS))


def stats(d: list | None) -> str:
    if d is None:
        return "not read | not read | not read"
    lo, hi = boot_ci(d, BOOTS)
    return f"{signed(mean(d))} | [{signed(lo)}, {signed(hi)}] | {sum(x > 0 for x in d)} of {len(d)}"


def interval_text(s: str) -> str:
    return NOT_READ if s == "not read" else verdict(s)


def flip_reading(first: str, last: str) -> str:
    if first == "below" or last == "above":
        return "Not supported with the table kept"
    if "not read" in (first, last):
        return NOT_READ
    return "Holds with the table kept" if (first, last) == ("above", "below") else "inconclusive"


def bracket_reading(sides: dict[int, str]) -> str:
    if (sides[320], sides[512]) == ("above", "below"):
        return "the recorded bracket (between K = 320 and 512) holds"
    above = [k for k in KS if sides[k] == "above"]
    if any(sides[k] == "not read" and (not above or k > above[-1]) for k in KS):
        return NOT_READ
    below = [k for k in KS if above and k > above[-1] and sides[k] == "below"]
    if not below:
        return "the recorded bracket (between K = 320 and 512) does not hold; no bracket exists"
    return ("the recorded bracket (between K = 320 and 512) does not hold; the sign change lies between "
            f"K = {above[-1]} and {below[0]}")


def gain_reading(s: str) -> str:
    return {"above": "holds", "below": "contradicted", "spans": "inconclusive", "not read": NOT_READ}[s]


def quantity_reading(part_a: str, part_b: str, k: int) -> str:
    if "not read" in (part_a, part_b):
        return NOT_READ
    if part_a != "above":
        return f"no reading (Part A's D at K = {k} is not wholly above zero)"
    return {"below": f"the skill-driven order stays; the smaller quantity alone does not produce the order "
                     f"seen at K = {k}",
            "above": f"this reduction also gives the correctness-driven order; the order at K = {k} cannot "
                     "be credited to sequence length alone",
            "spans": "inconclusive"}[part_b]


def outcome1(found: dict) -> list[str]:
    out = ["## Outcome 1: determinism (pilot)", "",
           "| cell | run 1 test AUC | run 2 test AUC | epoch lines identical (train_loss and val_AUC) | seconds | result |",
           "|---|---|---|---|---|---|"]
    ok = True
    for c, cell in PILOT:
        a, b = (found[run_name(c, cell, "42", rep)] for rep in ("", "_rep2"))
        same = a.auc is not None and a.auc == b.auc and a.epoch_lines == b.epoch_lines
        ok = ok and same
        hits = sum(x == y for x, y in zip(a.epoch_lines, b.epoch_lines, strict=False))
        out.append(f"| {c} K={cell[1:]} seed 42 | {a.auc or 'error'} | {b.auc or 'error'} | {hits} of {EPOCHS} | "
                   f"{a.seconds}, {b.seconds} | {'identical' if same else 'differ'} |")
    return out + ["", "- Outcome 1: " + ("pass, both pairs identical." if ok else
                                         "FAIL, nothing else is generated until an amendment."), ""]


def outcome2(found: dict) -> list[str]:
    first, last = order_gap(found, "k10"), order_gap(found, "k512")
    out = ["## Outcome 2: flip (primary), D = correct_only minus skill_only by seed", "",
           "| quantity | mean | 95% interval | seeds positive | interval |", "|---|---|---|---|---|"]
    for label, d in (("D(K = 10)", first), ("D(K = 512)", last), ("D(10) - D(512)", minus(first, last))):
        out.append(f"| {label} | {stats(d)} | {interval_text(where(d))} |")
    return out + ["", f"- Outcome 2: {flip_reading(where(first), where(last))}.", ""]


def outcome3(found: dict) -> list[str]:
    out = ["## Outcome 3: location of the sign change", "",
           "| K | D mean | 95% interval | seeds positive | interval |", "|---|---|---|---|---|"]
    sides = {}
    for k in KS:
        d = order_gap(found, f"k{k}")
        sides[k] = where(d)
        out.append(f"| {k} | {stats(d)} | {interval_text(sides[k])} |")
    return out + ["", f"- Outcome 3: {bracket_reading(sides)}.", ""]


def outcome4(found: dict) -> list[str]:
    def gain(cond: str) -> list[Decimal] | None:
        return minus(cell_values(found, cond, "k512"), cell_values(found, cond, "k320"))

    out = ["## Outcome 4: gain from K = 320 to 512, encoder minus scratch by seed", "",
           "| encoder | gain minus scratch gain | 95% interval | seeds positive | interval | recorded "
           "reading |", "|---|---|---|---|---|---|"]
    for c in ("full", "skill_only"):
        d = minus(gain(c), gain("scratch"))
        out.append(f"| {c} | {stats(d)} | {interval_text(where(d))} | {gain_reading(where(d))} |")
    return out + [""]


def outcome5(found: dict) -> list[str]:
    out = ["## Outcome 5: training quantity at the full window (Part B)", "",
           "| learners | D mean | 95% interval | seeds positive | interval | Part A cell | reading |",
           "|---|---|---|---|---|---|---|"]
    for n, (_, k) in SIZES.items():
        b = order_gap(found, f"n{n}")
        a = where(order_gap(found, f"k{k}"))
        out.append(f"| {n} | {stats(b)} | {interval_text(where(b))} | K = {k}: {interval_text(a)} | "
                   f"{quantity_reading(a, where(b), k)} |")
    out += ["", f"Descriptive, no reading: D at each size minus D at K = {FULL_K} with all {LEARNERS} "
            "learners (same test sequences).", "",
            "| learners | difference | 95% interval | seeds positive |", "|---|---|---|---|"]
    for n in SIZES:
        out.append(f"| {n} | {stats(minus(order_gap(found, f'n{n}'), order_gap(found, 'k512')))} |")
    return out + [""]


def means_table(found: dict, cells: list[str], head: str) -> list[str]:
    out = [f"| {head} | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for cell in cells:
        v = [cell_values(found, c, cell) for c in CONDS]
        out.append(f"| {cell[1:]} | " + " | ".join("not read" if x is None else str(q4(mean(x))) for x in v)
                   + " |")
    return out + [""]


def recorded(results: Path) -> dict[tuple[str, int], Decimal]:
    lines = span(results.read_text().splitlines(), "## 5. ", "## 6. ")
    row(lines, "| K | " + " | ".join(CONDS) + " |")
    return {(c, k): Decimal(x) for k in KS
            for c, x in zip(CONDS, row(lines, f"| {k} |")[1:], strict=True)}


def outcome6(found: dict, rec: dict, kept: dict, drawn: dict) -> list[str]:
    ks, ns = [f"k{k}" for k in KS], [f"n{n}" for n in SIZES]
    out = ["## Outcome 6: descriptive", "", "Part A, mean test AUC:", ""] + means_table(found, ks, "K")
    out += ["Part B, mean test AUC (512-step test sequences, not comparable in level with K < 512):", ""]
    out += means_table(found, ns, "learners")
    out += ["Each encoder minus scratch, by seed:", "",
            "| K | encoder | mean | 95% interval | seeds positive |", "|---|---|---|---|---|"]
    for cell in ks:
        for c in ENCODERS:
            d = minus(cell_values(found, c, cell), cell_values(found, "scratch", cell))
            out.append(f"| {cell[1:]} | {c} | {stats(d)} |")
    out += ["", "New mean minus the recorded section 5 mean (below 512 this mixes the table, the "
            "deterministic kernels, the GPU type and the random stream):", "",
            "| K | " + " | ".join(CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for k in KS:
        v = [cell_values(found, c, f"k{k}") for c in CONDS]
        out.append(f"| {k} | " + " | ".join("not read" if x is None else signed(mean(x) - rec[(c, k)])
                                            for c, x in zip(CONDS, v, strict=True)) + " |")
    out += ["", "Training interactions:", "", "| Part A, K | " + " | ".join(str(k) for k in KS) + " |",
            "|---|" + "---|" * len(KS), "| all learners | " + " | ".join(str(kept[k]) for k in KS) + " |", "",
            "| Part B, learners | " + " | ".join(f"s{s}" for s in SEEDS) + " | mean | Part A target |",
            "|---|" + "---|" * (len(SEEDS) + 2)]
    for n, (_, k) in SIZES.items():
        v = [Decimal(drawn[(n, s)]) for s in SEEDS]
        out.append(f"| {n} | " + " | ".join(str(x) for x in v) + f" | {mean(v):.1f} | {kept[k]} (K = {k}) |")
    return out + [""]


def per_seed(found: dict) -> list[str]:
    out = ["## Per-seed test AUC", "", "| cell | condition | " + " | ".join(f"s{s}" for s in SEEDS)
           + " | mean |", "|---|---|" + "---|" * (len(SEEDS) + 1)]
    for cell in [f"k{k}" for k in KS] + [f"n{n}" for n in SIZES]:
        label = f"K = {cell[1:]}" if cell[0] == "k" else f"{cell[1:]} learners"
        for c in CONDS:
            v = [found[run_name(c, cell, s)].auc for s in SEEDS]
            shown = ["error" if x is None else str(x) for x in v]
            out.append(f"| {label} | {c} | " + " | ".join(shown)
                       + f" | {'not read' if None in v else q4(mean(v))} |")
    return out + [""]


def training_interactions(data_dir: Path) -> tuple[dict, dict]:
    from src.data.dataset import InteractionDataset

    ds = InteractionDataset(str(data_dir), "train", FULL_K)
    lengths = [int(ds.offsets[r + 1] - ds.offsets[r]) for r in ds.rows]
    kept = {k: sum(min(n, k) for n in lengths) for k in KS}
    if len(ds) != LEARNERS or kept != KEPT:
        sys.exit(f"ABORT: {len(ds)} training learners with {kept}, the design has {LEARNERS} with {KEPT}")
    draw = load_target().first_n_students
    drawn = {(n, s): sum(min(lengths[i], FULL_K) for i in draw(ds, n, int(s)).indices)
             for n in SIZES for s in SEEDS}
    return kept, drawn


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Section 5 rerun report (docs/section5_truncation_rerun_design.md)")
    ap.add_argument("--stage", choices=("pilot", "all"), required=True)
    ap.add_argument("--logs", default="section5_logs")
    ap.add_argument("--data", default="../processed/assist2017")
    ap.add_argument("--checkpoints", default="../checkpoints")
    ap.add_argument("--results", default="RESULTS.md")
    ap.add_argument("--out", default=None)
    ap.add_argument("--code_root", default=".")
    a = ap.parse_args(argv)
    name = "pilot" if a.stage == "pilot" else "section5_rerun"
    out = Path(a.out or f"benchmark_final/section5_rerun/{name}.md")
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    check_pins(Path(a.code_root), Path(a.data), Path(a.checkpoints))
    spec = expected(a.stage)
    found, notes = read_logs(Path(a.logs), spec)
    pins = [f"RESULTS.md {md5(Path(a.results))}"] + [f"{k} {v}" for k, v in (PINNED | INPUTS).items()]
    pins += [f"{k} {v}" for k, v in ENCODERS.values()]
    lines = [TITLE, "",
             f"Stage {a.stage}. Logs s5r_*_<job>.log in {a.logs}: {len(spec)} runs, one finished log each. "
             f"Every completed log has the line `{DET_LINE}`, a {GPU} GPU, the pinned encoder md5 and exactly "
             "the arguments of the design, and no shared tensor was dropped at load.", "",
             f"Settings: metric test AUC (4 dp log banners); seeds {', '.join(SEEDS)}; {BOOTS} bootstrap "
             f"resamples over seeds, seed 0, equal-tail 95%. Inputs: {', '.join(pins)}.", "",
             f"GPU time of the completed runs: {sum(r.seconds for r in found.values())} seconds.", ""]
    lines += notes + [""] if notes else ["No failed or killed run.", ""]
    lines += outcome1(found)
    if a.stage == "all":
        kept, drawn = training_interactions(Path(a.data))
        lines += outcome2(found) + outcome3(found) + outcome4(found) + outcome5(found)
        lines += outcome6(found, recorded(Path(a.results)), kept, drawn) + per_seed(found)
    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {md5(out)}")


if __name__ == "__main__":
    main()
