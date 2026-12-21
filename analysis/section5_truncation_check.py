from __future__ import annotations

import argparse
import ast
import hashlib
import re
import sys
from pathlib import Path

OBJS = ("full", "skill_only", "correct_only")
KS = (10, 20, 40, 80, 160, 320, 512)
SEEDS = ("42", "1", "2", "3", "4", "5")
POS = "pos_emb.weight"
VOCAB = ("skill_emb.", "skill_head.")
TITLE = "# Section 5 truncation check (positional table at load)"
LOADED = re.compile(r"^loaded (\d+)/(\d+) tensors from (\S+)", re.M)
SKIPPED = re.compile(r"^\s*skipped \d+ vocab-specific tensors \(cross-dataset\): (\[.*\])\s*$", re.M)


def logs(root: Path, obj: str, k: int) -> list[tuple[str, Path]]:
    found = []
    for p in sorted(root.glob(f"w8_trunc_{obj}_k{k}_s*_*.log")):
        m = re.fullmatch(rf"w8_trunc_{obj}_k{k}_s(\d+)_(\d+)\.log", p.name)
        if m:
            found.append((m[1], p))
    seeds = sorted(s for s, _ in found)
    if seeds != sorted(SEEDS):
        sys.exit(f"ABORT: w8_trunc_{obj}_k{k}: logs for seeds {seeds}, want one each for {list(SEEDS)}")
    return found


def pretrained_cell(root: Path, obj: str, k: int) -> dict:
    ckpts, pos, other = set(), 0, set()
    for _, p in logs(root, obj, k):
        text = p.read_text(errors="replace")
        loaded = LOADED.findall(text)
        if len(loaded) != 1:
            sys.exit(f"ABORT: {p.name}: {len(loaded)} 'loaded' lines, want 1")
        ckpts.add(Path(loaded[0][2]).name)
        skipped_lines = SKIPPED.findall(text)
        if len(skipped_lines) > 1:
            sys.exit(f"ABORT: {p.name}: {len(skipped_lines)} 'skipped' lines")
        skipped = ast.literal_eval(skipped_lines[0]) if skipped_lines else []
        pos += POS in skipped
        other |= {t for t in skipped if t != POS and not t.startswith(VOCAB)}
    if len(ckpts) != 1:
        sys.exit(f"ABORT: w8_trunc_{obj}_k{k}: checkpoints {sorted(ckpts)}, want one")
    return {"cell": f"{obj} K={k}", "logs": 6, "ckpt": ckpts.pop(), "pos": pos,
            "other": ", ".join(sorted(other)) or "none"}


def scratch_cell(root: Path, k: int) -> dict:
    for _, p in logs(root, "scratch", k):
        if LOADED.search(p.read_text(errors="replace")):
            sys.exit(f"ABORT: {p.name}: a scratch log loads tensors")
    return {"cell": f"scratch K={k}", "logs": 6, "ckpt": "none (scratch)", "pos": "n/a",
            "other": "n/a"}


def report(rows: list[dict]) -> str:
    pre = [r for r in rows if r["ckpt"] != "none (scratch)"]
    short = [r for r in pre if not r["cell"].endswith("K=512")]
    full = [r for r in pre if r["cell"].endswith("K=512")]
    lines = [TITLE, "",
             "Logs w8_trunc_{full,skill_only,correct_only,scratch}_k{10,20,40,80,160,320,512}_s<seed>_<job>.log, "
             "6 seeds per cell (42, 1, 2, 3, 4, 5).", "",
             "| cell | logs | checkpoint | logs with pos_emb.weight skipped | other shared tensors skipped |",
             "|---|---|---|---|---|"]
    lines += [f"| {r['cell']} | {r['logs']} | {r['ckpt']} | {r['pos']} | {r['other']} |" for r in rows]
    lines += ["",
              f"- pretrained K < 512 cells with pos_emb.weight skipped in 6 of 6 logs: "
              f"{sum(r['pos'] == 6 for r in short)} of {len(short)}",
              f"- pretrained K = 512 cells with pos_emb.weight skipped in 0 of 6 logs: "
              f"{sum(r['pos'] == 0 for r in full)} of {len(full)}",
              f"- pretrained cells with another shared tensor skipped: "
              f"{sum(r['other'] != 'none' for r in pre)} of {len(pre)}",
              f"- scratch cells with no tensor loaded: {len(rows) - len(pre)} of {len(KS)}", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=".")
    ap.add_argument("--out", default="benchmark_final/section5_trunc/section5_trunc_check.md")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    root = Path(a.logs)
    rows = [pretrained_cell(root, o, k) for k in KS for o in OBJS] + [scratch_cell(root, k) for k in KS]
    text = report(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {hashlib.md5(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
