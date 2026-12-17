from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts import c6_extract as ex
from scripts import c6_finetune as ft

CODE = {"scripts/c6_finetune.py": "ed8397afc9ba02ea423e53bcd15cc64f",
        "docs/paperB_c6_finetune_protocol.md": "85992c3e3c7bc74ba9cf0392f0cb5455"}
PILOT = {"standard": ("resnet152", "mnasnet1_0"),
         "hetero": ("vit_base_patch14_dinov2.lvd142m", "convnext_base.fb_in1k")}
TARGET, SEED, LIMIT_GPU_HOURS, RUNS_PER_CELL = "cifar100", 42, 300.0, 9


def read_log(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        out[(r["target"], r["model"])] = r
    return out


def pilot_models(ext: dict, zoo: str) -> tuple[str, str]:
    names = ex.STANDARD if zoo == "standard" else ex.HETERO
    secs = {m: ext[(TARGET, m)]["seconds"] for m in names}
    return max(secs, key=secs.get), min(secs, key=secs.get)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="c6_finetune.py --out folder")
    ap.add_argument("--std-log", required=True, help="standard-zoo extract_log.jsonl")
    ap.add_argument("--het-log", required=True, help="heterogeneous-zoo extract_log.jsonl")
    ap.add_argument("--out", required=True, help="output: <out>.md")
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out_md = Path(a.out + ".md")
    if out_md.exists():
        sys.exit(f"ABORT: {out_md} exists; choose a new --out")
    if not a.no_pin:
        for rel, want in CODE.items():
            if ex.md5(ex.REPO / rel) != want:
                sys.exit(f"ABORT: {rel} md5 {ex.md5(ex.REPO / rel)}, expected {want}")
    ext = {**read_log(Path(a.std_log)), **read_log(Path(a.het_log))}
    missing = [(t, m) for m in (*ex.STANDARD, *ex.HETERO) for t in ex.TARGETS if (t, m) not in ext]
    if missing:
        sys.exit(f"ABORT: extract logs lack {len(missing)} records, first {missing[0]}")
    for zoo, want in PILOT.items():
        if pilot_models(ext, zoo) != want:
            sys.exit(f"ABORT: {zoo} pilot rule gives {pilot_models(ext, zoo)}, script has {want}")
    rows, problems, ratio = [], [], {}
    for zoo, models in PILOT.items():
        r = []
        for m in models:
            for lr in ft.LRS[zoo]:
                stem = Path(a.runs) / TARGET / m / f"lr{lr:g}_seed{SEED}"
                js = stem.parent / (stem.name + ".json")
                if not js.is_file():
                    err = stem.parent / (stem.name + ".error.txt")
                    problems.append(f"{m} lr {lr:g}: no result" + (", error file" if
                                                                   err.is_file() else ""))
                    continue
                rec = json.loads(js.read_text())
                chance = 100.0 / rec["n_classes"]
                if rec["nonfinite_losses"]:
                    problems.append(f"{m} lr {lr:g}: {rec['nonfinite_losses']} non-finite losses")
                if rec["val_acc_pts"] < 2 * chance:
                    problems.append(f"{m} lr {lr:g}: validation accuracy {rec['val_acc_pts']:.2f}"
                                    f" below twice chance ({2 * chance:.2f})")
                r.append(rec["seconds"] / ext[(TARGET, m)]["seconds"])
                rows.append((zoo, m, lr, rec))
        ratio[zoo] = sum(r) / len(r) if len(r) == 2 * len(ft.LRS[zoo]) else None
    proj = {}
    for zoo, names in (("standard", ex.STANDARD), ("hetero", ex.HETERO)):
        if ratio[zoo] is not None:
            proj[zoo] = sum(RUNS_PER_CELL * ratio[zoo] * ext[(t, m)]["seconds"]
                            for m in names for t in ex.TARGETS) / 3600
    total = sum(proj.values()) if len(proj) == 2 else None
    lines = ["# C6 fine-tuning pilot: time per run, failures and projected GPU-hours", "",
             "Protocol docs/paperB_c6_finetune_protocol.md (Pilot). CIFAR-100, seed 42, 3 rates "
             "per zoo, 2 models per zoo (slowest and fastest CIFAR-100 extraction).", "",
             "| zoo | model | lr | val acc | test acc | last loss | non-finite | seconds | "
             "peak GB | GPU |", "|---|---|---|---|---|---|---|---|---|---|"]
    for zoo, m, lr, rec in rows:
        lines.append(f"| {zoo} | {m} | {lr:g} | {rec['val_acc_pts']:.2f} | "
                     f"{rec['test_acc_pts']:.2f} | {rec['train_loss'][-1]:.4f} | "
                     f"{rec['nonfinite_losses']} | {rec['seconds']:.0f} | "
                     f"{rec['peak_mem_gb'] or 0:.1f} | {rec['gpu']} |")
    gpus_run = sorted({rec["gpu"] for *_, rec in rows})
    gpus_ext = sorted({r["gpu"] for r in ext.values()})
    lines += ["", f"- Results: {len(rows)} of 12; problems: {len(problems)}."]
    lines += [f"  - {p}" for p in problems]
    for zoo in PILOT:
        lines.append(f"- {zoo}: ratio of run seconds to CIFAR-100 extraction seconds "
                     + (f"{ratio[zoo]:.3f}; projected {proj[zoo]:.1f} GPU-hours for "
                        f"{len(ex.STANDARD if zoo == 'standard' else ex.HETERO) * 36} runs."
                        if ratio[zoo] is not None else "not computed (incomplete zoo)."))
    if total is None:
        lines.append("- Total projection: not computed.")
    else:
        verdict = ("above the limit: the design's amendment (training cap 5,000) applies before "
                   "launch" if total > LIMIT_GPU_HOURS else "within the limit")
        lines.append(f"- Total projected {total:.1f} GPU-hours for 828 runs against "
                     f"{LIMIT_GPU_HOURS:.0f}: {verdict}.")
    lines += [f"- GPUs: pilot {', '.join(gpus_run) or 'none'}; extraction {', '.join(gpus_ext)}. "
              "The projection is an estimate; it assumes the same GPU type for pilot and "
              "extraction.", ""]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines))
    print("\n".join(lines[len(rows) + 6:]))
    print(f"wrote {out_md} md5 {ex.md5(out_md)}")


if __name__ == "__main__":
    main()
