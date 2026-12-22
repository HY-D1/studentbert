from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

TITLE = "# Paper E: leakage-safe evaluation check (docs/paperE_leakage_check_design.md)"
GRID = {"assist2017": (5, 10, 20, 50), "ednet": (5, 10), "junyi": (5, 10)}
SPLITS = ("train", "val", "test")
LEAK_PANEL = {100: "14", 200: "74"}
QUANTILE = re.compile(r"bottom-(\d+)%")


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_dataset(d: Path) -> dict:
    for name in ("sequences.npz", "splits.json", "dropout_labels.json"):
        if not (d / name).is_file():
            sys.exit(f"ABORT: missing {d / name}")
    npz = np.load(d / "sequences.npz")
    ids = [int(s) for s in npz["student_ids"]]
    off = npz["offsets"]
    if len(off) != len(ids) + 1:
        sys.exit(f"ABORT: {d / 'sequences.npz'} has {len(off)} offsets for {len(ids)} learners")
    totals = {s: int(off[i + 1] - off[i]) for i, s in enumerate(ids)}
    splits = {k: [int(s) for s in v] for k, v in json.loads((d / "splits.json").read_text()).items()}
    if set(splits) != set(SPLITS):
        sys.exit(f"ABORT: {d / 'splits.json'} keys {sorted(splits)}, want {list(SPLITS)}")
    raw = json.loads((d / "dropout_labels.json").read_text())
    meta = raw.pop("_meta", None)
    labels = {int(k): int(v) for k, v in raw.items()}
    return {"ids": ids, "totals": totals, "splits": splits, "labels": labels, "meta": meta}


def leak_panel_share(data: dict, k: int) -> str:
    pos = [s for s, lab in data["labels"].items() if lab == 1 and s in data["totals"]]
    if not pos:
        sys.exit("ABORT: no label-1 learners for the leak share")
    short = sum(1 for s in pos if data["totals"][s] < k)
    return f"{100 * short / len(pos):.0f}"


def length_counts(data: dict, k: int) -> dict:
    out = {}
    for split in SPLITS:
        members = [s for s in data["splits"][split] if s in data["totals"]]
        short = [s for s in members if data["totals"][s] < k]
        out[split] = {"learners": len(members), "below_k": len(short),
                      "below_k_label1": sum(1 for s in short if data["labels"].get(s) == 1)}
    return out


def length_clean(counts: dict) -> bool:
    return all(counts[split]["below_k"] == 0 for split in SPLITS)


def label_coverage(data: dict) -> dict:
    ids = set(data["ids"])
    return {"has_meta": data["meta"] is not None,
            "unlabeled": len(ids - set(data["labels"])),
            "labels_not_in_npz": len(set(data["labels"]) - ids)}


def split_integrity(data: dict) -> dict:
    ids = data["ids"]
    parts = {k: set(v) for k, v in data["splits"].items()}
    overlaps = {f"{a}&{b}": len(parts[a] & parts[b])
                for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    dup_in_splits = sum(len(data["splits"][k]) - len(parts[k]) for k in SPLITS)
    union = parts["train"] | parts["val"] | parts["test"]
    return {"ids_unique": len(ids) == len(set(ids)),
            "disjoint": all(v == 0 for v in overlaps.values()) and dup_in_splits == 0,
            "union_equals_npz": union == set(ids), "overlaps": overlaps,
            "sizes": {k: len(data["splits"][k]) for k in SPLITS}}


def provenance_consistent(splits_mtime: float, ckpt_mtime: float, stored_dir: str | None,
                          code_root: Path, dataset_dir: Path) -> bool:
    if stored_dir is None:
        return False
    return splits_mtime < ckpt_mtime and (code_root / stored_dir).resolve() == dataset_dir.resolve()


def threshold(totals: list[int], minimum: int, q: float) -> float:
    elig = np.array([t for t in totals if t >= minimum], dtype=np.int64)
    if len(elig) == 0:
        sys.exit("ABORT: no eligible learners for the threshold")
    return float(np.quantile(elig, q))


def train_only_flips(data: dict) -> dict:
    meta = data["meta"] or {}
    m = QUANTILE.search(str(meta.get("definition", "")))
    if not m or "(from npz)" not in str(meta.get("definition", "")) or "min_interactions" not in meta:
        return {"computed": False, "why": "label file not built from sequences.npz totals"}
    q, minimum = int(m.group(1)) / 100, int(meta["min_interactions"])
    tot = data["totals"]
    thr_all = threshold(list(tot.values()), minimum, q)
    rebuilt = {s: int(t <= thr_all) for s, t in tot.items() if t >= minimum}
    mismatch = sum(1 for s, lab in rebuilt.items() if data["labels"].get(s) != lab)
    mismatch += len(set(data["labels"]) - set(rebuilt))
    if thr_all != meta.get("threshold_interactions") or mismatch:
        return {"computed": False, "why": f"stored labels not reproduced (threshold {thr_all}, "
                                          f"stored {meta.get('threshold_interactions')}, "
                                          f"{mismatch} label mismatches)"}
    thr_train = threshold([tot[s] for s in data["splits"]["train"] if s in tot], minimum, q)
    flips = {}
    for split in ("val", "test"):
        members = [s for s in data["splits"][split] if s in rebuilt]
        flips[split] = (sum(1 for s in members if int(tot[s] <= thr_train) != rebuilt[s]),
                        len(members))
    return {"computed": True, "quantile": q, "min": minimum, "thr_all": thr_all,
            "thr_train": thr_train, "flips": flips}


def ckpt_config(path: Path) -> tuple[str | None, str]:
    import torch

    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        return None, f"unreadable with weights_only=True ({type(e).__name__})"
    cfg = ck.get("config") if isinstance(ck, dict) else None
    if not isinstance(cfg, dict) or "processed_dir" not in cfg:
        return None, "no config.processed_dir in the checkpoint"
    return str(cfg["processed_dir"]), "ok"


def report(args: argparse.Namespace) -> str:
    code_root = Path(args.code_root)
    root = Path(args.processed_root)
    lines = [TITLE, "", "## Settings", ""]
    data, rows = {}, []
    for ds in GRID:
        d = root / ds
        data[ds] = load_dataset(d)
        for name in ("sequences.npz", "splits.json", "dropout_labels.json"):
            lines.append(f"- {ds}/{name} md5 {md5(d / name)}")
    ckpts = {ds: Path(args.ckpt_dir) / f"edubert_{ds}_pretrain_full_encoder.pt" for ds in GRID}
    for p in ckpts.values():
        if not p.is_file():
            sys.exit(f"ABORT: missing {p}")
        lines.append(f"- {p.name} md5 {md5(p)}")
    lines.append(f"- K grid: {', '.join(f'{ds} {list(ks)}' for ds, ks in GRID.items())}; "
                 "length rule: total below K; clean iff 0 in train, val and test")
    for k, want in LEAK_PANEL.items():
        got = leak_panel_share(data["assist2017"], k)
        if got != want:
            sys.exit(f"ABORT: assist2017 leak share at K={k} is {got}%, RESULTS.md 8.1 records {want}%")
        lines.append(f"- Reproduction: assist2017 label-1 learners with total below K={k}, all splits "
                     f"pooled: {got}% (RESULTS.md 8.1 records {want}%)")

    lines += ["", "## L1: length channel", "",
              "| dataset | K | split | learners | below K | below K, label 1 |", "|---|---|---|---|---|---|"]
    verdicts = []
    for ds, ks in GRID.items():
        for k in ks:
            c = length_counts(data[ds], k)
            for split in SPLITS:
                x = c[split]
                lines.append(f"| {ds} | {k} | {split} | {x['learners']} | {x['below_k']} | "
                             f"{x['below_k_label1']} |")
            verdicts.append(f"- L1 {ds} K={k}: {'length-clean' if length_clean(c) else 'NOT length-clean'}")
            rows.append((ds, k, length_clean(c)))
    lines += [""] + verdicts
    lines.append(f"- L1 summary: {sum(1 for r in rows if r[2])} of {len(rows)} cells length-clean")

    lines += ["", "## L2: label definition", ""]
    for ds in GRID:
        cov = label_coverage(data[ds])
        lines.append(f"- L2 {ds}: _meta {json.dumps(data[ds]['meta'], sort_keys=True)}")
        ok = cov["has_meta"] and cov["unlabeled"] == 0
        lines.append(f"- L2 {ds}: has _meta {cov['has_meta']}; learners without a label "
                     f"{cov['unlabeled']}; labels not in sequences.npz {cov['labels_not_in_npz']}; "
                     f"{'no finding' if ok else 'FINDING'}")

    lines += ["", "## L3: split integrity", ""]
    l3 = []
    for ds in GRID:
        s = split_integrity(data[ds])
        ok = s["ids_unique"] and s["disjoint"] and s["union_equals_npz"]
        l3.append(ok)
        lines.append(f"- L3 {ds}: sizes {s['sizes']}; ids unique {s['ids_unique']}; overlaps "
                     f"{s['overlaps']}; disjoint {s['disjoint']}; union equals sequences.npz "
                     f"{s['union_equals_npz']}; {'pass' if ok else 'FAIL'}")
    lines.append(f"- L3 summary: {'pass' if all(l3) else 'FAIL'} ({sum(l3)} of {len(l3)} datasets)")

    lines += ["", "## L4: split provenance (descriptive)", ""]
    for ds, p in ckpts.items():
        sp = root / ds / "splits.json"
        stored, status = ckpt_config(p)
        cons = provenance_consistent(sp.stat().st_mtime, p.stat().st_mtime, stored, code_root, root / ds)
        lines.append(f"- L4 {ds}: splits.json mtime {sp.stat().st_mtime:.0f}, {p.name} mtime "
                     f"{p.stat().st_mtime:.0f}; stored processed_dir {stored} ({status}); "
                     f"{'consistent' if cons else 'not consistent'}")

    lines += ["", "## L5: train-only threshold (descriptive)", ""]
    for ds in GRID:
        r = train_only_flips(data[ds])
        if not r["computed"]:
            lines.append(f"- L5 {ds}: not computed: {r['why']}")
            continue
        fl = "; ".join(f"{sp} {n} of {m} labels change" for sp, (n, m) in r["flips"].items())
        lines.append(f"- L5 {ds}: quantile {r['quantile']}, minimum {r['min']}, threshold all splits "
                     f"{r['thr_all']}, train only {r['thr_train']}; {fl}")
    lines += ["", "L6 (EduBERT causality) is tests/test_edubert_causality.py; its result is in the job log.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paper E leakage-safe evaluation check, L1 to L5.")
    ap.add_argument("--processed_root", default="../processed")
    ap.add_argument("--ckpt_dir", default="../checkpoints")
    ap.add_argument("--code_root", default=".")
    ap.add_argument("--out", default="benchmark_final/paperE_leakage_check/paperE_leakage_check.md")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        sys.exit(f"ABORT: {out} exists; write to a new --out")
    text = report(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)
    print(f"wrote {out} md5 {hashlib.md5(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
