from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

import torch

from src.estimators.features import VOCAB_PREFIXES

DATASETS7 = ("assist2017", "ednet", "junyi", "algebra2005", "bridge2006", "assist2009",
             "algebra2006")
EPOCHS = 20
LOADED = re.compile(r"^loaded (\d+)/(\d+) tensors from (\S+)", re.M)
SKIPPED = re.compile(r"^\s*skipped (\d+) vocab-specific tensors \(cross-dataset\): (\[.*\])$",
                     re.M)
EPOCH = re.compile(r"^epoch\s+(\d+)\s+train_loss=", re.M)
TEST_AUC = re.compile(r"^test AUC\s*:\s*([0-9.]+)$", re.M)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ckpt_name(dataset: str) -> str:
    return f"edubert_{dataset}_pretrain_full_encoder.pt"


def strip_one(src: Path, out: Path) -> dict:
    if not src.is_file():
        sys.exit(f"ABORT: missing encoder {src}")
    ck = torch.load(src, map_location="cpu", weights_only=True)
    if not (isinstance(ck, dict) and "model_state" in ck):
        sys.exit(f"ABORT: {src} is not a pretrain checkpoint dict with model_state")
    state = ck["model_state"]
    removed = sorted(k for k in state if k.startswith(VOCAB_PREFIXES))
    if not removed:
        sys.exit(f"ABORT: {src} has no tensor starting with {VOCAB_PREFIXES}")
    kept = {k: v for k, v in state.items() if k not in removed}
    if out.exists():
        old = torch.load(out, map_location="cpu", weights_only=True)["model_state"]
        same = old.keys() == kept.keys() and all(torch.equal(old[k], kept[k]) for k in kept)
        if not same:
            sys.exit(f"ABORT: {out} exists and differs from a fresh strip of {src}")
        status = "existing copy verified"
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**ck, "model_state": kept}, out)
        status = "written"
    return {"src": str(src), "src_md5": md5(src), "out": str(out), "out_md5": md5(out),
            "removed": removed, "n_total": len(state), "n_kept": len(kept), "status": status}


def strip(args: argparse.Namespace) -> None:
    manifest = {}
    for ds in args.datasets:
        r = strip_one(Path(args.ckpt_dir) / ckpt_name(ds), Path(args.out_dir) / ckpt_name(ds))
        manifest[ds] = r
        print(f"{ds}: {r['status']}; removed {len(r['removed'])}: {r['removed']}; kept "
              f"{r['n_kept']} of {r['n_total']}; src {r['src_md5']} out {r['out_md5']}")
    Path(args.manifest).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"manifest {args.manifest} {md5(Path(args.manifest))}")


def parse_log(text: str) -> dict:
    loaded = LOADED.findall(text)
    if len(loaded) != 1:
        raise ValueError(f"{len(loaded)} 'loaded K/N tensors' lines, expected 1")
    skipped = SKIPPED.findall(text)
    if len(skipped) > 1:
        raise ValueError(f"{len(skipped)} 'skipped' lines, expected at most 1")
    names = sorted(ast.literal_eval(skipped[0][1])) if skipped else []
    if skipped and int(skipped[0][0]) != len(names):
        raise ValueError("skipped count does not match the listed names")
    test = TEST_AUC.findall(text)
    return {"loaded": int(loaded[0][0]), "total": int(loaded[0][1]), "ckpt": loaded[0][2],
            "skipped": names, "epochs": [int(e) for e in EPOCH.findall(text)],
            "test_auc": float(test[-1]) if test else None, "traceback": "Traceback" in text}


def gate_checks(entry: dict, pilot: dict, foreign: dict) -> list[str]:
    fails = []
    if entry["removed"] != foreign["skipped"]:
        fails.append(f"removed {entry['removed']} != foreign skipped {foreign['skipped']}")
    if not pilot["ckpt"].endswith(Path(entry["out"]).name) or "c1_ownreset" not in pilot["ckpt"]:
        fails.append(f"pilot loaded {pilot['ckpt']}, not the stripped copy")
    if pilot["loaded"] != pilot["total"] or pilot["skipped"]:
        fails.append(f"pilot loaded {pilot['loaded']}/{pilot['total']} with skipped "
                     f"{pilot['skipped']}, expected K/K and none skipped")
    if pilot["loaded"] != foreign["loaded"]:
        fails.append(f"pilot loaded {pilot['loaded']}, foreign run loaded {foreign['loaded']}")
    if pilot["loaded"] != entry["n_kept"]:
        fails.append(f"pilot loaded {pilot['loaded']}, the copy keeps {entry['n_kept']}")
    if pilot["epochs"] != list(range(1, EPOCHS + 1)):
        fails.append(f"pilot epochs {pilot['epochs'][:3]}... ({len(pilot['epochs'])}), "
                     f"expected 1 to {EPOCHS}")
    if pilot["traceback"]:
        fails.append("pilot log has a traceback")
    if pilot["test_auc"] is None:
        fails.append("pilot log has no test AUC")
    return fails


def gate(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text())
    if args.dataset not in manifest:
        sys.exit(f"ABORT: {args.dataset} not in {args.manifest}")
    try:
        pilot = parse_log(Path(args.pilot_log).read_text())
        foreign = parse_log(Path(args.foreign_log).read_text())
    except (OSError, ValueError, SyntaxError) as e:
        sys.exit(f"ABORT: {e}")
    if not foreign["skipped"]:
        sys.exit(f"ABORT: {args.foreign_log} skipped no tensors, so it is not a foreign run")
    fails = gate_checks(manifest[args.dataset], pilot, foreign)
    for f in fails:
        print(f"GATE FAIL: {f}")
    if fails:
        sys.exit(f"ABORT: pilot gate failed ({len(fails)} checks)")
    print(f"GATE PASS: removed names equal the foreign skip list ({len(foreign['skipped'])}); "
          f"loaded {pilot['loaded']}/{pilot['total']} equals the foreign run's "
          f"{foreign['loaded']}; {EPOCHS} epochs, no traceback, test AUC {pilot['test_auc']:.4f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("strip")
    s.add_argument("--ckpt_dir", default="../checkpoints")
    s.add_argument("--out_dir", default="../checkpoints/c1_ownreset")
    s.add_argument("--datasets", nargs="+", default=list(DATASETS7))
    s.add_argument("--manifest", default="c1_ownreset_manifest.json")
    g = sub.add_parser("gate")
    g.add_argument("--manifest", default="c1_ownreset_manifest.json")
    g.add_argument("--dataset", required=True)
    g.add_argument("--pilot_log", required=True)
    g.add_argument("--foreign_log", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "strip":
        strip(args)
    else:
        gate(args)


if __name__ == "__main__":
    main()
