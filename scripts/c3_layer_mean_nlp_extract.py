from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CODE = {"scripts/task4_extract.py": "ba2d74375ac4e58924838e11bb457b4e",
        "docs/paperB_c3_layer_mean_design.md": "40bdded33e5dc3668e06eec02248294a"}
FEATURES = ("last", "lmean", "lmean0")
POOLINGS = ("cls", "mean")
KEYS = tuple(f"{p}_{f}" for p in POOLINGS for f in FEATURES)


def md5(p: str | Path) -> str:
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def check_code() -> None:
    for rel, want in CODE.items():
        if md5(REPO / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(REPO / rel)}, expected {want}")


def load_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pool_layers(hidden_states, attention_mask) -> dict[str, np.ndarray]:
    m = attention_mask.unsqueeze(-1).to(hidden_states[0].dtype)
    cls = [h[:, 0].float().cpu().numpy() for h in hidden_states]
    mean = [((h * m).sum(1) / m.sum(1)).float().cpu().numpy() for h in hidden_states]
    out = {}
    for name, per in (("cls", cls), ("mean", mean)):
        stack = np.stack([p.astype(np.float64) for p in per])
        out[f"{name}_last"] = per[-1]
        out[f"{name}_lmean"] = stack[1:].mean(axis=0).astype(np.float32)
        out[f"{name}_lmean0"] = stack.mean(axis=0).astype(np.float32)
    return out


def out_path(out_dir: str, task: str, model: str, seed: int, slug) -> Path:
    return Path(out_dir) / task / f"{slug(model)}_s{seed}.npz"


def main(argv: list[str] | None = None) -> int:
    t4x = load_module("task4_extract", "scripts/task4_extract.py")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=t4x.MODELS)
    ap.add_argument("--task", required=True, choices=sorted(t4x.TASKS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the code pins")
    a = ap.parse_args(argv)
    if not a.no_pin:
        check_code()

    import torch
    import transformers
    from datasets import Dataset, load_dataset
    from transformers import AutoModel, AutoTokenizer

    out = out_path(a.out_dir, a.task, a.model, a.seed, t4x.slug)
    if out.exists():
        print(f"skip (exists): {out}")
        return 0
    hub, cfg, (col_a, col_b) = t4x.TASKS[a.task]
    source = {"hub": hub, "config": cfg}
    if hub == "local":
        path, want, col, allowed = t4x.LOCAL[a.task]
        texts, labels = t4x.read_local(path, want, col, allowed)
        ds = Dataset.from_dict({col: texts, "label": labels.tolist()})
        source.update(data_file=path, data_md5=want)
    else:
        ds = load_dataset(hub, cfg, split="train")
        labels = np.asarray(ds["label"])
        source.update(fingerprint=ds._fingerprint)
    if (labels < 0).any():
        sys.exit(f"ABORT: {a.task} train split has unlabeled rows")
    idx = t4x.sample_indices(len(ds), a.n, a.seed)
    sub = ds.select(idx.tolist())
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).to(a.device).eval()
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    parts: dict[str, list] = {k: [] for k in KEYS}
    n_hidden = None
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(sub), a.batch_size):
            batch = sub[i:i + a.batch_size]
            enc = tok(batch[col_a], batch[col_b] if col_b else None, truncation=True,
                      max_length=a.max_length, padding=True, return_tensors="pt").to(a.device)
            res = model(**enc, output_hidden_states=True)
            hs = res.hidden_states
            if not torch.equal(hs[-1], res.last_hidden_state):
                sys.exit(f"ABORT: {a.model} last hidden state differs from its last layer output")
            if n_hidden is None:
                n_hidden = len(hs)
            elif len(hs) != n_hidden:
                sys.exit(f"ABORT: {a.model} returned {len(hs)} hidden states, then {n_hidden}")
            for k, v in pool_layers(hs, enc["attention_mask"]).items():
                parts[k].append(v)
    secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20 if a.device.startswith("cuda") else 0.0
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    np.savez(tmp, **arrays, labels=labels[idx], idx=idx)
    meta = {"model": a.model, "task": a.task, "seed": a.seed, "n": int(idx.size),
            "n_train": len(ds), "max_length": a.max_length, "extract_s": secs,
            "peak_gpu_mb": peak, "hidden_states": n_hidden, "layers_in_lmean": n_hidden - 1,
            "transformers": transformers.__version__, "torch": torch.__version__, **source}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    tmp.rename(out)
    print(f"ok: {out} n={idx.size} hidden_states={n_hidden} "
          f"dim={arrays['cls_last'].shape[1]} extract_s={secs:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
