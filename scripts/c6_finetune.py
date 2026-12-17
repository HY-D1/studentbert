from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from scripts import c6_extract as ex

CODE = {"docs/paperB_c6_vision_design.md": "1dfd7a9a1e64637f21b9ac53f50b0c19",
        "docs/paperB_c6_finetune_protocol.md": "85992c3e3c7bc74ba9cf0392f0cb5455",
        "scripts/c6_extract.py": "f7f34fdfe323a4ad196ef53c1873a63a",
        "scripts/c6_setup_data.py": "7e4104542242c9b427d720d00029560c",
        "docs/paperB_c6_amendment_bn_momentum.md": "f6142a4bf7299375d033ce56158830a7"}
BN_MOMENTUM = 0.1
LRS = {"standard": (1e-4, 3e-4, 1e-3), "hetero": (1e-5, 3e-5, 1e-4)}
SEEDS = (42, 1, 2)
EPOCHS, BATCH, EVAL_BATCH, WEIGHT_DECAY, CROP_SCALE = 10, 64, 128, 0.05, (0.5, 1.0)


def check_code() -> None:
    for rel, want in CODE.items():
        got = ex.md5(ex.REPO / rel)
        if got != want:
            sys.exit(f"ABORT: {rel} md5 {got}, expected {want}")


def lr_factor(step: int, warm: int, total: int) -> float:
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1.0 + math.cos(math.pi * (step - warm) / (total - warm)))


def reset_bn_momentum(net) -> dict:
    import torch

    bns = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    before = sorted({m.momentum for m in bns}, key=str)
    changed = sum(m.momentum != BN_MOMENTUM for m in bns)
    for m in bns:
        m.momentum = BN_MOMENTUM
    return {"bn_layers": len(bns), "bn_momentum_before": before, "bn_momentum_changed": changed}


def build_model(name: str, n_classes: int, pretrained: bool = True):
    import torch
    from torchvision import transforms as T

    if ex.zoo(name) == "standard":
        import torchvision.models as tvm

        w = tvm.get_model_weights(name).IMAGENET1K_V1
        net = tvm.get_model(name, weights=w if pretrained else None)
        if hasattr(net, "aux_logits"):
            net.aux_logits = False
            for aux in ("AuxLogits", "aux1", "aux2"):
                if hasattr(net, aux):
                    setattr(net, aux, None)
        for head in ("fc", "classifier"):
            if hasattr(net, head):
                setattr(net, head, torch.nn.Identity())
                break
        else:
            sys.exit(f"ABORT: no fc or classifier head on {name}")
        ev = w.transforms()
        backbone, mean, std = net, ev.mean, ev.std
        size, interp = int(ev.crop_size[0]), ev.interpolation
        weights = f"{name}.IMAGENET1K_V1" if pretrained else f"{name} (no weights)"
    else:
        import timm
        from timm.data import create_transform, resolve_data_config

        kw = {"img_size": 224} if name == "vit_base_patch14_dinov2.lvd142m" else {}
        net = timm.create_model(name, pretrained=pretrained, num_classes=0, **kw)

        class PreLogits(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner.forward_head(self.inner.forward_features(x), pre_logits=True)

        cfg = resolve_data_config({"input_size": (3, 224, 224)} if kw else {}, model=net)
        size = int(cfg["input_size"][-1])
        if name in ex.SIZE_FIXED and size != ex.SIZE_FIXED[name]:
            sys.exit(f"ABORT: {name} input size {size}, design fixes {ex.SIZE_FIXED[name]}")
        ev = create_transform(**cfg)
        backbone, mean, std = PreLogits(net), cfg["mean"], cfg["std"]
        interp = T.InterpolationMode(cfg["interpolation"])
        weights = f"timm {name}" if pretrained else f"timm {name} (no weights)"
    bn = reset_bn_momentum(backbone)
    with torch.no_grad():
        dim = int(backbone.eval()(torch.zeros(1, 3, size, size)).shape[1])
    model = torch.nn.Sequential(backbone, torch.nn.Linear(dim, n_classes))
    train_tf = T.Compose([T.RandomResizedCrop(size, scale=CROP_SCALE, interpolation=interp),
                          T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean, std)])
    return model, train_tf, ev, {"weights": weights, "input_size": size, "dim": dim, **bn}


def predict(model, ds, workers: int, dev: str) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    preds, labels = [], []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
        for x, y in DataLoader(ds, batch_size=EVAL_BATCH, num_workers=workers, shuffle=False):
            preds.append(model(x.to(dev)).argmax(1).cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(preds), np.concatenate(labels)


def train(model, ds, lr: float, seed: int, workers: int, dev: str) -> dict:
    import torch
    from torch.utils.data import DataLoader

    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, num_workers=workers,
                    generator=torch.Generator().manual_seed(seed), pin_memory=dev == "cuda",
                    persistent_workers=workers > 0)
    warm, total = len(dl), EPOCHS * len(dl)
    if warm == 0:
        sys.exit(f"ABORT: {len(ds)} training images give no batch of {BATCH}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, warm, total))
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    losses, nonfinite = [], 0
    for _ in range(EPOCHS):
        model.train()
        tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(x), y)
            v = float(loss.item())
            if math.isfinite(v):
                tot, n = tot + v, n + 1
            else:
                nonfinite += 1
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        losses.append(tot / n if n else float("nan"))
    return {"train_loss": losses, "nonfinite_losses": nonfinite, "steps": total}


def versions() -> dict:
    import torch

    out = {"torch": torch.__version__, "cuda": torch.version.cuda}
    for mod in ("torchvision", "timm"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def main(argv: list[str] | None = None, model_fn=build_model, sources_fn=ex.open_sources) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the C6 data folder")
    ap.add_argument("--splits", required=True, help="c6_setup_splits.tsv")
    ap.add_argument("--out", required=True, help="runs folder: <out>/<target>/<model>/")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--targets", nargs="+", default=list(ex.TARGETS), choices=ex.TARGETS)
    ap.add_argument("--lrs", nargs="+", type=float, help="default: the model's zoo grid")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    for name in a.models:
        bad = set(a.lrs or ()) - set(LRS[ex.zoo(name)])
        if bad:
            sys.exit(f"ABORT: rates {sorted(bad)} are not in the {ex.zoo(name)} grid")
    if set(a.seeds) - set(SEEDS):
        sys.exit(f"ABORT: seeds {a.seeds} are not all in {SEEDS}")
    if not a.no_pin:
        check_code()
        if ex.md5(a.splits) != ex.SPLITS_MD5:
            sys.exit(f"ABORT: {a.splits} md5 {ex.md5(a.splits)}, expected {ex.SPLITS_MD5}")
    import torch

    from src.utils import set_seed

    splits, root, out = ex.read_splits(Path(a.splits)), Path(a.root), Path(a.out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    failed = 0
    for t in a.targets:
        classes = sorted({r[2] for r in splits[t]["train"]})
        if classes != list(range(len(classes))):
            sys.exit(f"ABORT: {t} training labels are not 0 to K-1")
        sources = None
        for name in a.models:
            for lr in a.lrs or LRS[ex.zoo(name)]:
                for seed in a.seeds:
                    at = {e: out / t / name / f"lr{lr:g}_seed{seed}{e}" for e in
                          (".json", ".npz", ".part.json", ".part.npz", ".error.txt")}
                    if at[".json"].is_file():
                        continue
                    at[".json"].parent.mkdir(parents=True, exist_ok=True)
                    sources = sources or sources_fn(t, root)
                    try:
                        t0 = time.perf_counter()
                        set_seed(seed)
                        model, train_tf, eval_tf, info = model_fn(name, len(classes))
                        model = model.to(dev)
                        if dev == "cuda":
                            torch.cuda.reset_peak_memory_stats()
                        fit = train(model, ex.Rows(sources, splits[t]["train"], train_tf), lr,
                                    seed, a.workers, dev)
                        acc, arrays = {}, {}
                        for s in ("val", "test"):
                            p, y = predict(model, ex.Rows(sources, splits[t][s], eval_tf),
                                           a.workers, dev)
                            if y.tolist() != [r[2] for r in splits[t][s]]:
                                sys.exit(f"ABORT: {t} {s} labels differ from the splits file")
                            acc[f"{s}_acc_pts"] = 100.0 * float((p == y).mean())
                            arrays[f"{s}_preds"], arrays[f"{s}_labels"] = p, y
                        secs = time.perf_counter() - t0
                        tmp = at[".part.npz"]
                        np.savez(tmp, **arrays)
                        tmp.rename(at[".npz"])
                        rec = {"target": t, "model": name, "zoo": ex.zoo(name), "lr": lr,
                               "seed": seed, **acc, **fit, **info, "n_classes": len(classes),
                               **{f"n_{s}": len(splits[t][s]) for s in ex.SPLITS},
                               "epochs": EPOCHS, "batch": BATCH, "weight_decay": WEIGHT_DECAY,
                               "seconds": secs, "gpu": gpu,
                               "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2**30
                                               if dev == "cuda" else None),
                               **versions(), "preds_md5": ex.md5(at[".npz"]),
                               "script_md5": ex.md5(Path(__file__))}
                        part = at[".part.json"]
                        part.write_text(json.dumps(rec, indent=1) + "\n")
                        part.rename(at[".json"])
                        at[".error.txt"].unlink(missing_ok=True)
                        print(f"{t} {name} lr {lr:g} seed {seed}: val {acc['val_acc_pts']:.2f}, "
                              f"test {acc['test_acc_pts']:.2f}, loss {fit['train_loss'][-1]:.4f}, "
                              f"nonfinite {fit['nonfinite_losses']}, {secs:.0f} s, "
                              f"peak {rec['peak_mem_gb'] or 0:.1f} GB", flush=True)
                    except Exception:
                        failed += 1
                        at[".error.txt"].write_text(traceback.format_exc())
                        print(f"{t} {name} lr {lr:g} seed {seed}: FAILED, see "
                              f"{at['.error.txt']}", flush=True)
                    finally:
                        model = None
                        if dev == "cuda":
                            torch.cuda.empty_cache()
    if failed:
        sys.exit(f"ABORT: {failed} runs failed")


if __name__ == "__main__":
    main()
