from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CODE = {"docs/paperB_c6_vision_design.md": "1dfd7a9a1e64637f21b9ac53f50b0c19",
        "scripts/c6_setup_data.py": "7e4104542242c9b427d720d00029560c"}
SPLITS_MD5 = "e5f3a03e7623c69f58e21bcab84ea87a"
STANDARD = ("resnet34", "resnet50", "resnet101", "resnet152", "densenet121", "densenet169",
            "densenet201", "mnasnet1_0", "mobilenet_v2", "googlenet", "inception_v3")
HETERO = ("vit_base_patch16_224.augreg_in21k_ft_in1k", "deit_base_patch16_224.fb_in1k",
          "vit_base_patch16_224.dino", "vit_base_patch16_224.mae",
          "vit_base_patch14_dinov2.lvd142m", "vit_base_patch16_clip_224.openai",
          "vit_base_patch16_clip_224.laion2b", "convnext_base.fb_in1k",
          "convnext_base.fb_in22k_ft_in1k", "convnextv2_base.fcmae", "convnext_base.clip_laion2b",
          "convnext_base.clip_laiona")
SIZE_FIXED = {"vit_base_patch14_dinov2.lvd142m": 224, "convnext_base.clip_laion2b": 256,
              "convnext_base.clip_laiona": 256}
TARGETS = ("cifar100", "pets", "eurosat", "bloodmnist")
SPLITS = ("train", "val", "test")


def md5(p: str | Path) -> str:
    h = hashlib.md5()
    with Path(p).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_code() -> None:
    for rel, want in CODE.items():
        if md5(REPO / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(REPO / rel)}, expected {want}")


def zoo(name: str) -> str:
    if name in STANDARD:
        return "standard"
    if name in HETERO:
        return "hetero"
    sys.exit(f"ABORT: {name} is not a C6 candidate")


def read_splits(path: Path) -> dict[str, dict[str, list[tuple[str, int, int]]]]:
    out: dict = defaultdict(lambda: defaultdict(list))
    with path.open() as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out[r["target"]][r["split"]].append((r["source"], int(r["index"]), int(r["label"])))
    return out


def load_model(name: str):
    import torch

    if zoo(name) == "standard":
        import torchvision.models as tvm

        w = tvm.get_model_weights(name).IMAGENET1K_V1
        m = tvm.get_model(name, weights=w)
        for head in ("fc", "classifier"):
            if hasattr(m, head):
                setattr(m, head, torch.nn.Identity())
                break
        else:
            sys.exit(f"ABORT: no fc or classifier head on {name}")
        return m.eval(), w.transforms(), {"weights": f"{name}.IMAGENET1K_V1",
                                          "input_size": int(w.transforms().crop_size[0])}
    import timm
    from timm.data import create_transform, resolve_data_config

    kw = {"img_size": 224} if name == "vit_base_patch14_dinov2.lvd142m" else {}
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw)

    class PreLogits(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net.forward_head(self.net.forward_features(x), pre_logits=True)

    over = {"input_size": (3, 224, 224)} if kw else {}
    cfg = resolve_data_config(over, model=m)
    size = int(cfg["input_size"][-1])
    if name in SIZE_FIXED and size != SIZE_FIXED[name]:
        sys.exit(f"ABORT: {name} input size {size}, design fixes {SIZE_FIXED[name]}")
    return PreLogits(m).eval(), create_transform(**cfg), {"weights": f"timm {name}",
                                                          "input_size": size}


def open_sources(target: str, root: Path) -> dict:
    import torchvision.datasets as tvd
    from PIL import Image

    d = root / target
    if target == "cifar100":
        return {s: tvd.CIFAR100(d, train=(s == "train")) for s in ("train", "test")}
    if target == "pets":
        return {s: tvd.OxfordIIITPet(d, split=v, target_types="category")
                for s, v in (("train", "trainval"), ("test", "test"))}
    if target == "eurosat":
        return {"all": tvd.EuroSAT(d)}
    if target == "bloodmnist":
        z = np.load(d / "bloodmnist_224.npz")

        class Npz:
            def __init__(self, s: str):
                self.x, self.y = z[f"{s}_images"], np.asarray(z[f"{s}_labels"]).ravel()

            def __getitem__(self, i: int):
                return Image.fromarray(self.x[i]).convert("RGB"), int(self.y[i])

        return {s: Npz(s) for s in SPLITS}
    sys.exit(f"ABORT: unknown target {target}")


class Rows:
    def __init__(self, sources: dict, rows: list[tuple[str, int, int]], tf):
        self.sources, self.rows, self.tf = sources, rows, tf

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, k: int):
        src, i, want = self.rows[k]
        img, y = self.sources[src][i]
        if int(y) != want:
            raise ValueError(f"label {y} at {src} {i}, splits file says {want}")
        return self.tf(img.convert("RGB")), want


def extract(model, ds, batch: int, workers: int, dev: str) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from torch.utils.data import DataLoader

    feats, labels = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False):
            feats.append(model(x.to(dev)).float().cpu().numpy())
            labels.append(y.numpy())
    F = np.concatenate(feats)
    if F.ndim != 2 or not np.isfinite(F).all():
        sys.exit(f"ABORT: features of shape {F.shape}, all finite {np.isfinite(F).all()}")
    return F, np.concatenate(labels)


def main(argv: list[str] | None = None, model_fn=load_model, sources_fn=open_sources) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the C6 data folder")
    ap.add_argument("--splits", required=True, help="c6_setup_splits.tsv")
    ap.add_argument("--out", required=True, help="features folder: <out>/<target>/<model>.npz")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    for name in a.models:
        zoo(name)
    if not a.no_pin:
        check_code()
        if md5(a.splits) != SPLITS_MD5:
            sys.exit(f"ABORT: {a.splits} md5 {md5(a.splits)}, expected {SPLITS_MD5}")
    import torch

    splits, root, out = read_splits(Path(a.splits)), Path(a.root), Path(a.out)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    for name in a.models:
        todo = [t for t in a.targets if not (out / t / f"{name}.npz").is_file()]
        if not todo:
            continue
        model, tf, info = model_fn(name)
        model = model.to(dev)
        for t in todo:
            sources = sources_fn(t, root)
            t0 = time.perf_counter()
            arrays = {}
            for s in SPLITS:
                F, y = extract(model, Rows(sources, splits[t][s], tf), a.batch, a.workers, dev)
                if len(y) != len(splits[t][s]):
                    sys.exit(f"ABORT: {t} {s}: {len(y)} features for {len(splits[t][s])} rows")
                arrays[f"{s}_features"], arrays[f"{s}_labels"] = F, y
            secs = time.perf_counter() - t0
            dst = out / t / f"{name}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".part.npz")
            np.savez(tmp, **arrays)
            tmp.rename(dst)
            rec = {"target": t, "model": name, "zoo": zoo(name), **info,
                   "dim": int(arrays["train_features"].shape[1]),
                   **{f"n_{s}": int(arrays[f"{s}_labels"].size) for s in SPLITS},
                   "seconds": secs, "gpu": gpu, "batch": a.batch, "md5": md5(dst)}
            with (out / "extract_log.jsonl").open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"{t} {name}: dim {rec['dim']}, input {info['input_size']}, {secs:.1f} s, "
                  f"md5 {rec['md5']}", flush=True)
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
