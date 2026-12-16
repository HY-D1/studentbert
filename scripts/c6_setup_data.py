from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CODE = {"docs/paperB_c6_vision_design.md": "1dfd7a9a1e64637f21b9ac53f50b0c19"}
TARGETS = ("cifar100", "pets", "eurosat", "bloodmnist")
SEED = 0
VAL_FRAC = 0.2
VAL_CAP, TRAIN_CAP, TEST_CAP = 2000, 10000, 10000
BLOOD_URL = "https://zenodo.org/records/10519652/files/bloodmnist_224.npz"
BLOOD_MD5 = "b718ff6835fcbdb22ba9eacccd7b2601"
ARCHIVES = (".tar.gz", ".zip", ".npz")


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


def fetch(url: str, dest: Path, want: str) -> None:
    if not dest.exists():
        part = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.rename(dest)
    if md5(dest) != want:
        sys.exit(f"ABORT: {dest} md5 {md5(dest)}, expected {want}")


def take(idx: np.ndarray, y: np.ndarray, n: int) -> np.ndarray:
    from sklearn.model_selection import train_test_split

    if len(idx) <= n:
        return np.sort(idx)
    kept, _ = train_test_split(idx, train_size=n, stratify=y[idx], random_state=SEED)
    return np.sort(kept)


def cut(idx: np.ndarray, y: np.ndarray, frac: float) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    rest, part = train_test_split(idx, test_size=frac, stratify=y[idx], random_state=SEED)
    return np.sort(rest), np.sort(part)


def make_splits(labels: dict[str, np.ndarray]) -> dict[str, tuple[str, np.ndarray]]:
    keys = set(labels)
    if keys == {"all"}:
        y = labels["all"]
        pool, test = cut(np.arange(len(y)), y, VAL_FRAC)
        tr, va = cut(pool, y, VAL_FRAC)
        return {"train": ("all", take(tr, y, TRAIN_CAP)), "val": ("all", take(va, y, VAL_CAP)),
                "test": ("all", take(test, y, TEST_CAP))}
    if keys == {"train", "val", "test"}:
        return {s: (s, take(np.arange(len(labels[s])), labels[s], cap))
                for s, cap in (("train", TRAIN_CAP), ("val", VAL_CAP), ("test", TEST_CAP))}
    if keys == {"train", "test"}:
        y = labels["train"]
        tr, va = cut(np.arange(len(y)), y, VAL_FRAC)
        return {"train": ("train", take(tr, y, TRAIN_CAP)), "val": ("train", take(va, y, VAL_CAP)),
                "test": ("test", take(np.arange(len(labels["test"])), labels["test"], TEST_CAP))}
    sys.exit(f"ABORT: unexpected source splits {sorted(keys)}")


def load_labels(target: str, root: Path) -> dict[str, np.ndarray]:
    import torchvision.datasets as tvd

    d = root / target
    d.mkdir(parents=True, exist_ok=True)
    if target == "cifar100":
        return {s: np.asarray(tvd.CIFAR100(d, train=(s == "train"), download=True).targets)
                for s in ("train", "test")}
    if target == "pets":
        return {s: np.asarray(tvd.OxfordIIITPet(d, split=v, target_types="category",
                                                download=True)._labels)
                for s, v in (("train", "trainval"), ("test", "test"))}
    if target == "eurosat":
        return {"all": np.asarray(tvd.EuroSAT(d, download=True).targets)}
    if target == "bloodmnist":
        f = d / "bloodmnist_224.npz"
        fetch(BLOOD_URL, f, BLOOD_MD5)
        z = np.load(f)
        return {s: np.asarray(z[f"{s}_labels"]).ravel() for s in ("train", "val", "test")}
    sys.exit(f"ABORT: unknown target {target}")


def main(argv: list[str] | None = None, loader=load_labels) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data folder, one subfolder per target")
    ap.add_argument("--out", required=True, help="stem: <stem>_splits.tsv, <stem>_report.md")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the design pin")
    a = ap.parse_args(argv)
    out = Path(a.out)
    tsv, rep = out.with_name(out.name + "_splits.tsv"), out.with_name(out.name + "_report.md")
    if tsv.exists() or rep.exists():
        sys.exit(f"ABORT: an output of {out} exists; give a new --out")
    if not a.no_pin:
        check_code()
    root = Path(a.root)
    design = CODE["docs/paperB_c6_vision_design.md"]
    rows, L = [], ["# C6 setup: targets, splits and counts", "",
                   f"Design docs/paperB_c6_vision_design.md {design}. Splits stratified by class, "
                   f"seed {SEED}; val {VAL_FRAC:.0%} of train at most {VAL_CAP:,} (official val if "
                   f"any); train at most {TRAIN_CAP:,}; test at most {TEST_CAP:,}. No training.",
                   "", "| target | source splits (sizes) | classes | train | val | test | smallest "
                   "class (train, val, test) |", "|---|---|---|---|---|---|---|"]
    for t in a.targets:
        labels = loader(t, root)
        sp = make_splits(labels)
        seen = set()
        for s, (src, idx) in sp.items():
            for i in idx.tolist():
                if (src, i) in seen:
                    sys.exit(f"ABORT: {t} {src} index {i} is in two splits")
                seen.add((src, i))
                rows.append((t, s, src, i, int(labels[src][i])))
        classes = sorted({int(c) for v in labels.values() for c in v})
        per = {s: Counter(int(labels[src][i]) for i in idx) for s, (src, idx) in sp.items()}
        missing = [s for s in sp if len(per[s]) != len(classes)]
        if missing:
            sys.exit(f"ABORT: {t} split(s) {missing} lack a class")
        sizes = ", ".join(f"{k} {len(v):,}" for k, v in sorted(labels.items()))
        counts = " | ".join(f"{len(sp[s][1]):,}" for s in ("train", "val", "test"))
        small = ", ".join(str(min(per[s].values())) for s in ("train", "val", "test"))
        L.append(f"| {t} | {sizes} | {len(classes)} | {counts} | {small} |")
    with tsv.open("w") as fh:
        fh.write("target\tsplit\tsource\tindex\tlabel\n")
        fh.writelines(f"{t}\t{s}\t{src}\t{i}\t{y}\n" for t, s, src, i, y in rows)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name.endswith(ARCHIVES))
    L += ["", "Downloaded archives (md5): "
          + ", ".join(f"{p.relative_to(root)} {md5(p)}" for p in files) + ".", "",
          f"Files: {tsv.name} {md5(tsv)} ({len(rows):,} rows)"]
    rep.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {rep.name} md5 {md5(rep)}")


if __name__ == "__main__":
    main()
