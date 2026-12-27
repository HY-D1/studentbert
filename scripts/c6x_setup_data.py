from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.c6_setup_data import ARCHIVES, REPO, SEED, TRAIN_CAP, fetch, md5, take

CODE = {"docs/paperB_vision_extension_design.md": "bec1021f6dab82bc4758ef137861b6a3",
        "scripts/c6_setup_data.py": "7e4104542242c9b427d720d00029560c"}
TARGETS = ("dermamnist_c", "aircraft", "dtd")
SPLITS = ("train", "val", "test")
ZENODO = "https://zenodo.org/records/12739457/files/"
DERMA = ("dermamnist_corrected_224.npz", "84920fb70c83b234c295b6f0d4ae2bc0")
DERMA_CSV = ("DermaMNIST-C.csv", "1c54bc9f483e97a9d7dbbde076a45900")
BANNER = 20


def check_code() -> None:
    for rel, want in CODE.items():
        if md5(REPO / rel) != want:
            sys.exit(f"ABORT: {rel} md5 {md5(REPO / rel)}, expected {want}")


class Npz:
    def __init__(self, z, split: str):
        self.x, self.y = z[f"{split}_images"], np.asarray(z[f"{split}_labels"]).ravel()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        from PIL import Image

        return Image.fromarray(self.x[i]).convert("RGB"), int(self.y[i])

    def labels(self) -> np.ndarray:
        return self.y.astype(int)

    def digest(self, i: int) -> str:
        return hashlib.md5(self.x[i].tobytes()).hexdigest()


class Files:
    def __init__(self, ds, banner: int = 0):
        self.ds, self.banner = ds, banner

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        img, y = self.ds[i]
        if self.banner:
            w, h = img.size
            img = img.crop((0, 0, w, h - self.banner))
        return img, int(y)

    def labels(self) -> np.ndarray:
        return np.asarray(self.ds._labels, dtype=int)

    def digest(self, i: int) -> str:
        return md5(self.ds._image_files[i])


def open_sources(target: str, root: Path, download: bool = False) -> dict:
    import torchvision.datasets as tvd

    d = Path(root) / target
    if target == "dermamnist_c":
        z = np.load(d / DERMA[0])
        return {s: Npz(z, s) for s in SPLITS}
    if target == "aircraft":
        return {s: Files(tvd.FGVCAircraft(d, split=s, annotation_level="variant",
                                          download=download), BANNER) for s in SPLITS}
    if target == "dtd":
        return {s: Files(tvd.DTD(d, split=s, partition=1, download=download)) for s in SPLITS}
    sys.exit(f"ABORT: unknown target {target}")


def download(target: str, root: Path, opener=open_sources) -> dict:
    d = Path(root) / target
    if target == "dermamnist_c":
        d.mkdir(parents=True, exist_ok=True)
        for name, want in (DERMA, DERMA_CSV):
            fetch(ZENODO + name, d / name, want)
    elif not d.exists():
        Path(root).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=f"{target}.part_") as tmp:
            (Path(tmp) / target).mkdir()
            got = opener(target, Path(tmp), download=True)
            missing = [p for s in got.values() for p in s.ds._image_files if not Path(p).is_file()]
            if missing:
                sys.exit(f"ABORT: {target} lacks {len(missing)} images, first {missing[0]}")
            (Path(tmp) / target).rename(d)
    return opener(target, root)


def check_lesions(path: Path, labels: dict[str, np.ndarray]) -> str:
    rows = list(csv.DictReader(path.read_text().splitlines()))
    where = defaultdict(set)
    for r in rows:
        where[r["lesion_id"]].add(r["split"])
    shared = sorted(k for k, v in where.items() if len(v) > 1)
    if shared:
        sys.exit(f"ABORT: {len(shared)} lesions are in two splits, first {shared[0]}")
    names = sorted({r["dx"] for r in rows})
    for s in SPLITS:
        want = Counter(names.index(r["dx"]) for r in rows if r["split"] == s)
        if want != Counter(labels[s].tolist()):
            sys.exit(f"ABORT: {path.name} and the npz differ in the {s} class counts")
    return (f"{len(rows):,} images of {len(where):,} lesions, no lesion in two splits; counts per "
            f"split and class equal the npz ({', '.join(names)})")


def make_splits(labels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if set(labels) != set(SPLITS):
        sys.exit(f"ABORT: unexpected source splits {sorted(labels)}")
    n = len(labels["train"])
    return {"train": take(np.arange(n), labels["train"], TRAIN_CAP) if n > TRAIN_CAP
            else np.arange(n), **{s: np.arange(len(labels[s])) for s in ("val", "test")}}


def shared_images(sources: dict, splits: dict[str, np.ndarray]) -> dict[tuple[str, str], tuple]:
    seen = {s: Counter(sources[s].digest(int(i)) for i in splits[s]) for s in SPLITS}
    return {(a, b): tuple(sum(seen[s][h] for h in set(seen[a]) & set(seen[b])) for s in (a, b))
            for a, b in combinations(SPLITS, 2)}


def main(argv: list[str] | None = None, loader=download) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data folder, one subfolder per target")
    ap.add_argument("--out", required=True, help="stem: <stem>_splits.tsv, <stem>_report.md")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=TARGETS)
    ap.add_argument("--no-pin", action="store_true", help="tests only: skip the md5 pins")
    a = ap.parse_args(argv)
    out, root = Path(a.out), Path(a.root)
    tsv, rep = out.with_name(out.name + "_splits.tsv"), out.with_name(out.name + "_report.md")
    if tsv.exists() or rep.exists():
        sys.exit(f"ABORT: an output of {out} exists; give a new --out")
    if not a.no_pin:
        check_code()
    rows, notes = [], []
    L = ["# Setup of the harder vision targets: splits, counts and checks", "",
         "Design docs/paperB_vision_extension_design.md "
         f"{CODE['docs/paperB_vision_extension_design.md']}. Official splits in full; a training "
         f"split above {TRAIN_CAP:,} images is cut to {TRAIN_CAP:,}, stratified by class, seed "
         f"{SEED}. No training.", "",
         "| target | source train, val, test | classes | train | val | test | smallest class "
         "(train, val, test) | largest class in test |", "|---|---|---|---|---|---|---|---|"]
    for t in a.targets:
        sources = loader(t, root)
        labels = {s: sources[s].labels() for s in sources}
        splits = make_splits(labels)
        per = {s: Counter(labels[s][splits[s]].tolist()) for s in SPLITS}
        k = len(per["train"])
        for s in SPLITS:
            if sorted(per[s]) != list(range(k)):
                sys.exit(f"ABORT: {t} {s} labels are not 0 to {k - 1}")
            rows += [(t, s, s, int(i), int(labels[s][i])) for i in splits[s]]
        top = 100 * max(per["test"].values()) / len(splits["test"])
        L.append(f"| {t} | {', '.join(f'{len(labels[s]):,}' for s in SPLITS)} | {k} | "
                 f"{' | '.join(f'{len(splits[s]):,}' for s in SPLITS)} | "
                 f"{', '.join(str(min(per[s].values())) for s in SPLITS)} | {top:.2f}% |")
        if t == "dermamnist_c":
            notes.append(f"- {t}: {check_lesions(root / t / DERMA_CSV[0], labels)}.")
        shared = shared_images(sources, splits)
        notes.append(f"- {t}: images that also occur in the other split: "
                     + ", ".join(f"{a} {m} and {b} {n}" for (a, b), (m, n) in shared.items())
                     + " (reported, kept).")
        src = sources["train"]
        raw, got = getattr(src, "ds", src)[0][0].size, src[0][0].size
        notes.append(f"- {t}: first training image {raw[0]} x {raw[1]} on file, {got[0]} x "
                     f"{got[1]} as passed to the transforms.")
    files = sorted(p for t in a.targets for p in (root / t).rglob("*")
                   if p.is_file() and p.name.endswith(ARCHIVES))
    archives = ", ".join(f"{p.relative_to(root)} {md5(p)}" for p in files)
    with tsv.open("w") as fh:
        fh.write("target\tsplit\tsource\tindex\tlabel\n")
        fh.writelines("\t".join(map(str, r)) + "\n" for r in rows)
    L += ["", "Checks:", *notes, "", f"Downloaded archives (md5): {archives}.", "",
          f"Files: {tsv.name} {md5(tsv)} ({len(rows):,} rows)"]
    rep.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {rep.name} md5 {md5(rep)}")


if __name__ == "__main__":
    main()
