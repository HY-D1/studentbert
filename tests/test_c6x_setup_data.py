from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import c6_extract as ex
from scripts import c6x_setup_data as c6x
from scripts.c6_setup_data import take


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def npz(n: dict[str, int], k: int, same: bool = False) -> dict:
    rng = np.random.default_rng(0)
    z = {}
    for s in c6x.SPLITS:
        z[f"{s}_images"] = rng.integers(0, 255, (n[s], 8, 8, 3), dtype=np.uint8)
        z[f"{s}_labels"] = (np.arange(n[s]) % k).astype(np.uint8)[:, None]
    if same:
        z["test_images"][3] = z["train_images"][5] = z["train_images"][6]
    return z


class FakeFiles:
    def __init__(self, folder: Path, n: int, k: int, split: str):
        folder.mkdir(parents=True, exist_ok=True)
        self._labels = [i % k for i in range(n)]
        self._image_files = []
        for i in range(n):
            a = np.full((50, 30, 3), (i * 7 + len(split)) % 251, dtype=np.uint8)
            a[-c6x.BANNER:] = 255
            p = folder / f"{split}{i}.png"
            Image.fromarray(a).save(p)
            self._image_files.append(p)

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, i: int):
        return Image.open(self._image_files[i]).convert("RGB"), self._labels[i]


def lesion_csv(path: Path, z: dict, shared: bool = False, wrong: bool = False) -> None:
    lines = ["lesion_id,image_id,dx,split"]
    n = 0
    for s in c6x.SPLITS:
        for y in z[f"{s}_labels"].ravel().tolist():
            lesion = "L0" if shared and n in (0, len(z["train_labels"])) else f"L{n}"
            lines.append(f"{lesion},I{n},{'abc'[y]},{s}")
            n += 1
    if wrong:
        lines[1] = lines[1].replace(",a,", ",b,")
    path.write_text("\n".join(lines) + "\n")


def aircraft_tree(d: Path) -> None:
    data = d / "aircraft" / "fgvc-aircraft-2013b" / "data"
    (data / "images").mkdir(parents=True)
    (data / "variants.txt").write_text("V 1\nV 2\nV 3\n")
    (data / "families.txt").write_text("F 1\n")
    for k, s in enumerate(c6x.SPLITS):
        names = [f"{k}{i}" for i in range(3)]
        (data / f"images_variant_{s}.txt").write_text(
            "".join(f"{n} V {i + 1}\n" for i, n in enumerate(names)))
        (data / f"images_family_{s}.txt").write_text("".join(f"{n} F 1\n" for n in names))
        for i, n in enumerate(names):
            a = np.full((60, 40, 3), 10 * (3 * k + i), dtype=np.uint8)
            a[-c6x.BANNER:] = 255
            Image.fromarray(a).save(data / "images" / f"{n}.jpg", quality=95)


def dtd_tree(d: Path) -> None:
    base = d / "dtd" / "dtd" / "dtd"
    (base / "labels").mkdir(parents=True)
    for c in ("banded", "woven"):
        (base / "images" / c).mkdir(parents=True)
    for part in (1, 2):
        for k, s in enumerate(c6x.SPLITS):
            names = [f"{c}/{c}_{part}{k}.jpg" for c in ("banded", "woven")]
            (base / "labels" / f"{s}{part}.txt").write_text("".join(f"{n}\n" for n in names))
            for n in names:
                Image.fromarray(np.full((30, 40, 3), 20 * part + k, dtype=np.uint8)).save(
                    base / "images" / n)


def test_open_sources_reads_the_real_classes() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        aircraft_tree(root)
        dtd_tree(root)
        air = c6x.open_sources("aircraft", root)
        assert {s: len(v) for s, v in air.items()} == dict.fromkeys(c6x.SPLITS, 3)
        assert air["val"].labels().tolist() == [0, 1, 2]
        img, y = air["test"][2]
        assert img.size == (40, 40) and y == 2 and np.asarray(img)[:30].max() < 100
        dtd = c6x.open_sources("dtd", root)
        assert [Path(p).name for p in dtd["val"].ds._image_files] == ["banded_11.jpg",
                                                                      "woven_11.jpg"]
        assert dtd["train"][1][0].size == (40, 30) and dtd["train"].labels().tolist() == [0, 1]


def test_interrupted_download_leaves_no_folder() -> None:
    calls = []

    def opener(t: str, r: Path, download: bool = False) -> dict:
        calls.append(download)
        if download:
            aircraft_tree_into(r)
            if len(calls) == 1:
                raise EOFError("cut off")
            if len(calls) == 2:
                next((r / t).rglob("*.jpg")).unlink()
        return c6x.open_sources(t, r)

    def aircraft_tree_into(r: Path) -> None:
        (r / "aircraft").rmdir()
        aircraft_tree(r)

    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "data"
        try:
            c6x.download("aircraft", root, opener)
            raise AssertionError("no error")
        except EOFError:
            pass
        assert list(root.iterdir()) == []
        assert "lacks 1 images" in aborts(c6x.download, "aircraft", root, opener)
        assert list(root.iterdir()) == []
        got = c6x.download("aircraft", root, opener)
        assert len(got["train"]) == 3 and [p.name for p in root.iterdir()] == ["aircraft"]
        c6x.download("aircraft", root, opener)
        assert calls == [True, True, True, False, False], calls


def test_banner_removed_only_when_asked() -> None:
    with tempfile.TemporaryDirectory() as d:
        ds = FakeFiles(Path(d), 4, 2, "train")
        img, y = c6x.Files(ds, c6x.BANNER)[1]
        assert img.size == (30, 30) and y == 1
        assert np.asarray(img).max() < 255
        assert c6x.Files(ds)[1][0].size == (30, 50)


def test_splits_full_and_train_cap() -> None:
    y = np.sort(np.random.default_rng(1).choice(3, 12000, p=[0.7, 0.25, 0.05]))
    sp = c6x.make_splits({"train": y, "val": y[:3333], "test": y[:11000]})
    assert [len(sp[s]) for s in c6x.SPLITS] == [10000, 3333, 11000]
    assert np.array_equal(sp["train"], take(np.arange(12000), y, 10000))
    share = np.bincount(y[sp["train"]]) / 10000
    assert np.abs(share - np.bincount(y) / 12000).max() < 0.001, share
    small = c6x.make_splits({"train": y[:50], "val": y[:8], "test": y[:8]})
    assert small["train"].tolist() == list(range(50))
    assert "unexpected" in aborts(c6x.make_splits, {"all": y})


def test_lesion_checks() -> None:
    z = npz({"train": 30, "val": 9, "test": 12}, 3)
    labels = {s: c6x.Npz(z, s).labels() for s in c6x.SPLITS}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.csv"
        lesion_csv(p, z)
        assert "51 images of 51 lesions" in c6x.check_lesions(p, labels)
        lesion_csv(p, z, shared=True)
        assert "two splits" in aborts(c6x.check_lesions, p, labels)
        lesion_csv(p, z, wrong=True)
        assert "class counts" in aborts(c6x.check_lesions, p, labels)


def test_shared_images_counted() -> None:
    n = {"train": 30, "val": 9, "test": 12}
    for same, want in ((False, (0, 0)), (True, (2, 1))):
        z = npz(n, 3, same)
        src = {s: c6x.Npz(z, s) for s in c6x.SPLITS}
        got = c6x.shared_images(src, {s: np.arange(n[s]) for s in n})
        assert got == {("train", "val"): (0, 0), ("train", "test"): want,
                       ("val", "test"): (0, 0)}, got


def test_main_writes_and_refuses() -> None:
    n = {"train": 30, "val": 9, "test": 12}
    z = npz(n, 3, True)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "data"
        (root / "dermamnist_c").mkdir(parents=True)
        lesion_csv(root / "dermamnist_c" / c6x.DERMA_CSV[0], z)
        (root / "dtd").mkdir()
        (root / "dtd" / "dtd.tar.gz").write_bytes(b"x")
        (root / "pets").mkdir()
        (root / "pets" / "old.tar.gz").write_bytes(b"y")

        def loader(t: str, r: Path) -> dict:
            if t == "dermamnist_c":
                return {s: c6x.Npz(z, s) for s in c6x.SPLITS}
            return {s: c6x.Files(FakeFiles(r / t, n[s], 3, s),
                                 c6x.BANNER if t == "aircraft" else 0) for s in c6x.SPLITS}

        args = ["--root", str(root), "--out", str(Path(d) / "c6x"), "--no-pin"]
        c6x.main(args, loader=loader)
        rows = (Path(d) / "c6x_splits.tsv").read_text().splitlines()
        assert rows[0] == "target\tsplit\tsource\tindex\tlabel" and len(rows) == 1 + 3 * 51
        read = ex.read_splits(Path(d) / "c6x_splits.tsv")
        ds = ex.Rows({s: c6x.Npz(z, s) for s in c6x.SPLITS}, read["dermamnist_c"]["test"],
                     lambda img: np.asarray(img))
        assert [ds[i][1] for i in range(12)] == [i % 3 for i in range(12)]
        assert np.array_equal(ds[7][0], z["test_images"][7])
        rep = (Path(d) / "c6x_report.md").read_text()
        assert "| dermamnist_c | 30, 9, 12 | 3 | 30 | 9 | 12 | 10, 3, 4 | 33.33% |" in rep, rep
        assert "aircraft: first training image 30 x 50 on file, 30 x 30 as" in rep, rep
        assert "dtd: first training image 30 x 50 on file, 30 x 50 as" in rep
        assert "train 2 and test 1" in rep and "dtd/dtd.tar.gz " in rep and "old" not in rep
        assert "exists" in aborts(c6x.main, args, loader=loader)


def test_missing_class_stops() -> None:
    z = npz({"train": 30, "val": 2, "test": 12}, 3)
    with tempfile.TemporaryDirectory() as d:
        msg = aborts(c6x.main, ["--root", d, "--out", str(Path(d) / "o"), "--no-pin", "--targets",
                                "dtd"], loader=lambda t, r: {s: c6x.Npz(z, s) for s in c6x.SPLITS})
        assert "dtd val labels" in msg, msg


def main() -> None:
    tests = [test_open_sources_reads_the_real_classes,
             test_interrupted_download_leaves_no_folder, test_banner_removed_only_when_asked, test_splits_full_and_train_cap,
             test_lesion_checks, test_shared_images_counted, test_main_writes_and_refuses,
             test_missing_class_stops]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
