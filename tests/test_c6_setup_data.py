from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

from scripts import c6_setup_data as c6


def labels(n: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, k, n)


def aborts(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def check(sp: dict, lab: dict, sizes: dict) -> None:
    seen = set()
    for s, (src, idx) in sp.items():
        assert len(idx) == sizes[s], (s, len(idx), sizes[s])
        assert len(set(idx.tolist())) == len(idx)
        pairs = {(src, i) for i in idx.tolist()}
        assert not pairs & seen, f"{s} overlaps another split"
        seen |= pairs
        assert len(set(lab[src][idx].tolist())) == len(set(lab[src].tolist())), f"{s} lacks a class"


def test_train_test_source() -> None:
    lab = {"train": labels(50000, 100, 1), "test": labels(10000, 100, 2)}
    sp = c6.make_splits(lab)
    check(sp, lab, {"train": 10000, "val": 2000, "test": 10000})
    assert sp["test"][0] == "test" and sp["val"][0] == "train"
    small = {"train": labels(3680, 37, 3), "test": labels(3669, 37, 4)}
    check(c6.make_splits(small), small, {"train": 2944, "val": 736, "test": 3669})


def test_official_val_and_all_sources() -> None:
    blood = {"train": labels(11959, 8, 5), "val": labels(1712, 8, 6), "test": labels(3421, 8, 7)}
    check(c6.make_splits(blood), blood, {"train": 10000, "val": 1712, "test": 3421})
    euro = {"all": labels(27000, 10, 8)}
    check(c6.make_splits(euro), euro, {"train": 10000, "val": 2000, "test": 5400})
    assert aborts(c6.make_splits, {"train": labels(10, 2, 9)}).startswith("ABORT: unexpected")


def test_deterministic_and_stratified() -> None:
    lab = {"train": labels(20000, 10, 10), "test": labels(5000, 10, 11)}
    a, b = c6.make_splits(lab), c6.make_splits(lab)
    assert all(np.array_equal(a[s][1], b[s][1]) for s in a)
    full = np.bincount(lab["train"], minlength=10) / len(lab["train"])
    tr = np.bincount(lab["train"][a["train"][1]], minlength=10) / len(a["train"][1])
    assert np.abs(full - tr).max() < 0.002, np.abs(full - tr).max()


def test_fetch_checks_md5() -> None:
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "src.npz"
        src.write_bytes(b"abc")
        want = hashlib.md5(b"abc").hexdigest()
        dest = Path(d) / "dest.npz"
        c6.fetch(src.as_uri(), dest, want)
        assert dest.read_bytes() == b"abc" and not (Path(d) / "dest.npz.part").exists()
        assert "md5" in aborts(c6.fetch, src.as_uri(), dest, "0" * 32)


def test_main_with_fake_loader() -> None:
    fake = {"cifar100": {"train": labels(6000, 20, 12), "test": labels(1200, 20, 13)},
            "eurosat": {"all": labels(3000, 10, 14)}}
    with tempfile.TemporaryDirectory() as d:
        root = Path(d) / "data"
        (root / "cifar100").mkdir(parents=True)
        (root / "cifar100" / "cifar-100-python.tar.gz").write_bytes(b"x")
        out = str(Path(d) / "c6")
        c6.main(["--root", str(root), "--out", out, "--targets", "cifar100", "eurosat",
                 "--no-pin"], loader=lambda t, r: fake[t])
        tsv = Path(out + "_splits.tsv").read_text().splitlines()
        assert tsv[0] == "target\tsplit\tsource\tindex\tlabel"
        assert len(tsv) - 1 == 4800 + 1200 + 1200 + 1920 + 480 + 600, len(tsv)
        rep = Path(out + "_report.md").read_text()
        assert "| cifar100 | test 1,200, train 6,000 | 20 | 4,800 | 1,200 | 1,200 |" in rep, rep
        assert "cifar100/cifar-100-python.tar.gz " + hashlib.md5(b"x").hexdigest() in rep
        assert "exists" in aborts(c6.main, ["--root", str(root), "--out", out, "--no-pin"])


def main() -> None:
    tests = [test_train_test_source, test_official_val_and_all_sources,
             test_deterministic_and_stratified, test_fetch_checks_md5, test_main_with_fake_loader]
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
