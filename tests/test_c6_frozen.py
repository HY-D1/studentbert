from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts import c6_extract as ex
from scripts import c6_score as sc
from scripts.task4_score import logme_multiclass
from src.estimators.hscore import hscore

SIZES = {"cifar100": {"train": 60, "val": 24, "test": 30},
         "eurosat": {"train": 40, "val": 20, "test": 20}}
CLASSES = {"cifar100": 4, "eurosat": 3}


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


class FakeSource:
    def __init__(self, labels: np.ndarray, seed: int, wrong: int | None = None):
        self.labels, self.seed, self.wrong = labels, seed, wrong

    def __getitem__(self, i: int):
        rng = np.random.default_rng(self.seed * 100003 + i)
        y = int(self.labels[i])
        px = np.clip(40 * y + rng.normal(60, 8, (8, 8, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(px), (y + 1 if i == self.wrong else y)


def build(d: Path, wrong: int | None = None):
    rows, sources = [], {}
    for k, (t, sizes) in enumerate(SIZES.items()):
        n = sum(sizes.values())
        lab = np.arange(n) % CLASSES[t]
        sources[t] = {"pool": FakeSource(lab, k, wrong)}
        order = np.random.default_rng(k).permutation(n)
        start = 0
        for s, m in sizes.items():
            for i in order[start:start + m]:
                rows.append((t, s, "pool", int(i), int(lab[i])))
            start += m
    splits = d / "splits.tsv"
    with splits.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["target", "split", "source", "index", "label"])
        w.writerows(rows)
    return splits, sources


def fake_model(name: str):
    torch.manual_seed(len(name))
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(192, 6))

    def tf(img):
        return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)

    return net.eval(), tf, {"weights": f"fake {name}", "input_size": 8}


def run_extract(d: Path, splits: Path, sources: dict, models=ex.STANDARD):
    ex.main(["--root", str(d), "--splits", str(splits), "--out", str(d / "feat"), "--models",
             *models, "--targets", *SIZES, "--workers", "0", "--batch", "16", "--no-pin"],
            model_fn=fake_model, sources_fn=lambda t, r: sources[t])


def test_extract_writes_features_in_splits_order() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, sources = build(d)
        run_extract(d, splits, sources, ex.STANDARD[:2])
        log = [json.loads(x) for x in (d / "feat" / "extract_log.jsonl").read_text().splitlines()]
        assert len(log) == 4, len(log)
        want = ex.read_splits(splits)
        for r in log:
            f = d / "feat" / r["target"] / f"{r['model']}.npz"
            assert r["md5"] == ex.md5(f) and r["dim"] == 6 and r["zoo"] == "standard"
            z = np.load(f)
            for s in ex.SPLITS:
                assert z[f"{s}_features"].shape == (SIZES[r["target"]][s], 6)
                assert z[f"{s}_labels"].tolist() == [x[2] for x in want[r["target"]][s]]
            assert not list(f.parent.glob("*.part.npz"))
        run_extract(d, splits, sources, ex.STANDARD[:2])
        again = (d / "feat" / "extract_log.jsonl").read_text().splitlines()
        assert len(again) == 4, "existing outputs must be skipped"


def test_extract_checks_labels_and_names() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, sources = build(d, wrong=5)
        try:
            run_extract(d, splits, sources, ex.STANDARD[:1])
        except ValueError as e:
            assert "splits file says" in str(e)
        else:
            raise AssertionError("label mismatch not caught")
        assert "not a C6 candidate" in aborts(ex.zoo, "resnet18")
        assert len(ex.STANDARD) == 11 and len(ex.HETERO) == 12
        assert not set(ex.STANDARD) & set(ex.HETERO)


def test_reference_tie_goes_to_smaller_c() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 30)
    z = {}
    for s in ex.SPLITS:
        z[f"{s}_labels"] = y
        z[f"{s}_features"] = np.eye(3)[y] * 10 + rng.normal(0, 0.01, (90, 3))
    r = sc.reference(z)
    assert all(r[f"val_acc_pts_C{c:g}"] == 100 for c in sc.GRID), r
    assert r["ref_C"] == sc.GRID[0] and r["ref_test_acc_pts"] == 100


def test_score_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, sources = build(d)
        run_extract(d, splits, sources)
        out = str(d / "scores")
        sc.main(["--features", str(d / "feat"), "--splits", str(splits), "--out", out,
                 "--targets", *SIZES, "--zoo", "standard", "--no-pin"])
        with open(out + ".tsv") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        assert len(rows) == 22 and tuple(rows[0]) == sc.COLS, (len(rows), tuple(rows[0]))
        r = rows[0]
        z = np.load(d / "feat" / r["target"] / f"{r['model']}.npz")
        assert float(r["hscore"]) == hscore(z["train_features"], z["train_labels"])[0]
        assert float(r["logme"]) == logme_multiclass(z["train_features"], z["train_labels"])[0]
        assert all(float(x["ref_C"]) in sc.GRID for x in rows)
        assert all(0 <= float(x["ref_test_acc_pts"]) <= 100 for x in rows)
        rep = Path(out + "_report.md").read_text()
        assert "- Records: 22 (targets cifar100, eurosat; zoo standard)." in rep, rep
        assert f"scores.tsv md5 {ex.md5(out + '.tsv')}" in rep
        assert "exists" in aborts(sc.main, ["--features", str(d / "feat"), "--splits",
                                            str(splits), "--out", out, "--no-pin"])
        f = d / "feat" / "eurosat" / "resnet34.npz"
        f.write_bytes(f.read_bytes() + b"\0")
        msg = aborts(sc.main, ["--features", str(d / "feat"), "--splits", str(splits), "--out",
                               str(d / "s2"), "--targets", *SIZES, "--zoo", "standard",
                               "--no-pin"])
        assert "extract_log says" in msg, msg


def main() -> None:
    tests = [test_extract_writes_features_in_splits_order, test_extract_checks_labels_and_names,
             test_reference_tie_goes_to_smaller_c, test_score_end_to_end]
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
