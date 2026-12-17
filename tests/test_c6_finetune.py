from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6_pilot_report as pr

SIZES = {"train": 130, "val": 24, "test": 30}
K = 4
DIMS = {"resnet34": 512, "resnet50": 2048, "resnet101": 2048, "resnet152": 2048,
        "densenet121": 1024, "densenet169": 1664, "densenet201": 1920, "mnasnet1_0": 1280,
        "mobilenet_v2": 1280, "googlenet": 1024, "inception_v3": 2048}


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


class FakeSource:
    def __init__(self, labels: np.ndarray, wrong: int | None = None):
        self.labels, self.wrong = labels, wrong

    def __getitem__(self, i: int):
        rng = np.random.default_rng(i)
        y = int(self.labels[i])
        px = np.clip(40 * y + rng.normal(60, 8, (8, 8, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(px), (y + 1 if i == self.wrong else y)


def build(d: Path, wrong: int | None = None):
    n = sum(SIZES.values())
    lab = np.arange(n) % K
    order = np.random.default_rng(0).permutation(n)
    rows, start = [], 0
    for s, m in SIZES.items():
        rows += [("cifar100", s, "pool", int(i), int(lab[i])) for i in order[start:start + m]]
        start += m
    splits = d / "splits.tsv"
    with splits.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["target", "split", "source", "index", "label"])
        w.writerows(rows)
    return splits, {"pool": FakeSource(lab, wrong)}


def to_tensor(img):
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)


def fake_model(name: str, n_classes: int):
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(192, n_classes))
    return net, to_tensor, to_tensor, {"weights": f"fake {name}", "input_size": 8, "dim": 192}


def broken_model(name: str, n_classes: int):
    if name == "mnasnet1_0":
        raise RuntimeError("CUDA out of memory (simulated)")
    return fake_model(name, n_classes)


def run(d: Path, splits: Path, sources: dict, out: str, model_fn=fake_model, extra=()):
    ft.main(["--root", str(d), "--splits", str(splits), "--out", str(d / out), "--models",
             "resnet34", "mnasnet1_0", "--targets", "cifar100", "--seeds", "42", "--workers",
             "0", "--no-pin", *extra], model_fn=model_fn, sources_fn=lambda t, r: sources)


def results(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*.json") if not p.name.endswith(".part.json"))


def test_schedule_warms_up_then_decays() -> None:
    f = [ft.lr_factor(s, 10, 100) for s in range(100)]
    assert f[0] == 0.1 and f[9] == 1.0 and f[10] == 1.0, f[:11]
    assert all(a < b for a, b in zip(f[:10], f[1:10], strict=False))
    assert all(a >= b for a, b in zip(f[10:], f[11:], strict=False)) and 0 < f[-1] < 0.001


def test_runs_write_results_and_skip_existing() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, sources = build(d)
        run(d, splits, sources, "a")
        files = results(d / "a")
        assert len(files) == 6, files
        names = {p.name for p in files}
        assert names == {f"lr{lr:g}_seed42.json" for lr in ft.LRS["standard"]}, names
        want = ex.read_splits(splits)["cifar100"]
        for p in files:
            rec = json.loads(p.read_text())
            z = np.load(p.parent / p.name.replace(".json", ".npz"))
            for s in ("val", "test"):
                assert z[f"{s}_labels"].tolist() == [r[2] for r in want[s]]
                acc = 100.0 * float((z[f"{s}_preds"] == z[f"{s}_labels"]).mean())
                assert rec[f"{s}_acc_pts"] == acc
            assert rec["preds_md5"] == ex.md5(p.parent / p.name.replace(".json", ".npz"))
            assert len(rec["train_loss"]) == ft.EPOCHS and rec["nonfinite_losses"] == 0
            assert rec["steps"] == ft.EPOCHS * (SIZES["train"] // ft.BATCH)
            assert rec["n_classes"] == K and rec["zoo"] == "standard"
            assert rec["script_md5"] == ex.md5(ex.REPO / "scripts" / "c6_finetune.py")
        before = {p: p.stat().st_mtime_ns for p in files}
        run(d, splits, sources, "a")
        assert {p: p.stat().st_mtime_ns for p in results(d / "a")} == before
        run(d, splits, sources, "b")
        for p in files:
            q = d / "b" / p.relative_to(d / "a")
            ra, rb = json.loads(p.read_text()), json.loads(q.read_text())
            assert ra["train_loss"] == rb["train_loss"], "same seed must give the same run"
        losses = {json.loads(p.read_text())["train_loss"][-1] for p in files}
        assert len(losses) == 3, "the 3 rates must give different runs"
        assert not list((d / "a").rglob("*.part.*"))


def test_failures_are_recorded_and_retried() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, sources = build(d)
        msg = aborts(run, d, splits, sources, "a", broken_model)
        assert msg == "ABORT: 3 runs failed", msg
        errs = sorted((d / "a").rglob("*.error.txt"))
        assert len(errs) == 3 and "simulated" in errs[0].read_text()
        assert len(results(d / "a")) == 3
        run(d, splits, sources, "a")
        assert len(results(d / "a")) == 6 and not list((d / "a").rglob("*.error.txt"))
        splits, sources = build(d, wrong=int(np.random.default_rng(0).permutation(184)[0]))
        assert aborts(run, d, splits, sources, "c") == "ABORT: 6 runs failed"
        assert "splits file says" in next((d / "c").rglob("*.error.txt")).read_text()


def test_bn_momentum_reset() -> None:
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 1), torch.nn.BatchNorm2d(4, momentum=0.0003),
                              torch.nn.BatchNorm1d(4), torch.nn.LayerNorm(4))
    info = ft.reset_bn_momentum(net)
    assert info["bn_layers"] == 2 and info["bn_momentum_changed"] == 1, info
    assert len(info["bn_momentum_before"]) == 2, info
    assert all(m.momentum == ft.BN_MOMENTUM for m in net.modules()
               if isinstance(m, torch.nn.modules.batchnorm._BatchNorm))
    assert ft.reset_bn_momentum(net)["bn_momentum_changed"] == 0


def test_grid_and_seed_checks() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, sources = build(d)
        assert "not in the standard grid" in aborts(run, d, splits, sources, "a",
                                                    extra=("--lrs", "1e-5"))
        assert "not all in" in aborts(run, d, splits, sources, "a", extra=("--seeds", "7"))
        assert "not a C6 candidate" in aborts(ft.main, ["--root", ".", "--splits", "x",
                                                        "--out", "y", "--models", "resnet18"])


def test_real_networks_build_and_train_forward() -> None:
    if not (importlib.util.find_spec("torchvision") and importlib.util.find_spec("timm")):
        print("     skip: torchvision or timm not installed (runs in the qt env)")
        return
    for name in (*ex.STANDARD, *ex.HETERO):
        model, train_tf, eval_tf, info = ft.build_model(name, 5, pretrained=False)
        want = DIMS.get(name, 1024 if "convnext" in name else 768)
        assert info["dim"] == want, (name, info["dim"], want)
        assert (info["bn_momentum_changed"] > 0) == (name == "mnasnet1_0"), (name, info)
        assert all(m.momentum == ft.BN_MOMENTUM for m in model.modules()
                   if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)), name
        want_size = ex.SIZE_FIXED.get(name, 299 if name == "inception_v3" else 224)
        assert info["input_size"] == want_size, (name, info["input_size"])
        img = Image.fromarray(np.zeros((40, 40, 3), dtype=np.uint8))
        assert tuple(train_tf(img).shape) == (3, want_size, want_size), name
        y = model.train()(torch.zeros(2, 3, want_size, want_size))
        assert isinstance(y, torch.Tensor) and tuple(y.shape) == (2, 5), (name, type(y))
        del model


def fake_logs(d: Path, slow: str = "resnet152") -> tuple[Path, Path]:
    tfac = {"cifar100": 1.0, "pets": 0.4, "eurosat": 0.8, "bloodmnist": 0.7}
    paths = []
    for zoo, names in (("standard", ex.STANDARD), ("hetero", ex.HETERO)):
        p = d / f"{zoo}.jsonl"
        with p.open("w") as fh:
            for k, m in enumerate(names):
                base = 100.0 + k
                if m in (slow, "vit_base_patch14_dinov2.lvd142m"):
                    base = 500.0
                if m in ("mnasnet1_0", "convnext_base.fb_in1k"):
                    base = 10.0
                for t, f in tfac.items():
                    fh.write(json.dumps({"target": t, "model": m, "seconds": base * f,
                                         "gpu": "fake"}) + "\n")
        paths.append(p)
    return paths[0], paths[1]


def test_pilot_report_projects_gpu_hours() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        std, het = fake_logs(d)
        ext = {**pr.read_log(std), **pr.read_log(het)}
        factor = {"standard": 2.0, "hetero": 3.0}
        for zoo, models in pr.PILOT.items():
            for m in models:
                for lr in ft.LRS[zoo]:
                    p = d / "runs" / "cifar100" / m / f"lr{lr:g}_seed42.json"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(json.dumps({
                        "n_classes": 100, "nonfinite_losses": 0, "val_acc_pts": 50.0,
                        "test_acc_pts": 49.0, "train_loss": [1.0], "peak_mem_gb": 3.0,
                        "gpu": "fake", "seconds": factor[zoo] * ext[("cifar100", m)]["seconds"]}))
        argv = ["--runs", str(d / "runs"), "--std-log", str(std), "--het-log", str(het),
                "--no-pin"]
        pr.main([*argv, "--out", str(d / "rep")])
        rep = (d / "rep.md").read_text()
        want = {z: 9 * factor[z] * sum(ext[(t, m)]["seconds"] for m in names for t in ex.TARGETS)
                / 3600 for z, names in (("standard", ex.STANDARD), ("hetero", ex.HETERO))}
        assert f"projected {want['standard']:.1f} GPU-hours for 396 runs" in rep, rep
        assert f"projected {want['hetero']:.1f} GPU-hours for 432 runs" in rep, rep
        assert f"Total projected {sum(want.values()):.1f} GPU-hours for 828 runs" in rep, rep
        assert "- Results: 12 of 12; problems: 0." in rep and "within the limit" in rep, rep
        bad = d / "runs" / "cifar100" / "mnasnet1_0" / "lr0.001_seed42.json"
        rec = json.loads(bad.read_text())
        bad.write_text(json.dumps({**rec, "val_acc_pts": 1.0, "nonfinite_losses": 4}))
        (d / "runs" / "cifar100" / "resnet152" / "lr0.0001_seed42.json").unlink()
        pr.main([*argv, "--out", str(d / "rep2")])
        rep2 = (d / "rep2.md").read_text()
        assert "- Results: 11 of 12; problems: 3." in rep2, rep2
        assert "standard: ratio of run seconds to CIFAR-100 extraction seconds not computed" in rep2
        assert "Total projection: not computed." in rep2
        assert "exists" in aborts(pr.main, [*argv, "--out", str(d / "rep")])
        (d / "x").mkdir()
        std2, het2 = fake_logs(d / "x", slow="densenet201")
        msg = aborts(pr.main, ["--runs", str(d / "runs"), "--std-log", str(std2), "--het-log",
                               str(het2), "--no-pin", "--out", str(d / "rep3")])
        assert "pilot rule gives" in msg, msg


def main() -> None:
    tests = [test_schedule_warms_up_then_decays, test_runs_write_results_and_skip_existing,
             test_failures_are_recorded_and_retried, test_bn_momentum_reset,
             test_grid_and_seed_checks,
             test_real_networks_build_and_train_forward, test_pilot_report_projects_gpu_hours]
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
