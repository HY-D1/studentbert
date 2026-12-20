from __future__ import annotations

import csv
import json
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts import c5_vision as cv
from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6_score

SIZES = {"train": 130, "val": 24, "test": 30}
K = 4
MODELS = ("vit_base_patch16_224.dino", "convnext_base.fb_in1k")


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


class FakeSource:
    def __init__(self, labels: np.ndarray):
        self.labels = labels

    def __getitem__(self, i: int):
        rng = np.random.default_rng(i)
        y = int(self.labels[i])
        px = np.clip(40 * y + rng.normal(60, 30, (8, 8, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(px), y


def to_tensor(img):
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)


class FakeViT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = torch.nn.Parameter(torch.zeros(16))
        self.patch_embed = torch.nn.Linear(192, 16)
        self.blocks = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Linear(16, 16))
        self.norm = torch.nn.LayerNorm(16)

    def forward(self, x):
        return self.norm(self.blocks(self.patch_embed(x.flatten(1)) + self.cls_token))


class FakeConvNeXt(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = torch.nn.Linear(192, 16)
        self.stages = torch.nn.Sequential(*(torch.nn.Linear(16, 16) for _ in range(3)))
        self.head_norm = torch.nn.LayerNorm(16)

    def forward(self, x):
        return self.head_norm(self.stages(self.stem(x.flatten(1))))


class Flat(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(192, 16)

    def forward(self, x):
        return self.fc(x.flatten(1))


class Wrap(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x)


def fake_model(name: str, n_classes: int, kind=None):
    with torch.random.fork_rng():
        torch.manual_seed(0)
        inner = (kind or (FakeViT if "vit" in name else FakeConvNeXt))()
    model = torch.nn.Sequential(Wrap(inner), torch.nn.Linear(16, n_classes))
    return model, to_tensor, to_tensor, {"weights": f"fake {name}", "input_size": 8, "dim": 16,
                                         "bn_layers": 0}


def build(d: Path) -> dict:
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
    sources = {"pool": FakeSource(lab)}
    feats, rows_by = d / "features", ex.read_splits(splits)["cifar100"]
    (feats / "cifar100").mkdir(parents=True)
    log, frozen = [], []
    for m in ex.HETERO:
        net = fake_model(m, K)[0][0].eval()
        z = {}
        with torch.no_grad():
            for s in ex.SPLITS:
                x = torch.stack([to_tensor(sources["pool"][i][0]) for _, i, _ in rows_by[s]])
                z[f"{s}_features"] = net(x).numpy()
                z[f"{s}_labels"] = np.array([y for _, _, y in rows_by[s]])
        f = feats / "cifar100" / f"{m}.npz"
        np.savez(f, **z)
        log.append({"target": "cifar100", "model": m, "md5": ex.md5(f)})
        r = c6_score.reference(z)
        frozen.append({"target": "cifar100", "model": m, "zoo": "hetero",
                       "ref_C": repr(r["ref_C"]), "ref_val_acc_pts": repr(r["ref_val_acc_pts"]),
                       "ref_test_acc_pts": repr(r["ref_test_acc_pts"])})
    (feats / "extract_log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    fdir = d / "frozen"
    fdir.mkdir()
    for t in cv.TARGETS:
        with (fdir / f"c6_frozen_hetero_{t}.tsv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(frozen[0]), delimiter="\t",
                               lineterminator="\n")
            w.writeheader()
            w.writerows({**r, "target": t} for r in frozen)
    gold = d / "gold.tsv"
    with gold.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["zoo", "target", "model", "lr"])
        for t in cv.TARGETS:
            for i, m in enumerate(ex.HETERO):
                w.writerow(["hetero", t, m, ft.LRS["hetero"][i % 3]])
        w.writerow(["standard", "cifar100", "resnet34", "0.0003"])
    return {"d": d, "splits": splits, "sources": sources, "feats": feats, "frozen": fdir,
            "gold": gold}


def readout(env: dict, out: str = "ro") -> Path:
    cv.main(["readout", "--splits", str(env["splits"]), "--frozen-dir", str(env["frozen"]),
             "--out", str(env["d"] / out), "--features", str(env["feats"]), "--models", *MODELS,
             "--targets", "cifar100", "--no-pin"])
    return env["d"] / out


def train(env: dict, regime: str, out: str = "runs", ro: str = "ro", model_fn=fake_model):
    cv.main(["train", "--splits", str(env["splits"]), "--frozen-dir", str(env["frozen"]),
             "--out", str(env["d"] / out), "--root", str(env["d"]), "--gold", str(env["gold"]),
             "--readouts", str(env["d"] / ro), "--regime", regime, "--models", *MODELS,
             "--targets", "cifar100", "--seeds", "42", "--workers", "0", "--no-pin"],
            model_fn=model_fn, sources_fn=lambda t, r: env["sources"])
    return {m: json.loads((env["d"] / out / regime / "cifar100" / m / "seed42.json").read_text())
            for m in MODELS}


def test_readout_reproduces_frozen_reference_and_folds() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = build(Path(td))
        ro = readout(env)
        recs = [json.loads(x) for x in (ro / "readout_log.jsonl").read_text().splitlines()]
        assert [r["model"] for r in recs] == list(MODELS)
        for r in recs:
            assert r["fold_rel_err"] <= cv.FOLD_RTOL and r["C"] in c6_score.GRID
            with np.load(ro / "cifar100" / f"{r['model']}.npz") as z:
                assert z["W"].shape == (K, 16) and z["b"].shape == (K,)
            assert r["md5"] == ex.md5(ro / "cifar100" / f"{r['model']}.npz")
        assert aborts(readout, env).startswith("ABORT: ")


def test_readout_stops_when_refit_differs() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = build(Path(td))
        p = env["frozen"] / "c6_frozen_hetero_cifar100.tsv"
        rows = list(csv.DictReader(p.read_text().splitlines(), delimiter="\t"))
        i = [r["model"] for r in rows].index(MODELS[0])
        rows[i]["ref_test_acc_pts"] = repr(float(rows[i]["ref_test_acc_pts"]) - 1e-9)
        with p.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t",
                               lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        assert "refit accuracy" in aborts(readout, env)


def test_fold_matches_sklearn_on_shifted_features() -> None:
    rng = np.random.default_rng(1)
    y = np.arange(200) % 3
    z = {f"{s}_features": rng.normal(5, 3, (200, 6)) * [1, 10, 0.1, 1, 1, 1] + y[:, None]
         for s in ex.SPLITS}
    z.update({f"{s}_labels": y for s in ex.SPLITS})
    r = cv.fit_readout(z, 1.0)
    assert r["fold_err"] < 1e-9, r["fold_err"]


def test_block_trains_only_the_last_unit_and_after() -> None:
    model = fake_model("vit_x", K)[0]
    info = cv.set_trainable(model, "block")
    assert info["trainable_prefixes"] == ["blocks.1", "norm"], info
    assert info["trainable_params"] == 16 * 16 + 16 + 2 * 16 + 16 * K + K
    model = fake_model("convnext_x", K)[0]
    info = cv.set_trainable(model, "block")
    assert info["trainable_prefixes"] == ["head_norm", "stages.2"], info
    info = cv.set_trainable(fake_model("vit_x", K)[0], "lpft")
    assert info["trainable_params"] == info["total_params"]
    flat = fake_model("x", K, kind=Flat)[0]
    assert "neither blocks nor stages" in aborts(cv.set_trainable, flat, "block")
    odd = fake_model("vit_x", K)[0]
    odd[0].inner.blocks = torch.nn.Sequential(OrderedDict([("1", torch.nn.Linear(16, 16)),
                                                           ("0", torch.nn.Linear(16, 16))]))
    assert "earlier unit" in aborts(cv.set_trainable, odd, "block")


def test_block_runs_keep_frozen_tensors_and_use_gold_rate() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = build(Path(td))
        recs = train(env, "block")
        for m in MODELS:
            r = recs[m]
            assert r["lr"] == ft.LRS["hetero"][ex.HETERO.index(m) % 3], (m, r["lr"])
            assert r["regime"] == "block" and r["frozen_checked"] > 0 and r["drop_rates"] == []
            assert r["trainable_params"] < r["total_params"]
            assert len(r["train_loss"]) == ft.EPOCHS and r["nonfinite_losses"] == 0
            assert "init_val_acc_pts" not in r
            with np.load(env["d"] / "runs" / "block" / "cifar100" / m / "seed42.npz") as z:
                acc = 100.0 * float((z["test_preds"] == z["test_labels"]).mean())
            assert acc == r["test_acc_pts"]
        f = env["d"] / "runs" / "block" / "cifar100" / MODELS[0] / "seed42.json"
        before = f.stat().st_mtime_ns
        train(env, "block")
        assert f.stat().st_mtime_ns == before


def test_lpft_starts_from_the_readout() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = build(Path(td))
        readout(env)
        recs = train(env, "lpft")
        for m in MODELS:
            r = recs[m]
            assert abs(r["init_val_acc_pts"] - r["ref_val_acc_pts"]) <= cv.INIT_TOL_PTS, r
            assert r["trainable_params"] == r["total_params"] and r["frozen_checked"] == 0
            assert r["readout_md5"] == ex.md5(env["d"] / "ro" / "cifar100" / f"{m}.npz")


def test_lpft_stops_on_a_wrong_or_changed_head() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = build(Path(td))
        ro = readout(env)
        f = ro / "cifar100" / f"{MODELS[0]}.npz"
        with np.load(f) as z:
            W, b = z["W"], z["b"]
        np.savez(f, W=W[::-1].copy(), b=b[::-1].copy())
        assert "md5" in aborts(train, env, "lpft")
        log = ro / "readout_log.jsonl"
        recs = [json.loads(x) for x in log.read_text().splitlines()]
        recs[0]["md5"] = ex.md5(f)
        log.write_text("".join(json.dumps(r) + "\n" for r in recs))
        assert "LP-FT start accuracy" in aborts(train, env, "lpft", out="runs2")


def test_changed_frozen_tensor_stops_the_run() -> None:
    real = ft.train

    def leaky(model, *args, **kw):
        out = real(model, *args, **kw)
        with torch.no_grad():
            model[0].inner.blocks[0].weight.add_(1e-3)
        return out

    with tempfile.TemporaryDirectory() as td:
        env = build(Path(td))
        ft.train = leaky
        try:
            msg = aborts(train, env, "block")
        finally:
            ft.train = real
        assert "frozen tensor 0.inner.blocks.0.weight changed" in msg, msg


def test_gold_rates_are_checked() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = build(Path(td))
        rates = cv.read_gold_rates(env["gold"], False)
        assert len(rates) == 24 and rates[("eurosat", ex.HETERO[1])] == 3e-05
        lines = env["gold"].read_text().splitlines()
        env["gold"].write_text("\n".join([lines[0], lines[1].replace("1e-05", "0.001"),
                                          *lines[2:]]) + "\n")
        assert "off the grid" in aborts(cv.read_gold_rates, env["gold"], False)
        env["gold"].write_text("\n".join(lines[:5]) + "\n")
        assert "expected 24" in aborts(cv.read_gold_rates, env["gold"], False)


def test_pins_name_the_design_files() -> None:
    assert set(cv.CODE) >= {"docs/paperB_c5_adaptation_regimes_design.md",
                            "docs/paperB_c5_vision_amendment1.md", "scripts/c6_finetune.py"}
    assert cv.CODE["scripts/c6_finetune.py"] == "fb6e5c78eaef09be8754e08b8274d887"
    for rel, want in cv.CODE.items():
        assert ex.md5(ex.REPO / rel) == want, rel


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
