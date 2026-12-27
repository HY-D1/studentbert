from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts import c5_vision as c5
from scripts import c6_extract as ex
from scripts import c6_score
from scripts import c6x_adapt as ad
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx
from tests.test_c5_vision import SIZES, FakeSource, Flat, aborts, fake_model, to_tensor

K = 4
ZOO = {**dict.fromkeys(ex.STANDARD, "standard"), **dict.fromkeys(ex.HETERO, "hetero")}
VIT, MAE, CONV = ex.HETERO[0], "vit_base_patch16_224.mae", "convnext_base.fb_in1k"


def final_rows(below: dict, rates: dict) -> list[dict]:
    rows = []
    for t in cs.ORDER:
        for m, z in ZOO.items():
            d = below.get((t, m), -1.0)
            rows.append({"zoo": z, "target": t, "model": m, "lr": f"{rates.get((t, m), 1e-4):g}",
                         "gold_mean": repr(80.0), "ref_test": repr(80.0 + d), "below_ref": str(int(d > 0))})
    return rows


def write(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


def recorded(d: Path) -> Path:
    return write(d / "gold.tsv", [{"zoo": "hetero", "target": t, "model": m, "lr": "0.0001"}
                                  for t in c5.TARGETS for m in ex.HETERO])


def case_rows(d: Path, below: dict, rates: dict) -> list[tuple]:
    out = d / "cases.tsv"
    out.unlink(missing_ok=True)
    ad.main(["cases", "--final-gold", str(write(d / "final.tsv", final_rows(below, rates))), "--gold",
             str(recorded(d)), "--out", str(out), "--no-pin"])
    return [tuple(r) for r in csv.reader(out.read_text().splitlines()[1:], delimiter="\t")]


def test_lists_follow_the_order_the_cap_and_the_reuse_rule() -> None:
    with tempfile.TemporaryDirectory() as td:
        below = {("cifar100", VIT): 3.0, ("eurosat", MAE): 2.0, ("pets", "resnet34"): 1.0,
                 ("bloodmnist", CONV): 5.0, ("dtd", "resnet50"): 90.0, ("dermamnist_c", MAE): 0.5,
                 ("dermamnist_c", "googlenet"): 0.7}
        rows = case_rows(Path(td), below, {("eurosat", MAE): 3e-4, ("cifar100", CONV): 3e-4})
        assert [r[1:5] for r in rows if r[0] == "3a"] == [
            ("new", "lpft", "bloodmnist", CONV), ("14.18", "lpft", "cifar100", VIT),
            ("3b", "lpft", "eurosat", MAE), ("new", "lpft", "pets", "resnet34"),
            ("new", "lpft", "dermamnist_c", "googlenet"), ("new", "lpft", "dermamnist_c", MAE),
            ("new", "lpft", "dtd", "resnet50")], rows
        assert sorted(r[1:6] for r in rows if r[0] == "3b") == sorted(
            ("new", g, t, m, "0.0003") for g in ("block", "lpft")
            for t, m in (("cifar100", CONV), ("eurosat", MAE)))
        many = {("pets", m): float(i + 1) for i, m in enumerate(ZOO) if i < 12}
        rows = case_rows(Path(td), {**many, ("dtd", VIT): 50.0}, {})
        assert [r[1] for r in rows] == ["new"] * 10 + ["not run"] * 3 and rows[0][4] == ex.HETERO[0]
        assert rows[-1][3] == "dtd"


def test_a_wrong_final_gold_stops() -> None:
    with tempfile.TemporaryDirectory() as td:
        d, good = Path(td), final_rows({}, {})
        for change, what in ((lambda r: r[:-1], "whole targets"), (lambda r: r[23:], "whole targets"),
                             (lambda r: [*r, r[0]], "repeated"),
                             (lambda r: [{**r[0], "lr": "0.5"}, *r[1:]], "has rate"),
                             (lambda r: [{**r[0], "zoo": "hetero"}, *r[1:]], "wrong zoo")):
            assert what in aborts(ad.read_final, write(d / "f.tsv", change(good)))
        assert len(ad.read_final(write(d / "f.tsv", good[:5 * 23]))) == 5 * 23
        every = {(t, m): 3e-4 for t in c5.TARGETS for m in ex.HETERO}
        assert "24 changed rates" in aborts(case_rows, d, {}, every)


def model_of(name: str, n: int):
    if ex.zoo(name) == "hetero":
        return fake_model(name, n)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        net = Flat()
    return torch.nn.Sequential(net, torch.nn.Linear(16, n)), to_tensor, to_tensor, {"weights": name}


def world(d: Path) -> dict:
    n = sum(SIZES.values())
    lab = np.arange(n) % K
    perm, rows, i = np.random.default_rng(0).permutation(n), [], 0
    for s, k in SIZES.items():
        rows += [{"split": s, "source": "pool", "index": int(j), "label": int(lab[j])}
                 for j in perm[i:i + k]]
        i += k
    src = {"pool": FakeSource(lab)}
    cells = [("hetero", "cifar100", VIT), ("standard", "pets", "resnet34"), ("standard", "dtd", "resnet34")]
    splits = write(d / "splits.tsv", [{"target": t, **r} for _, t, _ in cells for r in rows])
    env = {"d": d, "splits": splits, "src": src}
    for sub in ("c6", "new", "c5ro", "refits"):
        (d / sub).mkdir()
    for z, t, m in cells:
        net, feats = model_of(m, K)[0][0].eval(), {}
        with torch.no_grad():
            for s in ex.SPLITS:
                part = [r for r in rows if r["split"] == s]
                feats[f"{s}_features"] = net(torch.stack([to_tensor(src["pool"][r["index"]][0])
                                                          for r in part])).numpy()
                feats[f"{s}_labels"] = np.array([r["label"] for r in part])
        ref = c6_score.reference(feats)
        fit = c5.fit_readout(feats, ref["ref_C"])
        old = fx.family(t) == "old"
        write(d / ("c6" if old else "new") / f"{'c6' if old else 'c6x'}_frozen_{z}_{t}.tsv",
              [{"zoo": z, "target": t, "model": m, "ref_val_acc_pts": repr(ref["ref_val_acc_pts"])}])
        folder, log = ((d / "c5ro", d / "c5ro" / "readout_log.jsonl") if z == "hetero" else
                       (d / "refits" / "readouts", d / "refits" / f"refit_{z}.jsonl") if old else
                       (d / "new" / "readouts", d / "new" / "readouts" / t / f"readout_log_{z}.jsonl"))
        (folder / t).mkdir(parents=True)
        np.savez(folder / t / f"{m}.npz", W=fit["W"], b=fit["b"])
        log.write_text(json.dumps({"target": t, "model": m, "md5": ex.md5(folder / t / f"{m}.npz")}) + "\n")
        env[(z, t)] = (folder / t / f"{m}.npz", log)
    env["final"] = write(d / "final.tsv", final_rows(
        {("pets", "resnet34"): 1.0, ("dtd", "resnet34"): 1.0}, {("cifar100", VIT): 3e-4}))
    env["gold"] = recorded(d)
    return env


def train(env: dict, regime: str, t: str, m: str) -> list[dict]:
    d = env["d"]
    ad.main(["train", "--final-gold", str(env["final"]), "--gold", str(env["gold"]), "--out",
             str(d / "runs"), "--regime", regime, "--target", t, "--model", m, "--root", str(d),
             "--splits", str(env["splits"]), "--c6-frozen", str(d / "c6"), "--frozen", str(d / "new"),
             "--c5-readouts", str(d / "c5ro"), "--refits", str(d / "refits"), "--workers", "0",
             "--no-pin"], model_fn=model_of, sources_fn=lambda *_: env["src"])
    return [json.loads((d / "runs" / regime / t / m / f"seed{s}.json").read_text()) for s in (42, 1, 2)]


def test_runs_use_the_final_rate_and_the_right_readout() -> None:
    before = (c5.read_gold_rates, c5.read_frozen, c5.readout_md5s, c5.set_trainable)
    with tempfile.TemporaryDirectory() as td:
        env = world(Path(td))
        for regime, z, t, m, lr in (("block", "hetero", "cifar100", VIT, 3e-4),
                                    ("lpft", "hetero", "cifar100", VIT, 3e-4),
                                    ("lpft", "standard", "pets", "resnet34", 1e-4),
                                    ("lpft", "standard", "dtd", "resnet34", 1e-4)):
            for r in train(env, regime, t, m):
                assert (r["lr"], r["regime"], r["script_md5"]) == (
                    lr, regime, ad.CODE["scripts/c5_vision.py"]), r
                assert (r["trainable_params"] < r["total_params"]) == (regime == "block")
                if regime == "lpft":
                    assert r["readout_md5"] == ex.md5(env[(z, t)][0])
                    assert abs(r["init_val_acc_pts"] - r["ref_val_acc_pts"]) <= c5.INIT_TOL_PTS
        assert (c5.read_gold_rates, c5.read_frozen, c5.readout_md5s, c5.set_trainable) == before


def test_unlisted_cases_and_wrong_readouts_stop() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = world(Path(td))
        for regime, t, m in (("lpft", "pets", "resnet50"), ("block", "pets", "resnet34"),
                             ("lpft", "cifar100", CONV)):
            assert "not on the list" in aborts(train, env, regime, t, m)
        npz, log = env[("standard", "pets")]
        with np.load(npz) as z:
            W, b = z["W"], z["b"]
        np.savez(npz, W=W[::-1], b=b[::-1])
        assert "md5" in aborts(train, env, "lpft", "pets", "resnet34")
        log.write_text(json.dumps({"target": "pets", "model": "resnet34", "md5": ex.md5(npz)}) + "\n")
        assert "LP-FT start accuracy" in aborts(train, env, "lpft", "pets", "resnet34")
        log.write_text(log.read_text() * 2)
        assert "2 readouts" in aborts(train, env, "lpft", "pets", "resnet34")
        assert not list((env["d"] / "runs").rglob("*.json"))


def test_pins_match_the_files() -> None:
    from analysis.paperB_c6_vision import FROZEN_MD5

    assert ad.FROZEN_MD5 == FROZEN_MD5
    for rel, want in ad.CODE.items():
        assert ex.md5(ex.REPO / rel) == want, rel


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
