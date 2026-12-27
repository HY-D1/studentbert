from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from analysis import paperB_c6x_gates as gates
from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx

SCRIPT = fx.CODE["scripts/c6_finetune.py"]
Y = {"val": np.arange(200) % 4, "test": np.arange(400) % 4}


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def record(root: Path, t: str, m: str, lr: float, seed: int, val: float, test: float = 50.0,
           **over) -> Path:
    p = root / t / m / f"lr{lr:g}_seed{seed}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays, acc = {}, {}
    for s, want in (("val", val), ("test", test)):
        y, n = Y[s], len(Y[s])
        pred = y.copy()
        pred[round(n * want / 100):] += 1
        arrays |= {f"{s}_preds": pred, f"{s}_labels": y}
        acc[f"{s}_acc_pts"] = 100.0 * float((pred == y).mean())
        acc[f"n_{s}"] = n
    np.savez(p.with_suffix(".npz"), **arrays)
    rec = {"target": t, "model": m, "zoo": ex.zoo(m), "lr": lr, "seed": seed, **acc,
           "train_loss": [1.0] * ft.EPOCHS, "nonfinite_losses": 0, "steps": 20, "seconds": 5.0,
           "preds_md5": ex.md5(p.with_suffix(".npz")), "script_md5": SCRIPT, **over}
    p.write_text(json.dumps({k: v for k, v in rec.items() if v is not None}))
    return p


def gold_table(d: Path, best: dict[tuple[str, str], int], seed42: float = 50.0) -> Path:
    p = d / "gold.tsv"
    with p.open("w") as fh:
        fh.write("zoo\ttarget\tmodel\tlr\tedge\tval_mean_rate1\tval_mean_rate2\tval_mean_rate3\t"
                 "gold_mean\tgold_seed42\tgold_seed1\tgold_seed2\n")
        for z, ms in cs.ZOOS.items():
            for t in fx.TARGETS["old"]:
                for m in ms:
                    i = best.get((t, m), 1)
                    val = [60.0 + (j == i) for j in range(3)]
                    fh.write("\t".join([z, t, m, f"{ft.LRS[z][i]:g}", str(int(i != 1)),
                                        *map(repr, val), "50.0", repr(seed42), "50.0", "50.0"])
                             + "\n")
    return p


def plan(d: Path, kind: str, targets: list[str], gold: Path, name: str) -> list[dict]:
    cs.main(["--kind", kind, "--targets", *targets, "--gold", str(gold), "--runs",
             str(d / "runs"), "--out", str(d / name), "--no-pin"])
    return list(csv.DictReader((d / name).read_text().splitlines(), delimiter="\t"))


def test_rate_lists_are_those_of_the_design() -> None:
    assert fx.rates("pets", "standard") == (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
    assert fx.rates("pets", "hetero") == (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
    assert fx.rates("dtd", "standard") == (3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
    assert fx.rates("dtd", "hetero") == (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3)


def test_next_rate_follows_the_edge_rule() -> None:
    def old(*v: float) -> dict:
        return dict(zip(ft.LRS["standard"], v, strict=True))

    f = fx.next_rates
    assert f("pets", "standard", old(1, 2, 1)) == []
    assert f("pets", "standard", old(2, 1, 1)) == [3e-5]
    assert f("pets", "standard", old(1, 1, 2)) == [3e-3]
    assert f("pets", "standard", old(2, 2, 1)) == [3e-5], "a tie goes to the smaller rate"
    assert f("pets", "standard", {**old(2, 1, 1), 3e-5: 1}) == [], "the added rate lost"
    assert f("pets", "standard", {**old(2, 1, 1), 3e-5: 3}) == [1e-5]
    assert f("pets", "standard", {**old(2, 1, 1), 3e-5: 2}) == [1e-5], "tie, smaller rate"
    assert f("pets", "standard", {**old(1, 1, 2), 3e-3: 2}) == [], "tie, smaller rate"
    assert f("pets", "standard", {**old(2, 1, 1), 3e-5: 3, 1e-5: 4}) == [], "never a third"
    assert f("pets", "standard", {**old(1, 1, 2), 3e-3: 3, 1e-2: 4}) == []
    assert f("dtd", "hetero", {}) == list(fx.GRIDS["new"]["hetero"])
    assert f("dtd", "hetero", {1e-5: 1, 3e-5: 2, 3e-4: 1}) == [1e-4]
    assert f("dtd", "hetero", {1e-5: 1, 3e-5: 1, 1e-4: 1, 3e-4: 2}) == [1e-3]
    assert "one direction" in aborts(f, "pets", "standard", {**old(1, 2, 1), 3e-5: 1, 3e-3: 1})
    assert "one direction" in aborts(f, "pets", "standard", {**old(2, 1, 1), 1e-5: 1})


def test_both_added_rates_come_in_the_order_of_the_design() -> None:
    want = {("pets", "standard"): ((3e-5, 1e-5), (3e-3, 1e-2)),
            ("pets", "hetero"): ((3e-6, 1e-6), (3e-4, 1e-3)),
            ("dtd", "standard"): ((1e-5, 3e-6), (3e-3, 1e-2)),
            ("dtd", "hetero"): ((3e-6, 1e-6), (1e-3, 3e-3))}
    for (t, z), sides in want.items():
        grid = fx.GRIDS[fx.family(t)][z]
        for edge, steps in zip((grid[0], grid[-1]), sides, strict=True):
            val = {lr: 60.0 + (lr == edge) for lr in grid}
            for k, lr in enumerate(steps):
                assert fx.next_rates(t, z, val) == [lr], (t, z, edge, k)
                val[lr] = 62.0 + k
            assert fx.next_rates(t, z, val) == []


def test_equal_counts_tie_despite_float_noise() -> None:
    def mean(*k: int) -> float:
        return sum(100.0 * x / 573 for x in k) / 3

    low, high = 75.33449680046539, 75.3344968004654
    assert low < high and abs(mean(430, 430, 435) - low) < 1e-12
    val = {1e-5: low, 3e-5: high, 1e-4: 60.0, 3e-4: 60.0}
    assert fx.best_rate(val) == 1e-5 and fx.next_rates("dtd", "hetero", val) == [3e-6]
    one_more = {**val, 3e-5: mean(430, 430, 436)}
    assert fx.best_rate(one_more) == 3e-5 and fx.next_rates("dtd", "hetero", one_more) == []
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        gold = gold_table(d, {})
        text = gold.read_text()
        for m in ("vit_base_patch16_clip_224.laion2b", "convnext_base.clip_laion2b",
                  "deit_base_patch16_224.fb_in1k"):
            row = f"hetero\tbloodmnist\t{m}\t3e-05\t0\t60.0\t61.0\t"
            assert text.count(row) == 1
            text = text.replace(row, row.replace("60.0", repr(61.0 - 1e-13)))
            gold.write_text(text)
            if m.startswith("deit"):
                assert "breaks the gold rule" in aborts(cs.read_gold, gold, False)
                break
            table = cs.read_gold(gold, False)
            assert table[("bloodmnist", m)]["lr"] == 1e-5
            assert table[("bloodmnist", m)]["test_seed42"] is None
        rows = cs.cases("campaign", ("bloodmnist",), table, {})
        assert [(r[3], r[4]) for r in rows] == [
            ("vit_base_patch16_clip_224.laion2b", "3e-06"),
            ("convnext_base.clip_laion2b", "3e-06")], rows


def test_plan_reads_gold_and_records() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        gold = gold_table(d, {("pets", "resnet34"): 0, ("bloodmnist", "mnasnet1_0"): 2,
                              ("pets", "convnext_base.fb_in1k"): 2})
        rows = plan(d, "campaign", ["bloodmnist", "pets"], gold, "a.tsv")
        assert [(r["order"], r["target"], r["model"], r["lr"], r["seeds"]) for r in rows] == [
            ("2", "pets", "resnet34", "3e-05", "42 1 2"),
            ("2", "pets", "convnext_base.fb_in1k", "0.0003", "42 1 2"),
            ("4", "bloodmnist", "mnasnet1_0", "0.003", "42 1 2")], rows
        for s in (42, 1):
            record(d / "runs", "pets", "resnet34", 3e-5, s, 70.0)
        rows = plan(d, "campaign", ["pets"], gold, "b.tsv")
        assert [r["lr"] for r in rows] == ["3e-05", "0.0003"], "two of three seeds is not done"
        record(d / "runs", "pets", "resnet34", 3e-5, 2, 70.0)
        rows = plan(d, "campaign", ["pets"], gold, "c.tsv")
        assert [r["lr"] for r in rows] == ["1e-05", "0.0003"], rows
        assert len(plan(d, "campaign", ["dtd"], gold, "e.tsv")) == 92
        pilot = plan(d, "pilot", ["aircraft"], gold, "f.tsv")
        assert len(pilot) == 16 and {r["seeds"] for r in pilot} == {"42"}
        rerun = plan(d, "rerun", ["cifar100", "pets"], gold, "g.tsv")
        assert len(rerun) == 8 and ("pets", "convnext_base.fb_in1k", "0.0001") in {
            (r["target"], r["model"], r["lr"]) for r in rerun}
        assert "exists" in aborts(plan, d, "rerun", ["pets"], gold, "g.tsv")
        assert "are not all in" in aborts(plan, d, "pilot", ["pets"], gold, "h.tsv")
        gold.write_text(gold.read_text().replace("\t0.0003\t0\t", "\t0.0001\t0\t", 1))
        assert "breaks the gold rule" in aborts(plan, d, "rerun", ["pets"], gold, "i.tsv")


def test_bad_records_stop() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        a = ("dtd", "resnet34", 1e-4, 42)
        ok = record(d / "a", *a, 70.0)
        assert cs.load_records(d / "a", ("dtd",))[a]["val_acc_pts"] == 70.0
        record(d / "b", *a, 70.0, val_acc_pts=71.0)
        assert "accuracy or count" in aborts(cs.load_records, d / "b", ("dtd",))
        record(d / "c", *a, 70.0, script_md5="x")
        assert "script_md5" in aborts(cs.load_records, d / "c", ("dtd",))
        no_md5 = record(d / "e", *a, 70.0, script_md5=None)
        assert "script_md5" in aborts(cs.read_record, no_md5)
        assert cs.read_record(no_md5, kept_pilot=True)["seed"] == 42
        ok.rename(ok.with_name("lr0.0003_seed42.json"))
        ok.with_suffix(".npz").rename(ok.with_name("lr0.0003_seed42.npz"))
        assert "holds the record" in aborts(cs.load_records, d / "a", ("dtd",))


class Source:
    def __init__(self, labels: np.ndarray):
        self.y = labels

    def __getitem__(self, i: int):
        px = np.random.default_rng(i).normal(60 + 40 * self.y[i], 8, (8, 8, 3))
        return Image.fromarray(np.clip(px, 0, 255).astype(np.uint8)), int(self.y[i])


def tiny(name: str, k: int):
    def tf(img):
        return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)

    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(192, k))
    return net, tf, tf, {"weights": f"fake {name}", "input_size": 8, "dim": 192}


def splits_file(d: Path, target: str, sizes: dict[str, int]) -> tuple[Path, dict]:
    sources = {s: Source(np.arange(n) % 4) for s, n in sizes.items()}
    p = d / f"{target}_splits.tsv"
    p.write_text("target\tsplit\tsource\tindex\tlabel\n" + "".join(
        f"{target}\t{s}\t{s}\t{i}\t{i % 4}\n" for s, n in sizes.items() for i in range(n)))
    return p, sources


def test_wrapper_trains_the_new_rates_and_restores_c6() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        before = ex.TARGETS, ft.LRS

        def go(target: str, model: str, *lrs: str, out: str = "runs", pin: bool = False) -> None:
            p, sources = splits_file(d, target, {"train": 130, "val": 24, "test": 32})
            fx.main(["--root", str(d), "--splits", str(p), "--out", str(d / out), "--target",
                     target, "--model", model, "--lrs", *lrs, "--seeds", "42", "--workers", "0",
                     *([] if pin else ["--no-pin"])], model_fn=tiny,
                    sources_fn=lambda t, r: sources)

        go("pets", "resnet34", "3e-05", "1e-05", "0.003", "0.01")
        go("dtd", "convnext_base.fb_in1k", "3e-06", "1e-06", "0.0003", "0.001", "0.003")
        recs = cs.load_records(d / "runs", ("pets", "dtd"))
        assert {(k[0], k[2]) for k in recs} == {
            ("pets", 3e-5), ("pets", 1e-5), ("pets", 3e-3), ("pets", 1e-2), ("dtd", 3e-6),
            ("dtd", 1e-6), ("dtd", 3e-4), ("dtd", 1e-3), ("dtd", 3e-3)}, sorted(recs)
        assert all(r["script_md5"] == SCRIPT and r["steps"] == 20 for r in recs.values())
        assert "not in the standard grid" in aborts(go, "pets", "resnet34", "3e-06")
        assert "not in the hetero grid" in aborts(go, "pets", "convnext_base.fb_in1k", "0.003")
        assert (ex.TARGETS, ft.LRS) == before, "the C6 constants must be restored"
        ft.main(["--root", str(d), "--splits", str(d / "pets_splits.tsv"), "--out",
                 str(d / "c6"), "--models", "resnet34", "--targets", "pets", "--lrs", "1e-4",
                 "--seeds", "42", "--workers", "0", "--no-pin"], model_fn=tiny,
                sources_fn=lambda t, r: splits_file(d, "pets", {"train": 130, "val": 24,
                                                               "test": 32})[1])
        go("pets", "resnet34", "0.0001", out="again")
        a, b = (cs.read_record(d / o / "pets" / "resnet34" / "lr0.0001_seed42.json")
                for o in ("c6", "again"))
        assert a["train_loss"] == b["train_loss"] and a["preds_md5"] == b["preds_md5"], \
            "same rate and seed must give the C6 run"
        fx.check_code, keep = lambda: None, fx.check_code
        try:
            assert "expected" in aborts(go, "pets", "resnet34", "3e-05", pin=True)
        finally:
            fx.check_code = keep


def verdict(out: Path, *args: str) -> str:
    code = 0
    try:
        gates.main([*args, "--out", str(out), "--no-pin"])
    except SystemExit as e:
        code = e.code
    rep = out.read_text()
    assert code == (1 if "GATE FAIL" in rep else 0), "a failed gate must stop a && chain"
    return rep


def test_rerun_gate() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        gold = gold_table(d, {})
        table = cs.read_gold(gold, False)
        want = [(t, m, table[(t, m)]["lr"]) for t in cs.RERUN_TARGETS for m in cs.PILOT_MODELS]

        def gate(name: str, shift: dict) -> str:
            for i, (t, m, lr) in enumerate(want):
                record(d / "c6", t, m, lr, 42, 60.0, 50.0, script_md5=None if i == 0 else SCRIPT)
                dv, dt = shift.get(i, shift["all"])
                record(d / name, t, m, lr, 42, 60.0 + dv, 50.0 + dt)
            return verdict(d / f"{name}.md", "rerun", "--c6-runs", str(d / "c6"), "--gold",
                           str(gold), "--runs", str(d / name))

        rep = gate("same", {"all": (1.0, 0.5)})
        assert "GATE PASS: rerun" in rep and "Mean test difference +0.5000" in rep, rep
        assert "GATE PASS" in gate("noise", {"all": (0.0, 0.0), 0: (-5.0, -3.0), 1: (5.0, 4.0)})
        rep = gate("low", {"all": (0.0, -0.5), 3: (0.0, -1.0)})
        assert "GATE FAIL: rerun" in rep and "Mean test difference -0.5625" in rep, rep
        assert "GATE FAIL" in gate("val", {"all": (1.5, 0.0)})
        next((d / "same" / "pets").rglob("*.json")).unlink()
        assert "7 rerun records" in aborts(gates.main, [
            "rerun", "--c6-runs", str(d / "c6"), "--gold", str(gold), "--runs", str(d / "same"),
            "--out", str(d / "x.md"), "--no-pin"])
        gold2 = gold_table(d, {}, seed42=51.0)
        assert "differs from the gold table" in aborts(gates.main, [
            "rerun", "--c6-runs", str(d / "c6"), "--gold", str(gold2), "--runs", str(d / "low"),
            "--out", str(d / "y.md"), "--no-pin"])


def test_pilot_gate_prints_no_accuracy() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        p, _ = splits_file(d, "dtd", {"train": 130, "val": 200, "test": 400})

        def gate(name: str, **over) -> str:
            runs = [(m, lr) for m in cs.PILOT_MODELS for lr in fx.GRIDS["new"][ex.zoo(m)]]
            for i, (m, lr) in enumerate(runs):
                record(d / name, "dtd", m, lr, 42, 73.5, 61.25, **(over if i == 5 else {}))
            return check(name)

        def check(name: str) -> str:
            out = d / f"{name}{len(list(d.glob('*.md')))}.md"
            return verdict(out, "pilot", "--target", "dtd", "--splits", str(p), "--runs",
                           str(d / name))

        rep = gate("good")
        assert "GATE PASS: pilot dtd" in rep and "Finished runs: 16 of 16" in rep, rep
        assert "73.5" not in rep and "61.25" not in rep, rep
        for over, text in (({"nonfinite_losses": 2}, "2 non-finite losses"),
                           ({"train_loss": [math.nan] * 10}, "non-finite losses"),
                           ({"steps": 19}, "19 steps, expected 20")):
            rep = gate(f"bad{len(text)}", **over)
            assert "GATE FAIL" in rep and text in rep and "Problems: 1" in rep, rep
        next((d / "good" / "dtd").rglob("*.json")).unlink()
        rep = check("good")
        assert "GATE FAIL" in rep and "no finished run" in rep, rep
        p.write_text(p.read_text().replace("dtd\ttest\ttest\t0\t0", "dtd\ttest\ttest\t0\t1"))
        assert "labels differ from the splits file" in check("good")


def main() -> None:
    tests = [test_rate_lists_are_those_of_the_design, test_next_rate_follows_the_edge_rule,
             test_both_added_rates_come_in_the_order_of_the_design,
             test_equal_counts_tie_despite_float_noise,
             test_plan_reads_gold_and_records, test_bad_records_stop,
             test_wrapper_trains_the_new_rates_and_restores_c6, test_rerun_gate,
             test_pilot_gate_prints_no_accuracy]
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
