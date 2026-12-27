from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from analysis import paperB_vision_resample as vr
from scripts import c5_vision as c5
from scripts import c6_extract as ex
from scripts import c6x_finetune as fx
from tests.test_c6x_campaign import Y, aborts, record

NEW = "dtd"
N = {"train": 80, "val": 200, "test": 400}
DRAWS = 12


def write(p: Path, rows: list[dict]) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return p


def features(rng: np.random.Generator, spread: float) -> dict:
    z = {}
    for s, n in N.items():
        y = np.arange(n) % 4
        z |= {f"{s}_labels": y, f"{s}_features": np.eye(4)[y].repeat(2, axis=1).astype(np.float32)
              + rng.normal(0, spread, (n, 8)).astype(np.float32)}
    return z


def old_target(d: Path, z: str, t: str, rng: np.random.Generator) -> None:
    rows, log = [], d / f"feat_{z}" / "extract_log.jsonl"
    for i, m in enumerate(cv.ZOOS[z]):
        f = d / f"feat_{z}" / t / f"{m}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        x = features(rng, 0.6 + 0.08 * i)
        np.savez(f, **x)
        fit = c5.fit_readout(x, 0.1)
        rows.append({"target": t, "model": m, "zoo": z, "features_md5": ex.md5(f), "ref_C": 0.1,
                     "ref_val_acc_pts": fit["val"], "ref_test_acc_pts": fit["test"],
                     f"{cv.REF_PREFIX}0.1": fit["val"], "ref_converged": True, "n_val": N["val"],
                     "n_test": N["test"], "hscore": rng.normal(), "logme": rng.normal(),
                     "logme_converged": True})
        with log.open("a") as fh:
            fh.write(json.dumps({"target": t, "model": m, "md5": ex.md5(f)}) + "\n")
    write(d / "c6_frozen" / f"c6_frozen_{z}_{t}.tsv", rows)


def new_target(d: Path, z: str, rng: np.random.Generator) -> None:
    rows, log = [], []
    for m in cv.ZOOS[z]:
        arrays = {}
        for s in ("val", "test"):
            y = Y[s]
            arrays |= {f"{s}_labels": y, f"{s}_preds": np.where(rng.random(len(y)) < 0.6, y, 9)}
        f = d / "frozen" / "readouts" / NEW / f"{m}.npz"
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **arrays)
        log.append({"target": NEW, "model": m, "md5": ex.md5(f)})
        row = {"target": NEW, "model": m, "zoo": z,
               "ref_test_acc_pts": 100 * float((arrays["test_preds"] == Y["test"]).mean())}
        for e in ("hscore", "logme", "hscore_trainval", "logme_trainval"):
            bad = (z, m, e) == ("standard", "resnet50", "hscore")
            row |= {e: "" if bad else rng.normal(), f"{e}_status": "rank" if bad else "ok"}
        rows.append(row)
    write(d / "frozen" / f"c6x_frozen_{z}_{NEW}.tsv", rows)
    (d / "frozen" / "readouts" / NEW / f"readout_log_{z}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in log))


def build(d: Path) -> Path:
    rng = np.random.default_rng(5)
    gold = []
    for z, ms in cv.ZOOS.items():
        for t in (*sn.OLD_TARGETS, NEW):
            if t == NEW:
                new_target(d, z, rng)
            else:
                old_target(d, z, t, rng)
            for i, m in enumerate(ms):
                grid = fx.GRIDS[fx.family(t)][z]
                lr = grid[1] if i else fx.BELOW[fx.family(t)][z][0]
                kept = t != NEW and lr in grid
                acc = []
                for s in cv.SEEDS:
                    p = record(d / ("c6_runs" if kept else "runs"), t, m, lr, s, 60.0,
                               float(rng.integers(160, 360)) / 4)
                    acc.append(json.loads(p.read_text())["test_acc_pts"])
                gold.append({"zoo": z, "target": t, "model": m, "lr": repr(lr),
                             "gold_mean": repr(math.fsum(acc) / 3),
                             **{f"gold_seed{s}": repr(a) for s, a in zip(cv.SEEDS, acc, strict=True)}})
        vr.main(["refit", "--features", str(d / f"feat_{z}"), "--frozen", str(d / "c6_frozen"),
                 "--zoo", z, "--out", str(d / "refits"), "--no-pin"])
    return write(d / "gold.tsv", gold)


def resample(d: Path, gold: Path, out: str) -> dict:
    vr.main(["resample", "--final-gold", str(gold), "--c6-frozen", str(d / "c6_frozen"), "--frozen",
             str(d / "frozen"), "--refits", str(d / "refits"), "--c6-runs", str(d / "c6_runs"),
             "--runs", str(d / "runs"), "--new-targets", NEW, "--draws", str(DRAWS), "--out",
             str(d / out), "--no-pin"])
    with (d / f"{out}.tsv").open() as fh:
        return {(r["zoo"], r["target"], r["estimator"]): r for r in csv.DictReader(fh, delimiter="\t")}


def by_hand(d: Path, gold: Path) -> dict:
    rng = np.random.default_rng(0)
    rows = list(csv.DictReader(gold.read_text().splitlines(), delimiter="\t"))
    out, per = {}, {}
    for t in (*sn.OLD_TARGETS, NEW):
        draws = [rng.integers(0, 400, 400) for _ in range(DRAWS)]
        for z in cv.ZOOS:
            folder = d / ("frozen" if t == NEW else "refits") / "readouts" / t
            table = d / (f"frozen/c6x_frozen_{z}_{t}.tsv" if t == NEW else
                         f"c6_frozen/c6_frozen_{z}_{t}.tsv")
            score = {r["model"]: r for r in csv.DictReader(table.read_text().splitlines(),
                                                           delimiter="\t")}
            mine = [r for r in rows if (r["zoo"], r["target"]) == (z, t)]
            ref = [np.load(folder / f"{r['model']}.npz")["test_preds"] == Y["test"] for r in mine]
            tuned = []
            for r in mine:
                lr = f"lr{float(r['lr']):g}"
                sub = next(p / t / r["model"] for p in (d / "c6_runs", d / "runs")
                           if (p / t / r["model"] / f"{lr}_seed42.npz").exists())
                tuned.append([np.load(sub / f"{lr}_seed{s}.npz")["test_preds"] == Y["test"]
                              for s in cv.SEEDS])
            for e in vr.ESTS:
                if (z, t, e) == ("standard", NEW, "hscore"):
                    continue
                x = [float(score[r["model"]][e]) for r in mine]

                def gap(ix, x=x, ref=ref, tuned=tuned) -> float:
                    a = [c[ix].sum() for c in ref]
                    b = [sum(int(c[ix].sum()) for c in three) for three in tuned]
                    return float(spearmanr(x, a)[0] - spearmanr(x, b)[0])

                real, g = gap(np.arange(400)), [gap(ix) for ix in draws]
                out[(z, t, e)] = (real, *np.quantile(g, (0.025, 0.975)))
                per.setdefault((z, e), []).append((real, g))
    for (z, e), v in per.items():
        mean = np.mean([g for _, g in v], axis=0)
        out[(z, f"mean over {len(v)} targets", e)] = (np.mean([r for r, _ in v]),
                                                      *np.quantile(mean, (0.025, 0.975)))
    return out


def test_whole_step_equals_a_plain_loop() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        gold = build(d)
        got, want = resample(d, gold, "a"), by_hand(d, gold)
        lost = got.pop(("standard", NEW, "hscore"))
        assert lost["undefined"] == "1" and lost["gap"] == "nan"
        assert set(got) == set(want) and len(want) == 23
        assert ("standard", "mean over 4 targets", "hscore") in got
        for k, w in want.items():
            g = [float(got[k][c]) for c in ("gap", "lo", "hi")]
            assert np.allclose(g, w, rtol=0, atol=1e-12), (k, g, w)
        assert any(w[2] - w[1] > 0.05 for w in want.values()), "the example must have some noise"
        text = (d / "a.md").read_text()
        assert "score not defined" in text
        read = [p for p in d.rglob("*") if p.name.startswith(("c6x_frozen_", "readout_log_", "refit_"))]
        assert len(read) == 6 and all(f"{p.name} {vr.ex.md5(p)}" in text for p in (gold, *read)), read
        assert "exists" in aborts(resample, d, gold, "a")

        text = gold.read_text()
        first = text.splitlines()[1].split("\t")
        gold.write_text(text.replace("\t".join(first), "\t".join([*first[:-1], "12.5"])))
        assert "differs from the gold table" in aborts(resample, d, gold, "b")
        gold.write_text("\n".join(x for x in text.splitlines() if f"\t{NEW}\t" not in x) + "\n")
        assert "does not cover" in aborts(resample, d, gold, "b")
        gold.write_text(text)
        p = d / "refits" / "readouts" / "pets" / f"{cv.ZOOS['standard'][0]}.npz"
        p.write_bytes(p.read_bytes() + b"x")
        assert "differs from its log" in aborts(resample, d, gold, "b")


def test_refit_accepts_two_images_and_not_three() -> None:
    z = features(np.random.default_rng(1), 0.9)
    fit = c5.fit_readout(z, 0.1)
    row = {"ref_C": "0.1", "ref_val_acc_pts": repr(fit["val"]), "ref_test_acc_pts": repr(fit["test"])}
    arrays, diff = vr.refit_one(z, row, "t m")
    assert diff == {"val": 0, "test": 0}
    assert 100 * float((arrays["test_preds"] == z["test_labels"]).mean()) == fit["test"]
    again = (z["test_features"].astype(np.float64) @ arrays["W"].T + arrays["b"]).argmax(1)
    assert again.tolist() == arrays["test_preds"].tolist()
    two = {**row, "ref_test_acc_pts": repr(fit["test"] + 100 * 2 / 400)}
    assert vr.refit_one(z, two, "t m")[1] == {"val": 0, "test": -2}
    three = {**row, "ref_val_acc_pts": repr(fit["val"] - 100 * 3 / 200)}
    assert "more than 2" in aborts(vr.refit_one, z, three, "t m")


def test_refit_inputs_are_checked() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        old_target(d, "standard", "pets", np.random.default_rng(2))
        args = ["refit", "--features", str(d / "feat_standard"), "--frozen", str(d / "c6_frozen"),
                "--zoo", "standard", "--targets", "pets", "--out", str(d / "r")]
        assert "c6_frozen_standard_pets.tsv md5" in aborts(vr.main, args)
        f = d / "feat_standard" / "pets" / f"{cv.ZOOS['standard'][3]}.npz"
        good = f.read_bytes()
        f.write_bytes(good + b"x")
        assert "is not the feature file" in aborts(vr.main, [*args, "--no-pin"])
        f.write_bytes(good)
        vr.main([*args[:-1], str(d / "r2"), "--no-pin"])
        log = [json.loads(x) for x in (d / "r2" / "refit_standard.jsonl").read_text().splitlines()]
        assert len(log) == 11 and all(r["val_diff"] == r["test_diff"] == 0 for r in log)
        assert "exists" in aborts(vr.main, [*args[:-1], str(d / "r2"), "--no-pin"])


def test_the_number_of_draws_is_pinned() -> None:
    out = aborts(vr.main, ["resample", "--final-gold", "g", "--c6-frozen", "f", "--frozen", "f",
                           "--refits", "r", "--c6-runs", "r", "--runs", "r", "--new-targets", NEW,
                           "--draws", "10", "--out", "o"])
    assert "asks for 1000 draws" in out, out


def main() -> None:
    tests = [test_whole_step_equals_a_plain_loop, test_refit_accepts_two_images_and_not_three,
             test_refit_inputs_are_checked, test_the_number_of_draws_is_pinned]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (Exception, SystemExit) as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
