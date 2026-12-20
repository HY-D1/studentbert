from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperB_c5_vision as av
from scripts.c6_extract import HETERO, md5
from scripts.c6_finetune import SEEDS

MODELS = HETERO[:4]
REF = {"cifar100": (80.0, 70.0, 60.0, 50.0), "eurosat": (90.0, 92.0, 94.0, 96.0)}
HS = {"cifar100": (4.0, 3.0, 1.0, 2.0), "eurosat": (1.0, 2.0, 4.0, 3.0)}
LM = {"cifar100": (0.4, 0.3, 0.2, 0.1), "eurosat": (0.1, 0.3, 0.2, 0.4)}


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def frozen() -> dict:
    return {("hetero", t): {m: {"ref": REF[t][i], "hscore": HS[t][i], "logme": LM[t][i]}
                            for i, m in enumerate(MODELS)} for t in av.TARGETS}


def acc(t: str, regime: str, i: int, s: int) -> float:
    base = {"block": (81.0, 72.0, 63.0, 54.0), "lpft": (60.0, 85.0, 70.0, 75.0)}[regime]
    return (base[i] if t == "cifar100" else 100 - base[i] / 10) + 0.1 * SEEDS.index(s)


def write_runs(root: Path, rates: dict, heads: dict, script: str = "s1") -> None:
    for g in av.RUN_REGIMES:
        for t in av.TARGETS:
            for i, m in enumerate(MODELS):
                for s in SEEDS:
                    d = root / g / t / m
                    d.mkdir(parents=True, exist_ok=True)
                    y = np.arange(1000) % 10
                    a = acc(t, g, i, s)
                    p = np.where(np.arange(1000) < round(a * 10), y, (y + 1) % 10)
                    np.savez(d / f"seed{s}.npz", val_preds=p, val_labels=y, test_preds=p,
                             test_labels=y)
                    rec = {"regime": g, "target": t, "model": m, "seed": s, "lr": rates[(t, m)],
                           "val_acc_pts": 100.0 * float((p == y).mean()), "n_val": 1000,
                           "n_test": 1000,
                           "test_acc_pts": 100.0 * float((p == y).mean()),
                           "preds_md5": md5(d / f"seed{s}.npz"), "script_md5": script,
                           "trainable_params": 5 if g == "block" else 9, "total_params": 9,
                           "frozen_checked": 3 if g == "block" else 0, "nonfinite_losses": 0,
                           "init_val_acc_pts": 50.2, "ref_val_acc_pts": 50.0,
                           "readout_md5": heads[(t, m)]}
                    (d / f"seed{s}.json").write_text(json.dumps(rec))


def setup(td: str) -> tuple[Path, dict, dict]:
    root = Path(td) / "runs"
    rates = {(t, m): 3e-05 for t in av.TARGETS for m in MODELS}
    heads = {(t, m): f"h{t}{m}" for t in av.TARGETS for m in MODELS}
    write_runs(root, rates, heads)
    return root, rates, heads


def full() -> dict:
    out = {}
    for t in av.TARGETS:
        for i, m in enumerate(MODELS):
            g = {s: (REF[t][i] + 5 * (i == 3)) + 0.01 * s for s in SEEDS}
            out[(t, m)] = {"mean": sum(g.values()) / 3, **g}
    return out


def test_load_c5_accepts_a_complete_set() -> None:
    with tempfile.TemporaryDirectory() as td:
        root, rates, heads = setup(td)
        runs = av.load_c5(root, rates, heads, "s1", MODELS)
        assert len(runs) == 2 * 2 * 4 * 3
        r = runs[("block", "cifar100", MODELS[0], 42)]
        assert r["test_acc_pts"] == 81.0


def test_load_c5_stops_on_bad_records() -> None:
    with tempfile.TemporaryDirectory() as td:
        root, rates, heads = setup(td)
        assert "script_md5" in aborts(av.load_c5, root, rates, heads, "other", MODELS)
        bad = dict(rates)
        bad[("eurosat", MODELS[1])] = 1e-05
        assert "the C6 gold chose" in aborts(av.load_c5, root, bad, heads, "s1", MODELS)
        hb = dict(heads)
        hb[("cifar100", MODELS[2])] = "x"
        assert "readout md5" in aborts(av.load_c5, root, rates, hb, "s1", MODELS)
        del hb[("cifar100", MODELS[2])]
        assert "readout md5" in aborts(av.load_c5, root, rates, hb, "s1", MODELS)
        f = root / "block" / "eurosat" / MODELS[0] / "seed1.json"
        r = json.loads(f.read_text())
        f.write_text(json.dumps({**r, "trainable_params": 9}))
        assert "last-block run trains" in aborts(av.load_c5, root, rates, heads, "s1", MODELS)
        f.write_text(json.dumps({**r, "test_acc_pts": r["test_acc_pts"] + 0.1}))
        assert "accuracy or count" in aborts(av.load_c5, root, rates, heads, "s1", MODELS)
        f.write_text(json.dumps({**r, "n_val": 999}))
        assert "accuracy or count" in aborts(av.load_c5, root, rates, heads, "s1", MODELS)
        f.write_text(json.dumps(r))
        f.with_suffix(".npz").unlink()
        f.unlink()
        assert "missing 1" in aborts(av.load_c5, root, rates, heads, "s1", MODELS)
        (root / "lpft" / "eurosat" / MODELS[0] / "seed1.error.txt").write_text("x")
        assert "unfinished or failed" in aborts(av.load_c5, root, rates, heads, "s1", MODELS)


def test_golds_and_probe_outcome() -> None:
    with tempfile.TemporaryDirectory() as td:
        root, rates, heads = setup(td)
        c5 = av.load_c5(root, rates, heads, "s1", MODELS)
        gold = av.golds(frozen(), full(), c5, MODELS)
        g = gold[("cifar100", "block")]
        assert all(abs(g[1][m] - acc("cifar100", "block", i, 1)) < 1e-9
                   for i, m in enumerate(MODELS))
        assert abs(g["mean"][MODELS[0]] - 81.1) < 1e-9
        assert gold[("eurosat", "probe")][2] == {m: REF["eurosat"][i]
                                                for i, m in enumerate(MODELS)}
        res = av.outcomes(frozen(), gold, MODELS)
        for t in av.TARGETS:
            p = res[(t, "probe", "mean")]
            assert p["rho_ref"] == 1.0 and p["ref_regret"] == 0.0
            assert p["hscore_gap"] == 0.0 and p["logme_gap"] == 0.0
        assert res[("cifar100", "block", "mean")]["rho_ref"] == 1.0
        assert res[("cifar100", "lpft", "mean")]["rho_ref"] < 1.0


def test_directions_rule_and_tolerance() -> None:
    res = {}
    for t in av.TARGETS:
        for r, rho, gap in (("probe", 1.0, 0.0), ("block", 0.8, 0.1), ("lpft", 0.5, 0.3),
                            ("full", 0.8 + 1e-15, 0.2)):
            for g in av.GOLDS:
                res[(t, r, g)] = {"rho_ref": rho - (0.3 if g == 1 and r == "block" else 0),
                                  "hscore_gap": gap, "logme_gap": -gap if r == "full" else gap}
    rows = {(d["pair"], d["kind"], d["target"]): d for d in av.directions(res)}
    assert rows[("B minus P", "shift", "cifar100")]["mean"] == "yes"
    assert rows[("B minus P", "shift", "cifar100")]["k"] == 3
    d = rows[("F minus B", "shift", "eurosat")]
    assert d["mean"] == "equal" and d["k"] == 0 and abs(d["seed_diffs"][1] - 0.3) < 1e-9
    assert rows[("F minus B", "gap hscore", "cifar100")]["mean"] == "yes"
    assert rows[("F minus B", "gap logme", "cifar100")]["mean"] == "opposite"
    assert rows[("F minus LP-FT", "shift", "cifar100")]["mean"] == ""
    assert len(rows) == 4 * 3 * 2


def test_check_recorded_and_report() -> None:
    with tempfile.TemporaryDirectory() as td:
        root, rates, heads = setup(td)
        c5 = av.load_c5(root, rates, heads, "s1", MODELS)
        gold = av.golds(frozen(), full(), c5, MODELS)
        res = av.outcomes(frozen(), gold, MODELS)
        assert "do not reproduce RESULTS.md 14.14" in aborts(av.check_recorded, res)
        fake = {k: dict(v) for k, v in res.items()}
        for (t, k), want in av.RECORDED.items():
            fake[(t, "full", "mean")][k] = float(want)
        assert len(av.check_recorded(fake)) == 6
        L = av.report(res, gold, av.directions(res), c5, ["# head"])
        text = "\n".join(L)
        assert text.count("| cifar100 | ") >= 4 + 4 and "predicted direction on" in text
        assert "LP-FT start accuracy within 0.20 points" in text
        assert chr(0x2014) not in text
        assert len(av.tsv_rows(res)) == 2 * 4 * 4


def test_pins() -> None:
    from scripts.c6_extract import REPO

    assert av.CODE["analysis/paperB_c6_vision.py"] == "78e40705383c134c0124ff3aef0dcf02"
    for rel, want in av.CODE.items():
        assert md5(REPO / rel) == want, rel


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
