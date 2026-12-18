from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperB_c6_vision as c6

N = 100
C_GRID = ("0.001", "0.01", "0.1", "1", "10")


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def acc(k: int) -> float:
    return 100.0 * float((np.array([0] * k + [1] * (N - k)) == np.zeros(N)).mean())


def write_run(root: Path, t: str, m: str, z: str, lr: float, s: int, val: int, test: int,
              md5_field: str | None = "gold") -> Path:
    d = root / t / m
    d.mkdir(parents=True, exist_ok=True)
    npz, js = d / f"lr{lr:g}_seed{s}.npz", d / f"lr{lr:g}_seed{s}.json"
    arr = {}
    for split, k in (("val", val), ("test", test)):
        arr[f"{split}_labels"] = np.zeros(N, dtype=np.int64)
        arr[f"{split}_preds"] = np.array([0] * k + [1] * (N - k), dtype=np.int64)
    np.savez(npz, **arr)
    rec = {"target": t, "model": m, "zoo": z, "lr": lr, "seed": s, "val_acc_pts": acc(val),
           "test_acc_pts": acc(test), "nonfinite_losses": 0, "n_val": N, "n_test": N,
           "preds_md5": c6.md5(npz)}
    if md5_field == "gold":
        rec["script_md5"] = c6.GOLD_SCRIPT_MD5
    elif md5_field is not None:
        rec["script_md5"] = md5_field
    js.write_text(json.dumps(rec))
    return js


def build(root: Path) -> tuple[Path, Path, Path]:
    runs, frozen = root / "runs", root / "frozen"
    frozen.mkdir(parents=True)
    for z, ms in c6.ZOOS.items():
        n = len(ms)
        for ti, t in enumerate(c6.TARGETS):
            rows = []
            for i, m in enumerate(ms):
                best_j = 0 if i % 3 == 0 else 1
                for j, lr in enumerate(c6.LRS[z]):
                    for k, s in enumerate(c6.SEEDS):
                        key = (t, m, lr, s)
                        write_run(runs, t, m, z, lr, s, 40 + 2 * i + 5 * (j == best_j) + k,
                                  30 + 3 * i + ti + k,
                                  None if key in c6.PRE_AMENDMENT else "gold")
                vals = dict(zip(C_GRID, ("50", "60", "55", "54", "53"), strict=True))
                rows.append({"target": t, "model": m, "zoo": z, "n_val": N, "n_test": N,
                             "hscore": (i * 5) % n + 0.5, "logme": 0.1 * i + 0.01 * ti,
                             "logme_converged": "True", "ref_C": "0.01", "ref_val_acc_pts": "60",
                             "ref_test_acc_pts": 50 + (i * 7) % n, "ref_converged": "True",
                             **{f"val_acc_pts_C{c}": v for c, v in vals.items()}})
            with (frozen / f"c6_frozen_{z}_{t}.tsv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
                w.writeheader()
                w.writerows(rows)
    pub = root / "published.tsv"
    pub.write_text("# source line\nmodel\ttarget\tacc_pts\tpaper\ttable\tpage\n"
                   "resnet34\tcifar100\t90\tX\tT1\t3\nresnet50\tcifar100\t80\tX\tT1\t3\n"
                   "resnet101\tcifar100\t70\tX\tT1\t3\n")
    return runs, frozen, pub


def test_gold_rate_tie_and_edge() -> None:
    runs = {}
    vals = {1e-4: (60.0, 60.0, 60.0), 3e-4: (61.0, 59.0, 60.0), 1e-3: (50.0, 50.0, 50.0)}
    for lr, vs in vals.items():
        for s, v in zip(c6.SEEDS, vs, strict=True):
            runs[("t", "m", lr, s)] = {"val": v, "test": {42: 70.0, 1: 71.0, 2: 75.0}[s] + lr}
    g = c6.gold_cell(runs, "t", "m", "standard")
    assert g["lr"] == 1e-4 and g["edge"], g
    assert close(g["mean"], (70.0 + 71.0 + 75.0) / 3 + 1e-4) and g[2] == 75.0 + 1e-4
    runs[("t", "m", 3e-4, 1)]["val"] = 59.5
    g = c6.gold_cell(runs, "t", "m", "standard")
    assert g["lr"] == 3e-4 and not g["edge"], g


def test_outcomes_hand_computed() -> None:
    cell = {"a": {"ref": 90.0, "hscore": 1.0, "logme": 3.0},
            "b": {"ref": 80.0, "hscore": 3.0, "logme": 2.0},
            "c": {"ref": 70.0, "hscore": 2.0, "logme": 1.0}}
    r = c6.outcomes(cell, {"a": 85.0, "b": 88.0, "c": 80.0}, "x")
    assert r["ref_pick"] == "a" and not r["ref_top1"] and close(r["ref_regret"], 3.0)
    assert close(r["rand_regret"], 11 / 3) and close(r["shift_norm"], 9 / 11)
    assert close(r["rho_ref"], 0.5)
    assert close(r["hscore_rho_frozen"], -0.5) and close(r["hscore_rho_tuned"], 0.5)
    assert close(r["hscore_gap"], -1.0) and r["hscore_top1"] and close(r["hscore_regret"], 0.0)
    assert close(r["hscore_est"], -3.0) and close(r["hscore_est_norm"], -9 / 11)
    assert close(r["logme_rho_frozen"], 1.0) and close(r["logme_gap"], 0.5)
    assert close(r["logme_est"], 0.0) and r["logme_pick"] == "a"


def test_selector_tie_and_constant_ranking_abort() -> None:
    assert "rank-1 tie" in aborts(c6.pick, {"a": 2.0, "b": 2.0, "c": 1.0}, "x")
    assert c6.pick({"a": 2.0, "b": 1.0, "c": 1.0}, "x") == "a"
    assert "Spearman undefined" in aborts(c6.rho, {"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 2.0}, "x")
    cell = {m: {"ref": 50.0 + i, "hscore": float(i), "logme": float(i)} for i, m in enumerate("ab")}
    assert "random regret is zero" in aborts(c6.outcomes, cell, {"a": 5.0, "b": 5.0}, "x")


def test_two_of_three_rule() -> None:
    b = {"mean": 2.0, 42: 2.0, 1: 2.0, 2: 2.0}
    h = c6.holds({"mean": 2.0, 42: 1.0, 1: 3.0, 2: 3.0}, b)
    assert not h["mean_ok"] and h["k"] == 2 and not h["holds"] and not h["opposite"]
    h = c6.holds({"mean": 3.0, 42: 3.0, 1: 3.0, 2: 1.0}, b)
    assert h["holds"] and h["k"] == 2
    h = c6.holds({"mean": 3.0, 42: 3.0, 1: 1.0, 2: 1.0}, b)
    assert not h["holds"] and not h["opposite"]
    h = c6.holds({"mean": 1.0, 42: 1.0, 1: 1.0, 2: 3.0}, b)
    assert h["opposite"] and not h["holds"]


def test_reading_words() -> None:
    def rows(ns: int, ng: int, no: int) -> list[dict]:
        sh = [{"kind": "shift", "holds": i < ns, "opposite": i < no} for i in range(4)]
        return sh + [{"kind": "gap hscore", "holds": i < ng, "opposite": False} for i in range(8)]

    assert c6.reading(rows(4, 6, 0))[0] == "Supported"
    assert c6.reading(rows(4, 5, 0))[0] == "Mixed"
    assert c6.reading(rows(0, 8, 4))[0] == "Contradicted"
    assert c6.reading(rows(3, 8, 1)) == ("Mixed", 3, 8, 1)
    assert "expected 4 and 8" in aborts(c6.reading, rows(4, 6, 0)[:-1])


def test_comparison_directions() -> None:
    res = {}
    for z in c6.ZOOS:
        for t in c6.TARGETS:
            shifted = t in c6.SHIFTED
            if z == "standard":
                rho_ref, gap = (0.5, 0.4) if shifted else (0.8, 0.1)
            else:
                rho_ref, gap = (0.3, 0.6) if not shifted else (0.2, 0.5)
            for g in c6.GOLDS:
                res[(z, t, g)] = {"rho_ref": rho_ref, "hscore_gap": gap, "logme_gap": gap}
    comp = c6.comparisons(res)
    assert c6.reading(comp["H1"]) == ("Supported", 4, 8, 0)
    assert c6.reading(comp["H2 standard"]) == ("Supported", 4, 8, 0)
    assert c6.reading(comp["H2 hetero"]) == ("Mixed", 4, 0, 0)
    for t in c6.TARGETS:
        for g in c6.GOLDS:
            res[("hetero", t, g)]["rho_ref"] = 0.9 if t in c6.SHIFTED else 0.1
    assert c6.reading(c6.comparisons(res)["H2 hetero"])[0] == "Contradicted"
    assert c6.comparisons(res)["H1"][0]["a"] == "hetero cifar100"


def test_input_checks() -> None:
    with tempfile.TemporaryDirectory() as d:
        runs, frozen, pub = build(Path(d))
        assert len(c6.load_runs(runs)) == 828
        p = runs / "cifar100" / "resnet34" / "lr0.0001_seed42.json"
        rec = json.loads(p.read_text())
        p.write_text(json.dumps({**rec, "test_acc_pts": rec["test_acc_pts"] + 1}))
        assert "differs from its predictions" in aborts(c6.load_runs, runs)
        p.write_text(json.dumps({**rec, "script_md5": "x"}))
        assert "expected" in aborts(c6.load_runs, runs)
        p.write_text(json.dumps(rec))
        q = runs / "cifar100" / "resnet152" / "lr0.0001_seed42.json"
        qr = json.loads(q.read_text())
        q.write_text(json.dumps({**qr, "script_md5": c6.GOLD_SCRIPT_MD5}))
        assert "kept pilot run" in aborts(c6.load_runs, runs)
        q.write_text(json.dumps(qr))
        (runs / "pets" / "resnet34" / "lr0.001_seed2.error.txt").write_text("x")
        assert "unfinished or failed" in aborts(c6.load_runs, runs)
        (runs / "pets" / "resnet34" / "lr0.001_seed2.error.txt").unlink()
        (runs / "pets" / "resnet34" / "lr0.001_seed2.json").unlink()
        assert "missing 1" in aborts(c6.load_runs, runs)
        f = frozen / "c6_frozen_standard_pets.tsv"
        text = f.read_text()
        f.write_text(text.replace("\t0.01\t60\t", "\t0.1\t60\t", 1))
        assert "not the validation argmax" in aborts(c6.load_frozen, frozen, False)
        f.write_text(text)
        assert "md5" in aborts(c6.load_frozen, frozen, True)
        pub.write_text(pub.read_text().replace("\tT1\t3\n", "\tT1\t \n", 1))
        assert "lacks paper, table or page" in aborts(c6.load_published, pub, False)


def test_main_smoke_and_published_tau() -> None:
    with tempfile.TemporaryDirectory() as d:
        runs, frozen, pub = build(Path(d))
        out = Path(d) / "out" / "c6"
        argv = ["--runs", str(runs), "--frozen", str(frozen), "--published", str(pub),
                "--out", str(out), "--no-pin"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            c6.main(argv)
        text = (out.parent / "c6_report.md").read_text()
        assert "| cifar100 | 3 | -1.0000 | X T1 p. 3 |" in text, text[-400:]
        assert "Run records: 828" in text and "none in the 9 kept pilot runs" in text
        assert "| standard | cifar100 | 0.0001 x4, 0.0003 x7, 0.001 x0 | 4 of 11 |" in text
        gold = list(csv.DictReader((out.parent / "c6_gold.tsv").read_text().splitlines(),
                                   delimiter="\t"))
        assert len(gold) == 92
        r = next(g for g in gold if g["target"] == "pets" and g["model"] == "resnet50")
        assert r["lr"] == "0.0003" and r["edge"] == "0"
        assert float(r["gold_mean"]) == (acc(34) + acc(35) + acc(36)) / 3
        rows = list(csv.DictReader((out.parent / "c6.tsv").read_text().splitlines(),
                                   delimiter="\t"))
        assert len(rows) == 2 * 4 * 4
        assert "H1:" in buf.getvalue() and "H2 hetero:" in buf.getvalue()
        assert "exists" in aborts(c6.main, argv)


TESTS = [test_gold_rate_tie_and_edge, test_outcomes_hand_computed,
         test_selector_tie_and_constant_ranking_abort, test_two_of_three_rule, test_reading_words,
         test_comparison_directions, test_input_checks, test_main_smoke_and_published_tau]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
