from __future__ import annotations

import contextlib
import csv
import io
import math
import sys
import tempfile
from pathlib import Path

from scipy.stats import weightedtau

from analysis import paperB_c6_vision as c6
from analysis import paperB_c7_estimators as c7

N = 100
C_GRID = ("0.001", "0.01", "0.1", "1", "10")
MULT = {"sfda": 1, "ped": 5, "transrate": 7, "gbc": 13, "lead": 17}


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def write_tsv(p: Path, rows: list[dict]) -> None:
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score(e: str, i: int, ti: int, n: int) -> float:
    return float((i * MULT[e]) % n) + 0.01 * ti + 0.001 * MULT[e]


def build(root: Path, error_row: bool = False) -> list[str]:
    frozen, scores, logs, repo = (root / x for x in ("frozen", "scores", "logs", "repo"))
    for d in (frozen, scores, logs, repo / "configs/c6", repo / "configs/c7"):
        d.mkdir(parents=True)
    gold_rows = []
    for z, ms in c6.ZOOS.items():
        n = len(ms)
        for ti, t in enumerate(c6.TARGETS):
            rows = []
            for i, m in enumerate(ms):
                vals = dict(zip(C_GRID, ("50", "60", "55", "54", "53"), strict=True))
                rows.append({"target": t, "model": m, "zoo": z, "n_val": N, "n_test": N,
                             "hscore": (i * 5) % n + 0.5, "logme": 0.1 * i + 0.01 * ti,
                             "logme_converged": "True", "ref_C": "0.01", "ref_val_acc_pts": "60",
                             "ref_test_acc_pts": 50 + (i * 7) % n, "ref_converged": "True",
                             **{f"val_acc_pts_C{c}": v for c, v in vals.items()}})
                mean = 60 + 0.5 * ((i * 5) % n) + ti + (0.7 if z == "hetero" and i % 2 else 0)
                gold_rows.append({"zoo": z, "target": t, "model": m, "lr": "0.0003", "edge": 0,
                                  "val_mean_rate1": 1, "val_mean_rate2": 2, "val_mean_rate3": 3,
                                  "gold_mean": repr(mean),
                                  **{f"gold_seed{s}": repr(mean + 0.3 * (((i + k) % 3) - 1))
                                     for k, s in enumerate(c6.SEEDS)}})
            write_tsv(frozen / f"c6_frozen_{z}_{t}.tsv", rows)
    write_tsv(root / "gold.tsv", gold_rows)
    fz = c6.load_frozen(frozen, False)
    gold = c7.load_gold(root / "gold.tsv", False)
    table = [{"zoo": z, "target": t, "gold": g,
              **c6.outcomes(fz[(z, t)], c7.gold_of(gold, z, t, g), "x")}
             for z in c6.ZOOS for t in c6.TARGETS for g in c6.GOLDS]
    write_tsv(root / "table.tsv", table)
    for (z, e), name in c7.SCORE_FILES.items():
        n, rows = len(c6.ZOOS[z]), []
        for ti, t in enumerate(c6.TARGETS):
            for i, m in enumerate(c6.ZOOS[z]):
                bad = error_row and (z, e, t, i) == ("standard", "gbc", "pets", 4)
                rows.append({"target": t, "model": m, "zoo": z, "estimator": e, "dim": 8,
                             "n_train": 50, "features_md5": f"f{z}{t}{m}",
                             "score": "nan" if bad else repr(score(e, i, ti, n)),
                             "status": "error" if bad else "ok", "seconds": 1.0 + i})
        write_tsv(scores / name, rows)
    for z, (name, _) in c7.LEAD_LOGS.items():
        n, lines = len(c6.ZOOS[z]), ["settings: zoo x"]
        for ti, t in enumerate(c6.TARGETS):
            for i, m in enumerate(c6.ZOOS[z]):
                if (z, t, i) == ("hetero", "pets", 2):
                    lines += ["x.py:1: ConvergenceWarning: Liblinear failed", "  warnings.warn("]
                lines.append(f"lead c_k {t}: min 0.1 median {0.5 + 0.01 * i + ti / 10:g} max 0.9")
                lines.append(f"{t} {m} lead: {score('lead', i, ti, n)!r} (ok, 1.0 s)")
        lines.append("wrote x")
        (logs / name).write_text("\n".join(lines) + "\n")
    (repo / c7.PUBLISHED_ACC).write_text(
        "# source\nmodel\ttarget\tacc_pts\tpaper\ttable\tpage\n"
        "resnet50\tcifar100\t84.5\tP\tT5\t1\nresnet101\tcifar100\t87.0\tP\tT5\t1\n"
        "resnet152\tcifar100\t87.6\tP\tT5\t1\ndensenet121\tcifar100\t84.8\tP\tT5\t1\n")
    (repo / c7.PUBLISHED_TAUW).write_text(
        "# source\nestimator\ttarget\ttau_w\tpaper\ttable\tpage\n"
        "lead\tcifar100\t0.835\tQ\tTable 1\t6\nsfda\tcifar100\t0.866\tR\tTable 1\t10\n")
    return ["--frozen", str(frozen), "--c6-table", str(root / "table.tsv"), "--gold",
            str(root / "gold.tsv"), "--scores", str(scores), "--lead-logs", str(logs),
            "--out", str(root / "out" / "c7"), "--repo", str(repo), "--no-pin"]


def test_judge_hand_computed() -> None:
    sc = {"a": 1.0, "b": 3.0, "c": 2.0}
    r = c7.judge(sc, {"a": 90.0, "b": 80.0, "c": 70.0}, {"a": 85.0, "b": 88.0, "c": 80.0}, "x")
    assert close(r["rho_frozen"], -0.5) and close(r["rho_tuned"], 0.5) and close(r["gap"], -1.0)
    assert r["pick"] == "b" and r["top1"] and close(r["regret"], 0.0) and r["n"] == 3
    want = weightedtau([1.0, 3.0, 2.0], [85.0, 88.0, 80.0])[0]
    assert r["tau_w"] == float(want), (r["tau_w"], want)
    r = c7.judge({"a": 1.0, "c": 2.0, "d": 0.0}, {"a": 1.0, "c": 3.0, "d": 2.0},
                 {"a": 85.0, "b": 99.0, "c": 80.0, "d": 70.0}, "x")
    assert r["n"] == 3 and r["pick"] == "c" and not r["top1"] and close(r["regret"], 19.0)
    assert close(c7.tau_w({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 5.0, "b": 6.0, "c": 7.0}), 1.0)
    assert "undefined" in aborts(c7.tau_w, {"a": 1.0, "b": 1.0}, {"a": 1.0, "b": 2.0})


def test_reading_rule() -> None:
    cells = [(z, t) for z in c6.ZOOS for t in c6.TARGETS]

    def res(npos: int, seed_pos: int) -> dict:
        out = {}
        for k, (z, t) in enumerate(cells):
            out[(z, t, "mean", "e")] = {"gap": 0.1 if k < npos else (0.0 if k == npos else -0.1)}
            for s in c6.SEEDS:
                out[(z, t, s, "e")] = {"gap": 0.2 if k < seed_pos else -0.2}
        return out

    for npos, word in ((8, "the gap holds"), (6, "the gap holds"), (5, "mixed"), (3, "mixed"),
                       (2, "no gap"), (0, "no gap")):
        r = c7.reading(res(npos, 4), "e")
        assert r["word"] == word and r["n"] == npos and r["cells"] == 8, (npos, r)
        assert r["seeds"] == {s: 4 for s in c6.SEEDS}


def test_comparisons() -> None:
    res = {}
    for z in c6.ZOOS:
        for t in c6.TARGETS:
            big = (z == "hetero") or (t in c6.SHIFTED)
            for g in c6.GOLDS:
                res[(z, t, g, "e")] = {"gap": (0.5 if big else 0.1) + (0.3 if z == "hetero" else 0)}
    res[("hetero", "pets", 1, "e")] = {"gap": -1.0}
    cmp = c7.comparisons(res, "e")
    assert [len(cmp[h]) for h in ("H1", "H2 standard", "H2 hetero")] == [4, 4, 4]
    assert sum(r["holds"] for r in cmp["H1"]) == 4
    assert sum(r["holds"] for r in cmp["H2 standard"]) == 4
    assert sum(r["holds"] for r in cmp["H2 hetero"]) == 0
    assert all(not r["opposite"] for r in cmp["H2 hetero"])


def test_inputs_checked() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        build(root, error_row=True)
        scores, dropped, seconds = c7.load_scores(root / "scores", False)
        assert dropped[("standard", "gbc")] == ["pets densenet121 (error)"]
        assert len(scores[("standard", "gbc", "pets")]) == 10 and len(seconds[("standard", "gbc")]) == 43
        assert "md5" in aborts(c7.load_scores, root / "scores", True)
        p = root / "scores" / c7.SCORE_FILES[("hetero", "sfda")]
        good = p.read_text()
        p.write_text(good.replace("fheterocifar100", "fother", 1))
        assert "features md5 differs" in aborts(c7.load_scores, root / "scores", False)
        p.write_text("\n".join(good.splitlines()[:-1]) + "\n")
        assert "rows differ" in aborts(c7.load_scores, root / "scores", False)
        p.write_text(good)
        fz, gold = c6.load_frozen(root / "frozen", False), c7.load_gold(root / "gold.tsv", False)
        c7.reproduce_c6(fz, gold, root / "table.tsv", False)
        t = root / "table.tsv"
        lines = t.read_text().splitlines()
        lines[3] = lines[3].replace("\t0.", "\t1.", 1)
        t.write_text("\n".join(lines) + "\n")
        assert "not reproduced" in aborts(c7.reproduce_c6, fz, gold, t, False)


def test_lead_log_mapping() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        build(root)
        scores, _, _ = c7.load_scores(root / "scores", False)
        p = root / "logs" / c7.LEAD_LOGS["hetero"][0]
        out = c7.lead_log(p, "hetero", scores)
        m2, m3 = c6.ZOOS["hetero"][2], c6.ZOOS["hetero"][3]
        assert len(out) == 48 and out[("pets", m2)]["warnings"] == 1
        assert out[("pets", m3)]["warnings"] == 0 and sum(v["warnings"] for v in out.values()) == 1
        assert close(out[("pets", m2)]["ck"], 0.62)
        good = p.read_text()
        p.write_text(good.replace(" lead: 0.017", " lead: 0.018", 1))
        assert "differs from the score file" in aborts(c7.lead_log, p, "hetero", scores)
        p.write_text(good.replace("wrote x", "ConvergenceWarning\nwrote x"))
        assert "do not match" in aborts(c7.lead_log, p, "hetero", scores)
        p.write_text(good.replace("lead c_k cifar100: min 0.1 median 0.5 max 0.9\n", "", 1))
        assert "no c_k line" in aborts(c7.lead_log, p, "hetero", scores)


def test_main_smoke() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        argv = build(root, error_row=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            c7.main(argv)
        rep = (root / "out" / "c7_report.md").read_text()
        assert rep.startswith("# C7") and "PED main run is run B" in rep.splitlines()[2]
        assert "standard gbc 1 (pets densenet121 (error))" in rep
        assert "| cifar100 | lead | 4 of 4 |" in rep and "0.835 (Q, Table 1, p. 6)" in rep
        assert "| cifar100 | ped | 4 of 4 |" in rep and "| none |" in rep
        assert "ConvergenceWarnings (LinearSVC default iteration limit, as amendment 3 fixes it): " \
               "1, in hetero pets" in rep
        rows = list(csv.DictReader((root / "out" / "c7.tsv").read_text().splitlines(),
                                   delimiter="\t"))
        assert len(rows) == 2 * 4 * 4 * 7
        n = {r["n"] for r in rows if (r["zoo"], r["target"], r["estimator"]) ==
             ("standard", "pets", "gbc")}
        assert n == {"10"}, n
        out = buf.getvalue()
        assert all(f"{e}: " in out for e in c7.ALL) and "wrote" in out
        assert "exists" in aborts(c7.main, argv)


def test_c6_consistency_check_can_fail() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        build(root)
        fz, gold = c6.load_frozen(root / "frozen", False), c7.load_gold(root / "gold.tsv", False)
        res6 = c7.reproduce_c6(fz, gold, root / "table.tsv", False)
        scores, _, _ = c7.load_scores(root / "scores", False)
        c7.all_outcomes(fz, gold, scores, res6)
        key = ("standard", "cifar100", "mean")
        res6[key] = {**res6[key], "logme_regret": res6[key]["logme_regret"] + 1.0}
        assert "differs from the C6 value" in aborts(c7.all_outcomes, fz, gold, scores, res6)


TESTS = [test_judge_hand_computed, test_reading_rule, test_comparisons, test_inputs_checked,
         test_lead_log_mapping, test_main_smoke, test_c6_consistency_check_can_fail]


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
