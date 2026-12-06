from __future__ import annotations

import contextlib
import csv
import io
import json
import statistics as st
import sys
import tempfile
from pathlib import Path

from analysis import paperB_a1a2_reference as a1

TARGETS = ("algebra2005", "algebra2006", "assist2009", "assist2017", "bridge2006", "ednet",
           "junyi")
SRC = [f"src:{t}" for t in TARGETS]
IDX = {c: i for i, c in enumerate(SRC)}
FT_SEEDS = (42, 1, 2, 3, 4, 5)
EXEC_COLS = ["track", "target_dataset", "budget", "metric", "candidate", "finetune_seed", "value",
             "valid_for_primary_analysis", "run_id", "log_file"]
EST_COLS = ["track", "budget", "view", "estimator", "target", "seed", "choice", "regret",
            "equivalent", "rho", "top1"]


@contextlib.contextmanager
def patched():
    saved = (a1.BOOTS, a1.pb.wm.BOOTS, a1.pb.load_nlp)
    a1.BOOTS, a1.pb.wm.BOOTS, a1.pb.load_nlp = 200, 300, fake_nlp
    try:
        yield
    finally:
        a1.BOOTS, a1.pb.wm.BOOTS, a1.pb.load_nlp = saved


def frozen_auc(t: str, c: str, s: int) -> float:
    if s == 2 and c == f"src:{t}":
        return 100.0
    if s == 1 and t == "assist2017":
        return -float(IDX[c])
    return float(IDX[c])


def write_tsv(p: Path, cols: list[str], rows: list[dict]) -> None:
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_inputs(root: Path, bad_rho: bool = False, drop_seed: bool = False) -> dict:
    ex = root / "executions.tsv"
    write_tsv(ex, EXEC_COLS, [
        {"track": "B", "target_dataset": t, "budget": "n3000", "metric": "test_auc",
         "candidate": c, "finetune_seed": s,
         "value": repr(0.6 if c == "scratch" else 0.70 + 0.002 * IDX[c] + 0.0001 * k),
         "valid_for_primary_analysis": "yes", "run_id": f"{t}{c}{s}", "log_file": "x.log"}
        for t in TARGETS for c in [*SRC, "scratch"] for k, s in enumerate(FT_SEEDS)])
    cells, _ = a1.ee.load_gold(str(ex))
    gold, _ = a1.pb.kt_gold(cells, list(TARGETS))
    views = {t: a1.ee.annotate({c: cells[("B", t, "n3000")][c] for c in SRC}, 0.001, a1.BOOTS)
             for t in TARGETS}
    rows = []
    for est, pick, rho in (("hscore_kt_causal", "src:junyi", 1.0), ("logme_kt_causal",
                                                                     "src:ednet", 0.5),
                           ("fewshot_ft_fit200_e5", "src:junyi", 0.3),
                           ("fewshot_ft_fit50_e5", "src:junyi", 0.2)):
        for t in TARGETS:
            for s in a1.SEEDS:
                rows.append({"track": "B", "budget": "n3000", "view": "pretrained",
                             "estimator": est, "target": t, "seed": s, "choice": pick,
                             "regret": repr(gold[t]["src:junyi"] - gold[t][pick]),
                             "equivalent": str(bool(views[t][pick]["equivalent"])),
                             "rho": repr(rho), "top1": str(pick == "src:junyi")})
    ec = root / "estimators_cells.tsv"
    write_tsv(ec, EST_COLS, rows)
    frozen = []
    for t in TARGETS:
        p = root / f"frozen_gold_kt_{t}.jsonl"
        recs = [{"target": t, "candidate": f"edubert_{c.removeprefix('src:')}_x.pt", "seed": s,
                 "readout": ro, "lam": lam, "frozen_test_auc": frozen_auc(t, c, s),
                 "details": {"hscore_on_train_features": 0.0}}
                for c in SRC for s in a1.SEEDS for ro, lam in a1.fg.READOUTS
                if not (drop_seed and t == "ednet" and c == "src:ednet" and s == 2)]
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
        frozen.append(str(p))
    fc_rows = []
    for t in TARGETS:
        cell = cells[("B", t, "n3000")]
        full = a1.ee.annotate(cell, 0.001, a1.BOOTS)
        fz = {c: st.mean(frozen_auc(t, c, s) for s in a1.SEEDS) for c in SRC}
        j = a1.ee.judge(fz, views[t], full, 0.001)
        fc_rows.append({"target": t, "readout": "frozen_linear", "lam": "0.0001",
                        "frozen_best": j["choice"], "oracle_regret": repr(j["regret"]),
                        "oracle_tied": str(bool(j["equivalent"])),
                        "oracle_rho": repr(j["rho"] + (0.01 if bad_rho else 0.0)),
                        "oracle_top1": str(bool(j["top1"])),
                        **{f"{e}_rho_{g}": "0.5" for e in ("hscore", "logme")
                           for g in ("frozen", "tuned")}})
    fcp = root / "frozen_gold_cells.tsv"
    write_tsv(fcp, list(fc_rows[0]), fc_rows)
    scores = root / "scores.jsonl"
    scores.write_text("{}\n")
    return {"executions": str(ex), "estimators": str(ec), "frozen_cells": str(fcp),
            "frozen": frozen, "scores": str(scores)}


def fake_nlp(_a, _pinned) -> dict:
    tasks = ("t0", "t1", "t2", "t3", "t4")
    settings = [(t, p) for t in tasks for p in ("cls", "mean")]
    est = {}
    for e in ("hscore", "logme"):
        est[e] = [{"group": s[0], "setting": s, "seed": seed, "rho": 0.5,
                   "top1": 1 if (e == "logme" or seed == 42) else 0, "tied": 1,
                   "regret": 2.0, "regret_tie0": 0.0}
                  for s in settings for seed in (42, 1, 2)]
    oracle = {s: {"group": s[0], "rho": 0.6, "top1": int(s[0] in ("t0", "t1")), "tied": 1,
                  "regret": 1.5, "regret_tie0": 0.0, "pick": "m"} for s in settings}
    return {"settings": settings, "est": est, "oracle": oracle,
            "rand": {s: 3.0 for s in settings}}


def args(inp: dict, out: Path, pin: bool = False) -> list[str]:
    a = ["--executions", inp["executions"], "--estimators-cells", inp["estimators"],
         "--frozen-cells", inp["frozen_cells"], "--scores", inp["scores"], "--gold",
         inp["scores"], "--frozen", *inp["frozen"], "--out", str(out)]
    return a if pin else [*a, "--no-pin"]


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_favors_and_fmt() -> None:
    assert a1.favors(0.1, 1) == "estimator" and a1.favors(0.1, -1) == "reference"
    assert a1.favors(0.0, -1) == "neither"
    assert a1.fmt("top1", "KT", 3 / 21, 21, True) == "+3"
    assert a1.fmt("top1", "NLP", 1 / 3, 10) == "3.33"
    assert a1.fmt("regret", "NLP", 1.855, 10) == "1.86" and a1.fmt("rho", "KT", 0.5, 21) == \
        "+0.5000"


def test_main_smoke() -> None:
    with patched(), tempfile.TemporaryDirectory() as d:
        root = Path(d)
        inp = write_inputs(root)
        out = root / "a1a2"
        with contextlib.redirect_stdout(io.StringIO()):
            a1.main(args(inp, out))
        text = (root / "a1a2_report.md").read_text()
        assert "UNPINNED TEST RUN" in text and chr(0x2014) not in text
        assert "| assist2017 | junyi, algebra2005, assist2017 | 0.0000 0.0120 0.0060 | " \
               "0.0060 | assist2017 |" in text
        assert "| frozen reference, per seed | 21 | " in text and "| 14/21 | " in text
        assert "| frozen reference, seed mean (12.10) | 7 | " in text
        assert "| KT | hscore | regret | 0.0000 | 0.0026 | -0.0026 [" in text
        assert "| KT | logme | top1 | 0/21 | 14/21 | -14 [" in text
        assert "| NLP | logme | top1 | 10.00/10 | 4.00/10 | +6.00 [" in text
        assert "| NLP | hscore | top1 | 3.33/10 | 4.00/10 | -0.67 [" in text
        assert "- KT, hscore: favors the estimator on rho (" in text
        assert "- KT, logme: favors the estimator on regret (" in text
        assert "- NLP, hscore: no metric favors the estimator" in text
        assert "- NLP, logme: favors the estimator on top1 (" in text
        assert "| assist2017 | 1 | 0.012000 | -0.012000 | -0.010000 |" in text
        rk = (root / "a1a2_rankings.tsv").read_text().splitlines()
        assert len(rk) == 1 + 21 + 7
        assert "exists" in aborts(a1.main, args(inp, out))


def test_reference_checks_abort() -> None:
    with patched(), tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d), bad_rho=True)
        assert "does not reproduce 12.10" in aborts(a1.main, args(inp, Path(d) / "o"))
    with patched(), tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d), drop_seed=True)
        assert "ednet lacks the primary readout" in aborts(a1.main, args(inp, Path(d) / "o"))


def test_paired_abort() -> None:
    est = [{"group": "a", "unit": 1, "rho": 0, "top1": 0, "tied": 0, "regret": 0}]
    ref = [{"group": "a", "unit": 2, "rho": 0, "top1": 0, "tied": 0, "regret": 0}]
    assert "pair one to one" in aborts(a1.paired, est, ref, "unit")
    d = a1.paired(est, [{**ref[0], "unit": 1, "regret": 0.5}], "unit")
    assert d == [{"group": "a", "d_rho": 0, "d_top1": 0, "d_tied": 0, "d_regret": -0.5}]


def test_main_aborts_on_unpinned_inputs() -> None:
    with patched(), tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d))
        assert "md5" in aborts(a1.main, args(inp, Path(d) / "o", pin=True))


TESTS = [test_favors_and_fmt, test_main_smoke, test_reference_checks_abort, test_paired_abort,
         test_main_aborts_on_unpinned_inputs]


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
