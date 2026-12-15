from __future__ import annotations

import contextlib
import csv
import io
import json
import statistics as st
import sys
import tempfile
from pathlib import Path

from scipy.stats import spearmanr

from analysis import paperB_c3_layer_mean as c3

SRC = list(c3.SOURCES)
IDX = {c: i for i, c in enumerate(SRC)}
TIDX = {t: i for i, t in enumerate(c3.TARGETS)}
ALL_SEEDS = (42, 1, 2, 3, 4, 5)
MODELS = [f"m{i}" for i in range(7)]
MIDX = {m: i for i, m in enumerate(MODELS)}
NTIDX = {t: i for i, t in enumerate(c3.NLP_TASKS)}
EXEC_COLS = ["track", "target_dataset", "budget", "metric", "candidate", "finetune_seed", "value",
             "valid_for_primary_analysis", "run_id", "log_file"]


def ck_name(c: str) -> str:
    return "scratch" if c == "scratch" else f"edubert_{c.removeprefix('src:')}_pretrain_full_encoder.pt"


def gold_value(c: str, s: int) -> float:
    return round(0.70 + 0.002 * IDX[c] + 0.0001 * ALL_SEEDS.index(s), 4)


def kt_score(t: str, c: str, s: int, feature: str, est: str) -> float:
    i = IDX[c]
    if feature == "last":
        v = ((i * 5 + TIDX[t]) % 7) + 0.6 * ((i * 3 + s) % 7) / 7
    elif feature == "lmean":
        v = i + 0.5 * ((i * 2 + s) % 7) / 7
    else:
        v = -float(i) + 0.01 * ((i + TIDX[t]) % 3)
    return v + (0.25 if est == "hscore_shrunk" else 0.0)


def frozen_auc(t: str, c: str, s: int) -> float:
    return 0.6 + 0.01 * ((IDX[c] * 5 + TIDX[t]) % 7) + 0.0001 * s


def nlp_gold(task: str, m: str) -> tuple[float, float]:
    return 80.0 + MIDX[m] + NTIDX[task], 70.0 + ((MIDX[m] * 3 + NTIDX[task]) % 7)


def nlp_score(est: str, task: str, pool: str, s: int, m: str, feature: str) -> float:
    i = MIDX[m]
    if feature == "last":
        v = ((i * 3 + NTIDX[task]) % 7) + 0.6 * ((i * 4 + s + (pool == "mean")) % 7) / 7
    elif feature == "lmean":
        v = i + 0.3 * ((i + s) % 3)
    else:
        v = 0.5 * i - ((i * 2) % 7)
    return v + (0.5 if est == "hscore_shrunk" else 0.0)


def write_jsonl(p: Path, rows: list[dict]) -> str:
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def write_inputs(root: Path, tweak=None) -> dict:
    tweak = tweak or (lambda kind, row: row)
    ex = root / "executions.tsv"
    with ex.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EXEC_COLS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for t in c3.TARGETS:
            for c in [*SRC, "scratch"]:
                for s in ALL_SEEDS:
                    w.writerow({"track": "B", "target_dataset": t, "budget": "n3000",
                                "metric": "test_auc", "candidate": c, "finetune_seed": s,
                                "value": repr(gold_value(c, s) if c != "scratch" else 0.6),
                                "valid_for_primary_analysis": "yes", "run_id": f"{t}{c}{s}",
                                "log_file": "x.log"})
    cells = root / "frozen_gold_cells.tsv"
    cells.write_text("target\treadout\tlam\n")
    layers, c3kt, frozen = [], [], []
    for t in c3.TARGETS:
        lrows, crows, frows = [], [], []
        for s in c3.SEEDS:
            for c in [*SRC, "scratch"]:
                for lam in (1e-4, 1e-2):
                    frows.append({"target": t, "candidate": ck_name(c), "seed": s,
                                  "readout": "frozen_linear", "lam": lam,
                                  "frozen_test_auc": 0.5 if c == "scratch" or lam == 1e-2
                                  else frozen_auc(t, c, s)})
                if c == "scratch":
                    continue
                for est in ("hscore_kt_causal", "logme_kt_causal"):
                    lrows.append({"estimator": f"{est}_L6", "candidate": ck_name(c), "target": t,
                                  "seed": s, "score": kt_score(t, c, s, "last", est),
                                  "metadata": {"skill_table_randomized": False}})
                    if c == f"src:{t}":
                        lrows.append({"estimator": f"{est}_L6_skillrand", "candidate": ck_name(c),
                                      "target": t, "seed": s, "score": -50.0,
                                      "metadata": {"skill_table_randomized": True}})
                for f in c3.FEATURES:
                    for e in c3.ESTS:
                        v = kt_score(t, c, s, f, e)
                        row = {"estimator": f"{e}_kt_causal_{f}", "candidate": ck_name(c),
                               "target": t, "seed": s,
                               "score": v * (1 + 1e-6) if f == "last" else v}
                        row = tweak("kt", row)
                        if row is not None:
                            crows.append(row)
        layers.append(write_jsonl(root / f"tg1_layerdiag7_kt_{t}.jsonl", lrows))
        c3kt.append(write_jsonl(root / f"c3_kt_{t}.jsonl", crows))
        frozen.append(write_jsonl(root / f"frozen_gold_kt_{t}.jsonl",
                                  [r for r in (tweak("frozen", r) for r in frows) if r]))
    gold = root / "gold.tsv"
    with gold.open("w") as fh:
        fh.write("# synthetic\n")
        fh.write("dataset\tpooling\tmodel\tlogme\tfrozen_mean\tfrozen_sd\ttuned_mean\ttuned_sd\n")
        for task in c3.NLP_TASKS:
            for pool in c3.POOLINGS:
                for m in MODELS:
                    tu, fr = nlp_gold(task, m)
                    fh.write(f"{task}\t{pool}\t{m}\t0.1\t{fr}\t0.0\t{tu}\t0.0\n")
    rec, new = [], []
    for task in c3.NLP_TASKS:
        for pool in c3.POOLINGS:
            for s in c3.SEEDS:
                for m in MODELS:
                    for e in c3.ESTS:
                        base = {"estimator": e, "task": task, "pooling": pool, "seed": s,
                                "model": m, "score_direction": "higher_is_better"}
                        rec.append({**base, "score": nlp_score(e, task, pool, s, m, "last")})
                        for f in c3.FEATURES:
                            v = nlp_score(e, task, pool, s, m, f)
                            row = tweak("nlp", {**base, "feature": f,
                                                "score": v * (1 + 1e-6) if f == "last" else v})
                            if row is not None:
                                new.append(row)
    return {"executions": str(ex), "cells": str(cells), "frozen": frozen, "layers": layers,
            "c3kt": c3kt, "nlp": write_jsonl(root / "task4_scores.jsonl", rec),
            "gold": str(gold), "c3nlp": write_jsonl(root / "c3_nlp.jsonl", new)}


def args(inp: dict, out: Path) -> list[str]:
    return ["--executions", inp["executions"], "--frozen-cells", inp["cells"], "--frozen-kt",
            *inp["frozen"], "--layers", *inp["layers"], "--c3-kt", *inp["c3kt"],
            "--nlp-scores", inp["nlp"], "--gold", inp["gold"], "--c3-nlp", inp["c3nlp"],
            "--out", str(out), "--no-pin"]


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an ABORT")


def run(inp: dict, out: Path) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        c3.main(args(inp, out))
    rows = list(csv.DictReader(out.with_name(out.name + "_summary.tsv").open(), delimiter="\t"))
    return {(r["domain"], r["estimator"], r["feature"], r["quantity"]): r for r in rows}


def rho(x: list, y: list) -> float:
    return float(spearmanr(x, y)[0])


def kt_rho(t: str, s: int, f: str, e: str, against) -> float:
    return rho([kt_score(t, c, s, f, e) for c in SRC], [against(c) for c in SRC])


def kt_gold(t: str, c: str) -> float:
    return st.mean(gold_value(c, s) for s in ALL_SEEDS)


def test_verdict():
    gap = 0.28
    s = lambda v, lo, hi: {"value": v, "lo": lo, "hi": hi}  # noqa: E731
    assert c3.verdict(s(0.15, 0.01, 0.3), gap) == "closes much of the gap"
    assert c3.verdict(s(0.14, 0.01, 0.3), gap) == "closes much of the gap"
    assert c3.verdict(s(0.13, 0.01, 0.3), gap).startswith("improves, but closes less than half")
    assert c3.verdict(s(0.2, -0.01, 0.3), gap) == "no clear change (inconclusive)"
    assert c3.verdict(s(-0.2, -0.4, -0.01), gap) == "worse"
    assert "not positive" in aborts(c3.verdict, s(0.1, 0.01, 0.2), 0.0)


def test_kt_definitions():
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d))
        got = run(inp, Path(d) / "c3")
        for e in ("hscore", "logme"):
            diffs = [kt_rho(t, s, "lmean", e, lambda c, t=t: kt_gold(t, c))
                     - kt_rho(t, s, "last", e, lambda c, t=t: kt_gold(t, c))
                     for t in c3.TARGETS for s in c3.SEEDS]
            assert abs(float(got[("KT", e, "lmean", "d")]["value"]) - st.mean(diffs)) < 1e-12
            gaps = []
            for t in c3.TARGETS:
                fz = {c: st.mean(frozen_auc(t, c, s) for s in c3.SEEDS) for c in SRC}
                rf = st.mean(kt_rho(t, s, "lmean", e, fz.get) for s in c3.SEEDS)
                rt = st.mean(kt_rho(t, s, "lmean", e, lambda c, t=t: kt_gold(t, c))
                             for s in c3.SEEDS)
                gaps.append(rf - rt)
            g = got[("KT", e, "lmean", "gap")]
            assert abs(float(g["value"]) - st.mean(gaps)) < 1e-12 and g["units"] == "7"
            assert got[("KT", e, "lmean", "rho")]["n"] == "21"
        sh = got[("KT", "hscore_shrunk", "lmean0", "d")]
        assert float(sh["value"]) < 0 and sh["units"] == "7"


def test_nlp_definitions_and_report():
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d))
        out = Path(d) / "c3"
        got = run(inp, out)
        gaps, diffs = [], []
        for task in c3.NLP_TASKS:
            for pool in c3.POOLINGS:
                for s in c3.SEEDS:
                    sc = [nlp_score("logme", task, pool, s, m, "lmean") for m in MODELS]
                    last = [nlp_score("logme", task, pool, s, m, "last") for m in MODELS]
                    tu = [nlp_gold(task, m)[0] for m in MODELS]
                    fr = [nlp_gold(task, m)[1] for m in MODELS]
                    gaps.append(rho(sc, fr) - rho(sc, tu))
                    diffs.append(rho(sc, tu) - rho(last, tu))
        g = got[("NLP", "logme", "lmean", "gap")]
        assert abs(float(g["value"]) - st.mean(gaps)) < 1e-12
        assert g["units"] == "5" and g["n"] == "30"
        assert abs(float(got[("NLP", "logme", "lmean", "d")]["value"]) - st.mean(diffs)) < 1e-12
        ranks = list(csv.DictReader(out.with_name("c3_rankings.tsv").open(), delimiter="\t"))
        r = next(x for x in ranks if x["domain"] == "NLP" and x["estimator"] == "hscore"
                 and x["feature"] == "lmean0" and x["setting"] == "rte/cls" and x["seed"] == "1")
        want = st.correlation([nlp_score("hscore", "rte", "cls", 1, m, "lmean0") for m in MODELS],
                              [nlp_gold("rte", m)[0] for m in MODELS])
        assert abs(float(r["pearson"]) - want) < 1e-12 and r["rho_frozen"] != ""
        assert len(ranks) == 3 * 3 * (21 + 30)
        text = out.with_name("c3_report.md").read_text()
        assert "TEST MODE" in text and "## Reading" in text and chr(0x2014) not in text
        for dom in ("KT", "NLP"):
            for e in ("hscore", "logme"):
                line = next(x for x in text.splitlines() if x.startswith(f"- {dom}, {e}: "))
                assert any(v in line for v in ("closes much", "improves", "no clear", "worse"))
        assert "exists" in aborts(c3.main, args(inp, out))


def test_reproduction_and_completeness_aborts():
    def bump_kt(kind, row):
        if kind == "kt" and row["estimator"] == "logme_kt_causal_last" and row["seed"] == 2 \
                and row["target"] == "ednet" and row["candidate"].startswith("edubert_junyi"):
            row["score"] *= 1 + 3e-4
        return row

    def bump_nlp(kind, row):
        if kind == "nlp" and row["feature"] == "last" and row["estimator"] == "hscore_shrunk" \
                and row["task"] == "qnli" and row["model"] == "m3" and row["seed"] == 42:
            row["score"] *= 1 + 3e-4
        return row

    def drop_kt(kind, row):
        if kind == "kt" and row["estimator"] == "hscore_kt_causal_lmean" and \
                row["target"] == "junyi" and row["seed"] == 1 and "ednet" in row["candidate"]:
            return None
        return row

    def drop_frozen(kind, row):
        if kind == "frozen" and row["target"] == "algebra2005" and row["seed"] == 42 \
                and "bridge" in row["candidate"] and row["lam"] == 1e-4:
            return None
        return row

    def drop_nlp(kind, row):
        if kind == "nlp" and row["feature"] == "lmean0" and row["task"] == "airline" \
                and row["model"] == "m0" and row["seed"] == 2:
            return None
        return row

    cases = [(bump_kt, "relative"), (bump_nlp, "relative"), (drop_kt, "lacks the 7 sources"),
             (drop_frozen, "not the 7 sources"), (drop_nlp, "is not 7 models")]
    for tweak, msg in cases:
        with tempfile.TemporaryDirectory() as d:
            inp = write_inputs(Path(d), tweak)
            got = aborts(c3.main, args(inp, Path(d) / "c3"))
            assert msg in got, (tweak.__name__, got)
    with tempfile.TemporaryDirectory() as d:
        inp = write_inputs(Path(d))
        p = Path(inp["c3kt"][0])
        p.write_text(p.read_text() + p.read_text().splitlines()[0] + "\n")
        assert "two hscore_kt_causal_last rows" in aborts(c3.main, args(inp, Path(d) / "c3"))


TESTS = [test_verdict, test_kt_definitions, test_nlp_definitions_and_report,
         test_reproduction_and_completeness_aborts]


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
