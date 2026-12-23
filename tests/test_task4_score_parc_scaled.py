from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperB_e1_parta as pa
from scripts import task4_score_parc_scaled as sk
from src.estimators.parc import parc
from src.estimators.parc_scaled import parc_scaled

REPO = Path(__file__).resolve().parents[1]
ORIG = (sk.N_FILES, sk.SCORES_MD5, sk.A1_MD5)
TASKS = ("rte", "sst2")
MODELS = ("bert-base-uncased", "roberta-base")
SEEDS = (1, 2)


def build(tp: Path) -> dict:
    rng = np.random.default_rng(3)
    recs, a1 = [], []
    for task in TASKS:
        (tp / "features" / task).mkdir(parents=True)
        for i, model in enumerate(MODELS):
            for seed in SEEDS:
                y = rng.integers(0, 2, 700)
                f = tp / "features" / task / f"{model}_s{seed}.npz"
                feats = {pl: rng.normal(size=(700, 48)) * rng.uniform(0.2, 3.0, 48)
                         + 0.2 * (i + 1) * y[:, None] for pl in sk.POOLINGS}
                np.savez(f, labels=y, **feats)
                f.with_suffix(".json").write_text(json.dumps(
                    {"seed": seed, "task": task, "model": model, "extract_s": 4.0,
                     "peak_gpu_mb": 900.0}))
                name = f"{task}/{f.name}"
                for pl in sk.POOLINGS:
                    old = parc(feats[pl], y, seed=seed)[0]
                    new = parc_scaled(feats[pl], y, seed=seed)[0]
                    recs.append({"estimator": "parc", "task": task, "model": model,
                                 "pooling": pl, "seed": seed, "score": old, "file": name})
                    a1.append(("nlp", f"{name}:{pl}", "P2_standardization", "", repr(old),
                               repr(new), repr(abs(old - new))))
                    a1.append(("nlp", f"{name}:{pl}", "P2", "", repr(old), "0.5", "0.1"))
    rf = tp / "task4_parc_scores.jsonl"
    rf.write_text("".join(json.dumps(r) + "\n" for r in recs))
    at = tp / "e1_parta_a1.tsv"
    with at.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(pa.COLS)
        w.writerow(("synthetic", "s0", "P2_standardization", "", "0.1", "0.2", "0.1"))
        w.writerows(a1)
    return {"features": tp / "features", "recorded": rf, "a1": at}


def args(p: dict, out: Path) -> list[str]:
    return ["--features", str(p["features"]), "--recorded", str(p["recorded"]), "--a1",
            str(p["a1"]), "--code_root", str(REPO), "--out", str(out)]


def run(p: dict, out: Path) -> str:
    sk.N_FILES, sk.SCORES_MD5, sk.A1_MD5 = 8, pa.md5(p["recorded"]), pa.md5(p["a1"])
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            sk.main(args(p, out))
    finally:
        sk.N_FILES, sk.SCORES_MD5, sk.A1_MD5 = ORIG
    return buf.getvalue()


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        assert str(e).startswith("ABORT"), e
        return str(e)
    raise AssertionError("no abort")


def rewrite(path: Path, edit) -> None:
    recs = [json.loads(ln) for ln in path.read_text().splitlines()]
    path.write_text("".join(json.dumps(r) + "\n" for r in edit(recs)))


def test_scores_and_records() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        log = run(p, tp / "out.jsonl")
        got = [json.loads(ln) for ln in (tp / "out.jsonl").read_text().splitlines()]
        assert len(got) == 16 and {r["estimator"] for r in got} == {"parc_scaled"}
        z = np.load(p["features"] / "sst2" / "roberta-base_s2.npz")
        want = parc_scaled(z["mean"], z["labels"], seed=2)
        r = next(r for r in got if r["file"] == "sst2/roberta-base_s2.npz"
                 and r["pooling"] == "mean")
        assert r["score"] == want[0] and r["pca_dim"] == want[1]["dim"] == 32
        assert (r["task"], r["model"], r["seed"], r["n"], r["dim"], r["n_probe"]) == (
            "sst2", "roberta-base", 2, 700, 48, 500)
        assert (r["extract_s"], r["peak_gpu_mb"], r["converged"]) == (4.0, 900.0, True)
        assert r["score_direction"] == "higher_is_better" and r["scoring_s"] >= 0
        assert "settings: 8 feature files x 2 poolings, probe 500, PCA 32" in log
        assert log.count("SCORE ") == 16 and f"wrote 16 records to {tp / 'out.jsonl'}" in log


def test_file_count_and_coverage() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        (p["features"] / "rte" / "roberta-base_s9.tmp.npz").write_bytes(b"x")
        run(p, tp / "ok.jsonl")
        (p["features"] / "rte" / "roberta-base_s1.npz").unlink()
        assert "7 feature files" in aborts(lambda: run(p, tp / "o.jsonl"))
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        rewrite(p["recorded"], lambda rs: rs[1:])
        assert "1 keys without a recorded score" in aborts(lambda: run(p, tp / "o.jsonl"))
        rewrite(p["recorded"], lambda rs: rs + rs[:1])
        assert "twice" in aborts(lambda: run(p, tp / "o.jsonl"))


def test_recorded_parc_gate() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)

        def bump(rs):
            rs[5]["score"] += 2e-6
            return rs
        rewrite(p["recorded"], bump)
        assert "differs from the recorded" in aborts(lambda: run(p, tp / "o.jsonl"))
        assert not (tp / "o.jsonl").exists()


def test_reference_gate() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        rows = p["a1"].read_text().splitlines()
        i = next(k for k, r in enumerate(rows) if "\tP2_standardization\t" in r
                 and r.startswith("nlp"))
        cells = rows[i].split("\t")
        cells[5] = repr(float(cells[5]) + 2e-6)
        p["a1"].write_text("\n".join(rows[:i] + ["\t".join(cells)] + rows[i + 1:]) + "\n")
        assert "e1_parta_a1 reference" in aborts(lambda: run(p, tp / "o.jsonl"))
        p["a1"].write_text("\n".join(rows[:i] + rows[i + 1:]) + "\n")
        assert "are not the 16 feature cases" in aborts(lambda: run(p, tp / "o.jsonl"))
        p["a1"].write_text("\n".join(rows + [rows[i]]) + "\n")
        assert "twice" in aborts(lambda: run(p, tp / "o.jsonl"))


def test_non_finite_features() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        f = p["features"] / "rte" / "bert-base-uncased_s1.npz"
        z = dict(np.load(f))
        z["cls"][3, 4] = np.nan
        np.savez(f, **z)
        assert "non-finite features" in aborts(lambda: run(p, tp / "o.jsonl"))


def test_nan_score_aborts() -> None:
    saved = sk.parc_scaled
    sk.parc_scaled = lambda *a, **k: (float("nan"), saved(*a, **k)[1])
    try:
        with tempfile.TemporaryDirectory() as t:
            tp = Path(t)
            p = build(tp)
            assert "reference" in aborts(lambda: run(p, tp / "o.jsonl"))
            assert not (tp / "o.jsonl").exists()
    finally:
        sk.parc_scaled = saved


def test_pins_and_overwrite() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        (tp / "o.jsonl").write_text("x")
        assert "exists" in aborts(lambda: run(p, tp / "o.jsonl"))
        assert "md5" in aborts(lambda: sk.main(args(p, tp / "o2.jsonl")))
        assert sk.SCORES_MD5 == "5ebda1c51835cba7eca0b45a4b33e6a6" and sk.N_FILES == 105


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in tests:
        try:
            fn()
            print(f"ok   {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL {fn.__name__}: {e!r}")
            failed += 1
    print(f"{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
