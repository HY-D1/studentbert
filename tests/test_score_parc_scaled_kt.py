from __future__ import annotations

import contextlib
import csv
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperB_e1_parta as pa
from scripts import score_parc_scaled_kt as sk
from src.estimators.parc import parc
from src.estimators.parc_scaled import parc_scaled

REPO = Path(__file__).resolve().parents[1]
TARGET = "assist2017"
CANDS = ["scratch"] + [f"edubert_{t}_pretrain_full_encoder.pt" for t in sk.pa2.TARGETS]
ORIG_PARC_MD5 = dict(sk.pa2.PARC_MD5)
ORIG_A2_MD5 = sk.A2_MD5


def build(tp: Path, dim: int = 40) -> dict:
    folder = tp / "features" / TARGET
    folder.mkdir(parents=True)
    rng = np.random.default_rng(7)
    man, recs, a2 = [], [], []
    for seed in sk.pa2.SEEDS:
        for i, cand in enumerate(CANDS):
            y = rng.integers(0, 2, 600)
            feats = rng.normal(size=(600, dim)) * rng.uniform(0.2, 3.0, dim) + 0.3 * i * y[:, None]
            f = folder / f"{Path(cand).stem}_s{seed}.npz"
            np.savez(f, feats=feats, y=y)
            meta = {"sample_fingerprint": f"fp{seed}", "positions_used": 600}
            man.append({"candidate": cand, "seed": seed, "file": f.name, "md5": pa.md5(f),
                        "rows": 600, "dim": dim, "dtype": "float64", **meta})
            old = parc(feats, y, seed=seed)[0]
            recs.append({"estimator": "parc_kt_causal", "access_regime": "F", "candidate": cand,
                         "target": TARGET, "seed": seed, "score": old,
                         "score_direction": "higher_is_better", "feature_extraction_time": 2.0,
                         "scoring_time": 0.5, "uncertainty_signals": {"n_probe": 500},
                         "metadata": {"n_students_requested": 3000, "score_split": "train",
                                      **meta}})
            case = f"{TARGET}:{sk.pa2.label(cand)}:s{seed}"
            new = parc_scaled(feats, y, seed=seed)[0]
            a2.append(("kt", case, "P2_standardization", "", repr(old), repr(new),
                       repr(abs(old - new))))
    (folder / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    pf = tp / f"tg1_parc_kt_{TARGET}.jsonl"
    pf.write_text("".join(json.dumps(r) + "\n" for r in recs))
    at = tp / "e1_parta_a2.tsv"
    with at.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(pa.COLS)
        w.writerow(("kt", f"{TARGET}:scratch:s42", "recorded_parc", "", "0.1", "0.1", "0.0"))
        w.writerows(a2)
    return {"features": tp / "features", "parc": pf, "a2": at, "folder": folder, "recs": recs}


def run(p: dict, out: Path) -> str:
    sk.pa2.PARC_MD5 = {**ORIG_PARC_MD5, TARGET: pa.md5(p["parc"])}
    sk.A2_MD5 = pa.md5(p["a2"])
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            sk.main(["--target", TARGET, "--features", str(p["features"]), "--parc",
                     str(p["parc"]), "--a2", str(p["a2"]), "--code_root", str(REPO), "--out",
                     str(out)])
    finally:
        sk.pa2.PARC_MD5, sk.A2_MD5 = ORIG_PARC_MD5, ORIG_A2_MD5
    return buf.getvalue()


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        assert str(e).startswith("ABORT"), e
        return str(e)
    raise AssertionError("no abort")


def test_scores_and_records() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        log = run(p, tp / "out.jsonl")
        got = [json.loads(ln) for ln in (tp / "out.jsonl").read_text().splitlines()]
        assert len(got) == 24 and {r["estimator"] for r in got} == {"parc_scaled_kt_causal"}
        z = np.load(p["folder"] / "scratch_s1.npz")
        want = parc_scaled(z["feats"], z["y"], seed=1)
        r = next(r for r in got if r["candidate"] == "scratch" and r["seed"] == 1)
        assert r["score"] == want[0] and r["uncertainty_signals"] == want[1]
        old = next(x for x in p["recs"] if x["candidate"] == "scratch" and x["seed"] == 1)
        for k in ("metadata", "feature_extraction_time", "target", "access_regime"):
            assert r[k] == old[k], k
        assert [x["candidate"] for x in got] == [x["candidate"] for x in p["recs"]]
        assert "settings: target assist2017, 24 cases, probe 500, PCA 32" in log
        assert log.count("SCORE ") == 24 and f"wrote 24 records to {tp / 'out.jsonl'}" in log


def test_recorded_parc_gate() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        recs = [json.loads(ln) for ln in p["parc"].read_text().splitlines()]
        recs[3]["score"] += 2e-6
        p["parc"].write_text("".join(json.dumps(r) + "\n" for r in recs))
        assert "differs from the recorded" in aborts(lambda: run(p, tp / "o.jsonl"))
        assert not (tp / "o.jsonl").exists()


def test_reference_gate() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        rows = p["a2"].read_text().splitlines()
        cells = rows[5].split("\t")
        cells[5] = repr(float(cells[5]) + 2e-6)
        rows[5] = "\t".join(cells)
        p["a2"].write_text("\n".join(rows) + "\n")
        assert "e1_parta_a2 reference" in aborts(lambda: run(p, tp / "o.jsonl"))
        rows.pop(5)
        p["a2"].write_text("\n".join(rows) + "\n")
        assert "no P2_standardization row" in aborts(lambda: run(p, tp / "o.jsonl"))


def test_manifest_and_case_gates() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        np.savez(p["folder"] / "scratch_s42.npz", feats=np.zeros((600, 40)), y=np.zeros(600))
        assert "md5 differs from the manifest" in aborts(lambda: run(p, tp / "o.jsonl"))
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp)
        man = p["folder"] / "manifest.jsonl"
        lines = man.read_text().splitlines()
        man.write_text("\n".join(lines[1:]) + "\n")
        assert "cover different candidates or seeds" in aborts(lambda: run(p, tp / "o.jsonl"))
        m = json.loads(lines[0])
        m["sample_fingerprint"] = "other"
        man.write_text("\n".join([json.dumps(m)] + lines[1:]) + "\n")
        assert "drew other learners" in aborts(lambda: run(p, tp / "o.jsonl"))


def test_probe_and_pca_gate() -> None:
    with tempfile.TemporaryDirectory() as t:
        tp = Path(t)
        p = build(tp, dim=20)
        assert "expected 500 and 32" in aborts(lambda: run(p, tp / "o.jsonl"))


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
        assert "md5" in aborts(lambda: sk.main(
            ["--target", TARGET, "--features", str(p["features"]), "--parc", str(p["parc"]),
             "--a2", str(p["a2"]), "--code_root", str(REPO), "--out", str(tp / "o2.jsonl")]))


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
