from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperB_e1_parta2 as pb
from src.estimators.nleep import nleep
from src.estimators.parc import parc
from tests import test_paperB_e1_parta as ta

TARGET = "assist2017"
NAMES = ["scratch"] + [f"edubert_{s}_pretrain_full_encoder.pt" for s in pb.TARGETS]

FAKE_EVAL = """import argparse
import csv
import json

ap = argparse.ArgumentParser()
ap.add_argument("--executions")
ap.add_argument("--scores", nargs="*")
ap.add_argument("--out-prefix")
a = ap.parse_args()
refs = [p for p in a.scores if p.endswith("_ref.jsonl")]
assert refs
for p in refs:
    for ln in open(p):
        assert json.loads(ln)["estimator"].startswith("nleep_ref_k")
ours = {4: (RHO4, 1, 2, 0.00902, 0.02781, 6), 8: (-0.15312, 2, 2, 0.00781, 0.02781, 4),
        16: (-0.31971, 2, 2, 0.00801, 0.02781, 2)}
cols = ["estimator", "track", "view", "rankings", "rho", "top1", "equivalent", "mean_regret",
        "max_regret", "negative_choices"]
summ, cells = [], []
for k, v in ours.items():
    summ.append([f"nleep_k{k}_kt_causal", "B", "pretrained", 21, *v])
    summ.append([f"nleep_ref_k{k}_kt_causal", "B", "pretrained", 21, 0.12345, 3, 4, 0.005,
                 0.02, 1])
    cells += [[f"nleep_k{k}_kt_causal", "B", "pretrained", -0.1]] * 21
    cells += [[f"nleep_ref_k{k}_kt_causal", "B", "pretrained", 0.3]] * 15
    cells += [[f"nleep_ref_k{k}_kt_causal", "B", "pretrained", -0.2]] * 6
for name, head, body in (("summary", cols, summ),
                         ("cells", ["estimator", "track", "view", "rho"], cells)):
    with open(f"{a.out_prefix}_{name}.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\\t", lineterminator="\\n")
        w.writerow(head)
        w.writerows(body)
"""


def fake_features(candidate, target_dir, *, seed, n_students, max_positions, device, split):
    assert (n_students, max_positions, split) == (pb.N_STUDENTS, pb.MAX_POSITIONS, "train")
    name = "scratch" if candidate is None else Path(candidate).name
    rng = np.random.default_rng([seed, NAMES.index(name)])
    y = rng.integers(0, 2, 600)
    feats = (rng.normal(size=(600, 40)) + 0.4 * y[:, None]).astype(np.float32)
    meta = {"sample_fingerprint": f"fp{seed}", "positions_used": 600, "load": {"name": name}}
    return feats, y, meta, 0.1


def extract(root: Path) -> list[str]:
    (root / "processed" / TARGET).mkdir(parents=True)
    (root / "ck").mkdir()
    for n in NAMES[1:]:
        (root / "ck" / n).write_text("")
    args = ["extract", "--target", TARGET, "--processed", str(root / "processed"),
            "--checkpoints", str(root / "ck"), "--out-dir", str(root / "feats"), "--device",
            "cpu", "--no-pin"]
    ta.quiet(pb.main, args, fake_features)
    return args


def fixture(root: Path, shift: float = 0.0, fp: bool = False, dup: bool = False) -> list[str]:
    extract(root)
    t2, pr = [], []
    for m in pb.manifest(root / "feats" / TARGET):
        z = np.load(root / "feats" / TARGET / m["file"])
        md = {"sample_fingerprint": m["sample_fingerprint"], "positions_used": m["positions_used"],
              "n_students_requested": pb.N_STUDENTS, "score_split": "train"}
        base = {"candidate": m["candidate"], "target": TARGET, "seed": m["seed"], "metadata": md,
                "feature_extraction_time": 1.0, "scoring_time": 1.0, "peak_memory_mb": 1.0}
        pr.append({**base, "estimator": "parc_kt_causal",
                   "score": parc(z["feats"], z["y"], seed=m["seed"])[0]})
        for k in pb.KS:
            t2.append({**base, "estimator": f"nleep_k{k}_kt_causal",
                       "score": nleep(z["feats"], z["y"], k=k, dim=32, seed=m["seed"])[0]})
        t2.append({**base, "estimator": "hscore_kt_causal", "score": 0.5})
    t2.append({**t2[0], "metadata": {**t2[0]["metadata"], "score_tag": "val"}, "score": 9.0})
    t2.append(dict(t2[1]))
    t2[0] = {**t2[0], "score": t2[0]["score"] + shift}
    if fp:
        pr[0] = {**pr[0], "metadata": {**pr[0]["metadata"], "sample_fingerprint": "other"}}
    if dup:
        t2.append({**t2[1], "score": t2[1]["score"] + 1.0})
    for name, recs in (("t2.jsonl", t2), ("pr.jsonl", pr)):
        (root / name).write_text("".join(json.dumps(r) + "\n" for r in recs))
    ref = ta.fake_repo(root)
    return ["score", "--target", TARGET, "--features", str(root / "feats"), "--task2",
            str(root / "t2.jsonl"), "--parc", str(root / "pr.jsonl"), "--parc-repo", str(ref),
            "--out", str(root / "out" / TARGET), "--no-pin"]


def run_score(args: list[str]) -> str:
    ta.reset()
    try:
        return ta.aborts(pb.main, args)
    finally:
        ref = args[args.index("--parc-repo") + 1]
        if ref in sys.path:
            sys.path.remove(ref)
        ta.reset()


def test_label() -> None:
    assert pb.label("scratch") == "scratch"
    assert pb.label("edubert_ednet_pretrain_full_encoder.pt") == "src:ednet"
    assert "neither" in ta.aborts(pb.label, "edubert_ednet_pretrain_skill.pt")


def test_extract_manifest() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        args = extract(root)
        man = pb.manifest(root / "feats" / TARGET)
        assert len(man) == 24 and {m["candidate"] for m in man} == set(NAMES)
        assert [m["seed"] for m in man[::8]] == list(pb.SEEDS)
        assert {m["dtype"] for m in man} == {"float32"} and {m["rows"] for m in man} == {600}
        assert "exists" in ta.aborts(pb.main, args, fake_features)
        (root / "feats" / TARGET / man[3]["file"]).write_bytes(b"x")
        assert "differs from the manifest" in ta.aborts(pb.manifest, root / "feats" / TARGET)


def test_score_aborts() -> None:
    for kw, msg in (({"shift": 1e-3}, "differs from the recorded"),
                    ({"fp": True}, "other learners"),
                    ({"dup": True}, "two different scores")):
        with tempfile.TemporaryDirectory() as d:
            assert msg in run_score(fixture(Path(d), **kw)), kw
            assert not (Path(d) / "out").exists()
    with tempfile.TemporaryDirectory() as d:
        args = fixture(Path(d))
        man = Path(d) / "feats" / TARGET / "manifest.jsonl"
        man.write_text("".join(man.read_text().splitlines(keepends=True)[1:]))
        assert "different candidates or seeds" in run_score(args)


def test_score_and_report() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        args = fixture(root)
        assert run_score(args) == ""
        stem = root / "out" / TARGET
        lines = Path(f"{stem}.tsv").read_text().splitlines()
        assert len(lines) == 1 + 24 * 14
        rec = [ln.split("\t") for ln in lines[1:] if ln.split("\t")[2].startswith("recorded")]
        assert len(rec) == 24 * 4 and max(float(r[6]) for r in rec) <= 1e-12
        refs = [json.loads(ln) for ln in Path(f"{stem}_ref.jsonl").read_text().splitlines()]
        assert len(refs) == 72 and refs[0]["estimator"] == "nleep_ref_k4_kt_causal"
        assert refs[0]["metadata"]["n_students_requested"] == pb.N_STUDENTS
        assert "exists" in run_score(args)
        (root / "exec.tsv").write_text("x\n")
        for name, rho in (("good.py", "-0.18371"), ("bad.py", "-0.18")):
            (root / name).write_text(FAKE_EVAL.replace("RHO4", rho))
        rep = ["report", "--parts", str(stem), "--task2", str(root / "t2.jsonl"), "--executions",
               str(root / "exec.tsv"), "--evaluator", str(root / "good.py"), "--no-pin"]
        ta.quiet(pb.main, [*rep, "--out", str(root / "rep" / "a2")])
        md = (root / "rep" / "a2.md").read_text()
        assert "| kt | 24 | 500 |" in md and "on 96 records" in md
        assert "| nleep_k4_kt_causal | 21 | -0.1837 | 21 of 21 | 1/21 | 2/21 | 0.0090 / 0.0278 " \
               "| 6 |" in md
        assert "| nleep_ref_k16_kt_causal | 21 | +0.1235 | 6 of 21 | 3/21 | 4/21 |" in md
        assert "Part A2." in md and "Part A1" not in md and chr(0x2014) not in md
        assert "ours -0.1837 (12.3 reproduced), reference +0.1235; the reference mean is not " \
               "below zero." in md
        assert len((root / "rep" / "a2.tsv").read_text().splitlines()) == 1 + 24 * 14
        assert "exist" in ta.aborts(pb.main, [*rep, "--out", str(root / "rep" / "a2")])
        bad = [*rep[:-3], "--evaluator", str(root / "bad.py"), "--no-pin"]
        assert "not reproduced" in ta.aborts(pb.main, [*bad, "--out", str(root / "rep" / "b")])
        part = Path(f"{stem}.tsv").read_text().splitlines(keepends=True)
        cut = root / "cut"
        Path(f"{cut}.tsv").write_text("".join(part[:-1]))
        Path(f"{cut}_ref.jsonl").write_text(Path(f"{stem}_ref.jsonl").read_text())
        short = ["report", "--parts", str(cut), *rep[3:]]
        assert "lacks or repeats" in ta.aborts(pb.main, [*short, "--out", str(root / "rep" / "c")])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
