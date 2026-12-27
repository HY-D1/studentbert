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

from scripts import c6_extract as ex
from scripts import c6_score as sc
from scripts import c6x_frozen as fz
from scripts import c7_score as c7
from scripts.task4_score import logme_multiclass
from src.estimators.hscore import hscore

SIZES = {"train": 40, "val": 24, "test": 30}
K = 4
WIDE = "resnet50"


def aborts(fn, *args, **kw) -> str:
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


class Source:
    def __init__(self, seed: int):
        self.seed = seed

    def __getitem__(self, i: int):
        px = np.random.default_rng((self.seed, i)).normal(60 + 30 * (i % K), 25, (8, 8, 3))
        return Image.fromarray(np.clip(px, 0, 255).astype(np.uint8)), i % K


def model(name: str):
    torch.manual_seed(len(name))
    net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(192, 45 if name == WIDE else 6))

    def tf(img):
        return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)

    return net, tf, {"weights": f"fake {name}", "input_size": 8}


def build(d: Path, targets: tuple[str, ...], zoo: str) -> tuple[Path, Path]:
    splits, feats = d / "splits.tsv", d / f"feat_{zoo}"
    splits.write_text("target\tsplit\tsource\tindex\tlabel\n" + "".join(
        f"{t}\t{s}\t{s}\t{i}\t{i % K}\n" for t in targets for s, n in SIZES.items()
        for i in range(n)))
    fz.main(["extract", "--splits", str(splits), "--features", str(feats), "--zoo", zoo,
             "--targets", *targets, "--root", str(d), "--workers", "0", "--no-pin"],
            model_fn=model, sources_fn=lambda t, r: {s: Source(j) for j, s in enumerate(SIZES)})
    return splits, feats


def fakes(repos: Path, names: tuple[str, ...]) -> dict:
    def broken(X: np.ndarray, y: np.ndarray, t: str) -> float:
        if X.shape[1] == 45:
            raise ValueError("singular")
        return float(X.mean())

    return {"sfda": broken, "transrate": c7.scorers(repos, ("transrate",))["transrate"],
            "gbc": lambda X, y, t: math.inf}


def score(d: Path, splits: Path, feats: Path, zoo: str, targets: tuple[str, ...],
          out: str = "out") -> dict[tuple[str, str], dict]:
    fz.main(["score", "--splits", str(splits), "--features", str(feats), "--zoo", zoo,
             "--targets", *targets, "--repos", str(d), "--out", str(d / out), "--no-pin"],
            scorers_fn=fakes)
    rows = {}
    for t in targets:
        with (d / out / f"c6x_frozen_{zoo}_{t}.tsv").open() as fh:
            rows |= {(t, r["model"]): r for r in csv.DictReader(fh, delimiter="\t")}
    return rows


def test_extract_reuses_c6_on_the_new_targets() -> None:
    with tempfile.TemporaryDirectory() as td:
        before = ex.TARGETS
        splits, feats = build(Path(td), ("dtd", "aircraft"), "standard")
        assert ex.TARGETS == before, "the C6 constant must be restored"
        logged = sc.logged_md5s(feats)
        assert set(logged) == {(t, m) for t in ("dtd", "aircraft") for m in ex.STANDARD}
        for (t, m), want in logged.items():
            assert ex.md5(feats / t / f"{m}.npz") == want
        z = np.load(feats / "dtd" / "resnet34.npz")
        net, tf, _ = model("resnet34")
        with torch.no_grad():
            f = net(tf(Source(2)[7][0])[None]).numpy()[0]
        assert z["test_features"].shape == (30, 6)
        assert np.allclose(z["test_features"][7], f, atol=1e-5)


def test_scores_equal_the_c6_functions() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, feats = build(d, ("dtd", "aircraft"), "standard")
        rows = score(d, splits, feats, "standard", ("dtd", "aircraft"))
        assert len(rows) == 22
        r = rows[("dtd", "resnet34")]
        z = dict(np.load(feats / "dtd" / "resnet34.npz"))
        X, y = z["train_features"], z["train_labels"]
        assert float(r["hscore"]) == hscore(X, y)[0] and r["hscore_status"] == "ok"
        assert float(r["logme"]) == logme_multiclass(X, y)[0]
        ref = sc.reference(z)
        for k in ("ref_C", "ref_val_acc_pts", "ref_test_acc_pts"):
            assert float(r[k]) == ref[k], k
        XX = np.concatenate([X, z["val_features"]])
        yy = np.concatenate([y, z["val_labels"]])
        assert float(r["hscore_trainval"]) == hscore(XX, yy)[0]
        assert float(r["logme_trainval"]) == logme_multiclass(XX, yy)[0]
        assert rows[("aircraft", "resnet34")]["hscore_trainval"] == "", "only for DTD"


def test_scores_that_are_not_defined() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, feats = build(d, ("dtd",), "standard")
        r = score(d, splits, feats, "standard", ("dtd",))[("dtd", WIDE)]
        assert r["hscore_rank"] == "39" and r["hscore"] == "nan" and r["logme"] == "nan", r
        assert r["hscore_status"] == r["logme_status"] == "not defined: rank 39 with 40 images"
        assert r["hscore_trainval_status"] == r["logme_trainval_status"] == "ok"
        assert math.isfinite(float(r["hscore_trainval"]))
        assert r["sfda_status"].startswith("error: ValueError") and r["sfda"] == "nan"
        assert r["transrate_status"] == "ok" and r["gbc_status"] == "non-finite"


def test_saved_readout_gives_the_reference() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, feats = build(d, ("dtd",), "hetero")
        rows = score(d, splits, feats, "hetero", ("dtd",))
        log = [json.loads(x) for x in (d / "out" / "readouts" / "dtd" / "readout_log_hetero.jsonl")
               .read_text().splitlines()]
        assert [r["model"] for r in log] == list(ex.HETERO)
        for r in log:
            p = d / "out" / "readouts" / "dtd" / f"{r['model']}.npz"
            assert ex.md5(p) == r["md5"] == rows[("dtd", r["model"])]["readout_md5"]
            z, f = np.load(p), np.load(feats / "dtd" / f"{r['model']}.npz")
            for s in ("val", "test"):
                logits = f[f"{s}_features"].astype(np.float64) @ z["W"].T + z["b"]
                assert np.array_equal(logits.argmax(1), z[f"{s}_preds"])
                assert np.array_equal(f[f"{s}_labels"], z[f"{s}_labels"])
                acc = 100 * float((z[f"{s}_preds"] == z[f"{s}_labels"]).mean())
                assert acc == float(rows[("dtd", r["model"])][f"ref_{s}_acc_pts"])
        assert rows[("dtd", ex.HETERO[0])]["hscore_trainval"] == ""


def test_bad_inputs_stop() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        splits, feats = build(d, ("dtd",), "standard")
        score(d, splits, feats, "standard", ("dtd",))
        assert "exists" in aborts(score, d, splits, feats, "standard", ("dtd",))
        good = splits.read_text()
        splits.write_text(good.replace("dtd\ttest\ttest\t0\t0", "dtd\ttest\ttest\t0\t1"))
        assert "labels differ" in aborts(score, d, splits, feats, "standard", ("dtd",), "b")
        splits.write_text(good)
        p = feats / "dtd" / "resnet34.npz"
        p.write_bytes(p.read_bytes() + b"x")
        assert "extract_log says" in aborts(score, d, splits, feats, "standard", ("dtd",), "c")
        assert "expected" in aborts(fz.main, [
            "score", "--splits", str(splits), "--features", str(feats), "--zoo", "standard",
            "--repos", str(d), "--out", str(d / "e")])


def main() -> None:
    tests = [test_extract_reuses_c6_on_the_new_targets, test_scores_equal_the_c6_functions,
             test_scores_that_are_not_defined, test_saved_readout_gives_the_reference,
             test_bad_inputs_stop]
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
