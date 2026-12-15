from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


c3x = load("c3x", "scripts/c3_layer_mean_nlp_extract.py")
c3s = load("c3s", "scripts/c3_layer_mean_nlp_score.py")
t4s = load("t4s", "scripts/task4_score.py")


def aborts(fn, *args, **kw) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an ABORT")


def hidden(n_layers: int, b: int, length: int, d: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(b, length, d, generator=g) for _ in range(n_layers + 1))


def test_pool_layers():
    hs = hidden(3, 2, 4, 5)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    out = c3x.pool_layers(hs, mask)
    assert sorted(out) == sorted(c3x.KEYS)
    m = mask.unsqueeze(-1).float()
    want_mean_last = ((hs[-1] * m).sum(1) / m.sum(1)).numpy()
    assert np.array_equal(out["cls_last"], hs[-1][:, 0].numpy())
    assert np.array_equal(out["mean_last"], want_mean_last)
    assert np.allclose(out["mean_last"][1], hs[-1][1, :2].mean(0).numpy(), atol=1e-6)
    pooled = [((h * m).sum(1) / m.sum(1)).double().numpy() for h in hs]
    assert np.allclose(out["mean_lmean"], sum(pooled[1:]) / 3)
    assert np.allclose(out["mean_lmean0"], sum(pooled) / 4)
    cls = [h[:, 0].double().numpy() for h in hs]
    assert np.allclose(out["cls_lmean"], sum(cls[1:]) / 3)
    assert np.allclose(out["cls_lmean0"], sum(cls) / 4)
    m_all = torch.ones(2, 4)
    alt = c3x.pool_layers(hs, m_all)
    assert not np.allclose(alt["mean_last"][1], out["mean_last"][1])


class Enc(dict):
    def to(self, device):
        return self


def fake_modules(n_layers: int, break_last: bool = False):
    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, input_ids, attention_mask, output_hidden_states):
            assert output_hidden_states
            b, length = input_ids.shape
            g = torch.Generator().manual_seed(int(input_ids.sum()))
            hs = tuple(torch.randn(b, length, 6, generator=g) for _ in range(n_layers + 1))
            last = hs[-1] + 1.0 if break_last else hs[-1]
            return SimpleNamespace(hidden_states=hs, last_hidden_state=last)

    def tok(a, b, truncation, max_length, padding, return_tensors):
        lens = [min(len(t.split()) + (len(u.split()) if b else 0), max_length) or 1
                for t, u in zip(a, b or a, strict=True)]
        width = max(lens)
        ids = torch.tensor([[7] * n + [0] * (width - n) for n in lens])
        return Enc(input_ids=ids, attention_mask=(ids > 0).long())

    tr = ModuleType("transformers")
    tr.__version__ = "fake"
    tr.AutoModel = SimpleNamespace(from_pretrained=lambda name: Model())
    tr.AutoTokenizer = SimpleNamespace(from_pretrained=lambda name: tok)

    class DS:
        def __init__(self, cols):
            self.cols = cols
            self._fingerprint = "fp"

        def __len__(self):
            return len(self.cols["label"])

        def __getitem__(self, k):
            if isinstance(k, str):
                return self.cols[k]
            return {c: v[k] for c, v in self.cols.items()}

        def select(self, idx):
            return DS({c: [v[i] for i in idx] for c, v in self.cols.items()})

    words = ["a b", "c d e", "f", "g h i j", "k l"]
    rows = {"sentence1": [words[i % 5] for i in range(40)],
            "sentence2": [words[(i + 2) % 5] for i in range(40)],
            "label": [i % 2 for i in range(40)]}
    dsm = ModuleType("datasets")
    dsm.Dataset = SimpleNamespace(from_dict=lambda d: DS(d))
    dsm.load_dataset = lambda hub, cfg, split: DS(rows)
    return {"transformers": tr, "datasets": dsm}


def run_extract(argv, mods):
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return c3x.main(argv)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_extract_main_with_fake_model():
    with tempfile.TemporaryDirectory() as d:
        argv = ["--model", "bert-base-uncased", "--task", "rte", "--seed", "1", "--n", "25",
                "--batch_size", "8", "--device", "cpu", "--out_dir", d, "--no-pin"]
        run_extract(argv, fake_modules(4))
        p = Path(d) / "rte" / "bert-base-uncased_s1.npz"
        z = np.load(p)
        meta = json.loads(p.with_suffix(".json").read_text())
        assert meta["hidden_states"] == 5 and meta["layers_in_lmean"] == 4 and meta["n"] == 25
        assert sorted(k for k in z.files if k not in ("labels", "idx")) == sorted(c3x.KEYS)
        t4x = load("t4x", "scripts/task4_extract.py")
        assert np.array_equal(z["idx"], t4x.sample_indices(40, 25, 1))
        assert np.array_equal(z["labels"], z["idx"] % 2)
        assert z["cls_last"].shape == (25, 6) and z["cls_last"].dtype == np.float32
        assert not np.allclose(z["mean_lmean"], z["mean_lmean0"])
        mtime = p.stat().st_mtime_ns
        run_extract(argv, fake_modules(4))
        assert p.stat().st_mtime_ns == mtime
        argv2 = [*argv[:5], "2", *argv[6:]]
        assert "differs from its last layer" in aborts(run_extract, argv2,
                                                       fake_modules(4, break_last=True))
        assert not (Path(d) / "rte" / "bert-base-uncased_s2.npz").exists()


def write_npz(root: Path, task: str, model: str, seed: int, bad: bool = False) -> Path:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, 120)
    arrays = {k: rng.normal(size=(120, 5)) + 0.5 * y[:, None] for k in c3s_keys()}
    if bad:
        arrays["mean_lmean"][0, 0] = np.nan
    p = root / task / f"{model}_s{seed}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **arrays, labels=y, idx=np.arange(120))
    p.with_suffix(".json").write_text(json.dumps({"task": task, "model": model, "seed": seed,
                                                  "extract_s": 1.0, "layers_in_lmean": 12}))
    return p


def c3s_keys():
    return [f"{p}_{f}" for p in c3s.POOLINGS for f in c3s.FEATURES]


def test_score_main():
    with tempfile.TemporaryDirectory() as d:
        root, out = Path(d) / "feat", Path(d) / "scores.jsonl"
        p = write_npz(root, "rte", "roberta-base", 42)
        write_npz(root, "mnli", "roberta-base", 1)
        with contextlib.redirect_stdout(io.StringIO()):
            c3s.main(["--features", str(root), "--out", str(out), "--no-pin"])
        recs = [json.loads(ln) for ln in out.read_text().splitlines()]
        assert len(recs) == 2 * 3 * 2 * 3
        z = np.load(p)
        r = next(x for x in recs if x["task"] == "rte" and x["feature"] == "lmean"
                 and x["pooling"] == "cls" and x["estimator"] == "logme")
        assert abs(r["score"] - t4s.logme_multiclass(z["cls_lmean"], z["labels"])[0]) < 1e-12
        r2 = next(x for x in recs if x["task"] == "rte" and x["feature"] == "last"
                  and x["pooling"] == "mean" and x["estimator"] == "hscore_shrunk")
        assert abs(r2["score"] - t4s.ESTIMATORS["hscore_shrunk"](z["mean_last"],
                                                                 z["labels"])[0]) < 1e-12
        assert r2["file"] == "rte/roberta-base_s42.npz" and r2["layers_in_lmean"] == 12
        before = out.read_text()
        with contextlib.redirect_stdout(io.StringIO()):
            c3s.main(["--features", str(root), "--out", str(out), "--no-pin"])
        assert out.read_text() == before
        write_npz(root, "qnli", "roberta-base", 2, bad=True)
        assert "non-finite" in aborts(c3s.main, ["--features", str(root), "--out", str(out),
                                                 "--no-pin"])
        assert "no feature files" in aborts(c3s.main, ["--features", str(Path(d) / "none"),
                                                       "--out", str(out), "--no-pin"])


TESTS = [test_pool_layers, test_extract_main_with_fake_model, test_score_main]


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
