from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path

import torch

from scripts import c5_adapt as c5
from scripts.finetune_edubert import EduBERTForKT
from tests.test_estimators import _fake_encoder, _make_processed

KT_HEAD = {"kt_head.weight", "kt_head.bias"}
VOCAB = {"backbone.skill_emb.weight", "backbone.skill_head.weight", "backbone.skill_head.bias"}


def _model(num_skills: int = 6, n_layers: int = 6) -> EduBERTForKT:
    torch.manual_seed(0)
    return EduBERTForKT(num_skills=num_skills, d_model=16, n_layers=n_layers, max_len=64)


def _loaded(tmp: Path, enc_skills: int, n_layers: int = 6) -> tuple[EduBERTForKT, dict]:
    enc = _fake_encoder(tmp / f"enc{enc_skills}.pt", "src", enc_skills, seed=1, n_layers=n_layers)
    model = _model(n_layers=n_layers)
    with contextlib.redirect_stdout(io.StringIO()):
        loaded = c5.load_transferable(model, str(enc), "cpu")
    return model, loaded


def _main(tmp: Path, regime: str, extra: list[str] | None = None) -> tuple[str, str | None]:
    tgt = tmp / "tgt"
    if not tgt.exists():
        _make_processed(tmp, "tgt", n_students=24)
        _fake_encoder(tmp / "enc.pt", str(tgt), 9, seed=1, n_layers=6)
    argv = ["--processed_dir", str(tgt), "--encoder_ckpt", str(tmp / "enc.pt"), "--regime",
            regime, "--epochs", "2", "--lp_epochs", "1", "--d_model", "16", "--max_seq_len",
            "64", "--n_students", "12", "--run_type", f"c5_{regime}", *(extra or [])]
    buf = io.StringIO()
    c5.get_device = lambda: "cpu"
    try:
        with contextlib.redirect_stdout(buf):
            c5.main(argv)
        return buf.getvalue(), None
    except SystemExit as e:
        return buf.getvalue(), str(e.code)


def _result(out: str) -> dict:
    line = next(ln for ln in out.splitlines() if ln.startswith("c5 result: "))
    return json.loads(line[len("c5 result: "):])


def test_loader_keeps_exactly_the_shape_matched_tensors() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        enc = _fake_encoder(tmp / "e.pt", "src", 9, seed=1, n_layers=6)
        state = torch.load(enc, map_location="cpu", weights_only=True)["model_state"]
        model, loaded = _loaded(tmp, 9)
        tgt = _model().backbone.state_dict()
        expect = {k for k, v in state.items() if v.shape == tgt[k].shape}
        assert set(loaded) == expect and {f"backbone.{k}" for k in set(state) - expect} == VOCAB
        now = model.backbone.state_dict()
        assert all(torch.equal(now[k], state[k]) for k in expect)


def test_encoder_without_a_shared_tensor_aborts() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        enc = _fake_encoder(tmp / "e.pt", "src", 9, seed=1, n_layers=6)
        ck = torch.load(enc, map_location="cpu", weights_only=True)
        del ck["model_state"]["emb_norm.weight"]
        torch.save(ck, enc)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                c5.load_transferable(_model(), str(enc), "cpu")
        except SystemExit as e:
            assert "lacks shared tensors" in str(e.code) and "emb_norm.weight" in str(e.code)
        else:
            raise AssertionError("a missing shared tensor was not refused")


def test_probe_trains_only_untransferred_tensors() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        own, loaded_own = _loaded(tmp, 6)
        assert set(c5.set_trainable(own, loaded_own, "probe")) == KT_HEAD
        foreign, loaded = _loaded(tmp, 9)
        assert set(c5.set_trainable(foreign, loaded, "probe")) == KT_HEAD | VOCAB


def test_block_adds_only_the_last_encoder_layer() -> None:
    with tempfile.TemporaryDirectory() as d:
        model, loaded = _loaded(Path(d), 9)
        extra = set(c5.set_trainable(model, loaded, "block")) - KT_HEAD - VOCAB
        assert extra and all(n.startswith("backbone.encoder.layers.5.") for n in extra)
        layer5 = {n for n, _ in model.named_parameters() if ".layers.5." in n}
        assert extra == layer5


def test_full_trains_every_parameter() -> None:
    with tempfile.TemporaryDirectory() as d:
        model, loaded = _loaded(Path(d), 9)
        names = c5.set_trainable(model, loaded, "full")
        assert len(names) == len(list(model.parameters()))
        assert all(p.requires_grad for p in model.parameters())


def test_other_layer_counts_abort() -> None:
    with tempfile.TemporaryDirectory() as d:
        model, loaded = _loaded(Path(d), 9, n_layers=2)
        try:
            c5.set_trainable(model, loaded, "probe")
        except SystemExit as e:
            assert "expected 6" in str(e.code), e.code
        else:
            raise AssertionError("a 2-layer backbone was accepted")


def test_check_frozen_catches_a_changed_tensor() -> None:
    with tempfile.TemporaryDirectory() as d:
        model, loaded = _loaded(Path(d), 9)
        trained = c5.set_trainable(model, loaded, "probe")
        assert c5.check_frozen(model, loaded, trained) == len(loaded)
        with torch.no_grad():
            model.backbone.emb_norm.weight.add_(1.0)
        try:
            c5.check_frozen(model, loaded, trained)
        except SystemExit as e:
            assert "emb_norm.weight" in str(e.code), e.code
        else:
            raise AssertionError("a changed frozen tensor passed")


def test_probe_and_block_runs_leave_frozen_tensors_unchanged() -> None:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        res = {}
        for regime in ("probe", "block"):
            out, err = _main(tmp, regime)
            assert err is None, (err, out)
            res[regime] = r = _result(out)
            lines = [ln for ln in out.splitlines() if ln.startswith("epoch ")]
            assert len(lines) == 2 and "test AUC       : " in out
            assert r["frozen_checked"] > 0 and r["regime"] == regime, r
        probe, block = res["probe"], res["block"]
        assert block["trained"] > probe["trained"] == len(KT_HEAD | VOCAB)
        assert block["frozen_checked"] < probe["frozen_checked"]


def test_lpft_probes_then_trains_everything() -> None:
    with tempfile.TemporaryDirectory() as d:
        out, err = _main(Path(d), "lpft")
        assert err is None, (err, out)
        r = _result(out)
        model = _model(num_skills=6)
        assert r["lp_trained"] == len(KT_HEAD | VOCAB) and r["lp_frozen_checked"] > 0, r
        assert r["trained"] == len(list(model.parameters())) and r["frozen_checked"] == 0, r
        lp = [ln for ln in out.splitlines() if ln.startswith("lp_epoch ")]
        ep = [ln for ln in out.splitlines() if ln.startswith("epoch ")]
        assert len(lp) == 1 and len(ep) == 2, out


def test_settings_line_records_the_recipe() -> None:
    with tempfile.TemporaryDirectory() as d:
        out, err = _main(Path(d), "probe")
        assert err is None, err
        line = next(ln for ln in out.splitlines() if ln.startswith("c5 settings: "))
        cfg = json.loads(line[len("c5 settings: "):])
        assert cfg["lr"] == 1e-3 and cfg["batch_size"] == 64 and cfg["warmup_frac"] == 0.1
        assert cfg["regime"] == "probe" and "run=edubert_tgt_c5_probe " in out


def main() -> None:
    tests = [test_loader_keeps_exactly_the_shape_matched_tensors,
             test_encoder_without_a_shared_tensor_aborts,
             test_probe_trains_only_untransferred_tensors,
             test_block_adds_only_the_last_encoder_layer, test_full_trains_every_parameter,
             test_other_layer_counts_abort, test_check_frozen_catches_a_changed_tensor,
             test_probe_and_block_runs_leave_frozen_tensors_unchanged,
             test_lpft_probes_then_trains_everything, test_settings_line_records_the_recipe]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
