from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import torch

from tools import strip_skill_table as st

NAMES = ["skill_emb.weight", "skill_head.bias", "skill_head.weight"]


def fake_ckpt(path: Path, skills: bool = True) -> None:
    state = {"pos_emb.weight": torch.arange(6.0).reshape(3, 2),
             "encoder.layers.0.linear1.weight": torch.ones(2, 2)}
    if skills:
        state.update({"skill_emb.weight": torch.zeros(5, 2), "skill_head.weight": torch.ones(5, 2),
                      "skill_head.bias": torch.zeros(5)})
    torch.save({"model_state": state, "epoch": 7, "mlm_loss": 0.5, "num_skills": 4,
                "config": {"processed_dir": "../processed/toy", "seed": 42}}, path)


def run_strip(root: Path) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        st.main(["strip", "--ckpt_dir", str(root), "--out_dir", str(root / "c1_ownreset"),
                 "--datasets", "toy", "--manifest", str(root / "m.json")])
    return json.loads((root / "m.json").read_text())["toy"]


def aborts(fn) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_strip_removes_only_vocab_tensors() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        fake_ckpt(root / st.ckpt_name("toy"))
        r = run_strip(root)
        assert r["removed"] == NAMES and (r["n_total"], r["n_kept"]) == (5, 2)
        assert r["status"] == "written"
        out = torch.load(root / "c1_ownreset" / st.ckpt_name("toy"), weights_only=True)
        assert sorted(out["model_state"]) == ["encoder.layers.0.linear1.weight", "pos_emb.weight"]
        assert torch.equal(out["model_state"]["pos_emb.weight"], torch.arange(6.0).reshape(3, 2))
        assert (out["epoch"], out["mlm_loss"], out["config"]["seed"]) == (7, 0.5, 42)
        again = run_strip(root)
        assert again["status"] == "existing copy verified" and again["out_md5"] == r["out_md5"]


def test_strip_aborts() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        assert "missing encoder" in aborts(lambda: run_strip(root))
        fake_ckpt(root / st.ckpt_name("toy"), skills=False)
        assert "has no tensor" in aborts(lambda: run_strip(root))
        fake_ckpt(root / st.ckpt_name("toy"))
        run_strip(root)
        out = root / "c1_ownreset" / st.ckpt_name("toy")
        ck = torch.load(out, weights_only=True)
        ck["model_state"]["pos_emb.weight"] += 1
        torch.save(ck, out)
        assert "differs from a fresh strip" in aborts(lambda: run_strip(root))


def log(ckpt: str, loaded: int, total: int, skipped: list[str] | None, epochs: int = 20,
        test: bool = True, tb: bool = False) -> str:
    lines = ["device=cuda  num_skills=4  run=edubert_toy_x  init=pretrained",
             f"loaded {loaded}/{total} tensors from {ckpt} (epoch 7, mlm 0.5000)"]
    if skipped:
        lines.append(f"  skipped {len(skipped)} vocab-specific tensors (cross-dataset): {skipped}")
    lines += [f"epoch {e:3d}  train_loss=0.5000  val_AUC=0.7000" for e in range(1, epochs + 1)]
    if tb:
        lines.append("Traceback (most recent call last):")
    if test:
        lines += ["", "=== EduBERT-KT (edubert_toy_x, init=pretrained) ===",
                  "test AUC       : 0.7123"]
    return "\n".join(lines) + "\n"


ENTRY = {"removed": NAMES, "n_kept": 2, "out": "../checkpoints/c1_ownreset/" + st.ckpt_name("toy")}
OWN = "../checkpoints/c1_ownreset/" + st.ckpt_name("toy")
FOREIGN = log("../checkpoints/edubert_other_pretrain_full_encoder.pt", 2, 5, NAMES)


def test_gate_pass_and_fails() -> None:
    good = st.parse_log(log(OWN, 2, 2, None))
    foreign = st.parse_log(FOREIGN)
    assert foreign["skipped"] == NAMES and good["test_auc"] == 0.7123
    assert st.gate_checks(ENTRY, good, foreign) == []
    cases = {"loaded 3": log(OWN, 3, 3, None),
             "not the stripped copy": log("../checkpoints/" + st.ckpt_name("toy"), 2, 2, None),
             "expected K/K": log(OWN, 2, 5, NAMES),
             "pilot epochs": log(OWN, 2, 2, None, epochs=19),
             "traceback": log(OWN, 2, 2, None, tb=True),
             "no test AUC": log(OWN, 2, 2, None, test=False)}
    for want, text in cases.items():
        fails = st.gate_checks(ENTRY, st.parse_log(text), foreign)
        assert any(want in f for f in fails), (want, fails)
    other = dict(ENTRY, removed=NAMES[:2])
    assert any("foreign skipped" in f for f in st.gate_checks(other, good, foreign))


def test_gate_main() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        (root / "m.json").write_text(json.dumps({"toy": ENTRY}))
        (root / "pilot.log").write_text(log(OWN, 2, 2, None))
        (root / "foreign.log").write_text(FOREIGN)
        argv = ["gate", "--manifest", str(root / "m.json"), "--dataset", "toy",
                "--pilot_log", str(root / "pilot.log"), "--foreign_log", str(root / "foreign.log")]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            st.main(argv)
        assert buf.getvalue().startswith("GATE PASS: removed names equal the foreign skip list (3)")
        (root / "pilot.log").write_text(log(OWN, 2, 2, None, epochs=5))
        assert "pilot gate failed (1 checks)" in aborts(lambda: st.main(argv))
        (root / "foreign.log").write_text(log(OWN, 2, 2, None))
        assert "not a foreign run" in aborts(lambda: st.main(argv))
        (root / "pilot.log").write_text(log(OWN, 2, 2, None) * 2)
        assert "2 'loaded K/N tensors' lines" in aborts(lambda: st.main(argv))


def main() -> None:
    tests = [test_strip_removes_only_vocab_tensors, test_strip_aborts, test_gate_pass_and_fails,
             test_gate_main]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
