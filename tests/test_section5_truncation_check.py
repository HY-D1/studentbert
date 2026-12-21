from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path

from analysis import section5_truncation_check as tc

CK = {"full": "edubert_ednet_pretrain_full_encoder.pt",
      "skill_only": "edubert_ednet_pretrain_ednet_skill_only_encoder.pt",
      "correct_only": "edubert_ednet_pretrain_ednet_correct_only_encoder.pt"}


def write_logs(root: Path, skip_pos_at_512: bool = False) -> None:
    job = 1000
    for k in tc.KS:
        for s in tc.SEEDS:
            for obj in tc.OBJS:
                job += 1
                skipped = ["skill_emb.weight", "skill_head.bias"]
                if k < 512 or skip_pos_at_512:
                    skipped.append("pos_emb.weight")
                text = (f"device=cuda run=x init=pretrained seed={s}\n"
                        f"loaded 40/43 tensors from ../checkpoints/{CK[obj]} (epoch 9, mlm 1.0)\n"
                        f"  skipped {len(skipped)} vocab-specific tensors (cross-dataset): {sorted(skipped)}\n"
                        "test_auc 0.65\n")
                (root / f"w8_trunc_{obj}_k{k}_s{s}_{job}.log").write_text(text)
            job += 1
            (root / f"w8_trunc_scratch_k{k}_s{s}_{job}.log").write_text("init=scratch\ntest_auc 0.64\n")


def run(root: Path, out: Path) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        tc.main(["--logs", str(root), "--out", str(out)])
    return out.read_text()


def aborts(root: Path, out: Path) -> str:
    try:
        run(root, out)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_expected_pattern() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_logs(root)
        text = run(root, root / "r.md")
        assert "| full K=10 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |" in text
        assert "| correct_only K=512 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 0 | none |" in text
        assert "| scratch K=512 | 6 | none (scratch) | n/a | n/a |" in text
        assert "6 of 6 logs: 18 of 18" in text
        assert "0 of 6 logs: 3 of 3" in text
        assert "another shared tensor skipped: 0 of 21" in text
        assert "no tensor loaded: 7 of 7" in text
        assert aborts(root, root / "r.md").endswith("exists; write to a new --out")


def test_unexpected_pattern_is_reported() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_logs(root, skip_pos_at_512=True)
        text = run(root, root / "r.md")
        assert "0 of 6 logs: 0 of 3" in text


def test_aborts() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_logs(root)
        names = sorted(p.name for p in root.glob("w8_trunc_full_k40_s3_*.log"))
        (root / names[0]).unlink()
        assert "w8_trunc_full_k40: logs for seeds" in aborts(root, root / "r.md")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_logs(root)
        p = sorted(root.glob("w8_trunc_scratch_k80_s1_*.log"))[0]
        p.write_text("loaded 40/43 tensors from x.pt (epoch 1, mlm 1)\n")
        assert "a scratch log loads tensors" in aborts(root, root / "r.md")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        write_logs(root)
        p = sorted(root.glob("w8_trunc_skill_only_k20_s2_*.log"))[0]
        p.write_text(p.read_text().replace("skill_only_encoder", "full_encoder"))
        assert "w8_trunc_skill_only_k20: checkpoints" in aborts(root, root / "r.md")


if __name__ == "__main__":
    tests = [test_expected_pattern, test_unexpected_pattern_is_reported, test_aborts]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
