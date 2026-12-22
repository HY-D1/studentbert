from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

from src.models.edubert import EduBERT

REPO = Path(__file__).resolve().parents[1]
K, B, L, BINS = 9, 3, 12, 5
LENGTHS = (L, L - 3, L - 5)
FIELDS = ("skill", "correct", "time_bin")


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def models() -> list[tuple[str, torch.nn.Module]]:
    torch.manual_seed(0)
    ds, ft = load("downstream_edubert"), load("finetune_edubert")
    return [("next_skill", ds.EduBERTForNextSkill(K, d_model=32, n_layers=2, max_len=L)),
            ("kt", ft.EduBERTForKT(K, d_model=32, n_layers=2, max_len=L))]


def padded_batch() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    out = {"skill": torch.randint(1, K + 1, (B, L), generator=g),
           "correct": torch.randint(0, 2, (B, L), generator=g),
           "time_bin": torch.randint(1, BINS + 1, (B, L), generator=g)}
    pad = torch.zeros(B, L, dtype=torch.bool)
    for b, n in enumerate(LENGTHS):
        pad[b, n:] = True
    for f in FIELDS:
        out[f] = out[f].masked_fill(pad, 0)
    out["pad"] = pad
    return out


def changed(x: dict[str, torch.Tensor], field: str, p: int) -> dict[str, torch.Tensor]:
    y = {k: v.clone() for k, v in x.items()}
    real = ~x["pad"][:, p]
    old = y[field][:, p]
    new = 1 - old if field == "correct" else old % (K if field == "skill" else BINS) + 1
    y[field][:, p] = torch.where(real, new, old)
    return y


def outputs(model: torch.nn.Module, x: dict[str, torch.Tensor], train: bool) -> torch.Tensor:
    model.train(train)
    torch.manual_seed(7)
    with torch.no_grad():
        return model(x["skill"], x["correct"], x["time_bin"], key_padding_mask=x["pad"])


def test_no_output_before_p_sees_position_p() -> None:
    x = padded_batch()
    for name, model in models():
        for train in (False, True):
            base = outputs(model, x, train)
            for field in FIELDS:
                for p in range(1, L):
                    out = outputs(model, changed(x, field, p), train)
                    diff = (out - base).abs().amax(dim=2)
                    for b, n in enumerate(LENGTHS):
                        if p >= n:
                            continue
                        before = float(diff[b, :p].max())
                        assert before == 0.0, (name, train, field, p, b, before)
                        assert float(diff[b, p:n].max()) > 0, ("change not seen", name, field, p, b)


def test_bidirectional_encoder_fails_the_same_check() -> None:
    torch.manual_seed(0)
    enc = EduBERT(K, d_model=32, n_layers=2, max_len=L)
    enc.eval()
    x = padded_batch()
    y = changed(x, "correct", 6)
    with torch.no_grad():
        a = enc.encode(x["skill"], x["correct"], x["time_bin"], key_padding_mask=x["pad"])
        b = enc.encode(y["skill"], y["correct"], y["time_bin"], key_padding_mask=y["pad"])
    assert float((a - b).abs()[0, :6].max()) > 0, "the check could not detect a leak"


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
