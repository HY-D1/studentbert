from __future__ import annotations

import sys

import torch

from src.models.edubert import OUTCOME_MASK_ID
from src.training.masking import IGNORE, mask_interactions


def batch(b: int = 64, length: int = 50, k: int = 9):
    g = torch.Generator().manual_seed(0)
    skill = torch.randint(1, k + 1, (b, length), generator=g)
    correct = torch.randint(0, 2, (b, length), generator=g)
    tb = torch.randint(1, 6, (b, length), generator=g)
    pad = torch.ones(b, length, dtype=torch.bool)
    pad[:, length // 2:] = False
    skill[~pad] = 0
    return skill, correct, tb, pad, k


def test_labels_only_at_selected_real_tokens() -> None:
    skill, correct, tb, pad, k = batch()
    s_in, c_in, t_in, s_lab, c_lab = mask_interactions(
        skill, correct, tb, pad, k, generator=torch.Generator().manual_seed(1))
    sel = s_lab != IGNORE
    assert torch.equal(sel, c_lab != IGNORE)
    assert not (sel & ~pad).any(), "a PAD position was selected"
    assert torch.equal(s_lab[sel], skill[sel]) and torch.equal(c_lab[sel], correct[sel])
    assert 0.10 < sel.sum().item() / pad.sum().item() < 0.20
    assert torch.equal(t_in, tb), "time bins are never corrupted"
    assert torch.equal(s_in[~sel], skill[~sel]) and torch.equal(c_in[~sel], correct[~sel])
    masked = sel & (c_in == OUTCOME_MASK_ID)
    assert (s_in[masked] == 0).all(), "a masked outcome comes with the unknown-skill id"
    assert ((s_in[sel] >= 0) & (s_in[sel] <= k)).all()
    share = masked.sum().item() / sel.sum().item()
    assert 0.7 < share < 0.9, share


def test_no_real_token_gives_no_label() -> None:
    skill, correct, tb, pad, k = batch(b=2, length=8)
    pad[:] = False
    _, _, _, s_lab, c_lab = mask_interactions(skill, correct, tb, pad, k)
    assert (s_lab == IGNORE).all() and (c_lab == IGNORE).all()


def main() -> None:
    tests = [test_labels_only_at_selected_real_tokens, test_no_real_token_gives_no_label]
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
