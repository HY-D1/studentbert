from __future__ import annotations

import torch

from src.models.akt import AKT
from src.models.dkt import DKT
from src.models.saint_plus import SAINTPlus
from src.models.saint_plus_shifted import SAINTPlusShifted

K, B, L, BINS = 9, 3, 12, 5


def batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    skill = torch.randint(1, K + 1, (B, L), generator=g)
    correct = torch.randint(0, 2, (B, L), generator=g)
    time_bin = torch.randint(1, BINS + 1, (B, L), generator=g)
    return skill, correct, time_bin


def first_changed(model, field: str, t: int) -> int | None:
    torch.manual_seed(0)
    model.eval()
    skill, correct, time_bin = batch()
    args = {"correct": correct, "time_bin": time_bin}
    changed = dict(args)
    changed[field] = args[field].clone()
    changed[field][:, t] = (1 - args[field][:, t]) if field == "correct" else (
        args[field][:, t] % BINS + 1)
    with torch.no_grad():
        if isinstance(model, DKT):
            a = model(skill, args["correct"])
            b = model(skill, changed["correct"])
        else:
            a = model(skill, args["correct"], args["time_bin"])
            b = model(skill, changed["correct"], changed["time_bin"])
    diff = (a - b).abs().reshape(B, L, -1).amax(dim=(0, 2))
    idx = torch.nonzero(diff > 0).flatten()
    return int(idx[0]) if idx.numel() else None


def test_dkt_answer_does_not_reach_earlier_outputs() -> None:
    for t in (0, 5, L - 1):
        got = first_changed(DKT(K), "correct", t)
        assert got is None or got >= t, (t, got)


def test_akt_and_saint_answer_reaches_only_later_positions() -> None:
    for cls in (AKT, SAINTPlus, SAINTPlusShifted):
        for t in (0, 5, L - 2):
            got = first_changed(cls(K, d_model=32, n_heads=4, d_ff=64), "correct", t)
            assert got is None or got > t, (cls.__name__, t, got)


def test_old_saint_time_bin_leaks_and_shifted_does_not() -> None:
    for t in (0, 5, L - 2):
        old = first_changed(SAINTPlus(K, d_model=32, n_heads=4, d_ff=64), "time_bin", t)
        assert old == t, ("expected for the recorded SAINT+: step t sees its own time bin", t, old)
        new = first_changed(SAINTPlusShifted(K, d_model=32, n_heads=4, d_ff=64), "time_bin", t)
        assert new is not None and new > t, (t, new)


def test_shifted_loads_the_old_weights() -> None:
    old = SAINTPlus(K, d_model=32, n_heads=4, d_ff=64)
    new = SAINTPlusShifted(K, d_model=32, n_heads=4, d_ff=64)
    new.load_state_dict(old.state_dict())


def main() -> None:
    tests = [test_dkt_answer_does_not_reach_earlier_outputs,
             test_akt_and_saint_answer_reaches_only_later_positions,
             test_old_saint_time_bin_leaks_and_shifted_does_not,
             test_shifted_loads_the_old_weights]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
