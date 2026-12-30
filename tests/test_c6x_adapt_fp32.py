from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import c5_vision as c5
from scripts import c6_extract as ex
from scripts import c6x_adapt as ad
from scripts import c6x_adapt_fp32 as fp
from tests import test_c6x_adapt as base

PETS = ["--regime", "lpft", "--target", "pets", "--model", "resnet34"]


def args(env: dict, out: str) -> list[str]:
    d = env["d"]
    return ["--final-gold", str(env["final"]), "--gold", str(env["gold"]), "--out", str(d / out), "--root",
            str(d), "--splits", str(env["splits"]), "--c6-frozen", str(d / "c6"), "--frozen", str(d / "new"),
            "--c5-readouts", str(d / "c5ro"), "--refits", str(d / "refits"), "--workers", "0", "--no-pin"]


def records(folder: Path) -> list[dict]:
    return [json.loads((folder / f"seed{s}.json").read_text()) for s in (42, 1, 2)]


def test_a_huge_weight_overflows_in_16_bit_and_not_here() -> None:
    def model_fn(name: str, n: int):
        head = torch.nn.Linear(8, n)
        with torch.no_grad():
            head.weight[1, 3] = 5.7e5
        return torch.nn.Sequential(torch.nn.Identity(), head), None, None, {"weights": name}

    x = torch.rand(5, 8)
    x[:, 3] = 0
    plain = model_fn("m", 4)[0]
    model, _, _, info = fp.full_precision(model_fn)("m", 4)
    model.load_state_dict(plain.state_dict())
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        assert torch.isnan(plain(x)).any()
        y = model(x)
    assert y.dtype == torch.float32 and torch.equal(y, plain(x)) and info["precision"] == "float32"


def test_the_run_equals_c6x_adapt_and_records_the_precision() -> None:
    with tempfile.TemporaryDirectory() as td, patch.object(fp, "CASE", PETS):
        env = base.world(Path(td))
        fp.main(args(env, "new_runs"), base.model_of, lambda *_: env["src"])
        old = base.train(env, "lpft", "pets", "resnet34")
        new = records(env["d"] / "new_runs/lpft/pets/resnet34")
        for a, b in zip(old, new, strict=True):
            assert b.pop("precision") == "float32" and "precision" not in a
            assert {k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"}


def test_only_the_named_case_can_run() -> None:
    assert fp.CASE == ["--regime", "lpft", "--target", "pets", "--model", "densenet121"]
    with tempfile.TemporaryDirectory() as td:
        env = base.world(Path(td))
        got = base.aborts(fp.main, [*args(env, "r"), "--target", "dtd", "--model", "resnet34"], base.model_of,
                          lambda *_: env["src"])
        assert "lpft pets densenet121 is not on the list" in got, got


def test_the_start_check_still_stops_a_wrong_readout() -> None:
    with tempfile.TemporaryDirectory() as td, patch.object(fp, "CASE", PETS):
        env = base.world(Path(td))
        npz, log = env[("standard", "pets")]
        with np.load(npz) as z:
            W, b = z["W"], z["b"]
        np.savez(npz, W=W[::-1], b=b[::-1])
        log.write_text(json.dumps({"target": "pets", "model": "resnet34", "md5": ex.md5(npz)}) + "\n")
        assert "LP-FT start accuracy" in base.aborts(fp.main, args(env, "r"), base.model_of, lambda *_: env["src"])


def test_pins_match_the_files() -> None:
    for rel, want in {**fp.CODE, **ad.CODE}.items():
        assert ex.md5(ex.REPO / rel) == want, rel
    assert c5.INIT_TOL_PTS == 1.0


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (Exception, SystemExit) as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
