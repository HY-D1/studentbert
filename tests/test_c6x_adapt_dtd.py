from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts import c5_vision as c5
from scripts import c6_extract as ex
from scripts import c6x_adapt as ad
from scripts import c6x_adapt_dtd as dt
from tests import test_c6x_adapt as base
from tests.test_c6x_adapt_fp32 import args, records

MODEL = ["--model", "resnet34"]


def go(env: dict, out: str, model_fn=base.model_of, *extra: str) -> list[dict]:
    dt.main([*args(env, out), *MODEL, *extra], model_fn, lambda *_: env["src"])
    return records(env["d"] / out / "lpft/dtd/resnet34")


def without_time(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rows]


def test_dtd_runs_beyond_the_old_cap_and_equal_c6x_adapt() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = base.world(Path(td))
        want = base.train(env, "lpft", "dtd", "resnet34")
        pets = {("pets", m): 1.0 for m in list(base.ZOO)[:10]}
        base.write(env["final"], base.final_rows({**pets, ("dtd", "resnet34"): 1.0}, {}))
        assert "not on the list" in base.aborts(base.train, env, "lpft", "dtd", "resnet34")
        got = go(env, "r")
        assert without_time(got) == without_time(want) and not any("precision" in r for r in got)
        assert ad.MAX_CHECK == 10, "the cap is changed only inside the run"


def test_a_failed_start_check_runs_every_seed_in_float32() -> None:
    built = []

    def model_fn(name: str, n: int):
        net, *rest = base.model_of(name, n)
        built.append(name)
        if len(built) == 1:
            with torch.no_grad():
                for p in net[0].parameters():
                    p.zero_()
            net = torch.nn.Sequential(torch.nn.Sequential(net[0], torch.nn.Threshold(1e9, 0.0)), net[1])
        return net, *rest

    with tempfile.TemporaryDirectory() as td:
        env = base.world(Path(td))
        got = go(env, "r", model_fn)
        assert len(built) == 4 and [r["precision"] for r in got] == ["float32"] * 3
        assert all(abs(r["init_val_acc_pts"] - r["ref_val_acc_pts"]) <= c5.INIT_TOL_PTS for r in got)


def test_a_wrong_readout_and_other_cases_stop() -> None:
    with tempfile.TemporaryDirectory() as td:
        env = base.world(Path(td))
        got = base.aborts(dt.main, [*args(env, "r"), "--target", "pets", "--model", "resnet50"], base.model_of,
                          lambda *_: env["src"])
        assert "lpft dtd resnet50 is not on the list" in got, got
        npz, log = env[("standard", "dtd")]
        with np.load(npz) as z:
            W, b = z["W"], z["b"]
        np.savez(npz, W=W[::-1], b=b[::-1])
        log.write_text(json.dumps({"target": "dtd", "model": "resnet34", "md5": ex.md5(npz)}) + "\n")
        assert "LP-FT start accuracy" in base.aborts(go, env, "r")
        assert not list((env["d"] / "r").rglob("*.json"))


def test_pins_match_the_files() -> None:
    for rel, want in dt.CODE.items():
        assert ex.md5(ex.REPO / rel) == want, rel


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
