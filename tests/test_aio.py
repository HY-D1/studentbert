from __future__ import annotations

import argparse
import asyncio
import contextlib
import tempfile
import threading
from pathlib import Path

import numpy as np
import torch

from src.aio import run_serial
from src.data.dataset import InteractionDataset
from src.estimators.features import build_backbone, load_candidate, sample_target
from src.estimators.gbc import gbc
from src.estimators.hscore import hscore
from src.estimators.hscore_regularized import hscore_regularized
from src.estimators.kt_logme import score_kt_logme, score_kt_logme_async
from src.estimators.lead import lead
from src.estimators.logme import logme
from src.estimators.nleep import nleep
from src.estimators.parc import parc
from src.estimators.parc_scaled import parc_scaled
from src.estimators.protocol import add_protocol_args, resolve_protocol, resolve_protocol_async
from src.estimators.transrate import transrate
from src.eval.metrics import auc, ece
from tests.test_estimators import _fake_encoder, _make_processed

KW = {"n_students": 12, "d_model": 16, "n_layers": 2, "max_seq_len": 64, "batch_size": 4}
DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def args(target: Path, *argv: str) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_dir", default=str(target))
    ap.add_argument("--n_students", type=int, default=12)
    add_protocol_args(ap)
    return ap.parse_args(argv)


def key(results) -> list:
    return [(r.estimator, r.candidate, r.seed, r.score, r.metadata["sample_fingerprint"])
            for r in results]


def test_scores_started_together_equal_the_sync_scores() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        target = _make_processed(Path(tmp), "tgtB")
        encoder = str(_fake_encoder(Path(tmp) / "enc.pt", "/x/processed/srcA", 6, seed=50))
        jobs = [(c, s) for s in range(6) for c in (None, encoder)]

        async def together(device):
            return await asyncio.gather(*(score_kt_logme_async(c, target, seed=s, device=device, **KW)
                                          for c, s in jobs))

        for device in DEVICES:
            want, again = ([key(score_kt_logme(c, target, seed=s, device=device, **KW))
                            for c, s in jobs] for _ in range(2))
            assert again == want, f"{device}: the sync scores do not repeat"
            assert [key(r) for r in asyncio.run(together(device))] == want, device
            assert len({k[0][3] for k in want}) == len(jobs)


def test_event_loop_runs_while_a_call_waits() -> None:
    release = threading.Event()

    async def main() -> bool:
        call = asyncio.create_task(run_serial(release.wait, 10))
        await asyncio.sleep(0)
        release.set()
        return await call

    assert asyncio.run(main()) is True


def test_calls_do_not_overlap_even_after_a_cancel() -> None:
    started, release, second = threading.Event(), threading.Event(), threading.Event()

    def first() -> None:
        started.set()
        release.wait(10)

    async def main() -> None:
        a = asyncio.create_task(run_serial(first))
        while not started.is_set():
            await asyncio.sleep(0.001)
        a.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await a
        b = asyncio.create_task(run_serial(second.set))
        await asyncio.sleep(0.1)
        assert not second.is_set()
        release.set()
        await b
        assert second.is_set()

    asyncio.run(main())


def test_protocol_equals_the_sync_result_and_keeps_its_stops() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        target = _make_processed(Path(tmp), "tgtB")
        for argv in ((), ("--split", "val", "--score_tag", "val"),
                     ("--match_split", "val", "--score_tag", "m")):
            a = args(target, *argv)
            assert asyncio.run(resolve_protocol_async(a)) == resolve_protocol(a)
        assert resolve_protocol(a)[1] == 2
        try:
            asyncio.run(resolve_protocol_async(args(target, "--split", "val")))
        except SystemExit as e:
            assert "needs --score_tag" in str(e.code)
        else:
            raise AssertionError("expected a stop")


def test_frozen_loaders_through_run_serial() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        target = _make_processed(Path(tmp), "tgtB")
        encoder = _fake_encoder(Path(tmp) / "enc.pt", "/x/processed/srcA", 6, seed=5)

        async def main():
            ds = await run_serial(InteractionDataset, str(target), "train", 64)
            drawn = await run_serial(sample_target, target, 12, 42, 64)
            model = await run_serial(build_backbone, 6, seed=9, d_model=16, n_layers=2, max_len=64)
            return ds, drawn, model, await run_serial(load_candidate, model, encoder, "tgtB")

        ds, drawn, model, loaded = asyncio.run(main())
        assert sorted(ds.rows) == sorted(InteractionDataset(str(target), "train", 64).rows)
        assert drawn[1:] == sample_target(target, 12, 42, 64)[1:]
        plain = build_backbone(6, seed=9, d_model=16, n_layers=2, max_len=64)
        assert loaded == load_candidate(plain, encoder, "tgtB")
        got, want = model.state_dict(), plain.state_dict()
        assert got.keys() == want.keys()
        assert all(torch.equal(got[k], want[k]) for k in want)


def test_frozen_estimators_and_metrics_through_run_serial() -> None:
    rng = np.random.default_rng(0)
    y = np.arange(400) % 4
    x = rng.normal(size=(400, 80)) + 0.3 * y[:, None]
    prob = rng.random(400)
    calls = [(f, x, y) for f in (gbc, hscore, hscore_regularized, lead, logme, nleep, parc,
                                 parc_scaled, transrate)] + [(f, y % 2, prob) for f in (auc, ece)]

    async def together():
        return await asyncio.gather(*(run_serial(f, *a) for f, *a in calls))

    for (f, *a), got in zip(calls, asyncio.run(together()), strict=True):
        assert repr(got) == repr(f(*a)), f.__name__


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} passed, 0 failed, devices {' '.join(DEVICES)}")
