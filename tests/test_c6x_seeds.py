from __future__ import annotations

import csv
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from scripts import c6_extract as ex
from scripts import c6_finetune as ft
from scripts import c6x_cases as cs
from scripts import c6x_finetune as fx
from scripts import c6x_seeds as sd
from tests import test_c6x_generator as tg
from tests.test_c6x_adapt import final_rows, write
from tests.test_c6x_campaign import aborts, splits_file, tiny

GEN = ex.REPO / "slurm" / "generators" / "gen_c6x_seeds.sh"
RATES = {("dtd", "resnet34"): 3e-5, ("pets", "convnext_base.fb_in1k"): 3e-4}


def gold(d: Path) -> Path:
    return write(d / "final.tsv", final_rows({}, RATES))


def table(d: Path, name: str = "cases.tsv") -> Path:
    out = d / name
    sd.main(["cases", "--gold", str(gold(d)), "--out", str(out), "--no-pin"])
    return out


def test_pins_match_the_files() -> None:
    sd.check_code()


def test_one_case_per_model_and_target_at_the_gold_rate() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        rows = list(csv.DictReader(table(d).read_text().splitlines(), delimiter="\t"))
        assert len(rows) == len({(r["target"], r["model"]) for r in rows}) == 161
        assert {(r["kind"], r["seeds"]) for r in rows} == {("seeds", "3 4")}
        for r in rows:
            assert float(r["lr"]) == RATES.get((r["target"], r["model"]), 1e-4), r
            assert cs.ORDER[int(r["order"]) - 1] == r["target"]
        assert "exists" in aborts(table, d)
        assert "expected" in aborts(sd.main, ["cases", "--gold", str(d / "final.tsv"), "--out",
                                              str(d / "x.tsv")])
        part = write(d / "part.tsv", [r for r in final_rows({}, {}) if r["target"] != "dtd"])
        assert "does not hold all" in aborts(sd.main, ["cases", "--gold", str(part), "--out",
                                                       str(d / "x.tsv"), "--no-pin"])
        assert not (d / "x.tsv").exists()


def test_training_takes_only_the_new_seeds_and_the_gold_rate() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        final, before = gold(d), ft.SEEDS

        def go(target: str, model: str, lr: str, *seeds: str) -> None:
            p, sources = splits_file(d, target, {"train": 130, "val": 24, "test": 32})
            sd.main(["train", "--gold", str(final), "--root", str(d), "--splits", str(p), "--out",
                     str(d / "runs"), "--target", target, "--model", model, "--lrs", lr,
                     *(["--seeds", *seeds] if seeds else []), "--workers", "0", "--no-pin"],
                    model_fn=tiny, sources_fn=lambda t, r: sources)

        go("dtd", "resnet34", "3e-05")
        go("pets", "convnext_base.fb_in1k", "0.0003", "3", "4")
        recs = cs.load_records(d / "runs", ("pets", "dtd"))
        assert set(recs) == {(*k, lr, s) for k, lr in RATES.items() for s in (3, 4)}, sorted(recs)
        a, b = (recs[("dtd", "resnet34", 3e-5, s)]["train_loss"] for s in (3, 4))
        assert a != b, "the seed must reach the training"
        assert "the gold of dtd resnet34 has 3e-05" in aborts(go, "dtd", "resnet34", "0.0001")
        assert "are not all in (3, 4)" in aborts(go, "dtd", "resnet34", "3e-05", "42")
        assert ft.SEEDS == before == (42, 1, 2), "the C6 seeds must be restored"


def test_generated_jobs_call_the_wrapper_in_their_own_folder() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        env = tg.setup(d)
        cases = table(d, "seeds.tsv")

        def generate(path: Path) -> tuple:
            out = subprocess.run(["bash", str(GEN), str(path)], env=env, capture_output=True, text=True)
            return out, {p.name: p.read_text() for p in (d / "q").glob("*.sbatch")}

        assert "MISSING" in generate(cases)[0].stdout
        (d / "studentbert/code/scripts/c6x_seeds.py").touch()
        out, jobs = generate(d / "cases.tsv")
        assert out.returncode == 1 and "not a c6x_seeds.py table" in out.stdout and not jobs
        (d / "state" / "squeue_fail").touch()
        out, jobs = generate(cases)
        assert out.returncode == 1 and not jobs
        (d / "state" / "squeue_fail").unlink()
        out, jobs = generate(cases)
        assert out.returncode == 0 and len(jobs) == 161, out
        assert "jobs written: 161 (second attempts: 0), runs to do: 322," in out.stdout, out.stdout
        seen = set()
        for text in jobs.values():
            assert text.count("#SBATCH --exclude=c0615,d1025\n") == text.count("--exclude") == 1
            args = shlex.split(text.splitlines()[-1].split(" PYTHONPATH=. ", 1)[1])
            assert args[1:3] == ["scripts/c6x_seeds.py", "train"], args
            with patch.object(fx, "main") as call:
                sd.main([*args[2:], "--gold", str(d / "final.tsv"), "--no-pin"])
            sent = call.call_args.args[0]
            flag = {k: sent[sent.index(k) + 1] for k in ("--target", "--model", "--out", "--root")}
            new = flag["--target"] in fx.TARGETS["new"]
            assert flag["--out"] == str(d / "c6x_seed_runs")
            assert flag["--root"] == str(d / ("c6x_data" if new else "c6_data"))
            i = sent.index("--seeds")
            assert sent[i + 1:i + 3] == ["3", "4"] and sent[i + 3] == "--workers", sent
            seen.add((flag["--target"], flag["--model"]))
        assert len(seen) == 161
        out, again = generate(cases)
        assert again == jobs and "already queued: 161" in out.stdout, out.stdout
        first = sorted(jobs)[0]
        (d / "q" / first).rename(d / "q" / "done" / first)
        out, again = generate(cases)
        assert again == jobs and "second attempts: 1" in out.stdout, "a second try is changed too"
        assert not list((d / "q").glob("*.part"))


def main() -> None:
    tests = [test_pins_match_the_files, test_one_case_per_model_and_target_at_the_gold_rate,
             test_training_takes_only_the_new_seeds_and_the_gold_rate,
             test_generated_jobs_call_the_wrapper_in_their_own_folder]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
