from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analysis import paperB_c5_vision as c5a
from analysis import paperB_c6_vision as cv
from analysis import paperB_stats as pb
from analysis import paperB_vision_adapt as va
from scripts import c6x_adapt as ad
from tests import test_paperB_vision_extension as tx

aborts = tx.aborts
H, S = cv.HETERO, cv.STANDARD
N, NEW, MOVED = 100, "dermamnist_c", (("cifar100", H[0], 3e-06, (45.0, 40.0, 38.0)),
                                  ("eurosat", H[11], 3e-04, (91.0, 80.0, 40.0)))
SCRIPT = va.CODE["scripts/c5_vision.py"]


def put(root: Path, g: str, t: str, m: str, s: int, lr: float, right: int, head: str) -> Path:
    js = root / g / t / m / f"seed{s}.json"
    js.parent.mkdir(parents=True, exist_ok=True)
    y = np.zeros(N, int)
    p = (np.arange(N) >= right).astype(int)
    np.savez(js.with_suffix(".npz"), val_preds=p, val_labels=y, test_preds=p, test_labels=y)
    acc = 100.0 * float((p == y).mean())
    js.write_text(json.dumps({
        "regime": g, "target": t, "model": m, "seed": s, "lr": lr, "val_acc_pts": acc, "test_acc_pts": acc,
        "n_val": N, "n_test": N, "preds_md5": pb.md5(js.with_suffix(".npz")), "script_md5": SCRIPT,
        "trainable_params": 5 if g == "block" else 9, "total_params": 9, "nonfinite_losses": 0,
        "frozen_checked": 3 if g == "block" else 0, "init_val_acc_pts": 60.0, "ref_val_acc_pts": 60.0,
        "readout_md5": head}))
    return js


def right(g: str, t: str, m: str, s: int, again: bool = False) -> int:
    i = (*H, *S).index(m)
    return 20 + 3 * ((i * (5 if g == "block" else 7) + 4 * (t == "eurosat") + 2 * again) % 23) + cv.SEEDS.index(s)


def rows_to(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(["\t".join(rows[0]), *("\t".join(r.values()) for r in rows)]) + "\n")


def world(d: Path) -> list[str]:
    argv = tx.build(d, (NEW,))
    tx.go(argv, d / "one", "cifar100", "pets", "bloodmnist", NEW)
    final = pb.read_tsv(str(d / "one_gold.tsv"))
    for r in final:
        for t, m, lr, golds in MOVED:
            if (r["target"], r["model"]) == (t, m):
                r |= {"lr": f"{lr:g}", "gold_mean": repr(sum(golds) / 3), "below_ref": str(int(
                    sum(golds) < 3 * float(r["ref_test"]))),
                      **{f"gold_seed{s}": repr(x) for s, x in zip(cv.SEEDS, golds, strict=True)}}
    rows_to(d / "final.tsv", final)
    recorded = {(r["target"], r["model"]): float(r["lr"]) for r in pb.read_tsv(str(d / "rec_gold.tsv"))}
    heads = {t: {} for t in (*cv.TARGETS, NEW)}
    for t in heads:
        for m in (*H, *S):
            heads[t][m] = f"h-{t}-{m}"
    for name, t_, ms in (("c5ro/readout_log.jsonl", c5a.TARGETS, H), ("refits/refit_standard.jsonl", cv.TARGETS, S),
                         ("refits/refit_hetero.jsonl", ("pets", "bloodmnist"), H),
                         (f"fz/readouts/{NEW}/readout_log_standard.jsonl", (NEW,), S),
                         (f"fz/readouts/{NEW}/readout_log_hetero.jsonl", (NEW,), H)):
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text("".join(json.dumps({"target": t, "model": m, "md5": heads[t][m]}) + "\n"
                                      for t in t_ for m in ms))
    for g in c5a.RUN_REGIMES:
        for t in c5a.TARGETS:
            for m in H:
                for s in cv.SEEDS:
                    put(d / "c5runs", g, t, m, s, recorded[(t, m)], right(g, t, m, s), heads[t][m])
    frozen = cv.load_frozen(d / "frozen", False)
    old = c5a.load_c5(d / "c5runs", recorded, {(t, m): h for t, x in heads.items() for m, h in x.items()}, SCRIPT)
    rows_to(d / "table.tsv", [{k: str(v) for k, v in r.items()} for r in c5a.tsv_rows(
        va.adaptation(frozen, va.gold_table(d / "rec_gold.tsv"), old)[1])])
    with contextlib.redirect_stdout(io.StringIO()):
        ad.main(["cases", "--final-gold", str(d / "final.tsv"), "--gold", str(d / "rec_gold.tsv"), "--out",
                 str(d / "cases.tsv"), "--no-pin"])
    for r in pb.read_tsv(str(d / "cases.tsv")):
        if r["runs_from"] == "new":
            g, t, m = r["regime"], r["target"], r["model"]
            for s in cv.SEEDS:
                put(d / "adapt", g, t, m, s, float(r["lr"]), right(g, t, m, s, True),
                    heads[t][m] if g == "lpft" else "")
    return ["--final-gold", str(d / "final.tsv"), "--gold", str(d / "rec_gold.tsv"), "--c6-frozen",
            str(d / "frozen"), "--frozen", str(d / "fz"), "--c5-runs", str(d / "c5runs"), "--c5-readouts",
            str(d / "c5ro"), "--c5-table", str(d / "table.tsv"), "--refits", str(d / "refits"), "--runs",
            str(d / "adapt"), "--no-pin"]


def run(argv: list[str], out: Path) -> str:
    with contextlib.redirect_stdout(io.StringIO()):
        va.main([*argv, "--out", str(out)])
    return Path(f"{out}.md").read_text()


def frozen_rows(d: Path, z: str, t: str) -> dict:
    p = d / "fz" / f"c6x_frozen_{z}_{t}.tsv" if t == NEW else d / "frozen" / f"c6_frozen_{z}_{t}.tsv"
    return {r["model"]: r for r in pb.read_tsv(str(p))}


def rho(a: list[float], b: list[float]) -> float:
    return float(spearmanr(a, b).statistic)


def test_3a_and_3b_equal_a_plain_recount() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        text = run(world(d), d / "out")
        final = {(r["zoo"], r["target"], r["model"]): r for r in pb.read_tsv(str(d / "final.tsv"))}
        cases = [r for r in pb.read_tsv(str(d / "cases.tsv")) if r["part"] == "3a"]
        got = pb.read_tsv(str(d / "out_3a.tsv"))
        assert {r["runs_from"] for r in cases} == {"new", "3b", "14.18", "not run"}, "the world is too small"
        assert [(r["target"], r["model"], r["runs"]) for r in got] == [
            (r["target"], r["model"], r["runs_from"]) for r in cases]
        assert len(cases) == sum(r["below_ref"] == "1" for r in final.values())
        better, new = 0, {}
        for r in got:
            z, t, m = r["zoo"], r["target"], r["model"]
            ref = float(frozen_rows(d, z, t)[m]["ref_test_acc_pts"])
            assert float(r["reference"]) == ref and float(r["fine_tuned"]) == float(final[(z, t, m)]["gold_mean"])
            if r["runs"] == "not run":
                assert (r["lpft"], r["reached"]) == ("nan", ""), r
                continue
            hit = sum(right("lpft", t, m, s, r["runs"] != "14.18") for s in cv.SEEDS)
            assert abs(float(r["lpft"]) - hit / 3) < 1e-9, r
            assert r["reached"] == ("yes" if hit >= 3 * ref else "no"), r
            better += hit >= 3 * ref
            new[(z, t, m)] = hit / 3
        assert 0 < better < len(new)
        assert f"with LP-FT runs: {len(new)}; beyond the cap, not run: {len(cases) - len(new)}." in text
        assert f"the reference or more on {better} of {len(new)}," in text
        part = text.split("cases replaced |")[1].split("## Experiment 3b")[0]
        lines = [[c.strip() for c in x.strip("|").split("|")] for x in part.splitlines() if x.startswith("| ")]
        assert len(lines) == 2 * len({k[:2] for k in new})
        for z, t, e, k, before, after in lines:
            ms, fr = cv.ZOOS[z], frozen_rows(d, z, t)
            score = [float(fr[m][e]) for m in ms]
            ref = [float(fr[m]["ref_test_acc_pts"]) for m in ms]
            gold = [float(final[(z, t, m)]["gold_mean"]) for m in ms]
            swapped = [new.get((z, t, m), x) for m, x in zip(ms, gold, strict=True)]
            assert int(k) == sum(key[:2] == (z, t) for key in new)
            assert abs(float(before) - (rho(score, ref) - rho(score, gold))) < 6e-5
            assert abs(float(after) - (rho(score, ref) - rho(score, swapped))) < 6e-5
        table = {(r["target"], r["regime"], r["gold"]): r for r in pb.read_tsv(str(d / "out_3b.tsv"))}
        moved = {x[:2] for x in MOVED}
        for t in c5a.TARGETS:
            fr = frozen_rows(d, "hetero", t)
            ref = [float(fr[m]["ref_test_acc_pts"]) for m in H]
            for s in cv.SEEDS:
                for g in c5a.RUN_REGIMES:
                    acc = [right(g, t, m, s, (t, m) in moved) for m in H]
                    assert abs(float(table[(t, g, str(s))]["rho_ref"]) - rho(ref, acc)) < 1e-9
                acc = [float(final[("hetero", t, m)][f"gold_seed{s}"]) for m in H]
                score = [float(fr[m]["logme"]) for m in H]
                assert abs(float(table[(t, "full", str(s))]["logme_gap"])
                           - (rho(score, ref) - rho(score, acc))) < 1e-9
        assert (f"with a changed rate: 2 (cifar100 {H[0]} 1e-05 to 3e-06, eurosat {H[11]} 3e-05 to "
                "0.0003)") in text
        assert "runs of 14.18 read: 144, kept at an unchanged rate: 132." in text
        assert "- C5 vision runs: 144;" in text and "—" not in text


def test_wrong_runs_and_tables_stop() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        argv = world(d)
        go = [*argv, "--out", str(d / "bad")]
        t, m = MOVED[0][:2]
        first = d / "adapt" / "block" / t / m / "seed1.json"
        keep = first.read_text()
        rec = json.loads(keep)
        for change, what in (({"lr": 1e-05}, "expected"), ({"script_md5": "x"}, "expected"),
                             ({"preds_md5": "x"}, "md5 differs"), ({"test_acc_pts": 1.0}, "accuracy or count"),
                             ({"trainable_params": 9}, "trains 9 of 9")):
            first.write_text(json.dumps(rec | change))
            assert what in aborts(va.main, go), change
        first.write_text(keep)
        lpft = d / "adapt" / "lpft" / t / m / "seed1.json"
        kept = lpft.read_text()
        lpft.write_text(json.dumps(json.loads(kept) | {"readout_md5": "x"}))
        assert "expected" in aborts(va.main, go)
        lpft.write_text(kept)
        put(d / "adapt", "block", "pets", H[1], 42, 1e-05, 50, "")
        assert "2 files that no case asks for" in aborts(va.main, go)
        for p in (d / "adapt" / "block" / "pets").rglob("seed42.*"):
            p.unlink()
        table = d / "table.tsv"
        rows = pb.read_tsv(str(table))
        rows_to(table, [rows[0] | {"logme_gap": repr(float(rows[0]["logme_gap"]) + 1e-6)}, *rows[1:]])
        assert "1 values of 14.18 are not reproduced" in aborts(va.main, go)
        rows_to(table, rows)
        final = d / "final.tsv"
        rows, text = pb.read_tsv(str(final)), final.read_text()
        flag = str(1 - int(rows[0]["below_ref"]))
        for change in ({"ref_test": repr(float(rows[0]["ref_test"]) + 1)}, {"below_ref": flag}):
            rows_to(final, [rows[0] | change, *rows[1:]])
            assert "the frozen table has" in aborts(va.main, go), change
        final.write_text(text)
        fz = d / "fz" / f"c6x_frozen_hetero_{NEW}.tsv"
        text, rows = fz.read_text(), pb.read_tsv(str(fz))
        rows_to(fz, [rows[0] | {"ref_test_acc_pts": "1"}, *rows[1:]])
        assert "the frozen table has" in aborts(va.main, go)
        fz.write_text(text)
        assert not list(d.glob("bad*"))
        first.write_text(json.dumps(rec | {"nonfinite_losses": 77}))
        text = run(argv, d / "bad")
        assert f"with a non-finite loss: 1 (block {t} {m} 1 (77)); runs of 14.18" in text, text[:900]
        assert "exists" in aborts(va.main, go)


def test_a_final_gold_without_cases_gives_a_full_report() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        argv = world(d)
        shutil.rmtree(d / "adapt")
        rates = {(r["target"], r["model"]): r["lr"] for r in pb.read_tsv(str(d / "rec_gold.tsv"))}
        rows = pb.read_tsv(str(d / "final.tsv"))
        for r in rows:
            r["lr"] = rates.get((r["target"], r["model"]), r["lr"])
            if float(r["gold_mean"]) < float(r["ref_test"]):
                r |= {k: r["ref_test"] for k in r if k.startswith("gold_")} | {"below_ref": "0"}
                r["gold_mean"] = repr(float(r["ref_test"]) - 1e-13)
        rows_to(d / "final.tsv", rows)
        text = run(argv, d / "out")
        assert "reference: 0; with LP-FT runs: 0; beyond the cap, not run: 0." in text
        assert "with a changed rate: 0. F is" in text and "New runs: 0, with a non-finite loss: 0; " in text
        assert "runs of 14.18 read: 144, kept at an unchanged rate: 144." in text
        assert pb.read_tsv(str(d / "out_3a.tsv")) == []
        was, now = (pb.read_tsv(str(d / x)) for x in ("table.tsv", "out_3b.tsv"))
        assert len(was) == len(now) and [r["rho_ref"] for r in now if r["regime"] != "full"] == [
            r["rho_ref"] for r in was if r["regime"] != "full"]


def test_pins_match_the_files() -> None:
    for rel, want in va.CODE.items():
        assert pb.md5(cv.REPO / rel) == want, rel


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
