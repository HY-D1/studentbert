from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import paperB_c6_final_gold as fg
from analysis import paperB_c6_posthoc as ph
from analysis import paperB_c6_vision as cv
from analysis import paperB_c7_estimators as c7
from analysis import paperB_e1_partb as e1
from analysis import paperB_stats_new as ps
from scripts import c6x_parc_scaled as sc
from scripts import e1_score
from src.estimators.parc import parc
from src.estimators.parc_scaled import parc_scaled
from tests import test_e1_score as ts
from tests import test_paperB_c7_estimators as t7
from tests import test_paperB_e1_partb as t1
from tests import test_paperB_stats_new as t5

aborts, H, S = t7.aborts, cv.HETERO, cv.STANDARD
MOVED = {("standard", "pets", S[0]): ("0.00003", (91.0, 90.5, 90.0)),
         ("hetero", "eurosat", H[0]): ("0.000003", (88.0, 89.0, 87.0)),
         ("hetero", "cifar100", H[7]): ("0.0001", (30.0, 40.0, 50.0))}


def quiet(fn, argv: list[str]) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        fn(argv)


def recorded_runs(d: Path, gold: Path, table: Path, kt: dict, repo19: Path) -> dict[str, Path]:
    quiet(c7.main, ["--frozen", str(d / "frozen"), "--c6-table", str(table), "--gold", str(gold), "--scores",
                    str(d / "scores"), "--lead-logs", str(d / "logs"), "--out", f"{gold}_c7", "--repo",
                    str(d / "repo"), "--no-pin"])
    quiet(e1.main, ["--scores", str(d / "e1" / "scores"), "--gold", str(gold), "--repo", str(repo19), "--out",
                    f"{gold}_e1", "--no-pin"])
    quiet(ps.main, ["--c6-gold", str(gold), "--c6-table", str(table), *kt, "--out", f"{gold}_ps", "--no-pin"])
    return {"14.14": table, "14.15": Path(f"{gold}_c7.tsv"), "14.19": Path(f"{gold}_e1.tsv"),
            "14.20": Path(f"{gold}_ps.tsv")}


def c6_table(d: Path, gold: Path, table: Path) -> None:
    frozen, g = cv.load_frozen(d / "frozen", False), c7.load_gold(gold, False)
    t7.write_tsv(table, [{"zoo": z, "target": t, "gold": s, **cv.outcomes(
        frozen[(z, t)], c7.gold_of(g, z, t, s), "x")} for z in cv.ZOOS for t in cv.TARGETS for s in cv.GOLDS])


def world(d: Path) -> tuple[list[str], dict, dict]:
    t7.build(d)
    t1.build(d / "e1") if (d / "e1").mkdir() is None else None
    (d / "kt").mkdir()
    files = t5.build(d / "kt")["files"]
    kt = [x for k in ("c4_values", "c4_rankings", "c5_runs", "c5_targets")
          for x in (f"--{k.replace('_', '-')}", str(files[k]))]
    for rel in (*(x[0] for x in (e1.PUBLISHED_ACC, e1.PUBLISHED_TAUW)), c7.PUBLISHED_TAUW):
        (d / "repo" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(cv.REPO / rel, d / "repo" / rel)
    old = recorded_runs(d, d / "gold.tsv", d / "table.tsv", kt, d / "repo")
    rows = c7.tsv(d / "gold.tsv")
    for r in rows:
        if (k := (r["zoo"], r["target"], r["model"])) in MOVED:
            lr, golds = MOVED[k]
            r |= {"lr": lr, "edge": "0", "gold_mean": repr(sum(golds) / 3),
                  **{f"gold_seed{s}": repr(x) for s, x in zip(cv.SEEDS, golds, strict=True)}}
    t7.write_tsv(d / "new_gold.tsv", rows)
    c6_table(d, d / "new_gold.tsv", d / "new_table.tsv")
    new = recorded_runs(d, d / "new_gold.tsv", d / "new_table.tsv", kt, d / "repo")
    t7.write_tsv(d / "final.tsv", [{**r, "ref_test": "50.0", "below_ref": "0"} for r in rows])
    t7.write_tsv(d / "scaled.tsv", [
        {"target": t, "model": m, "variant": v, "score": repr(t1.score("parc_ours", i, ti) if v == "parc_ours"
                                                              else scaled(i, ti)),
         "status": "ok", "features_md5": f"f{t}{m}"} for ti, t in enumerate(e1.TARGETS)
        for i, m in enumerate(S) for v in ("parc_ours", fg.SCALED)])
    return ["--final-gold", str(d / "final.tsv"), "--gold", str(d / "gold.tsv"), "--c6-table",
            str(d / "table.tsv"), "--frozen", str(d / "frozen"), "--c7-scores", str(d / "scores"), "--c7-table",
            str(old["14.15"]), "--e1-scores", str(d / "e1" / "scores"), "--e1-table", str(old["14.19"]),
            "--parc-scaled", str(d / "scaled.tsv"), "--stats-table", str(old["14.20"]), "--repo", str(d / "repo"),
            "--no-pin"], old, new


def scaled(i: int, ti: int) -> float:
    return float((i * 4 + ti) % 11) + 0.001 * i


def run(argv: list[str], out: Path) -> str:
    quiet(fg.main, [*argv, "--out", str(out)])
    return Path(f"{out}.md").read_text()


def test_both_golds_equal_the_recorded_scripts() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        argv, old, new = world(d)
        text = run(argv, d / "out")
        got = {(r["section"], r["row"], r["quantity"]): r for r in c7.tsv(d / "out.tsv")}
        changed = 0
        for s in old:
            for col, files in (("recorded_gold", old), ("final_gold", new)):
                rows = [r for r in c7.tsv(files[s]) if s != "14.20" or r["result"] == "C6"]
                want = fg.flat(s, rows)
                have = {k: r[col] for k, r in got.items() if k[0] == s and fg.SCALED not in k[1]}
                assert want.keys() == have.keys(), (s, col, sorted(want.keys() ^ have.keys())[:3])
                assert all(fg.same(have[k], want[k]) for k in want), (s, col)
            n = sum(r["recorded_gold"] != r["final_gold"] for k, r in got.items() if k[0] == s)
            assert n, s
            changed += n
        assert changed < len(got)
        for s, name in (("14.15", "_c7_report.md"), ("14.20", "_ps_report.md")):
            lines = {x.lstrip("#") for x in Path(f"{d / 'new_gold.tsv'}{name}").read_text().splitlines()
                     if x.startswith("|") and (s == "14.15" or "| standard |" in x or "| hetero |" in x)}
            part = text.split(f"## {s} on")[1].split("\n## 14.")[0]
            mine = {x for x in part.splitlines() if x.startswith("|")}
            assert len(lines & mine) >= 40, (s, len(lines & mine))
        z, t, m = next(iter(MOVED))
        assert "Cases with another rate than in the recorded gold: 3 of 92" in text
        assert f"{z} {t} {m} 0.0003 to 3e-05" in text and "—" not in text
        for v in ("parc_ours", fg.SCALED):
            for gold, col in (("gold.tsv", "recorded_gold"), ("new_gold.tsv", "final_gold")):
                g = c7.gold_of(c7.load_gold(d / gold, False), "standard", "pets", "mean")
                fn = (lambda i: scaled(i, 1)) if v == fg.SCALED else (lambda i: t1.score("parc_ours", i, 1))
                want = c7.tau_w({m: fn(i) for i, m in enumerate(S)}, g)
                assert fg.same(got[("14.19", f"2 pets {v}", "value")][col], repr(want)), (v, col)
        assert text.count(f"- {fg.SCALED} against ") == len({r["paper"] for r in c7.tsv(
            cv.REPO / e1.PUBLISHED_TAUW[0]) if r["estimator"] == "parc"})


def table_lines(text: str) -> list[str]:
    return [x for x in text.splitlines() if x.startswith("|")]


def test_the_14_14_tables_equal_the_recorded_scripts_line_by_line() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        argv = world(d)[0]
        text = run(argv, d / "out")
        part = text.split("## 14.14 on the final gold")[1].split("\n## 14.15")[0]
        main_part, post_part = part.split("### Post-hoc diagnostics")
        frozen, g = cv.load_frozen(d / "frozen", False), c7.load_gold(d / "new_gold.tsv", False)
        res = {(z, t, s): cv.outcomes(frozen[(z, t)], c7.gold_of(g, z, t, s), "x")
               for z in cv.ZOOS for t in cv.TARGETS for s in cv.GOLDS}
        rates = {k: {**v, "lr": 1e-4, "edge": False} for k, v in g.items()}
        pub = cv.published_tau(cv.load_published(d / "repo" / c7.PUBLISHED_ACC, False), g)
        want = "\n".join(cv.report({}, frozen, rates, res, cv.comparisons(res), pub, {}))
        want = table_lines("## Outcome 1." + want.split("## Outcome 1.")[1])
        assert len(want) > 60 and table_lines(main_part.split("### Outcome 1.")[1]) == want
        rows = c7.tsv(d / "new_gold.tsv")
        for r in rows:
            r["gold_mean"] = repr(sum(float(r[f"gold_seed{s}"]) for s in cv.SEEDS) / 3)
        t7.write_tsv(d / "ph_gold.tsv", rows)
        quiet(ph.main, ["--gold", str(d / "ph_gold.tsv"), "--frozen", str(d / "frozen"), "--out",
                        str(d / "ph.md"), "--no-pin"])
        want = [x.lstrip("#") for x in (d / "ph.md").read_text().split("## 1.")[1].splitlines()]
        got = [x.lstrip("#") for x in post_part.split("## 1.")[1].rstrip().splitlines()]
        assert got == want and any(x.startswith("Models below their frozen") for x in got)
        z, t, m = next(iter(MOVED))
        ref = frozen[(z, t)][m]["ref"]
        edit(d / "final.tsv", lambda rows: next(r for r in rows if (r["zoo"], r["target"], r["model"]) == (
            z, t, m)).update({"gold_mean": repr(ref - 1e-13), **{f"gold_seed{s}": repr(ref) for s in cv.SEEDS}}))
        text = run(argv, d / "tie").split("3. Fine-tuned gold below")[1]
        assert f"| {z} | {t} | none |" in text.split("4. Estimation part")[0]


def test_an_exact_tie_with_the_reference_is_not_below() -> None:
    n, cell = 3669, ("standard", "pets")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        t7.build(d)
        frozen, gold = cv.load_frozen(d / "frozen", False), c7.load_gold(d / "gold.tsv", False)
        for i, less in ((2, 100 / (3 * n)), (3, 1e-13), (4, 0.0)):
            ref = 100.0 * (3300 + i) / n
            frozen[cell][S[i]]["ref"] = ref
            gold[(*cell, S[i])] = {"mean": ref - less, **dict.fromkeys(cv.SEEDS, ref)}
            assert (ref - less < ref) == (i < 4)

        def row(lines: list[str]) -> str:
            return next(x for x in "\n".join(lines).split("3. Fine-tuned")[1].splitlines()
                        if x.startswith("| standard | pets |"))

        old, new = row(ph.report(frozen, gold, {})), row(fg.posthoc(frozen, gold))
        assert [f"{S[i]} " in old for i in (2, 3, 4)] == [True, True, False]
        assert [f"{S[i]} " in new for i in (2, 3, 4)] == [True, False, False]


def test_count_based_means_are_accepted() -> None:
    n, differ = 3669, 0
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        rows, recorded, rates = [], {}, {}
        for z, ms in cv.ZOOS.items():
            for t in cv.TARGETS:
                for i, m in enumerate(ms):
                    hits = [3000 + 37 * i + k for k in range(3)]
                    seeds = {s: 100.0 * (h / n) for s, h in zip(cv.SEEDS, hits, strict=True)}
                    recorded[(z, t, m)] = {"mean": sum(seeds.values()) / 3, **seeds}
                    rates[(z, t, m)] = 1e-4
                    mean = 100 * sum(hits) / (3 * n)
                    differ += mean != recorded[(z, t, m)]["mean"]
                    rows.append({"zoo": z, "target": t, "model": m, "lr": "0.0001", "edge": "0",
                                 "gold_mean": repr(mean), "ref_test": "50.0", "below_ref": "0",
                                 **{f"gold_seed{s}": repr(x) for s, x in seeds.items()}})
        t7.write_tsv(d / "final.tsv", rows)
        assert differ, "the example needs means that differ in the last digit"
        got = fg.final_gold(d / "final.tsv", recorded, rates)
        assert len(got) == 92 and got[("standard", "pets", S[0])]["lr"] == 1e-4


def edit(path: Path, change) -> str:
    keep = path.read_text()
    rows = c7.tsv(path)
    change(rows)
    t7.write_tsv(path, rows)
    return keep


def test_changed_inputs_stop() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        argv, old, _ = world(d)
        go = [*argv, "--out", str(d / "bad")]

        def bump(i: int, key: str, by: float):
            return lambda rows: rows[i].update({key: repr(float(rows[i][key]) + by)})

        for path, change, what in (
                (old["14.15"], bump(3, "tau_w", 1e-6), "1 values of 14.15 are not reproduced"),
                (old["14.19"], bump(0, "value", 1e-6), "1 values of 14.19 are not reproduced"),
                (old["14.20"], lambda rows: rows.pop(), "values of 14.20 are not reproduced"),
                (d / "table.tsv", bump(0, "rho_ref", 1e-6), "not reproduced"),
                (d / "final.tsv", bump(1, "gold_seed42", 0.5), "gold_mean is not the mean"),
                (d / "final.tsv", lambda rows: rows[1].update(
                    {k: repr(float(rows[1][k]) + 1) for k in rows[1] if k.startswith("gold_")}),
                 "at an unchanged rate"),
                (d / "scaled.tsv", bump(0, "score", 1e-6), "parc_ours is"),
                (d / "scaled.tsv", lambda rows: rows[0].update({"features_md5": "x"}), "features differ"),
                (d / "scaled.tsv", lambda rows: rows[1].update({"status": "error: x"}), "is not one finished"),
                (d / "scaled.tsv", lambda rows: rows.pop(), "is not one finished")):
            keep = edit(path, change)
            assert what in aborts(fg.main, go), (path.name, what)
            path.write_text(keep)
        assert not list(d.glob("bad*"))
        run(argv, d / "bad")
        assert "exists" in aborts(fg.main, go)


def test_scorer_calls_both_estimators() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        feats, splits = ts.fixture(d, targets=("pets",))
        before = e1_score.VARIANTS
        quiet(sc.main, ts.args(d, feats, splits, "r", "--targets", "pets", "--models", "resnet50"))
        got = {r["variant"]: r for r in ts.rows(d / "r.tsv")}
        with np.load(feats / "pets" / "resnet50.npz") as z:
            X, y = z["train_features"], z["train_labels"]
        assert set(got) == {"parc_ours", "parc_scaled"} and e1_score.VARIANTS == before
        assert float(got["parc_ours"]["score"]) == parc(X, y, seed=42)[0]
        assert float(got["parc_scaled"]["score"]) == parc_scaled(X, y, seed=42)[0]
        assert got["parc_scaled"]["score"] != got["parc_ours"]["score"]


def test_pins_match_the_files() -> None:
    for rel, want in {**fg.CODE, **sc.CODE}.items():
        assert cv.md5(cv.REPO / rel) == want, rel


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
