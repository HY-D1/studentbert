from __future__ import annotations

import contextlib
import csv
import io
import math
import shutil
import tempfile
from pathlib import Path

from scipy.stats import spearmanr, weightedtau

from analysis import paperB_c6_vision as c6
from analysis import paperB_e1_partb as e1
from scripts.c6_extract import STANDARD
from scripts.c6_finetune import SEEDS

REPO = Path(__file__).resolve().parents[1]
MULT = {v: k for k, v in enumerate(e1.VARIANTS, start=1)}


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def aborts(fn, *a) -> str:
    try:
        quiet(fn, *a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def write_tsv(p: Path, rows: list[dict]) -> None:
    with p.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score(v: str, i: int, ti: int) -> float:
    if v == "parc_repo":
        return score("parc_ours", i, ti) * 100 + 7 * i
    return float((i * (MULT[v] + 2)) % 11) + 0.01 * ti + 0.001 * i


def build(root: Path, bad: tuple = ()) -> Path:
    repo = root / "repo"
    for rel in (e1.PUBLISHED_ACC[0], e1.PUBLISHED_TAUW[0]):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, repo / rel)
    gold = []
    for z, ms in c6.ZOOS.items():
        for ti, t in enumerate(c6.TARGETS):
            for i, m in enumerate(ms):
                g = {s: 50 + (i * 3 + j + ti) % len(ms) for j, s in enumerate(SEEDS)}
                gold.append({"zoo": z, "target": t, "model": m,
                             "gold_mean": sum(g.values()) / len(g),
                             **{f"gold_seed{s}": x for s, x in g.items()}})
    write_tsv(root / "gold.tsv", gold)
    sc = root / "scores"
    sc.mkdir()
    for v in e1.VARIANTS:
        rows = []
        for ti, t in enumerate(e1.TARGETS):
            for i, m in enumerate(STANDARD):
                fail = (t, m, v) in bad
                rows.append({"target": t, "model": m, "variant": v,
                             "score": "nan" if fail else repr(score(v, i, ti)),
                             "status": "error: x" if fail else "ok", "seconds": "1.0",
                             "n_train": 100, "features_md5": f"f{t}{m}", "info": "{}"})
        write_tsv(sc / f"e1_{v}.tsv", rows)
    return root


def run(root: Path, out: str = "out") -> tuple[str, list[dict]]:
    quiet(e1.main, ["--scores", str(root / "scores"), "--gold", str(root / "gold.tsv"),
                    "--repo", str(root / "repo"), "--out", str(root / out), "--no-pin"])
    rows = list(csv.DictReader((root / f"{out}.tsv").open(), delimiter="\t"))
    return (root / f"{out}.md").read_text(), rows


def test_weighted_tau_outcomes_1_and_2() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = build(Path(d))
        _, rows = run(root)
        acc = e1.c7.tsv(root / "repo" / e1.PUBLISHED_ACC[0])
        gold = e1.c7.load_gold(root / "gold.tsv", False)
        for ti, t in enumerate(e1.TARGETS):
            g = {r["model"]: float(r["acc_pts"]) for r in acc if r["target"] == t}
            g6 = {m: gold[("standard", t, m)]["mean"] for m in STANDARD}
            for v in e1.VARIANTS:
                sc = {m: score(v, STANDARD.index(m), ti) for m in STANDARD}
                ms = sorted(g)
                want1 = weightedtau([sc[m] for m in ms], [g[m] for m in ms])[0]
                ms6 = sorted(g6)
                want2 = weightedtau([sc[m] for m in ms6], [g6[m] for m in ms6])[0]
                got1 = {float(r["value"]) for r in rows
                        if (r["outcome"], r["target"], r["variant"]) == ("1", t, v)}
                got2 = [float(r["value"]) for r in rows
                        if (r["outcome"], r["target"], r["variant"]) == ("2", t, v)]
                assert got1 == {want1} and got2 == [want2], (t, v)
                n1 = {r["n"] for r in rows if (r["outcome"], r["target"], r["variant"])
                      == ("1", t, v)}
                assert n1 == {str(len(g))} and len(g) == 9


def test_within_margin_and_pair_reading() -> None:
    pub = [{"estimator": "nleep", "target": t, "tau_w": x, "paper": "P"}
           for t, x in (("cifar100", "0.5"), ("pets", "0.5"))]
    o1 = {("cifar100", v): (9, 0.55) for v in e1.VARIANTS} | {
        ("pets", v): (9, 0.45) for v in e1.VARIANTS}
    o1[("pets", "nleep_ours_pub")] = (9, 0.38)
    vd = e1.verdicts(o1, pub)
    assert vd[("nleep_repo", "P")]["within"] is True
    assert vd[("nleep_ours_pub", "P")]["within"] is False
    assert math.isclose(vd[("nleep_ours_pub", "P")]["diff"]["pets"], -0.12)
    assert ("parc_ours", "P") not in vd
    assert "our settings or implementation differ" in e1.pair_reading(
        vd, "nleep_ours_pub", "nleep_repo", "P")
    o1[("pets", "nleep_repo")] = (9, 0.2)
    assert "inputs or golds" in e1.pair_reading(e1.verdicts(o1, pub), "nleep_ours_pub",
                                                 "nleep_repo", "P")
    o1[("pets", "nleep_repo")] = o1[("pets", "nleep_ours_pub")] = (9, 0.45)
    assert "no sign" in e1.pair_reading(e1.verdicts(o1, pub), "nleep_ours_pub", "nleep_repo", "P")
    o1[("pets", "nleep_repo")] = (9, 0.2)
    assert "does not cover" in e1.pair_reading(e1.verdicts(o1, pub), "nleep_ours_pub",
                                               "nleep_repo", "P")


def test_outcome_3_agreement() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, rows = run(build(Path(d)))
        for ti, t in enumerate(e1.TARGETS):
            a = [score("nleep_ours_pub", i, ti) for i in range(len(STANDARD))]
            b = [score("nleep_repo", i, ti) for i in range(len(STANDARD))]
            got = [float(r["value"]) for r in rows if (r["outcome"], r["target"], r["variant"])
                   == ("3", t, "nleep_ours_pub vs nleep_repo")]
            assert len(got) == 1 and math.isclose(got[0], spearmanr(a, b)[0], abs_tol=1e-12)
            diff = max(abs(score("parc_ours", i, ti) - score("parc_repo", i, ti) / 100)
                       for i in range(len(STANDARD)))
            got = [float(r["value"]) for r in rows if (r["outcome"], r["target"], r["variant"])
                   == ("3", t, "parc_absdiff")]
            assert got == [diff] and math.isclose(diff, 0.07 * (len(STANDARD) - 1))


def test_unscorable_variant_left_out_of_its_target() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = build(Path(d), bad=(("cifar100", "resnet34", "nleep_repo"),))
        md, rows = run(root)
        assert not any(r["variant"] == "nleep_repo" and r["target"] == "cifar100" for r in rows)
        assert any(r["variant"] == "nleep_repo" and r["target"] == "pets" for r in rows)
        assert "cifar100 nleep_repo: resnet34 (error: x) (left out of cifar100)" in md
        assert "nleep_repo vs Shao et al. 2022" in md and "not scorable on a target" in md
        assert not any(r["outcome"] == "3" and r["target"] == "cifar100"
                       and "nleep_repo" in r["variant"] for r in rows)
        assert chr(0x2014) not in md


def test_input_and_overwrite_stops() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = build(Path(d))
        run(root)
        assert "exists" in aborts(run, root)
        f = root / "scores" / "e1_parc_ours.tsv"
        text = f.read_text()
        f.write_text("\n".join(text.splitlines()[:-1]) + "\n")
        assert "full grid" in aborts(run, root, "o2")
        f.write_text(text)
        shutil.copy(f, root / "scores" / "e1_parc_ours_again.tsv")
        assert "in both" in aborts(run, root, "o3")
        (root / "scores" / "e1_parc_ours_again.tsv").unlink()
        f.write_text(text.replace("fcifar100resnet50", "fother", 1))
        assert "features md5" in aborts(run, root, "o4")


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as ex:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {ex!r}")
    print(f"{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
