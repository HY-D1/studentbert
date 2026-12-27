from __future__ import annotations

import contextlib
import functools
import io
import json
import math
import shutil
import statistics as st
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from analysis import paperB_c3_layer_mean as c3
from analysis import paperB_c6_vision as cv
from analysis import paperB_seed_noise as sn
from analysis import paperB_vision_checks as vc
from tests.test_paperB_c3_layer_mean import (
    MODELS,
    SRC,
    aborts,
    ck_name,
    frozen_auc,
    kt_gold,
    nlp_gold,
    write_inputs,
    write_jsonl,
)
from tests.test_paperB_seed_noise import close, rho, vision_inputs, write

TARGETS = [*sn.OLD_TARGETS, *sn.NEW_TARGETS]
ACC = {m: 70.0 + (i * 7) % 11 for i, m in enumerate(cv.STANDARD)}
ACC[cv.STANDARD[1]] = ACC[max(ACC, key=ACC.get)]


def quiet(argv: list[str]) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        vc.main(argv)


def rows_of(p: Path) -> list[dict]:
    return vc.pb.read_tsv(str(p))


def frozen_rows(d: Path, z: str, t: str) -> dict:
    prefix = "c6" if t in sn.OLD_TARGETS else "c6x"
    return {r["model"]: r for r in rows_of(d / f"{prefix}_frozen_{z}_{t}.tsv")}


def golds(d: Path, z: str, t: str) -> dict:
    return {r["model"]: float(r["gold_mean"]) for r in rows_of(d / "final_gold.tsv")
            if (r["zoo"], r["target"]) == (z, t)}


def plain(d: Path, z: str, t: str, score, drop: str = "") -> dict | None:
    fr, gold = frozen_rows(d, z, t), golds(d, z, t)
    ms = [m for m in gold if m != drop]
    x = [score(m, fr[m]) for m in ms]
    if any(math.isnan(v) for v in (score(m, fr[m]) for m in gold)):
        return None
    y, ref = [gold[m] for m in ms], [float(fr[m]["ref_test_acc_pts"]) for m in ms]
    picks = [i for i, v in enumerate(x) if v == max(x)]
    return {"rho_frozen": rho(x, ref), "rho_tuned": rho(x, y), "gap": rho(x, ref) - rho(x, y),
            "top1": st.mean(int(y[i] == max(y)) for i in picks),
            "regret": st.mean(max(y) - y[i] for i in picks)}


def by_est(e: str):
    return lambda _m, row: float(row[e])


def table_rows(d: Path) -> list[dict]:
    out = []
    for z in cv.ZOOS:
        for t in sn.OLD_TARGETS:
            row = {"zoo": z, "target": t, "gold": "mean"}
            for e in vc.ESTS:
                p = plain(d, z, t, by_est(e))
                row |= {f"{e}_{k}": str(bool(v)) if k == "top1" else repr(v) for k, v in p.items()}
            out += [row, {**row, "gold": "42"}]
    return out


def vision_dir(d: Path) -> Path:
    vision_inputs(d)
    write(d / "table.tsv", table_rows(d))
    write(d / "imagenet.tsv", [{"model": m, "acc1": repr(x)} for m, x in ACC.items()])
    return d


def vision_args(d: Path, out: str = "v", new: tuple = sn.NEW_TARGETS) -> list[str]:
    return ["vision", "--c6-frozen", str(d), "--c6-gold", str(d / "old_gold.tsv"), "--c6-table",
            str(d / "table.tsv"), "--frozen", str(d), "--final-gold", str(d / "final_gold.tsv"),
            "--new-targets", *new, "--imagenet", str(d / "imagenet.tsv"), "--out", str(d / out),
            "--no-pin"]


@functools.cache
def vision_run() -> Path:
    d = vision_dir(Path(tempfile.mkdtemp()))
    quiet(vision_args(d))
    return d


@contextlib.contextmanager
def vision_copy():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "x"
        shutil.copytree(vision_run(), d, ignore=shutil.ignore_patterns("v*"))
        yield d


def test_4a_leave_one_out_against_plain_spearman() -> None:
    d = vision_run()
    rows = rows_of(d / "v_left_out.tsv")
    got = {(r["zoo"], r["estimator"], r["version"], r["left_out"], r["name"]): r for r in rows}
    assert len(got) == len(rows)
    for z, ms in cv.ZOOS.items():
        for e in vc.ESTS:
            for version, skip in (("all", ()), ("without BloodMNIST", ("bloodmnist",))):
                ts = [t for t in TARGETS if t not in skip and (z, t) != ("standard", "dtd")]
                gap = {t: plain(d, z, t, by_est(e))["gap"] for t in ts}
                key = (z, e, version)
                assert got[(*key, "none", "")]["targets"] == str(len(ts))
                assert close(float(got[(*key, "none", "")]["mean_gap"]), st.mean(gap.values()))
                assert {k[4] for k in got if k[:4] == (*key, "target")} == set(ts)
                for t in ts:
                    want = st.mean(v for k, v in gap.items() if k != t)
                    assert close(float(got[(*key, "target", t)]["mean_gap"]), want), (key, t)
                assert {k[4] for k in got if k[:4] == (*key, "model")} == set(ms)
                for m in (ms[0], ms[-1]):
                    want = st.mean(plain(d, z, t, by_est(e), drop=m)["gap"] for t in ts)
                    assert close(float(got[(*key, "model", m)]["mean_gap"]), want), (key, m)


def test_4a_report_names_the_extremes() -> None:
    d = vision_run()
    rows, rep = rows_of(d / "v_left_out.tsv"), (d / "v.md").read_text()
    lines = [x for x in rep.splitlines() if "| one target |" in x or "| one model |" in x]
    assert len(lines) == 2 * 2 * 2 * 2
    for x in lines:
        c = [y.strip() for y in x.strip("|").split("|")]
        v = {r["name"]: float(r["mean_gap"]) for r in rows
             if [r["zoo"], r["estimator"], f"{r['targets']}, {r['version']}", f"one {r['left_out']}"]
             == [c[0], c[1], c[2], c[4]]}
        for cell, pick in ((c[5], min), (c[6], max)):
            name = pick(v, key=v.get)
            assert name in cell and cell.startswith(vc.pb.q(v[name], "0.0001", True)), x
        full = vc.sign(float(next(
            r["mean_gap"] for r in rows if r["left_out"] == "none" and
            [r["zoo"], r["estimator"], f"{r['targets']}, {r['version']}"] == c[:3])))
        flips = [k for k, g in v.items() if vc.sign(g) != full]
        assert c[7] == (", ".join(flips) or "none"), x


def small(name: str, frozen: list, y: list, score: list) -> dict:
    raw = {e: [score] for e in vc.ESTS}
    ms = [f"m{i}" for i in range(len(y))]
    y2 = [[v, v + 0.1] for v in y]
    t = sn.from_seeds(name, y2, frozen, raw, models=ms)
    return {**t, "y": sn.np.array(y2), "raw": raw}


def test_4a_sign_change_and_ties() -> None:
    up, down = [1, 2, 3, 4, 5], [5, 4, 3, 2, 1]
    ts = [small("plus", up, down, up), small("minus", [2, 1, 3, 4, 5], up, up)]
    r = vc.leave_one_out(ts, "hscore")
    assert r["full"] > 0 and close(r["target"]["minus"], 2.0) and r["target"]["plus"] < 0
    L, _ = vc.part_4a({"standard": ts})
    line = next(x for x in L if "| hscore | 2, all |" in x and "one target" in x)
    assert line.endswith("| plus |") and "+2.0000 (minus)" in line, line
    assert [vc.sign(x) for x in (0.1, -0.1, 1e-13, -1e-13)] == [1, -1, 0, 0]
    assert vc.extreme({"a": 0.2, "b": 0.2 + 1e-14, "c": 0.5}, min) == "+0.2000 (a, b)"
    assert "leaving one out needs 2" in aborts(vc.leave_one_out, ts[:1], "hscore")


def test_4b_fixed_rankings_by_hand() -> None:
    d = vision_run()
    got = {(r["target"], r["ranking"]): r for r in rows_of(d / "v_fixed.tsv")}
    order = ("resnet152 densenet201 resnet101 densenet169 resnet50 densenet121 resnet34 googlenet "
             "inception_v3 mobilenet_v2 mnasnet1_0").split()
    assert set(order) == set(cv.STANDARD)
    scores = {"imagenet": lambda m, _r: ACC[m], "singh": lambda m, _r: 100 - order.index(m),
              **{e: by_est(e) for e in vc.ESTS}}
    assert len(got) == 7 * 2 + 6 * 2, "dtd is not defined for the estimators, fixed ranks keep it"
    want: dict = {}
    for k, f in scores.items():
        for t in TARGETS:
            w = plain(d, "standard", t, f)
            assert (w is None) == ((t, k) not in got), (t, k)
            if w:
                want[(t, k)] = w
                for x in vc.QUANTITIES:
                    assert close(float(got[(t, k)][x]), w[x], 1e-9), (t, k, x)
    means = {(r["ranking"], r["minus"], r["quantity"]): r for r in rows_of(d / "v_fixed_means.tsv")}
    for k in scores:
        mine = [w for (_, kk), w in want.items() if kk == k]
        for x in vc.QUANTITIES:
            r = means[(k, "", x)]
            assert r["units"] == str(len(mine)) and close(float(r["value"]),
                                                          st.mean(w[x] for w in mine), 1e-9)
    for k in ("imagenet", "singh"):
        for e in vc.ESTS:
            diff = [want[(t, k)]["rho_tuned"] - want[(t, e)]["rho_tuned"] for t in TARGETS[:6]]
            r = means[(k, e, "rho_tuned")]
            loo = [st.mean(x for j, x in enumerate(diff) if j != i) for i in range(6)]
            assert r["units"] == "6" and close(float(r["value"]), st.mean(diff))
            assert close(float(r["loo_lo"]), min(loo)) and close(float(r["loo_hi"]), max(loo))
            lo, hi, _ = vc.ps.iv.cluster_ci([{"group": t, "d": x} for t, x in
                                             zip(TARGETS[:6], diff, strict=True)], "d",
                                            lambda rs, key: st.mean(x[key] for x in rs))
            assert close(float(r["lo"]), lo, 1e-9) and close(float(r["hi"]), hi, 1e-9)
    rep = (d / "v.md").read_text()
    assert rep.count("score not defined") == 2 and "Evidence class: descriptive" in rep
    means_text = rep.split("Means over the targets.")[1].split("|")[0]
    assert "An interval that spans zero is inconclusive." in means_text


def test_4b_rank_one_tie_is_averaged() -> None:
    t = {"name": "t", "models": ["a", "b", "c"], "frozen": sn.np.array([1.0, 2.0, 3.0]),
         "means": sn.np.array([80.0, 90.0, 85.0])}
    r = vc.judged(t, {"a": 2.0, "b": 2.0, "c": 1.0}, "x")
    assert r["top1"] == 0.5 and r["regret"] == 5.0
    assert close(r["rho_tuned"], rho([2, 2, 1], [80, 90, 85]))
    assert "does not rank the models" in aborts(vc.judged, t, {"a": 1.0, "b": 2.0}, "x")
    assert "constant ranking" in aborts(vc.judged, t, dict.fromkeys("abc", 1.0), "x")
    s = {"lo": 0.1, "hi": 0.2}
    assert [vc.word(s), vc.word({"lo": -2, "hi": -1}), vc.word({"lo": -1, "hi": 0.0})] == [
        "above zero", "below zero", "inconclusive"]


def fake_torchvision(version: str, drop: str = "") -> SimpleNamespace:
    def weights(m: str) -> SimpleNamespace:
        metrics = {} if m == drop else {"ImageNet-1K": {"acc@1": ACC[m], "acc@5": 99.0}}
        w = type("W", (), {"meta": {"_metrics": metrics}, "__str__": lambda _s: f"{m}.V1"})()
        return SimpleNamespace(IMAGENET1K_V1=w)
    return SimpleNamespace(__version__=version, models=SimpleNamespace(get_model_weights=weights))


def test_imagenet_dump_and_version_stop() -> None:
    real = sys.modules.get("torchvision")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "imagenet"
            sys.modules["torchvision"] = fake_torchvision("0.21.0+cu121")
            assert "0.21.0" in aborts(vc.main, ["imagenet", "--out", str(out)])
            assert not out.with_suffix(".tsv").exists()
            sys.modules["torchvision"] = fake_torchvision("0.20.1+cu121")
            quiet(["imagenet", "--out", str(out)])
            path = str(out.with_suffix(".tsv"))
            assert vc.read_imagenet(path, False) == ACC
            assert {(r["torchvision"], r["weights"]) for r in rows_of(Path(path))} == {
                ("0.20.1", f"{m}.V1") for m in ACC}
            assert "exists; give a new --out" in aborts(vc.main, ["imagenet", "--out", str(out)])
            assert "expected" in aborts(vc.read_imagenet, path, True), "the table must be pinned"
            sys.modules["torchvision"] = fake_torchvision("0.20.1", drop="resnet50")
            try:
                quiet(["imagenet", "--out", str(Path(tmp) / "b")])
            except KeyError:
                pass
            else:
                raise AssertionError("a model without the metric must stop the dump")
    finally:
        if real is None:
            sys.modules.pop("torchvision", None)
        else:
            sys.modules["torchvision"] = real


def test_vision_broken_inputs() -> None:
    with vision_copy() as d:
        assert "repeats a target" in aborts(vc.main, vision_args(d, new=("dtd", "dtd")))
        assert "does not cover exactly" in aborts(vc.main, vision_args(d, new=("dtd",)))
        acc = rows_of(d / "imagenet.tsv")
        for bad in (acc[1:], [*acc, acc[0]], [{**acc[0], "acc1": "nan"}, *acc[1:]]):
            write(d / "imagenet.tsv", bad)
            assert "one accuracy for each" in aborts(vc.main, vision_args(d))
        write(d / "imagenet.tsv", acc)
        table = rows_of(d / "table.tsv")
        for k, v in (("logme_regret", "0.5"), ("hscore_rho_tuned", "0.123"), ("hscore_top1", None)):
            v = v or str(table[0][k] != "True")
            write(d / "table.tsv", [{**table[0], k: v}, *table[1:]])
            msg = aborts(vc.main, vision_args(d))
            assert "14.14 has" in msg and k.split("_", 1)[1] in msg, msg
        write(d / "table.tsv", table)
        gold = rows_of(d / "final_gold.tsv")
        near = {**gold[0], "model": gold[1]["model"],
                "gold_mean": repr(float(gold[0]["gold_mean"]) + 1e-12)}
        write(d / "final_gold.tsv", [gold[0], near, *gold[2:]])
        assert "asks for equal values" in aborts(vc.main, vision_args(d))
        same = {"standard": [{"name": "t", "means": sn.np.array([80.0, 81.0, 80.0])}]}
        assert vc.check_ties(same, "x") is None, "exactly equal golds are a tie, not a fault"
        write(d / "final_gold.tsv", gold[1:])
        assert "models differ from the zoo" in aborts(vc.main, vision_args(d))
        assert not (d / "v.md").exists(), "a stop leaves no report"


def cell_rows() -> list[dict]:
    rows = []
    for i, t in enumerate(c3.TARGETS):
        for readout in ("frozen_linear", "frozen_linear_skillbias"):
            for lam in ("0.0001", "0.01"):
                shift = 0.1 * (readout != "frozen_linear") + 0.02 * (lam == "0.01")
                rows.append({"target": t, "readout": readout, "lam": lam,
                             "hscore_rho_frozen": repr(0.8 - 0.03 * i - shift),
                             "hscore_rho_tuned": repr(0.5 - 0.1 * i),
                             "logme_rho_frozen": repr(0.2 + 0.05 * i - shift),
                             "logme_rho_tuned": repr(0.6 - 0.02 * i)})
    return rows


def readout_args(p: Path, out: Path) -> list[str]:
    return ["kt-readout", "--frozen-cells", str(p), "--out", str(out), "--no-pin"]


def test_4c_gaps_means_and_order() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write(d / "cells.tsv", cell_rows())
        quiet(readout_args(d / "cells.tsv", d / "r"))
        cells = {(r["target"], r["readout"], float(r["lam"])): r for r in cell_rows()}
        gaps: dict = {}
        for r in rows_of(d / "r_targets.tsv"):
            c = cells[(r["target"], r["readout"], float(r["lam"]))]
            e = r["estimator"]
            want = float(c[f"{e}_rho_frozen"]) - float(c[f"{e}_rho_tuned"])
            assert close(float(r["gap"]), want)
            gaps.setdefault((r["readout"], float(r["lam"]), e), []).append(want)
        assert len(gaps) == 6 and {len(v) for v in gaps.values()} == {7}
        for r in rows_of(d / "r_means.tsv"):
            if r["quantity"] == "gap":
                v = gaps[(r["readout"], float(r["lam"]), r["estimator"])]
                loo = [(sum(v) - x) / 6 for x in v]
                assert r["units"] == "7" and close(float(r["value"]), st.mean(v))
                assert close(float(r["loo_lo"]), min(loo)) and close(float(r["loo_hi"]), max(loo))
                assert float(r["lo"]) <= st.mean(v) <= float(r["hi"])
        rep = (d / "r.md").read_text()
        means = rep.split("| readout | L2 |")[1]
        assert means.index("skillbias | 0.0001") < means.index("skillbias | 0.01"), "1e-4 first"
        assert "retrospective" in rep and "inconclusive" in rep


def test_4c_broken_inputs() -> None:
    rows = cell_rows()
    odd = [{**r, "logme_rho_tuned": "0.1"} if (r["target"], r["readout"], r["lam"]) ==
           ("ednet", "frozen_linear_skillbias", "0.01") else r for r in rows]
    nan = [{**rows[0], "hscore_rho_frozen": "nan"}, *rows[1:]]
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for bad, msg in ((rows[1:], "does not cover the 7 targets"),
                         ([*rows, rows[2]], "does not cover the 7 targets"),
                         (odd, "ednet logme rho_tuned changes with the readout"),
                         (nan, "no finite gap")):
            write(d / "cells.tsv", bad)
            assert msg in aborts(vc.main, readout_args(d / "cells.tsv", d / "r")), msg
        write(d / "cells.tsv", rows)
        assert "md5" in aborts(vc.main, readout_args(d / "cells.tsv", d / "r")[:-1]), "pinned"


def kt_parc(t: str, c: str, s: int) -> float:
    return float((c3.SOURCES.index(c) * 3 + c3.TARGETS.index(t) * 2 + s) % 7)


def nlp_parc(task: str, pool: str, s: int, m: str) -> float:
    return float((MODELS.index(m) * 2 + c3.NLP_TASKS.index(task) + s + 3 * (pool == "cls")) % 7)


def parc_inputs(d: Path) -> dict:
    inp = write_inputs(d)
    inp["kt"] = []
    for t in c3.TARGETS:
        rows = [{"estimator": "parc_scaled_kt_causal", "candidate": ck_name(c), "target": t,
                 "seed": s, "score_direction": "higher_is_better",
                 "score": 1e9 if c == "scratch" else kt_parc(t, c, s)}
                for s in c3.SEEDS for c in [*SRC, "scratch"]]
        inp["kt"].append(write_jsonl(d / f"tg1_parc_scaled_kt_{t}.jsonl", rows))
    rows = [{"estimator": "parc_scaled", "task": t, "pooling": p, "seed": s, "model": m,
             "score_direction": "higher_is_better", "score": nlp_parc(t, p, s, m)}
            for t in c3.NLP_TASKS for p in c3.POOLINGS for s in c3.SEEDS for m in MODELS]
    inp["nlp_scaled"] = write_jsonl(d / "task4_parc_scaled_scores.jsonl", rows)
    return inp


def parc_args(inp: dict, out: Path) -> list[str]:
    return ["parc", "--executions", inp["executions"], "--frozen-kt", *inp["frozen"],
            "--kt-scaled", *inp["kt"], "--nlp-scaled", inp["nlp_scaled"], "--gold", inp["gold"],
            "--out", str(out), "--no-pin"]


def ranking(x: list, ref: list, y: list) -> dict:
    p = x.index(max(x))
    return {"rho_frozen": rho(x, ref), "rho_tuned": rho(x, y), "gap": rho(x, ref) - rho(x, y),
            "top1": int(y[p] == max(y)), "regret": max(y) - y[p]}


def test_4d_by_hand() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        quiet(parc_args(parc_inputs(d), d / "p"))
        want: dict = {}
        for t in c3.TARGETS:
            y = [kt_gold(t, c) for c in SRC]
            ref = [st.mean(frozen_auc(t, c, s) for s in c3.SEEDS) for c in SRC]
            want[("KT", t)] = [ranking([kt_parc(t, c, s) for c in SRC], ref, y) for s in c3.SEEDS]
        for t in c3.NLP_TASKS:
            y, ref = ([nlp_gold(t, m)[i] for m in MODELS] for i in (0, 1))
            want[("NLP", t)] = [ranking([nlp_parc(t, p, s, m) for m in MODELS], ref, y)
                                for p in c3.POOLINGS for s in c3.SEEDS]
        groups = {(r["domain"], r["group"]): r for r in rows_of(d / "p_groups.tsv")}
        assert set(groups) == set(want)
        for g, rs in want.items():
            for k in vc.QUANTITIES:
                assert close(float(groups[g][k]), st.mean(r[k] for r in rs), 1e-9), (g, k)
        rep = (d / "p.md").read_text()
        for r in rows_of(d / "p_means.tsv"):
            rs = [x for (dom, _), v in want.items() if dom == r["domain"] for x in v]
            assert close(float(r["value"]), st.mean(x[r["quantity"]] for x in rs), 1e-9), r
            assert r["units"] == {"KT": "7", "NLP": "5"}[r["domain"]]
            if r["quantity"] == "top1":
                assert f"{sum(x['top1'] for x in rs)}/{len(rs)} (" in rep
        assert "12.21, which stay as recorded" in rep and "retrospective" in rep


def test_4d_broken_inputs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        inp = parc_inputs(d)
        out = d / "p"

        def swapped(path: str, change) -> str:
            rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
            keep = Path(path).read_text()
            write_jsonl(Path(path), change(rows))
            msg = aborts(vc.main, parc_args(inp, out))
            Path(path).write_text(keep)
            return msg

        kt, nlp = inp["kt"][0], inp["nlp_scaled"]
        assert "8 candidates" in aborts(vc.main, parc_args({**inp, "kt": inp["kt"][1:]}, out))
        assert "two parc_scaled" in aborts(vc.main, parc_args({**inp, "kt": [kt, *inp["kt"]]}, out))
        assert "holds parc_kt" in swapped(kt, lambda r: [{**r[0], "estimator": "parc_kt"}, *r[1:]])
        assert "finite" in swapped(kt, lambda r: [{**r[0], "score": math.nan}, *r[1:]])
        assert "30 rankings" in swapped(nlp, lambda r: r[1:])
        assert "holds parc " in swapped(nlp, lambda r: [{**r[0], "estimator": "parc"}, *r[1:]])
        other = swapped(nlp, lambda r: [{**x, "seed": 7} if x["seed"] == 2 else x for x in r])
        assert "finite scores in the 30 rankings" in other, "a wrong estimator seed"
        assert "finite" in swapped(nlp, lambda r: [{**r[0], "model": "zz"}, *r[1:]])
        assert "finite" in swapped(nlp, lambda r: [{**r[0], "score": math.inf}, *r[1:]])
        assert "7 targets" in aborts(vc.main, parc_args({**inp, "frozen": inp["frozen"][1:]}, out))
        assert "md5" in aborts(vc.main, parc_args(inp, out)[:-1]), "pinned without --no-pin"
        assert "expected" in aborts(vc.parc_nlp, nlp, {}, True)
        assert not out.with_suffix(".md").exists()


def test_4d_reproduces_the_record() -> None:
    cells = {k: v + (" (0.2)" if k[1] == "top1" else " [0, 1]" if ";" not in v else "")
             for k, v in vc.RECORD_1518.items()}
    assert vc.check_1518(cells).startswith("7 values of 15.18")
    for k in cells:
        assert "15.18 has" in aborts(vc.check_1518, {**cells, k: "9" + cells[k]}), k
    assert "15.18 has" in aborts(vc.check_1518, {**cells, ("KT", "top1"): "4/210"})


def test_outputs_are_not_overwritten_and_code_is_pinned() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        write(d / "cells.tsv", cell_rows())
        (d / "r_means.tsv").write_text("kept")
        msg = aborts(vc.main, readout_args(d / "cells.tsv", d / "r"))
        assert "exists; give a new --out" in msg and (d / "r_means.tsv").read_text() == "kept"
        away = readout_args(d / "cells.tsv", d / "none" / "r")
        assert "does not exist" in aborts(vc.main, away)
        assert vc.CODE[vc.DESIGN] == vc.pb.md5(vc.ROOT / vc.DESIGN)
        keep = dict(vc.CODE)
        try:
            for rel in ("analysis/paperB_seed_noise.py", "docs/paperB_vision_extension_design.md"):
                vc.CODE[rel] = "0" * 32
                assert f"{rel} md5" in aborts(vc.main, away[:-1])
                vc.CODE.update(keep)
        finally:
            vc.CODE.update(keep)


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    shutil.rmtree(vision_run(), ignore_errors=True)
    print(f"{len(tests) - failed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
