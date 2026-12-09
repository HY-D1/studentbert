from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path

from analysis import crosscheck_20261208_other as cc
from analysis import paired_bootstrap_lak as lak


def aborts(fn, *a, **k) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a, **k)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def kt_log(path: Path, runs: list[tuple[str, str, str]], view: bool = True) -> Path:
    lines = []
    for name, rid, auc in runs:
        lines += [f"wandb: View run at https://wandb.ai/e/p/runs/{rid}",
                  "epoch   1  train_loss=0.6915  val_AUC=0.5716"]
        if view:
            lines.append(f"wandb: View run {name} at: https://wandb.ai/e/p/runs/{rid}")
        lines += ["", f"=== EduBERT-KT ({name}, init=pretrained) ===", "train students : 10",
                  "best val AUC   : 0.6000", f"test AUC       : {auc}", "test ECE       : 0.01"]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_tie_detector() -> None:
    assert cc.is_tie(F(77435, 100000), 4)
    assert cc.is_tie(F(-645, 100000), 4)
    assert cc.is_tie(F(1, 20000), 4) and not cc.is_tie(F(1, 40000), 4)
    assert not cc.is_tie(F(7743, 10000), 4)
    assert not cc.is_tie(F(774351, 1000000), 4)
    assert not cc.is_tie(F(1, 3), 4)
    assert cc.is_tie(F(5, 1000), 2) and not cc.is_tie(F(5, 1000), 4)


def test_rounding() -> None:
    assert cc.rhu(F(77435, 100000), 4) == Decimal("0.7744")
    assert str(cc.rhu(F(-645, 100000), 4)) == "-0.0065"
    assert str(cc.toward_zero(F(-645, 100000), 4)) == "-0.0064"
    assert cc.fmt(F(-2, 1000000), 4, True) == "-0.0000"
    assert cc.fmt(F(0), 4, True) == "+0.0000"
    assert cc.fmt(F(35, 100000), 4, True) == "+0.0004"
    assert cc.fmt_tz(F(35, 100000)) == "+0.0003"
    assert cc.fmt(F(1373, 492), 3) == "2.791" and cc.fmt(F(1373, 492), 5) == "2.79065"
    assert cc.exact_str(F(1, 2), places=4) == "0.5000"
    assert cc.exact_str(F(-645, 100000), True) == "-0.00645"
    assert cc.exact_str(F(1, 3)) == "0.333333333333 (12 dp)"
    assert cc.frac(0.1) == F(1, 10) and cc.frac("0.67044") == F(67044, 100000)
    assert "not a number" in aborts(cc.frac, True)


def keep(name: str) -> bool:
    return name == "run_a"


def test_join() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        a = kt_log(root / "w7_ktfull_x_s1_101.log", [("run_a", "id1", "0.6783")])
        b = kt_log(root / "w7_ktfull_x_s1_102.log", [("run_a", "id2", "0.6783"),
                                                     ("other", "id3", "0.5000")])
        wb = {"id1": {"name": "run_a", "summary": {"test/auc": 0.67834}},
              "id2": {"name": "run_a", "summary": {"test/auc": 0.67826}},
              "id3": {"name": "other", "summary": {"test/auc": 0.5}}}
        got = cc.join([a, b], wb, cc.KT_HEAD, cc.AUC_LINE, keep)
        assert [(c.log, c.job, c.run_id, c.banner, c.wandb) for c in got] == [
            (a.name, 101, "id1", F(6783, 10000), F(67834, 100000)),
            (b.name, 102, "id2", F(6783, 10000), F(67826, 100000))]
        bad = {"id1": {"name": "run_b", "summary": {"test/auc": 0.67834}}}
        assert "is named run_b" in aborts(cc.join, [a], bad, cc.KT_HEAD, cc.AUC_LINE, keep)
        off = {"id1": {"name": "run_a", "summary": {"test/auc": 0.67846}}}
        assert "banner 0.6783" in aborts(cc.join, [a], off, cc.KT_HEAD, cc.AUC_LINE, keep)
        assert "not in the export" in aborts(cc.join, [a], {}, cc.KT_HEAD, cc.AUC_LINE, keep)
        nokey = {"id1": {"name": "run_a", "summary": {}}}
        assert "has no test/auc" in aborts(cc.join, [a], nokey, cc.KT_HEAD, cc.AUC_LINE, keep)
        c = kt_log(root / "w7_ktfull_x_s1_103.log", [("run_a", "id1", "0.6783")], view=False)
        assert "no W&B run id" in aborts(cc.join, [c], wb, cc.KT_HEAD, cc.AUC_LINE, keep)
        e = kt_log(root / "w7_ktfull_x_s1_104.log", [("run_a", "id1", "0.6783"),
                                                     ("run_a", "id1", "0.6783")])
        assert "two" in aborts(cc.join, [e], wb, cc.KT_HEAD, cc.AUC_LINE, keep)


def test_banner_cut_off() -> None:
    text = "=== dropout (r1, init=scratch) ===\nTraceback\n=== dropout (r2, init=x) ===\n" \
           "test AUC          : 0.5122\n"
    assert cc.banners(text, cc.DROP_HEAD, cc.AUC_LINE) == [("r2", "0.5122")]


def test_bootstraps() -> None:
    gaps = [F(7895, 100000), F(6937, 100000), F(10916, 100000)]
    fg = [float(g) for g in gaps]
    (lo, hi), ref = cc.lak_bootstrap(gaps, fg)
    assert ref == lak.boot_ci(fg, 20000)
    assert (lo, hi) == (min(gaps), max(gaps))
    six = [F(i * 37 % 11 - 3, 10000) for i in range(6)]
    (elo, ehi), (flo, fhi) = cc.pair_bootstrap(six)
    assert abs(float(elo) - flo) < 1e-12 and abs(float(ehi) - fhi) < 1e-12 and elo < ehi


def test_cell_row() -> None:
    ok = cc.Cell("3.1", "x", "b", F(77435, 100000), "0.7743", False)
    assert cc.cell_row(ok).endswith("| 0.77435 | 0.7743 | 0.7744 |")
    notie = cc.Cell("3.1", "x", "b", F(77436, 100000), "0.7743", False)
    assert "not an exact tie" in aborts(cc.cell_row, notie)
    away = cc.Cell("3.1", "x", "b", F(77435, 100000), "0.7744", False)
    assert "toward zero" in aborts(cc.cell_row, away)


def test_po1_reference_abort() -> None:
    copies, wb = [], {}
    for tgt, n in (("ednet", 20000), ("junyi", 40000)):
        for src, base in (("scratch", 0.6), ("indomain", 0.61)):
            for s in cc.SEEDS6:
                name = f"edubert_{tgt}_ktfull_{tgt}_{src}_n{n}_seed{s}"
                rid = f"{tgt[0]}{src[0]}{s}"
                v = base + s / 100000
                wb[rid] = {"name": name, "summary": {"test/auc": v}}
                copies.append(cc.Copy(name, "l_1.log", 1, rid, cc.rhu(cc.frac(v), 4), cc.frac(v)))
    msg = aborts(cc.po1, copies, wb, 24)
    assert "EdNet in-domain gives +0.0100 [+0.0100, +0.0100] 6/6" in msg, msg
    wb["extra"] = {"name": "edubert_ednet_ktfull_ednet_scratch_n20000_seed7", "summary": {}}
    assert "without a log" in aborts(cc.po1, copies, wb, 24)


def test_po2_po5_po7() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        st = root / "vocab_stats.md"
        st.write_text("- skills (first-KC): 4\n- median seq len: 10.0\n")
        vo = root / "skill_vocab.json"
        vo.write_text(json.dumps({str(i): i for i in range(1, 5)}))
        text = "\n".join(cc.po2(st, vo))
        assert "check: PO-2 Bridge2006 10.0/4 = 2.50000 (5 dp), 2.500 (3 dp)" in text, text
        k = root / "k.md"
        k.write_text("Distinct skills (K)       : 1,326  (idx 1..1326; 0 = PAD)\n")
        kv = root / "k.json"
        kv.write_text(json.dumps({str(i): i for i in range(1, 1327)}))
        text = "\n".join(cc.po7({"junyi": (k, kv)}))
        assert "check: PO-7 ln(K+1) 7.19; with ln 2 7.88 (K = 1326; junyi)" in text, text
        assert "skill_vocab.json has 4" in aborts(cc.po7, {"junyi": (k, vo)})
        g = root / "gold.tsv"
        head = "track\ttarget\tbudget\tcandidate\tmean\ttop_equivalent\ttop_equivalent_practical"
        rows = [("full", "0.8704038415768093", "best", "yes"),
                ("skill_only", "0.869477045069186", "no", "yes"),
                ("correct_only", "0.8669", "no", "no"), ("scratch", "0.8697", "yes", "yes")]
        g.write_text(head + "\n" + "".join(f"A-r128\tassist2009\tfull_split\t{c}\t{m}\t{t}\t{p}\n"
                                           for c, m, t, p in rows))
        text = "\n".join(cc.po5(g))
        assert "exact +0.0009267965076233" in text, text
        assert ("check: PO-5 assist2009 A-r128 full minus skill_only +0.000927; skill_only "
                "top_equivalent no, top_equivalent_practical yes") in text


def test_overwrite_refusal() -> None:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "report.md"
        out.write_text("old\n")
        msg = aborts(cc.main, ["--code-root", d, "--processed-root", d, "--out", str(out)])
        assert "already exists" in msg and out.read_text() == "old\n"


def test_pin_mismatch() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "wandb_by_id.jsonl").write_text("{}\n")
        assert "md5" in aborts(cc.pinned_file, root, "wandb_by_id.jsonl", "wandb_by_id.jsonl",
                               False)
        assert cc.pinned_file(root, "wandb_by_id.jsonl", "wandb_by_id.jsonl", True)[1]
        assert "missing" in aborts(cc.pinned_file, root, "nope.csv", "nope.csv", True)
        kt_log(root / "w7_ktfull_a_s1_1.log", [("r", "i", "0.5000")])
        assert "manifest md5" in aborts(cc.log_group, root, "s3_ktfull", False)
        assert "no files" in aborts(cc.log_group, root, "s33_mt1", True)
        msg = aborts(cc.main, ["--code-root", d, "--processed-root", d, "--out",
                               str(root / "r.md")])
        assert "md5" in msg and not (root / "r.md").exists(), msg


TESTS = [test_tie_detector, test_rounding, test_join, test_banner_cut_off, test_bootstraps,
         test_cell_row, test_po1_reference_abort, test_po2_po5_po7, test_overwrite_refusal,
         test_pin_mismatch]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
