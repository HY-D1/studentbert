from __future__ import annotations

import sys
import tempfile
from decimal import Decimal as D
from pathlib import Path

from analysis import po8_sources as po

HEAD = "run_id\tcampaign\tmetric\tvalue\n"
S01 = "\n".join(f"| {po.NAMES[d][0]} | {n:,} | {k:,} | 9 | 9 | 9 | 0.5 | {p} |" for d, n, k, p in
                zip(po.NAMES, (10, 100, 1000, 20, 40, 50, 500), (10, 20, 30, 40, 50, 60, 70),
                    (100, 10, 1, 50, 25, 20, 2), strict=True))


def aborts(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def coherence(values: tuple) -> list[dict]:
    regimes = ("skill", "corr", "corr", "skill", "skill", "skill", "skill")
    return [{"dataset": d, "regime": g, "n_skills": k, "coherence_rho_cooccur": v,
             "coherence_rho_all": v} for d, g, k, v in
            zip(po.NAMES, regimes, (10, 20, 30, 40, 50, 60, 70), values, strict=True)]


def runs_for(campaign: str, stem: str, values: dict) -> dict:
    return {(campaign, f"{stem}_seed{s}"): [D(v)] for s, v in values.items()}


def constant(value: str, seeds: tuple = po.SIX) -> dict:
    return dict.fromkeys(seeds, value)


def ladder_runs(gains: dict, base: str) -> dict:
    runs = {}
    for t, g in gains.items():
        stem = f"edubert_{t}_kt_{po.SHORT[t]}_"
        runs |= runs_for("N3000P", f"{stem}scratch_n3000", constant(base))
        runs |= runs_for("N3000P", f"{stem}fromednet_n3000", constant(str(D(base) + D(g[-1]))))
        for size, x in zip(po.SIZES[:-1], g[:-1], strict=True):
            for draw in ("", "d1", "d2"):
                name = f"{stem}fromednet_n{size.replace(',', '')}{draw}_src_n3000"
                runs |= runs_for("S11", name, constant(str(D(base) + D(x))))
    return runs


def test_section_ends_at_the_next_heading_of_level_two_or_three():
    text = "## 1. A\na\n#### deep\nb\n### 1.1 B\nc\n## 11. C\nd\n"
    assert po.section(text, "1") == "## 1. A\na\n#### deep\nb\n"
    assert po.section(text, "1.1") == "### 1.1 B\nc\n"
    assert po.section(text, "11") == "## 11. C\nd\n"
    assert "0 headings" in aborts(po.section, text, "2")
    assert "2 headings" in aborts(po.section, text + text, "1")


def test_row_matches_whole_cells_and_drops_bold():
    text = "| K=1 | 5 |\n| K | **0.7** | x |\n| K | 0.8 | y |"
    assert po.row(text, "K") == ["K", "0.7", "x"]
    assert po.row(text, "K", "0.8") == ["K", "0.8", "y"]
    assert "no table row" in aborts(po.row, text, "Q")


def test_spearman_and_ties():
    assert po.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1
    assert po.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1
    assert abs(po.spearman([1, 2, 3, 4], [1, 2, 4, 3]) - 0.8) < 1e-12
    assert "tied" in aborts(po.spearman, [1, 1, 2], [1, 2, 3])


def test_exact_p_counts_both_tails():
    assert po.exact_p([1, 2, 3], [1, 2, 3]) == (2, 6)
    assert po.exact_p([1, 2, 3], [3, 2, 1]) == (2, 6)
    assert po.exact_p([1, 2, 3], [1, 3, 2]) == (6, 6)
    assert po.exact_p([1, 2, 3, 4], [1, 2, 4, 3]) == (8, 24)


def test_runs_need_exactly_one_row_per_seed():
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "e.tsv"
        p.write_text(HEAD + "a_seed1\tW8\ttest_auc\t0.5\na_seed1\tW8\ttest_ece\t0.1\n"
                     "a_seed2\tW8\ttest_auc\t0.7\na_seed2\tW6\ttest_auc\t0.9\n"
                     "b_seed1\tW8\ttest_auc\t0.1\nb_seed1\tW8\ttest_auc\t0.2\n")
        runs = po.load_runs(p)
    assert po.cell(runs, "W8", "a", ("1", "2")) == [D("0.5"), D("0.7")]
    assert "exactly one row" in aborts(po.cell, runs, "W8", "a", ("1", "3"))
    assert "exactly one row" in aborts(po.cell, runs, "W8", "b", ("1",))


def test_paired_gain_pairs_by_seed():
    stem = "edubert_junyi_kt_junyi_"
    runs = {("S", f"{stem}x_seed1"): [D("0.6")], ("S", f"{stem}x_seed2"): [D("0.8")],
            ("N", f"{stem}y_seed1"): [D("0.5")], ("N", f"{stem}y_seed2"): [D("0.6")]}
    assert po.paired_gain(runs, "junyi", ("S", "x"), ("N", "y"), ("1", "2")) == D("0.15")


def test_probe_names_differ_by_target():
    runs = {("W6", f"edubert_assist2017_probe2_ednet_seed{s}"): [D(1)] for s in po.SIX[:3]}
    runs |= {("W6", f"edubert_junyi_probe2_junyi_fromednet_seed{s}"): [D(2)] for s in po.SIX[:3]}
    assert po.probe_mean(runs, "assist2017", "fromednet") == 1
    assert po.probe_mean(runs, "junyi", "fromednet") == 2


def test_geometry_reports_separation_and_checks_the_skills():
    s6 = "\n".join(f"| {d} | 0.{i + 1}000 ±0.0 (n=3) | 0.0500 ±0.0 (n=3) | +0.0{7 - i}00 |"
                   for i, d in enumerate(po.NAMES)) + "\nCORRECTED\n"
    raw = coherence((-0.3, 0.4, 0.5, -0.2, -0.1, 0.1, 0.2))
    matched = coherence((0.1, 0.4, 0.5, 0.2, 0.3, 0.45, 0.6))
    text = "\n".join(po.geometry(raw, matched, S01, s6))
    assert "lowest correctness-driven ednet +0.4000, highest skill-driven algebra2006 +0.2000; " \
           "the regimes separate" in text
    assert "highest skill-driven algebra2006 +0.6000; the regimes overlap" in text
    assert "Skills against probe accuracy, Spearman +1.0000; against probe gain -1.0000" in text
    raw[0]["n_skills"] = 11
    assert "differs from section 0.1" in aborts(po.geometry, raw, matched, S01, s6)


def test_geometry_puts_each_correlation_in_its_column():
    acc = [D(f"0.{x}000") for x in (1, 5, 7, 3, 2, 4, 6)]
    gain = [D(f"0.0{x}00") for x in (2, 7, 1, 6, 3, 5, 4)]
    s6 = "\n".join(f"| {d} | {a} ±0.0 (n=3) | 0.0500 ±0.0 (n=3) | {g:+f} |" for d, a, g in
                   zip(po.NAMES, acc, gain, strict=True)) + "\nCORRECTED\n"
    values = (-0.3, 0.4, 0.5, -0.2, -0.1, 0.1, 0.2)
    skills = [10, 20, 30, 40, 50, 60, 70]
    text = "\n".join(po.geometry(coherence(values), coherence(values[::-1]), S01, s6))
    cells = [po.sg(po.pearson(values, skills)),
             *(po.sg(po.spearman(values, y)) for y in (skills, acc, gain))]
    assert len(set(cells)) == 4
    assert "| raw | co-occurring | " + " | ".join(cells) + " |" in text
    (k1, n), (k2, _) = po.exact_p(values, acc), po.exact_p(values, gain)
    assert k1 != k2
    assert f"- raw, co-occurring pairs: exact two-sided permutation p = {k1}/{n} = " in text
    assert f"against probe accuracy and {k2}/{n} = " in text
    assert "| assist2017 | skill | 10 | -0.3000 | +0.2000 | 0.1000 | +0.0200 |" in text


def test_ladder_rungs_share_and_rounded_means():
    gains = {"assist2017": ("0.00299", "0.0010", "0.0020", "0.0100", "0.0200", "0.0300"),
             "junyi": ("0.0040", "0.0050", "0.0060", "0.0070", "0.0090", "0.0080")}
    losses = ("5.0", "4.0", "3.0", "2.5", "2.0", "1.0")
    s11 = "\n".join(f"| {n} | {x} / 9.9 | {D(a):+.4f} | {D(j):+.4f} | 0.0 |" for n, x, a, j in
                    zip(po.SIZES, losses, *gains.values(), strict=True))
    s11 += "".join(f"\nPer-draw gains at {n}, {t}: {D(g[i]):+.4f} / 0" for t, g in gains.items()
                   for i, n in ((4, "150,000"), (5, "353,597")))
    runs = ladder_runs(gains, "0.50005")
    text = "\n".join(po.ladder(runs, s11))
    assert "assist2017: Spearman of loss with gain -0.8286 on the six sizes, -1.0000 without" in text
    assert "junyi: Spearman of loss with gain -0.9429 on the six sizes, -0.9000 without" in text
    assert "gain at 1,366 -0.0010. As differences of means rounded to 4 dp, the gain is " \
           "+0.0029 at 1,366 and +0.0020 at 15,000." in text
    assert "(5.0 - 3.0) / (5.0 - 1.0) = 50.0%." in text
    assert "section 11 5,000 junyi" in aborts(
        po.ladder, runs, s11.replace("| +0.0050 |", "| +0.0051 |"))
    assert "does not hold" in aborts(po.ladder, runs, s11.replace("150,000, junyi: +0.0090", "x"))


def test_pooled_uses_the_three_seed_and_six_seed_runs_in_order():
    runs, s21, i = {}, [], 0
    for t in po.SHORT:
        stem = f"edubert_{t}_kt_{po.SHORT[t]}_"
        tag = "" if t == "assist2017" else f"{t}_"
        shown = dict.fromkeys(("indomain", "fromednet", "fromjunyi", "fromassist"), "(=indomain)")
        for camp, seeds in (("W6", po.SIX[:3]), ("N3000P", po.SIX)):
            runs |= runs_for(camp, f"{stem}scratch_n3000", constant("0.5", seeds))
        runs |= runs_for("W6", f"edubert_{t}_probe2_{tag}scratch", constant("0.1", po.SIX[:3]))
        for cond in shown:
            if cond == f"from{po.SHORT[t]}":
                continue
            i += 1
            g = D(i) / 1000
            name = cond.removeprefix("from") if t == "assist2017" else tag + cond
            runs |= runs_for("W6", f"edubert_{t}_probe2_{name}",
                             constant(str(D("0.1") + g), po.SIX[:3]))
            runs |= runs_for("W6", f"{stem}{cond}_n3000", constant(str(D("0.5") + g), po.SIX[:3]))
            runs |= runs_for("N3000P", f"{stem}{cond}_n3000", constant(str(D("0.5") - g)))
            shown[cond] = f"0.5 ±0.0 ({-g:+.4f} [x] 6/6)"
        s21.append(f"| {t} | 0.5 | " + " | ".join(shown.values()) + " |")
    assert i == 9
    text = "\n".join(po.pooled(runs, "\n".join(s21)))
    assert "+1.0000 on the 3-seed KT runs, -1.0000 on the 6-seed runs" in text
    assert "rounded to 3 dp: +1.0000." in text
    assert "section 2.1 junyi" in aborts(po.pooled, runs, "\n".join(s21).replace("-0.0090", "x"))


def test_crosscheck_takes_the_largest_difference_and_counts_equal_runs():
    runs, s1 = {}, []
    for d in po.NEW4:
        late = "0.8" if d == "assist2009" else "0.6"
        for m in ("dkt", "akt"):
            old = constant("0.5", po.SIX[:3])
            if (d, m) == ("bridge2006", "akt"):
                old["42"] = "0.503"
            runs |= runs_for("W8", f"{m}_{d}_base_{m}_{d}", old)
            runs |= runs_for("BASE2", f"{m}_{d}_base2_{m}_{d}",
                             constant("0.5", po.SIX[:3]) | constant(late, po.SIX[3:]))
        runs |= runs_for("W8", f"edubert_{d}_scratch_{d}", constant("0.7"))
        new = "0.6500" if d == "assist2009" else "0.5500"
        s1.append(f"| {po.NAMES[d][1]} | **{new}** | {new} | 0.9 | 0.7000 | 0.9 |")
    text = "\n".join(po.crosscheck(runs, "\n".join(s1)))
    assert "Largest absolute difference 0.15000." in text
    assert "23 of 24 runs" in text
    assert "| bridge2006 | AKT | 3 | 0.5010 | 0.5500 | 0.04900 |" in text
    assert "| assist2009 | scratch | 6 | 0.7000 | 0.7000 | 0.00000 |" in text
    assert "not 0.7000" in aborts(po.crosscheck, runs, "\n".join(s1).replace("0.7000", "0.7001"))


def test_scale_density_uses_logs():
    assert "Pearson -1.0000, Spearman -1.0000" in "\n".join(po.scale_density(S01))


def test_dropout_cell_pairs_the_seeds_of_the_per_seed_table():
    s82 = "| indomain | 10 | 0.1 | died | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.7261 | m |"
    s22 = ("| ednet | 10 | indomain | 0 |\n#### Per-seed test AUC\n| ednet | 10 | indomain | "
           "0.7261 | 0.9 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | m |")
    assert po.dropout_cell(s82, s22)[-1] == (
        "- 8.2 0.7261; new run of 15.22 0.7261; equal. Of the 7 seeds that 8.2 records for this "
        "cell, 6 equal their new run.")
    assert "different. Of the 7 seeds that 8.2 records for this cell, 5 " in po.dropout_cell(
        s82, s22.replace("0.7261", "0.7262"))[-1]
    assert "reused" in aborts(po.dropout_cell, s82, s22.replace("0.7261", "0.7261*"))


def test_main_stops_on_an_existing_output_or_a_changed_input():
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "r.md"
        assert "is missing or not" in aborts(po.main, ["--code-root", t, "--out", str(out)])
        assert not out.exists()
        out.write_text("x")
        assert "already exists" in aborts(po.main, ["--code-root", t, "--out", str(out)])
        assert out.read_text() == "x"


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
