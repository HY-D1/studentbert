from __future__ import annotations

import sys
import tempfile
from decimal import Decimal as D
from pathlib import Path

from analysis import po8_pooled_r as pr
from analysis import po8_sources as po

SOURCES = {"assist2017": ("indomain", "fromednet", "fromjunyi"),
           "ednet": ("indomain", "fromjunyi", "fromassist"),
           "junyi": ("indomain", "fromednet", "fromassist")}


def aborts(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def fixture() -> tuple:
    kt, probe, now, runs, i = {}, {}, {}, {}, 0
    for t, conds in SOURCES.items():
        kt[t], probe[t], now[t] = {"scratch": [D("0.5000")] * 3}, {}, {}
        tag = "" if t == "assist2017" else f"{t}_"
        for s in pr.SEEDS:
            runs[("W6", f"edubert_{t}_kt_{po.SHORT[t]}_scratch_n3000_seed{s}")] = [D("0.50001")]
            runs[("W6", f"edubert_{t}_probe2_{tag}scratch_seed{s}")] = [D("0.1")]
        for c in conds:
            i += 1
            kt[t][c] = [D("0.5000") + D(i) / 1000] * 3
            probe[t][c] = D("0.1000") + D(i) / 1000
            now[t][c] = D("0.1000") + D(10 - i) / 1000
            name = c.removeprefix("from") if t == "assist2017" else tag + c
            for s in pr.SEEDS:
                runs[("W6", f"edubert_{t}_kt_{po.SHORT[t]}_{c}_n3000_seed{s}")] = [
                    kt[t][c][0] + D("0.00001")]
                runs[("W6", f"edubert_{t}_probe2_{name}_seed{s}")] = [now[t][c] + D("0.00001")]
    return kt, probe, dict.fromkeys(SOURCES, D("0.1000")), now, runs


def test_recorded_reads_the_two_tables_and_nothing_else():
    text = 'OTHER = 1\nKT = {"junyi": {"scratch": [0.1, 0.2]}}\nPROBE = {"junyi": {"x": 0.3}}\n'
    kt, probe = pr.recorded(text)
    assert kt == {"junyi": {"scratch": [D("0.1"), D("0.2")]}}
    assert probe == {"junyi": {"x": D("0.3")}}
    assert "does not hold KT and PROBE" in aborts(pr.recorded, "KT = {}\n")


def test_each_correlation_uses_its_own_probe_means():
    text = "\n".join(pr.compare(*fixture()))
    signs = [ln.split("|")[2].strip() for ln in text.split("\n") if ln.endswith("1.00 |")]
    assert signs == ["+1.0000"] * 4 + ["-1.0000"] * 3
    assert "| assist2017 | indomain | +0.0010 | +0.00100 | +0.00901 | +0.00100 |" in text


def test_each_correlation_uses_its_own_kt_gains():
    kt, probe, scratch, now, runs = fixture()
    rows = [(t, c) for t in kt for c in kt[t] if c != "scratch"]
    for i, (t, c) in enumerate(rows, 1):
        kt[t][c] = [D("0.5000") + D(i) / 10000] * 3
        for s in pr.SEEDS:
            runs[("W6", f"edubert_{t}_kt_{po.SHORT[t]}_{c}_n3000_seed{s}")] = [
                D("0.9") if (t, c) == ("junyi", "fromassist") else kt[t][c][0] + D("0.00001")]
    kt["junyi"]["scratch"] = [D("0.5000"), D("0.5001"), D("0.5001")]
    kt["junyi"]["fromednet"] = [D("0.5008"), D("0.5008"), D("0.5009")]
    x = [probe[t][c] - scratch[t] for t, c in rows]
    x_now = [now[t][c] - scratch[t] for t, c in rows]
    x_full = [v + D("0.00001") for v in x_now]
    july = [po.mean(kt[t][c]) - po.mean(kt[t]["scratch"]) for t, c in rows]
    means = [round(po.mean(kt[t][c]), 4) - round(po.mean(kt[t]["scratch"]), 4) for t, c in rows]
    full = [D("0.39999") if r == ("junyi", "fromassist") else D(i + 1) / 10000
            for i, r in enumerate(rows)]
    want = [po.pearson([float(v) for v in a], [float(v) for v in b]) for a, b in
            ((x, july), (x, means), (x, [round(v, 4) for v in july]), (x, full), (x_now, july),
             (x_full, july), (x_full, full))]
    text = "\n".join(pr.compare(kt, probe, scratch, now, runs))
    got = [ln.split("|")[2].strip() for ln in text[text.index("| Pearson |"):].split("\n")[2:9]]
    assert got == [po.sg(v) for v in want]
    assert len(set(got[:4])) == 4, want


def test_the_checks_count_and_stop():
    kt, probe, scratch, now, runs = fixture()
    text = "\n".join(pr.compare(kt, probe, scratch, now, runs))
    assert "- 0 of the 7 combinations give +0.26 at 2 dp." in text
    assert "36 of 36 per-seed AUCs" in text
    assert "; 8 of 9 probe means do not: assist2017 indomain 0.1010 (now 0.1090), " in text
    runs[("W6", "edubert_junyi_kt_junyi_scratch_n3000_seed42")] = [D("0.50005")]
    assert "35 of 36 per-seed AUCs" in "\n".join(pr.compare(kt, probe, scratch, now, runs))
    now["ednet"]["indomain"] = D("0.2")
    assert "section 6 prints 0.2 for ednet indomain" in aborts(
        pr.compare, kt, probe, scratch, now, runs)


def test_main_stops_on_an_existing_output_or_a_changed_input():
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "r.md"
        assert "is missing or not" in aborts(pr.main, ["--code-root", t, "--out", str(out)])
        record = Path(t) / pr.RECORD
        record.parent.mkdir(parents=True)
        record.write_text("KT = {}\n")
        assert f"{pr.RECORD} is missing or not" in aborts(pr.main, ["--code-root", t, "--out", str(out)])
        saved = pr.PINS, pr.SECTION_6
        pr.PINS, pr.SECTION_6 = {}, "another md5"
        try:
            assert "section 6 is not another md5" in aborts(
                pr.main, ["--code-root", ".", "--out", str(out)])
        finally:
            pr.PINS, pr.SECTION_6 = saved
        assert not out.exists()
        out.write_text("x")
        assert "already exists" in aborts(pr.main, ["--code-root", t, "--out", str(out)])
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
