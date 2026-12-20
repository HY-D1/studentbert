from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

from analysis import paperB_e3_labels as e3

ROOT = Path(__file__).resolve().parents[1]
TEXT = ("## 14. Tasks\n\n### 14.7 F1. Earlier\n\nold quote.\n\n### 14.8 C1. First\n\n"
        "alpha quote here.\n\n#### Outcome 1\n\nalpha detail.\n\n### 14.9 A1. Second\n\n"
        "beta quote here.\n\n## 15. Corrections\n\n### 15.1 Older\n\nolder quote.\n\n"
        "### 15.6 Follow-up\n\ngamma quote.\n\n### 15.9 Equal-tail\n\ndelta quote.\n")
ROWS = [("14.8", "first", "pre-specified", "alpha quote here."),
        ("14.8", "detail", "post hoc", "alpha detail."),
        ("14.9", "second", "retrospective (rule fixed first)", "beta quote here."),
        ("15.1", "older", "post hoc", "older quote."),
        ("15.6", "note", "post hoc", "gamma quote."),
        ("15.9", "recompute", "pre-specified (amendment after the runs)", "delta quote.")]


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_fixture_passes() -> None:
    e3.check(TEXT, ROWS)
    assert sorted(e3.sections(TEXT)) == ["14.8", "14.9", "15.1", "15.6", "15.9"]


def test_quote_zero_and_two_copies() -> None:
    zero = [*ROWS[:5], ("15.9", "recompute", "post hoc", "not in the text")]
    assert "0 copies" in aborts(e3.check, TEXT, zero)
    twice = TEXT.replace("gamma quote.", "gamma quote. beta quote here.")
    assert "2 copies" in aborts(e3.check, twice, ROWS)


def test_missing_section() -> None:
    msg = aborts(e3.check, TEXT, [r for r in ROWS if r[0] != "14.9"])
    assert "without a row: 14.9" in msg
    added = TEXT.replace("## 15. Corrections", "### 14.16 C5. New\n\nnew quote.\n\n## 15. Corrections")
    assert "without a row: 14.16" in aborts(e3.check, added, ROWS)
    own = TEXT.replace("## 15. Corrections",
                       "### 14.17 E3. Labels\n\n\"alpha quote here.\"\n\n## 15. Corrections")
    e3.check(own, ROWS)
    assert "14.17" not in e3.sections(own)
    other = TEXT.replace("## 15. Corrections", "### 14.18 E3. Other\n\nx.\n\n## 15. Corrections")
    assert "without a row: 14.18" in aborts(e3.check, other, ROWS)


def test_quote_outside_its_section() -> None:
    rows = [*ROWS[:5], ("15.9", "recompute", "post hoc", "older quote.")]
    assert "not inside section 15.9" in aborts(e3.check, TEXT, rows)


def test_class_vocabulary() -> None:
    rows = [*ROWS[:5], ("15.9", "recompute", "exploratory", "delta quote.")]
    assert "is not one of" in aborts(e3.check, TEXT, rows)


def test_summary_counts() -> None:
    assert e3.summary(ROWS) == ("_Read: 6 rows over 5 sections: pre-specified 2 (amendments 1, "
                                "each with its timing in the class), designed before the run 0, "
                                "descriptive 0, retrospective 1, post hoc 3._")
    counts = [sum(e3.base(r[2]) == c for r in e3.ROWS) for c in e3.CLASSES]
    assert sum(counts) == len(e3.ROWS)


def test_real_results() -> None:
    text = (ROOT / "RESULTS.md").read_text()
    body = "".join(e3.blocks(text))
    assert all(body.count(r[3]) == 1 for r in e3.ROWS)
    e3.check(text, e3.ROWS)
    assert {r[0] for r in e3.ROWS} == set(e3.sections(text))


def test_main_writes_and_refuses_overwrite() -> None:
    with tempfile.TemporaryDirectory() as d:
        argv = ["--results", str(ROOT / "RESULTS.md"), "--out", str(Path(d) / "e3")]
        with contextlib.redirect_stdout(io.StringIO()):
            e3.main(argv)
        report = (Path(d) / "e3_report.md").read_text()
        tsv = (Path(d) / "e3.tsv").read_text().splitlines()
        assert len(tsv) == len(e3.ROWS) + 1 and tsv[0].split("\t")[3] == "pre_specified"
        assert report.count("\n| 1") == len(e3.ROWS) and e3.summary(e3.ROWS) in report
        assert "exists" in aborts(e3.main, argv)


TESTS = [test_fixture_passes, test_quote_zero_and_two_copies, test_missing_section,
         test_quote_outside_its_section, test_class_vocabulary, test_summary_counts,
         test_real_results, test_main_writes_and_refuses_overwrite]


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
