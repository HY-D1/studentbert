from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

from analysis import paperB_e3_labels_addendum2 as ad

TEXT = ("## 14. Tasks\n\n### 14.21 E3. Old table\n\n\"alpha quote here.\"\n\n"
        "### 14.20 D1. Before\n\nbefore quote.\n\n"
        "### 14.22 E1. First\n\nalpha quote here.\n\n#### Outcome 1\n\nalpha detail.\n\n"
        "### 14.23 E1. Second\n\nbeta quote here.\n\n## 15. Corrections\n\n### 15.1 Older\n\n"
        "older quote.\n")
ROWS = [("14.22", "first", "pre-specified (amendment before the runs)", "alpha quote here."),
        ("14.22", "detail", "descriptive", "alpha detail."),
        ("14.23", "second", "post hoc", "beta quote here.")]


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_fixture_passes_and_e3_tables_left_out() -> None:
    ad.check(TEXT, ROWS)
    assert sorted(ad.sections(TEXT)) == ["14.22", "14.23"]
    with_own = TEXT.replace("\n\n## 15. Corrections",
                            "\n\n### 14.24 E3. This addendum\n\n\"beta quote here.\"\n\n## 15. "
                            "Corrections")
    assert with_own.count("### 14.24 E3.") == 1
    ad.check(with_own, ROWS)


def test_missing_section_and_wrong_section() -> None:
    assert "without a row: 14.23" in aborts(ad.check, TEXT, ROWS[:2])
    moved = [ROWS[0], ("14.22", "detail", "descriptive", "beta quote here."), ROWS[2]]
    assert "not inside section 14.22" in aborts(ad.check, TEXT, moved)


def test_quote_copies_and_class() -> None:
    twice = TEXT.replace("### 14.23 E1. Second\n\n", "### 14.23 E1. Second\n\nalpha detail.\n\n")
    assert "2 copies" in aborts(ad.check, twice, ROWS)
    bad = [*ROWS[:2], ("14.23", "second", "exploratory", "beta quote here.")]
    assert "is not one of" in aborts(ad.check, TEXT, bad)
    pipe = [*ROWS[:2], ("14.23", "sec|ond", "post hoc", "beta quote here.")]
    assert "a field holds" in aborts(ad.check, TEXT, pipe)


def test_rows_classes_and_code_pins() -> None:
    ad.check_code()
    assert {r[0] for r in ad.ROWS} == {"14.22", "14.23"}
    assert [ad.e3.base(r[2]) for r in ad.ROWS] == ["pre-specified", "pre-specified",
                                                   "descriptive", "post hoc"]


def test_main_refuses_existing_output() -> None:
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "x_report.md").write_text("")
        res = Path(d) / "RESULTS.md"
        res.write_text(TEXT)
        assert "exists" in aborts(ad.main, ["--results", str(res), "--out", str(Path(d) / "x")])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {exc!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
