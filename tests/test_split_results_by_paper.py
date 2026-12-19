from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

from tools import split_results_by_paper as sp

TEXT = ("# Results\n\nintro\n\n## 1. One\n\nalpha\n\n### 1.1 One sub\n\nbeta\n\n"
        "## 2. Two\n\ngamma\n")
ASSIGN = {"head": "S", "1": "B", "1.1": "C", "2": "B"}


def split(text: str, assign: dict) -> tuple[Path, str | None]:
    d = Path(tempfile.mkdtemp())
    (d / "RESULTS.md").write_text(text)
    old = sp.ASSIGN
    sp.ASSIGN = assign
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sp.main(["--results", str(d / "RESULTS.md"), "--out", str(d)])
        return d, None
    except SystemExit as e:
        return d, str(e.code)
    finally:
        sp.ASSIGN = old


def test_sections_are_copied_verbatim() -> None:
    d, err = split(TEXT, ASSIGN)
    assert err is None, err
    b = (d / sp.FILES["B"]).read_text()
    assert b.endswith("## 1. One\n\nalpha\n\n## 2. Two\n\ngamma\n"), b
    assert "### 1.1 One sub\n\nbeta\n\n" in (d / sp.FILES["C"]).read_text()
    assert "intro" in (d / sp.FILES["S"]).read_text()


def test_aborts() -> None:
    _, err = split(TEXT.replace("## 2. Two", "## Two"), ASSIGN)
    assert err and "headings without a section number" in err, err
    _, err = split(TEXT, {k: v for k, v in ASSIGN.items() if k != "2"})
    assert err and "unassigned ['2']" in err, err
    _, err = split(TEXT, {**ASSIGN, "3": "B"})
    assert err and "absent ['3']" in err, err


def test_mislevelled_section_heading_aborts() -> None:
    for bad in ("#### 12.34 Halving", "# 3. Three"):
        _, err = split(TEXT + f"\n{bad}\n\ndelta\n", ASSIGN)
        assert err and "outside a ## or ### heading" in err and bad in err, (bad, err)
    d, err = split(TEXT.replace("gamma", "gamma\n\n#### 1. Report part\n\nx"), ASSIGN)
    assert err is None, err


def main() -> None:
    tests = [test_sections_are_copied_verbatim, test_aborts,
             test_mislevelled_section_heading_aborts]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
