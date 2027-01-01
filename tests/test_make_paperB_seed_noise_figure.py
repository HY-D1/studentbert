from __future__ import annotations

import contextlib
import hashlib
import io
import tempfile
from pathlib import Path
from unittest.mock import patch

from analysis import make_paperB_seed_noise_figure as fig

HEAD, END, _ = fig.PINS["14.36"]
GAPS = {"knowledge tracing": ("+0.3000", "0.0005"), "NLP": ("+0.4000", "0.0005"),
        "NLP, own runs at 5e-5": ("+0.1000", "0.6000"), "NLP, own runs at the tuned rate": ("+0.1201", "0.0450"),
        "standard zoo": ("-0.1000", "1.0000"), "heterogeneous zoo": ("+0.1200", "0.0505")}


def fixture(change: dict | None = None) -> tuple[str, dict]:
    gaps = {**GAPS, **(change or {})}
    lines = [f"| {s} | all targets | {e} | 7 | {g} | +0.0500 | +0.1200 | {p} | -0.0300 |"
             for s, (g, p) in gaps.items() for e in fig.ESTIMATORS]
    text = "\n".join([HEAD, "", "| setting | version | estimator | targets | gap | mean | 95% | p | lowest |",
                      "|---|---|---|---|---|---|---|---|---|", *lines, "", "The gap is above.", ""])
    return f"### 14.36 x\n\n{text}{END}: y\n", {"14.36": (HEAD, END, hashlib.md5(text.encode()).hexdigest())}


def aborts(f, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            f(*a)
    except SystemExit as e:
        return str(e.code)
    return ""


def test_rows_are_read_in_order_and_disagreement_stops() -> None:
    got, _ = fig.parse(*fixture())
    assert [r["gap"] for r in got["logme"]] == [g for g, _ in GAPS.values()]
    for bad in (("+0.1201", "0.0500"), ("+0.1200", "0.0450"), ("-0.1000", "0.0100")):
        assert "do not agree" in aborts(fig.parse, *fixture({"standard zoo": bad})), bad
    text, pins = fixture()
    assert "changed" in aborts(fig.parse, text.replace("+0.3000", "+0.3001"), pins)


def test_bars_dots_and_p_are_the_recorded_values() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    got, _ = fig.parse(*fixture())
    with tempfile.TemporaryDirectory() as d, patch.object(plt, "close"):
        fig.draw(got["hscore"], "H-score", Path(d) / "a.pdf", Path(d) / "a.png")
        ax = plt.gcf().axes[0]
    bars = [(round(b.get_x(), 9), round(b.get_x() + b.get_width(), 9)) for b in ax.patches]
    assert bars == [(-0.03, 0.12)] * 6, bars
    dots = next(ln for ln in ax.lines if ln.get_marker() == "o")
    assert list(dots.get_xdata()) == [float(g) for g, _ in GAPS.values()]
    assert list(dots.get_ydata()) == list(range(6))
    assert [t.get_text() for t in ax.texts] == [f"p = {p}" for _, p in GAPS.values()]
    assert [t.get_position()[1] for t in ax.texts] == list(range(6))
    assert any(list(ln.get_xdata()) == [0.0, 0.0] for ln in ax.lines)
    assert [t.get_text() for t in ax.get_yticklabels()] == list(fig.LABELS.values())
    assert ax.get_xlabel() == "H-score gap"
    plt.close("all")


def test_end_to_end_writes_once() -> None:
    text, pins = fixture()
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "results.md"
        src.write_text(text)
        argv = ["--results", str(src), "--out", str(Path(d) / "out" / "fig")]
        assert aborts(fig.main, argv, pins) == ""
        assert {p.name for p in (Path(d) / "out").iterdir()} == {
            f"fig_{e}{x}" for e in fig.ESTIMATORS for x in (".pdf", ".png", ".tsv")}
        assert "already exist" in aborts(fig.main, argv, pins)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(failed > 0)
