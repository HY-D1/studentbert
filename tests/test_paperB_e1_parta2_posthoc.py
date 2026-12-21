from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

from analysis import paperB_e1_parta2 as a2
from analysis import paperB_e1_parta2_posthoc as ph
from tests import test_paperB_e1_parta as ta

CELL_COLS = ("estimator", "track", "target", "seed", "view", "rho")


def write(p: Path, cols, rows) -> Path:
    with p.open("w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)
    return p


def table(root: Path, flip_k: int = 16, drop: bool = False, dup: bool = False) -> Path:
    rows = []
    for k in a2.KS:
        for t in a2.TARGETS:
            for s in a2.SEEDS:
                rows.append(("kt", f"{t}:scratch:s{s}", "L2", k, 99.0, -99.0, 198.0))
                for i, src in enumerate(a2.TARGETS):
                    ref = -i if (k == flip_k and t == "ednet" and s == 1) else i
                    rows.append(("kt", f"{t}:src:{src}:s{s}", "L2", k, float(i), float(ref), 0))
                rows.append(("kt", f"{t}:src:ednet:s{s}", "L1", k, 0.0, 5.0, 5.0))
    if dup:
        rows.append(rows[1])
    return write(root / "e1_parta_a2.tsv", a2.pa.COLS, rows[:-2] if drop else rows)


def cells(root: Path, ours_shift: str = "0") -> Path:
    rows = []
    for k in a2.KS:
        mine = str(float(a2.RECORDED_123[k][0]) + float(ours_shift))
        for t in a2.TARGETS:
            ref = "0.1" if t in a2.TARGETS[:3] else "-0.2"
            for s in a2.SEEDS:
                rows.append((f"nleep_k{k}_kt_causal", "B", t, s, "pretrained", mine))
                rows.append((f"nleep_ref_k{k}_kt_causal", "B", t, s, "pretrained", ref))
                rows.append((f"nleep_ref_k{k}_kt_causal", "B", t, s, "practical", "0.9"))
    return write(root / "e1_parta_a2_eval_cells.tsv", CELL_COLS, rows)


def args(root: Path, out: str = "ph.md") -> list[str]:
    return ["--table", str(root / "e1_parta_a2.tsv"), "--cells",
            str(root / "e1_parta_a2_eval_cells.tsv"), "--out", str(root / out)]


def test_report() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        table(root)
        cells(root)
        ta.quiet(ph.main, [*args(root), "--no-pin"])
        md = (root / "ph.md").read_text()
        assert md.startswith(ph.TITLE + "\n\n")
        assert "| 4 | 21 | +1.0000 | +1.0000 | +1.0000 | 0 of 21 |" in md
        assert "| 16 | 21 | +0.9048 | -1.0000 | +1.0000 | 1 of 21 |" in md
        assert "| assist2017 | -0.1837 | +0.1000 | -0.1531 | +0.1000 | -0.3197 | +0.1000 |" in md
        assert "| targets with a mean below 0 | 7 of 7 | 4 of 7 | 7 of 7 | 4 of 7 | 7 of 7 | " \
               "4 of 7 |" in md
        assert "exist" in ta.aborts(ph.main, [*args(root), "--no-pin"])


def test_aborts() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        table(root)
        cells(root)
        assert "md5" in ta.aborts(ph.main, args(root, "a.md"))
        table(root, drop=True)
        assert "do not form" in ta.aborts(ph.main, [*args(root, "b.md"), "--no-pin"])
        table(root, dup=True)
        assert "appears twice" in ta.aborts(ph.main, [*args(root, "d.md"), "--no-pin"])
        table(root)
        cells(root, ours_shift="0.001")
        assert "not the 12.3 cells" in ta.aborts(ph.main, [*args(root, "c.md"), "--no-pin"])
        p = root / "e1_parta_a2_eval_cells.tsv"
        cells(root)
        p.write_text("".join(p.read_text().splitlines(keepends=True)[:-3]))
        assert "lacks 3" in ta.aborts(ph.main, [*args(root, "e.md"), "--no-pin"])
        rows = cells(root).read_text().splitlines(keepends=True)
        p.write_text("".join(rows[:2] + [rows[1].replace("\t42\t", "\t1\t")] + rows[3:]))
        assert "lacks 3" in ta.aborts(ph.main, [*args(root, "f.md"), "--no-pin"])
        assert not any((root / f"{x}.md").exists() for x in "abcdef")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
