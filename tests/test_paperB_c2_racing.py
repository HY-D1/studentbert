from __future__ import annotations

import contextlib
import csv
import io
import random
import sys
import tempfile
from fractions import Fraction as F
from pathlib import Path

from analysis import paperB_c2_racing as c2
from analysis import regret_compute as rc

TARGETS = ("algebra2005", "algebra2006", "assist2009", "assist2017", "bridge2006", "ednet",
           "junyi")


def decision(bench: str, cluster: str, key: str, curves: dict, outcome: dict, margin=0.001,
             pick: str | None = None) -> rc.Decision:
    costs = {c: [10.0 * (e + 1) for e in range(len(v))] for c, v in curves.items()}
    pick = pick or sorted(curves)[0]
    order = [pick] + [c for c in sorted(curves) if c != pick]
    hs = {c: float(len(curves) - i) for i, c in enumerate(order)}
    return rc.Decision(bench, cluster, key, outcome, hs, curves, costs, 4.0,
                       lambda d, a, b, k: margin, pick=pick)


def sb_set(rng: random.Random) -> list[rc.Decision]:
    cands = [f"c{i}" for i in range(8)]
    out = []
    for t in TARGETS:
        outcome = {c: 0.7 + 0.002 * i + rng.random() * 0.001 for i, c in enumerate(cands)}
        for s in (42, 1, 2):
            curves = {c: [0.6 + 0.001 * i * e / 20 + rng.random() * 0.004 for e in range(1, 21)]
                      for i, c in enumerate(cands)}
            out.append(decision("studentbert", t, f"{t}/{s}", curves, outcome))
    return out


def nlp_set(rng: random.Random) -> list[rc.Decision]:
    cands = [f"m{i}" for i in range(7)]
    out = []
    for t in ("t0", "t1", "t2", "t3", "t4"):
        for p in ("cls", "mean"):
            outcome = {c: 80.0 + rng.random() * 5 for c in cands}
            curves = {c: [0.7 + rng.random() * 0.1 for _ in range(3)] for c in cands}
            out.append(decision("nlp", t, f"{t}/{p}/42", curves, outcome, margin=0.02))
    return out


def tsv_1227(path: Path, sets: dict) -> None:
    rows = []
    for bench, ds in sets.items():
        rs = rc.evaluate(bench, ds)
        front = rc.frontier(rs, False)
        rows += [{**r, "frontier": i in front} for i, r in enumerate(rs)]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


@contextlib.contextmanager
def patched(sb: list, nl: list, repro: dict | None = None):
    saved = (rc.studentbert, rc.nlp, c2.REPRO_1230, rc.BOOT)
    rc.studentbert = lambda *a: sb
    rc.nlp = lambda *a: nl
    c2.REPRO_1230 = {} if repro is None else repro
    rc.BOOT = 200
    try:
        yield
    finally:
        rc.studentbert, rc.nlp, c2.REPRO_1230, rc.BOOT = saved


def args(root: Path, out: Path) -> list[str]:
    f = root / "x.txt"
    f.write_text("x\n")
    return ["--out", str(out), "--trajectories", str(f), "--pairs", str(f), "--task2",
            *[str(f)] * 7, "--nlp-heads", *[str(f)] * 3, "--nlp-early", *[str(f)] * 3,
            "--nlp-scores", *[str(f)] * 3, "--regret-tsv", str(root / "rc.tsv"), "--no-pin"]


def aborts(fn, *a) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_brackets() -> None:
    assert c2.brackets(3, 7) == [(3, [(1, 1), (3, 1)]), (2, [(3, 1)])]
    assert c2.brackets(5, 8) == [(3, [(2, 1), (5, 1)]), (2, [(5, 1)])]
    assert c2.brackets(10, 8) == [(8, [(1, 2), (3, 1), (10, 1)]), (5, [(3, 1), (10, 1)]),
                                  (3, [(10, 1)])]
    assert c2.brackets(20, 8) == [(8, [(2, 2), (7, 1), (20, 1)]), (5, [(7, 1), (20, 1)]),
                                  (3, [(20, 1)])]


def test_hyperband_by_hand() -> None:
    curves = {"a": [0.9, 0.5, 0.5], "b": [0.1, 0.8, 0.8], "c": [0.2, 0.7, 0.7]}
    d = decision("x", "t", "t/1", curves, {"a": 1.0, "b": 3.0, "c": 2.0})
    choice, cost = c2.hyperband(d, 3)
    assert choice == {"b": F(2, 3), "c": F(1, 3)}, choice
    assert cost == 110, cost
    o = c2.outcome(d, (choice, cost))
    assert o["regret"] == F(1, 3) and o["zero"] == F(2, 3), o


def test_run_bracket_ties_go_to_hscore_order() -> None:
    curves = {"a": [0.5, 0.5], "b": [0.5, 0.5], "c": [0.1, 0.9]}
    d = decision("x", "t", "t/1", curves, {"a": 1.0, "b": 1.0, "c": 1.0}, pick="b")
    assert c2.run_bracket(d, ("a", "b", "c"), [(1, 1), (2, 1)]) == ("b", 20.0 + 10.0 + 10.0)


def test_verdict() -> None:
    comps = [{"row": {"method": "early leader", "param": "epoch 3"}, "diff": F(1, 10),
              "ci": (F(-1, 10), F(3, 10))},
             {"row": {"method": "successive halving", "param": "start 1"}, "diff": F(-1, 10),
              "ci": (F(-2, 10), F(1, 10))}]
    v = c2.verdict(comps, c2.RACING)
    assert v.startswith("racing dominates") and "early leader epoch 3 (inconclusive" in v, v
    assert c2.verdict(comps, c2.HALVING).startswith("the rule matches or beats racing")


def test_agreement() -> None:
    agree = decision("x", "t", "t/1", {"a": [0.9], "b": [0.5]}, {"a": 1.0, "b": 2.0}, pick="a")
    dis = decision("x", "u", "u/1", {"a": [0.4], "b": [0.5]}, {"a": 1.0, "b": 3.0}, pick="a")
    cells = c2.agreement("nlp", [agree, dis], 1)
    assert cells[0] == "1/2" and cells[1].startswith("1.00 [") and cells[2].startswith("2.00 ["), \
        cells
    assert cells[3].startswith("0.00 [") and cells[4].startswith("+2.00 ["), cells


def test_main_smoke() -> None:
    rng = random.Random(3)
    sb, nl = sb_set(rng), nlp_set(rng)
    with patched(sb, nl), tempfile.TemporaryDirectory() as d:
        root = Path(d)
        tsv_1227(root / "rc.tsv", {"studentbert": sb, "nlp": nl})
        out = root / "c2"
        with contextlib.redirect_stdout(io.StringIO()):
            c2.main(args(root, out))
        text = (root / "c2_report.md").read_text()
        assert "UNPINNED TEST RUN" in text and chr(0x2014) not in text
        hb = [ln for ln in text.splitlines() if ln.startswith("| Hyperband (factor 3) | R ")]
        assert sum("| 21/21 |" in ln for ln in hb) == 4 and sum("| 10/10 |" in ln for ln in hb) == 1
        assert text.count("- Verdict, all racing: ") == 2
        assert text.count("- Verdict, successive halving and Hyperband (A4 iii): ") == 2
        assert "### Agreement diagnostic" in text and "Reproduction checks passed" in text
        rows = (root / "c2.tsv").read_text().splitlines()
        assert len(rows) == 1 + len(c2.methods("studentbert")) + len(c2.methods("nlp")), len(rows)
        assert (root / "c2_figure.pdf").stat().st_size > 1000
        assert "exists" in aborts(c2.main, args(root, out))


def test_reproduction_aborts() -> None:
    rng = random.Random(4)
    sb, nl = sb_set(rng), nlp_set(rng)
    with patched(sb, nl), tempfile.TemporaryDirectory() as d:
        root = Path(d)
        tsv_1227(root / "rc.tsv", {"studentbert": sb, "nlp": nl[:-1]})
        assert "does not reproduce regret_compute.tsv" in aborts(c2.main, args(root, root / "o"))
    bad = {("studentbert", "early leader", "epoch 3"): "-0.0006 [-0.0011, -0.0001]"}
    with patched(sb, nl, bad), tempfile.TemporaryDirectory() as d:
        root = Path(d)
        tsv_1227(root / "rc.tsv", {"studentbert": sb, "nlp": nl})
        assert "12.30 prints" in aborts(c2.main, args(root, root / "o"))


def test_pins_abort() -> None:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "trajectories.tsv"
        f.write_text("x\n")
        assert "md5" in aborts(c2.check_pins, [f], False)


TESTS = [test_brackets, test_hyperband_by_hand, test_run_bracket_ties_go_to_hscore_order,
         test_verdict, test_agreement, test_main_smoke, test_reproduction_aborts, test_pins_abort]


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
