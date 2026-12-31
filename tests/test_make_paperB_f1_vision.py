from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from analysis import make_paperB_f1_vision as f1

REPO = Path(__file__).resolve().parents[1]
KT_NLP = {("KT per ranking", "hscore"): ("0.16", "+0.02"),
          ("KT per ranking", "logme"): ("0.17", "+0.09"),
          ("NLP", "hscore"): ("0.55", "+0.25"), ("NLP", "logme"): ("0.56", "+0.18")}
HEAD_KT = "#### Outcome 4: F1 on the same rankings"
HEAD_VIS = "#### Outcome 4. F1 vision bars (mean gold; definition of RESULTS.md 14.7)"
HEAD_FINAL = "##### Final gold: Outcome 4. F1 vision bars (mean gold; definition of RESULTS.md 14.7)"


def vision_rows() -> list[str]:
    out, n = [], 0
    for zoo in f1.ZOOS:
        for tgt in f1.TARGETS:
            for est in f1.ESTIMATORS:
                n += 1
                out.append(f"| {zoo} | {tgt} | {est} | 0.{n:02d} | -0.{n:02d} | 0.{n:04d}1 | "
                           f"-0.{n:04d}2 |")
    return out


def fixture(kt_lines: list[str] | None = None, vis_lines: list[str] | None = None) -> str:
    if kt_lines is None:
        kt_lines = []
        for (dom, est), (s, e) in KT_NLP.items():
            kt_lines += [f"| {dom} | {est} | regret | total | 1 [0, 2]; 0 to 2 | 0.90 [0, 1]; 0 to 1 |",
                         f"| {dom} | {est} | regret | shift | 1 [0, 2]; 0 to 2 | {s} [0, 1]; 0 to 1 |",
                         f"| {dom} | {est} | regret | est | +1 [0, 2]; 0 to 2 | {e} [0, 1]; 0 to 1 |",
                         f"| {dom} | {est} | ties as zero | shift | 1 [0, 2]; 0 to 2 | 0.99 [0, 1]; 0 to 1 |"]
        kt_lines.append("| KT seed mean | hscore | regret | shift | 1 [0, 2]; 0 to 2 | 0.98 [0, 1]; 0 to 1 |")
    if vis_lines is None:
        vis_lines = vision_rows()
    return "\n".join([
        "### 14.9 A1/A2. Frozen reference", "", HEAD_KT, "",
        "| domain | estimator | variant | part | raw [95% CI]; range | normalized [95% CI]; range |",
        "|---|---|---|---|---|---|", *kt_lines, "",
        "| target | seed | shift (reference regret) | hscore estimation | logme estimation |",
        "|---|---|---|---|---|", "| junyi | 42 | 0.000000 | +0.000000 | +0.000000 |", "",
        "### 14.10 C2. Next", "", "### 14.14 C6. Vision", "", HEAD_VIS, "",
        "| zoo | target | estimator | shift | estimation | shift normalized | estimation normalized |",
        "|---|---|---|---|---|---|---|", *vis_lines, "",
        "#### Outcome 5. Published accuracies", "", "| a | b |", "|---|---|", "| 1 | 2 |", "",
        "### 14.33 Final gold", "", HEAD_FINAL, "",
        "| zoo | target | estimator | shift | estimation | shift normalized | estimation normalized |",
        "|---|---|---|---|---|---|---|", *(ln.replace("0.0", "0.5") for ln in vis_lines), "",
        "##### Final gold: Outcome 5. Published accuracies", ""])


def pins_for(text: str) -> dict:
    out = {}
    for key, (head, end, _) in f1.PINS.items():
        i = text.index(head)
        out[key] = (head, end, hashlib.md5(text[i:text.index(end, i)].encode()).hexdigest())
    return out


def expect_abort(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError("expected an ABORT, got none")


def by_key(recs: list[dict]) -> dict:
    return {(r["group"], r["estimator"], r["part"]): r["value"] for r in recs}


def test_parse_fixture():
    text = fixture()
    recs, _ = f1.parse(text, pins_for(text))
    got = by_key(recs)
    assert len(recs) == len(got) == 40, len(recs)
    for (dom, est), (s, e) in KT_NLP.items():
        assert got[(dom, est, "shift")] == s and got[(dom, est, "estimation")] == e
    assert got[("standard cifar100", "hscore", "shift")] == "0.00011"
    assert got[("hetero bloodmnist", "logme", "estimation")] == "-0.00162"
    assert not {"0.99", "0.98", "0.90"} & set(got.values())
    assert [r["group"] for r in recs[:4]] == ["KT per ranking"] * 2 + ["NLP"] * 2


def test_abort_on_missing_row():
    vis = vision_rows()
    text = fixture(vis_lines=vis[:5] + vis[6:] + ["| hetero | other | hscore | 1 | 1 | 1 | 1 |"])
    msg = expect_abort(f1.parse, text, pins_for(text))
    assert "0 rows for standard | eurosat | logme" in msg, msg
    kt = [ln for ln in fixture().splitlines() if ln.startswith("| NLP | logme | regret | est ")]
    text = fixture().replace(kt[0] + "\n", "")
    msg = expect_abort(f1.parse, text, pins_for(text))
    assert "0 rows for NLP | logme | regret | est" in msg, msg


def test_abort_on_duplicate_row():
    vis = vision_rows()
    text = fixture(vis_lines=vis[:15] + [vis[3]])
    msg = expect_abort(f1.parse, text, pins_for(text))
    assert "2 rows for standard | pets | logme" in msg, msg


def test_abort_on_changed_section_md5():
    text = fixture()
    pins = pins_for(text)
    changed = text.replace("| 0.16 [0, 1]", "| 0.15 [0, 1]")
    assert changed != text
    msg = expect_abort(f1.parse, changed, pins)
    assert "14.9 changed" in msg and "nothing written" in msg, msg
    msg = expect_abort(f1.section, text.replace("0.00011 |", "0.00019 |"), "14.14", pins)
    assert "14.14 changed" in msg, msg


def test_every_plotted_value_is_in_its_section():
    text = fixture()
    recs, texts = f1.parse(text, pins_for(text))
    for r in recs:
        assert r["value"] in texts[r["key"]], r
    bad = dict(recs[0], value="9.9999")
    msg = expect_abort(f1.check_verbatim, [bad], texts)
    assert "9.9999" in msg, msg


def test_real_results_has_every_row():
    recs, texts = f1.parse((REPO / "RESULTS.md").read_text(encoding="utf-8"))
    vis = [r for r in recs if r["key"] == "14.14"]
    assert len(vis) == 32 and len({(r["group"], r["estimator"]) for r in vis}) == 16
    kt = [r for r in recs if r["key"] == "14.9"]
    assert len(kt) == 8 and {r["group"] for r in kt} == {"KT per ranking", "NLP"}
    got = by_key(recs)
    assert got[("KT per ranking", "hscore", "shift")] == "0.16"
    assert got[("KT per ranking", "hscore", "estimation")] == "+0.02"
    assert got[("NLP", "logme", "estimation")] == "+0.18"
    assert got[("standard cifar100", "logme", "estimation")] == "-0.2653"
    assert got[("hetero bloodmnist", "hscore", "shift")] == "1.3115"
    for r in recs:
        assert r["value"] in texts[r["key"]], r


def test_final_gold_section():
    text = fixture()
    recs, texts = f1.parse(text, pins_for(text), "14.33")
    got = by_key(recs)
    assert list(texts) == ["14.9", "14.33"] and len(got) == 40
    assert got[("standard cifar100", "hscore", "shift")] == "0.50011"
    recs, _ = f1.parse((REPO / "RESULTS.md").read_text(encoding="utf-8"), key="14.33")
    got = by_key(recs)
    assert got[("hetero bloodmnist", "hscore", "shift")] == "1.1215"
    assert got[("standard bloodmnist", "logme", "estimation")] == "-1.0132"
    assert got[("NLP", "logme", "estimation")] == "+0.18"
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "f1"
        f1.main(["--results", str(REPO / "RESULTS.md"), "--out", str(prefix), "--vision", "14.33"])
        for name in ("f1.tsv", "f1_caption.txt"):
            out = (Path(tmp) / name).read_text()
            assert "39129b1e3531fd64d8897de0a3fb13ad" in out and "14.14" not in out, name


def test_main_writes_outputs_and_refuses_overwrite():
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(Path(tmp) / "fig" / "f1_vision")
        f1.main(["--results", str(REPO / "RESULTS.md"), "--out", prefix])
        names = sorted(p.name for p in (Path(tmp) / "fig").iterdir())
        assert names == ["f1_vision.pdf", "f1_vision.png", "f1_vision.tsv",
                         "f1_vision_caption.txt"], names
        lines = (Path(tmp) / "fig" / "f1_vision.tsv").read_text().splitlines()
        assert lines[0].startswith("# Generated by analysis/make_paperB_f1_vision.py")
        assert "8fec7c326e27088fd056fbdff76a218c" in lines[0]
        assert "cee4d7b38218edd708be1bf20238e795" in lines[0]
        assert lines[1].split("\t") == list(f1.COLUMNS) and len(lines) == 42
        msg = expect_abort(f1.main, ["--results", str(REPO / "RESULTS.md"), "--out", prefix])
        assert "already exist" in msg, msg


def main() -> None:
    tests = [test_parse_fixture, test_abort_on_missing_row, test_abort_on_duplicate_row,
             test_abort_on_changed_section_md5, test_every_plotted_value_is_in_its_section,
             test_real_results_has_every_row, test_final_gold_section,
             test_main_writes_outputs_and_refuses_overwrite]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
