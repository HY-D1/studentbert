from __future__ import annotations

import csv
import hashlib
import re
import sys
import textwrap
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "d0d4448f22f9794c63373cf6aacd3589"
BF = Path("benchmark_final")
REPORT = BF / "c1_skill_table_report.md"
WM = BF / "warning_metrics.tsv"
COV = BF / "warning_metrics_coverage.tsv"
PINNED = {
    Path("docs/paperB_c1_skill_table_design.md"): "0e124aa5496c3d03376a0d0dbe36e21e",
    Path("analysis/paperB_c1_skill_table.py"): "8d97cfa3f70ff8be48a2cb68b0410224",
    Path("tests/test_paperB_c1_skill_table.py"): "542dae18af8b83b576453b152a6f1f05",
    Path("tools/strip_skill_table.py"): "f0fb305ec90ec66ae0407ff0b2925d6d",
    Path("slurm/generators/gen_c1_ownreset_jobs.sh"): "ec0b044ccbbd73a01f6aa492cea69968",
    REPORT: "32a0bf30092d1962d01e26b731e2cf5e",
    BF / "c1_skill_table_seeds.tsv": "cc8c2cde3678ec0c81f5cc89f6dfb81b",
    BF / "c1_skill_table_rankings.tsv": "d37a929dfeab9e7f6a07e808fa020593",
    BF / "executions.tsv": "92a3e5250b50727f911fe6f09d4b225b",
    BF / "early_ft_epochs.tsv": "602d8f8e997384835453edcc45e8e6da",
    Path("tg1_layerdiag7_kt_algebra2005.jsonl"): "ecbbf30f57b56f161db30f9c821d8a8f",
    Path("tg1_layerdiag7_kt_algebra2006.jsonl"): "d8cfac6ef74cdf7d0490dff70d263e94",
    Path("tg1_layerdiag7_kt_assist2009.jsonl"): "0a61fd7bc75c508e7dceb64ba404457c",
    Path("tg1_layerdiag7_kt_assist2017.jsonl"): "3c9c8916de6c7d903b4d4cec7cb5b668",
    Path("tg1_layerdiag7_kt_bridge2006.jsonl"): "8cc27fea6b99bced665e313fc9515a16",
    Path("tg1_layerdiag7_kt_ednet.jsonl"): "20320c12174d9dc7e90f707665518caf",
    Path("tg1_layerdiag7_kt_junyi.jsonl"): "29bb71a86174307385c52fbf50bbcefd",
}
CORRECTION_PINS = {
    Path("tests/test_paperB_stats.py"): "ff60fb0f3b761de5c0c6428a4e7d8c2b",
    Path("analysis/paperB_stats.py"): "ac3eefdebfc1b37130fc8a3374f6fe49",
    WM: "e0f40b73114194830b854e155a47c4b7",
    COV: "4865675cb63b56d50ed18ccb719bb505",
}
HEAD = "### 14.8 C1. Own-encoder skill-table control"
LAST = "### 14.7 F1. Shift and estimation parts of each estimator's regret (provisional)"
TITLE = "# C1: own-encoder skill-table control"
OLD_TEST_MD5 = "test_paperB_stats.py 555e5fde216fc62f5a449b690091688d"
NAMES = {"StudentBERT": "StudentBERT (retrospective)",
         "42,1,2": "NLP, seeds 42, 1, 2 (prospective)",
         "3,4,5": "NLP, seeds 3, 4, 5", "6,7,8": "NLP, seeds 6, 7, 8"}
WM_COLS = ("precision", "recall", "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo",
           "auprc_hi")
COV_COLS = ("always_regret", "rule_regret", "margin_regret")
ROUNDING = [
    "NLP, seeds 6, 7, 8, epoch 3, AUROC: 0.815, printed 0.81, by the rule 0.82",
    "NLP, seeds 6, 7, 8, frozen margin, AUROC: 0.715, printed 0.71, by the rule 0.72",
]
CHECKS = [
    "| assist2017 | -0.0027 | -0.0055 to +0.0001 | 1/6 | 3 (2) |",
    "| algebra2005 | -0.0065 | -0.0173 to +0.0000 | 1/6 | 7 (3) |",
    "| bridge2006 | -0.0008 | -0.0012 to -0.0003 | 0/6 | 2 (2) |",
    "| algebra2006 | -0.0029 | -0.0058 to -0.0004 | 0/6 | 2 (2) |",
    "| assist2017 | ednet | +0.0057 | +0.0037 to +0.0079 | 6/6 |",
    "| algebra2006 | junyi | +0.0046 | +0.0023 to +0.0067 | 6/6 |",
    "| assist2017 | 5/6 | 4/6 |",
    "| algebra2006 | 1/6 | 6/6 |",
    "| hscore | rho | +0.5221 | +0.4320 | -0.0901 | [-0.2245, +0.0255] |",
    "| hscore | top1 | 11/21 | 12/21 | +1 | [-7, +8] of 21 |",
    "| hscore | regret | 0.0012 | 0.0018 | +0.0006 | [-0.0001, +0.0015] |",
    "| logme | rho | +0.4507 | +0.3469 | -0.1037 | [-0.2415, +0.0051] |",
    "| logme | regret | 0.0017 | 0.0022 | +0.0005 | [-0.0009, +0.0017] |",
    ("| assist2017 | hscore | assist2017, assist2017, assist2017 | 0.0057 0.0057 0.0057 | "
     "0.0057 |"),
    ("| assist2017 | logme | assist2017, assist2017, assist2017 | 0.0057 0.0057 0.0057 | "
     "0.0057 |"),
    "| algebra2006 | hscore | algebra2006, junyi, junyi | 0.0046 0.0000 0.0000 | 0.0015 |",
    "| algebra2006 | logme | algebra2006, junyi, assist2017 | 0.0046 0.0000 0.0072 | 0.0039 |",
    "- assist2017: failure mode survives (mean regret above 0.001 for hscore, logme); "
    "early-lead pattern survives (5/6 seeds, needs 5).",
    "the early epoch file reproduces the 12.8 epoch 1, 2, 3 and 20 rows",
]
INTRO = (
    "Task: Prof. Hazra with Dr. Dinesh (task list of 2026-11-30, C1): the own encoder keeps its "
    "trained skill embeddings while every foreign encoder starts its skill table at random, which "
    "alone could explain why the own encoder leads at epoch 1 and then loses; reset the own "
    "encoder's table too and report whether the failure mode survives. Design: "
    "docs/paperB_c1_skill_table_design.md (commit 5c09bde) fixed the treatment, the pilot gate, "
    "the three outcomes and both survival rules before any C1 code or run existed. The table was "
    "removed from a copy of each own checkpoint by tools/strip_skill_table.py (commit 0a68255; "
    "3 tensors removed, 79 of 82 kept, per encoder); after the pilot gate passed, the 42 "
    "fine-tunes (7 targets x 6 seeds, N=3000, 20 epochs, the grid recipe of 12.1) ran on "
    "2026-12-01 with scripts/finetune_edubert.py as it was before commit bc69195. "
    "analysis/paperB_c1_skill_table.py (commit 6c7cdd3) was written after the runs and was not "
    "run on real data before job 12450238 (its 5 tests passed in job 12450225). Evidence class: "
    "pre-specified, except that the estimator-side reset scores come from "
    "scripts/diagnose_logme.py runs of 2026-10-08 that predate the design; they were reused "
    "rather than rerun, had entered 12.13 as a feature, and had been reported only for Algebra "
    "2006 (12.9). Two readings the design left open were fixed in the script before the run and "
    "are stated in the report: the failure rule uses an estimator's mean regret over its three "
    "rankings, as in 12.12, and an encoder leads when it is ahead of every foreign encoder at "
    "that epoch on that seed. Own-reset AUCs are the 4 dp values of the logs.")
READ = (
    "_Read: resetting the own encoder's skill table lowers its fine-tuned test AUC on all 7 "
    "targets (-0.0008 to -0.0065, higher on at most 2/6 seeds), so the trained table helps the "
    "own encoder rather than explaining why foreign encoders win; on both failure targets the "
    "best foreign encoder's lead grows (EdNet +0.0057 on ASSISTments 2017, Junyi +0.0046 on "
    "Algebra 2006, 6/6 seeds each). With the table reset on both sides, the ASSISTments 2017 "
    "failure survives: H-score and LogME pick the reset own encoder on all three seeds (regret "
    "0.0057), and the early-lead pattern survives on 5/6 seeds, the design's minimum. On Algebra "
    "2006 the failure rule is met on the mean only (H-score 0.0015, from one seed of three at "
    "0.0046; LogME 0.0039), the target is a near tie, and the early-lead pattern does not survive "
    "(1/6 seeds, against 6/6 for the own encoder). Over the 21 rankings of each estimator the "
    "reset lowers rho (H-score -0.0901 [-0.2245, +0.0255], LogME -0.1037 [-0.2415, +0.0051]) "
    "and moves top-1 by +1 and regret by +0.0006 and +0.0005; every change interval includes "
    "zero, so these changes are inconclusive. The reset keeps every other trained layer, so the "
    "remaining preference for the own encoder can still come from in-domain pretraining of those "
    "layers (the design's limitation). For D3, ASSISTments 2017 stays the robust failure after "
    "the control._")
NUM = re.compile(r"\d+(?:\.\d+)?")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def tie(v: str, places: int) -> tuple[str, str] | None:
    shown = f"{float(v):.{places}f}"
    rule = str(Decimal(v).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
    return (shown, rule) if shown != rule else None


def rounding_scan() -> list[str]:
    out, seen = [], set()
    for r in csv.DictReader(WM.read_text().splitlines(), delimiter="\t"):
        name = NAMES.get(r["data"], r["data"])
        cols = [c for c in WM_COLS if r[c] != ""]
        if r["data"] not in seen:
            seen.add(r["data"])
            cols.append("prevalence")
        for c in cols:
            t = tie(r[c], 2)
            if t:
                label = c.replace("auroc", "AUROC").replace("auprc", "AUPRC")
                out.append(f"{name}, {r['signal']}, {label}: {r[c]}, printed {t[0]}, "
                           f"by the rule {t[1]}")
    for r in csv.DictReader(COV.read_text().splitlines(), delimiter="\t"):
        d = 4 if r["data"] == "StudentBERT" else 2
        for c in COV_COLS:
            t = tie(r[c], d)
            if t:
                out.append(f"{NAMES.get(r['data'], r['data'])}, epoch {r['epoch']}, {c}: {r[c]}, "
                           f"printed {t[0]}, by the rule {t[1]}")
    return out


def corrections(src: str) -> list[str]:
    for p, m in CORRECTION_PINS.items():
        pinned(p, m)
    if src.count(OLD_TEST_MD5) != 1:
        sys.exit("ABORT: section 14 does not cite the old test md5 exactly once; nothing written")
    found = rounding_scan()
    if found != ROUNDING:
        sys.exit("ABORT: the 12.20 rounding scan gives\n  " + "\n  ".join(found)
                 + "\nnot the recorded list; nothing written")
    L = ["#### Corrections to earlier sections", ""]
    L += wrap("Recorded here because earlier sections are never edited. Section 14 (Files) cites "
              f"{OLD_TEST_MD5}, the version job 12270247 ran (commit 0542df5). The test was "
              "changed afterwards with approval (commit eeacb0e): its smoke test reads a quote "
              "fixture instead of the live RESULTS.md, and its md5 is now "
              f"{CORRECTION_PINS[Path('tests/test_paperB_stats.py')]}. analysis/paperB_stats.py "
              f"is unchanged ({CORRECTION_PINS[Path('analysis/paperB_stats.py')]}), so no number "
              "in section 14 changes.")
    L += [""] + wrap("12.20 prints its values with Python's format, which rounds the stored binary "
                     "value, so a value exactly halfway rounds down where this record's rule "
                     "(ties half away from zero) rounds up. A scan of every printed value in "
                     f"warning_metrics.tsv ({CORRECTION_PINS[WM]}) and "
                     f"warning_metrics_coverage.tsv ({CORRECTION_PINS[COV]}) at the precision "
                     f"12.20 prints finds {len(ROUNDING)} such values:")
    L += [f"- {x}" for x in ROUNDING]
    L += [""] + wrap("No count, rule or decision changes; 14.4 already prints the values by the "
                     "rule, and text quoting the 12.20 display should use the values above.")
    return L


def build(src: str) -> str:
    for p, m in PINNED.items():
        pinned(p, m)
    report = REPORT.read_text()
    flat = " ".join(report.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(report)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    lines = report.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit("ABORT: the report does not start with its title; nothing written")
    body = ["#### " + ln[3:] if ln.startswith("## ") else ln for ln in lines[2:]]
    if any(ln.startswith("#") and not ln.startswith("#### ") for ln in body):
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p.name} {m}" for p, m in PINNED.items())
                     + ".")
    L += [""] + wrap("Report as written by analysis/paperB_c1_skill_table.py, its title replaced "
                     "by this heading and its headings lowered two levels:")
    L += [""] + body + [""] + wrap(READ) + [""] + corrections(src)
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.8")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 14.7; nothing written")
    out = src + build(src)
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.8")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
