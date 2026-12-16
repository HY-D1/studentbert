from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "9f17093ecde59139acda934606b82b1a"
BF = Path("benchmark_final")
REPORT = BF / "c4_lr_sweep_report.md"
BOOT = BF / "c4_pair_bootstrap_report.md"
PINNED = {
    Path("docs/paperB_c4_lr_sweep_design.md"): "a1e029c25bdf3a4a241a3759dadced25",
    Path("docs/paperB_c4_lr_sweep_amendment1.md"): "249b04821ec3b829be1256075290d721",
    Path("docs/paperB_c4_lr_sweep_amendment2.md"): "dde0aba96e6f57db0742528f4150f8b6",
    Path("slurm/generators/gen_c4_lr_jobs.sh"): "e2ea2a1cb9f747abd2939eb4ef72087d",
    Path("tools/c4_pilot_gate.py"): "3713dc4472906d4ad900e5a0325a2d9d",
    Path("tests/test_c4_pilot_gate.py"): "c75791a6466b46af235560b424ff1e0d",
    Path("analysis/paperB_c4_lr_sweep.py"): "9ad747fb86114845430d3eaa5eac25e7",
    Path("tests/test_paperB_c4_lr_sweep.py"): "eb0d58b36b09845a7f6a8523c742c257",
    Path("scripts/paperB_c4_pair_bootstrap.py"): "896fe8a1627a8695a799bad7a583f6a6",
    Path("tests/test_paperB_c4_pair_bootstrap.py"): "9e09cef06fbcd75861eb1db9fee0471e",
    Path("scripts/finetune_edubert.py"): "6e2f70315b430e873c2e94f032309aed",
    Path("scripts/split_bootstrap_kt.py"): "6186d3ae72fdc997407762d1d4f35fad",
    BF / "executions.tsv": "92a3e5250b50727f911fe6f09d4b225b",
    BF / "early_ft_epochs.tsv": "602d8f8e997384835453edcc45e8e6da",
    BF / "frozen_gold_cells.tsv": "46008bbac2b0e3fba6b62b7f52359d73",
    Path("tg1_layerdiag7_kt_algebra2005.jsonl"): "ecbbf30f57b56f161db30f9c821d8a8f",
    Path("tg1_layerdiag7_kt_algebra2006.jsonl"): "d8cfac6ef74cdf7d0490dff70d263e94",
    Path("tg1_layerdiag7_kt_assist2009.jsonl"): "0a61fd7bc75c508e7dceb64ba404457c",
    Path("tg1_layerdiag7_kt_assist2017.jsonl"): "3c9c8916de6c7d903b4d4cec7cb5b668",
    Path("tg1_layerdiag7_kt_bridge2006.jsonl"): "8cc27fea6b99bced665e313fc9515a16",
    Path("tg1_layerdiag7_kt_ednet.jsonl"): "20320c12174d9dc7e90f707665518caf",
    Path("tg1_layerdiag7_kt_junyi.jsonl"): "29bb71a86174307385c52fbf50bbcefd",
    REPORT: "9b0b8d7cbc969e55b32d028134ba0938",
    BF / "c4_lr_sweep_values.tsv": "65b306fe583090d1ee44b51dddacf2db",
    BF / "c4_lr_sweep_rankings.tsv": "d6063f00aa8b2e056a9a70e396158a79",
    BF / "c4_lr_sweep_pairs.tsv": "f6e4a212aeeea1f37433cc7f694a5481",
    BOOT: "c14b7c86db75bce093c7863bd424f062",
    BF / "c4_pair_bootstrap_summary.tsv": "9c43394773d7c09e53d0e886c86069a7",
    BF / "c4_pair_bootstrap_checks.json": "4dce2aed477c03066abfa631e6b4ab13",
}
HEAD = "### 14.11 C4. Learning-rate sweep for the StudentBERT fine-tuned gold"
LAST = "### 14.10 C2. The warning rule against racing at matched compute"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# C4: learning-rate sweep for the StudentBERT fine-tuned gold"
BOOT_TITLE = ("# C4 outcome 4: learner-level bootstrap of the failure pairs (D3 rule, three "
              "seeds)")
CHECKS = [
    "Checks passed: the layer files reproduce 12.3 (H-score +0.5221, 11/21, 0.0012; LogME "
    "+0.4507, 10/21, 0.0017);",
    "the gap +0.2806 [+0.1412, +0.4388], both estimators); 294 C4 logs, one per run of the grid",
    "No C4 run failed (every log has 20 epochs and a test AUC).",
    "- Ranking changes at 3e-4: 3 of 7 targets (assist2017, algebra2005, assist2009).",
    "- Ranking changes at 3e-3: 4 of 7 targets (algebra2005, bridge2006, assist2009, "
    "algebra2006).",
    "| assist2017 | 7 / 0 / 0 | assist2017 | ednet | +0.9048 | +0.9643 | no | +0.8095 | yes |",
    "| algebra2005 | 0 / 7 / 0 | junyi | junyi | +0.9048 | +0.9643 | yes | +0.8095 | no |",
    "- Sources per rate chosen, all 49: 3e-4 30, 1e-3 19, 3e-3 0.",
    "- Tuned ranking changes: 1 of 7 targets (assist2017).",
    "| hscore | rho_tuned | +0.5221 [+0.3605, +0.6735]; +0.4762 to +0.5853 | +0.4864 [+0.2738, "
    "+0.6837]; +0.4345 to +0.5615 | excludes zero |",
    "| hscore | top1 | 11/21: 0.5238 [0.1429, 0.8571]; 0.4444 to 0.6111 | 14/21: 0.6667 [0.3333, "
    "0.9524]; 0.6111 to 0.7778 |  |",
    "| hscore | regret | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.0009 [0.0002, 0.0018]; "
    "0.0005 to 0.0010 |  |",
    "| hscore | gap | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.3163 [+0.1259, "
    "+0.5272]; +0.2361 to +0.3730 | excludes zero |",
    "| logme | top1 | 10/21: 0.4762 [0.1429, 0.8095]; 0.3889 to 0.5556 | 13/21: 0.6190 [0.2857, "
    "0.9048]; 0.5556 to 0.7222 |  |",
    "| logme | gap | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.3061 [+0.1276, "
    "+0.5034]; +0.2302 to +0.3611 | excludes zero |",
    "- Reading rule: the H-score gap on the tuned gold keeps an interval that excludes zero, so "
    "the fixed recipe is not driving the Paper B result.",
    "| assist2017 | assist2017, assist2017, assist2017 | assist2017 (3e-4) | not a failure under "
    "the tuned gold |",
    "| algebra2006 | junyi (3e-4) | algebra2006 (3e-4) | +0.0019 | +0.0039 +0.0012 +0.0007 | 3/3 |",
    "Checks: 6 checkpoints, each reproducing its recorded test AUC (C4: the 4 dp log value; 1e-3: "
    "executions.tsv) within 4.67e-05 (limit 5e-05).",
    "| algebra2006 | junyi (3e-4) | algebra2006 (3e-4) | 131 | +0.0019 | [-0.0001, +0.0040] | "
    "0.9715 | 3/3 / 3/3 | near-tie (interval includes zero) |",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B, C4): run a learning-rate sweep for all "
    "source-target pairs, not only the failure targets, with 3 learning rates, and report whether "
    "the fine-tuned gold ranking changes, since a single fixed recipe is a standard reviewer "
    "objection. Design: docs/paperB_c4_lr_sweep_design.md (commit 7c12550, 2026-12-06) fixed the "
    "runs (49 pairs at 3e-4 and 3e-3, seeds 42, 1, 2, beside the recorded 1e-3 runs), the four "
    "outcomes and the reading rule before any C4 code or run existed; "
    "docs/paperB_c4_lr_sweep_amendment1.md (commit a77d781, with the job generator and the pilot "
    "gate) added a 14-run pilot on assist2017 at seed 42; docs/paperB_c4_lr_sweep_amendment2.md "
    "(commit 32d73f4, 2026-12-07, after the 294 runs finished) fixed the value sources and their "
    "precision, the tuned-rate tie rule, the intervals and the three-seed D3 rule for outcome 4. "
    "Amendment 2 states that only job states and per-log completeness had been seen; one "
    "exception it does not name: the pilot gate (job 12455976) printed the range of the 14 pilot "
    "runs' test AUC (0.6637 to 0.7018) with no run or rate attached, before amendment 2 was "
    "written, so the report's statement that no C4 test or validation AUC was read before "
    "amendment 2 holds except for that range. analysis/paperB_c4_lr_sweep.py and "
    "scripts/paperB_c4_pair_bootstrap.py with their tests (commit 43f8ab3, 2026-12-14) were not "
    "run on real data before job 12664870 (6 and 4 tests passed); job 12664886 ran the analysis "
    "and job 12664894 the learner bootstrap. Evidence class: pre-specified (design and both "
    "amendments committed before any C4 analysis code). Definitions in "
    "analysis/paperB_c4_lr_sweep.py: a ranking changes when the top-1 set differs or Kendall "
    "tau-b falls below the target's seed-noise reference (changes(), line 163); the tuned rate "
    "per source is the one with the highest three-seed mean best-epoch validation AUC, ties to "
    "1e-3 then 3e-4 (pick_rate(), line 204); an interval excludes zero when its lower bound is "
    "above zero or its upper bound below it (excludes_zero(), line 311). In "
    "scripts/paperB_c4_pair_bootstrap.py, a robust failure needs the learner-bootstrap interval "
    "to exclude zero and the best ahead on 3 of 3 seeds, otherwise near-tie (label(), line 98). "
    "The 294 C4 run logs at the code root are not in this file list; c4_lr_sweep_values.tsv "
    "records each one's md5, and the report's log checks (one log per run of the grid, 20 epochs "
    "and a test AUC each) and the bootstrap's re-scoring of 6 checkpoints are their content check.")
READ = (
    "_Read: on the tuned gold (rate chosen per source on validation, pick_rate()), the H-score "
    "gap between frozen and fine-tuned rank correlation is +0.3163 [+0.1259, +0.5272] against "
    "+0.2806 [+0.1412, +0.4388] on the recorded gold, and the LogME gap is +0.3061 [+0.1276, "
    "+0.5034]; both intervals exclude zero, so by the design's reading rule the fixed 1e-3 recipe "
    "is not driving the knowledge-tracing Paper B gap. On the tuned gold top-1 agreement is higher "
    "(H-score 14/21 against 11/21, regret 0.0009 against 0.0012; LogME 13/21 against 10/21), all "
    "of it on assist2017 (0 of 3 to 3 of 3 seeds for each estimator in c4_lr_sweep_rankings.tsv), "
    "and the fine-tuned rank correlation is close to the recorded one (H-score +0.4864 against "
    "+0.5221), with wider intervals for the rank correlation and the gap (H-score rho_tuned "
    "[+0.2738, +0.6837] against [+0.3605, +0.6735]). The gold is sensitive to the rate when the "
    "rate is fixed: against 1e-3, the ranking changes (changes()) on 3 of 7 targets at 3e-4 and 4 "
    "of 7 at 3e-3. Tuning chose 3e-4 for 30 of 49 sources, 1e-3 for 19 and 3e-3 for none, and the "
    "tuned ranking changes on only assist2017, where the fine-tuned best becomes assist2017 itself "
    "(at 3e-4) instead of ednet. H-score picks assist2017 on all three seeds, so ASSISTments 2017, "
    "one of the two Paper B failure targets, is not a failure under the tuned gold; this rests on "
    "three-seed means, and the report gives no margin or interval for it (the per-source values "
    "are in c4_lr_sweep_values.tsv). On algebra2006 the tuned best is junyi (3e-4) and H-score "
    "picks algebra2006 on all three seeds; the best is ahead by +0.0019 on 3/3 seeds, but the "
    "learner bootstrap interval [-0.0001, +0.0040] includes zero, so it is a near-tie, not a "
    "robust failure (label()). Limits: knowledge tracing only (NLP is out of the design's scope); "
    "the tuned gold is a three-seed mean compared with the six-seed recorded gold, so the "
    "differences in rank correlation, top-1, regret and interval width mix the rate with the seed "
    "count (algebra2005, all 7 sources at 1e-3, has Kendall tau-b +0.9048 against the recorded "
    "gold); 3e-4, the lower edge of the grid, was chosen for 30 of 49 sources, so the best rate "
    "may lie below the grid; the rate is chosen on the validation split that also picks the epoch "
    "(test AUC is not used to choose it); new-run test AUCs are 4 dp log values mixed with "
    "full-precision 1e-3 values (at most 0.00005 per value); the sweep varies only the learning "
    "rate of one recipe._")
NUM = re.compile(r"\d+(?:\.\d+)?")
HEADING = re.compile(r"^(#+) ")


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


def lower(ln: str) -> str:
    m = HEADING.match(ln)
    if not m:
        return ln
    if len(m.group(1)) not in (2, 3):
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def body_of(path: Path, title: str) -> list[str]:
    lines = path.read_text().rstrip("\n").split("\n")
    if lines[0] != title or lines[1] != "":
        sys.exit(f"ABORT: {path} does not start with its title; nothing written")
    return [lower(ln) for ln in lines[2:]]


def build() -> str:
    for p, m in PINNED.items():
        pinned(p, m)
    text = REPORT.read_text() + "\n" + BOOT.read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the reports do not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the reports: {extra}; nothing written")
    body = body_of(REPORT, TITLE)
    boot = ["###" + BOOT_TITLE, ""] + body_of(BOOT, BOOT_TITLE)
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p.name} {m}" for p, m in PINNED.items())
                     + ".")
    L += [""] + wrap("Report as written by analysis/paperB_c4_lr_sweep.py, its title replaced by "
                     "this heading and its headings lowered two levels, then the report of "
                     "scripts/paperB_c4_pair_bootstrap.py under its own title as a level-4 "
                     "heading:")
    L += [""] + body + [""] + boot + [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.11")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.10; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.10; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build().rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.11")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
