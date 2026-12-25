from __future__ import annotations

import csv
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "f30868177a764569a96700339315328b"
HEAD = "### 14.26 D1. Practical significance on the run-based NLP golds of 14.25"
LAST = "### 14.25 C4. Learning-rate sweep on the NLP benchmark (run-based fine-tuned gold)"
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
REPORT = Path("benchmark_final/paperB_b9/nlp_lr_sweep_d1.md")
REPORT_MD5 = "ab9aec26342eb6fa6d75a1e99d4581d7"
TABLE = Path("benchmark_final/paperB_b9/nlp_lr_sweep_d1_failures.tsv")
TABLE_MD5 = "485ae6a57b4d84ad6844169923d0b343"
VALUES = Path("benchmark_final/paperB_b9/nlp_lr_sweep_values.tsv")
VALUES_MD5 = "5378abdb25a8c498b45492f9e25b5e51"
CHECKS = [
    ("Checks passed: 840 finished runs, one per run of the grid; the leave-one-seed-out choices are "
     "those of 14.25 (1.5e-5 178, 5e-5 32, 1.5e-4 0 (of 210)); the four mean regrets with interval "
     "and range equal 14.25."),
    ("| (b) 5e-5 | hscore | 30 | 23 | 3 | 9 | 0 | 20, 3, 9 | 3.72 [0.67, 6.89]; 2.30 to 4.65 | 3.72 "
     "[0.67, 6.89]; 2.30 to 4.65 | 0.95 (70) |"),
    ("| (b) 5e-5 | logme | 30 | 21 | 3 | 9 | 0 | 21, 3, 9 | 2.57 [0.60, 5.10]; 1.33 to 3.21 | 2.57 "
     "[0.60, 5.10]; 1.33 to 3.21 | 0.95 (70) |"),
    ("| (c) tuned | hscore | 30 | 20 | 6 | 6 | 0 | 20, 6, 6 | 3.17 [0.60, 5.74]; 2.25 to 3.96 | 3.17 "
     "[0.60, 5.74]; 2.25 to 3.96 | 0.88 (70) |"),
    ("| (c) tuned | logme | 30 | 21 | 5 | 5 | 0 | 21, 5, 5 | 3.56 [0.78, 6.35]; 2.40 to 4.45 | 3.56 "
     "[0.78, 6.35]; 2.40 to 4.45 | 0.88 (70) |"),
    ("| (b) 5e-5 | hscore | rte cls | 42 | roberta-base | bert-base-uncased | 13.12 | 4.82 | 2.72 | "
     "7.96 | 1.65 | 3/3 | collapsed |"),
    ("| (b) 5e-5 | hscore | rte mean | 42 | bert-base-uncased | roberta-base | 5.66 | 2.65 | 2.14 | "
     "4.98 | 1.14 | 2/3 |  |"),
    ("| (b) 5e-5 | hscore | qnli cls | 42 | biobert-v1.1 | twitter-roberta-base | 1.95 | 1.21 | 1.62 "
     "| 1.96 | 1.00 | 2/3 |  |"),
    ("| (b) 5e-5 | hscore | mnli mean | 42 | biobert-v1.1 | roberta-base | 7.45 | 0.68 | 11.00 | 0.98 "
     "| 7.56 | 3/3 |  |"),
    ("| (b) 5e-5 | logme | agnews mean | 2 | distilbert-base-uncased | twitter-roberta-base | 0.87 | "
     "0.75 | 1.15 | 0.55 | 1.57 | 3/3 |  |"),
    ("| (b) 5e-5 | logme | rte cls | 42 | biobert-v1.1 | bert-base-uncased | 4.69 | 1.94 | 2.42 | "
     "2.53 | 1.86 | 3/3 |  |"),
    ("| (c) tuned | hscore | rte mean | 42 | bert-base-uncased | roberta-base | 12.39 | 1.62 | 7.65 | "
     "2.71 | 4.57 | 3/3 |  |"),
    ("| (c) tuned | logme | rte cls | 42 | biobert-v1.1 | roberta-base | 12.76 | 1.32 | 9.68 | 1.82 | "
     "7.02 | 3/3 |  |"),
    ("| (c) tuned | logme | agnews cls | 42 | distilbert-base-uncased | roberta-base | 0.73 | 0.76 | "
     "0.96 | 0.45 | 1.63 | 3/3 |  |"),
    ("| (c) tuned | hscore | mnli cls | 42 | biobert-v1.1 | roberta-base | 8.30 | 0.65 | 12.78 | 1.26 "
     "| 6.61 | 3/3 |  |"),
]
READ = (
    "_Read: descriptive, except where marked post hoc. On the 5e-5 gold H-score fails on 23 of 30 "
    "rankings, 3 of them with a regret below 1 seed SD and 9 below 2; LogME fails on 21, also 3 and 9. "
    "On the tuned gold H-score fails on 20 (6 below 1, 6 below 2) and LogME on 21 (5 and 5). So in all "
    "four cases more than half of the failure rows have a regret of at least 2 pooled seed SDs. Post "
    "hoc, by the secondary measure, the SD of the paired differences, this holds on the tuned gold "
    "({c_h} of 20 H-score and {c_l} of 21 LogME rows) but not on the 5e-5 gold ({b_h} of 23 and {b_l} "
    "of 21); and with a pick repeated across the estimator seeds counted once, LogME on the 5e-5 gold "
    "is at half by the pooled SD ({once} of {once_n}). The size differs from task to task (not "
    "tested); no failure is on airline. By the pooled SD, every failure below 1 is on agnews, with a "
    "regret of at most 0.73 points, and the failures between 1 and 2 are all on the 5e-5 gold, on "
    "agnews mean (0.67 and 0.87 points) and qnli cls (1.95 points, ratio 1.62). On mnli every failure "
    "is biobert-v1.1 picked for roberta-base: 7.45 to 8.30 points, 7.46 to 12.78 seed SDs, best ahead "
    "on 3/3 seeds. The largest regrets are on rte: 13.12 points (H-score, rte cls, 5e-5; ratio 2.72), "
    "12.76 (LogME, rte cls, tuned; 9.68) and 12.39 (H-score, rte mean, tuned; 7.65). The first of "
    "these is the only flagged case: roberta-base has collapsed runs there at 5e-5; without its rows "
    "H-score has 20 failures, 3 below 1 and 9 below 2. By the paired SD some ratios of at least 2 fall "
    "below 2: on the 5e-5 gold rte mean, 1.14 instead of 2.14 (best ahead on 2/3 seeds), and rte cls, "
    "1.65 instead of 2.72 (H-score) and 1.86 instead of 2.42 (LogME); on the tuned gold one LogME row, "
    "agnews mean at seed 2, 1.76 instead of 2.12. On the 5e-5 gold two settings also fall below 1 by "
    "it, agnews mean with roberta-base picked (0.98 instead of 1.53) and qnli cls (just under 1, "
    "printed 1.00, instead of 1.62), so {b1_h} H-score and {b1_l} LogME failures are below 1 there by "
    "it, not 3 and 3; on the tuned gold LogME on agnews cls goes the other way (1.63 instead of 0.96), "
    "so {c1_l} are below 1, not 5 (these counts by the paired SD are post hoc). No failure is within "
    "the 0.1-point margin, so counting ties as zero changes nothing; that is the margin alone, without "
    "the published intervals 14.1 also uses, so the two tie columns are not comparable. No ratio is "
    "undefined. The median seed SD over the 70 encoder-settings is 0.95 points at 5e-5 and 0.88 tuned. "
    "The rows copied from 14.1 (published gold: 0 of 20 H-score and 3 of 17 LogME failures below 1, 8 "
    "and 8 below 2, or 6 of 18 and 5 of 14 without the copied-SD rows) use published SDs over 5 seeds "
    "of another protocol, so their ratios are not on the same scale, and no difference between the "
    "golds is tested._")

CODE = [
    ("docs/paperB_stats_design.md", "276931c150d5bd18d560a5a5dbaa6cc9"),
    ("docs/paperB_stats_amendment_b5.md", "2922c7778dbafd46abbd4652ceafbd1b"),
    ("docs/paperB_stats_amendment_b9.md", "dd8652729f7474a0eedfda0563bf4206"),
    ("analysis/paperB_stats_b9.py", "97d489dc473349c5d55e04ed43124160"),
    ("tests/test_paperB_stats_b9.py", "e85b8aea4e86fb7160474a7a4c90e8c5"),
    ("analysis/paperB_stats_new.py", "996127d97961d2065f16060c79bf3772"),
    ("analysis/paperB_b9_nlp_lr_sweep.py", "d121f2228f6481774051c6a1d8ab4819"),
    ("analysis/task4_evaluate.py", "bcb74e0ded1b80212dba8e2a3b9d71b5"),
    ("analysis/intervals.py", "967f98569941d0c66223244dd6698543"),
]
SCORES = "task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e"
TASK = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B, section D): the D scripts rerun on new "
    "results as they arrive. This section applies D1 (the size of each failure against seed noise) to "
    "the two run-based NLP golds of 14.25: (b), the three-seed means at 5e-5, and (c), the tuned gold, "
    "whose rate is chosen leave-one-seed-out. 14.1 did it on knowledge tracing and, for NLP, on the "
    "published gold, and 14.20 on the results of 14.11, 14.14 and 14.16. D2 for these golds is in "
    "14.25; D3 to D5 are not rerun (the amendment gives the reasons). Design: "
    "docs/paperB_stats_design.md with docs/paperB_stats_amendment_b9.md (commit 7566963, 2026-12-25), "
    "written after 14.25 was recorded and committed before analysis/paperB_stats_b9.py and its tests "
    "(commit 94e43f2, 2026-12-25). Before that commit the script ran on synthetic fixtures only, apart "
    "from a test that reads the recorded rows of 14.1 and 14.25 in RESULTS.md; it was then run on the "
    "Mac, once, on md5-verified copies of the inputs. Evidence class: descriptive, a fixed procedure "
    "on recorded results, except the counts marked post hoc.")
QUOTES = [
    ("14.25", "- Leave-one-seed-out choices: 1.5e-5 178, 5e-5 32, 1.5e-4 0 (of 210)."),
]
NOTE = (
    "Definitions: the per-seed values are validation accuracies after epoch 10 in points at seeds 42, "
    "1, 2, at 5e-5 for (b) and at the rate chosen on the other two seeds for (c) (golds(), "
    "analysis/paperB_stats_b9.py line {golds}; tune(), analysis/paperB_b9_nlp_lr_sweep.py line "
    "{tune}); pick, best and regret come from judge(), analysis/task4_evaluate.py line {judge}; a "
    "failure is a ranking with a regret above 0; its ratio is the regret over the pooled sample SD of "
    "the pick's and the best's per-seed values, with the SD of the paired differences and the number "
    "of seeds on which the best is ahead (d1_row(), analysis/paperB_stats_new.py line {d1_row}); a row "
    "is flagged when a run behind its pick or best is collapsed as in 14.25 (d1_rows(), "
    "analysis/paperB_stats_b9.py line {d1_rows}); counts, means and intervals are d1_summary(), "
    "analysis/paperB_stats_new.py line {d1_summary}, and the counts without collapsed rows and of "
    "undefined ratios are summaries(), analysis/paperB_stats_b9.py line {summaries}. Limits: 3 seeds, "
    "so the SDs are coarse and the best can be ahead on at most 3; the best is the highest of 7 "
    "three-seed means from the same runs that give the SDs, so a regret is never negative and tends to "
    "overstate the gap; the ratio divides by the SD of single runs, not of a three-seed mean, and is "
    "not a test; a setting's row mostly repeats across the estimator seeds with the same pick, both "
    "golds score the same picks, H-score and LogME often pick the same encoder and the two inputs of a "
    "task share its data, so neither the counts nor the four cases are independent, and the "
    "independent units are the 5 tasks; on agnews, mnli, qnli and airline each seed also draws its own "
    "training sample, and on the first three its validation rows, while rte keeps both, so a seed SD "
    "does not mean the same on every task; for (c) the three values of an encoder can come from "
    "different rates; the picks and the golds share training samples (14.25). How the result enters "
    "Paper B is Prof. Hazra's decision.")
WHERE = {"golds": "analysis/paperB_stats_b9.py", "d1_rows": "analysis/paperB_stats_b9.py",
         "summaries": "analysis/paperB_stats_b9.py",
         "tune": "analysis/paperB_b9_nlp_lr_sweep.py", "judge": "analysis/task4_evaluate.py",
         "d1_row": "analysis/paperB_stats_new.py", "d1_summary": "analysis/paperB_stats_new.py"}
POST = (
    "Post hoc, named by neither the design nor the amendment: the reading's counts of failures by the "
    "paired SD, and the count with a repeated pick counted once, were chosen after the report and its "
    "text review were read. The patcher computes them from the failures table.")
E3 = [
    ("14.26", "counts, ratios and intervals of the report",
     "descriptive (procedure fixed in docs/ before the script, on recorded results)", "no",
     "Descriptive: every number derives from recorded results."),
    ("14.26", "counts by the paired SD and with a repeated pick counted once", "post hoc", "no",
     "Post hoc, named by neither the design nor the amendment"),
]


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


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def note() -> str:
    lines = {}
    for name, path in WHERE.items():
        code = Path(path).read_text(encoding="utf-8").split("\n")
        lines[name] = 1 + next(i for i, ln in enumerate(code) if ln.startswith(f"def {name}("))
    return NOTE.format(**lines)


def counts() -> dict[str, int]:
    rows = list(csv.DictReader(TABLE.read_text(encoding="utf-8").split("\n"), delimiter="\t"))
    by = {(g, e): [r for r in rows if r["gold"].startswith(f"({g})") and r["estimator"].startswith(e)]
          for g in "bc" for e in "hl"}
    out = {f"{g}_{e}": sum(float(r["ratio_diff"]) >= 2 for r in v) for (g, e), v in by.items()}
    out |= {f"{g}1_{e}": sum(float(r["ratio_diff"]) < 1 for r in v) for (g, e), v in by.items()}
    once = {(r["task"], r["pooling"], r["pick"]): float(r["ratio"]) for r in by["b", "l"]}
    return {**out, "once": sum(x >= 2 for x in once.values()), "once_n": len(once)}


def e3_rows(src: str, own: list[str]) -> list[str]:
    for sec, _, _, _, quote in E3:
        if "\n".join(own).count(quote) != 1 or quote in src:
            sys.exit(f"ABORT: E3 quote not once in section {sec}: {quote!r}; nothing written")
    return wrap("E3 rows (columns and quote rule of 14.24) for this section:") + [
        "", "| section | part | class | pre-specified | evidence in RESULTS.md |", "|---|---|---|---|---|",
        *(f'| {sec} | {part} | {cls} | {pre} | "{quote}" |' for sec, part, cls, pre, quote in E3)]


def build(src: str) -> str:
    report = REPORT.read_text(encoding="utf-8")
    lines = report.rstrip("\n").split("\n")
    for line in CHECKS:
        if line not in lines:
            sys.exit(f"ABORT: check line not in the report: {line!r}; nothing written")
    for sec, q in QUOTES:
        if section(src, sec).count(q) != 1:
            sys.exit(f"ABORT: quote not once in section {sec}: {q!r}; nothing written")
    known = set(NUM.findall(MD5.sub("", report)))
    if extra := sorted(set(NUM.findall(re.sub(r"\{\w+\}", "", READ))) - known):
        sys.exit(f"ABORT: numbers in the reading not in the report: {extra}; nothing written")
    if f"Files: {TABLE.name} {TABLE_MD5}" not in lines or SCORES not in report:
        sys.exit("ABORT: the report names another table or score file; nothing written")
    files = [f"{p} {m}" for p, m in CODE]
    files += [f"{VALUES.name} {VALUES_MD5}", SCORES, f"{TABLE.name} {TABLE_MD5}", f"report {REPORT.name} {REPORT_MD5}"]
    body = ["#### " + lines[0].lstrip("# ")]
    body += ["##" + ln if ln.startswith("## ") else ln for ln in lines[1:]]
    out = ["", HEAD, ""] + wrap(TASK)
    out += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    out += ["", "Recorded line this concerns, quoted (section in brackets):", ""]
    out += [f'- ({sec}) "{q}"' for sec, q in QUOTES]
    out += ["", "Report by analysis/paperB_stats_b9.py, headings lowered, the title to ####:", ""] + body
    out += [""] + wrap(POST)
    return "\n".join(out + [""] + wrap(note()) + [""] + e3_rows(src, out) + [""] + wrap(READ.format(**counts())))


def main() -> None:
    for p, m in [*CODE, (VALUES, VALUES_MD5), (TABLE, TABLE_MD5), (REPORT, REPORT_MD5)]:
        pinned(Path(p), m)
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.26")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.25; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.25; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + build(src)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.26")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
