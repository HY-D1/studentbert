from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "5dff063d777ec3b3091f7cf0bea23739"
LAST = ("### 15.14 Paper D: SAINT+ time shift, stage 2 (EdNet, Junyi, Algebra2005, Bridge2006, "
        "ASSIST2009)")
HEAD = "### 15.15 Paper E: leakage-safe evaluation check (dropout input length, labels, splits, causality)"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
REPORT = (Path("benchmark_final/paperE_leakage_check/paperE_leakage_check.md"),
          "caa82084dacefcc17ce6a16603da067b")
CODE = [
    (Path("docs/paperE_leakage_check_design.md"), "6888c9ccdb948f4f9a7344c9ac2a7f37"),
    (Path("analysis/paperE_leakage_check.py"), "be4b8a3c569d2670399bb4aa6043cc08"),
    (Path("tests/test_paperE_leakage_check.py"), "6c3b2de66756b719634f143979d278d8"),
    (Path("tests/test_edubert_causality.py"), "69ca14dbfce7bd3c6646798f878e3085"),
    (Path("scripts/build_dropout_labels_npz.py"), "b7a2ad0df4fab8692d2ae439ed66e51d"),
    (Path("scripts/check_dropout_leak.py"), "57ad26ffa1518725976e6f041a091bca"),
    (Path("scripts/downstream_edubert.py"), "c0c5e229037a045ae1e056510f204923"),
    (Path("scripts/finetune_edubert.py"), "6e2f70315b430e873c2e94f032309aed"),
    (Path("src/models/edubert.py"), "3c3f4ea6f150a642f3d4557499585b3b"),
    (Path("slurm/w6_dropoutK_s42.sbatch"), "93407ccc033fd6ce169a1632909f9a28"),
    (Path("slurm/w6_dropoutK_s1.sbatch"), "d981330a7db0490af6d3cb4f8a7ada17"),
    (Path("slurm/w6_dropoutK_s2.sbatch"), "ea9ce22739c793cdbe422dc0d8ca0166"),
    (Path("slurm/w7_dropoutK_censored.sbatch"), "ad8af939099101314a328a031f9dff81"),
]
CHECKS = [
    "- K grid: assist2017 [5, 10, 20, 50], ednet [5, 10], junyi [5, 10]; length rule: total below K; "
    "clean iff 0 in train, val and test",
    "- Reproduction: assist2017 label-1 learners with total below K=100, all splits pooled: 14% "
    "(RESULTS.md 8.1 records 14%)",
    "- Reproduction: assist2017 label-1 learners with total below K=200, all splits pooled: 74% "
    "(RESULTS.md 8.1 records 74%)",
    "| assist2017 | 20 | train | 1366 | 3 | 3 |",
    "| assist2017 | 20 | val | 170 | 0 | 0 |",
    "| assist2017 | 20 | test | 172 | 0 | 0 |",
    "| assist2017 | 50 | train | 1366 | 10 | 10 |",
    "| assist2017 | 50 | val | 170 | 0 | 0 |",
    "| assist2017 | 50 | test | 172 | 1 | 1 |",
    "- L1 assist2017 K=20: NOT length-clean",
    "- L1 assist2017 K=50: NOT length-clean",
    "- L1 summary: 6 of 8 cells length-clean",
    "- L2 assist2017: has _meta True; learners without a label 0; labels not in sequences.npz 0; no "
    "finding",
    "- L2 ednet: has _meta True; learners without a label 0; labels not in sequences.npz 0; no finding",
    "- L2 junyi: has _meta True; learners without a label 0; labels not in sequences.npz 0; no finding",
    "- L3 summary: pass (3 of 3 datasets)",
    "- L5 assist2017: not computed: label file not built from sequences.npz totals",
    "- L5 ednet: quantile 0.25, minimum 5, threshold all splits 18.0, train only 18.0; val 0 of 44199 "
    "labels change; test 0 of 44201 labels change",
    "- L5 junyi: quantile 0.25, minimum 5, threshold all splits 31.0, train only 31.0; val 0 of 6144 "
    "labels change; test 0 of 6145 labels change",
]
LINES = [
    ("scripts/downstream_edubert.py",
     "            sk, co, tb = sk[:self.k_prefix], co[:self.k_prefix], tb[:self.k_prefix]"),
    ("scripts/build_dropout_labels_npz.py", "        labels[str(int(sid))] = int(tot <= thresh)"),
    ("scripts/preprocess_assistments2017.py", "MIN_INTERACTIONS = 10"),
    ("scripts/preprocess_ednet_zip.py", "MIN_INTERACTIONS = 10"),
    ("scripts/preprocess_junyi.py", "MIN_INTERACTIONS = 10"),
]
ABSENT = [("slurm/w6_dropoutK_s42.sbatch", "window_censor"),
          ("slurm/w6_dropoutK_s1.sbatch", "window_censor"),
          ("slurm/w6_dropoutK_s2.sbatch", "window_censor")]
QUOTES = [
    ("8", "Clean K is dataset-dependent (ASSIST K<=50, EdNet/Junyi K<=10); use --window_censor for "
          "high K."),
    ("8", "ASSIST2017 in-domain pretraining is WORSE than scratch at every clean K, not merely "
          "unhelpful."),
    ("8.1", "K<=50 = clean eval points."),
    ("8.1", "in-domain pretraining is WORSE than scratch on ASSIST dropout at every clean K."),
    ("9", "ASSIST dropout pretraining doesn't help."),
]
TASK = (
    "Task: Prof. Hazra's plan (2026-11-25) lists for Paper E (pretraining transfer across "
    "educational prediction tasks) \"verify dropout reproducibility and leakage-safe evaluation\"; "
    "15.13 covers the first half, and Harry asked for this check of the second half on 2026-12-22 "
    "(decisions_log). Design: docs/paperE_leakage_check_design.md (commit c142a05, 2026-12-22), "
    "committed before the check script existed in the repository; the script and both tests "
    "(commit a4dcd8b, a child of c142a05) were tested before the run on synthetic data only "
    "(tests/test_paperE_leakage_check.py) and on random model inputs (tests/test_edubert_causality.py, "
    "no data). Evidence class: pre-specified (L2, L4 and L5 descriptive). Run: one CPU job (job "
    "12841937, 2026-12-22, COMPLETED 0:0 in sacct) ran tests/test_paperE_leakage_check.py (9 "
    "passed, 0 failed), tests/test_edubert_causality.py (2 passed, 0 failed, in the cluster's sb "
    "environment) and analysis/paperE_leakage_check.py on ../processed/{assist2017, ednet, junyi} "
    "and the encoder checkpoints pretrained on those datasets (input md5s in the report's "
    "settings). Before its checks the script reproduces the 8.1 leak shares at K = 100 and 200 by "
    "the rule of scripts/check_dropout_leak.py and stops otherwise. Report: "
    "benchmark_final/paperE_leakage_check/paperE_leakage_check.md, written by "
    "analysis/paperE_leakage_check.py in that job and rebuilt byte for byte on the Mac from the "
    "job's printed output (md5 equal to the md5 the job printed).")
NOTE = (
    "Definitions. Label, EdNet and Junyi (their _meta definition ends \"(from npz)\", which "
    "scripts/build_dropout_labels_npz.py line 45 appends; lines 29 to 41): 1 if and only if a "
    "learner's total interaction count in sequences.npz is at or below the 25th percentile of "
    "totals among learners with at least the minimum (5), the threshold taken over all splits. "
    "Label, ASSIST2017: its _meta definition lacks \"(from npz)\" and matches "
    "scripts/build_dropout_labels.py lines 47 to 48, which takes the totals and the threshold from "
    "the raw CSV over all its eligible learners (lines 35 to 37); which builder made the file is "
    "not recorded (design, known 3), so its totals may differ from the sequences.npz totals that "
    "L1 counts. L1 counts the sequences.npz totals because they set the input length. Input "
    "(scripts/downstream_edubert.py lines 108 to 110 and 120 to 121): the first K interactions, so "
    "a learner whose total is below K gives a shorter input, and a short total is what label 1 "
    "means. Each preprocessor keeps learners with at least 10 interactions by default "
    "(MIN_INTERACTIONS = 10, the default of --min_interactions); the L1 zeros at K = 10 agree. "
    "Reading rule (design, L1): a (dataset, K) cell is length-clean if and only if the count of "
    "learners with total below K is 0 in train, val and test; otherwise the recorded cells at that "
    "K are not leakage-safe by this design, and whether to rerun them with --window_censor is Prof. "
    "Hazra's call. The three 8.1 grid files (slurm/w6_dropoutK_s{42,1,2}.sbatch, pinned) contain no "
    "--window_censor; only the K = 100 and 200 runs of slurm/w7_dropoutK_censored.sbatch use it. "
    "The same K = 20 and 50 rows also feed the section 8 dropout bullet, the section 9 line "
    "quoted above, 15.4 PO-7(b) (which notes that the section 8 \"every clean K\" claim fails at "
    "K = 50 because the interval spans zero) and the 8.1 grid of 15.13 (which measures "
    "reproducibility, not leakage). L3 passes if and only if, on all three datasets, ids are unique, "
    "the splits are pairwise disjoint and their union equals the ids in sequences.npz. L6 passes if "
    "and only if tests/test_edubert_causality.py passes: for EduBERTForNextSkill and the KT model "
    "of scripts/finetune_edubert.py, with padded batches in train and eval mode, changing the "
    "skill, the answer or the time bin at position p changes no output before p; in a positive control "
    "some output from p on does change, and the plain bidirectional EduBERT encoder fails one "
    "instance of the check (the answer changed at p = 6, eval mode). L5 "
    "for ASSIST2017: the script rebuilds the threshold only for a label file whose _meta definition "
    "says it was built from sequences.npz totals and whose stored threshold and labels it first "
    "reproduces (tests/test_paperE_leakage_check.py); the ASSIST2017 definition does not say so, so "
    "L5 is not computed there. That condition is the script's, not the design's, so L5 departs "
    "from the design for ASSIST2017. Limits (design): timestamp "
    "ties, skills seen only in val or test (the skill vocabulary is built over all learners) and "
    "learners shared across datasets are not checked; L1 covers the input-length route only; the "
    "threshold stays set over all splits. The size of any effect of the short inputs on the "
    "recorded AUCs is not measured. Claims and framing for Paper E are Prof. Hazra's.")
READ = (
    "_Read: L1, the primary check, finds 6 of 8 cells length-clean. ASSIST2017 at K=20 and K=50 "
    "are not: at K=20, 3 of 1366 train learners have inputs shorter than K (3 with label 1), 0 of "
    "170 val and 0 of 172 test; at K=50, 10 of 1366 train (10 with label 1), 0 of 170 val and 1 of "
    "172 test (1 with label 1). By the design's rule the recorded 8.1 cells at K=20 and K=50 are "
    "therefore not leakage-safe, so the clean ASSIST2017 points by this check are K=5 and K=10, not "
    "K<=50 as quoted from section 8 and 8.1; the readings quoted above that rest on \"every clean "
    "K\" and the section 9 line include the K=20 and K=50 rows. EdNet and Junyi are length-clean at K=5 and K=10, the K "
    "values of their recorded grids. Whether to rerun K=20 and K=50 with --window_censor is Prof. "
    "Hazra's call, and the size of any effect of the short inputs on the recorded AUCs is not "
    "measured. L3 passes on 3 of 3 datasets. L2: each label file has _meta and every learner "
    "in each sequences.npz has a label (minimum 5; thresholds 238.75, 18.0 and 31.0). L4 "
    "(descriptive): consistent on 3 of 3 datasets. L5 (descriptive): on EdNet and Junyi a "
    "training-only threshold equals the all-split one (18.0 and 31.0) and 0 val and 0 test labels "
    "change; not computed for ASSIST2017, a departure from the design (the condition is the "
    "script's). L6: the causality test passed (job log). The check "
    "reproduces the 8.1 leak shares, 14% at K=100 and 74% at K=200._")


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


def check_all(src: str) -> str:
    for p, m in CODE:
        pinned(p, m)
    pinned(*REPORT)
    for name, line in LINES:
        if Path(name).read_text(encoding="utf-8").split("\n").count(line) != 1:
            sys.exit(f"ABORT: line not once in {name}: {line!r}; nothing written")
    for name, word in ABSENT:
        if word in Path(name).read_text(encoding="utf-8"):
            sys.exit(f"ABORT: {word!r} found in {name}; nothing written")
    report = REPORT[0].read_text(encoding="utf-8")
    for line in CHECKS:
        if line not in report.split("\n"):
            sys.exit(f"ABORT: check line not in the report: {line!r}; nothing written")
    for sec, q in QUOTES:
        if "." in sec:
            start, stops = src.index(f"\n### {sec} "), ("\n## ", "\n### ")
        else:
            start, stops = src.index(f"\n## {sec}. "), ("\n## ",)
        part = src[start:min(i for s in stops if (i := src.find(s, start + 1)) != -1)]
        if src.count(q) != 1 or q not in part:
            sys.exit(f"ABORT: quote not once in RESULTS.md section {sec}: {q!r}; nothing written")
    return report


def build(report: str) -> str:
    title, *body = report.rstrip("\n").split("\n")
    body = ["#### " + ln[3:] if ln.startswith("## ") else ln for ln in body]
    L = ["", HEAD, ""] + wrap(TASK)
    files = [f"{p.as_posix()} {m}" for p, m in CODE] + [f"report {REPORT[0].name} {REPORT[1]}"]
    L += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    L += ["", "Readings this concerns, quoted (section in brackets):", ""]
    L += [f'- ({sec}) "{q}"' for sec, q in QUOTES]
    L += ["", "Report by analysis/paperE_leakage_check.py, headings lowered, the title "
          "to ####:", "", "#### " + title.lstrip("# ")] + body
    L += [""] + wrap(NOTE)
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(report)))
    if extra:
        sys.exit(f"ABORT: numbers in the reading not in the report: {extra}; nothing written")
    return "\n".join(L + [""] + wrap(READ)) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        for p, m in CODE:
            pinned(p, m)
        pinned(*REPORT)
        print("skip (already applied): 15.15")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.14; nothing written")
    new = build(check_all(src))
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.15")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
