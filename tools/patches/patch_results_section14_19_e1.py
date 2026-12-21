from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "0f53ad0e6dc238d35cbd18c0aed3347f"
CODE = {
    Path("docs/paperB_e1_nleep_parc_check_design.md"): "ecfa8b8a21127b9c2bb1f6fcb828e081",
    Path("docs/paperB_e1_amendment1_partB.md"): "45f7a3bcffd33efc822863d0d3a2d82c",
    Path("docs/paperB_e1_amendment2_parc_source.md"): "8839179576cf3b1cc552d1ad614ed102",
    Path("scripts/e1_score.py"): "1db52561687780762dbf133c0fd6a3ec",
    Path("analysis/paperB_e1_partb.py"): "788c03100557dc9ec884af8eda51eccf",
    Path("configs/e1/e1_published_tauw.tsv"): "fd92e491e0f143fdfa7877dd000ae83f",
    Path("configs/c6/logme2021_table5.tsv"): "9ed0efc5cc9c381bb906638eb4d26618",
    Path("tests/test_e1_score.py"): "a8370ea9073af59b409f0cc9912d82e0",
    Path("tests/test_paperB_e1_partb.py"): "16ff14d9d8ff5669d58f5b6029cd385d",
}
REPORT = "paperB_e1_partb_report.md"
TABLE = "paperB_e1_partb_report.tsv"
OUTS = {REPORT: "708a9e644c47d7c57c6d5c7d430abcf2", TABLE: "853d78a0dc72772e29caabca00316e58"}
ANALYSIS_LOG = ("e1pban_12758929.log", "94e6263ce2db4129c597373cdd2de667")
HEAD = "### 14.19 E1. NLEEP and PARC sanity check, Part B: published values on the C6 standard zoo"
LAST = "### 14.18 C5. Adaptation regimes on the vision subset: last block and LP-FT"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# E1 Part B: NLEEP and PARC on the C6 standard zoo"
CHECKS = [
    "| cifar100 | nleep_ours_k4 | 9 | +0.6691 | 0.686 (diff -0.0169) | 0.823 (diff -0.1539) |",
    "| cifar100 | nleep_ours_k8 | 9 | +0.5848 | 0.686 (diff -0.1012) | 0.823 (diff -0.2382) |",
    "| cifar100 | nleep_ours_pub | 9 | +0.5891 | 0.686 (diff -0.0969) | 0.823 (diff -0.2339) |",
    "| cifar100 | parc_ours | 9 | +0.6043 | -0.092 (diff +0.6963) |  |",
    "| cifar100 | parc_repo | 9 | +0.5582 | -0.092 (diff +0.6502) |  |",
    "| pets | nleep_ours_k16 | 9 | +0.3058 | 0.686 (diff -0.3802) | 0.599 (diff -0.2932) |",
    "| pets | nleep_ours_k4 | 9 | -0.1762 | 0.686 (diff -0.8622) | 0.599 (diff -0.7752) |",
    "| pets | nleep_ours_k8 | 9 | -0.2845 | 0.686 (diff -0.9705) | 0.599 (diff -0.8835) |",
    "| pets | nleep_ours_pub | 9 | +0.4960 | 0.686 (diff -0.1900) | 0.599 (diff -0.1030) |",
    "| pets | parc_ours | 9 | +0.1086 | 0.114 (diff -0.0054) |  |",
    "| pets | parc_repo | 9 | +0.0084 | 0.114 (diff -0.1056) |  |",
    "| cifar100 | nleep_ours_k8 | 11 | +0.7288 |",
    "| cifar100 | nleep_ours_pub | 11 | +0.5739 |",
    "| pets | nleep_ours_k16 | 11 | -0.1501 |",
    "| pets | nleep_ours_k4 | 11 | +0.4348 |",
    "- cifar100 largest abs(parc_ours - parc_repo / 100): 0.0116",
    "- cifar100 Spearman parc_ours vs parc_repo: +0.8273",
    "- pets largest abs(parc_ours - parc_repo / 100): 0.0163",
    "- pets Spearman parc_ours vs parc_repo: +0.3455",
    "- nleep_repo vs Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not scorable on a target",
    "- neither parc_ours nor parc_repo within 0.1 of Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): "
    "the difference lies in inputs or golds; Part B cannot judge our implementation",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): E1, a sanity check that our NLEEP and "
    "PARC rank models as the published ones do. Design: docs/paperB_e1_nleep_parc_check_design.md "
    "(commit 318cda0, 2026-12-14, before any E1 code or run) has Part A (the reference code, which "
    "needs a download) and Part B (published values on our features). "
    "docs/paperB_e1_amendment1_partB.md (commit ef9a2c8, 2026-12-20) fixed Part B before any "
    "NLEEP or PARC score on vision features existed: seven variants per (target, model) on the C6 "
    "standard-zoo training features of cifar100 and pets (the two C6 targets with published "
    "values), three outcomes and a reading rule. docs/paperB_e1_amendment2_parc_source.md (commit "
    "ab9c8fd) took the repository PARC from the PED clone after a smoke test on random data (no "
    "project data) found that SFDA/metrics.py PARC_Score raises NameError. Code and tests: commit "
    "2287c0e, before the run. Evidence class: pre-specified; with 2 targets, one mixture seed (42) "
    "and no interval, the result is descriptive. Part A is not run, so, as the design fixes, this "
    "section does not establish that our code computes the published estimators. Published values: "
    "configs/e1/e1_published_tauw.tsv (Shao et al. 2022, SFDA, arXiv 2207.03036 v2, Table 1; Hu et "
    "al. 2024, LEAD, arXiv 2507.14559 v1, Table 1; checked against the PDF pages); their golds are "
    "their own fine-tuning results. Runs: 26 CPU jobs (12755990 to 12756015, all COMPLETED 0:0), "
    "then the analysis job 12758929. Scores: 140 of 154 finished. All 14 others are nleep_repo "
    "(SFDA/metrics.py NLEEP unchanged: sklearn GaussianMixture with full covariance and the default "
    "reg_covar, on the PCA components that keep 80% of the variance), which raised sklearn's "
    "ValueError that some components have ill-defined empirical covariance, on 10 of 11 cifar100 "
    "models (all but googlenet) and 4 of 11 pets models (resnet101, densenet121, densenet169, "
    "densenet201). As amendment 1 fixes, nleep_repo is then not scorable and left out of both "
    "targets, so Outcome 3 has no NLEEP row and the NLEEP part of the reading rule cannot be "
    "applied. Context from the score files (columns n_train and info, descriptive): the training "
    "sets hold 10,000 (cifar100) and 2,944 (pets) images and K is 500 and 37 components, on average "
    "20 and about 80 images per component; the 80% PCA keeps 97 to 230 dimensions on cifar100 and "
    "58 to 170 on pets (dimensions from the nleep_ours_pub rows, which use the same sklearn PCA "
    "count as nleep_repo). Failure does not follow the dimension alone (on pets resnet101 failed at "
    "61 dimensions and mnasnet1_0 finished at 149); these sizes are context, not tested as a cause. "
    "Our mixture is diagonal (amendment 1), and nleep_ours_pub finished on all 22 (target, model) "
    "pairs. Definitions: weighted tau is paperB_c7_estimators.tau_w (scipy.stats.weightedtau, "
    "defaults); a variant is within 0.1 of a paper if both target differences are at most 0.1 in "
    "absolute value (analysis/paperB_e1_partb.py verdicts(), line 91); the PARC pair reading per "
    "pair_reading(), line 111; a variant with an unscorable model is dropped per load_scores(), "
    "line 40. Outcome 2 uses all 11 models, Outcome 1 the 9 in the LogME Table 5 golds.")
READ = (
    "_Read: pre-specified, descriptive (2 targets, mixture seed 42, no interval), Part B only. No "
    "variant is within 0.1 of either paper on both targets. Against Hu et al. 2024 (LEAD), the "
    "smallest differences are nleep_ours_k4 on cifar100 (-0.0169) and parc_ours on pets (-0.0054), "
    "each with a large difference on the other target (-0.8622 and +0.6963); nleep_ours_pub (the "
    "published K and PCA) is within 0.1 on cifar100 only (-0.0969; pets -0.1900). "
    "Against Shao et al. 2022 (SFDA), no variant is within 0.1 on either target (smallest "
    "differences -0.1539 on cifar100, nleep_ours_k4, and -0.1030 on pets, nleep_ours_pub). PARC: "
    "neither parc_ours nor parc_repo is within 0.1 of LEAD, so by the reading rule the difference "
    "lies in inputs or golds and Part B cannot judge our PARC; on cifar100 both rank far above "
    "LEAD's -0.092 (+0.6043 and +0.5582). NLEEP: nleep_repo is not scorable on either target, so "
    "Part B gives no verdict on our NLEEP implementation. On pets our NLEEP ranking moves with the "
    "settings: against the LogME Table 5 golds, at 32 PCA dimensions its weighted tau is -0.2845 (K "
    "= 8 components), -0.1762 (K = 4) and +0.3058 (K = 16), and at the published K and PCA (see above) "
    "it is +0.4960; on cifar100 the four lie between +0.5848 and +0.6691. Outcome 2 (the C6 gold, 11 models): the six scorable variants lie between +0.5739 "
    "and +0.7288 on cifar100 and between -0.1501 and +0.4348 on pets. Outcome 3: on identical "
    "inputs, parc_ours and parc_repo (which differ by design in probe size and standardization) "
    "have Spearman +0.8273 on cifar100 and +0.3455 on pets, with largest absolute differences "
    "(repo divided by 100) of 0.0116 and 0.0163. Limits: different golds and fine-tuning from both "
    "papers, and one more model in LEAD's zoo; one mixture seed; our NLEEP is the mean log "
    "probability of the true label and the repository's the mean probability (amendment 2), and our "
    "mixture is diagonal, so nleep_ours_pub is not the repository's computation at our settings; the two papers' NLEEP values on "
    "cifar100 differ by more than the 0.1 bar; Part A not run._")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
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


def check_scores(folder: Path, report: str) -> None:
    files = sorted(folder.glob("e1_*.tsv"))
    if len(files) != 26:
        sys.exit(f"ABORT: {len(files)} score files in {folder}, expected 26; nothing written")
    for p in files:
        if f"{p.name} md5 {md5b(p.read_bytes())}" not in report:
            sys.exit(f"ABORT: {p.name} md5 differs from the report's; nothing written")
    rows = []
    for p in files:
        with p.open(newline="") as f:
            rows += list(csv.DictReader(f, delimiter="\t"))
    bad = sorted((r["target"], r["model"]) for r in rows if r["status"] != "ok")
    want = sorted([("cifar100", m) for m in ("densenet121", "densenet169", "densenet201",
                                             "inception_v3", "mnasnet1_0", "mobilenet_v2",
                                             "resnet101", "resnet152", "resnet34", "resnet50")]
                  + [("pets", m) for m in ("densenet121", "densenet169", "densenet201",
                                           "resnet101")])
    if len(rows) != 154 or bad != want or any(
            r["variant"] != "nleep_repo" or "ill-defined empirical covariance" not in r["status"]
            for r in rows if r["status"] != "ok"):
        sys.exit("ABORT: the not-scorable rows differ from the text; nothing written")
    n = {r["target"]: r["n_train"] for r in rows}
    if n != {"cifar100": "10000", "pets": "2944"}:
        sys.exit(f"ABORT: n_train {n} differs from the text; nothing written")
    pub = [r for r in rows if r["variant"] == "nleep_ours_pub"]
    if len(pub) != 22 or any(r["status"] != "ok" for r in pub):
        sys.exit("ABORT: nleep_ours_pub did not finish on all 22; nothing written")
    dims = {}
    for r in pub:
        info = json.loads(r["info"])
        dims.setdefault(r["target"], {})[r["model"]] = info["dim"]
        if info["k"] != {"cifar100": 500, "pets": 37}[r["target"]]:
            sys.exit(f"ABORT: K {info['k']} on {r['target']} differs from the text; "
                     "nothing written")
    if ((min(dims["cifar100"].values()), max(dims["cifar100"].values())) != (97, 230)
            or (min(dims["pets"].values()), max(dims["pets"].values())) != (58, 170)
            or dims["pets"]["resnet101"] != 61 or dims["pets"]["mnasnet1_0"] != 149):
        sys.exit("ABORT: PCA dimensions differ from the text; nothing written")


def build(d: Path, scores: Path) -> str:
    text = (d / REPORT).read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    check_scores(scores, text)
    lines = text.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit(f"ABORT: {REPORT} does not start with its title; nothing written")
    files = ([f"{p} {m}" for p, m in CODE.items()]
             + [f"benchmark_final/{n} {m}" for n, m in OUTS.items()] + [" ".join(ANALYSIS_LOG)])
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(files) + "; the 26 score files in "
                     "benchmark_final/e1_partb, with their md5s in the report's Inputs.")
    L += [""] + wrap("Report as written by analysis/paperB_e1_partb.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + [lower(ln) for ln in lines[2:]]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final",
                    help="folder holding the outputs of job 12758929")
    ap.add_argument("--scores", default="benchmark_final/e1_partb")
    ap.add_argument("--analysis-log", default=ANALYSIS_LOG[0])
    a = ap.parse_args()
    d = Path(a.reports)
    for p, m in CODE.items():
        pinned(p, m)
    for n, m in OUTS.items():
        pinned(d / n, m)
    pinned(Path(a.analysis_log), ANALYSIS_LOG[1])
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.19")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.18; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.18; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build(d, Path(a.scores)).rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.19")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
