from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "e9ccc3cb8dcf4c0964268cdbe15a4b15"
CODE = {
    Path("docs/paperB_e1_nleep_parc_check_design.md"): "ecfa8b8a21127b9c2bb1f6fcb828e081",
    Path("docs/paperB_e1_partA_amendment3.md"): "0ad88e172043f03e94ed1f459ae908ff",
    Path("analysis/paperB_e1_parta.py"): "5528b5cd4dcb5e18b152db15b61e9f8b",
    Path("tests/test_paperB_e1_parta.py"): "11b6933aa90c27fe6ea6c9f41e457a6d",
    Path("src/estimators/parc.py"): "7a0cc68bd4b9392c70070b31190badc5",
    Path("src/estimators/parc_scaled.py"): "bc44ab07fab6d4ea9589f5e8e31db218",
    Path("src/estimators/nleep.py"): "dd97910f0fc28f03ac70eacbfc339c99",
}
REPORT = "e1_parta_a1.md"
TABLE = "e1_parta_a1.tsv"
OUTS = {REPORT: "5e8794998618dff021732f3ec374aa07", TABLE: "927c254a101268cfaefb690a20a30109"}
RUN_LOG = ("e1pa1_12762346.log", "3f47e25bbc7be4f49fe1ab5b0fe0d939")
HEAD = "### 14.22 E1. NLEEP and PARC sanity check, Part A1: our code against reference code"
LAST = "### 14.21 E3. Pre-specified against exploratory analyses, addendum (sections 14.18 to 14.20)"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# E1 Part A1: NLEEP and PARC against reference code"
CHECKS = [
    "import direct; numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.0; NLP scores "
    "5ebda1c51835cba7eca0b45a4b33e6a6",
    "Recomputed NLP parc equals the recorded score within 1e-6 on 210 records (largest "
    "difference 2.5e-16).",
    "| synthetic | 50 | 400 | 50 of 50 | 5.6e-17 | 0 of 50 | 7.0e-01 | 7.0e-01 | 1.3e-02 | "
    "+0.1905 | +0.9976 |",
    "| nlp | 210 | 500 | 210 of 210 | 5.6e-17 | 0 of 210 | 3.2e-01 | 3.2e-01 | 2.0e-02 | "
    "+0.9465 | +0.9921 |",
    "| 4 | 50 of 50 | 3.5e-16 | +0.6178 |",
    "| 8 | 50 of 50 | 6.9e-16 | +0.7885 |",
    "| 16 | 50 of 50 | 3.9e-16 | +0.8548 |",
    "- PARC P1 holds on every case of every group: our PARC code computes the official distances "
    "and rank correlation after the PCA.",
    "- PARC does not pass Part A1.",
    "- NLEEP L1 holds on every case for K = 4, 8 and 16: our LEEP step equals the PARC authors' "
    "LEEP.",
    "- NLEEP L2 fails at the 0.95 bar (a reference sharing our settings, not the NLEEP authors' "
    "code).",
    "- NLEEP does not pass Part A1.",
]
LOG_CHECKS = ["7 passed, 0 failed",
              f"wrote benchmark_final/e1_parta/{REPORT} md5 {OUTS[REPORT]}",
              f"wrote benchmark_final/e1_parta/{TABLE} md5 {OUTS[TABLE]}"]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): E1, a check that our NLEEP and PARC "
    "implementations are correct, since their negative correlations may look like bugs. Design: "
    "docs/paperB_e1_nleep_parc_check_design.md (commit 318cda0, 2026-12-14) has Part A (our code "
    "against reference code on identical inputs) and Part B (published values, RESULTS.md 14.19). "
    "docs/paperB_e1_partA_amendment3.md (commit 5b92745, 2026-12-20) fixed Part A before any Part "
    "A code or run. It records that the google-research folder rank_ckpt the design named holds a "
    "README and no code, so no NLEEP code by its authors was found; the NLEEP reference is "
    "assembled from scikit-learn PCA (32 components) and GaussianMixture (diagonal, the case seed; "
    "other arguments at scikit-learn's defaults, so its initialization and stopping rule differ "
    "from our EM's) and the "
    "PARC authors' LEEP (github.com/dbolya/parc at commit ddfca43, methods.py and constants.py "
    "pinned by md5), which is also the PARC reference. It fixes the checks: P1, our PARC after the "
    "PCA (parc_scaled on the probe rows reduced by our PCA) against the official distances and "
    "rank correlation, within 1e-6; P2, our recorded PARC against the official end to end, within "
    "1e-6, reported with its standardization and PCA-solver parts; P3, the Spearman correlation "
    "over cases between ours and the official, at least 0.95; L1, our LEEP step against the PARC "
    "authors' LEEP on the same mixture responsibilities, within 1e-9; L2, the Spearman correlation "
    "over cases between our NLEEP and the assembled reference, at least 0.95 for each K. The "
    "amendment states, before the run, that our recorded PARC omits the official per-column "
    "standardization and uses an exact PCA, so P2 was not expected to hold, and that the P3 bar was "
    "set after the Part B result was known. Part A1 (this section) is 50 synthetic cases (the "
    "amendment's generator: 400 rows, 64 dimensions, 2 to 5 classes) and the 210 NLP records "
    "(105 feature files, two poolings) that task4_parc_scores.jsonl scored in RESULTS.md 12.21, "
    "PARC checks only on NLP; Part A2 (knowledge tracing and the sign question) is not run. Code "
    "and tests: commit 89b00be. Before that commit the synthetic group was test-run on the Mac (no "
    "project data) with methods.py and constants.py fetched from the same commit (same md5s); no "
    "definition changed afterwards. Run: the reference cloned at "
    "/projects/algl/dai.hany/e1_refs/parc (ddfca43, md5s as pinned), then one CPU job, 12762346, "
    "COMPLETED 0:0, in the qt environment, which imports the reference directly (the sb "
    "environment lacks torchvision); tests 7 passed. Evidence class: pre-specified; the synthetic "
    "cases test code paths only. Definitions: analysis/paperB_e1_parta.py parc_case() (line 110), "
    "official_parc() (line 97), nleep_case() (line 122), official_leep() (line 102), the NLP "
    "recorded-score stop in run() (line 170), the counts and correlations in summarize() (line "
    "199), the verdicts in verdicts() (line 228).")
READ = (
    "_Read: pre-specified, Part A1 only (synthetic and NLP; knowledge tracing is Part A2). PARC: P1 "
    "holds on 50 of 50 synthetic and 210 of 210 NLP cases (largest difference 5.6e-17), so "
    "parc_scaled, whose PCA, distance and rank code our recorded PARC shares, computes the official "
    "distances and rank correlation after the PCA. P2 holds on 0 of "
    "50 and 0 of 210; its standardization part (the standardization our recorded PARC omits) "
    "reaches 7.0e-01 on synthetic and 3.2e-01 on NLP, its PCA-solver part 1.3e-02 and 2.0e-02. "
    "P3: our recorded PARC ranks the NLP cases like the official at Spearman +0.9465, under the "
    "0.95 bar, and the synthetic cases at +0.1905; the standardized variant parc_scaled (in no "
    "recorded result) reaches +0.9921 and +0.9976. PARC therefore does not pass Part A1; by the "
    "reading rule the failed P2 is attributed to its two parts, the omitted standardization and "
    "the PCA solver, not to an error in the distance or rank-correlation code. NLEEP: L1 holds on 50 of 50 cases for K = 4, 8 "
    "and 16 (largest difference 6.9e-16), so our LEEP step equals the PARC authors' LEEP. L2 does "
    "not reach the 0.95 bar (+0.6178, +0.7885 and +0.8548 for K = 4, 8 and 16): on synthetic data "
    "a reference sharing our model choices (diagonal mixture, K, PCA 32) but not our fitting "
    "procedure agrees with our NLEEP only partly, so NLEEP does not pass Part A1 although its LEEP step is exact. This check does "
    "not say which mixture fit is better or why they differ, and Part A1 does not test the "
    "knowledge-tracing setting or the sign of the knowledge-tracing correlations (Part A2). Limits: "
    "the NLEEP reference is not the NLEEP authors' code (none was found); the P3 bar was set after "
    "Part B was known; 50 synthetic cases; P3 on NLP lies near the bar._")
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
    if len(m.group(1)) != 2:
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def check_table(p: Path) -> None:
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != 1550:
        sys.exit(f"ABORT: {len(rows)} table rows, expected 1550; nothing written")
    tol = {"P1": 1e-6, "P2": 1e-6, "L1": 1e-9, "recorded": 1e-6}
    want = {("synthetic", "P1"): (50, 50), ("synthetic", "P2"): (50, 0),
            ("synthetic", "L1"): (150, 150), ("nlp", "P1"): (210, 210),
            ("nlp", "P2"): (210, 0), ("nlp", "recorded"): (210, 210)}
    for (g, c), (n, k) in want.items():
        sel = [r for r in rows if r["group"] == g and r["check"] == c]
        ok = sum(float(r["abs_diff"]) <= tol[c] for r in sel)
        if (len(sel), ok) != (n, k):
            sys.exit(f"ABORT: {g} {c} has {ok} of {len(sel)} within, expected {k} of {n}; "
                     "nothing written")


def build(d: Path, log: str) -> str:
    text = (d / REPORT).read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    missing += [c for c in LOG_CHECKS if c not in log]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    check_table(d / TABLE)
    lines = text.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit(f"ABORT: {REPORT} does not start with its title; nothing written")
    files = ([f"{p} {m}" for p, m in CODE.items()]
             + [f"benchmark_final/e1_parta/{n} {m}" for n, m in OUTS.items()]
             + [" ".join(RUN_LOG), "reference methods.py fe287d95103c7b47476b2b3816724dad",
                "reference constants.py 1c37820cf9cc0433ce93d0052f2f4163"])
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    L += [""] + wrap("Report as written by analysis/paperB_e1_parta.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + [lower(ln) for ln in lines[2:]]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final/e1_parta",
                    help="folder holding the outputs of job 12762346")
    ap.add_argument("--run-log", default=RUN_LOG[0])
    a = ap.parse_args()
    d = Path(a.reports)
    for p, m in CODE.items():
        pinned(p, m)
    for n, m in OUTS.items():
        pinned(d / n, m)
    pinned(Path(a.run_log), RUN_LOG[1])
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.22")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.21; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.21; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build(d, Path(a.run_log).read_text()).rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.22")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
