from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "55344993d2543502ba31560c80a76e6c"
CODE = {
    Path("docs/paperB_e1_nleep_parc_check_design.md"): "ecfa8b8a21127b9c2bb1f6fcb828e081",
    Path("docs/paperB_e1_partA_amendment3.md"): "0ad88e172043f03e94ed1f459ae908ff",
    Path("analysis/paperB_e1_parta2.py"): "5417d9ad609d2d079e7bb09506c0e0a1",
    Path("tests/test_paperB_e1_parta2.py"): "5f145f969b88a6681fccb171e1a41789",
    Path("analysis/paperB_e1_parta.py"): "5528b5cd4dcb5e18b152db15b61e9f8b",
    Path("analysis/evaluate_estimators.py"): "932d47edb25ee618c9af0b241e77eb22",
    Path("scripts/score_task2.py"): "9fc21193f246aaff2c40178cef75251b",
    Path("src/estimators/features.py"): "a3f9c3d09388dee858712e5b93605484",
    Path("src/estimators/parc.py"): "7a0cc68bd4b9392c70070b31190badc5",
    Path("src/estimators/parc_scaled.py"): "bc44ab07fab6d4ea9589f5e8e31db218",
    Path("src/estimators/nleep.py"): "dd97910f0fc28f03ac70eacbfc339c99",
    Path("analysis/paperB_e1_parta2_posthoc.py"): "14682bbb4906c6a40745b318d25cc5cc",
    Path("tests/test_paperB_e1_parta2_posthoc.py"): "0a0d5fe57baf4ed3c419b9b50c7bddd4",
}
REPORT = "e1_parta_a2.md"
TABLE = "e1_parta_a2.tsv"
POSTHOC = "e1_parta_a2_posthoc.md"
OUTS = {REPORT: "e5a1bd49bf1ae658f21e2e9050ce9588", TABLE: "ae426bc12d84bdc144b4f908ffc1a808",
        "e1_parta_a2_eval_summary.tsv": "77f73c6a476ceba5e32d4dc60ab70ffe",
        "e1_parta_a2_eval_cells.tsv": "d6509aba1bf4683bea7ec029d579756f",
        POSTHOC: "4625186ba1c07d26c9e3c2b18a7249bc"}
RUN_LOG = ("e1pa2r_12768036.log", "3e01d7c4fa62a26d52d4dbc6260f3ba2")
TEST_LOG = "e1pa2t_12762561.log"
HEAD = ("### 14.23 E1. NLEEP and PARC sanity check, Part A2: knowledge tracing and the sign "
        "question")
LAST = "### 14.22 E1. NLEEP and PARC sanity check, Part A1: our code against reference code"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# E1 Part A2: NLEEP and PARC against reference code, knowledge tracing"
POST_TITLE = "# E1 Part A2 post-hoc diagnostics (not pre-specified)"
POST_HEAD = "#### E1 Part A2 post-hoc diagnostics (not pre-specified)"
CHECKS = [
    "reference imported directly in every score job; numpy 2.4.6, scipy 1.17.1, scikit-learn "
    "1.9.0; executions 92a3e5250b50727f911fe6f09d4b225b",
    "Recomputed parc and nleep (K = 4, 8, 16) equal the recorded scores within 1e-6 on 672 "
    "records (largest difference 8.9e-09).",
    "| kt | 168 | 500 | 168 of 168 | 1.4e-17 | 0 of 168 | 1.1e-01 | 1.1e-01 | 7.3e-03 | +0.8130 "
    "| +0.9164 |",
    "| 4 | 168 of 168 | 1.8e-14 | +0.9800 |",
    "| 8 | 168 of 168 | 1.5e-14 | +0.9780 |",
    "| 16 | 168 of 168 | 1.8e-14 | +0.9900 |",
    "| nleep_k4_kt_causal | 21 | -0.1837 | 14 of 21 |",
    "| nleep_ref_k4_kt_causal | 21 | -0.1224 | 15 of 21 |",
    "| nleep_k8_kt_causal | 21 | -0.1531 | 12 of 21 |",
    "| nleep_ref_k8_kt_causal | 21 | -0.2806 | 18 of 21 |",
    "| nleep_k16_kt_causal | 21 | -0.3197 | 18 of 21 |",
    "| nleep_ref_k16_kt_causal | 21 | -0.3367 | 18 of 21 |",
    "- PARC P1 holds on every case of every group: our PARC code computes the official distances "
    "and rank correlation after the PCA.",
    "- PARC P2 fails; its two parts are the standardization our recorded PARC omits and the PCA "
    "solver (largest differences in the table).",
    "- PARC P3 (parc against the official) fails at the 0.95 bar.",
    "- PARC does not pass Part A2.",
    "- NLEEP L2 holds at the 0.95 bar (a reference sharing our settings, not the NLEEP authors' "
    "code).",
    "- NLEEP passes Part A2.",
    "- Sign question, K = 4: mean Spearman over 21 rankings, ours -0.1837 (12.3 reproduced), "
    "reference -0.1224; the reference mean is below zero.",
    "- Sign question, K = 8: mean Spearman over 21 rankings, ours -0.1531 (12.3 reproduced), "
    "reference -0.2806; the reference mean is below zero.",
    "- Sign question, K = 16: mean Spearman over 21 rankings, ours -0.3197 (12.3 reproduced), "
    "reference -0.3367; the reference mean is below zero.",
    "| 4 | 21 | +0.4405 | -0.6786 | +0.7857 | 21 of 21 |",
    "| 8 | 21 | +0.5068 | -0.3929 | +0.8929 | 21 of 21 |",
    "| 16 | 21 | +0.7687 | -0.4286 | +0.9643 | 18 of 21 |",
    "| targets with a mean below 0 | 4 of 7 | 4 of 7 | 5 of 7 | 7 of 7 | 6 of 7 | 7 of 7 |",
]
LOG_CHECKS = [f"wrote benchmark_final/e1_parta/{REPORT} md5 {OUTS[REPORT]}",
              f"wrote benchmark_final/e1_parta/{TABLE} md5 {OUTS[TABLE]}"]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): E1, a check that our NLEEP and PARC "
    "implementations are correct, since their negative correlations may look like bugs. Design: "
    "docs/paperB_e1_nleep_parc_check_design.md (commit 318cda0, 2026-12-14) with "
    "docs/paperB_e1_partA_amendment3.md (commit 5b92745, 2026-12-20); the references, checks and "
    "reading rule are those of 14.22 (Part A1, synthetic and NLP): the PARC authors' code "
    "(github.com/dbolya/parc at commit ddfca43, methods.py and constants.py pinned by md5) and, "
    "since no NLEEP code by its authors was found, an NLEEP reference assembled from scikit-learn "
    "PCA (32 components) and GaussianMixture (diagonal, the case seed, other arguments at "
    "scikit-learn's defaults, so its initialization and stopping rule differ from our EM's) with "
    "the PARC authors' LEEP. Part A2 (this section) is knowledge tracing: the features of scratch "
    "and the 7 encoders on the 7 targets at seeds 42, 1 and 2 (168 cases), recomputed with "
    "scripts/score_task2.py features_like_logme at the recorded arguments (n_students 3000, "
    "max_positions 50000) on the gpu partition. Before any comparison the recomputed parc and "
    "nleep (K = 4, 8 and 16) had to equal the recorded scores within 1e-6, or the script stops; "
    "the recorded scores are the tg1_parc_kt files of 12.21 and the tg1_task2_kt files that 12.3 "
    "judges (md5s as pinned in 12.21 and 12.28 and in the script). Checks: P1, P2 with its "
    "standardization and PCA-solver parts, P3 at 0.95 (the bar set after 14.19 Outcome 3 was "
    "known), L1 within 1e-9, L2 at 0.95 for each K, and the sign question: the reference's scores "
    "judged on the 21 rankings of 12.3 exactly as 12.3 judges our NLEEP "
    "(analysis/evaluate_estimators.py, pretrained view), next to ours, which must reproduce 12.3 "
    "or the script stops. The design's rule for it: if the reference also ranks negatively, the "
    "negative correlation is a property of the estimator on these features. Code and tests: "
    "commit c2953fe (2026-12-20), before any Part A2 run; before that commit the script was run on "
    "the Mac only on synthetic features and a stubbed reference (no project data). Run: test job "
    "12762561 (4 passed, 0 failed); 7 GPU extract jobs, 12762578 to 12762584 (50000 rows of 256 "
    "dimensions per case); 7 CPU score jobs, 12762637 to 12762643; one CPU report job, 12768036; "
    "all COMPLETED 0:0 in the qt environment, which imports the reference directly. Evidence "
    "class: pre-specified. Definitions: analysis/paperB_e1_parta2.py score() (line 154; the "
    "recorded-score stop at line 207), sign_question() (line 253; the 12.3 stop at line 281), "
    "report() (line 291); the per-case checks are analysis/paperB_e1_parta.py parc_case() (line "
    "110) and nleep_case() (line 122), counted by summarize() (line 199) and judged by verdicts() "
    "(line 228). Post-hoc diagnostics (evidence class: post hoc): "
    "analysis/paperB_e1_parta2_posthoc.py and its test were written after the Part A2 report and "
    "its independent review were read. They read only e1_parta_a2.tsv and "
    "e1_parta_a2_eval_cells.tsv (md5-pinned), change no check, bar or verdict, and report (a) the "
    "Spearman between our NLEEP and the reference within each of the 21 rankings, over the 7 "
    "encoders with scratch left out (within(), line 34), and (b) for each target the mean over its "
    "3 seeds of the Spearman the 12.3 judging gives (per_target(), line 65; it stops unless our "
    "mean Spearman over the 21 rankings equals 12.3's at four decimals). The post-hoc report was "
    "first written on the Mac from md5-verified copies of those two files, before the script's "
    "commit; this patcher pins the report's md5, which equals the Mac run's.")
READ = (
    "_Read: pre-specified, Part A2 (knowledge tracing, 168 cases), except where marked post hoc. "
    "Every recomputed parc and nleep score equals the recorded one within 1e-6 (672 records, "
    "largest difference 8.9e-09), so the checks run on scores equal to the recorded ones within "
    "1e-6 (the recorded parc and the NLEEP that 12.3 judges). PARC: P1 holds on 168 of 168 cases (largest difference "
    "1.4e-17), so the distance and rank-correlation code our recorded PARC shares computes the "
    "official values after the PCA. P2 holds on 0 of 168; its standardization part (the "
    "standardization our recorded PARC omits) reaches 1.1e-01, its PCA-solver part 7.3e-03. P3: "
    "our recorded PARC ranks the cases like the official at Spearman +0.8130, under the 0.95 bar; "
    "the standardized variant parc_scaled (in no recorded result and not part of the rule; its "
    "difference from the official is the PCA-solver part) reaches +0.9164. P2 and P3 fail, so "
    "PARC does not pass Part A2. By the reading rule the failed P2 is attributed to its two parts, "
    "the omitted standardization and the PCA solver, not to the distance or rank-correlation code. "
    "NLEEP: L1 holds on 168 of 168 cases for K = 4, 8 and 16 (largest difference 1.8e-14), so our "
    "LEEP step equals the PARC authors' LEEP, and L2 reaches +0.9800, +0.9780 and +0.9900, above "
    "the 0.95 bar, so NLEEP passes Part A2: at these settings (PCA 32, diagonal mixture, K = 4, 8 "
    "and 16) our NLEEP and a reference sharing those model choices but not our fitting procedure "
    "rank the 168 cases, pooled across the 7 targets, nearly alike. Post hoc, within each of the "
    "21 rankings (7 encoders, scratch left out) the two agree less: their Spearman averages "
    "+0.4405, +0.5068 and +0.7687 for K = 4, 8 and 16 and is below 0.95 in 21, 21 and 18 of 21 "
    "rankings. Since L2 stayed under the bar on the synthetic group of Part A1, NLEEP does not "
    "pass Part A as a whole under the design's rule, and no part of this check shows that our "
    "NLEEP equals the NLEEP authors' code. Sign question: judged on the 21 rankings of 12.3 (ours "
    "reproduced at -0.1837, -0.1531 and -0.3197), the reference's mean Spearman is -0.1224, "
    "-0.2806 and -0.3367 for K = 4, 8 and 16, below zero on 15, 18 and 18 of 21 rankings (ours "
    "14, 12 and 18 of 21). The reference's mean over the 21 rankings (7 targets at seeds 42, 1 "
    "and 2; no interval) is also below zero at every K, so by the design's rule the negative "
    "knowledge-tracing correlation of NLEEP is a property of the estimator at these settings (PCA "
    "32, diagonal mixture, K = 4, 8 and 16) on these features. Post hoc, the reference's mean per "
    "target (3 seeds each) is below zero on 4, 7 and 7 of 7 targets for K = 4, 8 and 16 (ours 4, "
    "5 and 6 of 7). This check does not say why NLEEP ranks negatively here, and it does not test "
    "the features, the model choices or the 12.3 judging, which both sides share. Limits: the "
    "NLEEP reference is not the NLEEP authors' code (none was found), and the knowledge-tracing "
    "cases test our settings, which may differ from the papers' defaults; the P3 bar was set "
    "after Part B was known; P3 and L2 are Spearman correlations over all 168 cases, pooled across "
    "the 7 targets, so they include differences between targets as well as rankings within them, "
    "and for L2 the post-hoc agreement within a ranking is lower, so L2 mostly reflects "
    "differences between the 21 rankings (targets and seeds) and does not show agreement within a "
    "ranking; why L2 is high "
    "here and under the bar on the synthetic group is not tested._")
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


def lower(ln: str, add: str) -> str:
    m = HEADING.match(ln)
    if not m:
        return ln
    if len(m.group(1)) != 2:
        sys.exit("ABORT: an unexpected heading level in a report; nothing written")
    return add + ln


def body(text: str, title: str, name: str, add: str) -> list[str]:
    lines = text.rstrip("\n").split("\n")
    if lines[0] != title or lines[1] != "":
        sys.exit(f"ABORT: {name} does not start with its title; nothing written")
    return [lower(ln, add) for ln in lines[2:]]


def check_table(p: Path) -> None:
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if len(rows) != 2352:
        sys.exit(f"ABORT: {len(rows)} table rows, expected 2352; nothing written")
    if {r["group"] for r in rows} != {"kt"}:
        sys.exit("ABORT: the table holds a group other than kt; nothing written")
    tol = {"P1": 1e-6, "P2": 1e-6, "L1": 1e-9, "recorded_parc": 1e-6, "recorded_nleep": 1e-6}
    want = {"P1": (168, 168), "P2": (168, 0), "L1": (504, 504), "recorded_parc": (168, 168),
            "recorded_nleep": (504, 504)}
    for c, (n, k) in want.items():
        sel = [r for r in rows if r["check"] == c]
        ok = sum(float(r["abs_diff"]) <= tol[c] for r in sel)
        if (len(sel), ok) != (n, k):
            sys.exit(f"ABORT: {c} has {ok} of {len(sel)} within, expected {k} of {n}; "
                     "nothing written")


def build(d: Path, log: str, test_log: str) -> str:
    main_text, post_text = (d / REPORT).read_text(), (d / POSTHOC).read_text()
    text = main_text + "\n" + post_text
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    missing += [c for c in LOG_CHECKS if c not in log]
    if "4 passed, 0 failed" not in test_log:
        missing.append("4 passed, 0 failed (test log)")
    if missing:
        sys.exit("ABORT, the reports do not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the reports: {extra}; nothing written")
    check_table(d / TABLE)
    files = ([f"{p} {m}" for p, m in CODE.items()]
             + [f"benchmark_final/e1_parta/{n} {m}" for n, m in OUTS.items()]
             + [" ".join(RUN_LOG), "reference methods.py fe287d95103c7b47476b2b3816724dad",
                "reference constants.py 1c37820cf9cc0433ce93d0052f2f4163"])
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(files) + ". The score parts and the evaluator "
                     "outputs are listed with their md5s in the report's first paragraph.")
    L += [""] + wrap("Report as written by analysis/paperB_e1_parta2.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + body(main_text, TITLE, REPORT, "##")
    L += ["", POST_HEAD, ""] + wrap("Post-hoc report as written by "
                                    "analysis/paperB_e1_parta2_posthoc.py, its title replaced by "
                                    "this heading and its headings lowered three levels:")
    L += [""] + body(post_text, POST_TITLE, POSTHOC, "###")
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final/e1_parta",
                    help="folder holding the outputs of job 12768036 and the post-hoc report")
    ap.add_argument("--run-log", default=RUN_LOG[0])
    ap.add_argument("--test-log", default=TEST_LOG)
    a = ap.parse_args()
    d = Path(a.reports)
    for p, m in CODE.items():
        pinned(p, m)
    for n, m in OUTS.items():
        pinned(d / n, m)
    pinned(Path(a.run_log), RUN_LOG[1])
    if not Path(a.test_log).is_file():
        sys.exit(f"ABORT: {a.test_log} is missing; nothing written")
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.23")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.22; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.22; "
                 "nothing written")
    i = src.index(ANCHOR)
    body_text = build(d, Path(a.run_log).read_text(), Path(a.test_log).read_text())
    out = src[:i] + "\n" + body_text.rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.23")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
