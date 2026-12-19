from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "8a21ea9bdc8ab1214118f2197d021e6b"
BF = Path("benchmark_final")
REPORT = BF / "paperB_c7_estimators_report.md"
PINNED = {
    Path("docs/paperB_c7_estimators_design.md"): "8866ba38d76ad7bd8fde9d265a5a09e5",
    Path("docs/paperB_c7_amendment1_ped_rescaling.md"): "eca3f5a88997c6fdfbd92ace6146fcc7",
    Path("docs/paperB_c7_amendment2_sources.md"): "2bf65324f24f2a77e97ac69abf722b96",
    Path("docs/paperB_c7_amendment3_lead_and_analysis.md"): "6d9d2a4d0adcb48a50db5ddd652e897a",
    Path("scripts/c7_score.py"): "286144b7ae4f1598732945955a1615e4",
    Path("src/estimators/transrate.py"): "fbed49fcdf0e567b72e8d17bbfa96fc9",
    Path("src/estimators/gbc.py"): "08045d654dda3382f29b0d3ccf32dbf8",
    Path("src/estimators/lead.py"): "48f0416851a7d96dccd4f81333621c61",
    Path("tests/test_c7_score.py"): "4d621146e5101715f793e91f61f921d2",
    Path("tests/test_lead.py"): "3ebdcd1d0b8dd2fe15d6f543efe4a7c7",
    Path("analysis/paperB_c7_estimators.py"): "929c4aebe7ba7121c994350821a6ae82",
    Path("tests/test_paperB_c7_estimators.py"): "2442cdd0bf50ea09e336abd0a66dafe7",
    Path("analysis/paperB_c6_vision.py"): "78e40705383c134c0124ff3aef0dcf02",
    Path("configs/c6/logme2021_table5.tsv"): "9ed0efc5cc9c381bb906638eb4d26618",
    Path("configs/c7/published_tauw.tsv"): "4c0dfac215263eadb8b0355446004257",
    BF / "c7r2_standard_sfda.tsv": "f81e3580b1755c082e308ebd94e80a5e",
    BF / "c7r2_standard_ped.tsv": "f45db3245313a31d774477885e853c8b",
    BF / "c7r2_standard_transrate.tsv": "1c29dc8633aa0845a2088c450f4b43c7",
    BF / "c7r2_standard_gbc.tsv": "5d7202b6a177da7a2e3058aa5a412403",
    BF / "c7r2_hetero_sfda.tsv": "b79220cd64db77dfe13d3c9a06b5ad88",
    BF / "c7r2_hetero_ped.tsv": "4bd9d5675109f394cb7021616cc023a6",
    BF / "c7r2_hetero_transrate.tsv": "b2a051a81cf3db93b0fdb96ca4a05526",
    BF / "c7r2_hetero_gbc.tsv": "196f4f653f87dcd6b3b0f8e8b35128ba",
    BF / "c7lead_standard.tsv": "a5dfc01cd4f2758c01455a730a814dd4",
    BF / "c7lead_hetero.tsv": "dde3fcd0db81488b1988f38c863496ab",
    Path("c7lead_standard_12713268.log"): "3b15c9de67c14d32ffda74c11e83c9d0",
    Path("c7lead_hetero_12713269.log"): "6cf8f42a22a341bc91248d131b32c3c6",
    BF / "paperB_c6_vision.tsv": "3428cf54656de1aa72feeb2f663dfbcf",
    BF / "paperB_c6_vision_gold.tsv": "b5bdd82cc27c71dd81628bf9d213e63d",
    REPORT: "557e2a1055ac6257160bbe8e6212bf09",
    BF / "paperB_c7_estimators.tsv": "132385ca3301550900b08613eb0556b6",
}
HEAD = "### 14.15 C7. SFDA, PED, TransRate, GBC and LEAD on the vision benchmark"
LAST = "### 14.14 C6. Vision benchmark with two zoos and domain-shifted targets"
ANCHOR = "\n\n## 15. Corrections"
TITLE = "# C7: SFDA, PED, TransRate, GBC and LEAD on the C6 vision benchmark"
CHECKS = [
    "PED main run is run B (general_X = the candidate's own training features), not the authors' "
    "rescaling (amendment 2: ImageNet validation images unavailable).",
    "- Not scorable (dropped, never imputed): standard sfda 0; standard ped 0; standard transrate "
    "0; standard gbc 0; hetero sfda 0; hetero ped 0; hetero transrate 0; hetero gbc 0; standard "
    "lead 0; hetero lead 0.",
    "| hscore | 6 of 8 | the gap holds | 6, 6, 6 |",
    "| logme | 4 of 8 | mixed | 3, 5, 4 |",
    "| sfda | 7 of 8 | the gap holds | 6, 7, 7 |",
    "| ped | 7 of 8 | the gap holds | 5, 6, 6 |",
    "| transrate | 6 of 8 | the gap holds | 3, 5, 5 |",
    "| gbc | 6 of 8 | the gap holds | 7, 8, 6 |",
    "| lead | 6 of 8 | the gap holds | 7, 8, 6 |",
    "| sfda | 4/4 | 0/4 | 3/4 | 1/4 | 4/4 | 0/4 |",
    "| ped | 2/4 | 2/4 | 4/4 | 0/4 | 3/4 | 1/4 |",
    "| transrate | 3/4 | 1/4 | 3/4 | 1/4 | 0/4 | 3/4 |",
    "| gbc | 3/4 | 1/4 | 3/4 | 1/4 | 4/4 | 0/4 |",
    "| lead | 1/4 | 2/4 | 3/4 | 0/4 | 2/4 | 2/4 |",
    "| cifar100 | lead | 9 of 9 | +0.2491 | 0.835 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), "
    "Table 1, p. 6) |",
    "| pets | lead | 9 of 9 | -0.1466 | 0.841 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, "
    "p. 6) |",
    "| cifar100 | sfda | 9 of 9 | +0.7497 |",
    "| pets | sfda | 9 of 9 | +0.6340 |",
    "| cifar100 | ped | 9 of 9 | +0.3054 | 0.749 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), "
    "Table 1, p. 6) |",
    "| cifar100 | gbc | 9 of 9 | +0.5624 | 0.830 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), "
    "Table 1, p. 6) |",
    "| pets | gbc | 9 of 9 | +0.4786 | 0.358 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, "
    "p. 6) |",
    "| hetero | bloodmnist | sfda | 12 | +0.9510 | -0.2667 | +1.2177 (+0.8598 to +1.5646) |",
    "| hetero | bloodmnist | ped | 12 | +0.8392 | -0.3719 | +1.2111 (+0.8041 to +1.6123) |",
    "| hetero | bloodmnist | lead | 12 | +0.6993 | -0.0737 | +0.7730 (+0.5818 to +1.3377) |",
    "| hetero | bloodmnist | transrate | 12 | +0.4196 | +0.3895 | +0.0301 (-0.1891 to +0.2423) |",
    "| hetero | pets | transrate | 12 | +0.5664 | +0.1818 | +0.3846 (+0.2722 to +0.4266) |",
    "| standard | eurosat | gbc | 11 | +0.6424 | +0.0501 | +0.5923 (+0.3690 to +0.4963) |",
    "| hetero | cifar100 | ped | 12 | +0.3147 | +0.1189 | +0.1958 (+0.1259 to +0.2308) | +0.0999 | "
    "convnextv2_base.fcmae | no | 59.43 |",
    "| standard | pets | hscore | 11 | +0.7727 | +0.7000 | +0.0727 (+0.0757 to +0.2032) |",
    "| hetero | cifar100 | 0.0134 (vit_base_patch16_224.augreg_in21k_ft_in1k) | 0.6975 | 0.9789 |",
    "liblinear ConvergenceWarnings (LinearSVC default iteration limit, as amendment 3 fixes it): 3,",
]
INTRO = (
    "Task: Prof. Hazra (task list of 2026-11-30, Paper B): C7, run SFDA, PED, LEAD, TransRate and "
    "GBC on the vision benchmark with the official code, and not on knowledge tracing. Design: "
    "docs/paperB_c7_estimators_design.md (commit 318cda0, 2026-12-14), committed before any C7 "
    "code or run, fixed the source rule (official repository; else the authors' printed listing; "
    "else a later paper's public code; else our own from the paper), the inputs (the C6 training "
    "features and labels of both zoos on the 4 targets, the C6 golds and frozen reference), "
    "outcomes 1 to 5 and the reading rule. Amendment 1 (commit 4864636, 2026-12-18) fixed PED's "
    "rescaling input (run A: ImageNet validation features; run B: the candidate's own training "
    "features, as sensitivity). Amendment 2 (commit a9afefb, with the scorer, before any C7 "
    "score) fixed the sources found at setup and made run B PED's main run, because ImageNet "
    "validation images were not available (Harry, 2026-12-18); run A was not run. Amendment 3 "
    "(commit 4698374, 2026-12-18) fixed the LEAD settings the paper leaves open and the analysis "
    "details; it was written after the SFDA, PED, TransRate and GBC scores existed (checked then "
    "only for md5s, row counts, status and agreement between two compute nodes) and before any "
    "LEAD score or C7 correlation with a gold. Sources: SFDA and PED official repositories "
    "(TencentARC/SFDA 3b7edf76, lixiaotong97/PED e5af6e79, called unchanged); TransRate the "
    "authors' printed listing (src/estimators/transrate.py); GBC the authors' code in "
    "google-research stable_transfer, transcribed from TensorFlow to numpy (src/estimators/gbc.py); "
    "LEAD our implementation from the paper (src/estimators/lead.py; no authors' code found). "
    "Runs: scripts/c7_score.py at commit b3c55f3 (md5 d4618cef67529a9f55669eccabfabffa; jobs "
    "12712660 to 12712667, the c7r2 files) and at commit 9321cd0 for LEAD (md5 "
    "286144b7ae4f1598732945955a1615e4, pinned below, which only adds LEAD; jobs 12713268 and "
    "12713269, tests job 12713241); every row "
    "scored with status ok. The analysis (analysis/paperB_c7_estimators.py and its test, commit "
    "4f4e5db) was tested on synthetic fixtures; before its commit it was run on the Mac on real "
    "inputs only for the md5 pins, the C6 reproduction and the LEAD log parsing, with no C7 "
    "correlation with a gold computed; it then ran once on the cluster (job 12715032). Evidence "
    "class: pre-specified for outcomes 1 to 5 and the reading; the LEAD diagnostics are "
    "descriptive. Definitions in analysis/paperB_c7_estimators.py: rho_frozen, rho_tuned, gap = "
    "rho_frozen minus rho_tuned, pick, top-1 and regret against the best gold in the zoo, and "
    "weighted tau = scipy.stats.weightedtau(score, gold) with its defaults (judge(), line 135, "
    "and tau_w(), line 127; Spearman, pick and the rank-1 tie stop from analysis/paperB_c6_vision.py "
    "pick(), line 158); the script reproduces every C6 value of benchmark_final/paperB_c6_vision.tsv "
    "and checks its own H-score and LogME values against them (reproduce_c6(), line 84, and "
    "all_outcomes(), line 146); the reading counts the 8 (zoo, target) cells with gap > 0 on the "
    "mean gold: at least 6, the gap holds; at most 2, no gap; otherwise mixed (reading(), line "
    "169); Outcome 3 applies the C6 rule (a comparison holds on the mean gold and in at least 2 of "
    "the 3 single-seed golds; holds() of analysis/paperB_c6_vision.py, line 196) to the gaps "
    "(comparisons(), line 177); Outcome 4 is weighted tau of each score against the fine-tuned "
    "accuracies of configs/c6/logme2021_table5.tsv over the 9 standard models they cover, next "
    "to the values in configs/c7/published_tauw.tsv, checked against the rendered PDF pages "
    "(published(), line 204); the LEAD diagnostics map each c_k line and liblinear warning of the "
    "pinned LEAD logs to the model scored next and check each score against the score file "
    "(lead_log(), line 220).")
READ = (
    "_Read: by the design's reading rule (gap > 0 on at least 6 of 8 cells on the mean gold), the "
    "gap holds for all five added estimators: SFDA 7 of 8, PED 7 of 8, TransRate 6 of 8, GBC 6 of "
    "8 and LEAD 6 of 8, as for H-score (6 of 8); LogME, from C6, is mixed (4 of 8). The margins "
    "are thin: TransRate, GBC and LEAD are at the threshold, and on the single-seed golds "
    "TransRate has 3, 5 and 5 cells, PED 5, 6 and 6, SFDA 6, 7 and 7, and GBC and LEAD 7, 8 and 6 "
    "(the same cells on seeds 42 and 1, different cells on seed 2). The reading is a count over 8 "
    "cells, not a significance claim. On heterogeneous BloodMNIST, where the frozen reference "
    "itself has rho_ref -0.1333 against the gold, the gap is largest for SFDA (+1.2177), PED "
    "(+1.2111) and LEAD (+0.7730), as for H-score (+1.0879) and LogME (+1.1055); TransRate's gap "
    "there is +0.0301 (its largest is heterogeneous Pets, +0.3846), and GBC's largest is standard "
    "EuroSAT (+0.5923). Outcome 3 (counts out of 4): H1 holds for SFDA 4, GBC 3, TransRate 3, PED "
    "2 and LEAD 1; H2 holds in the standard zoo for 3 or 4 of the added estimators each, and in "
    "the heterogeneous zoo for SFDA 4, GBC 4, PED 3, LEAD 2 and TransRate 0 (opposite 3). "
    "Caveats: PED is run B, not the authors' rescaling. LEAD is our implementation from the paper; "
    "its weighted tau against the LogME Table 5 golds (+0.2491 on CIFAR-100, -0.1466 on Pets) is "
    "far from the published 0.835 and 0.841. Our values differ from the published ones for other "
    "estimators too, since zoos, golds and features differ (SFDA, official code, +0.7497 and "
    "+0.6340 against 0.866 and 0.734 in the SFDA paper or 0.749 and 0.625 in the LEAD paper; PED "
    "run B +0.3054 against 0.749 on CIFAR-100; GBC +0.5624 against 0.830 on CIFAR-100 and +0.4786 "
    "against 0.358 on Pets), but LEAD's differences are the largest and on Pets the sign is "
    "reversed; the LEAD row therefore describes LEAD as implemented here. Seen after the "
    "run (descriptive): LEAD picks the model with the lowest c_k median in 5 of 8 cells (resnet34 "
    "on standard CIFAR-100 and Pets; vit_base_patch16_224.augreg_in21k_ft_in1k on heterogeneous "
    "CIFAR-100, Pets and BloodMNIST); on heterogeneous CIFAR-100 that median is 0.0134, where the "
    "score is near 0 whatever the SVM fit. There were 3 liblinear convergence warnings, all in "
    "heterogeneous cells. PED's regret of 59.43 on heterogeneous CIFAR-100 comes from its pick "
    "convnextv2_base.fcmae, the model whose CIFAR-100 gold is far below its frozen reference in "
    "C6. As in C6, a gap on the mean gold can fall outside its single-seed range (H-score, "
    "standard Pets: +0.0727, seeds +0.0757 to +0.2032), since rho against the mean gold is not the "
    "mean of the single-seed rhos. The median time per score on CPU is 0.3 to 24.1 seconds. "
    "Limits: the design's limits apply (4 targets per zoo; our features differ from the published "
    "settings; defaults not tuned on our golds); Outcome 4 compares different zoos and golds and "
    "is not a gate._")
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
    if len(m.group(1)) != 2:
        sys.exit("ABORT: an unexpected heading level in the report; nothing written")
    return "##" + ln


def build() -> str:
    for p, m in PINNED.items():
        pinned(p, m)
    text = REPORT.read_text()
    flat = " ".join(text.split())
    missing = [c for c in CHECKS if " ".join(c.split()) not in flat]
    if missing:
        sys.exit("ABORT, the report does not support the prose; nothing written:\n  "
                 + "\n  ".join(missing))
    extra = sorted(set(NUM.findall(READ)) - set(NUM.findall(text)))
    if extra:
        sys.exit(f"ABORT: the reading has numbers not in the report: {extra}; nothing written")
    lines = text.rstrip("\n").split("\n")
    if lines[0] != TITLE or lines[1] != "":
        sys.exit(f"ABORT: {REPORT} does not start with its title; nothing written")
    L = ["", HEAD, ""] + wrap(INTRO)
    L += [""] + wrap("Files (md5): " + ", ".join(f"{p} {m}" for p, m in PINNED.items()) + ".")
    L += [""] + wrap("Report as written by analysis/paperB_c7_estimators.py, its title replaced by "
                     "this heading and its headings lowered two levels:")
    L += [""] + [lower(ln) for ln in lines[2:]]
    L += [""] + wrap(READ)
    return "\n".join(L) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 14.15")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.14; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not found exactly once after 14.14; "
                 "nothing written")
    i = src.index(ANCHOR)
    out = src[:i] + "\n" + build().rstrip("\n") + src[i:]
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 14.15")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
