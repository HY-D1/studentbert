from __future__ import annotations

import argparse
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "8322ed9a195ea0aaa01f6075903bf327"
LAST = "### 15.26 The pooled r of section 6 (15.4, PO-8; 15.25)"
HEAD = "### 15.27 Paper B: two BloodMNIST rates of the C6 gold (14.14, 14.15, 14.20)"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
RULE = (Path("docs/paperB_vision_extension_amendment1.md"), "41d69a735d3b86f02c1aa14f9e315c2b")
CODE = [
    (Path("analysis/paperB_c6_tie_correction.py"), "5398d49f81bc8abdd5f9214e91e48af2"),
    (Path("tests/test_paperB_c6_tie_correction.py"), "09d7ac43c86c25d02aa18bc1e867066b"),
    (Path("analysis/paperB_c6_vision.py"), "78e40705383c134c0124ff3aef0dcf02"),
    (Path("analysis/paperB_c6_posthoc.py"), "d258ffae6ac0d66e91ee71e32465dc2e"),
    (Path("analysis/paperB_c7_estimators.py"), "929c4aebe7ba7121c994350821a6ae82"),
    (Path("analysis/paperB_stats_new.py"), "996127d97961d2065f16060c79bf3772"),
]
REPORT = ("correction.md", "d7524ff914af3e96fa6b3853d67c8548",
          "# Correction of two BloodMNIST rates in the C6 gold")
CHECKS = [
    "| hetero | bloodmnist | vit_base_patch16_clip_224.laion2b | 3e-05 | 1e-05 | 99.0256 | 98.9964 "
    "| 10,160 of 10,263 |",
    "| hetero | bloodmnist | convnext_base.clip_laion2b | 3e-05 | 1e-05 | 99.0743 | 98.9574 | 10,156 "
    "of 10,263 |",
    "## Section 14.14: 6 of 143 lines change",
    "## Section 14.14, post hoc: 2 of 58 lines change",
    "## Section 14.15: 11 of 154 lines change",
    "## Section 14.20: 5 of 203 lines change",
    "| corrected | hetero | bloodmnist | 1e-05 x5, 3e-05 x5, 0.0001 x2 | 7 of 12 |",
    "| corrected | hetero | bloodmnist | -0.0595 | -0.4725 to 0.1818 | vit_base_patch16_224.dino | no "
    "| 0.19 | 0.16 |",
    "| corrected | hetero | bloodmnist | hscore | +0.9371 | -0.0701 | +1.0071 (+0.8042 to +1.2995) | "
    "vit_base_patch16_224.dino | no | 0.19 |",
    "| corrected | hetero | bloodmnist | logme | +0.9371 | +0.0070 | +0.9301 (+0.7622 to +1.2462) | "
    "vit_base_patch16_224.dino | no | 0.19 |",
    "| corrected | hetero | bloodmnist | 98.96 | 99.21 | 0.25 | 0.08 | 0.02 | 0.10 | 1.22 |",
    "| corrected | transrate | 6 of 8 | the gap holds | 3, 5, 6 |",
    "| corrected | transrate | 4/4 | 0/4 | 3/4 | 1/4 | 1/4 | 3/4 |",
    "| corrected | lead | 1/4 | 3/4 | 3/4 | 0/4 | 2/4 | 2/4 |",
    "| corrected | hetero | hscore | gap | +0.3790 [+0.0490, +0.7711]; +0.1696 to +0.4937 | 4 | 0 |",
    "| corrected | hetero | logme | gap | +0.3344 [+0.0280, +0.7150]; +0.1358 to +0.4505 | 4 | 0 |",
]
TASK = (
    "Task: correct two fine-tuned golds of the C6 vision benchmark that do not follow its own rule, "
    "found on 2026-12-27 while the vision extension was prepared. The rule takes the rate with the "
    "highest mean validation accuracy and the smaller rate on a tie; gold_cell() of "
    "analysis/paperB_c6_vision.py (line 150) compares the means as floating-point numbers, so two "
    "rates with the same number of correct validation images can differ in the last digit. Evidence "
    "class: post hoc correction by the rule of 14.14, found without test accuracies and fixed in "
    "docs/paperB_vision_extension_amendment1.md (commit deabe99) after 14.14 was recorded and before "
    "any run of experiments 1 and 2 of the vision extension. analysis/paperB_c6_tie_correction.py (commit 7d6ef9f) reruns the "
    "recorded scripts of 14.14, 14.15 and 14.20 with the two rates chosen by the number of correct "
    "images and stops unless exactly these two cases of the gold table change; no model was trained. "
    "Before its commit it was tried on the Mac with run values rebuilt from the recorded gold table "
    "and, for the two models, their recorded accuracies at 1e-5 and 3e-5, and without 14.15; the values "
    "here are from the cluster run on the saved predictions (job 13040188), whose reports for 14.14, "
    "its post-hoc part and 14.20 equal those of the trial, apart from the command line that the 14.14 "
    "report prints. "
    "The earlier sections are not edited. 14.18 (CIFAR-100 and EuroSAT only) and 14.19 (standard zoo "
    "only) do not use the two golds. In experiment 1 of the vision extension, 'before' is the gold by "
    "this rule.")
ITEMS = [
    ([("14.14", "| hetero | bloodmnist | 1e-05 x3, 3e-05 x7, 0.0001 x2 | 5 of 12 |")],
     "vit_base_patch16_clip_224.laion2b has 5,100 correct validation images over 3 seeds at both 1e-5 "
     "and 3e-5, and convnext_base.clip_laion2b has 5,094 at both. By the rule both take 1e-5, not "
     "3e-5: 1e-05 x5, 3e-05 x5, 0.0001 x2, and 7 of 12 at a grid edge. Their golds are 98.9964 (was "
     "99.0256) and 98.9574 (was 99.0743)."),
    ([("14.14", "on BloodMNIST larger on the mean gold (-0.1333 against 0.2273) but in only 1 of 3 "
                "seeds")],
     "-0.0595 against 0.2273. The rest of the sentence stands, 1 of 3 seeds included."),
    ([("14.14", "they span 0.15 points (standard) and 0.24 (heterogeneous) across models"),
      ("14.14", "(ratio 1.85 and 1.19;"),
      ("14.14", "(single-seed rho_ref -0.6277 to 0.2772 in the heterogeneous zoo)"),
      ("14.14", "0.19 against 0.15)")],
     "Heterogeneous values: 0.25 points, ratio 1.22, single-seed rho_ref -0.4725 to 0.1818, and 0.19 "
     "against 0.16. The standard-zoo values stand."),
    ([("14.14", "| hetero | bloodmnist | hscore | +0.9371 | -0.1509 | +1.0879"),
      ("14.14", "| hetero | bloodmnist | logme | +0.9371 | -0.1684 | +1.1055")],
     "rho_tuned -0.0701 and gap +1.0071 for H-score, rho_tuned +0.0070 and gap +0.9301 for LogME. "
     "Picks, top-1 and regrets stand."),
    ([("14.14", "| hetero | bloodmnist | hscore | 0.19 | +0.00 | 1.3115 | +0.0000 |"),
      ("14.14", "| hetero | bloodmnist | logme | 0.19 | +0.00 | 1.3115 | +0.0000 |")],
     "Outcome 4, shift normalized 1.2121 for both. analysis/make_paperB_f1_vision.py reads the recorded "
     "table of 14.14, so its figure shows 1.3115."),
    ([("14.15", "where the frozen reference itself has rho_ref -0.1333 against the gold, the gap is "
                "largest for SFDA (+1.2177), PED (+1.2111) and LEAD (+0.7730), as for H-score "
                "(+1.0879) and LogME (+1.1055); TransRate's gap there is +0.0301"),
      ("14.15", "| standard | bloodmnist | lead | 11 | +0.7273 | +0.0455 | +0.6818")],
     "rho_ref -0.0595; SFDA +1.1752, PED +1.1649, H-score +1.0071 and LogME +0.9301, still the largest "
     "of their 8 cells. LEAD's gap there is +0.6608, so its largest is now standard BloodMNIST "
     "(+0.6818, the row quoted second, which stands). TransRate's gap there is +0.2620; its largest "
     "stays heterogeneous Pets. GBC's gap there is +0.5032 (was +0.4993)."),
    ([("14.15", "TransRate has 3, 5 and 5 cells"),
      ("14.15", "H1 holds for SFDA 4, GBC 3, TransRate 3, PED 2 and LEAD 1"),
      ("14.15", "LEAD 2 and TransRate 0 (opposite 3)")],
     "TransRate has 3, 5 and 6 cells. H1 holds for TransRate on 4 of 4 targets (was 3), and H2 in the "
     "heterogeneous zoo on 1 (was 0; opposite 3 stands). In the table of Outcome 3, LEAD's opposite "
     "count for H1 is 3 (was 2) and TransRate's is 0 (was 1)."),
    ([("14.20", "On the heterogeneous zoo it is +0.3992 [+0.0490, +0.8317] and +0.3782 [+0.0280, "
                "+0.8466], both above 0 with leave-one-target-out ranges that stay above 0 (+0.1696 to "
                "+0.5206 and +0.1358 to +0.5090): rho_frozen +0.8916 for both against rho_tuned "
                "+0.4924 and +0.5134")],
     "+0.3790 [+0.0490, +0.7711] and +0.3344 [+0.0280, +0.7150], both still above 0, with "
     "leave-one-target-out ranges +0.1696 to +0.4937 and +0.1358 to +0.4505; rho_tuned +0.5126 and "
     "+0.5572. rho_frozen stands."),
]
REFERENCES = re.compile(r"\b14\.\d\d\b")
READ = (
    "_Read: two of the 92 golds of 14.14 were taken at 3e-5 where the rule of 14.14 gives 1e-5, both "
    "in the heterogeneous zoo on BloodMNIST. The readings of 14.14 (H1 Mixed, H2 Supported in both "
    "zoos), of 14.15 (the gap holds for all five added estimators, LogME mixed) and of 14.20 (both "
    "heterogeneous mean gaps above 0) do not change; the Outcome 3 counts of 14.15 change for TransRate "
    "and LEAD. The mean gaps are smaller, +0.3790 for H-score "
    "(was +0.3992) and +0.3344 for LogME (was +0.3782). On this target two exact ties move rho_ref "
    "from -0.1333 to -0.0595 and TransRate's gap from +0.0301 to +0.2620, in line with the note in "
    "14.14 that its golds are nearly equal._")


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def wrap(text: str, indent: str = "") -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False,
                         subsequent_indent=indent)


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def flat(text: str) -> str:
    return " ".join(text.split())


def numbers(text: str) -> set[str]:
    return set(NUM.findall(REFERENCES.sub("", text)))


def read_pinned(path: Path, want: str) -> str:
    if not path.is_file() or md5b(path.read_bytes()) != want:
        sys.exit(f"ABORT: {path} is missing or not {want}; nothing written")
    return path.read_text(encoding="utf-8")


def build(src: str, report: str, rule: str) -> str:
    for c in CHECKS:
        if report.count(c) != 1:
            sys.exit(f"ABORT: check line not once in the report: {c!r}; nothing written")
    body = re.sub(r"(?m)^##", "####", report.split("\n", 1)[1]).strip("\n")
    files = ("Files (md5): " + ", ".join(f"{p} {m}" for p, m in (RULE, *CODE))
             + f", report {REPORT[0]} {REPORT[1]} (folder "
             "benchmark_final/paperB_additional/tie_correction).")
    out = ["", HEAD, "", *wrap(TASK), "", *wrap(files), "", "Corrections to 14.14, 14.15 and 14.20:", ""]
    known = set(NUM.findall(report)) | set(NUM.findall(rule))
    for wrong, text in ITEMS:
        for sec, q in wrong:
            if flat(section(src, sec)).count(q) != 1:
                sys.exit(f"ABORT: quote not once in {sec}: {q!r}; nothing written")
        quoted = "; ".join(f'({sec}) "{q}"' for sec, q in wrong)
        known |= set(NUM.findall(quoted))
        if extra := sorted(numbers(text) - known):
            sys.exit(f"ABORT: numbers in an item not in the report: {extra}; nothing written")
        out += wrap(f"- {quoted}: {text}", "  ")
    if extra := sorted(numbers(READ) - known):
        sys.exit(f"ABORT: numbers in the reading not in the report or items: {extra}")
    return "\n".join([*out, "", "Report by analysis/paperB_c6_tie_correction.py, its title replaced by "
                      "this heading and its", "headings lowered two levels:", "", body, "",
                      *wrap(READ)]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final/paperB_additional/tie_correction",
                    help="folder holding correction.md")
    a = ap.parse_args()
    src = TARGET.read_text(encoding="utf-8")
    if HEAD in src:
        print("skip (already applied): 15.27")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if heads[-1] != LAST or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.26; nothing written")
    for path, want in CODE:
        read_pinned(path, want)
    rule = read_pinned(*RULE)
    report = read_pinned(Path(a.reports) / REPORT[0], REPORT[1])
    if not report.startswith(REPORT[2] + "\n"):
        sys.exit("ABORT: unexpected report title; nothing written")
    new = build(src, report, rule)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: 15.27")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
