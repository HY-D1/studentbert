from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "c872a66d13f108235040155aa05bd8fa"
LAST = ("### 14.33 The analyses of 14.14, 14.15, 14.19 and 14.20 on the final vision gold (additional experiment "
        "3c)")
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b|\bCIFAR-100\b|\bImageNet-1K\b|\bTable 5\b")
ADD = Path("benchmark_final/paperB_additional")
REP = ADD / "3_adaptation.md"
MODULES = {"va": "analysis/paperB_vision_adapt.py", "ad": "scripts/c6x_adapt.py",
           "ca": "analysis/paperB_c5_vision.py"}
CODE = {
    "docs/paperB_vision_extension_design.md": "bec1021f6dab82bc4758ef137861b6a3",
    "docs/paperB_vision_extension_amendment1.md": "41d69a735d3b86f02c1aa14f9e315c2b",
    "docs/paperB_vision_extension_amendment3.md": "cca250e4bc3cc02c6ab59802ea490ab8",
    "docs/paperB_c5_vision_amendment1.md": "ff689d52efd9864e0a9dca4d2d96abcd",
    "analysis/paperB_vision_adapt.py": "4487b961033c3143bb9cc76265afb9d4",
    "analysis/paperB_c5_vision.py": "ee6c71a2d4e48d1d9ce9b75c58d01a3a",
    "analysis/paperB_vision_extension.py": "e6b141ebfc2bf217226416789b08c83d",
    "scripts/c5_vision.py": "ac64e41ecab1e4ee8db98ed67ffdf608",
    "scripts/c6x_adapt.py": "e84eb59d3cf870967cfec7203cdb0837",
    "scripts/c6x_adapt_fp32.py": "56038d937e6a5664bbe21ba57ceae6de",
    "tests/test_paperB_vision_adapt.py": "b3a00fbe03afb597d8a2fc2435a89b73",
    "tests/test_c6x_adapt.py": "37a2045648cc1e9b213213d940de760c",
    "tests/test_c6x_adapt_fp32.py": "ea81386e5b5091b4001c4fd730dbd4f3",
}
REPORTS = {REP: "947de40c73c25f2a64b4485a12657c71"}
TABLES = [
    (REP, "3_adaptation_3a.tsv", "50815e1a34bb386f9c0a609df4d222d0"),
    (REP, "3_adaptation_3b.tsv", "83cd613125c6f718701458279236c507"),
]
CHECKS = [
    (REP, "| standard | pets | densenet121 | 0.0001 | new | 91.50 | 90.94 | 91.93 | yes |"),
    (REP, "| standard | pets | inception_v3 | 0.0001 | new | 93.16 | 92.77 | 92.23 | no |"),
    (REP, "| hetero | dermamnist_c | convnextv2_base.fcmae | 3e-05 | new | 84.27 | 82.02 | 77.97 | no |"),
    (REP, "| hetero | cifar100 | convnextv2_base.fcmae | 3e-05 | 14.18 | 44.21 | 31.65 | 53.00 | yes |"),
    (REP, "| standard | pets | hscore | 5 | +0.0091 | +0.0575 |"),
    (REP, "| standard | pets | logme | 5 | -0.1455 | +0.0531 |"),
    (REP, "| hetero | pets | hscore | 4 | +0.0629 | +0.0769 |"),
    (REP, "| hetero | pets | logme | 4 | +0.0699 | +0.0909 |"),
    (REP, "| eurosat | LP-FT | 0.6084 | +0.5175 | +0.5315 | 0.12 | 0.12 | 0.12 |"),
    (REP, "| eurosat | F (C6 gold) | 0.4386 | +0.7128 | +0.7656 | 0.15 | 0.13 | 0.13 |"),
    (REP, "- B minus P, shift: predicted direction on 2 of 2 targets."),
    (REP, "- B minus P, gap hscore: predicted direction on 1 of 2 targets."),
    (REP, "- B minus P, gap logme: predicted direction on 1 of 2 targets."),
    (REP, "- F minus B, shift: predicted direction on 2 of 2 targets."),
    (REP, "- F minus B, gap hscore: predicted direction on 2 of 2 targets."),
    (REP, "- F minus B, gap logme: predicted direction on 2 of 2 targets."),
]
CASE = r"^\| (?:standard|hetero) \| \w+ \| "
COUNTS = [
    (REP, CASE + r"\S+ \| \S+ \| not run \| ", 8),
    (REP, CASE + r"(?!densenet121 )\S+ \| \S+ \| (?:new|14\.18) \| .*\| (?:yes|no) \|$", 10),
    (REP, CASE + r"(?!densenet121 )\S+ \| \S+ \| (?:new|14\.18) \| .*\| yes \|$", 4),
]
TASK_34 = (
    "Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 3): 3a, linear probing then "
    "fine-tuning (LP-FT) for the models whose fine-tuned accuracy is below their frozen reference; 3b, the "
    "adaptation regimes of 14.18 on the final gold of 14.29. 3c is in 14.33. Design: "
    "docs/paperB_vision_extension_design.md (commit 5cfe1e3, 2026-12-27); script commits 80d15d8, c1b1e78 and "
    "4ec9865 (2026-12-27), before the final gold existed. Evidence class: 3a is pre-specified, with amendment 3 for"
    " one case; 3b is a pre-specified rerun, read descriptively as in 14.18 (2 targets, no interval). Known before "
    "the design: 10 cases below their reference, 9 of them on Pets, and the runs of 14.18, which include LP-FT of "
    "convnextv2_base.fcmae on CIFAR-100. Known before the report: the fine-tuned accuracies and the F rows of 3b "
    "(14.29). New in 3b are 18 last-block and LP-FT runs. Cluster jobs: 15 training jobs with 45 runs, 13130066 for"
    " the case of amendment 3 (3 runs), and 13130067 for the report.")
RUNS_34 = (
    "Amendment 3 (commit b7a4f20, script 02ef02b): LP-FT of densenet121 on Pets stopped at its start check on both "
    "tries (13125060 and 13127073), before any training step, with a start accuracy of 2.72 against a reference of "
    "92.80 on the validation images. 26 of the 37 weights of one feature of the frozen readout are larger than the "
    "largest float16 value, so in 16-bit precision the outputs were not numbers. For this case only, the start "
    "check, the training and the evaluation ran in float32; readout, rate, seeds and all other settings stayed. The"
    " amendment was written after the other 45 runs had finished and, as it states, before any LP-FT or block test "
    "accuracy of them was read. The rerun started at 92.80 and had no non-finite loss. All other runs use 16-bit "
    "mixed precision.")
READOUTS_34 = (
    "Readouts: LP-FT starts from the folded frozen readout, those of 14.18 for the heterogeneous zoo on CIFAR-100 "
    "and EuroSAT, the refits of 14.32 for Pets and the saved weights for DermaMNIST-C. 14.32 says that two stopped "
    "refit jobs did not log their CPU model; lookup jobs on both nodes, c0687 and c0625, give Intel Xeon E5-2680 v4"
    " (2026-12-30).")
NOTE_34 = (
    "How to read the report: 'F (C6 gold)' is the final gold of 14.29 here. Its run checks at the end cover the 144"
    " runs of 3b (126 of 14.18 and 18 new); the other 30 new runs also passed the start check, all within 0.14 "
    "points of the frozen reference on the validation images. Definitions: the case list is adaptation_cases() of "
    "scripts/c6x_adapt.py (line {ad.adaptation_cases}), the count of 3a lpft_check() and the gaps with replaced "
    "values replaced_gaps() of analysis/paperB_vision_adapt.py (lines {va.lpft_check} and {va.replaced_gaps}), the "
    "regimes golds() and directions() of analysis/paperB_c5_vision.py (lines {ca.golds} and {ca.directions}). "
    "Margins of 3a on Pets, in correct test images summed over the 3 seeds (11,007 in all): the cases that reach "
    "the reference are above it by 12 (vit_base_patch14_dinov2.lvd142m, above on 2 of 3 seeds), 29 "
    "(vit_base_patch16_224.augreg_in21k_ft_in1k, above on 2 seeds and equal on 1), 48 (densenet121) and 88 "
    "(resnet152), the last two above on 3 of 3 seeds; the closest misses are 15 (convnext_base.fb_in22k_ft_in1k) "
    "and 25 (mobilenet_v2). Two of the cases that reach it and two that miss it are thus less than 0.3 points away,"
    " and the binomial standard error of one accuracy on the 3,669 test images is about 0.3 to 0.5 points. "
    "DermaMNIST-C, computed from the saved predictions for this section: 948 of the 1,227 test images are in one "
    "class; convnextv2_base.fcmae after LP-FT has 949, 971 and 950 correct images (seeds 42, 1, 2) and gives that "
    "class to 99.4%, 88.6% and 96.2% of the images; its validation accuracy falls from 88.31 at the start to 78.18,"
    " 80.98 and 80.28, where naming that class alone gives 78.18. Standard Pets, post hoc: with one of the 5 "
    "replaced values left out, the LogME gap runs from -0.0636 (without inception_v3) to +0.0896 (without "
    "resnet152), and it is +0.0440 without densenet121. Recomputed once without project code from the saved "
    "predictions, and equal: all of 3a but the LP-FT value taken from 14.18, and the F rows of 3b. The B and LP-FT "
    "rows of 3b were not recomputed that way; the script first reproduces every value of the table of 14.18. The "
    "per-seed LP-FT values of convnextv2_base.fcmae on CIFAR-100 are not in 14.18 and were not looked at. Limits: 3"
    " seeds; no intervals, and the noise of the test images is not covered; one rate per case, the one chosen for "
    "normal fine-tuning, so LP-FT at its own best rate could do better; the cases were selected for a low "
    "fine-tuned mean, so part of a gain over that mean is expected from chance alone; the 8 cases not run are all "
    "on DTD, so 3a says nothing about that target; one case ran in another precision. How the result enters Paper B"
    " is Prof. Hazra's decision.")
READ_34 = (
    "_Read: 3a. LP-FT brings 5 of the 11 cases that were run to their frozen reference or above. Without "
    "densenet121 on Pets, the case in another precision, it is 4 of 10. One of the 5 is the case taken from 14.18. "
    "Four calls on Pets, two in each direction, rest on small margins (see above), and no interval was computed, so"
    " the count is descriptive. At the rate of normal fine-tuning, the deficit is thus gone with LP-FT in some "
    "cases and not in others. The 8 cases beyond the cap, all on DTD, were not run. The LP-FT mean is above that of"
    " normal fine-tuning in all cases but two, though barely for two of them on Pets (94.63 against 94.59 and 92.43"
    " against 92.34), and the cases were selected for a low fine-tuned mean, so part of that is expected from "
    "chance alone. The two exceptions are inception_v3 on Pets (92.23 against 92.77) and convnextv2_base.fcmae on "
    "DermaMNIST-C (77.97 against 82.02, reference 84.27). In the second LP-FT fails: it starts at the reference and"
    " ends close to naming the most common class for every image (see above). On Pets the differences from the "
    "reference are small, as were those of normal fine-tuning: the largest shortfall is 92.43 against 93.65 "
    "(vit_base_patch16_224.dino), the largest excess 93.63 against 92.83 (resnet152). Only on CIFAR-100 is the gain"
    " large (53.00 against 31.65 fine-tuned and 44.21 frozen), for convnextv2_base.fcmae again, whose fine-tuning "
    "is unstable there. Check only: with the LP-FT values in place, the LogME gap of the standard zoo on Pets "
    "changes sign (-0.1455 to +0.0531), but the new value lies inside the interval of 14.32 for this gap ([-0.2947,"
    " +0.0712]) and its sign depends on single cases (see above), so this is no evidence of a real change. The "
    "H-score gap goes from +0.0091 to +0.0575. In the heterogeneous zoo on Pets the LogME and H-score gaps go from "
    "+0.0699 to +0.0909 and from +0.0629 to +0.0769; on CIFAR-100 and DermaMNIST-C nothing changes. Such a ranking "
    "mixes two training methods, LP-FT only where fine-tuning fell short, so normal fine-tuning stays the main "
    "result. 3b. Descriptive. All six direction counts are the same as in 14.18: the shift is in the predicted "
    "direction on 2 of 2 targets for both pairs (for B minus P almost by construction, because P's correlation is "
    "1), F minus B on 2 of 2 for each gap, and B minus P on 1 of 2 for each gap (opposite on CIFAR-100, -0.1049 for"
    " H-score and -0.0699 for LogME). 3 of the heterogeneous cases on these two targets have a new rate, and "
    "EuroSAT moves most. Its F, already in 14.29, has rho_ref 0.4386 (was 0.7123) and gaps of +0.7128 for H-score "
    "(was +0.4110) and +0.7656 for LogME (was +0.3516). Its LP-FT gaps are +0.5175 (was +0.4126) and +0.5315 (was "
    "+0.2937), with the same rho_ref, 0.6084. LP-FT now lies between P and F for the shift on both targets, which "
    "14.18 did not find on EuroSAT: F minus LP-FT is -0.1698 there (was +0.1039), negative in all 3 seeds but close"
    " to zero in one (-0.0175). For the H-score gap on EuroSAT the same difference is +0.1953 with one seed below "
    "zero (-0.0596). For the gaps LP-FT lies between P and F on EuroSAT only; on CIFAR-100 its gaps (+0.0629 and "
    "+0.0420) are larger than those of F (+0.0210 and -0.0350). On CIFAR-100 the changes from 14.18 are small (F "
    "had +0.0350 and -0.0140). On EuroSAT the fine-tuned accuracies are close together, and the two models with a "
    "new rate gain little (98.40 to 98.59 and 98.52 to 98.71), so very small differences reorder the ranking. The "
    "second of them, convnext_base.fb_in22k_ft_in1k, is now the best model of F there, so the best model of LP-FT "
    "is no longer that of F._")
SECTIONS = [
    {"sec": "14.34", "head": "### 14.34 LP-FT below the frozen reference, and the adaptation regimes on the final "
                             "gold (additional experiments 3a and 3b)",
     "own": [TASK_34, RUNS_34, READOUTS_34], "note": NOTE_34, "read": READ_34, "reports": [REP],
     "how": "Report, its title replaced by this heading and its headings lowered two levels, with 'Final gold:' "
            "put before the headings that 14.18 also has; otherwise verbatim:",
     "files": list(CODE),
     "quotes": [
         ("14.18", "| cifar100 | F (C6 gold) | 0.8741 | +0.0350 | -0.0140 | 0.16 | 0.04 | 0.04 |"),
         ("14.18", "| eurosat | LP-FT | 0.6084 | +0.4126 | +0.2937 | 0.12 | 0.12 | 0.12 |"),
         ("14.18", "| eurosat | F (C6 gold) | 0.7123 | +0.4110 | +0.3516 | 0.12 | 0.10 | 0.10 |"),
         ("14.18", "| F minus LP-FT | shift | eurosat | +0.1039 | no prediction |  | -0.1157, +0.0443, +0.1729 |"),
         ("14.18", "| eurosat | F (C6 gold) | 98.30 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes |"),
         ("14.29", "| hetero | eurosat | convnext_base.fb_in1k | 0.0003, 0.001 | 0.0001 | 0.0003 | 98.35 | 98.45 | "
                   "98.40 | 98.59 | no |"),
         ("14.29", "| hetero | eurosat | convnext_base.fb_in22k_ft_in1k | 0.0003, 0.001 | 0.0001 | 0.0003 | 98.45 | "
                   "98.48 | 98.52 | 98.71 | no |"),
         ("14.32", "| standard | pets | logme | 3669 | -0.1455 [-0.2947, +0.0712] |")],
     "e3": [("3a, LP-FT for models below their frozen reference",
             "pre-specified (design and scripts before the final gold; amendment 3 for one case; one case "
             "reuses runs of 14.18; most cases on the list known before the design)", "yes", "Evidence class: 3a is pre-specified, with"),
            ("3b, the regimes of 14.18 on the final gold", "pre-specified rerun, descriptive reading", "yes",
             "3b is a pre-specified rerun, read descriptively as in 14.18")]},
]


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> str:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")
    return p.read_text(encoding="utf-8")


def wrap(text: str) -> list[str]:
    return textwrap.wrap(text, width=100, break_long_words=False, break_on_hyphens=False)


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def note(text: str) -> str:
    def line(m: re.Match) -> str:
        code = Path(MODULES[m[1]]).read_text(encoding="utf-8").split("\n")
        at = [i for i, ln in enumerate(code, 1) if ln.startswith(f"def {m[2]}(")]
        if len(at) != 1:
            sys.exit(f"ABORT: {m[2]}() is not once in {MODULES[m[1]]}; nothing written")
        return str(at[0])
    return re.sub(r"\{(\w+)\.(\w+)\}", line, text)


def body(text: str, p: Path) -> list[str]:
    title, blank, *rest = text.rstrip("\n").split("\n")
    return [re.sub(r"^## (?!Experiment)", "#### Final gold: ", ln).replace("## Experiment", "#### Experiment")
            if ln.startswith("## ") else ln for ln in rest]


def numbers(text: str) -> set[str]:
    return set(NUM.findall(REFERENCES.sub("", MD5.sub("", text))))


def e3_rows(src: str, s: dict, own: list[str]) -> list[str]:
    for *_, quote in s["e3"]:
        if "\n".join(own).count(quote) != 1 or quote in src:
            sys.exit(f"ABORT: E3 quote not once in section {s['sec']}: {quote!r}; nothing written")
    return wrap("E3 rows (columns and quote rule of 14.24) for this section:") + [
        "", "| section | part | class | pre-specified | evidence in RESULTS.md |", "|---|---|---|---|---|",
        *(f'| {s["sec"]} | {part} | {cls} | {pre} | "{quote}" |' for part, cls, pre, quote in s["e3"])]


def build(src: str, s: dict, text: dict[Path, str]) -> str:
    for sec, q in s["quotes"]:
        if section(src, sec).count(q) != 1:
            sys.exit(f"ABORT: quote not once in section {sec}: {q!r}; nothing written")
    known = numbers("\n".join([*(text[p] for p in s["reports"]), *(q for _, q in s["quotes"])]))
    known |= {str(n) for p, _, n in COUNTS if p in s["reports"]}
    if extra := sorted(numbers(s["read"]) - known):
        sys.exit(f"ABORT: numbers in the {s['sec']} reading not in its reports: {extra}; nothing written")
    files = [f"{p} {CODE[p]}" for p in s["files"]] + [f"{p.name} {REPORTS[p]}" for p in s["reports"]]
    files += [f"{n} {m}" for p, n, m in TABLES if p in s["reports"]]
    out = ["", s["head"]]
    for part in s["own"]:
        out += ["", *wrap(part)]
    out += ["", *wrap("Files (md5): " + ", ".join(files) + ". The data files are listed in the report.")]
    out += ["", "Recorded lines this concerns, quoted (section in brackets):", ""]
    out += [f'- ({sec}) "{q}"' for sec, q in s["quotes"]]
    out += ["", *wrap(s["how"])]
    for p in s["reports"]:
        out += ["", *body(text[p], p)]
    out += ["", *wrap(note(s["note"]))]
    read = wrap(s["read"])
    return "\n".join([*out, "", *e3_rows(src, s, out + read), "", *read])


def main() -> None:
    for p, m in CODE.items():
        pinned(Path(p), m)
    text = {p: pinned(p, m) for p, m in REPORTS.items()}
    for p, name, m in TABLES:
        pinned(p.parent / name, m)
        if m not in text[p]:
            sys.exit(f"ABORT: {p} names another {name}; nothing written")
    for p, line in CHECKS:
        if text[p].split("\n").count(line) != 1:
            sys.exit(f"ABORT: check line not once in {p}: {line!r}; nothing written")
    for p, pattern, n in COUNTS:
        if (got := len(re.findall(pattern, text[p], re.M))) != n:
            sys.exit(f"ABORT: {got} lines of {p} match {pattern!r}, expected {n}; nothing written")
    src = TARGET.read_text(encoding="utf-8")
    if all(s["head"] in src for s in SECTIONS):
        print("skip (already applied): 14.34")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.33; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.33; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + "\n".join(build(src, s, text) for s in SECTIONS)
    if "PENDING" in new or "@@" in new:
        sys.exit("ABORT: the new text has an open placeholder; nothing written")
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.34")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
