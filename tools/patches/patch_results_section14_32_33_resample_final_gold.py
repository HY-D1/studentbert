from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "3c58c1fd9cc430f6cb7ea660c3b5f7aa"
LAST = "### 14.31 Checks: one target or model left out, fixed rankings, next-skill readout, corrected PARC"
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b|\bCIFAR-100\b|\bImageNet-1K\b|\bTable 5\b")
ADD = Path("benchmark_final/paperB_additional")
RES, FIN = ADD / "5e_resample.md", ADD / "3c_final_gold.md"
MODULES = {"vr": "analysis/paperB_vision_resample.py", "fg": "analysis/paperB_c6_final_gold.py",
           "cv": "analysis/paperB_c6_vision.py", "c7": "analysis/paperB_c7_estimators.py",
           "e1": "analysis/paperB_e1_partb.py", "ps": "analysis/paperB_stats_new.py"}
CODE = {
    "docs/paperB_seed_noise_and_checks_design.md": "9315bc2d3355d072827d152c3278a0af",
    "docs/paperB_vision_extension_design.md": "bec1021f6dab82bc4758ef137861b6a3",
    "docs/paperB_vision_extension_amendment1.md": "41d69a735d3b86f02c1aa14f9e315c2b",
    "docs/paperB_vision_extension_amendment2.md": "4e53398e420c6a846115c07cad39c7d5",
    "analysis/paperB_vision_resample.py": "fb3a7fb9ad767065d7c91c999f639f4c",
    "analysis/paperB_c6_final_gold.py": "5b720595500a1ff99ee0d93d514f6506",
    "analysis/paperB_c6_vision.py": "78e40705383c134c0124ff3aef0dcf02",
    "analysis/paperB_c6_posthoc.py": "d258ffae6ac0d66e91ee71e32465dc2e",
    "analysis/paperB_c7_estimators.py": "929c4aebe7ba7121c994350821a6ae82",
    "analysis/paperB_e1_partb.py": "788c03100557dc9ec884af8eda51eccf",
    "analysis/paperB_stats_new.py": "996127d97961d2065f16060c79bf3772",
    "scripts/c6x_parc_scaled.py": "8dba45690757d71c844de19cb00d9e06",
    "src/estimators/parc_scaled.py": "bc44ab07fab6d4ea9589f5e8e31db218",
    "tools/c6x_refits.sh": "b9c1b06211cd6b0f8d22cd5875f34aaf",
    "tests/test_paperB_vision_resample.py": "b91e802ba1b133c0433b565fb12bbeab",
    "tests/test_c6x_refits.py": "3dab78bc339ec6ab354ac9ac9b7da78a",
    "tests/test_paperB_c6_final_gold.py": "f156872beb6fe5647d4bc2550662245d",
}
REPORTS = {RES: "d5e41cf069df0662955dddea923a6fc5", FIN: "6fa708ca2a11cad6601524eb7742fc1d"}
TABLES = [
    (RES, "5e_resample.tsv", "d35094e21357083b9ea12ffd1535aecf"),
    (FIN, "3c_final_gold.tsv", "342f44e28404e5fb9878637dc2d3de60"),
    (FIN, "3c_parc_scaled.tsv", "2f8a48cdf5da1f2c9b7953896a8aa90c"),
]
CHECKS = [
    (RES, "| hetero | mean over 7 targets | hscore |  | +0.2451 [+0.1244, +0.3239] |"),
    (RES, "| hetero | mean over 7 targets | logme |  | +0.2666 [+0.1601, +0.3620] |"),
    (RES, "| standard | mean over 6 targets | hscore |  | -0.1145 [-0.2024, +0.0525] |"),
    (RES, "| standard | mean over 6 targets | logme |  | -0.1303 [-0.2435, +0.0376] |"),
    (RES, "| hetero | aircraft | logme | 3333 | +0.1608 [+0.1399, +0.1748] |"),
    (FIN, "Reproduced first from the recorded gold: 14.14 704 values, 14.15 1792 values, 14.19 108 values, "
          "14.20 392 values."),
    (FIN, "| H1 | Mixed (shift 1/4, gap 7/8, opposite shift 2/4) | Mixed (shift 1/4, gap 7/8, opposite shift "
          "1/4) |"),
    (FIN, "| H2 standard | Supported (shift 4/4, gap 6/8, opposite shift 0/4) | Supported (shift 4/4, gap 7/8, "
          "opposite shift 0/4) |"),
    (FIN, "| H2 hetero | Supported (shift 4/4, gap 8/8, opposite shift 0/4) | Supported (shift 4/4, gap 8/8, "
          "opposite shift 0/4) |"),
    (FIN, "| transrate | 6 of 8, the gap holds | 4 of 8, mixed |"),
    (FIN, "| logme | 4 of 8, mixed | 3 of 8, mixed |"),
    (FIN, "| ped | 6 of 8 | the gap holds | 5, 5, 6 |"),
    (FIN, "- H1, 11 models: Mixed (shift 3/4, gap 7/8, opposite shift 1/4)."),
    (FIN, "| standard | hscore | gap | -0.0547 [-0.2684, +0.1840]; -0.1759 to +0.0423 | 4 | 0 |"),
    (FIN, "| standard | logme | gap | -0.1353 [-0.2194, -0.0432]; -0.1774 to -0.0986 | 4 | 0 |"),
    (FIN, "| hetero | hscore | gap | +0.4580 [+0.0420, +0.8740]; +0.2656 to +0.6036 | 4 | 0 |"),
    (FIN, "| hetero | logme | gap | +0.4397 [+0.0175, +0.8618]; +0.2669 to +0.5979 | 4 | 0 |"),
    (FIN, "| pets | parc_scaled | 11 | -0.2739 | -0.1530 |"),
    (FIN, "- parc_scaled against Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not within 0.1 on both targets."),
]
GAP = r"^\| (?:standard|hetero) \| \w+ \| \w+ \| \d+ \| "
COUNTS = [
    (RES, GAP + r"[+-]", 26),
    (RES, GAP + r"\S+ \[\+", 5),
    (RES, GAP + r"\S+ \[-\S+ -", 4),
    (RES, GAP + r"\S+ \[-\S+ \+", 17),
]
TASK_32 = (
    "Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 5e): draw the vision test images"
    " again with replacement, 1,000 times, and recompute both rankings and the gap on the same images each time. "
    "The seed-noise parts of Experiment 5 are in 14.28 and 14.30. Design: "
    "docs/paperB_seed_noise_and_checks_design.md (commit 5cfe1e3, 2026-12-27); script commit f5619b9 "
    "(2026-12-27); both were committed before the final gold of 14.29 existed. Evidence class: pre-specified. The"
    " golds of the four old targets had been read before the design, and the gaps themselves had been read in "
    "14.29 before this run, so only the intervals are new. Amendment 2 of 14.29 (2a7ee9b, 2026-12-28), written "
    "before any resampling result existed, takes DTD out of the standard-zoo H-score here too and fixes where the"
    " refits run. Cluster job: 13124995.")
RUNS_32 = (
    "Refits: the predictions of the frozen readouts of the four old targets had not been saved, so the readouts "
    "were fitted again with the recorded C, and a refit counts if its numbers of correct validation and test images"
    " are within 2 of the record. The first attempts stopped on that rule (amendment 2). On c0687 (standard zoo) "
    "the differences on CIFAR-100, validation and test, were -1 and -1 for resnet34, -1 and -2 for resnet50, +1 and"
    " +2 for resnet101, 0 and +1 for resnet152, and -1 and +3 for densenet121, where it stopped. On c0625 "
    "(heterogeneous zoo) 14 refits were exact, vit_base_patch16_224.augreg_in21k_ft_in1k on Pets had -1 and 0, and "
    "vit_base_patch16_224.mae on Pets +1 and +6, where it stopped. By the order of nodes fixed in amendment 2, "
    "every zoo and target was then accepted on its first node: standard zoo, CIFAR-100 d0097, Pets d0142, EuroSAT "
    "d0142, BloodMNIST d0146; heterogeneous zoo, CIFAR-100 d0142, Pets c3002, EuroSAT d0038, BloodMNIST d0142. CPU "
    "models in the logs of these jobs: AMD EPYC 7702 on d0142 and d0146, Intel Xeon Platinum 8276 on d0097 and "
    "d0038, Intel Xeon E5-2680 v2 on c3002. The two stopped jobs did not log theirs (c0687 and c0625 have 28 CPUs "
    "each). All 92 refits in use have the same numbers of correct images as the record.")
NOTE_32 = (
    "Definitions in analysis/paperB_vision_resample.py: the draws are draw_counts() (line {vr.draw_counts}), the "
    "gap on each draw gaps() (line {vr.gaps}), the 2.5 and 97.5 percentiles interval() (line {vr.interval}), the "
    "refits and the 2-image rule refit_one() (line {vr.refit_one}). Fine-tuned accuracy is the mean over the 3 "
    "seeds at the gold rate; the estimator scores are fixed, and so is the chosen rate. In a mean, the targets "
    "are fixed and their images are drawn independently. Both zoos use the same draws of a target. The point "
    "estimates were recomputed once without project code and agree; the intervals were not. Limits: these are "
    "plain percentile intervals, and a redraw adds noise to both rankings, so an interval need not be centered on"
    " its gap; noise alone can give a positive gap (14.30 shows this for seeds), and 5e does not compute how "
    "large a gap image noise alone would give; the training and validation images are not redrawn.")
READ_32 = (
    "_Read: when the test images are redrawn, the heterogeneous mean gap stays above zero for both scores. This "
    "is an interval around the observed gap, not a test against the gap that image noise alone would give, and it"
    " covers one source of noise only. Heterogeneous zoo, 7 targets: the mean gap is +0.2451 [+0.1244, +0.3239] "
    "for H-score and +0.2666 [+0.1601, +0.3620] for LogME. Standard zoo, 6 targets (DTD not defined): -0.1145 "
    "[-0.2024, +0.0525] and -0.1303 [-0.2435, +0.0376], both inconclusive. The result does not replace two other "
    "checks of the same heterogeneous gaps. Over the choice of targets the H-score mean is inconclusive, +0.2451 "
    "[-0.0166, +0.5724] (14.29), and neither score passes the test against seed noise (14.30). Per target, 5 of "
    "the 26 defined gaps have an interval above zero, all in the heterogeneous zoo: both scores on EuroSAT "
    "(H-score +0.7128 [+0.2443, +0.9371]) and BloodMNIST (+1.0351 [+0.5168, +1.3880]), and LogME on Aircraft "
    "(+0.1608 [+0.1399, +0.1748]). 4 are below zero, all in the standard zoo: both scores on CIFAR-100 (H-score "
    "-0.3455 [-0.4455, -0.2634]) and Aircraft (-0.3000 [-0.4545, -0.1909]). The other 17 are inconclusive, among "
    "them every gap on Pets, DermaMNIST-C and DTD. The heterogeneous BloodMNIST gaps are above zero here although"
    " that ranking is not reliable across seeds (14.30)._")
TASK_33 = (
    "Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 3c): run the analyses of 14.14, "
    "14.15, 14.19 and 14.20 again, because their numbers depend on the vision ranking. 14.18 is not here: it belongs to "
    "the report of Experiment 3. Design: docs/paperB_vision_extension_design.md (commit 5cfe1e3, 2026-12-27): the "
    "recorded definitions on the final gold of 14.29, for the 4 targets and 2 zoos of 14.14. Script commits c1b1e78 "
    "and 4ec9865 (2026-12-27), before that gold existed. Evidence class: a pre-specified rerun; each analysis keeps "
    "the class of its section, so the diagnostics marked post hoc stay post hoc. The H-score and LogME gaps had been "
    "read in 14.29. The script first reproduces the recorded values of all four sections from the old gold and stops "
    "if one differs; none did. Cluster job: 13128708, which also scored PARC with standardized components (15.18) on the "
    "standard zoo, as the design asks for 14.19.")
NOTE_33 = (
    "How to read the report: its column 'recorded gold' is the gold as recorded in 14.14, before correction "
    "15.27. 9 of the 92 cases have another rate than that; two of them are the corrections of 15.27 "
    "(vit_base_patch16_clip_224.laion2b and convnext_base.clip_laion2b on BloodMNIST) and 7 come from Experiment "
    "1. The reading below compares with the corrected values. Definitions: the final gold is read by final_gold()"
    " of analysis/paperB_c6_final_gold.py (line {fg.final_gold}), which stops if a gold differs at an unchanged "
    "rate; the hypothesis counts are comparisons() and reading() of analysis/paperB_c6_vision.py (lines "
    "{cv.comparisons} and {cv.reading}), the 6-of-8 rule reading() of analysis/paperB_c7_estimators.py (line "
    "{c7.reading}), 14.19 outcomes() of analysis/paperB_e1_partb.py (line {e1.outcomes}), 14.20 c6_d1(), "
    "d1_summary() and c6_d2() of analysis/paperB_stats_new.py (lines {ps.c6_d1}, {ps.d1_summary} and {ps.c6_d2})."
    " The H-score and LogME parts were recomputed once without project code and agree; the other estimators and "
    "PARC were not. Limits: 3 seeds and 4 targets per zoo; the counts are not significance claims; the new "
    "targets are not in these analyses (five of the seven estimators on them: 14.29; PED and LEAD were not run "
    "there). The earlier sections stay as recorded; analysis/make_paperB_f1_vision.py still reads the recorded "
    "table of 14.14. How the result enters Paper B is Prof. Hazra's decision.")
READ_33 = (
    "_Read: on the final gold the readings of 14.14 stand (H1 Mixed, H2 Supported in both zoos), one reading of "
    "14.15 changes (TransRate goes from 'the gap holds' to mixed), and so does one of 14.20 (the LogME gap of the"
    " standard zoo goes from inconclusive to below zero). 'Was' below is the value after correction 15.27. 14.14."
    " For H1 the shift comparison still holds on 1/4 targets (Pets), and the opposite on 1/4 (CIFAR-100; was "
    "2/4). On the mean gold the shift is larger in the heterogeneous zoo on 3 of 4 targets, but on EuroSAT and "
    "BloodMNIST in only 1 of 3 seeds, so neither direction holds there. On EuroSAT the heterogeneous rho_ref "
    "falls from 0.7123 to 0.4386, below the 0.4795 of the standard zoo. For H2 in the standard zoo 7/8 gap "
    "comparisons hold (was 6/8). On heterogeneous BloodMNIST rho_ref is 0.1156 (was -0.0595). Without "
    "convnextv2_base.fcmae (post hoc) H1 stays Mixed, and the shift comparison holds on 3/4 targets (was 2/4). "
    "14.15. The gap holds for H-score (6 of 8 cells), SFDA (7), PED (6, was 7), GBC (7, was 6) and LEAD (7, was "
    "6). TransRate has 4 (was 6): its gap turns negative on standard Pets (+0.0455 to -0.0091) and on "
    "heterogeneous EuroSAT (+0.0424 to -0.5120). LogME stays mixed with 3 (was 4). H-score and PED are at the "
    "threshold; PED has 5, 5 and 6 cells on the single seeds and loses heterogeneous EuroSAT (+0.1873 to "
    "-0.1285). The hypothesis counts of the added estimators move by one or two targets: H1 holds for TransRate "
    "on 3/4 (was 4/4), and H2 holds in the heterogeneous zoo for PED on 2/4 (was 3/4) and for LEAD on 3/4 (was "
    "2/4), and in the standard zoo for LEAD on 4/4 (was 3/4). 14.20. In the heterogeneous zoo the mean gap over "
    "the 4 targets is above zero for both scores, +0.4580 [+0.0420, +0.8740] for H-score (was +0.3790) and "
    "+0.4397 [+0.0175, +0.8618] for LogME (was +0.3344); all four H-score gaps are positive, so that interval "
    "cannot reach zero. In the standard zoo the H-score gap is inconclusive (-0.0547 [-0.2684, +0.1840]), as "
    "before, and the LogME gap is now below zero (-0.1353 [-0.2194, -0.0432], was -0.0694 [-0.2023, +0.1011]). "
    "These are the values of 14.29. Over all 7 heterogeneous targets the H-score gap is inconclusive and the "
    "LogME gap above zero (14.29), and neither passes the test against seed noise (14.30). H-score now misses the"
    " best model on 1 of 4 standard targets (was 2) and LogME on 2 (was 3); in the heterogeneous zoo both still "
    "miss it on 3, and their loss on EuroSAT, 0.13 points, is now beyond the 0.1-point margin, so the mean regret"
    " with ties as zero is 0.08 (was 0.05). 14.19. Nothing changes on CIFAR-100. On Pets the weighted tau against"
    " our gold moves for every variant, and for two of the four NLEEP settings the sign changes (-0.1501 to "
    "+0.0282 and -0.0424 to +0.1340). PARC with standardized components has +0.6898 on CIFAR-100 and -0.1530 on "
    "Pets against our gold; against the LogME Table 5 golds it has +0.7361 and +0.4259, not within 0.1 of the "
    "published PARC values. With it in the place of our PARC in the rule of 14.19, that comparison cannot judge "
    "it either._")
SECTIONS = [
    {"sec": "14.32", "head": "### 14.32 Resampling the vision test images (additional experiment 5e)",
     "own": [TASK_32, RUNS_32], "note": NOTE_32, "read": READ_32, "reports": [RES],
     "how": "Report, verbatim, headings lowered three levels:",
     "files": ["docs/paperB_seed_noise_and_checks_design.md", "docs/paperB_vision_extension_amendment2.md",
               "analysis/paperB_vision_resample.py", "tools/c6x_refits.sh", "tests/test_paperB_vision_resample.py",
               "tests/test_c6x_refits.py"],
     "quotes": [("14.29", "| hetero | hscore | 7 | +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | "
                          "inconclusive |"),
                ("14.30", "_Read: on vision none of the four main tests passes. In the heterogeneous zoo the mean "
                          "gap could be")],
     "e3": [("5e, resampling of the vision test images",
             "pre-specified (design and script before the final gold; old golds already read before the design, "
             "the gaps before the intervals; amendment 2 of 14.29 applies)", "yes", "both were committed before the final gold of 14.29 existed. Evidence class:")]},
    {"sec": "14.33", "head": "### 14.33 The analyses of 14.14, 14.15, 14.19 and 14.20 on the final vision gold "
                             "(additional experiment 3c)",
     "own": [TASK_33], "note": NOTE_33, "read": READ_33, "reports": [FIN],
     "how": "Report, its title replaced by this heading and its headings lowered two levels, with 'Section' "
            "put before section numbers and 'Final gold:' before the other headings; otherwise verbatim:",
     "files": ["docs/paperB_vision_extension_design.md", "docs/paperB_vision_extension_amendment1.md",
               "analysis/paperB_c6_final_gold.py", "analysis/paperB_c6_vision.py", "analysis/paperB_c6_posthoc.py",
               "analysis/paperB_c7_estimators.py", "analysis/paperB_e1_partb.py", "analysis/paperB_stats_new.py",
               "scripts/c6x_parc_scaled.py", "src/estimators/parc_scaled.py",
               "tests/test_paperB_c6_final_gold.py"],
     "quotes": [
         ("14.14", "CIFAR-100 (rho_ref 0.8741 against 0.7455) and EuroSAT (0.7123 against 0.4749), and on "
                   "BloodMNIST"),
         ("14.15", "holds for all five added estimators: SFDA 7 of 8, PED 7 of 8, TransRate 6 of 8, GBC 6 of 8 and "
                   "LEAD"),
         ("14.15", "| standard | pets | transrate | 11 | +0.4273 | +0.3818 | +0.0455 (-0.1240 to +0.2587) | +0.3016 "
                   "| resnet101 | no | 0.24 |"),
         ("14.15", "| hetero | eurosat | transrate | 12 | -0.0839 | -0.1263 | +0.0424 (-0.3475 to +0.1888) | "
                   "-0.1102 | convnext_base.fb_in22k_ft_in1k | no | 0.15 |"),
         ("14.15", "| hetero | eurosat | ped | 12 | +0.6224 | +0.4351 | +0.1873 (-0.1861 to +0.3776) | +0.3374 | "
                   "vit_base_patch16_224.dino | no | 0.12 |"),
         ("14.20", "standard zoo the gap is +0.0090 [-0.2684, +0.3272] for H-score and -0.0694 [-0.2023, +0.1011] "
                   "for"),
         ("15.27", "-0.0595 against 0.2273. The rest of the sentence stands, 1 of 3 seeds included."),
         ("15.27", "mean gaps are smaller, +0.3790 for H-score (was +0.3992) and +0.3344 for LogME (was +0.3782). "
                   "On")],
     "e3": [("3c, the analyses of 14.14, 14.15, 14.19 and 14.20 on the final gold",
             "pre-specified rerun with the recorded definitions (each keeps the class of its section)", "yes",
             "Evidence class: a pre-specified rerun; each analysis keeps the class of its section,")]},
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
    first, *rest = text.rstrip("\n").split("\n")
    if p != FIN:
        return ["#### " + first.removeprefix("# "), *("###" + ln if ln.startswith("##") else ln for ln in rest)]
    return [re.sub(r"^(#+) (14\.)?", lambda m: f"##{m[1]} " + (f"Section {m[2]}" if m[2] else "Final gold: "), ln)
            for ln in rest[1:]]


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
        print("skip (already applied): 14.32, 14.33")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.31; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.31; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + "\n".join(build(src, s, text) for s in SECTIONS)
    if "PENDING" in new or "@@" in new:
        sys.exit("ABORT: the new text has an open placeholder; nothing written")
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.32, 14.33")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
