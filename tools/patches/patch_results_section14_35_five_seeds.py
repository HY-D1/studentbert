from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "0f87793ebd0ab7d9ccfcb151b5ecad11"
LAST = ("### 14.34 LP-FT below the frozen reference, and the adaptation regimes on the final gold "
        "(additional experiments 3a and 3b)")
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b|\bCIFAR-100\b|\bImageNet-1K\b|\bMNIST-C\b")
ADD = Path("benchmark_final/paperB_additional")
REP = ADD / "6_vision_five_seeds.md"
SIM = Path("benchmark_final/paperB_seed_noise/simulation_5_seeds.md")
MODULES = {"vf": "analysis/paperB_vision_five_seeds.py", "sn": "analysis/paperB_seed_noise.py"}
CODE = {
    "docs/paperB_vision_five_seeds_design.md": "788dc89bc8a583d87f07cc62ee02dca4",
    "docs/paperB_vision_five_seeds_amendment1.md": "6ee466210f1ecdd249f4e4dfc3f609a4",
    "docs/paperB_seed_noise_and_checks_design.md": "9315bc2d3355d072827d152c3278a0af",
    "docs/paperB_vision_extension_design.md": "bec1021f6dab82bc4758ef137861b6a3",
    "analysis/paperB_vision_five_seeds.py": "0e94efb52de07ed6f80ff6ff2d7c5bf8",
    "analysis/paperB_seed_noise.py": "a9f254f845608d488ff4c9b55748032f",
    "analysis/paperB_vision_checks.py": "8a3274b7cbc7dddfcea913d1f1af1fbd",
    "analysis/paperB_vision_extension.py": "e6b141ebfc2bf217226416789b08c83d",
    "scripts/c6x_seeds.py": "347dce2b489ab454d5dc252ef586f534",
    "scripts/c6x_finetune.py": "7e7957c7f1d72d13a67fb0884c47fa5e",
    "scripts/c6_finetune.py": "fb6e5c78eaef09be8754e08b8274d887",
    "slurm/generators/gen_c6x_seeds.sh": "a7918ec72d450d4d57bb3b6e6e94a40c",
    "tools/run_c6x_seeds.sh": "3303ef61e9f91c4ebd20e5bb851bbf6c",
    "tests/test_paperB_vision_five_seeds.py": "3cf89b38e89c6095be73fa73d15e1ce2",
    "tests/test_c6x_seeds.py": "fcca51acd9be12f0448f1c7530cec884",
    "tests/test_run_c6x_seeds.py": "2a9226d034b50285d77c8a120c97c231",
}
REPORTS = {REP: "96afdc9f3f8562877c7e93886e0aa1c2", SIM: "de45a90902f2728e533b79784b73a168"}
TABLES = [
    (REP, "6_vision_five_seeds_gold.tsv", "5c3deec2eef0897abb8af9b0529a954c"),
    (REP, "6_vision_five_seeds_reliability.tsv", "3fc0abf5320368db84bab6d66c790169"),
    (REP, "6_vision_five_seeds_tests.tsv", "387623a947862f5d7c17015b8b2d317d"),
    (REP, "6_vision_five_seeds_corrected.tsv", "0b46f60ebbcf62fcda6a0675dd7d3cba"),
    (REP, "6_vision_five_seeds_left_out.tsv", "d45bbee56b9775c6510d3a4d2cdba41e"),
    (REP, "6_vision_five_seeds_fixed.tsv", "d7bef0c22cf221a7e6195956573775ba"),
    (REP, "6_vision_five_seeds_fixed_means.tsv", "391e11e5539e1113937b81ecd9a9a521"),
    (SIM, "simulation_5_seeds.tsv", "9b31dab1762c9a114f9364ff352ed565"),
]
CHECKS = [
    (SIM, "SIMULATION PASS"),
    (REP, "Simulated check of 5b with 5 seeds: pass."),
    (REP, "| cifar100 | 23 | +1.91 | -0.06 |"),
    (REP, "| aircraft | 23 | +0.40 | -0.12 |"),
    (REP, "| 5 | hetero | logme | 7 | +0.2281 [-0.0030, +0.4909]; +0.1298 to +0.2801 | inconclusive |"),
    (REP, "| 5 | hetero | hscore | 7 | +0.2010 [-0.0280, +0.4775]; +0.0923 to +0.2555 | inconclusive |"),
    (REP, "| 5 | standard | logme | 6 | -0.1552 [-0.2667, -0.0394]; -0.1972 to -0.1171 | below zero |"),
    (REP, "| 5 | standard | hscore | 6 | -0.1423 [-0.2702, +0.0014]; -0.2053 to -0.1016 | inconclusive |"),
    (REP, "| 5 | heterogeneous zoo | all targets | hscore | 7 | +0.2010 | +0.1719 | +0.2677 | 0.2914 |"),
    (REP, "| 5 | heterogeneous zoo | all targets | logme | 7 | +0.2281 | +0.1710 | +0.2638 | 0.1519 |"),
    (REP, "| 5 | heterogeneous zoo | without convnextv2_base.fcmae | hscore | 7 | +0.2513 | +0.0633 | +0.1260 | 0.0005 |"),
    (REP, "| 5 | heterogeneous zoo | without convnextv2_base.fcmae | logme | 7 | +0.2892 | +0.0555 | +0.1143 | 0.0005 |"),
    (REP, "| 5 | Singh et al. order | hscore | 6 | +0.1000 [+0.0167, +0.1909]; +0.0619 to +0.1309 | above zero |"),
    (REP, "| 5 | Singh et al. order | logme | 6 | +0.1826 [+0.0273, +0.3659]; +0.1082 to +0.2428 | above zero |"),
    (REP, "- (b) interval of the mean gap without BloodMNIST above zero: not met. 6 targets, +0.0923 [-0.0548, +0.3190]; -0.0154 to +0.1360."),
]
COUNTS = [
    (REP, r"^\| 5 \| (?:standard|heterogeneous) zoo \| \w+ \| 1[12] \| 5 \| [^|]+ \| yes \|", 13),
    (REP, r"^\| [35] \| (?:standard|hetero) \| (?:hscore|logme) \| \d[^|]* \| [+-][^|]+ \| (?:above zero|below zero|inconclusive) \|$", 16),
]
STATEMENTS = [
    "| her rule for vision, part (a), decided on 3 seeds | not met: Finished 3 of 3, positive on 1: dermamnist_c -0.0885 (3 of 3 seeds), aircraft +0.0070 (2 of 3 seeds), dtd -0.0350 (0 of 3 seeds). | not met: Finished 3 of 3, positive on 1: dermamnist_c -0.1259 (4 of 5 seeds), aircraft +0.0070 (4 of 5 seeds), dtd -0.0350 (0 of 5 seeds). | no |",
    "| her rule for vision, part (b), decided on 3 seeds | not met: 6 targets, +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537. | not met: 6 targets, +0.0923 [-0.0548, +0.3190]; -0.0154 to +0.1360. | no |",
    "| mean gap, standard zoo, hscore, targets: 6 | inconclusive: -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | inconclusive: -0.1423 [-0.2702, +0.0014]; -0.2053 to -0.1016 | no |",
    "| mean gap, standard zoo, hscore, targets: 5, without BloodMNIST | below zero: -0.1993 [-0.3010, -0.0928]; -0.2513 to -0.1627 | below zero: -0.2053 [-0.2922, -0.1064]; -0.2543 to -0.1702 | no |",
    "| mean gap, standard zoo, logme, targets: 6 | below zero: -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | below zero: -0.1552 [-0.2667, -0.0394]; -0.1972 to -0.1171 | no |",
    "| mean gap, standard zoo, logme, targets: 5, without BloodMNIST | below zero: -0.1546 [-0.2891, -0.0090]; -0.2217 to -0.1046 | below zero: -0.1862 [-0.2909, -0.0560]; -0.2464 to -0.1464 | no |",
    "| mean gap, hetero zoo, hscore, targets: 7 | inconclusive: +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | inconclusive: +0.2010 [-0.0280, +0.4775]; +0.0923 to +0.2555 | no |",
    "| mean gap, hetero zoo, hscore, targets: 6, without BloodMNIST | inconclusive: +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537 | inconclusive: +0.0923 [-0.0548, +0.3190]; -0.0154 to +0.1360 | no |",
    "| mean gap, hetero zoo, logme, targets: 7 | above zero: +0.2666 [+0.0067, +0.5644]; +0.1513 to +0.3250 | inconclusive: +0.2281 [-0.0030, +0.4909]; +0.1298 to +0.2801 | yes |",
    "| mean gap, hetero zoo, logme, targets: 6, without BloodMNIST | inconclusive: +0.1513 [-0.0229, +0.4089]; +0.0285 to +0.1984 | inconclusive: +0.1298 [-0.0303, +0.3614]; +0.0182 to +0.1725 | no |",
    "| 5b, standard zoo, all targets, hscore | 0.05 or more: gap -0.1145, mean fake gap +0.1018, p 1.0000 | 0.05 or more: gap -0.1423, mean fake gap +0.0483, p 1.0000 | no |",
    "| 5b, standard zoo, all targets, logme | 0.05 or more: gap -0.1303, mean fake gap +0.0357, p 0.9970 | 0.05 or more: gap -0.1552, mean fake gap +0.0267, p 1.0000 | no |",
    "| 5b, heterogeneous zoo, all targets, hscore | 0.05 or more: gap +0.2451, mean fake gap +0.2108, p 0.2769 | 0.05 or more: gap +0.2010, mean fake gap +0.1719, p 0.2914 | no |",
    "| 5b, heterogeneous zoo, all targets, logme | 0.05 or more: gap +0.2666, mean fake gap +0.2128, p 0.1889 | 0.05 or more: gap +0.2281, mean fake gap +0.1710, p 0.1519 | no |",
]
TASK_35 = (
    "Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 6, optional): two more seeds"
    " for vision at the best learning rate of each case, 23 models x 7 targets x 2 seeds = 322 runs, because "
    "three seeds give only a rough estimate of the noise. Her decision on the vision claim uses three seeds "
    "(14.29); afterwards the paper reports the five-seed results, even if they change the picture. Design: "
    "docs/paperB_vision_five_seeds_design.md (commit 121e321, 2026-12-29), committed before the training code"
    " (ec4c356), the analysis and the job runner (e765f0c) and any run. Evidence class: pre-specified "
    "follow-up after the three-seed results of 14.29 to 14.31 had been read. Three of the five seeds are the "
    "ones already read, so this is not an independent test. The design asks this section to say whether the "
    "two results differ, but not what counts as a difference. Amendment 1 "
    "(docs/paperB_vision_five_seeds_amendment1.md, commit 79d8e95) fixes that: 14 main statements, each with "
    "a fixed set of values. It was committed after the runs had started, when 7 of the 322 had finished (its text gives an earlier check with 0), and before the report that first reads the accuracies; none had been looked at.")
RUNS_35 = (
    "Runs: seeds 3 and 4 with the recipe, data, splits, training code and rates of 14.29, one job per target "
    "and model: 161 jobs, all on 2026-12-30 and 2026-12-31. One job, resnet152 on DTD (13151286), was killed by signal 9 after 36 seconds on node d1019, before any training output; its log gives no cause. It was sent again once, as the design allows, and finished (13151381). The other 160 finished on their first try. All 322 runs are complete, each with 10 epochs and no non-finite loss; 318 ran on a V100 and 4 (resnet50 and mnasnet1_0 on BloodMNIST) on an A100. No accuracy was looked at before all 322 runs were complete. Cluster "
    "jobs: 13142743 (the test of 5b on simulated data with 5 seeds, first), 13142879 (case table), 13142903 to 13151381 (training) and 13151598 (report). "
    "The report first reproduces the recorded three-seed gold, tables and report lines and stops if one "
    "differs; none did.")
NOTE_35 = (
    "How to read the reports: rows marked 3 repeat 14.29 to 14.31, rows marked 5 are new. Definitions: the "
    "five-seed gold is five_seed_cases(), the check of the new runs new_runs() and the reproduction of the "
    "record reproduce() of analysis/paperB_vision_five_seeds.py (lines {vf.five_seed_cases}, {vf.new_runs} "
    "and {vf.reproduce}); reliability is reliability(), the fake accuracies are fake_means(), and the fake gaps and the p-value are in noise_test() of analysis/paperB_seed_noise.py (lines {sn.reliability}, {sn.fake_means} and {sn.noise_test}). Recomputed with separate code from the saved predictions, the recorded three-seed gold and the frozen tables, all equal, p-values and intervals within resampling error: the five-seed gold, outcome 1, the gaps of outcome 3, outcome 4, R and its limits in 5a, 5b, the means of 4a, and in 4b the gaps of the two fixed rankings and the four paired differences. Seeds of convnextv2_base.fcmae (42, 1, 2, then 3, 4): CIFAR-100 11.06, 6.23, 77.65, 76.59, 77.59; Aircraft 35.70, 2.28, 40.89, 37.11, 40.02; DermaMNIST-C 79.38, 80.28, 86.39, 92.99, 81.83; EuroSAT 97.30, 92.83, 97.65, 97.22, 97.30; DTD 63.14, 59.41, 63.62, 59.95, 64.73. Details named in amendment 1, not part of the count: 13 of 105 differ (gap signs of H-score and LogME; gaps that are not defined are left out), and no sign change of 4a does. They are the sign of the gap on standard Pets (H-score, +0.0091 to -0.0091), standard BloodMNIST (LogME, -0.0091 to +0.0000) and heterogeneous DermaMNIST-C (LogME, +0.0305 to -0.0280, and +0.0399 to -0.0364 without convnextv2_base.fcmae); heterogeneous BloodMNIST, now reliable with and without that model, and DermaMNIST-C, now reliable without it; the best model on standard Pets (inception_v3 to resnet152) and heterogeneous Pets (convnext_base.fb_in1k to vit_base_patch14_dinov2.lvd142m); the cases below the frozen reference on standard Pets (5 to 6 of 11) and heterogeneous CIFAR-100 (1 to 0 of 12); and in 4b the order of Singh et al. minus H-score and minus LogME, both from inconclusive to above zero. Outside this count the sign also changes for the TransRate gap on heterogeneous DermaMNIST-C (+0.0589 to -0.0769) and for two gaps of the fixed rankings in 4b, ImageNet-1K top-1 on Pets (+0.0091 to -0.0364) and Singh et al. on BloodMNIST (+0.0091 to -0.1091). Limits: three of the five seeds were already read, and no correction for this"
    " second look is applied; the rates were chosen on seeds 42, 1 and 2; more seeds do not remove the "
    "uncertainty from having 7 targets or fewer, so the intervals over targets can stay wide; the test "
    "assumes equal noise for all models of a target; LP-FT (14.34), the resampled test images (14.32), "
    "balanced accuracy on DermaMNIST-C (14.29) and the analyses of 14.33 stay on three seeds. How the result "
    "enters Paper B is Prof. Hazra's decision.")
READ_35 = (
    "_Read: 1 of the 14 main statements differs between three and five seeds, and her rule for vision, "
    "which is decided on three seeds, is met in neither part with five seeds either. The one that differs "
    "is the mean LogME gap over all 7 targets of the heterogeneous zoo: above zero with three seeds "
    "(+0.2666 [+0.0067, +0.5644]), inconclusive with five (+0.2281 [-0.0030, +0.4909]). Both lower limits "
    "are close to zero, so this is a small move across the limit; it is not evidence for an effect of the "
    "added seeds, and the difference was not tested. By the design the five-seed result is the one for "
    "the paper. In it no heterogeneous mean gap is shown to be above zero. The other statements keep "
    "their value, which does not show that the three-seed result was precise, because three of the five "
    "seeds are the same. Her rule on five seeds, not the decision. (a) The H-score gap is positive on 1 "
    "of the 3 new targets (Aircraft +0.0070, DermaMNIST-C -0.1259, DTD -0.0350), and the rule asks for 2. "
    "On single seeds it is positive on 4 of 5 for Aircraft and for DermaMNIST-C and on 0 of 5 for DTD. "
    "(b) Without BloodMNIST the mean gap is +0.0923 [-0.0548, +0.3190], inconclusive. Mean gaps. Each of "
    "the 8 mean gaps of outcome 4 is lower with five seeds than with three. In the heterogeneous zoo the "
    "H-score gap over 7 targets is +0.2010 [-0.0280, +0.4775], inconclusive. It still comes from "
    "BloodMNIST (+0.8531) and EuroSAT (+0.6309); on the other five targets it lies between -0.1259 and "
    "+0.0490. In the standard zoo the LogME gap over 6 targets is -0.1552 [-0.2667, -0.0394], below zero, "
    "and the H-score gap -0.1423 [-0.2702, +0.0014], inconclusive; without BloodMNIST both are below "
    "zero. Seed noise (5b). The test passed its check on simulated data with 5 seeds. None of the four "
    "main vision tests has p below 0.05. In the heterogeneous zoo the H-score gap is +0.2010 where seed "
    "noise alone gives +0.1719 on average, p 0.2914, and the LogME gap +0.2281 against +0.1710, p 0.1519. "
    "So these gaps could be seed noise, which is not evidence that there is no gap: in the simulated "
    "cases with 12 models and 5 seeds the test finds a gap at correlation 0.8 in 24.2% of repeats at R "
    "0.6 and in 79.2% at R 0.9. With all 12 models but without BloodMNIST p is 0.8681 (H-score) and "
    "0.6692 (LogME). In the standard zoo the gaps are negative and p is 1.0000 for both; the test only "
    "asks whether a gap is larger than seed noise gives. The heterogeneous result of 5b is still "
    "sensitive to one model. Without convnextv2_base.fcmae the gaps are +0.2513 (H-score) and +0.2892 "
    "(LogME) against +0.0633 and +0.0555 from seed noise, p 0.0005 for both. This row was planned, but "
    "the model had been singled out in 14.14 after its result was seen, and the row does not replace the "
    "main result. Its H-score gap comes from BloodMNIST (+1.0545) and EuroSAT (+0.8229); the other five "
    "targets lie between -0.1636 and +0.0636. The row with reliable targets only is now the same as the "
    "main row, because heterogeneous BloodMNIST is reliable with five seeds (R 0.6535, lower limit "
    "0.2026); 5c goes from 6 to 7 heterogeneous targets for the same reason, so its values for three and "
    "five seeds are not like for like. 13 of the 14 rankings are reliable; standard BloodMNIST is not (R "
    "0.4928, lower limit -0.2112). New against old seeds. The median change per target lies between -0.12 "
    "and +0.07 test points. The mean change is +1.91 on CIFAR-100 and +0.40 on Aircraft, in both cases "
    "because of convnextv2_base.fcmae, whose seeds are in the note above. Fixed rankings of the standard "
    "zoo (4b, details). In rank correlation with the fine-tuned gold the order of Singh et al. is ahead "
    "of H-score by +0.1000 [+0.0167, +0.1909] and of LogME by +0.1826 [+0.0273, +0.3659], both "
    "inconclusive with three seeds. The ImageNet-1K top-1 ranking stays ahead of LogME (+0.1417 [+0.0697, "
    "+0.2136]) and inconclusive against H-score (+0.0591 [-0.0454, +0.1727]). These are 4 comparisons "
    "without a correction for their number. In regret the fixed rankings are not shown to be ahead: 0.35 "
    "points over 7 targets and 0.26 over the 6 on which the scores are defined, against 0.50 for H-score "
    "and 0.15 for LogME there. In picks each fixed ranking finds the best model on 3 of these 6 targets, "
    "H-score on 2 and LogME on 1. No paired test of regret or picks was made. The gaps of the two fixed "
    "rankings, inconclusive with three seeds, are now below zero (-0.2291 [-0.3829, -0.0559] and -0.1199 "
    "[-0.1868, -0.0506])._")
SECTIONS = [
    {"sec": "14.35", "head": "### 14.35 Vision with five seeds (additional experiment 6)",
     "own": [TASK_35, RUNS_35], "note": NOTE_35, "read": READ_35, "reports": [REP, SIM],
     "how": "Reports, headings lowered two levels, with 'Five seeds:' put before the main headings of the first, whose "
            "title is replaced by this heading; otherwise verbatim:",
     "files": list(CODE),
     "quotes": [
         ("14.29", "- (a) gap positive on at least 2 of the 3 new targets: not met. Finished 3 of 3, positive on 1: "
                   "dermamnist_c -0.0885 (3 of 3 seeds), aircraft +0.0070 (2 of 3 seeds), dtd -0.0350 (0 of 3 seeds)."),
         ("14.29", "- (b) interval of the mean gap without BloodMNIST above zero: not met. 6 targets, +0.1134 [-0.0384, "
                   "+0.3622]; -0.0065 to +0.1537."),
         ("14.29", "| standard | hscore | 6 | -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | inconclusive |"),
         ("14.29", "| standard | logme | 6 | -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | below zero |"),
         ("14.29", "| hetero | hscore | 7 | +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | inconclusive |"),
         ("14.29", "| hetero | logme | 7 | +0.2666 [+0.0067, +0.5644]; +0.1513 to +0.3250 | above zero |"),
         ("14.30", "| standard zoo | all targets | hscore | 6 | -0.1145 | +0.1018 | +0.2027 | 1.0000 |"),
         ("14.30", "| standard zoo | all targets | logme | 6 | -0.1303 | +0.0357 | +0.1421 | 0.9970 |"),
         ("14.30", "| heterogeneous zoo | all targets | hscore | 7 | +0.2451 | +0.2108 | +0.3117 | 0.2769 |"),
         ("14.30", "| heterogeneous zoo | all targets | logme | 7 | +0.2666 | +0.2128 | +0.3127 | 0.1889 |")],
     "e3": [("outcomes 1 to 6 with five seeds",
             "pre-specified (design before the code and the runs; after the three-seed results were read; three of the "
             "five seeds already read)", "yes", "Evidence class: pre-specified follow-up after the"),
            ("what counts as a difference between three and five seeds",
             "pre-specified (amendment 1, after the runs had started and before the report; 7 of 322 runs finished, no accuracy looked at)",
             "yes", "fixes that: 14 main statements,")]},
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
    title, *rest = text.rstrip("\n").split("\n")
    if p == REP:
        return [re.sub(r"^#### ", "#### Five seeds: ", f"##{ln}") if ln.startswith("## ") else
                f"##{ln}" if ln.startswith("### ") else ln for ln in rest[1:]]
    return [f"##{ln}" if ln.startswith("## ") else ln for ln in [f"###{title}", *rest]]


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
    if extra := sorted(numbers("\n".join(STATEMENTS)) - known):
        sys.exit(f"ABORT: numbers in the statement table not in the reports: {extra}; nothing written")
    out += ["", *wrap("Main statements with three and with five seeds: 1 of the 14 differs (the number is the one the statement rests on; part (b) of her rule and the heterogeneous H-score gap without BloodMNIST are the same number):")]
    out += ["", "| statement | 3 seeds | 5 seeds | differs |", "|---|---|---|---|", *STATEMENTS]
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
        print("skip (already applied): 14.35")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.34; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.34; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + "\n".join(build(src, s, text) for s in SECTIONS)
    if "PENDING" in new or "@@" in new:
        sys.exit("ABORT: the new text has an open placeholder; nothing written")
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.35")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
