from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "5cdb3a9961382510e7fd71f7520a891d"
LAST = ("### 14.28 Seed noise. Is the gap larger than seed noise alone would give? Knowledge tracing "
        "and NLP")
ANCHOR = "\n\n## 15. Corrections"
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
REFERENCES = re.compile(r"\b1[245]\.\d\d?\b|\bCIFAR-100\b")
ADD, NOISE = Path("benchmark_final/paperB_additional"), Path("benchmark_final/paperB_seed_noise")
VIS, SEED = ADD / "vision_extension.md", NOISE / "vision.md"
AB, KT, PARC = ADD / "4ab_vision.md", ADD / "4c_kt_readout.md", ADD / "4d_parc.md"
MODULES = {"ve": "analysis/paperB_vision_extension.py", "ck": "analysis/paperB_vision_checks.py",
           "sn": "analysis/paperB_seed_noise.py", "fx": "scripts/c6x_finetune.py",
           "hc": "scripts/c6x_hscore_ceiling.py", "ph": "analysis/paperB_c6_posthoc.py",
           "ci": "analysis/intervals.py"}
CODE = {
    "docs/paperB_vision_extension_design.md": "bec1021f6dab82bc4758ef137861b6a3",
    "docs/paperB_vision_extension_amendment1.md": "41d69a735d3b86f02c1aa14f9e315c2b",
    "docs/paperB_vision_extension_amendment2.md": "4e53398e420c6a846115c07cad39c7d5",
    "docs/paperB_seed_noise_and_checks_design.md": "9315bc2d3355d072827d152c3278a0af",
    "scripts/c6x_setup_data.py": "83ec06b755d9b49a86b4c8b6fb999ab0",
    "scripts/c6x_cases.py": "4644c03f9ce14225544b25ee5c70be0a",
    "scripts/c6x_finetune.py": "7e7957c7f1d72d13a67fb0884c47fa5e",
    "scripts/c6x_frozen.py": "cd2f53dbcf3d39ba525a2aa34318a799",
    "scripts/c6x_hscore_ceiling.py": "b94bfded505fd996af69241b9cc043a0",
    "scripts/c6_finetune.py": "fb6e5c78eaef09be8754e08b8274d887",
    "slurm/generators/gen_c6x.sh": "eae7b192760b46f0edec15dfa0edc4b3",
    "tools/run_c6x.sh": "21d65769f45bb28ee8ae9edf9b567cd2",
    "analysis/paperB_c6x_gates.py": "1b00bce897d5d19c2fa4cb88e83fe34e",
    "analysis/paperB_vision_extension.py": "e6b141ebfc2bf217226416789b08c83d",
    "analysis/paperB_vision_checks.py": "8a3274b7cbc7dddfcea913d1f1af1fbd",
    "analysis/paperB_seed_noise.py": "a9f254f845608d488ff4c9b55748032f",
    "analysis/paperB_c6_posthoc.py": "d258ffae6ac0d66e91ee71e32465dc2e",
    "analysis/intervals.py": "967f98569941d0c66223244dd6698543",
    "tests/test_c6x_campaign.py": "aadc7a52c86909d199f46eb140236408",
    "tests/test_c6x_frozen.py": "277353cf01981cb129f097e3a34fe49a",
    "tests/test_c6x_hscore_ceiling.py": "d5581331caa3b5cc04d57a28724211bc",
    "tests/test_c6x_setup_data.py": "114417c8f8b9a1b69882d913afb338df",
    "tests/test_paperB_vision_extension.py": "6003cf5941d975ca45a900631faf1b18",
    "tests/test_paperB_vision_checks.py": "d98d27c7bf509f8e84a443af652fff69",
    "tests/test_paperB_seed_noise.py": "b55903bfe1a499fd457d44f501c4ac7e",
}
REPORTS = {VIS: "02c445712670fddbcfb95885a8b2f910", SEED: "d5a79f9dfb9605c328bc92772135b541",
           AB: "93029b5a3205947467b056258f63ae13", KT: "8b79c7ed2b56e6dc3541c6223cd92ef0",
           PARC: "50814d83719f0bf53a8517303411dc3b"}
TABLES = [
    (VIS, "vision_extension_gold.tsv", "07ecaa327e1340033894ead822caf5d1"),
    (SEED, "vision_reliability.tsv", "42f3cb1b1b09e8c48a46fbcfbf5d195b"),
    (SEED, "vision_tests.tsv", "1430ad456a85c5ea3bbb2ead8ee85314"),
    (SEED, "vision_corrected.tsv", "e3aa703dc2cb5df8d6bd0965449d0317"),
    (AB, "4ab_vision_left_out.tsv", "d31d0ef0792f0f35639f9fcc8f5314e3"),
    (AB, "4ab_vision_fixed.tsv", "4720bb4800a119e8a348e0c20f91a3e1"),
    (AB, "4ab_vision_fixed_means.tsv", "644a2a4c8919daa260966d3bf78572dd"),
    (KT, "4c_kt_readout_targets.tsv", "1bb2cc5fe094f4652f623c6231d086d9"),
    (KT, "4c_kt_readout_means.tsv", "26ab916b96217e17b6bc87880b458c35"),
    (PARC, "4d_parc_groups.tsv", "4d5cb8fc71e5b665fbaf460fee241232"),
    (PARC, "4d_parc_means.tsv", "22dadc72d5d3aa4a97b84ee4ceb630fe"),
]
CHECKS = [
    (VIS, "- (a) gap positive on at least 2 of the 3 new targets: not met. Finished 3 of 3, positive on 1: "
          "dermamnist_c -0.0885 (3 of 3 seeds), aircraft +0.0070 (2 of 3 seeds), dtd -0.0350 (0 of 3 seeds)."),
    (VIS, "- (b) interval of the mean gap without BloodMNIST above zero: not met. 6 targets, +0.1134 [-0.0384, "
          "+0.3622]; -0.0065 to +0.1537."),
    (VIS, "| hetero | hscore | 7 | +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | inconclusive |"),
    (VIS, "| hetero | logme | 7 | +0.2666 [+0.0067, +0.5644]; +0.1513 to +0.3250 | above zero |"),
    (VIS, "| hetero | logme | 6, without BloodMNIST | +0.1513 [-0.0229, +0.4089]; +0.0285 to +0.1984 | "
          "inconclusive |"),
    (VIS, "| standard | hscore | 6 | -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | inconclusive |"),
    (VIS, "| standard | logme | 6 | -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | below zero |"),
    (VIS, "| hetero | eurosat | 8 of 12 | 0 | 2 | +0.5938 | vit_base_patch16_224.augreg_in21k_ft_in1k | "
          "convnext_base.fb_in22k_ft_in1k |"),
    (VIS, "| hetero | dtd | 1e-05 x1, 3e-05 x5, 0.0001 x5, 0.0003 x1 | 290 | 0 of 12 | 5 of 12 |"),
    (VIS, "| standard | dermamnist_c | 92.01 | 93.29 | 1.28 | 0.39 | 0.35 | 0.91 |"),
    (SEED, "| standard zoo | all targets | hscore | 6 | -0.1145 | +0.1018 | +0.2027 | 1.0000 |"),
    (SEED, "| standard zoo | all targets | logme | 6 | -0.1303 | +0.0357 | +0.1421 | 0.9970 |"),
    (SEED, "| heterogeneous zoo | all targets | hscore | 7 | +0.2451 | +0.2108 | +0.3117 | 0.2769 |"),
    (SEED, "| heterogeneous zoo | all targets | logme | 7 | +0.2666 | +0.2128 | +0.3127 | 0.1889 |"),
    (SEED, "| heterogeneous zoo | without convnextv2_base.fcmae | hscore | 7 | +0.2785 | +0.0802 | +0.1533 | "
           "0.0005 |"),
    (SEED, "| heterogeneous zoo | reliable targets only | hscore | 6 | +0.1134 | +0.1949 | +0.3031 | 0.8931 |"),
    (AB, "| hetero | hscore | 6, without BloodMNIST | +0.1134 | one target | -0.0065 (eurosat) | +0.1537 "
         "(dermamnist_c) | eurosat |"),
    (AB, "| ImageNet-1K top-1 | logme | 6 | +0.1259 [+0.0371, +0.2154]; +0.0955 to +0.1565 | above zero |"),
    (AB, "| Singh et al. order | logme | 6 | +0.1562 [-0.0060, +0.3185]; +0.1020 to +0.2220 | inconclusive |"),
    (KT, "| junyi | hscore | +0.6786 | +0.1310 | -0.0714 | +0.1071 |"),
]
COUNTS = [
    (VIS, r"^\| (standard|hetero) \| \w+ \| \S+ \| [\d., e-]+ \| \S+.* \| (yes|no) \|$", 54),
    (VIS, r"^\| (standard|hetero) \| \w+ \| \S+ \| [\d., e-]+ \| (\S+)(?: \(recorded \S+\))? \| "
          r"(?!\2 \|)\S+ \| .* \| no \|$", 7),
    (SEED, r"^\| (standard|heterogeneous) zoo \| \w+ \| 1[12] \| 3 \| .* \| yes \|", 12),
    (SEED, r"^\| (standard|heterogeneous) zoo \| \w+ \| 1[12] \| 3 \| .* \| (yes|no) \|", 14),
    (AB, r"^\| .* \| one (target|model) \| .* \|$", 16),
    (AB, r"^\| .* \| one (target|model) \| .* \| none \|$", 15),
]
TASK_29 = (
    "Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiments 1 and 2): one more learning "
    "rate for every vision case whose best rate is at an edge of the grid of 14.14, and three harder targets, "
    "DermaMNIST-C, FGVC-Aircraft and DTD, for both zoos. Design: docs/paperB_vision_extension_design.md (commit "
    "5cfe1e3, 2026-12-27), committed before the first code of these experiments (e92ee12, the data setup) and "
    "before any run; it fixes the runs, the outcomes and her rule for vision (end of the report). Evidence class: "
    "pre-specified, with two amendments. Amendment 1 (deabe99, before any run of Experiments 1 and 2) corrects "
    "how exact ties in validation accuracy are found, as in 15.27, so 54 cases, not 52, are at an edge. Amendment "
    "2 (2a7ee9b, 2026-12-28, while Experiment 2 was training) treats an H-score at its largest possible value as "
    "not defined, which takes DTD out of the H-score means of the standard zoo; when it was written the estimator "
    "scores of the new targets had been read, but no fine-tuned accuracy of a new target and no gap that uses "
    "one. The decision to widen the grid and to add targets was made after 14.14 had been read.")
RUNS_29 = (
    "Runs: recipe, seeds (42, 1, 2) and training code (scripts/c6_finetune.py) of 14.14. Experiment 1: 54 cases "
    "with one added rate (162 runs), and a second one in the 7 cases where the added rate won (21 runs). "
    "Experiment 2: 828 runs at four rates and 81 runs at added rates (DermaMNIST-C 312, Aircraft 312, DTD 285 in "
    "all). Together 1,092 new runs, all finished, none with a non-finite loss. Checks before the campaigns: 8 "
    "reruns of recorded C6 runs differ from the record by -0.0626 test and +0.0107 validation points on average "
    "(limits 0.5 and 1.0), and the 16 pilot runs of each new target passed their gate, which prints no accuracy. "
    "Four jobs (12 runs) stopped and were sent again once, as the design allows: one on DermaMNIST-C (it reached "
    "its time limit on a node that then hung) and three of convnextv2_base.fcmae, two on Aircraft and one on DTD "
    "(out of memory on a smaller GPU); all four then finished. Data: official splits in full, training, "
    "validation and test: DermaMNIST-C 8,215, 573 and 1,227 images, with 77.26% of the test images in one class, "
    "Aircraft 3,334, 3,333 and 3,333, DTD 1,880 each. DTD has equal images in two official splits (training and "
    "validation 2, training and test 1, validation and test 6); they were kept. The analysis (cluster job "
    "13101253) recomputes every accuracy from the saved predictions and stops unless it reproduces the gold and "
    "the outcomes of 14.14; it did.")
NOTE_29 = (
    "Definitions in analysis/paperB_vision_extension.py: the gold is the rate with the most correct validation "
    "images over the 3 seeds, the smaller rate on a tie, scored by test accuracy at that rate (case(), line "
    "{ve.case}); the added rates follow next_rates() in scripts/c6x_finetune.py (line {fx.next_rates}); gap, "
    "top-1 and regret, with models tied at rank 1 sharing the last two, are in judge() (line {ve.judge}), and "
    "rho_ref is the Spearman correlation of the frozen reference with the gold; a case is below its reference if "
    "its mean gold has fewer correct test images (below(), line {ve.below}); balanced accuracy is balanced() "
    "(line {ve.balanced}); her rule is reading() (line {ve.reading}). Intervals are cluster_ci() of "
    "analysis/intervals.py (line {ci.cluster_ci}). The seed spread is the mean over models of the sample SD over "
    "the 3 seeds, the model spread the population SD of the mean golds (spread() of "
    "analysis/paperB_c6_posthoc.py, line {ph.spread}). H-scores within 1e-6 of the number of classes minus 1 are "
    "marked not defined by mark() in scripts/c6x_hscore_ceiling.py (line {hc.mark}). Limits: 3 seeds and at most "
    "7 targets, so intervals over targets are coarse (3 targets have only 10 distinct resamples); the rate is "
    "chosen on the same 3 seeds as the gold, on other images; the new targets were chosen to be hard, not drawn "
    "at random, and differ in more than one respect; 10 epochs on small training sets are few steps (290 on DTD), "
    "and 9 of the 69 new cases stay below their frozen reference; convnextv2_base.fcmae does not train with every "
    "seed (on Aircraft its seeds end at 35.70, 2.28 and 40.89 at the chosen rate; CIFAR-100 in 14.14), and such "
    "runs stay in the gold; one recipe per zoo. The follow-up runs for cases below their reference (Experiment "
    "3), the rerun of the analyses that depend on the gold, and the resampling of the test images (5e) are not "
    "part of this section. 14.14, 14.15, 14.18, 14.19 and 14.20 stay as recorded, on the three-rate gold. How the "
    "result enters Paper B is Prof. Hazra's decision.")
READ_29 = (
    "_Read: her rule for vision (H-score, heterogeneous zoo, mean gold) is not met; both of its parts fail. (a) "
    "asks for a positive gap on at least 2 of the 3 new targets; it is positive on 1 (Aircraft +0.0070, "
    "DermaMNIST-C -0.0885, DTD -0.0350). Two of these signs are not settled: Aircraft is positive on 2 of 3 "
    "single seeds, and DermaMNIST-C on 3 of 3 (+0.0270 to +0.0780) although its gap on the mean gold is negative; "
    "DTD is positive on 0 of 3. (b) asks for an interval above zero without BloodMNIST; over the 6 targets the "
    "mean gap is +0.1134 [-0.0384, +0.3622], inconclusive. Beside the rule: the gap is positive on 4 of 6 "
    "targets, the mean gap is positive on 3 of 3 single-seed golds, and with one more target left out it lies "
    "between -0.0065 and +0.1537. Experiment 1. None of the 54 cases is at an edge of the wider grid, and 7 of "
    "them change their best rate. In the heterogeneous zoo the mean gap over the four old targets goes from "
    "+0.3790 to +0.4580 [+0.0420, +0.8740] for H-score and from +0.3344 to +0.4397 [+0.0175, +0.8618] for LogME, "
    "both above zero; the changes, +0.0789 [-0.0070, +0.2263] and +0.1053 [-0.0105, +0.3105], are inconclusive. "
    "So the heterogeneous mean gap did not shrink when the grid was widened. All four H-score gaps are positive "
    "there, so that interval cannot reach zero, and without BloodMNIST the LogME gap is inconclusive (+0.2669 "
    "[-0.0350, +0.7656]). The largest change is on EuroSAT, where the H-score gap goes from +0.4110 to +0.7128 "
    "after two ConvNeXt models move to 0.0003. In the standard zoo the H-score gap stays inconclusive (-0.0547 "
    "[-0.2684, +0.1840]) and the LogME gap, inconclusive before, is below zero (-0.1353 [-0.2194, -0.0432]); both "
    "changes are inconclusive. The best model changes on standard EuroSAT and BloodMNIST and on heterogeneous "
    "EuroSAT. Experiment 2. On the three new heterogeneous targets the H-score gap lies between -0.0885 and "
    "+0.0070, on CIFAR-100 and Pets it is +0.0210 and +0.0629, and the two large gaps are on BloodMNIST (+1.0351) "
    "and EuroSAT (+0.7128). LogME has +0.1608 on Aircraft, +0.0305 on DermaMNIST-C and -0.0839 on DTD. Over all 7 "
    "heterogeneous targets the mean gap is +0.2451 [-0.0166, +0.5724] for H-score, inconclusive, and +0.2666 "
    "[+0.0067, +0.5644] for LogME, above zero; without BloodMNIST the LogME gap is +0.1513 [-0.0229, +0.4089], "
    "inconclusive. The other three estimators, for which no mean over targets was planned, have larger gaps on "
    "several new targets, mostly positive in the heterogeneous zoo (SFDA +0.3497 on Aircraft and +0.2238 on DTD, "
    "TransRate +0.3706 on Aircraft, GBC +0.1426 on DermaMNIST-C and +0.1049 on Aircraft) and mostly negative in "
    "the standard zoo (SFDA -0.5273 on Aircraft and -0.4593 on DTD, TransRate -0.3508 on DermaMNIST-C and -0.4598 "
    "on DTD, GBC -0.2289 on DTD). On heterogeneous Aircraft H-score picks the best model; the picks of LogME, GBC "
    "and TransRate lose 4.16, 7.61 and 13.32 points. In the standard zoo the mean gap over 6 targets is -0.1145 "
    "[-0.2751, +0.0742] for H-score, inconclusive, and -0.1303 [-0.2486, -0.0090] for LogME, below zero. Without "
    "BloodMNIST both are below zero (-0.1993 [-0.3010, -0.0928] and -0.1546 [-0.2891, -0.0090]), so there both "
    "scores agree more, on average, with the fine-tuned ranking than with the frozen one; over all 6 targets this "
    "is shown for LogME only. DTD is not in these means, because H-score is not defined for four and LogME for "
    "five of its 11 models; scored on training plus validation images its gaps are -0.4789 and -0.4426. With "
    "balanced accuracy on DermaMNIST-C (secondary) the H-score gap is +0.0182 in the standard and -0.0490 in the "
    "heterogeneous zoo, the LogME gap +0.3364 and +0.0350. Cautions. On DermaMNIST-C the standard models span "
    "1.28 test points and the seed spread is 0.91 of the model spread (0.11 to 0.38 in the other five new cells), "
    "so that ranking is noisy. 3 of 11 standard and 5 of 12 heterogeneous models on DTD, and 1 of 12 "
    "heterogeneous models on DermaMNIST-C, stay below their frozen reference. The gaps are tested against seed "
    "noise in 14.30: none of the four main vision tests passes there, and the BloodMNIST rankings, which carry "
    "the largest gap, are not reliable._")
TASK_30 = (
    "Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 5): the reliability of each "
    "fine-tuned ranking (5a), the test of the gap against seed noise alone (5b) and the corrected gap for an "
    "appendix (5c), here on the two vision zoos with the final gold of 14.29. Knowledge tracing, NLP and the "
    "check of the test on simulated data (5d) are in 14.28; with this section all 8 main tests are recorded. "
    "Design: docs/paperB_seed_noise_and_checks_design.md (commit 5cfe1e3, 2026-12-27). Evidence class: "
    "pre-specified: the design and the script (commit fd0b54a, 2026-12-27) were committed before any run of "
    "Experiments 1 and 2. The per-seed golds of the four old targets had been read before the design, "
    "convnextv2_base.fcmae had been singled out in 14.14 after its result was seen, with the heterogeneous gaps "
    "without it, and one rough R, about 0.83 for the heterogeneous zoo on CIFAR-100, was known. Amendment 2 of "
    "14.29, written after the estimator scores and before any fine-tuned accuracy of a new target had been read, "
    "takes DTD out of the standard-zoo H-score here too. The run (cluster job 13111662, 2026-12-29) followed the "
    "outcomes of 14.29 in the same job runner; the script had not changed.")
NOTE_30 = (
    "Definitions are those of 14.28, in analysis/paperB_seed_noise.py: R and its limits in reliability() (line "
    "{sn.reliability}), the fake draws in fake_means() (line {sn.fake_means}), p, the share of fake mean gaps at "
    "least as large as the real one, in noise_test() (line {sn.noise_test}), the corrected gap in corrected() "
    "(line {sn.corrected}), the inputs of a vision target in vision_target() (line {sn.vision_target}) and the "
    "version without one model in drop_model() (line {sn.drop_model}). The estimator scores have one value per "
    "target. Limits: the test assumes the same seed noise for every model of a target, which "
    "convnextv2_base.fcmae does not fit (its CIFAR-100 seeds are 11.06, 6.23 and 77.65, 14.14; its Aircraft seeds "
    "at the chosen rate are 35.70, 2.28 and 40.89); in 5d one model at 10 times the seed SD on 1 or 2 of 7 "
    "targets lowered the share of p below 0.05 at correlation 0.5 only from 99.8% to 97.8% and 94.4% (14.28); 3 "
    "seeds give a rough MSE; the noise of the rate choice and of the test images is not in the test. The design "
    "names a version without that model and one without BloodMNIST, not one without both. Two versions outside "
    "the design were computed after these results were read, one without that model and BloodMNIST and one also "
    "without EuroSAT. Their p-values fall on different sides of 0.05, for both estimators; they are post hoc and "
    "are not reported as results.")
READ_30 = (
    "_Read: on vision none of the four main tests passes. In the heterogeneous zoo the mean gap could be seed "
    "noise, which is not evidence that there is no gap. In the standard zoo the gap is negative; the test only "
    "asks whether a gap is larger than seed noise gives, and almost every fake gap is larger than the real one, "
    "so a p near 1 does not say that noise explains it. Main tests (5b). Heterogeneous zoo, 7 targets: the "
    "H-score gap is +0.2451 and seed noise alone gives +0.2108 on average (95th percentile +0.3117), p 0.2769; "
    "the LogME gap is +0.2666 against +0.2128 (+0.3127), p 0.1889. Standard zoo, 6 targets (DTD not defined): the "
    "gaps are -0.1145 and -0.1303, the average fake gaps +0.1018 and +0.0357, and p is 1.0000 and 0.9970. So of "
    "the 8 main tests only the four on knowledge tracing and NLP pass (14.28; Holm-adjusted p 0.0040 each). The "
    "heterogeneous result is sensitive to one model. Without convnextv2_base.fcmae the average fake gap falls to "
    "+0.0802 (H-score) and +0.0794 (LogME), the real gaps are +0.2785 and +0.3117, and p is 0.0005 for both. This "
    "row was planned, because the test assumes equal noise for every model, but the model had been singled out in "
    "14.14 after its result was seen, and by the design the row does not replace the main result. 2 of its 7 "
    "rankings are not reliable, BloodMNIST (R 0.5576, lower limit -0.2271) and DermaMNIST-C (0.6206, -0.0524), "
    "and its H-score gap comes from BloodMNIST (+1.0822) and EuroSAT (+0.9278): the other five targets lie "
    "between -0.1148 and +0.0818. The other planned rows do not pass: with reliable targets only, which here is "
    "the same as without BloodMNIST, p is 0.8931 (H-score) and 0.7491 (LogME) in the heterogeneous zoo and 1.0000 "
    "for both in the standard zoo, and it is 1.0000 for both with DTD added on its secondary scores. Reliability "
    "(5a). 12 of 14 rankings are reliable. The two that are not are BloodMNIST in both zoos (R -0.1891 and "
    "0.5353, lower limits -2.2983 and -0.2299), as Prof. Hazra expected. She also expected about 0.9 or higher on "
    "the other three old targets: the standard zoo gives 0.9934, 0.9836 and 0.8955 and heterogeneous Pets 0.9863, "
    "but heterogeneous CIFAR-100 gives 0.8314 and EuroSAT 0.6512. The new targets lie between 0.6544 and 0.9930. "
    "Power. In the simulated cases with 12 models and 3 seeds (5d), the test finds a gap at correlation 0.8 in "
    "26.6% of repeats at R 0.6 and in 80.2% at R 0.9, so it can miss a moderate one. Corrected gap (5c, for an "
    "appendix, no test). On reliable targets the heterogeneous gap moves from +0.1134 to +0.0869 (H-score) and "
    "from +0.1513 to +0.1313 (LogME), and the standard one from -0.1993 to -0.2391 and from -0.1546 to -0.1872._")
TASK_31 = (
    "Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 4): four checks on existing "
    "results. 4a: does the mean vision gap keep its sign when one target or one model is left out. 4b: how do two "
    "fixed rankings of the standard zoo, which do not look at the target, compare with the estimators. 4c: does "
    "the knowledge-tracing gap hold with the next-skill readout as the frozen reference. 4d: PARC with "
    "standardized components (15.18) in a table with its gap. Design: docs/paperB_seed_noise_and_checks_design.md "
    "(commit 5cfe1e3, 2026-12-27), committed before the script (commit 7d6ef9f, 2026-12-27). Evidence classes, "
    "fixed in the design: 4a and 4b are descriptive, on the final vision gold of 14.29; 4c and 4d are "
    "retrospective: the values behind 4c (12.10) and their means had been read before, and so had the "
    "correlations behind 4d in 15.18 (with the fine-tuned gold, and on NLP also with the frozen gold, which fixes "
    "the NLP gap). Cluster jobs: 13111663 (4a and 4b), 13040181 (4c), 13040182 (4d). Each step first reproduces "
    "recorded numbers (14.14, 14.2 and 15.18) and stops if one differs; none did.")
NOTE_31 = (
    "Definitions in analysis/paperB_vision_checks.py: 4a is leave_one_out() (line {ck.leave_one_out}) and "
    "part_4a() (line {ck.part_4a}); 4b is part_4b() (line {ck.part_4b}), with the ImageNet accuracies read from "
    "torchvision 0.20.1 by imagenet() (line {ck.imagenet}; imagenet_top1.tsv 9e8c13fd40f9de8b06ee62b9cf0fa309) "
    "and the order of Singh et al. as written in the design; 4c is kt_readout() (line {ck.kt_readout}); 4d is "
    "parc() (line {ck.parc}). Limits: 4a gives point estimates without intervals; in 4b the fixed rankings are "
    "averaged over 7 targets and the estimators over 6, so only the paired differences, on the same 6 targets, "
    "compare them; both fixed rankings put resnet152 first, so they have the same picks and regrets; 4b covers "
    "the standard zoo only; DTD is out of the standard-zoo H-score by amendment 2 (14.29). In 4c the lower limit "
    "of the H-score gap at 1e-4 was checked, after the run, over all equally likely resamples of the 7 per-target "
    "gaps in the report: it is zero, so another resampling seed can put it at zero. PARC with standardized "
    "components on vision belongs to the rerun of 14.19, not to this section. The recorded PARC scores of 12.21 "
    "stay as recorded.")
READ_31 = (
    "_Read: the mean vision gap, negative in the standard zoo and positive in the heterogeneous one, keeps its "
    "sign in 15 of 16 leave-one-out rows; neither estimator is shown to beat a fixed ranking on the standard zoo "
    "in rank correlation with the fine-tuned gold; and the knowledge-tracing gap stays positive with the "
    "next-skill readout, for H-score at the main penalty only marginally. 4a. These are point estimates: over all "
    "targets the H-score mean gap is inconclusive in both zoos (14.29). The one row that can change sign is the "
    "heterogeneous H-score gap without BloodMNIST: +0.1134 becomes -0.0065 when EuroSAT is left out as well, and "
    "the LogME gap falls from +0.1513 to +0.0285. Over all 7 targets the heterogeneous mean gap stays positive "
    "whichever target or model is left out (H-score +0.1134 to +0.3006 by target and +0.1964 to +0.2991 by model, "
    "LogME +0.1513 to +0.3250 and +0.2062 to +0.3117). The standard-zoo mean gap stays negative in each case, "
    "closest to zero without inception_v3 (-0.0381, H-score). 4b. The ImageNet-1K top-1 ranking has a mean rank "
    "correlation of +0.6442 [+0.4299, +0.7987] with the fine-tuned gold over 7 targets and the order of Singh et "
    "al. +0.6702 [+0.5744, +0.7746]; H-score has +0.5838 and LogME +0.5041 over the 6 targets on which they are "
    "defined. On the same 6 targets the ImageNet ranking is ahead of LogME by +0.1259 [+0.0371, +0.2154], above "
    "zero. The other three differences have the same sign but are inconclusive: ImageNet against H-score +0.0462 "
    "[-0.0577, +0.1621], Singh et al. against H-score +0.0765 [-0.0250, +0.1871] and against LogME +0.1562 "
    "[-0.0060, +0.3185]. In picks the fixed rankings are not ahead: on these 6 targets H-score picks the best "
    "model on 3, LogME and each fixed ranking on 2; the mean regret is 0.57 points for H-score and 0.24 for "
    "LogME, and 0.37 for the fixed rankings over their 7 targets. The fixed rankings' own gaps are inconclusive "
    "(-0.1945 [-0.3756, +0.0154] and -0.0723 [-0.1633, +0.0182]). 4c. With the next-skill readout the mean gap is "
    "+0.1939 [+0.0017, +0.4184] for H-score and +0.2874 [+0.0714, +0.5085] for LogME at L2 1e-4, and +0.2330 "
    "[+0.0833, +0.4286] and +0.2568 [+0.0731, +0.4575] at 1e-2, against +0.2806 for both with the main readout. "
    "The four recorded intervals are above zero, the first only just: its lower limit is zero to within "
    "resampling error, and at that penalty the H-score gap is negative on junyi (-0.0714) and bridge2006 "
    "(-0.1667). 4d. PARC with standardized components has a mean gap above zero on knowledge tracing, +0.2568 "
    "[+0.1446, +0.3656], and on NLP, +0.4131 [+0.2095, +0.6095]. On knowledge tracing it does not track frozen "
    "performance well either (+0.1173 [-0.1310, +0.3418], inconclusive), and its correlation with the fine-tuned "
    "gold is negative (-0.1395 [-0.2942, -0.0187]), so there the gap is not that of a good measure of frozen "
    "performance. On NLP the correlation is +0.5405 [+0.3226, +0.7607] with frozen performance and +0.1274 "
    "[-0.1595, +0.4869], inconclusive, with the fine-tuned gold._")
SECTIONS = [
    {"sec": "14.29",
     "head": "### 14.29 Wider learning rates and three harder vision targets (additional experiments 1 and 2)",
     "own": [TASK_29, RUNS_29], "note": NOTE_29, "read": READ_29, "reports": [VIS],
     "files": ["docs/paperB_vision_extension_design.md", "docs/paperB_vision_extension_amendment1.md",
               "docs/paperB_vision_extension_amendment2.md", "scripts/c6x_setup_data.py", "scripts/c6x_cases.py",
               "scripts/c6x_finetune.py", "scripts/c6x_frozen.py", "scripts/c6x_hscore_ceiling.py",
               "scripts/c6_finetune.py", "slurm/generators/gen_c6x.sh", "tools/run_c6x.sh",
               "analysis/paperB_c6x_gates.py", "analysis/paperB_vision_extension.py",
               "analysis/paperB_c6_posthoc.py", "analysis/intervals.py", "tests/test_c6x_campaign.py",
               "tests/test_c6x_frozen.py", "tests/test_c6x_hscore_ceiling.py", "tests/test_c6x_setup_data.py",
               "tests/test_paperB_vision_extension.py"],
     "more": ", rerun_gate.md 6f9f774bb0f9aa89190949616f189784, c6x_splits.tsv 2ac593dacfbf82b1e2f1c61d06d05a79",
     "quotes": [
         ("14.14", "each cell (standard Pets 9 of 11), and the design does not extend the grid; zoo type is not a "
                   "single"),
         ("14.20", "LogME, both inconclusive. On the heterogeneous zoo it is +0.3992 [+0.0490, +0.8317] and "
                   "+0.3782"),
         ("15.27", "mean gaps are smaller, +0.3790 for H-score (was +0.3992) and +0.3344 for LogME (was +0.3782). "
                   "On")],
     "e3": [("Experiments 1 and 2, outcomes and her reading rule",
             "pre-specified (old golds already read; amendment 2 after the estimator scores of the new targets, "
             "before any fine-tuned accuracy of a new target was read)", "yes",
             "Evidence class: pre-specified, with two amendments."),
            ("DermaMNIST-C and Aircraft side by side", "descriptive (named in the design)", "no",
             "Descriptive: the two targets differ in more than domain shift, so this supports no statement")]},
    {"sec": "14.30", "head": "### 14.30 Seed noise. Is the gap larger than seed noise alone would give? Vision",
     "own": [TASK_30], "note": NOTE_30, "read": READ_30, "reports": [SEED],
     "files": ["docs/paperB_seed_noise_and_checks_design.md", "analysis/paperB_seed_noise.py",
               "tests/test_paperB_seed_noise.py"], "more": "",
     "quotes": [("14.28", "would give, for both estimators (four main tests; the four on vision are not run yet). "
                          "The")],
     "e3": [("5a to 5c on the two vision zoos",
             "pre-specified (design and script before any run of Experiments 1 and 2; old golds already read; "
             "amendment 2 of 14.29 applies)", "yes",
             "were committed before any run of Experiments 1 and 2. The per-seed golds of the four old targets")]},
    {"sec": "14.31",
     "head": "### 14.31 Checks: one target or model left out, fixed rankings, next-skill readout, corrected PARC",
     "own": [TASK_31], "note": NOTE_31, "read": READ_31, "reports": [AB, KT, PARC],
     "files": ["docs/paperB_seed_noise_and_checks_design.md", "analysis/paperB_vision_checks.py",
               "tests/test_paperB_vision_checks.py"], "more": "",
     "quotes": [("12.10", "an L2 penalty of 1e-4; the report also holds a 1e-2 penalty and a next-skill-bias "
                          "readout. The")],
     "e3": [("4a and 4b, one target or model left out, fixed rankings",
             "descriptive (procedure fixed in docs/ before the script and before the new runs)", "no",
             "descriptive, on the final vision gold of 14.29;"),
            ("4c and 4d, next-skill readout and corrected PARC",
             "retrospective (procedure fixed in docs/ before the script, on recorded results)", "no",
             "4c and 4d are retrospective:")]},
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


def body(text: str) -> list[str]:
    first, *rest = text.rstrip("\n").split("\n")
    return ["#### " + first.removeprefix("# "), *("###" + ln if ln.startswith("##") else ln for ln in rest)]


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
    plural = "" if len(s["reports"]) == 1 else "s"
    out = ["", s["head"]]
    for part in s["own"]:
        out += ["", *wrap(part)]
    out += ["", *wrap("Files (md5): " + ", ".join(files) + s["more"]
                      + f". The data files are listed in the report{plural}.")]
    out += ["", "Recorded lines this concerns, quoted (section in brackets):", ""]
    out += [f'- ({sec}) "{q}"' for sec, q in s["quotes"]]
    out += ["", f"Report{plural}, verbatim, headings lowered three levels:"]
    for p in s["reports"]:
        out += ["", *body(text[p])]
    out += ["", *wrap(note(s["note"]))]
    read = wrap(s["read"])
    return "\n".join([*out, "", *e3_rows(src, s, out + read), "", *read])


def main() -> None:
    for p, m in CODE.items():
        pinned(Path(p), m)
    text = {p: pinned(p, m) for p, m in REPORTS.items()}
    for p, name, m in TABLES:
        pinned(p.parent / name, m)
        if f"{name} {m}" not in text[p]:
            sys.exit(f"ABORT: {p} names another {name}; nothing written")
    for p, line in CHECKS:
        if text[p].split("\n").count(line) != 1:
            sys.exit(f"ABORT: check line not once in {p}: {line!r}; nothing written")
    for p, pattern, n in COUNTS:
        if (got := len(re.findall(pattern, text[p], re.M))) != n:
            sys.exit(f"ABORT: {got} lines of {p} match {pattern!r}, expected {n}; nothing written")
    src = TARGET.read_text(encoding="utf-8")
    if all(s["head"] in src for s in SECTIONS):
        print("skip (already applied): 14.29, 14.30, 14.31")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if heads[-1] != LAST or src.count(LAST) != 1:
        sys.exit("ABORT: the last 14.x section is not 14.28; nothing written")
    if src.count(ANCHOR) != 1 or src.index(ANCHOR) < src.index(LAST):
        sys.exit("ABORT: the section 15 anchor is not once after 14.28; nothing written")
    i = src.index(ANCHOR)
    new = "\n" + "\n".join(build(src, s, text) for s in SECTIONS)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src[:i] + new + src[i:], encoding="utf-8")
    print("ok: 14.29, 14.30, 14.31")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
