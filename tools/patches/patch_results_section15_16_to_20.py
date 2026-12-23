from __future__ import annotations

import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "527e8d889d216a2f8c19fe5f6c9c0572"
LAST = ("### 15.15 Paper E: leakage-safe evaluation check (dropout input length, labels, splits, "
        "causality)")
NUM = re.compile(r"[+-]?\d+(?:\.\d+)?")
MD5 = re.compile(r"\b[0-9a-f]{32}\b")
O4 = (Path("benchmark_final/hscore_regularized_stage1/hscore_regularized_correction_report.md"),
      "df6d0a42d31fb74568647d71c4a06213")
O4_CODE = [
    ("docs/hscore_regularized_correction_design.md", "529e6a70722efcee08c5332f8101f60e"),
    ("analysis/hscore_regularized_correction.py", "870daa8cb5252d05f33bfb2d711e75af"),
    ("tests/test_hscore_regularized_correction.py", "811a1ae8d02cdf2fa275cf0e3b33ea26"),
    ("src/estimators/hscore.py", "a52aeac0e6fe032547ce04535dd3492a"),
    ("src/estimators/hscore_regularized.py", "e2f7155ca658f51294ad02466f21bd0b"),
]
O4_TASK = (
    "Task: the 2026-12-17 code audit found that src/estimators/hscore.py with shrink=True (lines "
    "40 to 58) returns tr(Sigma_alpha^-1 Sigma_z), while the published regularized H-score "
    "(Ibrahim et al., arXiv 2110.06893, Eq. 2, as read in that audit) is H_alpha = (1 - alpha) "
    "times that value, with alpha the Ledoit-Wolf shrinkage of each candidate. Harry decided on "
    "2026-12-22 to compute how the recorded shrunk H-score results change under the published "
    "form where alpha is stored with the score (stages 0 and 1 of the design). Design: "
    "docs/hscore_regularized_correction_design.md (commit ea9614e, 2026-12-22), committed before "
    "the script (commit 480c85b). Evidence class: pre-specified; the read-outs are descriptive. "
    "Run: one CPU job, 12854099, 2026-12-23. The report is "
    "benchmark_final/hscore_regularized_stage1/hscore_regularized_correction_report.md; before "
    "any conversion the job reproduced the recorded outputs on the unconverted scores and stops "
    "otherwise. The recorded sections are not edited: their values are correct for the form the "
    "code defines. ")

SECTIONS = [
    {
        "num": "15.16",
        "head": "### 15.16 Paper E: ASSIST2017 dropout at K = 20 and 50 with window censoring",
        "report": (Path("benchmark_final/paperE_dropout_censored/paperE_dropout_censored.md"),
                   "3dca501147c2a370c23dd494f1b946e2"),
        "by": "analysis/paperE_dropout_censored.py",
        "code": [
            ("docs/paperE_dropout_censored_design.md", "ace9f9eff0480bec62d1597234373d30"),
            ("analysis/paperE_dropout_censored.py", "6d4ab2997ad7849600dbf3dcc21f2602"),
            ("tests/test_paperE_dropout_censored.py", "99acb8c17201311ab79bd63d1fa702b0"),
            ("slurm/generators/gen_paperE_dropout_censored.sh", "fc9a1bf95d6fdcdc5f0bafc2c04e435d"),
            ("analysis/intervals.py", "967f98569941d0c66223244dd6698543"),
            ("analysis/paperE_dropout_det.py", "ab37637a65812a0a25e8ac907dfa756c"),
            ("analysis/paperE_leakage_check.py", "be4b8a3c569d2670399bb4aa6043cc08"),
            ("scripts/downstream_edubert.py", "c0c5e229037a045ae1e056510f204923"),
            ("scripts/downstream_edubert_det.py", "a3590ea0f75a23b797d81b51b6ba4f37"),
        ],
        "task": (
            "Task: RESULTS.md 15.15 (L1) found the ASSIST2017 dropout cells at K = 20 and 50 "
            "not length-clean (some learners have fewer than K interactions, all with label 1). "
            "Harry decided on 2026-12-22 to rerun both cells with --window_censor, which drops "
            "learners with no more than K interactions, as the censored K = 100 and 200 runs of "
            "8.1 do. Design: docs/paperE_dropout_censored_design.md (commit ea9614e, "
            "2026-12-22), committed before the analysis script and the generator existed in the "
            "repository (commit ff509de, a child of ea9614e); the script was revised after an "
            "independent code audit (commit f78d68d, 2026-12-23), when the runs had finished "
            "and before the report was written; the design was not changed. Its tests use "
            "synthetic run logs and the recorded RESULTS.md. Evidence class: pre-specified "
            "(outcome 3 and the collapse count descriptive). Runs: 24 GPU runs written by "
            "slurm/generators/gen_paperE_dropout_censored.sh, 2026-12-23, 24 of 24 COMPLETED "
            "0:0 in sacct. The report was written in job 12854051, which first reproduces the "
            "15.13 uncensored means at K = 20 and 50 and the 15.15 L1 counts and stops "
            "otherwise."),
        "checks": [
            "| 20 | train | 1366 | 1362 | 3 | 3 | 1 | 1 |",
            "| 50 | test | 172 | 171 | 1 | 1 | 0 | 0 |",
            "| indomain - scratch | 20 | -0.0366 | [-0.0747, +0.0098] | spans zero (inconclusive) "
            "| 1 of 3 | -0.0390 [-0.0748, -0.0190] | -0.0390 [-0.0748, -0.0190] | not reproduced |",
            "| indomain - scratch | 50 | -0.0435 | [-0.0731, +0.0013] | spans zero (inconclusive) "
            "| 1 of 3 | -0.0372 [-0.0651, +0.0007] | -0.0373 [-0.0651, +0.0007] | holds |",
            "| ednet - scratch | 20 | -0.0277 | [-0.0536, -0.0091] | wholly below zero | 0 of 3 "
            "| -0.0209 [-0.0767, +0.0126] | none | new side |",
            "| ednet - scratch | 50 | -0.0146 | [-0.0318, -0.0005] | wholly below zero | 0 of 3 "
            "| -0.0146 [-0.0588, +0.0177] | none | new side |",
            "| junyi - scratch | 20 | -0.0166 | [-0.0243, -0.0057] | wholly below zero | 0 of 3 "
            "| -0.0276 [-0.0452, -0.0044] | none | holds |",
            "| junyi - scratch | 50 | -0.0198 | [-0.0400, +0.0085] | spans zero (inconclusive) "
            "| 1 of 3 | +0.0045 [+0.0005, +0.0072] | none | not reproduced |",
            "- 0 of 24 runs collapsed.",
        ],
        "quotes": [
            ("8", "ASSIST2017 in-domain pretraining is WORSE than scratch at every clean K, not "
             "merely unhelpful."),
            ("9", "ASSIST dropout pretraining doesn't help."),
            ("8.1", "in-domain pretraining is WORSE than scratch on ASSIST dropout at every clean "
             "K. In-domain intervals exclude zero at K=5/10/20 with 0/3 seeds positive"),
            ("8.1", "From-junyi is +0.0045 at K=50 on 3/3 seeds, which is inside the reproduction "
             "spread recorded above, so no direction is read from it."),
            ("15.13", "| 8.1 | indomain - scratch | 20 | -0.0390 | [-0.0748, -0.0190] | wholly "
             "below zero | 0 of 3 | -0.0390 [-0.0748, -0.0190] | holds |"),
        ],
        "note": (
            "Definitions. --window_censor keeps a learner only if the total number of "
            "interactions is above K (scripts/downstream_edubert.py lines 94 to 101), in train, "
            "val and test alike, so both arms of a contrast train and test on the same "
            "learners. Interval: analysis/intervals.py boot_ci over the 3 seeds. With 3 values "
            "the 2.5% and 97.5% points are the smallest and the largest seed gap in each of the "
            "6 contrasts, so \"wholly below zero\" means that all 3 seeds are negative and no "
            "more; the EdNet K = 50 interval ends at -0.0005, the gap of one seed. Six "
            "contrasts are read without a multiplicity correction. The fixed sentence under "
            "outcome 3, that censoring also changes the evaluated learners, is true of the test "
            "set at K = 50 only (1 learner); at K = 20 no val or test learner is removed. There "
            "4 of 1366 training learners are removed and single seeds move by -0.0537 to "
            "+0.0487, so the change per cell mixes the removed learners with a different "
            "training run and is not a measurement of the leak. Same-seed repeats of the K = 50 "
            "cells without deterministic settings differed by up to 0.0435 (8.1); the runs here "
            "are deterministic, but the size of each of the 6 mean differences is no larger "
            "than that spread. Section 8 repeats the K = 20 interval and \"every clean K\", and "
            "the section 9 line \"ASSIST dropout pretraining doesn't help\" rests on the same "
            "cells; for the length-clean grid the in-domain intervals wholly below zero are "
            "those at K = 5 and 10. Limits (design): 3 seeds per cell; uncensored models scored "
            "on the censored test set were not run; timestamp ties, skills seen only in val or "
            "test and the threshold set over all splits are not addressed. The length-clean "
            "cells K = 5 and 10 were not rerun and stand as in 15.13. Claims and framing for "
            "Paper E are Prof. Hazra's."),
        "read": (
            "_Read: with the learners of at most K interactions removed (4 of 1366 train at K = "
            "20; 10 of 1366 train and 1 of 172 test at K = 50), every pretrained source has a "
            "mean below scratch at both K (6 of 6 contrasts), but the seeds agree in 3 of 6. "
            "In-domain minus scratch at K = 20 is -0.0366 [-0.0747, +0.0098], 1 of 3 seeds "
            "positive: the recorded reading (wholly below zero) is not reproduced, although the "
            "mean is close to the uncensored -0.0390. At K = 50 it is -0.0435 [-0.0731, "
            "+0.0013], inconclusive as recorded. EdNet minus scratch is wholly below zero at K "
            "= 20 (-0.0277 [-0.0536, -0.0091]) and K = 50 (-0.0146 [-0.0318, -0.0005]), where "
            "the uncensored intervals spanned zero. Junyi minus scratch stays below zero at K = "
            "20 (-0.0166 [-0.0243, -0.0057]); at K = 50 the uncensored difference (+0.0045 "
            "[+0.0005, +0.0072]) is not reproduced (-0.0198 [-0.0400, +0.0085], inconclusive). "
            "With 3 seeds an interval that excludes zero says only that all 3 seeds agree in "
            "sign. No run collapsed (0 of 24). How much of any change comes from the short "
            "inputs is not measured._"),
        "extra": ["6"],
    },
    {
        "num": "15.17",
        "head": ("### 15.17 NLP rerun gap, stage 2 (four configurations, recorded and "
                 "deterministic GPU settings)"),
        "report": (Path("benchmark_final/ft_rerun_gap_s2_report.md"),
                   "bd4af595bde981b22eb932ef7f062461"),
        "by": "tools/ft_rerun_gap_s2.py",
        "code": [
            ("docs/nlp_rerun_gap_stage2_design.md", "a53c9aa2f745d9de9e8db3c229474608"),
            ("tools/ft_rerun_gap_s2.py", "a4ab591f3c8549dfcf6e22d87967adaf"),
            ("tests/test_ft_rerun_gap_s2.py", "efd85e1647bfcce2f233f34d5026dcba"),
            ("slurm/generators/gen_nlp_rerun_gap_s2.sh", "c6e8903fcc2143c10ccd4e903dbf5ab7"),
            ("scripts/task4_early_ft.py", "9c87a401c955fc90aca772e5c17cbf08"),
            ("scripts/task4_early_ft_det.py", "9a6487a5ec294ea2b50b77b6d471fa73"),
            ("tools/compare_ft_epochs.py", "16fbc8a6b27de3bec529729e1dec032e"),
            ("tools/ft_rerun_gap.py", "efcf95e7f1350328ae1edbc62eeb0f94"),
            ("src/rounding.py", "e1e87995288c37c6fe896e7fc2b28085"),
        ],
        "task": (
            "Task: Prof. Hazra asked on 2026-11-25 why the earlier and the newer NLP "
            "fine-tuning runs differ so much (Papers B and C); stage 1, RESULTS.md 12.33, found "
            "that the gap fits GPU nondeterminism but did not test it. Harry decided on "
            "2026-12-22 to run stage 2. Design: docs/nlp_rerun_gap_stage2_design.md (commit "
            "ea9614e, 2026-12-22), committed before the analysis script and the generator "
            "existed in the repository (commit ff509de, a child of ea9614e); the script was "
            "revised after an independent code audit (commit f78d68d, 2026-12-23), when the "
            "runs had finished and before the report was written; the design was not changed. "
            "Its tests use synthetic run records. Evidence class: pre-specified (read-outs 3 to "
            "5 descriptive). Runs: 4 GPU jobs (12844787 to 12844790, 2026-12-23, COMPLETED 0:0 "
            "in sacct), one per configuration, on three nodes (K2 and K3 on the same one), 20 "
            "runs of 3 epochs: P is the recorded script, D the same script through the "
            "deterministic wrapper. The report was written in job 12854060."),
        "checks": [
            "Precondition: passes.",
            "| K1 | no | 0.0180 | no | 0.0545 | no | 0.0365 | 0 of 3 | 0 of 2 |",
            "| K2 | no | 0.1155 | no | 0.1011 | no | 0.1155 | 3 of 3 | 2 of 2 |",
            "| K3 | no | 0.2440 | no | 0.2535 | no | 0.0100 | 0 of 3 | 0 of 2 |",
            "| K4 | no | 0.0253 | no | 0.0975 | no | 0.0794 | 0 of 3 | 2 of 2 |",
            "Configurations with an unequal plain pair: 4 of 4 (K1, K2, K3, K4); with a plain gap "
            "above 0.05: 4 of 4 (K1, K2, K3, K4).",
            "Runs whose torch, transformers, gpu differs from a recorded run: 0 of 20.",
            "| K1 | early_ft10 | 0 of 14 | 2 of 30 |",
            "| K3 | early_ft10_p3 | 0 of 14 | 0 of 30 |",
        ],
        "quotes": [
            ("12.29", "by up to the largest difference in the table above (GPU nondeterminism), so "
             "every budget comes from the new runs;"),
            ("12.31", "docs/nlp_budget_extension_design.md), not a tested one: the check confirms "
             "only that each new run"),
            ("12.33", "This fits\nnondeterministic GPU arithmetic (the fine-tune sets no "
             "determinism flags) pushed apart by unstable\nfine-tuning, but this "
             "stage does not test it:"),
            ("12.33", "content with the same label shares is not ruled out."),
        ],
        "note": (
            "Definitions. Equal: train_loss, val_acc and val_loss equal as floats at each of "
            "epochs 1 to 3. Gap: the largest val_acc difference at epochs 1 to 3. Collapsed: "
            "val_acc within 1e-12 of val_majority at any of epochs 1 to 3 "
            "(tools/ft_rerun_gap.py lines 18 to 19). Rule B (design) fires when the D pairs are "
            "equal in 4 of 4 configurations and at least one plain pair is unequal with a gap "
            "above 0.05. The rule's phrase \"gaps of the recorded size\" stands for that 0.05 "
            "threshold. Against each configuration's own recorded gap (design table: K1 0.4730, "
            "K2 0.2094, K3 0.2065, K4 0.1408) only K3 reaches it (0.2535); the largest plain "
            "gap is 0.0545 for K1, 0.1155 for K2 and 0.0975 for K4. In the recorded pairs "
            "exactly one run of K1 (the earlier one) and one of K2 (the rerun) had collapsed; "
            "here 0 of 5 runs of K1 and 5 of 5 of K2 collapsed, so a repeat pair with one "
            "collapsed and one normal run was not seen in either, and the new runs of K1 and K2 "
            "are all closer to the recorded rerun than to the earlier run; a changed input "
            "would give this pattern too. The configurations were chosen for their large "
            "recorded gaps, so smaller repeat gaps are expected (design, rule C). The gaps are "
            "maxima over three epochs, and only K2's largest is at epoch 3: from the run files "
            "listed above, the largest plain gap at epoch 3 is 0.0295 for K1, 0.1155 for K2, "
            "0.0175 for K3 and 0.0217 for K4, so at epoch 3 only K2 is above 0.05. "
            "Deterministic means repeatable, not typical. The D pair of a configuration is one "
            "trajectory run twice, so K4's 2 of 2 collapsed D runs are one case; it sits at the "
            "majority rate at epoch 1 only and reaches 0.6462 at epoch 3 (plain runs 0.6534 to "
            "0.6751). Limits (design): 4 of 630 configurations, all on roberta-type encoders; "
            "one node per configuration (three nodes in all), so differences between nodes or "
            "drivers are untested; read-out 4 is one-sided, and its part (a) is 0 of 14 for "
            "each configuration, so unchanged training text is not shown for any of them. The "
            "recorded NLP results (12.15, 12.16, 12.18 to 12.20 and 12.29) are not rescored. "
            "Whether later runs use the deterministic wrapper and where this goes in a paper "
            "are Prof. Hazra's calls."),
        "read": (
            "_Read: rule B holds. On fixed inputs, the same node and the same software, the "
            "recorded script does not repeat itself: at least one plain pair is unequal in 4 of "
            "4 configurations (12 of 12 pairs), with a largest validation-accuracy gap over "
            "epochs 1 to 3 above 0.05 in 4 of 4 (0.0545, 0.1155, 0.2535 and 0.0975; at epoch 3 "
            "alone it is above 0.05 only for K2). With the deterministic settings the two "
            "repeats are identical in 4 of 4, at 1.02 times the epoch time. So GPU "
            "nondeterminism alone can produce large gaps between runs, and the settings remove "
            "it. This does not show that each recorded gap came from it: only K3 repeats a gap "
            "as large as its recorded one, and a change of data or encoder between the "
            "campaigns is not ruled out for any of the 4. A deterministic run is repeatable, "
            "not more typical: for K4 the deterministic trajectory meets the collapse "
            "definition and none of the plain runs does (0 of 3)._"),
        "extra": ["12"],
    },
    {
        "num": "15.18",
        "head": "### 15.18 Paper B: PARC with standardized PCA components (12.21 rescored)",
        "report": (Path("benchmark_final/b8/b8_parc_scaled_report.md"),
                   "9951fdaa62385f09e692ae0490504340"),
        "by": "analysis/paperB_b8_parc_scaled.py",
        "code": [
            ("docs/paperB_b8_parc_standardized_design.md", "35e1f427db9cc4f3d797e42a7ac266d9"),
            ("scripts/score_parc_scaled_kt.py", "48836d9e44dad0920b6cf1a9de7ec7c7"),
            ("scripts/task4_score_parc_scaled.py", "c61b21144be9ed68c1338537f587d17c"),
            ("analysis/paperB_b8_parc_scaled.py", "051e3717ebcce8647f345a8935c07ef2"),
            ("tests/test_score_parc_scaled_kt.py", "da2e488611e593f1d4bcca2d9d7df1ff"),
            ("tests/test_task4_score_parc_scaled.py", "623ec51054d9ce88555105038131f632"),
            ("tests/test_paperB_b8_parc_scaled.py", "5676d7d4a7a375ad50a40dd589ab3d65"),
            ("src/estimators/parc.py", "7a0cc68bd4b9392c70070b31190badc5"),
            ("src/estimators/parc_scaled.py", "bc44ab07fab6d4ea9589f5e8e31db218"),
            ("analysis/evaluate_estimators.py", "932d47edb25ee618c9af0b241e77eb22"),
            ("analysis/task4_evaluate.py", "bcb74e0ded1b80212dba8e2a3b9d71b5"),
            ("analysis/intervals.py", "967f98569941d0c66223244dd6698543"),
        ],
        "task": (
            "Task: 14.22 and 14.23 found that the recorded PARC (12.21) omits the per-column "
            "standardization of the official code. Harry decided on 2026-12-22 to rescore PARC "
            "with it on the knowledge-tracing and NLP benchmarks. Design: "
            "docs/paperB_b8_parc_standardized_design.md (commit ea9614e, 2026-12-22), committed "
            "before the scorers and the report script existed in the repository (commit 70c6013). "
            "Evidence class: pre-specified (O3 to O5 descriptive). Disclosed in the design: the "
            "per-case parc_scaled scores already existed in the tables of 14.22 and 14.23 and "
            "their agreement with the official code was known; no ranking of parc_scaled against a "
            "gold is on record before this run. Runs: 7 knowledge-tracing scoring jobs (12854090 "
            "to 12854096), 1 NLP scoring job (12854097) and the report job 12854098, CPU, "
            "2026-12-23, each COMPLETED 0:0 in sacct."),
        "checks": [
            "| KT pretrained | 21 | 7 | +0.0952 | [-0.2262, +0.4099] | +0.0119 to +0.2024 | "
            "13 / 7 / 1 of 21 | spans zero: inconclusive, no difference is claimed |",
            "| NLP tuned | 30 | 5 | +0.1405 | [-0.1726, +0.3940] | +0.0506 to +0.2842 | "
            "19 / 8 / 3 of 30 | spans zero: inconclusive, no difference is claimed |",
            "| KT pretrained | parc_kt_causal | 21 | -0.2347 | [-0.5017, +0.0323] | -0.3373 to "
            "-0.1349 |",
            "| KT pretrained | parc_scaled_kt_causal | 21 | -0.1395 | [-0.2942, -0.0187] | "
            "-0.1706 to -0.0694 |",
            "| NLP tuned | parc | 30 | -0.0131 | [-0.3202, +0.3298] | -0.1518 to +0.0744 |",
            "| NLP tuned | parc_scaled | 30 | +0.1274 | [-0.1595, +0.4869] | -0.0476 to +0.2217 |",
            "| KT practical | 21 | +0.1338 | [-0.1871, +0.4297] | +0.0622 to +0.2447 | "
            "14 / 7 / 0 of 21 |",
            "| NLP frozen | 30 | +0.2583 | [+0.1560, +0.3952] | +0.1935 to +0.2902 | "
            "24 / 5 / 1 of 30 |",
            "| KT | 21 | +0.4303 | +0.0000 | +0.8929 | 0/21 | 13/21 |",
            "| NLP | 30 | +0.6583 | -0.0714 | +0.9643 | 0/30 | 13/30 |",
        ],
        "quotes": [
            ("12.21", "_Read: PARC, in the version fixed before scoring, is weak on both "
             "benchmarks."),
            ("12.21", "rankings run against the fine-tuned gold (rho -0.23; top choice the best in "
             "1 of 21 rankings; 5"),
            ("12.21", "depth ensemble on a benchmark of diverse architectures; these numbers "
             "characterize the core method"),
            ("14.22", "parc_scaled (in no recorded result) reaches +0.9921 and +0.9976."),
            ("14.23", "recorded result and not part of the rule; its difference from the official "
             "is the PCA-solver part)"),
        ],
        "note": (
            "Definitions. parc_scaled divides each PCA component by its standard deviation over "
            "the probe before the distances are taken (src/estimators/parc_scaled.py lines 23 "
            "and 24); features, probe rows, PCA, gold and evaluators are those of the recorded "
            "parc. Both scorers recompute the recorded parc and the parc_scaled values of 14.22 "
            "and 14.23 within 1e-6 and stop otherwise (design, steps 1 and 2). Intervals: "
            "cluster bootstrap over 7 targets or 5 tasks; two primary tests, one per domain, no "
            "multiplicity correction. The O2 rule reads parc_scaled only. The recorded parc's "
            "own knowledge-tracing interval spans zero, so its negative mean in 12.21 is itself "
            "not separated from zero, and O1 does not show that the two variants differ. Seven "
            "and five clusters are few, and a cluster bootstrap interval can be too narrow with "
            "so few; the mean of parc_scaled on knowledge tracing is close to zero with one "
            "target left out. Seed stability on knowledge tracing is lower for parc_scaled "
            "(0.1202) than for parc (0.3651), so its rankings change more across estimator "
            "seeds. The 14.22 and 14.23 remarks that parc_scaled is in no recorded result are "
            "out of date with this section, and the 12.21 sentence on the core method holds for "
            "a version without the official standardization step. Limits (design): parc_scaled "
            "still differs from the official code in the PCA solver; PCA dimension and probe "
            "size stay as in 12.21; vision PARC (14.19) is not covered. 12.21 is not changed; "
            "which PARC rows Paper B shows is Prof. Hazra's call."),
        "read": (
            "_Read: whether standardizing the PCA components changes PARC's agreement with "
            "fine-tuned performance is not resolved. The paired difference in rank correlation "
            "(parc_scaled minus parc) is +0.0952 [-0.2262, +0.4099] on knowledge tracing (13 of "
            "21 rankings above zero) and +0.1405 [-0.1726, +0.3940] on the NLP tuned gold (19 "
            "of 30), both inconclusive. On knowledge tracing the mean rank correlation of "
            "parc_scaled is below zero, -0.1395 [-0.2942, -0.0187] (-0.1706 to -0.0694 with one "
            "target left out), against -0.2347 [-0.5017, +0.0323] for the recorded parc. By the "
            "design's rule the negative ranking of 12.21 then does not come from the omitted "
            "standardization; this says that a negative mean remains with it, not how much of "
            "the recorded mean it accounts for. On the NLP tuned gold parc_scaled is at +0.1274 "
            "[-0.1595, +0.4869], inconclusive. Descriptively, agreement with the frozen NLP "
            "gold rises by +0.2583 [+0.1560, +0.3952], and the knowledge-tracing practical view "
            "is inconclusive (+0.1338 [-0.1871, +0.4297]). The two variants order the "
            "candidates differently: the mean Spearman between them is +0.4303 on knowledge "
            "tracing and +0.6583 on NLP, and the top pick changes in 13/21 and 13/30._"),
    },
    {
        "num": "15.19",
        "head": ("### 15.19 Paper B: shrunk H-score against the regularized H-score, knowledge "
                 "tracing (12.3, 12.7, 15.1)"),
        "report": O4,
        "by": "analysis/hscore_regularized_correction.py",
        "code": O4_CODE + [
            ("analysis/evaluate_estimators.py", "932d47edb25ee618c9af0b241e77eb22"),
            ("analysis/similarity_baseline.py", "f962ba559aedebcb69eeab0cbe508809"),
        ],
        "parts": [("### 12.3 (pretrained", "### 12.25 estimators")],
        "rows": ("KT pretrained", "KT practical", "KT foreign"),
        "task": O4_TASK + "This section holds the Paper B part; 15.20 holds the Paper C part.",
        "checks": [
            "| KT pretrained | 21 | 0/21 | 0.9983 | 0.9643 | 1 | 0 | 0.000620 | 0.001202 |",
            "| KT practical | 21 | 0/21 | 0.9989 | 0.9762 | 1 | 0 | 0.000620 | 0.001202 |",
            "| KT foreign | 21 | 0/21 | 0.9973 | 0.9429 | 1 | 0 | 0.000620 | 0.001199 |",
            "  regularized: pretrained view: same pick as hscore_kt_causal 21/21; rho +0.5187; "
            "top-1 11/21; tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0",
            "  regularized: practical view: same pick as hscore_kt_causal 21/21; rho +0.5136; "
            "top-1 11/21; tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0",
            "  regularized: | hscore_shrunk_kt_causal | 21 | +0.3578 | 14/21 | 14/21 | 0.0024 / "
            "0.0233 | 0 |",
        ],
        "quotes": [
            ("12.3", "regret 0.0012 / 0.0103) at rho +0.5238; the largest-source rule has one "
             "ranking per target."),
        ],
        "note": (
            "Reading the copied blocks: \"recorded\" is the reproduction, equal to the recorded "
            "output; \"regularized\" is the same recorded code on H_alpha = (1.0 - shrinkage) * "
            "score (src/estimators/hscore_regularized.py line 12), with the recorded estimator "
            "names kept; RESULTS.md line numbers are at md5 527e8d88, and \"line none "
            "verbatim\" means that no line holds the string as written. The report's opening "
            "paragraphs, md5 lists and its section 4 (a number search with mostly false hits) "
            "are not copied; 12.3, 12.7 and 15.1 were read in full instead. The one sentence "
            "that quotes a changed number is the 12.3 one above (+0.5238, now +0.5187); in 12.7 "
            "only the table row changes. The recorded shrunk form was slightly above plain "
            "H-score in rank correlation in two views (12.3 pretrained: +0.5238 against "
            "+0.5221; 12.7: +0.3660 against +0.3578); the regularized form is slightly below it "
            "in the first (+0.5187) and prints the same in the second (+0.3578). No interval "
            "was computed for any of these differences. Each change comes from one ranking of "
            "21 in which the order below the top changes. Not recomputed, because alpha is not "
            "stored (design, stages 2 and 3): the shrunk rows of 13, 13.1 and 14.12; 14.12 also "
            "prints the recorded +0.5238 for the last layer on knowledge tracing. Which form "
            "Paper B calls shrunk H-score is Prof. Hazra's call."),
        "read": (
            "_Read: on knowledge tracing the published form changes no pick. The top candidate is "
            "the same in 21 of 21 rankings in each view, still the pick of plain H-score in 21/21 "
            "in the pretrained and practical views, and top-1 agreement, regret and negative picks "
            "are unchanged. Only the rank correlation moves: +0.5238 to +0.5187 (pretrained), "
            "+0.5170 to +0.5136 (practical) and +0.3660 to +0.3578 (foreign sources). The "
            "shrinkage varies little across candidates here (largest spread 0.001202). The shrunk "
            "rows of 13, 13.1 and 14.12 are not recomputed, so for them the effect is unknown._"),
        "extra": ["13", "13.1", "14.12"],
    },
    {
        "num": "15.20",
        "head": ("### 15.20 Paper C: shrunk H-score against the regularized H-score, Quick-Tune "
                 "(12.25 to 12.31, 12.34, 15.2)"),
        "report": O4,
        "by": "analysis/hscore_regularized_correction.py",
        "code": O4_CODE + [
            ("analysis/qt_reversal.py", "1877ad66cf8d54f28fddf358aa9c2791"),
            ("analysis/qt_diagnostics.py", "8bb9857c7a93b2825c300085d902a585"),
            ("analysis/qt_model_level.py", "498ccccb5d9ed6de7a71417d1a1c40b2"),
            ("analysis/regret_compute.py", "fd4288700ffd9af74fe92911371935ae"),
            ("analysis/selective_trust.py", "561f9d471f9df4686c35bf6f5c7129a0"),
            ("analysis/nlp_budget_extension.py", "39d08a0959e4f99f5c01510912b2b840"),
            ("analysis/noise_floor.py", "fcc5c16b485fc061a04ff43599851224"),
            ("analysis/prior_informed_halving.py", "9e8f31704210e0ef6bf2e8fe6c171200"),
        ],
        "parts": [("### 12.25 estimators", "## 4. Recorded text")],
        "rows": ("Quick-Tune rule A", "Quick-Tune decisions"),
        "task": O4_TASK + "This section holds the Paper C part; 15.19 holds the Paper B part.",
        "checks": [
            "| Quick-Tune rule A | 90 | 63/90 | 0.9759 | 0.9043 | 90 | 0 | 0.069404 | 0.167881 |",
            "| Quick-Tune decisions | 90 | 46/90 | 0.9767 | 0.9221 | 90 | 0 | 0.069404 | "
            "0.167881 |",
            "  regularized: | hscore_shrunk | 2022/2022 | 90 | +0.11 | 8/90 | 52.75 |",
            "  regularized: | raw | hscore_shrunk | 90 | +0.21 | +0.00 | +0.94 | 3/90 | 41.98 |",
            "  regularized: | static H-score |  | 0.040 | 90/90 | 41.98 [32.24, 51.77] | 3 |  |",
            "  regularized: | successive halving | start 1 | 0.419 | 90/90 | 11.76 [6.50, 18.09] "
            "| 33 |  |",
            "  regularized: | factor 2, start 1 | 0.402 | 11.15 | I1b | factor 3, start 3 | 0.217 "
            "| 0.184 [0.090, 0.265] | 0.459 [0.233, 0.645] | 1453 | -1.87 [-8.16, 4.57] |",
            "  regularized: | factor 3, start 1 | 0.279 | 11.81 | I1b | factor 3, start 3 | 0.217 "
            "| 0.062 [-0.024, 0.134] | 0.222 [-0.088, 0.482] | 772 | -2.53 [-8.18, 3.26] |",
            "  regularized: | I1a | 2 | start 1 | 0.225 | factor 3, start 1 | 0.279 | 3.65 [0.40, "
            "7.60] |",
            "  regularized: | static H-score |  | 90/90 | 0.040 | 41.98 | 23.62 | 18.36 [9.29, "
            "27.41] | 0.420 [0.212, 0.626] | above the floor | n/a |",
        ],
        "quotes": [
            ("12.25", "_Read: under the pre-specified rule, shrunk H-score's choice is overtaken "
             "on 85 of 90"),
            ("12.25", "recommendations, with a mean regret of 56.5 points, more than the 50.9 of a "
             "random candidate."),
            ("12.25", "largely tracks feature dimension (mean Spearman of score with dimension "
             "+0.93 for shrunk and +0.88"),
            ("12.25", "for plain H-score): shrunk H-score picks EfficientNet-B6, BEiT-large, "
             "EfficientNet-B7 or SwinV2 on\n82 of 90 recommendations."),
            ("12.26", "(partial +0.04), and its choice does about as well as a random model (mean "
             "regret 40.56 against"),
            ("12.26", "With best-run accuracy, the sensitivity outcome, all correlations are "
             "higher (+0.28 to +0.41) and"),
            ("12.27", "override equals the early leader from 2 epochs on, because H-score's choice "
             "is always far behind,"),
            ("12.27", "of 90 at 3 epochs on NLP), at partial coverage, and on Quick-Tune it "
             "follows almost none (0 to 6 of"),
            ("12.28", "and Quick-Tune at most 6/90."),
            ("12.28", "on the held-out one: held-out Quick-Tune trusts 0/90 at every shared "
             "budget;"),
            ("12.28", "equal-domain-weight sensitivity analysis finds no qualifying threshold in 5 "
             "of the 9 cases; where it"),
            ("12.28", "differs from the primary rule (NLP held out at 3 epochs, t = -0.35), the "
             "held-out regret is 0.570."),
            ("12.29", "domains (held-out StudentBERT 0.171 at 5 epochs, held-out NLP 0.442 under "
             "equal domain weight at 5,"),
            ("12.31", "not at 1 epoch (-6.98 [-20.84, 7.47] and -8.12 [-21.72, 6.17]), and there "
             "the methods read the"),
            ("12.34", "(0.0012 test AUC on StudentBERT, 2.59 points on NLP, 40.56 top-1 points on "
             "Quick-Tune) is reached,"),
            ("12.34", "3, start 3: -0.22 [-0.36, -0.04], at 0.528 against U's 0.498 GPU-h). On "
             "Quick-Tune 9 of 30 have a"),
            ("12.34", "higher regret (I2 at 6 of 6, 16.55 [6.29, 27.69] to 37.20 [27.09, 47.66]; "
             "I1b at start 1, 18.49"),
            ("12.34", "one (I1a at start 2: -3.63 [-7.07, -0.66] and -5.38 [-10.79, -0.86], at "
             "0.485 and 0.502 against U's"),
            ("12.34", "and an interval above zero (0.220 [0.113, 0.270], 1265 without a match; "
             "0.098 [0.012, 0.141], 623)."),
        ],
        "note": (
            "Reading the copied blocks: \"recorded\" is the reproduction, equal to the recorded "
            "output; \"regularized\" is the same recorded code on H_alpha = (1.0 - shrinkage) * "
            "score (src/estimators/hscore_regularized.py line 12), with the recorded estimator "
            "names kept; RESULTS.md line numbers are at md5 527e8d88, and \"line none "
            "verbatim\" means that no line holds the string as written. The report's opening "
            "paragraphs, md5 lists and its section 4 (a number search with mostly false hits) "
            "are not copied; the prose of the named sections was read in full instead, and the "
            "lines above are those that state a result that changes. What each becomes: 12.25, "
            "overtaken on 82 of 90 with a mean regret of 52.75 (random 50.88), dimension "
            "correlation +0.95, and picks EfficientNet-B7 on 51, EfficientNet-B6 on 21, "
            "BEiT-large on 12, SwinV2 on 3 and EfficientNet-B4 on 3, so the four models named "
            "there are the pick on 87 of 90 (recorded 82); 12.26, median outcome: partial +0.00 "
            "and regret 41.98 (random 43.76); mean outcome: regret 28.02 becomes 31.25 (random "
            "31.30); best-run outcome: regret 14.42 becomes 25.82 (random 20.30), top-1 22/90 "
            "becomes 4/90 and partial +0.32 becomes +0.28; 12.27, the override rule no longer "
            "equals the early leader at 30 epochs (0.14 against 0.10) and 40 epochs (0.05 "
            "against 0.02), abstention follows 0 to 3 of 90, and on the compute frontier "
            "successive halving (factor 2, start 1) and the override at 30 and 40 epochs leave "
            "while the early leader and the override at 5 epochs join; 12.28, at most 3/90 at t "
            "= 0, held-out Quick-Tune trusts 3/90 at 2 epochs (normalized regret 0.021, equal "
            "to its own best) and 0/90 at 1 and 3, the equal-weight analysis has no threshold "
            "in 4 of the 9 cases, and NLP held out at 3 epochs is now one of them (at 2 epochs "
            "it has t = -0.30 with held-out regret 0.572); 12.29, equal-weight NLP and "
            "StudentBERT at 5 epochs have no threshold, held-out StudentBERT at 10 epochs "
            "trusts 0/21 under the primary rule (recorded 4/21), and held-out Quick-Tune at 5 "
            "epochs trusts 0/90 under both rules (recorded 3/90); 12.31 item 5, -8.40 [-21.14, "
            "4.21] and -8.78 [-21.54, 3.77], still spanning zero, and still below zero from 2 "
            "epochs on; 12.34, the static choice is at 41.98 and is reached by the same U "
            "configuration, 10 of 30 informed configurations have a higher regret than U at "
            "matched compute (I2 at 6 of 6, 21.26 [11.28, 31.31] to 37.55 [28.14, 47.06]; I1b "
            "at start 1, 14.89 [6.28, 24.61] and 23.58 [13.40, 34.43]; I1a at start 1, 3.65 "
            "[0.40, 7.60] and 4.16 [0.91, 7.87]) and 2 of 30 a lower one (I1a at start 2, -2.87 "
            "[-6.16, -0.10] and -4.89 [-9.96, -0.86], at 0.497 and 0.513 GPU-h). The two I1b "
            "savings use another matched configuration than recorded (factor 3, start 3 at "
            "0.217 GPU-h, not factor 2, start 2 at 0.182), with 1453 and 772 of 10,000 "
            "resamples without a match. The StudentBERT and NLP rows change only in the "
            "threshold transfer of 12.28 and 12.29, where Quick-Tune is a source domain. The "
            "exact ties C4 to C6 and C8 to C10 of 15.2, and what 15.5 (F4) and 15.7 (PC-8) say "
            "about the same cells, belong to the recorded form. Unchanged: the 12.28 result "
            "that Quick-Tune does not reach the selective-trust target, and the 12.30 reading "
            "of the static choice (above the floor; 3 warning rows of 12.30 change reading). "
            "The report lists the intervals whose relation to zero changes only for rows with "
            "the same number of intervals in both forms. Not recomputed: the pca128 rows of "
            "12.26 (design, stage 2). The count of 6 of 16 below is taken from the "
            "matched-regret rows of the job's regularized prior_informed_halving_r3_report.md, "
            "and 2 of 17 from the same rows of its recorded form. Limits of 12.25 to 12.34 that "
            "stay: rule A, the image split, outcomes that share their curves with the methods, "
            "and no multiplicity correction. No paired difference between the two forms was "
            "computed, so none of the regret changes has an interval. Which form Paper C uses "
            "is Prof. Hazra's call."),
        "read": (
            "_Read: on Quick-Tune the published form changes the picks: the top candidate "
            "differs in 63 of 90 rule A rankings and in 46 of 90 model-level decisions, because "
            "the shrinkage varies across candidates (median spread 0.069404). Under rule A and "
            "for the median outcome the static choice reads as before: its mean regret goes "
            "from 56.54 to 52.75 points under rule A and from 40.56 to 41.98 at model level, "
            "and its correlation with the median outcome after controlling for feature "
            "dimension from +0.04 to +0.00. For the best-run outcome of 12.26 it does not: the "
            "regret goes from 14.42 to 25.82 points and top-1 from 22/90 to 4/90, which moves "
            "the choice from below to above the mean regret of a random model given in 12.26. "
            "Readings of single configurations change. In 12.34 the saving of I1b against "
            "uninformed halving at factor 3, start 1 is 0.062 [-0.024, 0.134] GPU-hours, no "
            "longer above zero (recorded 0.098 [0.012, 0.141]); against factor 2, start 1 it "
            "stays above zero, 0.184 [0.090, 0.265] (recorded 0.220 [0.113, 0.270]), and I1a at "
            "factor 2, start 1 now has a higher regret than uninformed halving at matched "
            "compute (3.65 [0.40, 7.60]). Among the matched-regret pairs with a full-data "
            "match, the informed variant costs more, with an interval below zero, in 6 of 16 "
            "(recorded 2 of 17). In 12.27 successive halving at factor 2, start 1 leaves the "
            "frontier (regret 11.76, recorded 9.30). Selective trust still follows almost no "
            "Quick-Tune decision (0 to 3 of 90 at t = 0). These are changes of point values and "
            "of intervals read one at a time; no interval was computed for the difference "
            "between the two forms._"),
    },
]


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


def section(src: str, sec: str) -> str:
    start = src.index(f"\n### {sec} " if "." in sec else f"\n## {sec}. ")
    ends = [i for s in ("\n## ", "\n### ") if (i := src.find(s, start + 1)) != -1]
    return src[start:min(ends) if ends else len(src)]


def lower_heading(line: str) -> str:
    if line.startswith("### "):
        return "##### " + ("Against " if line[4].isdigit() else "") + line[4:]
    return "#### " + line[3:] if line.startswith("## ") else line


def body(s: dict, report: str) -> list[str]:
    title, *lines = report.rstrip("\n").split("\n")
    if "parts" not in s:
        return ["#### " + title.lstrip("# ")] + [lower_heading(ln) for ln in lines]
    out = ["#### " + title.lstrip("# "), ""]
    i = lines.index("## 1. Order change per ranking (descriptive)")
    j = next(k for k in range(i, len(lines)) if lines[k].startswith("## 2 and 3."))
    table = [ln for ln in lines[i:j] if not ln.startswith("| ")
             or ln.startswith("| rankings |") or ln.split("|")[1].strip() in s["rows"]]
    out += [lower_heading(ln) for ln in table]
    k = next(n for n in range(j + 1, len(lines)) if lines[n].startswith("### "))
    out += [lower_heading(ln) for ln in lines[j:k]]
    for a, b in s["parts"]:
        lo = [n for n, ln in enumerate(lines) if ln.startswith(a)]
        hi = [n for n, ln in enumerate(lines) if ln.startswith(b)]
        if len(lo) != 1 or len(hi) != 1 or hi[0] <= lo[0]:
            sys.exit(f"ABORT: {s['num']} report part {a!r} to {b!r} not found once")
        out += [lower_heading(ln) for ln in lines[lo[0]:hi[0]]]
    return out[:-1] if out[-1] == "" else out


def build(s: dict, src: str) -> str:
    path, md5 = s["report"]
    report = path.read_text(encoding="utf-8")
    for line in s["checks"]:
        if line not in report.split("\n"):
            sys.exit(f"ABORT: {s['num']} check line not in the report: {line!r}; nothing written")
    for sec, q in s["quotes"]:
        if section(src, sec).count(q) != 1:
            sys.exit(f"ABORT: {s['num']} quote not once in section {sec}: {q!r}; nothing written")
    known = set(NUM.findall(MD5.sub("", report)))
    known |= set(s.get("extra", []))
    if extra := sorted(set(NUM.findall(s["read"])) - known):
        sys.exit(f"ABORT: {s['num']} numbers in the reading not in the report: {extra}; "
                 "nothing written")
    out = ["", s["head"], ""] + wrap(s["task"])
    files = [f"{p} {m}" for p, m in s["code"]] + [f"report {path.name} {md5}"]
    out += [""] + wrap("Files (md5): " + ", ".join(files) + ".")
    out += ["", "Recorded lines this concerns, quoted (section in brackets):", ""]
    out += [f'- ({sec}) "{q}"' for sec, q in s["quotes"]]
    part = " (this section's rows and blocks)" if "parts" in s else ""
    named = ', "Against" put before a section number' if "parts" in s else ""
    out += ["", f"Report by {s['by']}{part}, headings lowered, the title to ####{named}:", ""]
    out += body(s, report)
    return "\n".join(out + [""] + wrap(s["note"]) + [""] + wrap(s["read"])) + "\n"


def main() -> None:
    src = TARGET.read_text(encoding="utf-8")
    for s in SECTIONS:
        pinned(*s["report"])
        for p, m in s["code"]:
            pinned(Path(p), m)
    done = [s["num"] for s in SECTIONS if s["head"] in src]
    if len(done) == len(SECTIONS):
        print("skip (already applied): " + ", ".join(done))
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if done or md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE} (sections present: {done}); nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### ")]
    if heads[-1] != LAST or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 15.15; nothing written")
    new = "".join(build(s, src) for s in SECTIONS)
    if chr(0x2014) in new or chr(0x2013) in new:
        sys.exit("ABORT: an em or en dash in the new text; nothing written")
    TARGET.write_text(src + new, encoding="utf-8")
    print("ok: " + ", ".join(s["num"] for s in SECTIONS))
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
