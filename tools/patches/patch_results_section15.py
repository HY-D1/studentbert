from __future__ import annotations

import argparse
import hashlib
import re
import sys
import textwrap
from pathlib import Path

TARGET = Path("RESULTS.md")
PRE = "9d78685f46477fb34dd6c65d3403d076"
LAST = "### 14.10 C2. The warning rule against racing at matched compute"
TOP = "## 15. Corrections from the results cross-check (2026-12-08)"
NUM = re.compile(r"\d+(?:\.\d+)?")
HEADING = re.compile(r"^(#+) ")
OWN = {"15", "15.1", "15.2", "15.3", "15.4"}
CODE = {
    "B": (Path("analysis/crosscheck_20261208_paperB.py"), "ee42ec70ba7abd622e26b93d8e39fa2f"),
    "C": (Path("analysis/crosscheck_20261208_paperC.py"), "98bf5aafc7ca8e36ed2f8aa8b0e34a67"),
    "O": (Path("analysis/crosscheck_20261208_other.py"), "f5948fae3972890f81d1d9bc4003be60"),
}
TESTS = {
    "B": (Path("tests/test_crosscheck_20261208_paperB.py"), "043eba033459b9340197f8d8d29766f4"),
    "C": (Path("tests/test_crosscheck_20261208_paperC.py"), "3a1924df5b5f2f3dab3fec0515049049"),
    "O": (Path("tests/test_crosscheck_20261208_other.py"), "927d77d10fcfdba104456d7d180d07b8"),
}
REPORTS = {
    "B": ("crosscheck_20261208_paperB_report.md", "0e110de191bc0288be9c0a104979c5f9",
          "# Paper B: diagnostic for the results cross-check of 2026-12-08"),
    "C": ("crosscheck_20261208_paperC_report.md", "d225580fa37b50b8073006e2b16880c0",
          "# Paper C items of the results cross-check (2026-12-08)"),
    "O": ("crosscheck_20261208_other_report.md", "02308ef54408308a9ed964180a6808e2",
          "# Cross-check 2026-12-08, other papers: values for the corrections to sections 1 to "
          "11.1 and 12.2"),
}
TOP_INTRO = (
    "Task: a cross-check of every results file (RESULTS.md and the four split files) against the "
    "cluster files, 2026-12-08. It read every section against its sources, then validated every "
    "section against the cluster inputs, independently by section: every (file, md5) pair cited "
    "here was located on the cluster and hashed (the only mismatches are earlier versions that "
    "RESULTS.md itself records, and one design kept outside the repository by decision), every "
    "report block was compared with the report it copies, and every output with a surviving source was rebuilt from "
    "the cluster inputs (exceptions: 15.4, PO-6 and PO-8). Apart from one value printed 2.790 that "
    "its data give as 2.791 (15.4, PO-2) and the exact ties listed below, no recorded table "
    "contradicts its data. What remains is listed below by paper: "
    "a sign-source inconsistency that moves printed counts (15.1, 15.3), a full-scale reading in "
    "section 3 that its own data do not support (15.4), an unstated tie-breaking rule (15.2), exact "
    "decimal ties printed toward zero, wrong cross-references, readings that leave something out, "
    "and values with no surviving source. The earlier sections stay unchanged, since they are cited "
    "by md5: each item below quotes or names the current text and gives the correction, and text "
    "that quotes "
    "a corrected passage should use the correction. Evidence class: post hoc. New values come from "
    "three diagnostic scripts (analysis/crosscheck_20261208_paperB.py, "
    "analysis/crosscheck_20261208_paperC.py, analysis/crosscheck_20261208_other.py) that recompute "
    "from pinned inputs, change no rule and no result, and abort unless they reproduce the values "
    "printed here where they overlap them. They were first run on md5-verified copies of the "
    "cluster inputs; this patcher pins their reports, and on the cluster it checks the reports the "
    "scripts write there against the same md5s. Rounding follows the record's rule: the exact value, "
    "rounded once, ties half away from zero. The exact-tie cells were found by the cross-check's "
    "scans and are checked one by one by the scripts (only section 3.2 is scanned by its script), "
    "so the tie counts below are the ties found, not a proven total. Sections 0.1, 12.32 and 12.33 "
    "need no correction.")

SUB = {
    "B": "### 15.1 Paper B corrections (sections 12.3 to 12.21, 13, 14)",
    "C": "### 15.2 Paper C corrections (sections 12.22 to 12.31)",
    "S": "### 15.3 Shared corrections (sections 12 and 12.1)",
    "O": "### 15.4 Other papers' corrections (sections 1 to 11.1, 12.2, EXPERIMENTS.md)",
}

ITEMS_B = [
    ("PB-1 (12.3, 12.7, 12.21, and the estimator tables behind them). The negative-pick counts "
     "use the sign of evaluate_estimators.annotate, which starts a fresh random.Random(0) per "
     "cell; gold_cells.tsv and 12.1 use the sign of "
     "build_transfer_benchmark.cell_stats, one random.Random(0) stream over all cells. The two "
     "differ on one of the seven Track B N=3000 cells: junyi n3000 src:assist2017, gain -0.001178, evaluator interval "
     "[-0.001985, +0.000004] (spans zero), builder interval [-0.001985, -0.000015] (negative, by "
     "0.000015, so the cell is borderline). "
     "Under the builder sign 26 estimator and view rows change (table PB-1 below), for example "
     "PARC pretrained 5 to 6 (practical 3 to 4), per-skill LogME pretrained 5 to 7 (practical 4 to "
     "6), NLEEP k=4 pretrained 6 to 9 and the fit200 few-shot proxy pretrained 3 to 4. The printed "
     "counts are right for the evaluator sign; a count should name its sign source, and a count "
     "set beside 12.1's list of sources below zero should use the builder sign.",
     ["| logme_kt_causal_per_skill | 21 | +0.1003 | 2/21 | 5/21 | 0.0077 / 0.0278 | 5 | 8 |",
      "| pretrained | 21 | -0.2347 | -0.1973 | 0.3801 | 1/21 | 1/21 | 0.0067 | 0.0103 | 5 | 0.3651 |"]),
    ("PB-2 (12.7). \"it is right on Algebra 2006's test learners (12.11)\": 12.11 gives the test "
     "difference as +0.0017 [-0.0001, +0.0035], an interval that includes zero. Read: its point "
     "estimate is ahead on Algebra 2006's test learners, with an interval that includes zero "
     "(12.11).",
     ["it is right on Algebra 2006's test learners (12.11)",
      "| test | 131 | 58800 | +0.0017 | [-0.0001, +0.0035] |"]),
    ("PB-3 (12.13, 12.14, 12.15, 12.19). The reports of analysis/reversal_model.py, "
     "analysis/reversal_model_v2.py, analysis/nlp_option1_eval.py and analysis/phase3_eval.py are "
     "introduced as \"(headings lowered one level)\"; they are lowered two levels.",
     ["Report as written by analysis/reversal_model.py (headings lowered one level):",
      "Report as written by analysis/phase3_eval.py (headings lowered one level):"]),
    ("PB-4 (12.4). The rank correlations by layer (L0 +0.20 to L6 +0.42) are the practical view "
     "(scratch is a candidate) of estimators_summary.tsv (a82f6da1cd995a4d13fd4c6a825969a6); the "
     "view is not stated.",
     ["with rank correlation by layer L0 +0.20, L1 -0.40, L2 -0.40, L3 +0.04, L4 +0.24, L5 +0.62,"]),
    ("PB-5 (14.8, about 12.20). The rounding correction finds \"2 such values\"; 12.20 has 4 exact "
     "ties printed toward zero (table PB-5 below). The other two are in the matched-coverage table, "
     "column \"frozen margin, same number\" (as many recommendations as the rule follows, chosen by "
     "the largest frozen margins): NLP, seeds 3, 4, 5, epoch 2, exact 4.055, "
     "printed 4.05, by the rule 4.06; NLP, seeds 6, 7, 8, epoch 1, exact 3.085, printed 3.08, by "
     "the rule 3.09. Their stored binary values (4.054999999999994, 3.0849999999999973) lie below "
     "the half, so a scan of stored values misses them. \"14.4 already prints the values by the "
     "rule\" holds for the two AUROCs, not for these two: 14.4 also prints 4.05 and 3.08, and has 4 "
     "further exact ties of its own (PB-6).",
     ["2 such values:", "14.4 already prints the values by the rule"]),
    ("PB-6 (14.2, 14.4, 14.7, 14.9, 14.10). 14 cells are exact decimal ties printed toward zero "
     "(table PB-6 below, each with its value by the rule): 2.885 (two cells), 2.035 (four cells), -5.825 (two "
     "cells), -1.725, 4.055, 3.085 and 0.905 (three cells). Each changes the printed value by one "
     "unit in its last place.",
     []),
    ("PB-7 (14.10). \"the 10-epoch reruns of 12.28\" and \"the 10-epoch extension of 12.28\": the "
     "10-epoch reruns are 12.29; 12.28 is selective trust on the recorded runs. "
     "docs/paperB_c2_racing_amendment1.md says the same and stays unedited (it is cited by md5); "
     "this correction applies to it.",
     ["10-epoch reruns of 12.28", "the 10-epoch extension of 12.28"]),
    ("PB-8 (14.8). The reset scores \"had been reported only for Algebra 2006 (12.9)\": 12.4 also "
     "reports the reset on ASSISTments 2017 (the pick is unchanged on 3 of 3 seeds).",
     ["been reported only for Algebra 2006 (12.9)",
      "table at the random start leaves the ASSISTments 2017 pick unchanged on 3 of 3 seeds"]),
    ("PB-9 (14.7, 14.9). (a) Both give estimation parts per unit for KT only (14.7 by target, "
     "14.9 by ranking), none of them negative; on NLP they give only the mean over settings. On "
     "NLP three settings have a negative part (table PB-9 below): H-score rte cls -2.22, LogME agnews cls -0.62 and "
     "LogME agnews mean -0.72 (exact -0.716667). (b) 14.7 finds the shift the smaller part \"for "
     "LogME on KT\" on the seed-mean split (shift 0.0007, estimation +0.0010); with 14.9's "
     "per-ranking reference the split is shift 0.0011, estimation +0.0006, so by point estimate "
     "the shift is the larger part for LogME on KT too, as it is for H-score in 14.7; no interval on the difference is "
     "recorded, so neither ordering is established. 14.9 does not say that it reverses 14.7 here; text should "
     "name the split it uses.",
     ["near-tie of D3. For LogME on KT the shift is the smaller part (0.0007 against +0.0010; 0.10 "
      "against +0.15 normalized)", "but not for LogME on KT"]),
    ("PB-10 (14.9). The verdict \"the bound claim is contradicted by our data for LogME on NLP\" "
     "applies the design's comparison rule, under which any metric that favors the estimator "
     "counts, inconclusive or not; it rests on two differences, top-1 and tied, each +0.33 with "
     "interval [-3.00, +4.00]. Prof. Hazra's A1 (feedback of 2026-12-01, not RESULTS.md text) asks whether the reference \"does not clearly beat "
     "H-score\". The Read also omits the one NLP interval that excludes zero: H-score's rho "
     "difference from the reference, -0.1607 [-0.3167, -0.0310].",
     ["the bound claim is contradicted by our data for LogME on NLP",
      "| NLP | hscore | rho | +0.3429 | +0.5036 | -0.1607 [-0.3167, -0.0310];"]),
    ("PB-11 (14.9). \"reproduces 12.10 on every target (pick, rho, top-1, tied, regret)\": 12.10 "
     "prints no tied column. \"The NLP reference's tied count (5.00 of 10) is not in section 14\": "
     "13.1 records it (frozen_oracle, 5/10).",
     ["reproduces 12.10 on every target (pick, rho, top-1, tied, regret)",
      "The NLP reference's tied count (5.00 of 10) is not in section 14"]),
    ("PB-12 (14.10). The early leader at epoch 2 prints -0.0004 [-0.0009, -0.0000]; the exact upper "
     "end is -0.000025 (-0.000372 [-0.000900, -0.000025], table PB-12 below), so the interval "
     "excludes zero: on StudentBERT the rule at epoch 3 has lower mean regret than the early leader "
     "at epoch 2. The Read does not say so.",
     ["| early leader | epoch 2 | 4.71 | 0.0010 | -0.0004 [-0.0009, -0.0000] |"]),
    ("PB-13 (14.10, note, not an error). The epoch 10 and epoch 20 rows print the same difference, "
     "+0.0011 [-0.0009, +0.0032]; the values differ (+0.001064 [-0.000894, +0.003197] and +0.001071 "
     "[-0.000871, +0.003164]) and the two rules choose differently on 9 decisions.",
     ["| epoch 20 | 0.0017 | 16 | 11 | early leader epoch 5: +0.0011 [-0.0009, +0.0032] |"]),
]
READ_B = (
    "_Read: apart from exact ties, no Paper B table contradicts its data. The one change of substance is the sign source: "
    "one cell (junyi n3000 src:assist2017) is negative by the builder's interval and spans zero by "
    "the evaluator's, which moves the negative-pick counts of 26 estimator and view rows by 1 to 3. "
    "The rest are 18 exact ties printed toward zero (4 in 12.20, 14 in section 14), cross-references "
    "and readings that leave out an interval that excludes zero (PB-10, PB-12)._")

ITEMS_C = [
    ("PC-1 (12.30, 12.31). The StudentBERT floor (0.0003, zero regret on 15 of 21 decisions) breaks "
     "ties in best validation AUC by H-score order (regret_compute.full_best_val); the spread over "
     "the fine-tuning seeds breaks them by candidate name (noise_floor.argmax_by_name), as its text "
     "says. 3 "
     "of the 21 decisions tie at the 4 dp of the recorded validation AUC (assist2009/2, assist2009/42, bridge2006/2). By candidate name the "
     "floor is 0.0005 (0.000521290) with zero regret on 14 of 21; by H-score order 0.0003 "
     "(0.000252089) with 15 of 21. Both printed values are right for their rule; the floor's rule "
     "was not stated, so the floor and the seed spread are not on the same rule.",
     ["Primary floor: 0.0003 [0.0000, 0.0006] test AUC, normalized 0.033; zero regret on 15 of 21 "
      "decisions.", "(each seed's pick, mean over the 7 targets; ties to the candidate name)"]),
    ("PC-2 (12.31, item 5(b)). It corrects the 12.27 reading, which is on the recorded 3-epoch NLP "
     "runs, with 12.30's NLP differences, which come from the 10-epoch reruns (12.29). On the "
     "recorded 3-epoch runs (table PC-2 below) only the early leader at epoch 3 has an interval "
     "that excludes zero, -1.62 [-3.23, -0.15]; the override rule at epoch 3 is -0.98 [-2.67, 0.38] "
     "and successive halving over rungs 1,2,3 -1.33 [-2.99, 0.28]. Item 5(b) holds for the reruns; "
     "for the 12.27 campaign it holds only for the early leader at epoch 3.",
     ["by the paired differences from the static choice in 12.30, on NLP the early leader at"]),
    ("PC-3 (12.29). \"Near 0.25 to 0.28 GPU-hours ... successive halving 0.392 to 0.399\": those "
     "successive-halving points are at 0.315 (factor 3, start 2, 0.392) and 0.363 (start 2, 0.399) "
     "GPU-hours in the 12.29 table, not near 0.25 to 0.28.",
     ["Near 0.25 to 0.28 GPU-hours, selective trust at 3 epochs has 0.139 over its 21 trusted "
      "decisions,", "start 2: 0.392 [0.130, 0.798] at 0.315"]),
    ("PC-4 (12.25). \"LogME is undefined for 876 of the 2,022 candidate scores, where the feature "
     "dimension is at least the number of images\": 882 of the 2,022 scores have feature dimension "
     "at least the number of images; LogME is undefined for 876 of them and defined for 6 "
     "(mobilevitv2_075 on DOG and PNU, dimension 384, 380 images, seeds 1, 2, 42), and no score "
     "with dimension below the number of images is undefined. Read: LogME is undefined for 876 of "
     "the 2,022 candidate scores, all of them with feature dimension at least the number of images.",
     ["876 of the 2,022 candidate scores, where the feature dimension is at least the number of "
      "images."]),
    ("PC-5 (12.22 to 12.31). 20 cells are exact decimal ties printed toward zero (table PC-5 below, "
     "each with its value by the rule), among them the NLP mean regret 181/200 (printed 0.90, by the "
     "rule 0.91) of 12.27, 12.28 and 12.29, and 25.625 (printed 25.62, by the rule 25.63) "
     "at budgets 1 to 3 in 12.25. Each changes the printed value by one unit in its last place.",
     []),
]
READ_C = (
    "_Read: apart from exact ties, no Paper C table contradicts its data. The floor's tie-breaking rule moves it from 0.0003 "
    "to 0.0005 on 3 tied decisions; 12.31's item 5(b) holds for the 10-epoch reruns, and on the "
    "recorded 3-epoch runs only for the early leader at epoch 3; 20 exact ties are printed toward "
    "zero._")

ITEMS_S = [
    ("PS-1 (12.1 Read). \"Junyi Academy is best or tied for best on three of the four later "
     "datasets\": the 12.1 table shows four of four (best on algebra2005, bridge2006 and algebra2006, "
     "tied on assist2009).",
     ["Junyi Academy is best or tied for best on three of the four later datasets.",
      "| bridge2006 | junyi +0.0084, bridge2006 (in-domain) +0.0079 |",
      "| assist2009 | assist2009 (in-domain) +0.0010, junyi +0.0006, scratch |"]),
    ("PS-2 (12.1). 12.1's \"sources with gain CI below zero\" "
     "use the builder's sign (gold_cells.tsv), under which junyi src:assist2017 (-0.0012) is below "
     "zero; the estimator sections count negative picks with the evaluator's sign, under which its "
     "interval spans zero. See 15.1, PB-1.",
     ["assist2017 -0.0012, assist2009 -0.0029"]),
]
READ_S = (
    "_Read: the shared sections need one count corrected (four of four) and one cross-reference to "
    "the sign source of 15.1._")

ITEMS_O = [
    ("PO-1 (3). \"at full target scale every cross-dataset gain falls to within noise of zero\" and "
     "\"Only survivor at full scale\": on the full-scale runs (table PO-1 below; W&B values at full "
     "precision, the bootstrap of analysis/paired_bootstrap_pair.py) EdNet from Junyi is +0.0011 "
     "[+0.0008, +0.0014] 6/6 and Junyi from ASSIST -0.0003 [-0.0005, -0.0000] 1/6 (exact upper end "
     "-0.000002), so two cross-dataset intervals exclude zero, and Junyi in-domain +0.0010 [+0.0008, "
     "+0.0012] 6/6 is a second in-domain survivor beside EdNet in-domain +0.0070 [+0.0066, +0.0075] "
     "6/6. The Junyi from ASSIST interval excludes zero by 0.000002 on 6 seeds, so it is borderline. "
     "Read: at full target scale the largest cross-dataset gain is +0.0011 (EdNet from Junyi), "
     "against in-domain +0.0070 (EdNet) and +0.0010 (Junyi).",
     ["at full target scale every cross-dataset gain falls to within noise of zero",
      "**Only survivor at full scale (parsed from logs):**"]),
    ("PO-2 (5). \"| Bridge2006 | 2.790 |\": 1373.0 / 492 = 2.79065, so 2.791 at 3 dp, as section "
     "0.1 prints.",
     ["| Bridge2006 | 2.790 | skill-driven |", "| 1373.0 | 1608.3 | 0.8322 | 2.791 |"]),
    ("PO-3 (3.1, 3.2, 3.3, 8.2, 11). 15 cells are exact decimal ties printed toward zero (table PO-3 "
     "below, each with its value by the rule), on the basis each section used: 5 dp W&B summaries "
     "for 3.1 and 3.2, 4 dp log banners for 3.3, 8.2 and 11. On full-precision W&B values the 8.2 "
     "mean is 0.5476 (not a tie); the 3.3 and 11 cells were not recomputed at full precision. Each changes the printed value by one unit in its "
     "last place.",
     []),
    ("PO-4 (8). The section 8 summary still quotes in-domain K=5 +0.0968 [+0.0295,+0.1637] 6/8, the "
     "first-copy value; on the corrected grid of 8.2 it is +0.0902 [+0.0153, +0.1601] "
     "4/6 (seeds 4 and 5 dropped).",
     ["(in-domain K=5 +0.0968 [+0.0295,+0.1637] 6/8",
      "indomain k5: mean +0.0902 [+0.0153, +0.1601], 4/6 seeds positive"]),
    ("PO-5 (12.2). The assist2009 row lists the top-equivalent set as \"full, scratch\"; skill_only "
     "trails full by 0.000927, inside the 0.001 practical tie, and gold_cells.tsv marks it "
     "top_equivalent no, top_equivalent_practical yes (table PO-5 below). The column is the strict "
     "set; the practical set is full, skill_only, scratch.",
     ["| assist2009 | 0.8704 | 0.8695 | 0.8670 | 0.8698 | +0.0025 | full, scratch |"]),
    ("PO-6 (12.2). \"Every build SD is at most 0.0012, against seed SDs of 0.0007 to 0.0045\": the "
     "record does not define the build SD or the seed SD, and the cross-check could reproduce them "
     "only under one assumed decomposition. Treat both definitions as unrecorded.",
     ["Every build SD is at most 0.0012, against seed SDs of 0.0007 to 0.0045"]),
    ("PO-7 (wording). (a) Section 5: \"the ordering and the regime split are identical under both "
     "definitions\": under the 512-step cap Bridge2006 (1.041) falls below Algebra2006 (1.058), while "
     "on raw length it is above (2.791 against 2.414); the regime split is unchanged. (b) Section 8: "
     "\"WORSE than scratch at every clean K\": the K=50 interval, -0.0373 [-0.0651,+0.0007], spans "
     "zero, which the 8.1 Read notes after opening with the same \"every clean K\" claim; and \"ASSIST dropout pretraining doesn't help\" (section "
     "9) is the wording 8.1 says not to use. (c) Section 11: \"All eighteen 353,597 "
     "draw-by-target cells\": 3 draws by 2 targets are six cells. (d) Section 2: the chance-level "
     "skill loss ln(K+1) (4.63, 4.96, 7.19) leaves out the correctness term ln 2 that section 11 "
     "includes for the same loss; with it, 5.33, 5.66 and 7.88 (table PO-7 below). (e) Section 9: "
     "the macro_top1 gap \"requires a targeted rerun (N=25 and N=1000\": those reruns were done "
     "(section 3.3); the open gap is N=50, 100, 200 and 500.",
     ["the ordering and the regime split are identical under both definitions",
      "WORSE than scratch at every clean K", "ASSIST dropout pretraining doesn't help.",
      "All eighteen 353,597 draw-by-target cells", "ln(143) + ln(2) = 5.656",
      "chance-level skill loss ln(K+1) is 4.63 (ASSIST2017), 4.96 (EdNet), 7.19 (Junyi).",
      "requires a targeted rerun (N=25 and N=1000",
      "Write \"produces a worse student-level classifier than random initialization\", not \"does "
      "not help\"."]),
    ("PO-8 (no surviving source). The cross-check found no log, output or pinned input that holds "
     "these values, so they cannot be rechecked and are marked unsupported, not replaced: the "
     "scratch cells of the earlier 3-seed cross-check (section 1, \"reproduce here to within "
     "0.0009\"); the pooled r = 0.26 (section 6); the section 7 geometry values (r=+0.87, rho=-0.68, "
     "rho=-0.32; scripts/analyze_skill_embeddings.py computes such quantities, but no run of it is "
     "recorded); indomain K=10 seed 42 0.7261 (8.2); the 1,366 d42 loss 4.5344 (section 11, "
     "already marked as from the terminal session) and with it the 50.6% loss improvement and the "
     "transfer change of -0.0001 to -0.0004; the Spearman -0.83 on both targets (section 11); and "
     "the scale/pps confound r -0.83 that section 11 attributes to section 5, which records no such "
     "value. The n_skills LODO 6/7 (section 5) is supported: analysis/lodo_regime.py "
     "(0ad19e0fe300e5abf29e205df9d529bf), which needs no input files, reproduces it.",
     ["reproduce here to within 0.0009", "pooled r=0.26",
      "confound persisted r=+0.87", "raw rho=-0.68", "rho=-0.32 n.s.",
      "| 0.5861 | 0.5405 | 0.7261 |", "Its loss of 4.5344 is recorded from the terminal session.",
      "improvement (4.5344 to 3.6959) buying a transfer change of -0.0001 to -0.0004.",
      "(Spearman -0.83 on both targets)", "confound r -0.83 (section 5)",
      "n_skills 6/7, pps 5/7 under both definitions"]),
    ("PO-9 (4). The objective-ablation table mixes target sizes without saying so: the assist2017, "
     "ednet and junyi rows are on n1000 targets (runs edubert_assist2017_objabl_*_n1000_seed*, "
     "edubert_ednet_regime_ednet_*_n1000_seed*, edubert_junyi_objabl2_*_n1000_seed*), the "
     "algebra2005, bridge2006, assist2009 and algebra2006 rows on their full splits.",
     ["Per-dataset objective ablation (EdNet-source encoders: full / skill_only / correct_only -> "
      "target,"]),
    ("PO-10 (EXPERIMENTS.md). The Week 6 experiments map was undated and partly superseded (its AKT "
     "baselines by the base2 campaign of section 1); it now carries a dated header that points to "
     "this record. Its content is unchanged.",
     []),
]
READ_O = (
    "_Read: one reading of substance changes: at full target scale two cross-dataset intervals "
    "exclude zero (EdNet from Junyi +0.0011; Junyi from ASSIST -0.0003, borderline), so section 3's "
    "\"within noise of zero\" and \"only survivor\" are too strong, although the largest full-scale "
    "cross-dataset gain is +0.0011, against +0.0070 for EdNet in-domain. The rest are 15 exact ties, a stale summary value in section 8, "
    "wording errors, an unstated table design in section 4, and values with no surviving source, "
    "now marked._")

TASKS = {
    "B": ("Task: the Paper B items of the cross-check (sections 12.3 to 12.21, 13, 14). Evidence "
          "class: post hoc; analysis/crosscheck_20261208_paperB.py recomputes the sign of every cell "
          "under both sign sources, the exact ties of 12.20 and section 14, the NLP estimation "
          "parts of 14.7 and two 14.10 intervals at full precision, and aborts unless it reproduces "
          "gold_cells.tsv, the stored negative-pick counts and the printed 14.7, 14.9 and 14.10 "
          "values."),
    "C": ("Task: the Paper C items of the cross-check (sections 12.22 to 12.31). Evidence class: "
          "post hoc; analysis/crosscheck_20261208_paperC.py recomputes the floor under both "
          "tie-breaking rules, the 12.27 differences from the static choice, the LogME scores by "
          "feature dimension and number of images, and the exact ties, and aborts unless it "
          "reproduces the values 12.22 to 12.31 print."),
    "S": ("Task: the shared items of the cross-check (sections 12 and 12.1). Evidence class: post "
          "hoc, read from RESULTS.md and gold_cells.tsv; the sign values are in 15.1's report."),
    "O": ("Task: the other papers' items of the cross-check (sections 1 to 11.1, 12.2, "
          "EXPERIMENTS.md). Evidence class: post hoc; analysis/crosscheck_20261208_other.py "
          "recomputes the full-scale section 3 gains from W&B values at full precision, the listed "
          "exact ties of sections 3 to 11 (a full scan of 3.2 only), the 12.2 top-equivalent set and the chance-level losses, and "
          "aborts unless it reproduces the values these sections print where it overlaps them."),
}


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def pinned(p: Path, want: str) -> None:
    if not p.is_file():
        sys.exit(f"ABORT: {p} is missing; nothing written")
    got = md5b(p.read_bytes())
    if got != want:
        sys.exit(f"ABORT: {p} md5 {got}, expected {want}; nothing written")


def wrap(text: str, first: str = "", rest: str = "") -> list[str]:
    return textwrap.wrap(text, width=100, initial_indent=first, subsequent_indent=rest,
                         break_long_words=False, break_on_hyphens=False)


def flat(s: str) -> str:
    return " ".join(s.split())


def lower(ln: str) -> str:
    m = HEADING.match(ln)
    if not m:
        return ln
    if len(m.group(1)) not in (2, 3):
        sys.exit("ABORT: an unexpected heading level in a report; nothing written")
    return "##" + ln


def check_all(reports: Path) -> dict[str, str]:
    for p, m in list(CODE.values()) + list(TESTS.values()):
        pinned(p, m)
    out = {}
    for key, (name, m, _) in REPORTS.items():
        pinned(reports / name, m)
        out[key] = (reports / name).read_text(encoding="utf-8")
    return out


def body(key: str, report: str) -> list[str]:
    lines = report.rstrip("\n").split("\n")
    if lines[0] != REPORTS[key][2] or lines[1] != "":
        sys.exit(f"ABORT: report {key} does not start with its title; nothing written")
    checks = [ln for ln in lines if ln.startswith("check: ")]
    if not checks:
        sys.exit(f"ABORT: report {key} has no check lines; nothing written")
    return [lower(ln) for ln in lines[2:]]


def items_block(items: list, src_flat: str, known: set[str]) -> list[str]:
    L: list[str] = []
    for text, quotes in items:
        for q in quotes:
            if flat(q) not in src_flat:
                sys.exit(f"ABORT: quoted text not in RESULTS.md: {q!r}; nothing written")
        extra = sorted(set(NUM.findall(text)) - known)
        if extra:
            sys.exit(f"ABORT: numbers in an item that neither its report nor RESULTS.md holds: "
                     f"{extra}; "
                     "nothing written")
        L += wrap(text, "- ", "  ")
    return L


def sub(key: str, report: str | None, items: list, read: str, src: str,
        src_report: str = "") -> list[str]:
    src_flat = flat(src)
    known = set(NUM.findall(src)) | (set(NUM.findall(report)) if report else set()) | OWN
    L = ["", SUB[key], ""] + wrap(TASKS[key])
    if report is not None:
        files = [CODE[key], TESTS[key], (Path(REPORTS[key][0]), REPORTS[key][1])]
        L += [""] + wrap("Files (md5): " + ", ".join(f"{p.as_posix()} {m}" for p, m in files)
                         + "; the report is written to benchmark_final/ on the cluster.")
    L += ["", "Corrections:", ""] + items_block(items, src_flat, known)
    if report is not None:
        L += [""] + wrap(f"Report as written by {CODE[key][0].as_posix()}, its title replaced by "
                         "this heading and its headings lowered two levels:")
        L += [""] + body(key, report)
    rep = report if report is not None else src_report
    extra = sorted(set(NUM.findall(read)) - set(NUM.findall(rep)) - OWN)
    if extra:
        sys.exit(f"ABORT: the {key} reading has numbers not in its report: {extra}; nothing written")
    return L + [""] + wrap(read)


def build(src: str, reports: dict[str, str]) -> str:
    L = ["", TOP, ""] + wrap(TOP_INTRO)
    L += sub("B", reports["B"], ITEMS_B, READ_B, src)
    L += sub("C", reports["C"], ITEMS_C, READ_C, src)
    L += sub("S", None, ITEMS_S, READ_S, src + reports["B"], reports["B"])
    L += sub("O", reports["O"], ITEMS_O, READ_O, src)
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="benchmark_final",
                    help="folder holding the three crosscheck_20261208_*_report.md files")
    a = ap.parse_args()
    reports = check_all(Path(a.reports))
    src = TARGET.read_text(encoding="utf-8")
    if TOP in src:
        print("skip (already applied): 15")
        print("md5", md5b(TARGET.read_bytes()), TARGET)
        return
    if md5b(src.encode()) != PRE:
        sys.exit(f"ABORT: RESULTS.md is not {PRE}; nothing written")
    heads = [ln for ln in src.split("\n") if ln.startswith("### 14.")]
    if not heads or heads[-1] != LAST or src.count(LAST) != 1 or not src.endswith("\n"):
        sys.exit("ABORT: RESULTS.md does not end with 14.10; nothing written")
    out = src + build(src, reports)
    if chr(0x2014) in out:
        sys.exit("ABORT: an em dash in the new text; nothing written")
    TARGET.write_text(out, encoding="utf-8")
    print("ok: 15")
    print("md5", md5b(TARGET.read_bytes()), TARGET)


if __name__ == "__main__":
    main()
