# Paper B, additional experiment 6: two more seeds for vision

Prof. Hazra (document "Paper B Additional Experiments", 2026-12-27, optional, only after experiments 1 to 5)
asks for two more seeds at the best learning rate only: 23 models x 7 targets x 2 seeds = 322 runs, because
three seeds give only a rough estimate of the noise. Her decision on the vision claim uses three seeds;
afterwards the paper reports the five-seed results, even if they change the picture. This file fixes the runs,
the outcomes and the readings before any code or run of them. Written on 2026-12-29.

## What is known

1. Every three-seed vision result of experiments 1, 2, 4 and 5a to 5c was read before this file, from the
   reports of 2026-12-29 (vision_extension.md 02c445712670fddbcfb95885a8b2f910, vision.md
   d5a79f9dfb9605c328bc92772135b541, 4ab_vision.md 93029b5a3205947467b056258f63ae13). For H-score in the
   heterogeneous zoo her rule is not met in either part: the gap is positive on 1 of the 3 new targets, and
   without BloodMNIST the mean gap is +0.1134 [-0.0384, +0.3622]. In 5b the heterogeneous p is 0.2769 (H-score)
   and 0.1889 (LogME), and 0.0005 for both in the planned row without convnextv2_base.fcmae.
2. After these results were read, two versions of 5b outside its design were computed: without
   convnextv2_base.fcmae and BloodMNIST together (p below 0.05 for H-score and for LogME), and without EuroSAT
   as well (p above 0.05 for both). They are not rows of this design.
3. No run with a fourth or fifth seed exists on vision.

So this is not an independent test: three of the five seeds are the ones already read. Evidence class:
pre-specified follow-up after the three-seed results were read, once this file is committed before its code.

## Runs

- Cases: the 161 rows of vision_extension_gold.tsv (07ecaa327e1340033894ead822caf5d1), each at the rate in its
  column lr. The rate stays the one chosen on the validation accuracy of seeds 42, 1, 2; it is not chosen again
  with the new seeds.
- New seeds: 3 and 4 (14.25 also added seeds from 3 on). 161 x 2 = 322 runs.
- scripts/c6_finetune.py (fb6e5c78eaef09be8754e08b8274d887) and scripts/c6x_finetune.py
  (7e7957c7f1d72d13a67fb0884c47fa5e) stay unchanged. They accept only seeds 42, 1, 2, so a new script allows 3
  and 4 and passes everything else on. Same data, splits, recipe and environment.
- The new runs get their own folder, because the analysis of experiments 1 and 2 stops on any other seed.
- The runs start only after experiments 1 to 5 are finished.
- A run stopped by an error, a node fault or a timeout is sent again once. If it fails again it is listed and
  the outcomes wait for an amendment. A run that finishes with a poor accuracy is a result and stays.
- The outcomes are computed once, after all 322 runs are complete. No accuracy is looked at before.

Five-seed gold of a case: the mean test accuracy over seeds 42, 1, 2, 3, 4 at that rate, computed from the total
number of correct images, so equal totals give equal values.

## Outcomes

Definitions, estimators, frozen reference, tie rules, intervals (cluster_ci over targets, 20,000 resamples,
random.Random(0)) and the rule for scores that are not defined are those of
docs/paperB_vision_extension_design.md with its two amendments and of
docs/paperB_seed_noise_and_checks_design.md. The three-seed value is printed beside every five-seed value. The
script first reproduces the recorded three-seed values and stops if one differs.

1. Runs: per target, the mean and the median over the cases of the new seeds' mean test accuracy minus the
   recorded three-seed mean. No rule; a shift between the campaigns would show here.
2. Per zoo and target: Kendall tau-b between the two golds, best model, cases below the frozen reference, and
   seed spread against model spread.
3. Per zoo and target: rho_ref; for H-score and LogME, and on the new targets also SFDA, TransRate and GBC,
   rho_tuned, gap, top-1 and regret, with the range over the five single-seed golds. The secondary DTD row of the
   standard zoo (scores on training plus validation images) stays secondary.
4. Per zoo, for H-score and LogME: the mean gap over all targets and without BloodMNIST, with interval and
   leave-one-target-out range.
5. 5a, 5b and 5c with S = 5, with the same main tests and the same side rows as for three seeds: reliable
   targets only, without BloodMNIST, without convnextv2_base.fcmae, and the standard zoo with DTD on its
   secondary scores. No row is added. Holm-adjusted p over the 8 main tests, with knowledge tracing and NLP as
   recorded.
6. 4a and 4b on the five-seed gold.

Before outcome 5, the test is checked on simulated data at the new sizes with the functions of 5d: 11 models and
5 seeds, 12 models and 5 seeds, 7 targets, correlations 1.0, 0.8 and 0.5, R 0.3, 0.6 and 0.9, 500 repeats, 2,000
fake draws. Pass, as in 5d: without a shift p is below 0.05 in at most 7% of repeats in each of the 6 cases, and
with correlation 0.5 and R 0.9 in at least 80% in both sizes. If it fails, 5b with five seeds is not used. For
information, 12 models with one model at 10 times the seed SD on 0, 1 or 2 of the 7 targets.

## Readings

- Her decision rule for vision, (a) and (b), stays decided on three seeds. The report prints both parts on the
  five-seed gold too, marked as not the decision.
- The five-seed result is reported whatever it shows and is the one for the paper, as she fixed before the runs.
  If the two differ, both are given and the section says so.
- 5b: p below 0.05, the gap is larger than seed noise alone would give; p of 0.05 or more, the gap could be seed
  noise, which is not evidence that there is no gap. Only the rows with all targets are main results.
- An interval that spans zero is inconclusive.

## Jobs

One job per target and model with its 2 seeds on one GPU: 161 jobs, through the job queue of the campaign, not on
node d1025 (its GPU memory is too small for convnextv2_base.fcmae). About 27 GPU-hours at 0.083 per run, the C6
average.

## Limits

- Three of the five seeds were already read, and this is a second look at the same question. No correction for
  that is applied; both results are printed.
- The rate was chosen on three of the five seeds, by validation accuracy, so these three can be slightly favored
  at that rate; outcome 1 shows the size of any difference.
- More seeds lower the noise of the fine-tuned ranking, not the uncertainty from having 7 targets or fewer, so the
  intervals over targets can stay wide.
- Five seeds still give a rough noise estimate for one unstable model, and the test assumes equal noise for all
  models.
- Experiment 3, the resampling of 5e, balanced accuracy on DermaMNIST-C and the reruns of 14.14, 14.15, 14.18,
  14.19 and 14.20 stay on three seeds. If the paper needs them on five, an amendment adds them.

## Code

One script for the case list and the training call and one for the analysis, each with tests on synthetic
fixtures, at least one per rule above. Inputs are pinned by md5. New files only.
