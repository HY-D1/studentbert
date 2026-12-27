# Paper B, additional experiments 4 and 5: checks on recorded results and the seed-noise test

Prof. Hazra (document "Paper B Additional Experiments", 2026-12-27) asks for four checks on existing
results (4a to 4d) and a test of whether the frozen-to-fine-tuned gap is larger than seed noise alone
would give (5a to 5e). CPU only. This file fixes the data, the formulas, the rules she left open and
the readings before their code exists. The vision runs are in docs/paperB_vision_extension_design.md.
Written on 2026-12-27.

Gap: Spearman correlation of an estimator with frozen performance minus its correlation with
fine-tuned performance, average ranks for ties, as in RESULTS.md 14.2 and 14.14.

## What is known, and evidence class

1. The recorded gaps are known: knowledge tracing +0.2806 for both estimators, NLP +0.4583 (H-score)
   and +0.4440 (LogME) (14.2); vision per target (14.14). All per-seed vision golds were read.
2. No reliability R and no p-value of 5a and 5b was computed on project data, with one exception: a rough
   value of about 0.83 for the heterogeneous zoo on CIFAR-100, from recorded seed SDs.
3. The steps of 5a, 5b and 5d were tried on synthetic data only, before this file, with other code (500
   repeats, 2,000 fake draws): at most 3.4% false alarms without a shift, and 87.8 to 99.8% power at
   correlation 0.5 and reliability 0.9; 10.2 to 22.8% at correlation 0.8 and reliability 0.6. With one of
   12 models at 10 times the seed SD on 0, 1, 2 or 7 of the 7 targets, power at correlation 0.5 was 99.8,
   97.8, 93.2 and 38.2%. Prof. Hazra reports that her own quick trial passed. So a pass of
   5d is expected; 5d is a check of the committed code, not a new finding.
4. The per-target values of 4c are in benchmark_final/frozen_gold_cells.tsv (12.10), and their means were
   read before this file. Leave-one-target-out ranges for vision are in 14.20, and the heterogeneous gaps
   without convnextv2_base.fcmae, on the old gold, in 14.14.

Classes: 5a, 5b, 5c and 5e pre-specified, on golds that were already read except for the new vision runs;
5d pre-specified, after a trial; 4a and 4b descriptive; 4c and 4d retrospective.

## Data for experiment 5

| setting | models M | seeds S | targets | gold | frozen ranking | estimator rankings |
|---|---|---|---|---|---|---|
| knowledge tracing | 7 pretrained sources | 6 | 7 | six-seed gold of 12.3 (executions.tsv) | mean readout test AUC, frozen_linear, L2 1e-4 (12.10) | 3 estimator seeds per target |
| NLP | 7 encoders | 5 | 5 tasks x 2 inputs | published means and SDs (bassignana2022_table2.tsv) | published frozen means | 3 estimator seeds per setting |
| standard zoo | 11 | 3 | all finished targets | gold after docs/paperB_vision_extension_design.md, experiments 1 and 2 | logistic reference | 1 per target |
| heterogeneous zoo | 12 | 3 | the same | the same | the same | the same |

In NLP the unit called a target below is a setting (task and input), 10 in all. The script first
reproduces the recorded gaps of 14.2 from these inputs, and those of 14.14 from the old vision gold
(paperB_c6_vision_gold.tsv, b5bdd82cc27c71dd81628bf9d213e63d), and stops if one differs. It stops if the
models of a target do not share the same seeds. A target on which a score is not defined for a zoo (rule
in the other design, expected for the standard zoo on DTD) enters 5a, but not 5b, 5c, 5e, 4a or 4b for
that score.

## 5a. Reliability of each fine-tuned ranking

Per target, with y the test score of model m and seed s:

1. Subtract from y the average over the models of its seed (not for NLP, which has no per-seed values).
2. MSB = S times the variance of the M model means (divisor M - 1). MSE = the sum of squares left after
   removing model means and seed means, divided by (M - 1)(S - 1). NLP: MSE = the mean of the squared
   published SDs, with M(S - 1) degrees of freedom.
3. R = 1 - MSE / MSB.
4. Lower limit = 1 - F(0.975; M - 1, df of MSE) x MSE / MSB. Upper limit = 1 - F(0.025; M - 1, df of MSE)
   x MSE / MSB.
5. Reliable: R is at least 0.5 and the lower limit is above 0. The rule is not changed after the results.

Her expectation, to be confirmed or not: BloodMNIST fails in both zoos, and the other three C6 targets have
R of about 0.9 or higher.

## 5b. Is the gap larger than seed noise alone would give?

One test per setting and estimator (H-score, LogME): 8 main tests. For each target of a setting:

1. Sort the fine-tuned model means and give them to the models in the order of the frozen ranking. Models
   tied in the frozen ranking get their order at random in each fake draw.
2. Shrink: new value = average + sqrt(max(R, 0)) x (value - average).
3. Add independent normal noise with SD sqrt(MSE / S), and compute the gap of each estimator ranking.
4. Average as in the main table: over targets, and over the 3 estimator seeds for knowledge tracing and NLP,
   which share the fake gold of their target.
5. 2,000 fake draws; each setting and each version below starts a new numpy default_rng(0), and both
   estimators use the same fake golds. p = (1 + the number of fake mean gaps at least as large as the
   real one, within 1e-12) / 2,001.

Reading (hers): p below 0.05, the gap is larger than seed noise alone would give. p of 0.05 or more, the
gap could be seed noise. The second case is not evidence that there is no gap; the report prints the power
of 5d beside it. Holm-adjusted p over the 8 main tests is printed for information and is not part of the
rule.

The main result uses all targets. Reported beside it, none of them replacing it:

- reliable targets only (she notes that this raises false alarms);
- NLP without MNLI mean pooling, where four published SDs repeat the SciERC values (section 13);
- heterogeneous zoo without convnextv2_base.fcmae (CIFAR-100 seeds 11.06, 6.23, 77.65), because 5a and 5b
  assume the same noise for every model;
- both zoos without BloodMNIST;
- standard zoo with DTD added, using its secondary scores on training plus validation images;
- knowledge tracing on the four-rate tuned gold of 14.27 (3 seeds), and NLP on our own runs at 5e-5 of 14.25
  (per-seed values, so with step 1 of 5a), with all six seeds at that rate (42, 1, 2, 3, 4, 5). The gold of
  14.25 is the mean of the first three, so this gap is a new value.

## 5c. Corrected gap (for an appendix only)

For reliable targets, rho_tuned is divided by sqrt(R), limited to between -1 and 1, and the gap is computed
again. A second row divides by the square root of the upper limit of R, a smaller correction, because the
estimate of R is itself noisy (Li and Ni, arXiv 2610.38015, divide by upper confidence bounds). Per setting:
the mean and how many targets enter. No test and no reading.

## 5d. The test on simulated data

Sizes: 7 models and 6 seeds, 7 and 5 (NLP form of 5a), 11 and 3, 12 and 3; 7 targets, 5 for the NLP form;
one estimator ranking per target. Per target, frozen quality f is standard normal; the estimator is 0.8 f
plus noise (correlation 0.8); true fine-tuned quality has variance 1 and correlation 1.0 (no shift), 0.8 or
0.5 with f; each seed's score adds noise of variance S(1 - R)/R, so that the S-seed mean has reliability R =
0.3, 0.6 or 0.9, and a seed effect shared by all models (not in the NLP form). 36 cases, 500 repeats each,
2,000 fake draws per repeat, fixed seeds. The code is the same functions as 5a and 5b.

Pass, part 1: without a shift, p is below 0.05 in at most 7% of repeats in each of the 12 cases. Part 2: with
correlation 0.5 and R 0.9, p is below 0.05 in at least 80% of repeats in each of the 4 sizes. The whole table is
reported, and the version with reliable targets only beside it. For information, no pass rule: 12 models and
3 seeds with one model at 10 times the seed SD on 0, 1 or 2 of the 7 targets.

5d runs and its report is saved before 5b is run on project data. Her rule: if 5d fails, 5b is not used in the
main text and only the table of 5a remains.

## 5e. Resampling the vision test images

1,000 draws, numpy default_rng(0). In each draw and target the test images are drawn with replacement, the
same images for every model, and both the reference accuracy and the fine-tuned accuracy (mean over the 3
seeds at the gold rate) are recomputed; the estimator scores are fixed. Reported: the 2.5 and 97.5
percentiles of the gap per target, and of its mean over targets per zoo (targets fixed, images drawn
independently per target). This covers noise from the test images, not from seeds or from the choice of
targets.

The reference's predictions were not saved for the 4 C6 targets. They are recomputed from the C6 features with
the recorded C and the calls of scripts/c6_score.py. Such refits have differed from the record on some nodes
(14.18), so a refit is accepted if its number of correct images differs by at most 2 on validation and on test;
every difference is listed, and a larger one stops the step. The draw then uses the refit's own predictions.

## Experiment 4

4a. Both zoos, H-score and LogME, on the final gold: the mean gap leaving out one target at a time, then one
model at a time (all correlations recomputed on the remaining models). Smallest and largest value, which target
or model gives it, and whether the sign of the mean changes. With and without BloodMNIST.

4b. Standard zoo: rank the 11 models by the ImageNet-1K top-1 accuracy that torchvision 0.20.1 publishes for
their IMAGENET1K_V1 weights (weights.meta), saved as a pinned table. Second fixed ranking: the one of Singh
et al. (arXiv 2510.06448, section 5.2), by model size and family: resnet152, densenet201, resnet101,
densenet169, resnet50, densenet121, resnet34, googlenet, inception_v3, mobilenet_v2, mnasnet1_0. Per target
and fixed ranking: its correlation with the frozen reference and with the gold, the gap, top-1 and regret,
beside H-score and LogME; the paired difference in rho_tuned against each of the two, mean over targets with
a cluster_ci interval (20,000 resamples, random.Random(0)).

4c. Knowledge tracing, next-skill readout (frozen_linear_skillbias) as the frozen reference: gap per target and
mean for H-score and LogME, with cluster_ci over the 7 targets and the leave-one-target-out range. L2 1e-4
first, as in the main readout; 1e-2 as sensitivity.

4d. PARC: a table for knowledge tracing and NLP with the corrected scores of 15.18 (parc_scaled) in place of the
recorded ones (12.21): rho_frozen, rho_tuned, gap, top-1 and regret, with intervals over targets or tasks. The
recorded scores stay in 12.21. On vision, parc_scaled enters the rerun of 14.19.

An interval that spans zero is called inconclusive.

## Code and recording

One module for 5a to 5d, one script for 5e, one for experiment 4, each with tests on synthetic fixtures (at
least one per numbered step and rule). Inputs are pinned by md5. 5a and 5b run on knowledge tracing and NLP as
soon as 5d is saved, and on vision once the final gold exists, with the same committed code. New RESULTS.md
sections in Paper B, one per experiment.

## Limits

- Equal seed noise for every model within a target is assumed.
- The frozen ranking is treated as free of noise. In NLP the published frozen results have their own seed SD;
  on vision 5e covers its test-image noise.
- The noise of the rate choice on validation is not modeled.
- Spearman is computed on 7 to 12 models, so single-target gaps are coarse.
- NLP settings of one task share data, but the fake draws treat them as independent.
