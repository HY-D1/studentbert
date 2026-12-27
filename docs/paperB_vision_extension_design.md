# Paper B, additional experiments 1 to 3: wider vision learning rates, three harder targets, follow-up runs

Prof. Hazra (document "Paper B Additional Experiments", 2026-12-27) asks for: 1, one more learning
rate for every vision case whose best rate is at a grid edge; 2, three harder targets
(DermaMNIST-C, FGVC-Aircraft, DTD); 3, LP-FT for models below their frozen reference, the
adaptation runs of 14.18 at changed rates, and a rerun of the dependent analyses. This file fixes
the runs, the rules she left open, the outcomes and the readings before any code or run of them.
Her experiments 4 and 5 are in docs/paperB_seed_noise_and_checks_design.md. Written on 2026-12-27.

## What is known

1. All C6 results (RESULTS.md 14.14) were read, per seed. 52 of the 92 (model, target) cases have
   their best rate at a grid edge. Heterogeneous zoo, H-score gap (rho_frozen minus rho_tuned):
   CIFAR-100 +0.0350, Pets +0.0629, EuroSAT +0.4110, BloodMNIST +1.0879; mean +0.3992, and +0.1696
   without BloodMNIST. Standard zoo: -0.3455, +0.0727, -0.1913, +0.5000.
2. 10 cases have a fine-tuned test accuracy below their frozen reference, 9 of them on Pets.
3. Block and LP-FT runs exist for the heterogeneous zoo on CIFAR-100 and EuroSAT (14.18).
4. No run at an added rate and no result of any kind on the three new targets exists. Sizes read from
   the official files or pages on 2026-12-27: DermaMNIST-C 8,215 training, 573 validation and 1,227 test
   images in 7 classes, 948 of the test images (77.26%) in one class; DTD 40 images per class and split in
   47 classes, so 1,880 per split. The setup step counts all three again.

Evidence class: pre-specified for the new runs and the readings on them, once this file is
committed before their code. The decision to extend the grids and to add targets was made after
14.14 was read. The rerun of older analyses (3c) applies recorded definitions to a new gold.

## Common recipe

scripts/c6_finetune.py (fb6e5c78eaef09be8754e08b8274d887) stays unchanged; a new script imports its
build_model, train and predict. So the network, AdamW, weight decay 0.05, batch 64, 10 epochs, the
schedule, the augmentation, float16 and the BatchNorm momentum are those of C6 (design, protocol and
amendment docs/paperB_c6_*). Only rates and targets are new. Seeds 42, 1, 2. The 10 epochs are kept
on the smaller targets, so these runs take fewer steps than on CIFAR-100; the report prints the
steps per target.

Gold of a (model, target): the rate with the highest mean validation accuracy over the 3 seeds
(smaller rate on a tie), scored by the mean test accuracy at that rate. The same rule as C6, over
all rates run for that case.

## Experiment 1: rates beyond the edge

Cases and first added rate, from benchmark_final/paperB_c6_vision_gold.tsv
(b5bdd82cc27c71dd81628bf9d213e63d), column edge:

| zoo | best rate now | added | cases | CIFAR-100, Pets, EuroSAT, BloodMNIST |
|---|---|---|---|---|
| standard | 1e-4 | 3e-5 | 21 | 4, 8, 6, 3 |
| standard | 1e-3 | 3e-3 | 5 | 1, 1, 1, 2 |
| heterogeneous | 1e-5 | 3e-6 | 10 | 3, 1, 3, 3 |
| heterogeneous | 1e-4 | 3e-4 | 16 | 4, 5, 5, 2 |

156 runs. The 42 cases outside BloodMNIST go first, then its 10.

Second step: if the added rate becomes the best rate, one more rate in the same direction is run
for that case, 3 seeds: standard 1e-5 or 1e-2, heterogeneous 1e-6 or 1e-3. No case gets a third
added rate. A case whose best rate is then the last one is counted as still at an edge. Cases with an
interior best rate keep their 3 rates, since both neighbours were run.

Outcomes:

1. Per case: best rate, validation and test accuracy before and after.
2. Cases still at an edge, per zoo and target.
3. Per zoo and target, before and after: rho_ref (frozen reference against the gold), and for
   H-score and LogME rho_tuned, gap, top-1 and regret, with the single-seed range; Kendall tau-b
   between the old and the new gold and whether the best model changes.
4. Per zoo: the mean gap over the 4 targets, and over 3 without BloodMNIST, before and after, and the
   paired difference after minus before. Intervals: analysis/intervals.py cluster_ci over the
   targets, 20,000 resamples, random.Random(0), equal-tail 95%.

An interval that spans zero is called inconclusive. The old gold and 14.14 stay as recorded.

## Experiment 2: three harder targets

| order | target | source | split used |
|---|---|---|---|
| 2a | dermamnist_c | DermaMNIST-C at 224 pixels (Abhishek, Jain and Hamarneh, Scientific Data 12:196, 2025), Zenodo record 12739457, dermamnist_corrected_224.npz, md5 84920fb70c83b234c295b6f0d4ae2bc0 | its own train, val, test |
| 2b | aircraft | FGVC-Aircraft 2013b, torchvision FGVCAircraft, annotation level variant (100 classes) | official train, val, test |
| 2c | dtd | DTD r1.0.1, torchvision DTD, partition 1 (archive md5 fff73e5086ae6bdbea199a49dfb8a4c1) | official train1, val1, test1 |

- Splits are used in full. The C6 caps (training 10,000, validation 2,000, test 10,000) are not
  applied to validation and test; if a training split is larger than 10,000 images the C6 cap and its
  stratified draw (seed 0) apply. This differs from C6, where validation was capped.
- Aircraft: the bottom 20 pixel rows of every image hold a copyright banner, which the dataset page
  asks to remove before training and evaluation, and torchvision keeps them. They are cropped from
  every image, in fine-tuning and in feature extraction.
- DermaMNIST-C: the setup step checks with the authors' DermaMNIST-C.csv (md5
  1c54bc9f483e97a9d7dbbde076a45900) that no lesion id is in two splits and that its counts per split and
  class equal those of the npz file. It stops otherwise.
- For all three, the setup step counts images whose file bytes (or pixel array) also occur in another
  split. This is reported; nothing is removed.
- The Zenodo record states CC BY 4.0 and the authors' code page CC BY-NC 4.0 for the image files; both
  allow this use. No image is redistributed.

Frozen side, as in C6 and C7: the same feature extraction (scripts/c6_extract.py functions), plain
H-score, multiclass LogME, the logistic reference (C from 1e-3 to 10 by validation accuracy, smaller
C on a tie), and SFDA, TransRate and GBC from the C7 code and settings. New here: the reference's
validation and test predictions and its folded weights are saved, for resampling and for LP-FT.

Scores that do not exist. With no more training images than independent features the labels can be fitted
exactly: plain H-score is then K - 1 for every such model and LogME has no finite value. This is
expected on DTD for resnet50, resnet101, resnet152 and inception_v3 (1,880 images; their 2,048 features
had full rank on all 4 targets of 14.14). Rule, for every target: a score is not defined for a model if
its code stops, if it is not finite, or, for H-score and LogME, if the centered training features have
rank n - 1. If a score is not defined for one model of a zoo, it is reported as not defined for that zoo
and target, and the target is left out of every mean, interval and test of that score in that zoo. Beside
it, as a secondary row that enters no mean of the main result: H-score and LogME of all 11 standard
models on DTD computed on training plus validation images (3,760), never on test images. The
heterogeneous zoo has 768 or 1,024 features and is not affected.

Fine-tuning: 23 models, 3 seeds, four rates. Standard 3e-5, 1e-4, 3e-4, 1e-3; heterogeneous 1e-5,
3e-5, 1e-4, 3e-4. 276 runs per target, 828 in all, run in the order 2a, 2b, 2c.

Edge rule: a case whose best rate is at an edge of its four gets one more rate in that direction, and a
second one if the added rate wins, as in Experiment 1: standard 1e-5 then 3e-6, or 3e-3 then 1e-2;
heterogeneous 3e-6 then 1e-6, or 1e-3 then 3e-3.

Outcomes, per zoo and target:

1. Best rates, steps, cases at an edge, cases below the frozen reference.
2. rho_ref; for each of the 5 estimators rho_frozen, rho_tuned, gap, top-1 and regret, with the
   single-seed range. If models tie at rank 1 of a score, top-1 and regret are averaged over the tied
   models.
3. Seed spread against model spread (spread() of analysis/paperB_c6_posthoc.py: the sample SD over the
   3 seeds, and the population SD of the mean golds across models). The reliability R is in the other
   design.
4. DermaMNIST-C only, secondary: outcome 2 with balanced accuracy (mean recall over the classes) in
   place of accuracy, for the reference and the gold, at the rate already chosen by accuracy. Accuracy
   stays the main metric.
5. Per zoo, mean gap of H-score and LogME over all 7 targets, and over the 6 without BloodMNIST, on
   the gold after Experiment 1, with cluster_ci intervals and the leave-one-target-out range.
6. DermaMNIST-C and Aircraft side by side. Two targets differ in more than domain shift, so this is
   descriptive and supports no statement on what causes a gap.

H1 and H2 of the C6 design stay on its 4 targets.

Reading (Prof. Hazra's rule for January 6, fixed here before the runs). For H-score in the
heterogeneous zoo, on the mean gold: (a) the gap is positive on at least 2 of the 3 new targets; (b)
the 95% interval of the mean gap over all targets without BloodMNIST is above zero. The report says for
(a) and (b) whether each is met. A new target is finished when its four-rate runs, its edge steps and its
frozen side are complete and none of its cases waits for an amendment. Unfinished targets enter neither
(a) nor (b). If only two new targets are finished, (a) needs both; with fewer than two, (a) is not met. An
old target whose Experiment 1 runs are not complete enters (b) with its recorded gold, and the report says
so. Beside it, not
part of the rule: the number of targets with a positive gap, the leave-one-target-out range and the k of
3 single-seed golds. Reason: when every target's gap is positive, a bootstrap over targets cannot reach
zero, whatever the size of the gaps.

## Experiment 3: follow-up runs

3a, LP-FT check. A case is on the list if its mean gold is below its frozen reference test accuracy,
after Experiment 1 for the old targets and after the edge rule for the new ones. LP-FT starts from the
folded frozen readout and uses the case's gold rate, seeds 42, 1, 2, as in
docs/paperB_c5_vision_amendment1.md, now for both zoos and all targets. For the old targets the readout
is refitted and accepted by the 2-image rule of 5e in the other design, in place of the exact match of
that amendment, because refits have missed by one image on some nodes (14.18); for the new targets the
saved weights are used. At most 30 new runs: first the
old targets, then 2a, 2b, 2c, and within each the largest deficit first. Cases beyond the cap are
listed as not run. Runs of 14.18 at the same rate are reused. Reported: reference, fine-tuned and LP-FT
accuracy per case, how many cases LP-FT brings to the reference or above, and, as a check only, the
H-score and LogME gaps with the LP-FT value in place of the gold for the cases that were run. Normal
fine-tuning stays the main result.

3b, adaptation runs. For each heterogeneous case on CIFAR-100 or EuroSAT whose gold rate changes in
Experiment 1, the block and LP-FT runs of 14.18 are repeated at the new rate, 3 seeds (at most 90
runs: 15 edge cases, 2 regimes). Runs at an unchanged rate are reused. Outcomes and direction counts
as in 14.18.

3c, dependent analyses. The outcomes of 14.14, 14.15, 14.18, 14.19 and 14.20 are recomputed on the new
gold with the recorded definitions, in new scripts and new RESULTS.md sections. Each script first
reproduces the recorded numbers from the old gold and stops if one differs. 14.19 adds parc_scaled
(15.18) next to the recorded PARC. The old sections stay.

## Gates, failures and jobs

- Rerun check, before Experiment 1 is launched: seed 42 at the recorded gold rate for resnet152,
  mnasnet1_0, vit_base_patch14_dinov2.lvd142m and convnext_base.fb_in1k (the C6 pilot models) on
  CIFAR-100 and Pets, 8 runs of the new training script in their own folder. C6 did not make GPU kernels deterministic, so equal
  values are not expected. Pass: the mean of the 8 differences (rerun minus recorded) is at most 0.5
  accuracy points in absolute value on test and at most 1.0 on validation. The median seed SD in C6 is
  0.17 to 0.28 test points on these targets, so 0.5 is about three standard errors or more. It finds a
  shift between the two campaigns, not the noise of one run. All 16 differences are printed.
- Pilot per new target: the same 4 models, seed 42, their 4 rates (16 runs, part of the campaign).
  Pass: every run finished, with finite losses, the expected number of steps and labels equal to the
  splits file. The gate prints no accuracy.
- If a gate fails, that experiment waits for an amendment; the others go on.
- A run stopped by an error, a node fault or a timeout is resubmitted once. If it fails again it is
  listed, and its case waits for an amendment. A run that finishes with a poor or chance-level accuracy
  is a result and stays.
- One job per (target, model, rate) with its 3 seeds on one GPU, as in C6. GPU order: Experiment 1,
  2a, 2b, 2c, then 3; edge steps run as soon as their target is complete.
- Every record carries the md5 of the script and of its predictions; the analysis recomputes each
  accuracy from the saved predictions. It is given the list of finished targets and stops on a missing,
  extra or inconsistent record in them.

| part | runs | GPU-hours at 0.083 per run (C6 average) |
|---|---|---|
| rerun check | 8 | 1 |
| Experiment 1, first step | 156 | 13 |
| Experiment 2, four rates | 828 | 69 at most (smaller training sets) |
| second and edge steps | not known before the runs | |
| Experiment 3 | at most 120 | 10 |

New files only; no recorded script or design is edited. Each script has tests on synthetic fixtures, at
least one per rule above.

## Limits

- The extension follows one direction per case, so a case could still have a better rate inside its
  grid; steps are a factor of about 3.
- Rate choice and gold use the same 3 seeds, on different images (validation and test).
- At most 7 targets, so intervals over targets are wide, and the new targets were chosen to be hard, not
  drawn at random.
- 10 epochs on small training sets may undertrain some models; the frozen-reference count shows where.
- convnextv2_base.fcmae is unstable on CIFAR-100 (11.06, 6.23, 77.65). It stays in; results without it
  are in the other design.
- PED and LEAD are not run on the new targets (not asked for).
