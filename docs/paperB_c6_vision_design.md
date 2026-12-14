# C6: vision benchmark with two zoos and domain-shifted targets

Prof. Hazra (task list of 2026-11-30, Paper B, C6): on a homogeneous supervised zoo, frozen and
fine-tuned rankings may largely agree (her text cites Kornblith et al.: r = 0.99 for fixed features
and 0.96 after fine-tuning), so the standard 11-model zoo alone could show a small gap and read as
a failure to generalize. She asks for (a) the hypothesis written down before running, (b) two zoos,
(c) one or two domain-shifted 2D targets (no 3D medical benchmark), (d) a reduced grid of 3
learning rates and 3 seeds, reusing published per-model results for the standard zoo where
possible. This file fixes the hypothesis, the candidates, the targets, the recipe, the outcomes and
the reading rule before any C6 code or run exists. Written on 2026-12-14.

## Hypothesis (fixed before any run)

- H1, zoo heterogeneity: on the same targets, the frozen-to-fine-tuned shift is larger in the
  heterogeneous zoo than in the standard zoo.
- H2, domain shift: within each zoo, the shift is larger on the domain-shifted targets than on the
  natural targets.
- Expected baseline: on the standard zoo with natural targets, frozen and fine-tuned rankings may
  largely agree. A small shift there is the expected baseline, not evidence against H1 or H2.

## What is known and what is new

Known (descriptive): the Quick-Tune micro results (RESULTS.md 12.25, 12.26) cover a heterogeneous
zoo, but every run draws its hyperparameters at random, so they give no fixed-recipe gold and are
not used here. No vision fine-tuning run exists in this project.

New: everything below. Evidence class: pre-specified (this file is committed before any C6 code or
run). If any script is test-run on real data before this file is committed, the report says so.

## Candidates

- Standard zoo (11, torchvision 0.20.1, weights IMAGENET1K_V1, the weights that existed when the
  zoo was defined): resnet34, resnet50, resnet101, resnet152, densenet121, densenet169,
  densenet201, mnasnet1_0, mobilenet_v2, googlenet, inception_v3. The zoo papers name the MNASNet
  model MNASNet-A1; torchvision's docstring says its class implements the B1 variant. Recorded as
  is.
- Heterogeneous zoo (12, timm 1.0.11; every tag checked to exist on 2026-12-14), 4 supervised, 4
  self-supervised, 4 CLIP-style:
  - ViT-B: vit_base_patch16_224.augreg_in21k_ft_in1k, deit_base_patch16_224.fb_in1k (supervised);
    vit_base_patch16_224.dino, vit_base_patch16_224.mae, vit_base_patch14_dinov2.lvd142m
    (self-supervised); vit_base_patch16_clip_224.openai, vit_base_patch16_clip_224.laion2b (CLIP).
  - ConvNeXt-B: convnext_base.fb_in1k, convnext_base.fb_in22k_ft_in1k (supervised);
    convnextv2_base.fcmae (self-supervised); convnext_base.clip_laion2b,
    convnext_base.clip_laiona (CLIP).
- Input size and normalization: each checkpoint's own preprocessing (torchvision
  weights.transforms(), timm resolve_data_config). Two exceptions to the 224 default, fixed here:
  the DINOv2 model runs at 224 with timm's position-embedding interpolation (its default is 518),
  and the two CLIP ConvNeXt models run at their default 256.

## Targets

- Natural (close to ImageNet): CIFAR-100 and Oxford-IIIT Pets (both in torchvision).
- Domain-shifted 2D: EuroSAT RGB (remote sensing, torchvision) and BloodMNIST (blood-cell
  microscopy, MedMNIST v2, its 224-pixel release). Fallback for BloodMNIST: PathMNIST.
- Dataset access from the compute nodes is Unverified. A setup job (no training) downloads each
  target, writes the splits and prints counts and md5s; a target that fails there is replaced by
  its fallback through an amendment committed before any fine-tuning run.
- Splits, all stratified by class with seed 0: validation is the official validation split where
  one exists (BloodMNIST), otherwise 20% of the official training split, at most 2,000 images;
  training is the rest, at most 10,000 images; test is the official test split, at most 10,000
  images. EuroSAT has no official split: 20% of its images, stratified with seed 0, form its test
  pool first.

## Frozen side

- Features: the pooled penultimate features (timm forward_head with pre_logits, torchvision output
  before the classifier), eval mode, no augmentation, on the training, validation and test images.
  One extraction per (model, target).
- Estimators: plain H-score (src/estimators/hscore.py) and multiclass LogME (as in
  scripts/task4_score.py), on the training features. The training set is fixed, so each (model,
  target) has one score.
- Frozen reference: multinomial logistic regression on standardized features (scaler fit on the
  training set), L2 strength C chosen from {1e-3, 1e-2, 1e-1, 1, 10} by validation accuracy, then
  scored on test. This mirrors the knowledge-tracing reference (RESULTS.md 12.10). An MLP readout
  belongs to D6 and is not part of C6.

## Fine-tuned gold

- Full fine-tuning of all weights with a new linear head; AdamW, weight decay 0.05, batch 64, 10
  epochs, cosine schedule with 1 epoch of linear warmup, random resized crop (scale 0.5 to 1) and
  horizontal flip, float16 autocast with a gradient scaler. No early stopping; the final epoch is
  evaluated on validation and test.
- Learning rates, one grid per zoo: standard {1e-4, 3e-4, 1e-3}; heterogeneous {1e-5, 3e-5,
  1e-4}. Seeds 42, 1, 2.
- Gold per (model, target): the learning rate with the highest mean validation accuracy over the 3
  seeds (a tie goes to the smaller rate); the gold is the mean test accuracy over the 3 seeds at
  that rate, in accuracy points. The rate is chosen on validation and scored on test. Single-seed
  golds (seed s at the chosen rate) are kept for the robustness counts. Rates chosen at a grid edge
  are counted and reported; the grid is not extended.
- Published per-model results are reused for the standard zoo where they exist: the per-model
  fine-tuned accuracies published with this zoo are copied into a pinned TSV (paper, table, page
  for every number, checked against the PDF before the analysis script runs; which paper and which
  targets is Unverified now). They are used for Outcome 5 and for a descriptive standard-zoo table
  on the published natural targets (frozen side only, no fine-tuning). The H1 comparison needs
  both zoos on the same targets with the same recipe, so the standard zoo is also fine-tuned here.

## Outcomes (per zoo and target unless stated)

1. Shift, estimator-free: Spearman correlation between the frozen reference accuracy and the gold
   over the candidates (the "oracle rho" of RESULTS.md 12.10; lower means a larger shift), with
   the reference's top-1 and regret against the gold.
2. Per estimator: rho_frozen (estimator against frozen reference), rho_tuned (against gold),
   gap = rho_frozen minus rho_tuned (as in RESULTS.md 14.2), top-1 and regret against the gold.
3. Hypothesis comparisons. H1: for each of the 4 targets, standard against heterogeneous zoo (4
   shift comparisons; 8 gap comparisons, 2 estimators). H2: within each zoo, each natural target
   against each shifted target (4 shift comparisons and 8 gap comparisons per zoo). Each
   comparison is made on the mean gold and repeated on the 3 single-seed golds ("k of 3 seeds").
4. F1 vision bars (definition of RESULTS.md 14.7): shift part = regret of the frozen reference
   pick; estimation part = estimator regret minus that; both divided by the mean regret of a
   uniformly random pick on the same target.
5. Descriptive: Kendall tau-b between our standard-zoo gold and the published per-model accuracies
   on the targets both cover. Recipes differ, so this is reported, not a gate.

Top-1 means the picked candidate's gold equals the best gold. Correlations use average ranks for
ties (evaluate_estimators.spearman); Kendall tau-b as build_transfer_benchmark.kendall_tau_b.
Rounding as in the project: Decimal, round once, ties half away from zero.

## Reading rule (fixed here; applied to H1 and to H2 in each zoo separately)

A comparison holds if the predicted direction holds on the mean gold and on at least 2 of the 3
single-seed golds.

- "Supported": all 4 shift comparisons hold and at least 6 of the 8 gap comparisons hold.
- "Contradicted": the opposite direction holds, by the same 2-of-3 rule, in all 4 shift
  comparisons.
- "Mixed": anything else, reported with the counts.

With 4 targets and 11 or 12 candidates no interval over targets is informative, so the reading is a
pre-specified direction count, not a significance claim; per-target values are reported with the
single-seed range.

## Runs and compute

- Setup job (data, splits, counts, md5s); feature extraction for 23 models on 4 targets (92
  extractions, CPU or one GPU job each).
- Fine-tuning: (11 + 12) models, 4 targets, 3 rates, 3 seeds = 828 runs, inside her 500 to 1,000.
- Pilot before the launch: seed 42, 3 rates, 2 models per zoo on CIFAR-100 (12 runs), to measure
  time per run and catch failures; pilot runs count as main runs if nothing changes. GPU-hours are
  Unverified (the project's estimate is roughly 100 to 250); if the pilot projects more than 300
  GPU-hours, the training cap drops from 10,000 to 5,000 images through an amendment before
  launch.
- Recorded as the next free RESULTS.md 14.N section, assigned to Paper B in
  tools/split_results_by_paper.py. C7 (other estimators) and E1 (published-result reproduction)
  reuse these features under their own designs.

## Limitations

- Zoo type is not a single controlled variable: the heterogeneous zoo also differs from the
  standard zoo in era, model size and pretraining data. The comparison that would isolate
  heterogeneity, a homogeneous modern zoo (supervised ViT and ConvNeXt only), is not run.
- Domain shift is represented by two datasets and is not measured on a scale.
- One recipe per zoo with 3 learning rates; the gold depends on it (C4 checks this question on
  knowledge tracing). Training caps and 10 epochs are below published recipes.
- DINOv2 runs below its native resolution; the CLIP ConvNeXt models run at 256, the rest at 224 or
  their own size (Inception v3).
- Two checkpoints (MAE, ConvNeXt V2 FCMAE) are licensed CC BY-NC 4.0 (research use only).
- The frozen reference is a logistic readout; an MLP readout is D6's question.
