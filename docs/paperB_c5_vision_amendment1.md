# C5 amendment 1: the vision subset

The C5 design (docs/paperB_c5_adaptation_regimes_design.md, committed in 318cda0 before any C5
code or run) fixes the vision subset: the 12-model heterogeneous zoo of C6 on CIFAR-100 and
EuroSAT; P is the C6 frozen logistic reference, F the C6 gold, B the last block (the last ViT
block or the last ConvNeXt stage) plus a new head, LP-FT a head started from the C6 logistic
readout (standardization folded into the linear layer) followed by full fine-tuning; B and LP-FT
use the C6 recipe at the learning rate C6 chose for F on that (model, target), seeds 42, 1, 2;
vision is reported per target as a direction count, descriptive. This file fixes what that design
leaves open, before any C5 vision run. Written on 2026-12-20. The scripts named below were drafted
alongside it and tested only on synthetic fixtures; this file is committed before them.

## What is known when this file is written

Recorded before this file: the C6 golds, chosen rates and frozen side (RESULTS.md 14.14; per-seed
golds in benchmark_final/paperB_c6_vision_gold.tsv, md5 b5bdd82cc27c71dd81628bf9d213e63d) and
the C5 knowledge-tracing result (14.16). So the F regime and the frozen side of every vision
outcome are known; the B and LP-FT golds are new. The regimes and the reading stay pre-specified
by the C5 design; the implementation choices below are fixed here, after 14.14 and 14.16 and
before any B or LP-FT run.

## Inputs (all pinned by md5 in the scripts)

- C6 data /projects/algl/dai.hany/c6_data and splits benchmark_final/c6_setup_splits.tsv
  (e5f3a03e7623c69f58e21bcab84ea87a), read through scripts/c6_extract.py.
- C6 features /projects/algl/dai.hany/c6_features/<target>/<model>.npz, each checked against its
  extract_log.jsonl md5.
- C6 frozen side benchmark_final/c6_frozen_hetero_cifar100.tsv
  (f7d4074df8557e8a090776718d64b23b) and c6_frozen_hetero_eurosat.tsv
  (2034d18e144a23cd6bcae116e5b4922d): ref_C, the reference accuracies, H-score and LogME.
- C6 gold table benchmark_final/paperB_c6_vision_gold.tsv (above): the rate per (model, target).
- C6 run records /projects/algl/dai.hany/c6_runs (828 runs) for F; the analysis rebuilds the
  gold from them with analysis/paperB_c6_vision.py gold_cell().

## Recipe

- scripts/c6_finetune.py is imported unchanged (md5 fb6e5c78eaef09be8754e08b8274d887):
  build_model (the C6 backbone, input size and preprocessing, a new linear head), train (AdamW,
  weight decay 0.05, batch 64, 10 epochs, cosine schedule with 1 warmup epoch, random resized crop
  0.5 to 1, horizontal flip, float16 autocast with a gradient scaler) and predict. The final epoch
  is evaluated on validation and test, as in C6. set_seed(seed) runs before the model is built.
- Learning rate: the rate of the C6 gold for that (model, target), read from the gold table. The
  analysis re-derives it from the 828 C6 records and stops if any B or LP-FT record used another.
- Frozen tensors have requires_grad False. train() hands every parameter to AdamW, which skips a
  parameter without a gradient (no update, no weight decay). After training the script checks
  that every frozen tensor is bit-identical to its value before training and stops if not.

## B: which tensors train

- The new linear head, the last block (timm `blocks[-1]` in the 7 ViT-B models, 12 blocks each;
  `stages[-1]` in the 5 ConvNeXt-B models, 4 stages each) and every backbone parameter registered
  after it: the final norm, fc_norm and the ConvNeXt head norm, whatever the model holds. These act
  only on the last block's output, so B adapts everything from the last block to the logits.
- The script stops if a model has neither `blocks` nor `stages`, or if a trainable backbone
  parameter belongs to an earlier block or stage. Each run records the number of trainable
  parameters and the trainable name prefixes for the audit.
- Each run records the model's BatchNorm layer count (build_model's bn_layers; none is expected
  in these 12 models, so frozen layers would keep no running statistics) and the dropout and drop
  path rates above zero that the model holds (C6 used timm's defaults).

## LP-FT: the starting head

- A CPU step refits the C6 frozen reference for each (model, target): StandardScaler on the
  training features, sklearn LogisticRegression(C = ref_C from the frozen table, max_iter 2000),
  the calls of scripts/c6_score.py reference(). It stops unless the refit's validation and test
  accuracies equal ref_val_acc_pts and ref_test_acc_pts exactly.
- Folding: W = coef / scale (per feature), b = intercept minus W times mean. The step checks
  that W x + b (computed in float64) equals the sklearn decision function on the validation
  features, with a largest difference of at most 1e-4 of the largest absolute decision value
  (the features are float32; a wrong fold differs by order 1), and writes W and b to one file per
  (model, target) with an md5 log.
- The training step loads W and b into the head (after checking the md5), records the network's
  validation accuracy before training (eval transform, float16), and stops if it differs from
  ref_val_acc_pts by more than 1 accuracy point (a wrong fold gives near-chance accuracy; half
  precision and the GPU account for small differences). Then all tensors train with the recipe
  above. There is no separate probe-training stage: the readout is the probe.

## Outcomes and reading (as the C5 design, made explicit)

- Golds per (model, target): P = the C6 frozen reference test accuracy; F = the C6 gold (mean
  test accuracy over seeds 42, 1, 2 at the chosen rate); B and LP-FT = the mean test accuracy over
  seeds 42, 1, 2 (one rate, no selection). Single-seed golds: seed s.
- Per target and regime, with analysis/paperB_c6_vision.py outcomes() unchanged: shift (Spearman
  between the frozen reference and the regime's gold), per estimator (H-score, LogME) rho_tuned,
  gap = rho_frozen minus rho_tuned, top-1 and regret against the regime's gold.
- Direction counts (descriptive, the C5 design's vision rule): for the shift (predicted lower)
  and each gap (predicted higher), B minus P and F minus B in the predicted direction on k of 2
  targets on the mean gold, and on k of 3 single-seed golds per target. F minus LP-FT and LP-FT
  minus P are reported without a prediction.
- Descriptive: mean test accuracy by regime per target, and per target whether each regime's best
  candidate differs from F's.
- Reproduction gate: the F rows must reproduce 14.14 (hetero CIFAR-100 rho_ref 0.8741, EuroSAT
  0.7123; gaps H-score +0.0350 and +0.4110, LogME -0.0140 and +0.3516, rounded to 4 places); the
  analysis stops otherwise.

## Code

- scripts/c5_vision.py: step `readout` (CPU, the 24 refits and folds) and step `train` (one
  regime, GPU; runs written to <out>/<regime>/<target>/<model>/seed<s>.json and .npz, skipped
  when present). It pins the C5 design, this file, c6_finetune, c6_extract and c6_score by md5,
  and the splits, frozen tables and gold table.
- slurm/generators/gen_c5_vision.sh: one job per (regime, target, model) with the 3 seeds (48
  jobs), drip-submitted as the C6 gold was.
- analysis/paperB_c5_vision.py: the outcomes, directions and checks above; it pins this file,
  scripts/c5_vision.py (whose md5 every run record must carry) and analysis/paperB_c6_vision.py,
  and stops on any missing, extra or inconsistent record.
- Tests on synthetic fixtures: tests/test_c5_vision.py, tests/test_c5_vision_generator.py,
  tests/test_paperB_c5_vision.py. The F reproduction gate was checked on the Mac from the
  recorded gold and frozen tables (no new data); it reproduces the six 14.14 values above.

## Runs, pilot and recording

- 12 models x 2 targets x 2 regimes x 3 seeds = 144 GPU runs, plus 24 CPU readout fits (one CPU
  job before the pilot).
- Pilot: seed 42, B and LP-FT, vit_base_patch16_224.augreg_in21k_ft_in1k and convnext_base.fb_in1k,
  CIFAR-100 (4 runs) to measure time and check the trainable sets and the LP-FT start accuracy.
  Pilot runs count as main runs if nothing changes. If the pilot projects more than 40 GPU-hours,
  the seeds become 42 and 1 through an amendment before launch.
- Recorded as the next free RESULTS.md 14.N section, assigned to Paper B.

## Limitations

- P on vision is the frozen reference itself, so its shift correlation is 1 and its gaps are 0 by
  construction; the B minus P shift direction holds unless B's ranking equals the reference's.
  This follows from the C5 design (no new probe runs) and is known before any run.
- B and LP-FT use F's rate; shallower regimes might prefer another rate.
- B includes the norms after the last block; freezing them is another reasonable choice, not run.
- convnextv2_base.fcmae is unstable under F on CIFAR-100 (single-seed golds 11.06, 6.23 and 77.65
  in the gold table); it stays in, as in C6.
- Two targets, descriptive only; no interval is computed.
