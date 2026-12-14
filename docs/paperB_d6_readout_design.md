# D6 and E2: tuned logistic and MLP frozen readouts on knowledge tracing

Prof. Hazra (task list of 2026-11-30, Paper B): D6, tune the regularization of the frozen readout
and report both logistic and MLP versions, so the reference selector is not a weak probe; E2, the
two domains measure frozen performance differently (knowledge tracing: a logistic readout, 12.10;
NLP: the published results of Bassignana et al. (2022), who trained an MLP head), so if D6 is done,
report the MLP version so both domains have a matching reference. This file fixes the readouts,
the tuning, the outcomes and the reading rule before any D6 code or run exists. Written on
2026-12-14.

## What is known and what is new

Known (recorded): 12.10 fits two readouts on the estimators' own causal features
(scripts/frozen_gold_kt.py): frozen_linear and frozen_linear_skillbias, each at a fixed L2 penalty
of 1e-4 (primary) and 1e-2 (sensitivity); no penalty was tuned and no MLP was fit. 14.9 scores the
frozen_linear 1e-4 reference per estimator seed on the same 21 rankings as H-score and LogME.

New: a frozen_linear readout with the penalty tuned on held-out train learners, an MLP readout
tuned the same way, and the Paper B reference-dependent numbers under each. Evidence class:
pre-specified (this file is committed before any D6 code or run).

## Inputs and features

- The 7 targets, the candidates of 12.10 (the rankings use the same 7 source encoders as 14.9),
  estimator seeds 42, 1, 2, and the features of 12.10: the same learner draw, position cap
  (50,000), vocabulary loading and random start, recomputed by a new script that imports
  scripts/frozen_gold_kt.py and src/estimators/features.py unchanged (neither is edited). Test
  learners: the fixed draw of 12.10 (seed 0, up to 3,000 learners and 200,000 positions).
- Validation for tuning: the train draw's learners are split 80/20 by a seed-0 permutation of the
  draw; the validation positions are the capped train positions of the 20%. Test learners are
  never used for tuning.
- Fine-tuned gold, judging and margins: as 12.3, 12.10 and 14.9 (six-seed Track B N=3000 test AUC,
  evaluate_estimators.annotate and judge, tie margin 0.001 AUC).

## Readouts

- R0, recorded: frozen_linear at L2 1e-4 (12.10). Recomputed only as the reproduction check.
- R1, tuned logistic: frozen_linear (frozen_gold_kt.fit_logistic) with the penalty chosen per
  (target, candidate, seed) from {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1} by validation AUC (a tie
  goes to the larger penalty), then refit on all train positions and scored on the test learners.
- R2, MLP: standardized features (train statistics), two hidden layers of 256 units with ReLU and
  one output logit, so three linear layers (the depth of the head Bassignana et al. report; widths
  and training settings are fixed here, not taken from their paper). Adam, learning rate 1e-3,
  batch 1,024 positions, up to 30 epochs, torch seed equal to the estimator seed, CPU with
  deterministic algorithms. Weight decay from {0, 1e-5, 1e-4, 1e-3} and the epoch count are chosen
  by validation AUC (ties: the larger weight decay, then the fewer epochs), then the model is refit
  on all train positions for the chosen settings and scored on the test learners.
- The skill-bias readout of 12.10 is not part of D6.

## Reproduction before any new number (abort on a difference)

- R0 test AUC per (target, candidate, seed) equals frozen_test_auc of frozen_linear at 1e-4 in the
  seven frozen_gold_kt jsonl files (md5s pinned in 14.9) within 1e-6, and the plain H-score on the
  train features equals their hscore_on_train_features within relative 1e-6.
- From R0, the script reproduces 14.9 Outcome 1 (per-seed reference: rho +0.5289, top-1 15/21,
  regret 0.0011; seed mean: rho +0.5510, top-1 5/7, regret 0.0007) and 14.2 (rho_frozen H-score
  +0.8027, LogME +0.7313; gap +0.2806 for both).

## Outcomes (each for R1 and R2, next to R0)

1. Readout strength: mean frozen test AUC over candidates and seeds per target, the difference
   from R0 with a 95% cluster bootstrap interval over targets and the leave-one-target-out range
   (paperB_stats.summarize, as 14); the penalties and weight decays chosen, counted; the Spearman
   correlation between each readout's seed-mean ranking and R0's per target.
2. Reference selector, as 14.9 Outcome 1: per-seed (21 rankings) and seed-mean (7 rankings) rho,
   top-1, tied and regret against the fine-tuned gold; the per-target picks for each seed.
3. Estimator side, as 14.2: rho_frozen and gap (rho_frozen minus rho_tuned) for H-score and LogME
   with each readout as the frozen reference.
4. F1 on the same rankings, as 14.9 Outcome 4: total, shift and estimation, raw and normalized by
   the random-pick regret.
5. E2: the R2 seed-mean reference (rho, top-1 k/7, regret) next to the NLP reference recorded in
   14.2 and 14.9 (rho +0.5036, top-1 4/10, regret 1.85 points). The NLP reference is a published
   result and is not recomputed.

Intervals that span zero are inconclusive and are called so.

## Reading rule (fixed here)

For each of R1 and R2, three checks:

- Gap: the gap is positive with an interval that excludes zero, for both estimators.
- Shift share: in F1 per ranking, the normalized shift part is at least half of the normalized
  total, for both estimators.
- Robust failure: the reference misses the fine-tuned winner on ASSISTments 2017 for all 3 seeds
  (as R0 does). The Algebra 2006 picks are reported, without a rule (a near-tie, D3).

If all three hold for R1 and R2, the report says the reference-dependent results do not depend on
the weak-probe choice. Otherwise it names each check that fails and the readout. Any change of
wording that follows is Prof. Hazra's.

## Runs and compute

- 7 CPU jobs, one per target (short partition, as the 12.10 jobs), each recomputing the features
  and fitting R0, R1 (7 penalties, then a refit) and R2 (4 weight decays, then a refit). Time per
  job Unverified; the 12.10 records hold the feature extraction times. No GPU.
- Recorded as the next free RESULTS.md 14.N section, assigned to Paper B in
  tools/split_results_by_paper.py.

## Limitations

- R2 matches Bassignana et al.'s head only in depth; its width, optimizer and schedule are ours,
  and their head was trained on NLP features, so E2 compares like readout types, not identical
  ones.
- No logistic readout is fit on the NLP features (E2 asks for the MLP version on knowledge tracing
  only).
- Each readout is tuned per candidate, which is the intent (each model gets its best readout), but
  the tuning uses 80% of the train positions before the refit.
- The readouts are scored on test learners, as 12.10: a gold-side quantity, never an estimator.
- 7 targets; intervals over targets are wide.
