# C4 amendment 2: inputs, precision, intervals and the D3 rule for the analysis

Amends docs/paperB_c4_lr_sweep_design.md (commit 7c12550) and amendment 1 (commit a77d781).
Written on 2026-12-07, after the 294 C4 runs finished and before any C4 analysis code exists. What
was seen of the runs: job states, and per log the presence of a test AUC line, the count of epoch
lines, finite values and no traceback (294 of 294 pass). No C4 test or validation AUC has been
read, aggregated or compared with anything.

## Why

Writing the analysis showed four points the design leaves open or cannot meet as written:
(1) the design asks the script to reproduce the recorded 14.2 values, but the interval it names
(regret_compute.boot_ci, 10,000 resamples) is not the one 14.2 used, so the recorded intervals
cannot be reproduced with it; (2) the estimator scores and the precision of each AUC are not
named; (3) the D3 rule of 14.3 needs a learner-level bootstrap interval and "best ahead on 5 of 6
seeds", while a tuned value rests on 3 seeds and no learner bootstrap exists for the C4 runs;
(4) a validation tie between 3e-4 and 3e-3 is not resolved.

## Changes

1. Values and precision. C4 runs: test AUC is the 4 dp "test AUC" line of the run's log; the
   best-epoch validation AUC is the largest of its 20 epoch val_AUC lines (4 dp). 1e-3 runs: test
   AUC is the executions.tsv (92a3e5250b50727f911fe6f09d4b225b) per-seed value, as in the gold;
   validation AUC is the largest of the 20 epoch values in benchmark_final/early_ft_epochs.tsv
   (602d8f8e997384835453edcc45e8e6da), whose test AUC must equal executions for every run or the
   script aborts (as in C1). Means are taken in Decimal over the values as stored and rounded
   once for display. The mix of 4 dp and full-precision test values is stated in the report (at
   most 0.00005 per value). The report also states the GPU type of the reused 1e-3 runs if
   executions.tsv records it, and says so if it does not.
2. Tuned rate ties. The rate with the highest three-seed mean validation AUC wins; a tie that
   includes 1e-3 goes to 1e-3, and a tie between 3e-4 and 3e-3 alone goes to 3e-4.
3. Estimator scores (outcome 3). The final layer of tg1_layerdiag7_kt_<target>.jsonl for H-score
   and LogME, the files and md5s of C1 (analysis/paperB_c1_skill_table.py), which reproduce 12.3.
   Frozen side: the per-target H-score and LogME rank correlations with the frozen gold in
   benchmark_final/frozen_gold_cells.tsv (46008bbac2b0e3fba6b62b7f52359d73; frozen_linear,
   lambda 1e-4), unchanged under any fine-tuned gold. Fine-tuned side: per target, the mean over
   estimator seeds 42, 1, 2 of the Spearman correlation with the gold (as
   analysis/frozen_gold_report.py computes it). Reproduction before the gold is replaced, each
   aborting on a difference: the 12.3 values (H-score +0.5221, 11/21, 0.0012; LogME +0.4507,
   10/21, 0.0017); each target's fine-tuned rank correlation equals frozen_gold_cells.tsv; the
   14.2 gap +0.2806 [+0.1412, +0.4388] for both estimators.
4. Intervals (outcome 3, replaces "regret_compute.boot_ci, 10,000 resamples"): the 14.2 path,
   analysis/paperB_stats.summarize (warning_metrics.cluster_ci over targets, 20,000 resamples,
   random.Random(0), with the leave-one-target-out range), on the recorded gold for the
   reproduction and on the tuned gold for the result. The reading rule's interval is this one.
5. Outcome 4, the D3 rule with three seeds. Per failure target (ASSISTments 2017, Algebra 2006),
   under the tuned gold: H-score's picks on seeds 42, 1, 2 and the tuned best source. If the
   picks all equal the tuned best, the target is not a failure under the tuned gold. Otherwise
   the D3 rule is applied to the tuned best against the modal pick, each at its tuned rate, over
   fine-tuning seeds 42, 1, 2: "robust failure" when the learner-level bootstrap interval of the
   test AUC difference (best minus pick) excludes zero and the best is ahead on 3 of 3 seeds
   (5 of 6 scaled to 3 seeds and rounded up); otherwise "near-tie", with the reason, as
   paperB_stats.d3_label words it. The interval uses the method of scripts/split_bootstrap_kt.py
   (the saved best checkpoints re-scored on the test learners, the same learner resample for
   every checkpoint, the statistic the mean over seeds of best minus pick, 2,000 resamples, boot
   seed 0), run as a second job by a new script after the analysis names the pairs, on CPU. Each
   checkpoint must reproduce its test AUC (C4: the log value within 0.00005; 1e-3: executions
   within 0.00005, as split_bootstrap_kt.py checks) or the job aborts. Until that job runs, the
   analysis report lists the pairs and the seed counts and leaves the label open.

## What does not change

Runs, rates, seeds, outcomes 1 and 2, the seed-noise reference (seeds 42, 1, 2 against 3, 4, 5 of
the recorded gold), the reading rule's thresholds, the failed-run rule and every other part of the
design and amendment 1.
