# Paper B statistics amendment: D1 to D5 on the new results (vision, learning-rate sweep, regimes)

Her task list (2026-11-30, section D): write D1 to D6 as reusable scripts and rerun them on the new
results (vision benchmark, learning-rate sweep, adaptation regimes) as they arrive.
docs/paperB_stats_design.md (commit 5c09bde) fixed D1 to D5 for knowledge tracing (KT) and NLP;
analysis/paperB_stats.py (recorded in RESULTS.md 14.1 to 14.7) is pinned and is not changed. This
file fixes, before any code for it exists, which of D1 to D5 apply to which new result and how.
Written on 2026-12-20. A new script, analysis/paperB_stats_new.py, computes it.

## What is known when this file is written

The new results are recorded: C4 tuned gold (14.11), C6 vision benchmark (14.14), C5 regimes on KT
(14.16) and on the vision subset (14.18). Their picks, regrets, rank correlations and, for C4 and
C5 on KT, target-level intervals are recorded. 14.14 (post-hoc diagnostic 2) compares the mean seed
SD of the C6 golds with their spread across models. New here: each failure's regret relative to its
own seed SD (D1) on these results, and target-level intervals for the C6 headline numbers (D2).
Only the header lines of the input files below were read while writing this file.

## Scope, task by task

- D1 (practical significance): applied to C6, the C4 tuned gold and the four C5 KT regimes.
- D2 (target-level intervals): applied to C6. C4 (14.11 Outcome 3) and C5 on KT (14.16 Outcomes 1
  to 3) already report cluster-bootstrap intervals over the 7 targets with the leave-one-target-out
  range, by the same method; they are not recomputed.
- D3 (which failure target is robust): 14.11 Outcome 4 already applies the D3 rule to the tuned
  gold. The D1 rows of the C4 tuned gold for ASSISTments 2017 and Algebra 2006 are printed next to
  it; no new label.
- D4 and D5 (warning signal, short proxy): their inputs (NLP early fine-tunes, KT trajectories and
  proxies) are unchanged by the new results, so their recorded values stand; not rerun.
- Not covered: C5 on the vision subset (its per-model per-seed golds of P, B and LP-FT sit in the
  C5 run and readout folders and are not in a pinned table; 2 targets) and the C7 estimators
  (D1 is defined for H-score and LogME). Either can be added by a later amendment.

## Inputs (pinned by md5; the script stops on a mismatch)

| file | md5 | recorded in | used for |
|---|---|---|---|
| benchmark_final/paperB_c6_vision_gold.tsv | b5bdd82cc27c71dd81628bf9d213e63d | 14.14 | C6 golds, mean and per seed |
| benchmark_final/paperB_c6_vision.tsv | 3428cf54656de1aa72feeb2f663dfbcf | 14.14 | C6 picks, regrets, rank correlations |
| c4_lr_sweep_values.tsv | 65b306fe583090d1ee44b51dddacf2db | 14.11 | C4 per-seed test AUC at the tuned rate |
| c4_lr_sweep_rankings.tsv | d6063f00aa8b2e056a9a70e396158a79 | 14.11 | KT picks per estimator seed |
| paperB_c5_regimes_runs.tsv | e55d2043b94e98bc3f867908a12ee7c9 | 14.16 | C5 KT per-seed test AUC per regime |
| paperB_c5_regimes_targets.tsv | 52fb5e5c7cbc1143381e7d0b97a2ac63 | 14.16 | C5 KT recorded regrets (check) |

## D1 on the new results

As in the design's D1, for every ranking with nonzero regret, per estimator (H-score, LogME):

- regret = gold of the best candidate minus gold of the pick (best and pick as recorded: the pick
  is the candidate with the highest estimator score, the best the one with the highest gold);
- seed SD = the pooled sample SD (n - 1) of the per-seed values of the pick and of the best,
  sqrt((s_pick^2 + s_best^2) / 2); secondary: the sample SD of the per-seed paired differences
  (best minus pick, seeds matched by seed number) and the number of seeds on which the best beats
  the pick;
- ratio = regret / seed SD; a failure below 1 is "within one seed SD".

Per result:

- C6: one ranking per zoo, target and estimator (the estimators have no seed): 2 zoos x 4 targets
  x 2 estimators = 16 rankings, plus the frozen reference selector (ref_pick) as a third row per
  zoo and target, labelled as the reference. Gold: gold_mean; per-seed values gold_seed42, 1, 2
  (3 seeds); regret in accuracy points. Picks and regrets are read from paperB_c6_vision.tsv
  (gold = mean rows), and each regret must equal the regret recomputed from the gold file (the
  script stops otherwise; tolerance 1e-9 points, since the two files were summed in different
  code).
- C4 tuned gold: 21 rankings per estimator (7 targets x estimator seeds 42, 1, 2), 7 sources. Gold:
  the mean test AUC over seeds 42, 1, 2 at the source's tuned rate (c4_lr_sweep_values.tsv rows
  whose rate equals tuned_rate); regret in AUC. Picks from c4_lr_sweep_rankings.tsv (gold = tuned);
  each regret there must equal the recomputed one (tolerance 1e-12).
- C5 on KT: the regimes probe, last block, LP-FT and F (seeds 42, 1, 2), 21 rankings per estimator
  each. Gold: the mean test AUC over seeds 42, 1, 2 in paperB_c5_regimes_runs.tsv (F: its rows
  of regime full, copied from executions.tsv, at those seeds); regret in AUC. The pick depends only on the estimator
  scores (paperB_c1_skill_table.judge), so it is the same as in the C4 rankings, whose picks must
  be equal in their recorded and tuned rows (the script stops otherwise). Per regime and target, the
  mean regret over the 3 estimator seeds must equal paperB_c5_regimes_targets.tsv (tolerance 1e-12).

Summary per result, regime, zoo and estimator: rankings, failures, failures below 1 and below 2
seed SDs, mean regret with interval and leave-one-target-out range, mean regret with ties counted
as zero, and the median seed SD over all candidates. Tie margins: 0.001 AUC (KT, as the design);
0.1 accuracy points on vision (the design's NLP margin, the same unit; fixed here). With three seeds
the seed SDs are coarse, and the best can beat the pick on at most 3 seeds; the report says so.

## D2 on C6

Per zoo, for H-score and LogME on the mean gold: mean rank correlation with the fine-tuned gold,
top-1 share and mean regret; mean rank correlation with the frozen reference; the gap as
recorded in 14.14 (columns hscore_gap and logme_gap); and the frozen reference selector's rank correlation, top-1 share and
mean regret. All values per target are read from paperB_c6_vision.tsv (gold = mean). Each number is
given with its unit count (4 targets), interval and leave-one-target-out range. Intervals: cluster
bootstrap over targets with analysis/intervals.py cluster_ci (20,000 resamples, random.Random(0),
equal-tail 95%, RESULTS.md 15.9). With 4 targets there are only 35 distinct resamples, so the
intervals are coarse; an interval that spans zero is called inconclusive.

## Rounding and outputs

Full precision, rounded once, half away from zero: 4 places in AUC and correlations, 2 in points
and ratios. Outputs: <stem>_report.md and <stem>.tsv (long format: task, result, zoo or regime,
estimator, quantity, value, lo, hi, loo_lo, loo_hi, units, rankings). Recorded as the next free
RESULTS.md 14.N section, Paper B. Evidence class: descriptive (every number derives from recorded
results; no rule, threshold or decision changes).

## Limitations

Three seeds per gold on all three results (six on the recorded KT gold of 14.1), so the seed SDs
and the seed counts are coarse. On C6 the shifted targets are near the accuracy ceiling and their
seed SD is comparable to the spread across models (14.14), which lowers the ratios there. Four
targets per zoo make the C6 intervals coarse. The C4 tuned gold mixes the rate with a three-seed
mean (14.11).
