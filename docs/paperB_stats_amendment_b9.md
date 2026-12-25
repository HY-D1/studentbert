# Paper B statistics amendment: D1 on the NLP learning-rate sweep (C4, B9)

Her task list (2026-11-30, section D): write D1 to D6 as reusable scripts and rerun them on the new
results as they arrive. docs/paperB_stats_design.md (276931c150d5bd18d560a5a5dbaa6cc9) fixed D1 for
knowledge tracing and NLP; docs/paperB_stats_amendment_b5.md (2922c7778dbafd46abbd4652ceafbd1b)
applied it to the results of 14.11, 14.14 and 14.16. RESULTS.md 14.25 (C4 on NLP) arrived later.
This file fixes, before any code for it exists, how D1 applies to it. Written on 2026-12-25. No file
named below is changed.

## What is known when this file is written

14.25 is recorded: the per-encoder three-seed means at each rate, the tuned values, the mean regrets
with intervals, and the per-seed values (nlp_lr_sweep_values.tsv), which were read for its reading.
So the regret of a single ranking can be worked out from what is recorded. Not computed so far: any
seed SD, any ratio of regret to seed SD, and any count of failures below a number of seed SDs on
these golds. Also known: of the runs that enter either gold only two are collapsed, roberta-base on
rte cls at 5e-5, seeds 42 and 1 (14.25), so the flag below can fire only for gold (b) on rte cls.

## Scope

- D1 (practical significance) is applied to the two run-based golds of 14.25: (b) this campaign's
  5e-5 three-seed means, and (c) the tuned gold (rate chosen leave-one-seed-out).
- D2 (intervals over the 5 tasks) is already in 14.25, outcome 3. D3 has no NLP counterpart (B9
  design). D4 and D5 use inputs that 14.25 does not change. None is rerun.

## Inputs (pinned by md5; the script stops on a mismatch)

| file | md5 | used for |
|---|---|---|
| benchmark_final/paperB_b9/nlp_lr_sweep_values.tsv | 5378abdb25a8c498b45492f9e25b5e51 | per-seed values, collapsed flag |
| task4_scores.jsonl | 9dfe5d930681ec04d79cb52c149bbc4e | H-score and LogME scores, seeds 42, 1, 2 |

Code reused and pinned: analysis/paperB_b9_nlp_lr_sweep.py (d121f2228f6481774051c6a1d8ab4819: the
means, the leave-one-seed-out choice and its ties), analysis/task4_evaluate.py
(bcb74e0ded1b80212dba8e2a3b9d71b5: the pick, the best and the regret of a ranking, ties at the top
by encoder name), analysis/paperB_stats_new.py (996127d97961d2065f16060c79bf3772: the D1 row and its
summary) and analysis/intervals.py (967f98569941d0c66223244dd6698543).

## D1 rule

30 rankings per estimator and gold: 10 settings (5 tasks x 2 inputs) x estimator seeds 42, 1, 2,
over 7 encoders. For every ranking with nonzero regret:

- regret = gold of the best encoder minus gold of the pick, in accuracy points;
- per-seed values, seeds 42, 1, 2: for (b) the seed's value at 5e-5; for (c) the seed's value at the
  rate chosen for it on the other two seeds. Their mean is the gold;
- seed SD = the pooled sample SD (n - 1) of the per-seed values of the pick and of the best,
  sqrt((s_pick^2 + s_best^2) / 2); secondary: the sample SD of the per-seed paired differences (best
  minus pick, seeds matched by number) and the number of seeds, of 3, on which the best beats the
  pick;
- ratio = regret / seed SD; a failure below 1 is "within one seed SD". If the pooled SD is zero, the
  ratio is not defined: the row is listed and left out of the counts below 1 and below 2;
- a pick whose regret is at most 0.1 points is tied with the best (the design's NLP margin). The
  other half of the design's NLP tie rule, the interval from the published SDs over 5 seeds, is not
  applied to these golds, so the column with ties counted as zero is not comparable with that of
  14.1.

Collapsed runs. A run at or below its majority-class accuracy makes the three values of an encoder
bimodal, so its seed SD is large and the ratio small for a reason other than ordinary seed noise. A
row whose pick or best has such a run among the three values used is flagged, and the counts are
given with and without the flagged rows (as the original design does for the copied published SDs).

Summary per gold and estimator, as in 14.20: rankings, failures, failures below 1 and below 2 seed
SDs, mean regret with its interval and leave-one-task-out range, the same with ties counted as zero,
and the median seed SD over the 70 encoder-settings. Intervals: cluster bootstrap over the 5 tasks,
intervals.py cluster_ci, 20,000 resamples, random.Random(0), equal-tail 95%.

Beside them, copied and not recomputed: the four NLP rows of the 14.1 summary (H-score and LogME,
each with and without the copied-SD rows; published gold, published SD of 5 seeds).

## Checks (the script stops if one fails)

- 840 rows, one per run of the grid, none failed; 630 at seeds 42, 1, 2.
- The mean regret, interval and leave-one-task-out range of both estimators on both golds equal the
  four regret rows of 14.25, outcome 3: (b) H-score 3.72 [0.67, 6.89]; 2.30 to 4.65 and LogME 2.57
  [0.60, 5.10]; 1.33 to 3.21; (c) H-score 3.17 [0.60, 5.74]; 2.25 to 3.96 and LogME 3.56 [0.78,
  6.35]; 2.40 to 4.45.
- The leave-one-seed-out choices equal 14.25: 1.5e-5 178, 5e-5 32, 1.5e-4 0.

## Rounding, outputs and evidence class

Golds and regrets are exact fractions; rounded once, half away from zero, 2 places in points and
ratios. Outputs: a report and a table (one row per failure). Recorded as the next free RESULTS.md
14.N section, Paper B. Evidence class: descriptive (every number derives from recorded results; no
rule, threshold or decision changes).

## Limitations

- Three seeds per gold, so the seed SDs and the seed counts are coarse, and the best can beat the
  pick on at most 3 seeds. The SDs of 14.1 are published ones over 5 seeds of another protocol, so
  the ratios of 14.1 and of this section are not on one scale.
- What a seed changes depends on the task. On agnews, mnli, qnli and airline each seed draws its own
  training sample, and on agnews, mnli and qnli also its validation rows, so the seed SD holds those
  draws; the paired differences remove the part shared by the two encoders. rte keeps both across
  seeds.
- For (c) an encoder's three values can come from different rates, so its seed SD holds the choice
  as well as the seed.
- Seeds 42, 1, 2 are also the estimator seeds, so a ranking's pick and its gold share training
  samples (14.25).
- The two inputs of a task share its data: the independent units are 5 tasks.
