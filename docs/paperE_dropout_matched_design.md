# Paper E: matched dropout grid and cross-task consistency (design)

Written 2026-12-23, before any run or script it governs exists. Harry decided on 2026-12-23 to run
it. Claims and framing for Paper E stay with Prof. Hazra.

## Why

Paper E asks whether pretraining transfers across educational prediction tasks. Knowledge tracing
(KT, RESULTS.md 2.1) and next-skill (2.2) are recorded for three targets, all sources and six seeds.
Dropout is not: three seeds on ASSISTments 2017 (8.1), eight seeds on EdNet with seven disagreeing
copies and one missing value (8.2), and for Junyi one sentence in section 8 with no table. No
section compares the three tasks. This note fixes one deterministic dropout grid on the same
targets, sources and seeds, and the rule for comparing the tasks, before the grid is complete.

## Known before the runs

- KT (2.1), over the 9 target and source pairs: 7 intervals above zero, 1 spanning (ASSIST to
  EdNet), 1 below (ASSIST to Junyi). Next-skill (2.2): 9 of 9 above zero. So at least one pair
  already disagrees between two tasks (ASSIST to Junyi).
- ASSISTments 2017 dropout at K = 5 and 10, seeds 42, 1, 2 (15.13): in-domain below zero at both K;
  Junyi below zero at K = 10.
- EdNet dropout: all recorded values of 8.2. In 15.13 the deterministic runs equaled 30 of 32 of
  them, so most values of the four EdNet cells rerun here can be expected in advance. New there: the
  copies that disagree (except fromassist K = 5 seed 6, rerun in 15.13) and in-domain K = 10 seed 2.
  On the six primary seeds the reused 15.13 values already fix two contrasts: in-domain K = 5
  +0.0568 [-0.0104, +0.1265], 3 of 6 seeds, inconclusive, while the eight-seed reading in 15.13 is
  above zero (+0.0898 [+0.0215, +0.1590], 5 of 8); and Junyi K = 10 +0.1052 [+0.0546, +0.1496], 6 of
  6. The 8.2 values of Junyi K = 5 give -0.0065 [-0.0964, +0.0865]. So by outcome 2 the EdNet
  in-domain pair is "not settled" in advance and the Junyi to EdNet pair very likely is; ASSIST to
  EdNet is not expected to settle either.
- Junyi dropout, from the recorded runs' W&B test AUCs (seeds 42, 1, 2, without determinism flags;
  only the in-domain row is in RESULTS.md, section 8):

| source | K = 5, minus scratch | K = 10, minus scratch |
|---|---|---|
| in-domain | +0.0371 [+0.0335, +0.0440], 3 of 3 | +0.0389 [+0.0325, +0.0428], 3 of 3 |
| EdNet | -0.0002 [-0.0327, +0.0186], 2 of 3 | +0.0129 [+0.0065, +0.0248], 3 of 3 |
| ASSIST | +0.0038 [+0.0025, +0.0057], 3 of 3 | +0.0061 [+0.0022, +0.0095], 3 of 3 |

- Next-skill top-1 and macro-top-1 at N = 3000: the 72 runs behind 2.2 logged both, and RESULTS.md
  records neither. The values of four runs of one condition were seen while writing this note; no
  contrast was computed.

## Runs

scripts/downstream_edubert_det.py (a3590ea0f75a23b797d81b51b6ba4f37), which runs
scripts/downstream_edubert.py (c0c5e229037a045ae1e056510f204923) unchanged, on v100-sxm2, with the
command lines of 15.13; Junyi uses the settings of slurm/w6_drop_junyi_k5.sbatch and k10. K = 5 and
10 only: 15.15 found these length-clean on all three datasets. Conditions: scratch, in-domain and
the two foreign sources (full-objective encoders). Primary seeds: 42, 1, 2, 3, 4, 5, as in 2.1 and
2.2. Epochs as recorded: 30 on ASSISTments 2017 and Junyi, 15 on EdNet.

| target | cells | new runs | reused from 15.13 |
|---|---|---|---|
| assist2017 | 4 conditions x 2 K x 6 seeds = 48 | 24 (seeds 3, 4, 5) | 24 (seeds 42, 1, 2) |
| ednet | 4 conditions x 2 K x 8 seeds = 64 | 32 (fromassist k5 and k10, indomain k10, fromjunyi k5) | 32 (the other four cells) |
| junyi | 4 conditions x 2 K x 6 seeds = 48 | 48 | 0 |

New: 104, plus 2 reuse checks = 106 runs. EdNet keeps seeds 6 and 7 because its spread is the
largest; they enter only the secondary EdNet rows. Compute: the timed EdNet runs of 15.13 took about
1 h 10 min each on most nodes (longer on a slow one), so EdNet needs about 39 GPU-hours or more;
Junyi has 0.28 times the EdNet training passes, so about 16 GPU-hours (the recorded runs took 12 to
17 minutes each). Both Unverified.

Reuse check, run first: indomain K = 5 seed 42 on ASSISTments 2017 and fromjunyi K = 10 seed 2 on
EdNet, run again. Each must equal its 15.13 log on the test AUC and every val_AUC line. If either
differs, the 15.13 runs are not reused and all 160 runs are made anew, under an amendment committed
first.

## Outcomes and reading rules (fixed here)

Values are the 4 dp `test AUC` banners, in Decimal, rounded once. Intervals: condition minus scratch
paired by seed, analysis/intervals.py boot_ci, 20,000 resamples, seed 0, 95%, seeds passed in the
order 42, 1, 2, 3, 4, 5 (then 6, 7), with k of n seeds.

1. Dropout gains (primary): 9 pairs x 2 K = 18 contrasts on the six primary seeds, each wholly above
   zero, wholly below zero, or inconclusive. EdNet is also given on its eight seeds (secondary).
2. Cross-task consistency. Each of the 9 pairs gets a sign on each task: + if the interval is wholly
   above zero, - if wholly below, 0 if it spans zero. KT and next-skill signs are read from the
   recorded intervals of 2.1 and 2.2. The dropout sign, on the six primary seeds, is + or - only if
   K = 5 and K = 10 both have it, otherwise 0; needing two intervals makes 0 more likely than on the
   other tasks. A pair is:
   - "same direction" if all three signs are + or all three are -;
   - "opposite" if one task is + and another is -;
   - "not settled" otherwise.
   Reported: the 9 rows with both dropout K shown, and the three counts. No test is run on the
   counts: the pairs share targets and sources.
3. Source scale on dropout. Per target and K, the larger foreign source minus the smaller, by
   training learners (EdNet 353,597, Junyi 49,153, ASSIST 1,366), paired by seed. The KT order of
   2.1 "carries" to a cell if the interval is wholly above zero, is "reversed" if wholly below, and
   is inconclusive otherwise.
4. Source order (descriptive). Per target, the three sources ranked by mean gain on KT, next-skill,
   dropout K = 5 and dropout K = 10, and the number of source pairs (of 3) that two of these order
   the same way.
5. Failed training (descriptive). Per cell, the runs with test AUC at or below 0.5200 (the 15.13
   rule) and the runs whose best validation AUC is at or below 0.5200. Such runs stay in every
   outcome.
6. Same-seed differences between the new Junyi runs and the recorded ones above (descriptive).
7. Next-skill at N = 3000 on top-1 and macro-top-1 (existing runs, no new ones): the 9 pairs,
   condition minus scratch, with the rule of outcome 1, and outcome 2 repeated with the macro-top-1
   sign in place of the macro-OVR one. The primary reading of outcome 2 stays on macro-OVR AUC, the
   metric of 2.2.

A strict count is given beside outcome 1: the contrasts whose interval excludes zero and whose seeds
all share the sign. A run killed by the scheduler or a node is resubmitted; a run that stops on a
script error is listed and its contrasts are not read.

## Evidence class and limits

Pre-specified once this note is committed before the generator and the analysis exist, with the
known values above. Not new evidence for the reused cells, most EdNet values, or the Junyi values of
seeds 42, 1 and 2. Outcome 7 is retrospective: its runs were finished before this note.

- 18 intervals with no multiplicity correction, on six seeds, where a percentile interval is narrow;
  hence the strict count.
- The cohorts differ by task. Dropout ignores --n_students and trains on the full training split
  (15.13); KT and next-skill use 3,000 learners on EdNet and Junyi. On ASSISTments 2017 all three
  tasks use all 1,366. A disagreement between tasks on EdNet or Junyi can come from the cohort.
- A sign difference between tasks cannot be assigned to the task itself. Besides cohort and epochs,
  dropout reads the first 5 or 10 interactions with bidirectional attention, KT and next-skill up to
  the most recent 512 with causal attention; batch size is 64 for KT and 32 for the others;
  next-skill picks its checkpoint by validation top-1; and only the dropout grid is deterministic.
- On EdNet a positive dropout gain can come from scratch runs that failed to train (4 of 16 in 15.13
  ended at or below 0.5200); outcome 5 is read beside outcome 1.
- Epoch budgets differ by task and target, as recorded.
- Next-skill macro-OVR AUC is near its ceiling on two targets (2.2), hence outcome 7.
- The dropout label is the bottom quartile of total interactions (15.15), a proxy for dropping out.
- Nothing here explains a negative gain or a failed run. Four other datasets have no dropout or
  next-skill runs.

## Files to be written after this note is committed

A generator in slurm/generators/, analysis/paperE_cross_task.py and tests on synthetic logs. The
analysis pins the md5s of the scripts, encoders and data and of the text of RESULTS.md 2.1 and 2.2,
needs exactly one completed log per run with the `deterministic=True` line, and refuses to overwrite
a report. The result goes to a new RESULTS.md 15.x section assigned to Other papers.
