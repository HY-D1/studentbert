# C2: the warning rule against racing at matched compute

Prof. Hazra (task list of 2026-11-30, Paper B, C2): the rule already fine-tunes all candidates for 3
epochs, and Section 7 shows that simply picking the early leader does better. Use the fine-tuning
trajectories already logged to simulate successive halving, Hyperband-style budgets and early-leader
selection offline, and plot regret against GPU-minutes. If racing dominates, say so plainly and
present the rule as a diagnostic: frozen estimators can be trusted when the short race agrees with
them. Her feedback of 2026-12-01 (A4 iii) keeps the warning rule as a contribution only if it
matches or beats successive halving at equal compute. This file fixes the analysis before any code
for it exists. Written on 2026-12-06.

## What is known and what is new

Known (RESULTS.md 12.27, 12.30, 12.31): on the same decisions and with the same compute accounting,
the regret and compute of static H-score, the early leader, the override rule and the rule with
abstention at every budget, and of successive halving with factors 2 and 3; the paired differences
of each from the static choice (12.30). In particular the override rule at epoch 3 against the
early leader at epoch 3 is already printed: 0.0006 and 0.0006 AUC on StudentBERT, 1.61 and 0.97
points on NLP. The verdict rule below is therefore fixed after those point values were seen, and
for the early leader on NLP its outcome can be read from 12.27; it is stated here so that the
verdict follows a written rule, not a reading.

New: Hyperband on a finite candidate pool; the paired differences between the rule and every racing
method at matched compute, with the verdict; the agreement diagnostic; compute in GPU-minutes and
the figure. Evidence class of the result: descriptive and retrospective (no new runs; StudentBERT
is retrospective as in 12.24), with the verdict rule fixed here before the Hyperband and
paired-difference numbers exist. Prior-informed halving (candidates ordered or started by the
frozen score) is Paper C's (12.34) and is not part of C2.

## Decisions, outcomes, compute (unchanged from 12.27)

- StudentBERT: 21 decisions (7 targets by estimator seeds 42, 1, 2), 8 candidates (7 encoders and
  scratch), validation AUC at epochs 1 to 20, six-seed test AUC gold. NLP: 90 decisions (10
  settings at seed sets 42, 1, 2; 3, 4, 5; 6, 7, 8), 7 encoders, validation accuracy at epochs 1 to
  3, published fine-tuned gold. Quick-Tune is left out: it is not a Paper B domain.
- Regret, ties (H-score's order), compute per decision and its hardware notes: as 12.27, loaded by
  analysis/regret_compute.py (imported, pinned by md5, not edited). Compute is reported in
  GPU-minutes (12.27's GPU-hours times 60).

## Methods

1. From 12.27, recomputed and checked: static H-score; early leader, override rule and warning
   with abstention at epochs 1, 2, 3, 5, 10, 20 (StudentBERT) and 1, 2, 3 (NLP); successive halving
   with factors 2 and 3 at the starts of 12.27; on StudentBERT, full fine-tuning by best
   validation.
2. Hyperband (Li et al., 2018), factor eta = 3, maximum resource R epochs: s_max = floor(log_3 R);
   bracket s (s_max down to 0) samples n_s = min(K, ceil((s_max + 1) / (s + 1) x 3^s)) candidates
   uniformly without replacement from the K candidates, trains them at rung epochs r_i = max(1,
   floor(R x 3^(i - s) + 0.5)) for i = 0 to s (duplicates dropped, the last equal to R), and keeps
   max(1, floor(n_s / 3^(i + 1))) after rung i, ranked by validation score at that rung (ties to
   H-score's order). Each bracket ends with one candidate trained to R; the choice is the bracket
   winner with the highest validation score at R (ties to H-score's order). Brackets share no
   training, so a candidate drawn in two brackets is paid for twice; training within a bracket
   continues from the previous rung. Budgets: R = 3, 5, 10, 20 on StudentBERT; R = 3 on NLP. Since
   the draw is random, each decision's regret and compute are their exact expectations over all
   draws (every subset enumerated, each bracket drawn independently).
3. The rule's operating point is the override rule at epoch 3, the budget her C2 text names
   ("fine-tunes all candidates for 3 epochs") and the last epoch NLP has.

## Outcomes

1. Table per domain: every method and setting with mean compute (GPU-minutes), chosen k of N, mean
   regret with a 95% cluster bootstrap interval (targets on StudentBERT, tasks on NLP;
   regret_compute.boot_ci, 10,000 resamples, random.Random(0)), zero-regret count (for Hyperband,
   its expectation), and frontier membership (the 12.27 definition, among methods that choose on
   every decision).
2. Matched compute: the comparators are every racing configuration (early leader, successive
   halving, Hyperband) whose mean compute per decision is at most that of the override rule at
   epoch 3. For each, the paired difference per decision (rule regret minus comparator regret),
   its mean and cluster bootstrap interval. The same table at the rule's other budgets is reported
   as secondary.
3. Agreement diagnostic at each budget k: H-score and the race agree when no other candidate's
   validation score after k epochs is above that of H-score's choice (so the rule raises no
   warning). Reported: agreeing decisions k of N; mean regret of H-score's choice on agreeing and
   on disagreeing decisions; on disagreeing decisions, the early leader's mean regret and the paired
   difference (H-score minus early leader) with its interval.
4. Figure: mean regret against mean GPU-minutes per decision (log axis), one panel per domain, every
   method that chooses on every decision, the frontier joined, the override rule at epoch 3
   marked. Written by the analysis script from its own table.

## Verdict rule (fixed here)

Per domain. The rule matches or beats racing when no comparator of outcome 2 has a lower mean regret
than the override rule at epoch 3 (point values at full precision decide). Otherwise racing
dominates in that domain, and the report names the comparators that beat the rule. Reported
separately, for her A4 (iii): the same verdict restricted to successive halving (factors 2 and 3,
and Hyperband as its multi-bracket form). Each paired interval says whether the difference is
distinguishable from zero; an interval that spans zero is called inconclusive. Several comparators
are checked, so a single dominating comparator with an interval that spans zero is reported as such
and not as a clear loss.

## Reproductions (the script aborts if any fails)

- Every StudentBERT and NLP row of regret_compute.tsv (12.27, d77242c6243450571be358a5661c5ca6):
  method, setting, chosen, compute, regret and interval, equal at full precision (same code path).
- The 12.30 paired differences from static quoted in 12.31 item 5 for successive halving started at
  1 epoch on StudentBERT (-0.0006 [-0.0011, -0.0001]) and the early leader at 3 epochs on NLP
  (-1.59 [-3.21, -0.17]), as printed.
- Hyperband on a hand-checked fixture in the tests (bracket sizes, rungs, expected cost and regret).

## Limitations

The trajectories are one fine-tune per candidate and decision, so a candidate drawn into two
Hyperband brackets repeats the same curve where a real rerun would differ. NLP curves stop at epoch
3, so NLP Hyperband has R = 3 only and its brackets are short. StudentBERT's per-epoch cost is each
run's time spread evenly over epochs, and the scoring jobs' GPU is not recorded (12.27). Seven
targets and five tasks, so every interval is wide.
