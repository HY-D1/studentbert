# Paper B B9: C4 learning-rate sweep on the NLP benchmark (design)

Drafted 2026-12-21, completed 2026-12-23, before any B9 code or run. Harry decided on 2026-12-23 to
run it (held on 2026-12-22 until the rerun-gap test of RESULTS.md 15.17 was done). Claims and
framing stay with Prof. Hazra. RESULTS.md line numbers are those of md5
242867eaefbeb209a092d580666848d1.

## Why

Prof. Hazra's task C4 (task list of 2026-11-30): "Learning-rate sweep
for all source-target pairs, not only the failure targets: Use 3 learning rates and report whether
the fine-tuned gold ranking changes. A single fixed recipe is a standard reviewer objection."

The recorded C4 (docs/paperB_c4_lr_sweep_design.md with amendments 1 and 2; RESULTS.md 14.11) covers
knowledge tracing only. Its design says (lines 85 to 86): "NLP is out of scope: its fine-tuned gold
is published results, not runs of ours." This note covers the NLP half: the runs, the outcomes and
the reading rule.

## What is known

1. The Paper B NLP fine-tuned gold is published, not ours: Table 2 of Bassignana et al. (EMNLP
   2022), configs/task4/bassignana2022_table2.tsv (md5 62dee49cdd471e280430885e28d6dd9d), means
   over 5 seeds, micro-F1 in percent (file header, line 3), for 7 encoders x 5 tasks (AG News,
   MNLI, QNLI, RTE, Airline; SciERC excluded, RESULTS.md 13.1) x 2 inputs ([CLS] and mean
   pooling). The published fine-tunes "ran several epochs with early stopping" (RESULTS.md 12.16,
   line 1527). Their recipe is not one we can rerun, so a sweep needs fine-tunes of our own.
2. The Paper B NLP headline numbers on that gold (RESULTS.md 14.2, lines 4206 to 4221; 10
   settings, 30 rankings, 5 task clusters): H-score's rank correlation with the fine-tuned gold
   +0.3429 [+0.1655, +0.6286], top-1 10/30, regret 2.70 [1.04, 4.15] points, frozen-minus-
   fine-tuned gap +0.4583 [+0.2429, +0.6655]; LogME +0.3405 [+0.1643, +0.6083], 13/30, 2.46
   [0.68, 4.37], gap +0.4440 [+0.2524, +0.5643]. RESULTS.md 15.9 lists no NLP cell among the
   intervals it corrects.
3. Our NLP fine-tune is scripts/task4_early_ft.py (md5 9c87a401c955fc90aca772e5c17cbf08, the
   version pinned in RESULTS.md 12.29, 12.31 and 12.33): the encoder fine-tuned in full with a
   linear head, AdamW at a constant learning rate of 5e-5 (default, line 73; no weight decay,
   lines 125 to 126; no scheduler or warmup in the training loop, lines 148 to 161), batch 32
   (line 74), maximum length 256 (line 75), on the estimators' own 10,000-example sample (lines 71
   and 109; RTE's whole training split of 2,490, RESULTS.md 13), validation accuracy after every
   epoch on at most 2,000 validation rows shared by all encoders (lines 38 and 46 to 53), no test
   split (line 12). Line 9 calls 5e-5 and batch 32 the tuned values of Bassignana et al.; not
   checked against the paper here (Unverified).
4. RESULTS.md 12.29 reran all 630 runs (7 encoders x 5 tasks x 2 inputs x seeds 42, 1, 2; 3, 4,
   5; 6, 7, 8) at 5e-5 to 10 epochs (slurm/generators/gen_nlp_ft10_jobs.sh; folders early_ft10,
   early_ft10_fresh and early_ft10_p3 under /projects/algl/dai.hany/task4/) on V100-SXM2: 76.02
   GPU-hours, 25.33 of them for the 210 runs of seeds 42, 1, 2 (line 2924); manifest md5
   b9301dfc082b1e045459546c26521f56. 12.29 took every budget from these runs ("one campaign").
   RESULTS.md records no rank agreement between these runs and the published gold. The nearest
   figure: the early leader at epoch 10 (the candidate with the highest validation score after 10
   epochs, docs/regret_compute_design.md line 43) has mean regret 1.02 points against the
   published gold over 90 decisions (12.29, line 2947), so the encoder that leads our 5e-5 runs is
   not always the published winner.
5. Rerun gap (RESULTS.md 12.33, lines 3357 to 3399): library versions, GPU type and validation
   label shares are the same in all 630 pairs of recorded 3-epoch runs and 10-epoch reruns, yet
   only 142 of 630 pairs are equal at epoch 3 (median gap 0.0050, largest 0.4730, that is 47.30
   accuracy points); 32 pairs differ by more than 0.05, 25 of them on RTE; by encoder, roberta-base
   has 14 and twitter-roberta-base 10. 12.33 reads this as fitting nondeterministic GPU arithmetic
   (the fine-tune sets no determinism flags), without testing it; a change of dataset content is
   not ruled out. RESULTS.md 15.17 tested it on four
   configurations: the recorded script did not repeat itself in 4 of 4 (largest gaps 0.0545 to
   0.2535 over epochs 1 to 3), and the deterministic wrapper did in 4 of 4, at 1.02 times the epoch
   time.
6. scripts/task4_early_ft_det.py (md5 9a6487a5ec294ea2b50b77b6d471fa73, commit c7e91e0) wraps the
   fine-tune: it sets CUBLAS_WORKSPACE_CONFIG to :4096:8, torch.use_deterministic_algorithms(True)
   and deterministic cuDNN (lines 34 to 39); passes every other argument through, --lr and
   --epochs included (lines 30 and 40); refuses an existing output (lines 32 to 33); and adds
   deterministic, cublas_workspace and the training split's dataset fingerprint to the run record
   (lines 41 to 44; empty for Airline, line 19). It ran in 15.17 on
   roberta-base and twitter-roberta-base without a determinism error; the other five encoders are
   Unverified until the pilot.
7. The KT C4 (RESULTS.md 14.11): grid 3e-4, 1e-3, 3e-3 around the recorded 1e-3 (design line
   29); single-rate rankings change on 3 of 7 targets at 3e-4 and 4 of 7 at 3e-3 (lines 5095 to
   5096); the tuned rate is 3e-4 for 30 of 49 sources, 1e-3 for 19, 3e-3 for none (line 5110);
   the tuned ranking changes on 1 of 7 targets (line 5111); the H-score gap on the tuned gold is
   +0.3163 [+0.1259, +0.5272] against +0.2806 [+0.1412, +0.4388] (line 5123), so by its rule the
   fixed recipe is not driving the KT gap. Its limits note that the lower edge was chosen most, so
   "the best rate may lie below the grid" (line 5179).

New: our own NLP fine-tunes at two more rates and again at 5e-5, in one campaign; the NLP
rankings at each rate; a run-based gold with the rate tuned per encoder; and the Paper B NLP
headline numbers recomputed on run-based golds.

## Design

### Pairs

"All source-target pairs" on NLP means every encoder on every task: 7 x 5 = 35 encoder-task
pairs, each with both inputs, so 70 encoder-settings in 10 rankings of 7 encoders. This is the
set behind the NLP rows of RESULTS.md 14.2.

### Learning rates

1.5e-5, 5e-5 and 1.5e-4. As in the KT C4, the recorded rate sits in the middle and the edges are
at the KT grid's ratios (1e-3 / 3e-4 = 10/3 and 3e-3 / 1e-3 = 3; here 5e-5 / 1.5e-5 = 10/3 and
1.5e-4 / 5e-5 = 3), so a tuned choice at either edge shows as such. Only the learning rate
changes; every other setting is the script default. The script holds the rate constant with no
warmup, so 1.5e-4 may collapse some runs to the majority class; such runs are counted and kept
(outcome 4), not removed or rerun.

### Seeds, epochs and the value of a run

- Seeds 42, 1, 2 at every rate, and seeds 3, 4, 5 at 5e-5 only, as the seed-noise reference.
  Seeds 42, 1, 2 are the estimator seeds of task4_scores.jsonl (md5
  9dfe5d930681ec04d79cb52c149bbc4e, RESULTS.md 13.1); seed s fine-tunes on estimator seed s's
  sample (script lines 5 to 6 and 109).
- 10 epochs, as in 12.29.
- Value of a run: validation accuracy after epoch 10 (the run record's epochs[9].val_acc, script
  lines 173 to 175) times 100, in points like the published gold (micro-F1 equals accuracy for
  single-label classification). Epoch 10 is fixed in advance: with no test split, a best-epoch
  value would be chosen on the same rows that score it.
- Exact arithmetic: a run's value is its number of correct validation rows, round(val_acc x n_val),
  checked to give back the stored val_acc (as correct() in tools/ft_rerun_gap_s2.py), over n_val.
  Means and ties are exact fractions, because the stored floats of equal counts can average to
  unequal Decimals. Rounded once for display, ties half away from zero.

### One campaign, deterministic wrapper

All three rates run anew, 5e-5 included, in one campaign with scripts/task4_early_ft_det.py. The
12.29 runs are not reused for the rate comparison. Reasons:

- One campaign per table (project rule), as 12.29 chose for these runs. 12.33 shows that runs
  with identical settings from two campaigns can differ by up to 47.30 points, so 12.29's 5e-5
  runs beside new runs at other rates would mix the rate with the campaign. Cost: 420 runs more
  than reusing them (25.33 + 25.38 GPU-hours in 12.29, lines 2924 and 2925).
- With determinism flags, two rates at the same seed share the sample, the initial head weights,
  the batch order and the dropout seed, so no uncontrolled GPU arithmetic
  enters their difference. Another rate still starts another training trajectory, so one seed's
  difference is not the rate's average effect.
- The run record keeps the training split's fingerprint, so a later rerun can check the data
  content, the cause 12.33 could not rule out.
- The wrapper changes no training setting.

How this affects the reading:

- The seed-noise reference of outcome 1 comes from this campaign too (5e-5, seeds 3, 4, 5), so that
  one table holds one campaign. It has two biases of its own. The rate comparison shares seeds, so
  it shares samples, validation rows, heads and batch order; the reference changes them (RTE keeps
  its sample, RTE and Airline their validation rows). That tends to lower the reference tau and
  makes "no change" easier. The top-1 part of the rule has no noise allowance, which makes "change"
  easier; so the report prints, beside each count, how many settings have a different top-1 between
  the two halves of the reference.
- A rerun reference, descriptive: the 12.29 5e-5 runs against this campaign's 5e-5 runs (same
  seeds, samples and settings) show how far a rerun with the flags added moves each ranking.
- Deterministic results hold for one GPU type and library version; the pilot gate checks both.
- The campaign does not test the cause of the 12.33 gap: deterministic 5e-5 runs against 12.29's
  mix the flags with the campaign (15.17 is that test).

Fallback: if any pilot run stops with a determinism error, all three rates run with
scripts/task4_early_ft.py unchanged, still in one campaign and in new output folders (the plain
script skips existing files), by an amendment committed before the rest is generated; the second and
third reasons above then no longer hold, and the report says so. A determinism error after the pilot
also stops the campaign for an amendment; it is not a failed run. If the pilot gate fails for any
other reason, nothing more is generated until an amendment is committed.

### Pilot

RTE, all 7 encoders, [CLS] input, seed 42, all three rates: 21 runs, part of the campaign. RTE is
the cheapest task (2,490 training examples) and the least stable in 12.33 (25 of the 32 large
gaps), so it tests the wrapper and the top rate early. Gate, a new script run before the rest is
generated, from each run record:

- the output exists with 10 epochs; lr equals the intended rate; deterministic is true;
- gpu "Tesla V100-SXM2-32GB", torch "2.5.1+cu121" and transformers "4.46.3" (the 12.33 values;
  record fields at script lines 145 to 146);
- n_train, n_val, train_idx_md5 and val_idx_md5 equal those of the 12.29 run with the same
  encoder, task, input and seed (early_ft10).

A NaN training loss (the script then writes no output, lines 61 and 180) at 1.5e-4 is a numerical
failure, listed by name and not a gate failure; at 1.5e-5 or 5e-5 it fails the gate. The gate
prints pass or fail per run, the numerical failures, and each run's total_s beside the matching
12.29 run's (5e-5 only) to update the compute estimate. It prints no accuracy, no collapse count
and no ranking (the KT pilot gate printed a test-AUC range, which RESULTS.md 14.11 had to
disclose). The grid does not change after the pilot.

### Jobs

A new generator, slurm/generators/gen_b9_nlp_lr_jobs.sh: one GPU job per encoder, task, input, rate
and seed group (42, 1, 2; at 5e-5 also 3, 4, 5), running its three seeds, with the #SBATCH settings
of gen_nlp_ft10_jobs.sh (lines 33 to 40) and its wall time of 04:00:00 (line 79). The three seeds
run independently (no `set -e`; line 41 of that generator is not copied) and the log gets one exit
line per seed. A job skips a run only if its output exists and holds deterministic true: the wrapper
adds that field after the script has written the file, so a file without it is an interrupted run
and is moved aside before a resubmission. One output folder per rate (for example task4/b9_lr1.5e-5,
b9_lr5e-5, b9_lr1.5e-4), because the output file name holds no rate (script lines 42 to 43) and the
script skips an existing file (lines 85 to 87). The queue lives on a login node's local /tmp and is
submitted with tools/drip_submit.sh. PILOT=1 writes the 21 pilot runs.

## Outcomes

1. Rankings per rate. Per setting (10) and rate (1.5e-5, 1.5e-4): the ranking of the 7 encoders
   by three-seed mean value (seeds 42, 1, 2), against the 5e-5 ranking of the same campaign:
   Kendall tau-b, Spearman rho, and whether the top-1 is the same (the same only when the sets of
   encoders tied at the top are equal, as in 14.11). Seed-noise reference per setting: this
   campaign's 5e-5 runs, seeds 42, 1, 2 against 3, 4, 5. Descriptive, per setting: the same split of
   the 12.29 runs at epoch 10 (early_ft10 against early_ft10_fresh), and the 12.29 runs of seeds 42,
   1, 2 against this campaign's 5e-5 runs.
2. Tuned gold. Per encoder-setting the rate is chosen leave-one-seed-out: for each seed s, the
   rate with the highest mean value over the other two seeds; the tuned value is the mean over s
   of seed s's value at the rate chosen for s. Ties: a tie that includes 5e-5 goes to 5e-5; a tie
   between 1.5e-5 and 1.5e-4 alone goes to 1.5e-5 (as KT amendment 2, item 2). This departs from
   the KT C4 (rate on validation AUC, value on test AUC) because there is no test split, and a
   choice must be scored on seeds it was not made on. The tuned ranking against the 5e-5 ranking
   of the same seeds (so the seed count is not mixed, unlike the KT comparison of three seeds with
   six, 14.11 limits): the statistics and references of outcome 1. Also reported: the 210
   leave-one-out choices per rate, and the in-sample choice (highest three-seed mean) per rate
   over the 70 encoder-settings, the count comparable to 14.11's "3e-4 30, 1e-3 19, 3e-3 0".
3. Paper B NLP headline numbers with the gold replaced, for H-score and LogME over the 30
   rankings (10 settings x estimator seeds 42, 1, 2), on three golds: (a) the published gold, to
   reproduce the 14.2 NLP rows (abort on any difference); (b) this campaign's 5e-5 three-seed
   means; (c) the tuned gold. Quantities: rank correlation with the gold, top-1, regret in points,
   and the gap (rank correlation with the published frozen means, unchanged, minus that with the
   gold; analysis/paperB_stats.py line 384). Code path: analysis/task4_evaluate.py judge() per
   ranking; intervals from analysis/intervals.py cluster_ci (equal-tail, as corrected in 15.9)
   over the 5 tasks, 20,000 resamples, random.Random(0), with the leave-one-task-out range, as
   paperB_stats.summarize lays them out. Tied-with-best and pairwise accuracy are not reported:
   they use the published SDs with 5 seeds (task4_evaluate.py lines 38 to 40 and 56 to 59). Exact
   ties at the top of a run-based gold are listed (judge() breaks them by model name, line 65).
   - The comparison that isolates the rate: (c) against (b). Same campaign, seeds, samples and
     code; (c) equals (b) whenever every choice is 5e-5. Reported as the per-ranking difference of
     the gap, (c) minus (b), its mean and a cluster interval over the same task resamples.
   - (b) against (a) is the protocol difference (sample size, epochs, schedule, validation rows,
     seeds), not the rate. Bridge, per setting: the (b) and (c) rankings against the published
     fine-tuned ranking (Kendall tau-b, Spearman rho, same top-1).
4. Run health, per rate: failed runs by name, and collapsed runs (validation accuracy after epoch 10
   at or below the run's val_majority; adapted from 12.33, which asks for equality at any of epochs
   1 to 3), counted per setting.

The KT outcome 4 (the D3 rule on the two KT failure targets, RESULTS.md 14.3) has no NLP
counterpart: it needs learner-level re-scoring of saved checkpoints, and the NLP runs keep none
(docs/nlp_budget_extension_design.md line 23). H-score's NLP misses are counted by top-1 and
regret in outcome 3.

## Reading rules (fixed here)

- A setting's ranking changes at a rate when its top-1 set differs from the 5e-5 top-1 set, or its
  Kendall tau-b with the 5e-5 ranking is below that setting's seed-noise tau-b (changes(),
  analysis/paperB_c4_lr_sweep.py line 163, applied where both taus are defined). Reported: the
  settings whose ranking changes, per rate and for the tuned gold, also grouped by task, since the
  two inputs of a task share its data and the units are 5 tasks (14.2).
- Gap rule, for the H-score gap on our run-based golds (b) fixed rate and (c) tuned rate, over the
  settings complete under both. "Positive" means an interval with its lower end above zero.
  - (b) and (c) both positive: the gap holds on our fine-tunes at the fixed and at the tuned rate.
  - (b) positive, (c) not: "the gap depends on the rate" only if the (c) minus (b) interval excludes
    zero; otherwise "not settled".
  - (b) not positive: our own fixed-rate fine-tunes do not reproduce the published-gold gap, so this
    sweep cannot test it. (c) and the difference are reported without a conclusion about it.
  An interval wholly below zero is named a reversed gap. In every branch the published gold's own
  recipe stays untested.
- The other outcome 3 numbers, and the (c) minus (b) difference, are reported with their
  intervals; an interval that spans zero is called inconclusive.
- Failed runs: a run with no output after a script error (for example a NaN loss) is listed by
  name. A rate with a failed seed for an encoder-setting is left out of that encoder-setting's
  choices; if no rate is left, the setting's tuned ranking is not computed. A setting with a
  missing value under a gold is left out of that gold's outcome 1 or 3, and the report gives the
  count (k of 10 settings, k of 30 rankings). Job kills, node faults and timeouts with no script
  error are resubmitted and are not failures (the script writes its output only at the end, lines
  182 to 184).
- A setting without a defined reference tau (a failed seed among 3, 4, 5 at 5e-5, or all values
  tied), or without a defined tau at the rate, counts as changed if its top-1 set differs; otherwise
  it is "undetermined", listed, and left out of the k of 10.
- Collapsed runs stay in every outcome.

## Runs and compute

| part | runs | GPU-hours |
|---|---|---|
| pilot (RTE, [CLS], seed 42, 3 rates) | 21, in the campaign | not estimated |
| campaign, rates (3 rates x 70 encoder-settings x seeds 42, 1, 2) | 630, 210 jobs | about 78, Unverified |
| campaign, seed-noise reference (5e-5 x 70 x seeds 3, 4, 5) | 210, 70 jobs | about 26, Unverified |
| analysis (one CPU job, short partition) | 0 | none |
| reused: 12.29 runs at 5e-5, seeds 42, 1, 2, 3, 4, 5 (seeds 6, 7, 8 read for the manifest only) | 420 | none |

12.29 used 25.33 GPU-hours for the 210 runs of seeds 42, 1, 2 and 25.38 for those of seeds 3, 4, 5
(lines 2924 and 2925), without determinism flags; the table takes three times the first plus the
second, times the 1.02 of 15.17. It assumes run time does not depend on the rate (same steps per
run; the script has no early stop, lines 148 to 177, so a collapsed run costs as much). About 4 jobs
run at a time, hence drip submission.

New files only (nothing pinned is edited): the generator, the pilot gate with its test, and
analysis/paperB_b9_nlp_lr_sweep.py with tests on synthetic fixtures, at least one per definition
(changes rule, leave-one-seed-out choice and its ties, top-1 sets, gap rule, collapse, failed-run
rule). The analysis pins by md5: scripts/task4_early_ft.py (9c87a401c955fc90aca772e5c17cbf08),
scripts/task4_early_ft_det.py (9a6487a5ec294ea2b50b77b6d471fa73), analysis/task4_evaluate.py
(bcb74e0ded1b80212dba8e2a3b9d71b5), analysis/paperB_c4_lr_sweep.py
(9ad747fb86114845430d3eaa5eac25e7), analysis/intervals.py (967f98569941d0c66223244dd6698543),
analysis/nlp_budget_extension.py (39d08a0959e4f99f5c01510912b2b840, for manifest()),
analysis/paperB_stats.py (ac3eefdebfc1b37130fc8a3374f6fe49), analysis/build_transfer_benchmark.py
(ca042b4d9df9b9c5ea73bb787ec95314), analysis/evaluate_estimators.py
(932d47edb25ee618c9af0b241e77eb22), any other analysis module it imports, the gold file,
task4_scores.jsonl and the 12.29 manifest. It aborts unless: each of the 840 cells of the grid has
either one valid run or a listed failure whose job log shows the script error, with no run outside
the grid; each run has the intended lr, deterministic true, cublas_workspace :4096:8, the gpu, torch
and transformers values of the pilot gate, 10 epochs and the data md5s of its 12.29 run; the 12.29
runs hash to the 12.29 manifest md5; and the published gold reproduces the 14.2 NLP rows. The result
goes to a new RESULTS.md 14.x section under task C4 by a patcher, assigned to Paper B in
tools/split_results_by_paper.py.

## Evidence class and limits

Pre-specified once this note is committed to docs/ before any B9 code or run. The 12.29 runs and
their epoch-10 values were read before (12.29 uses them for the early leader and selective trust),
so the references built from them are descriptive. The campaign, the rate comparison, the tuned
gold and the recomputed headline numbers are new.

- The gold is run-based, not the published one: a 10,000-example sample, 10 epochs, a constant
  rate with no warmup, at most 2,000 validation rows and 3 seeds, against published 5-seed means
  with early stopping. B9 asks whether our recipe's NLP ranking depends on the rate, and whether
  the gap holds on a run-based gold at a tuned rate; it cannot vary the published recipe.
- Validation only. RTE (277 validation rows, RESULTS.md 12.18) and Airline (1,464 dev rows, 13.1)
  are under the 2,000-row cap, so every seed scores the same rows (script line 53); for these two
  tasks the leave-one-seed-out choice is made on the rows that score the held-out seed and is
  labelled in-sample with respect to rows. On the other tasks the seeds' validation draws overlap in
  part.
- At seeds 42, 1, 2 the fine-tunes and the estimator scores share training samples, a coupling
  the published gold does not have.
- Three seeds per rate. The seed-noise reference is biased both ways (above).
- One grid, one optimizer, a constant rate; batch size, epochs, warmup and schedule are not swept,
  and the read-out epoch is fixed at 10. If most encoders choose an edge, the best rate may lie
  outside the grid (as 3e-4 in the KT C4).
- A deterministic run is repeatable, not typical (15.17): each run is one draw. The pilot tests the
  wrapper on RTE only.
- Five task clusters, so intervals are wide (14.2).
