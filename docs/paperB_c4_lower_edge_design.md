# Paper B C4: one lower learning rate on both benchmarks (design)

Written on 2026-12-25, before any code or run of it. Harry approved more GPU runs for the papers on
2026-12-25. Claims and framing stay with Prof. Hazra.

## Why

Prof. Hazra's task C4 (task list of 2026-11-30) asks for a sweep of 3 learning rates over all
source-target pairs and whether the fine-tuned gold ranking changes, because "A single fixed recipe
is a standard reviewer objection." Both halves are recorded (RESULTS.md 14.11 and 14.25), and both
end with the same open limit: the lowest rate of the grid was chosen most, so the best rate may lie
below it. A tuned gold whose rate sits at the edge of its grid is not yet a tuned gold. This design
adds the next rate down on both benchmarks and recomputes the C4 outcomes on the longer grid.

## What is known

1. Knowledge tracing (14.11; docs/paperB_c4_lr_sweep_design.md with amendments 1 and 2). Grid 3e-4,
   1e-3 (recorded recipe), 3e-3; 7 targets x 7 sources; seeds 42, 1, 2. Validation chose 3e-4 for 30
   of 49 pairs, 1e-3 for 19 and 3e-3 for none. The edge is chosen by target: 7 of 7 sources on
   assist2017, ednet, junyi and assist2009, 2 of 7 on algebra2006, none on algebra2005 and
   bridge2006. The H-score gap (frozen minus fine-tuned rank correlation) is +0.3163 [+0.1259,
   +0.5272] on the tuned gold and +0.2806 [+0.1412, +0.4388] on the recorded one.
2. NLP (14.25; docs/paperB_b9_c4_nlp_design.md with amendment 1). Grid 1.5e-5, 5e-5 (the recorded
   rate of our fine-tune), 1.5e-4; 7 encoders x 5 tasks x 2 inputs; seeds 42, 1, 2, and 3, 4, 5 at
   5e-5. The leave-one-seed-out choice is 1.5e-5 in 178 of 210 cases, 5e-5 in 32, 1.5e-4 in none.
   The H-score gap is +0.2988 [+0.1774, +0.4262] at 5e-5 and +0.3000 [+0.1369, +0.4726] tuned; the
   difference is +0.0012 [-0.0464, +0.0500].
3. The per-run values at all recorded rates have been read. No run at the new rates exists in this
   protocol.

## Design

### Rates

One new rate per benchmark, a factor of 3 below the current lowest, the next step of each grid:

| benchmark | grid after this design | new |
|---|---|---|
| knowledge tracing | 1e-4, 3e-4, 1e-3, 3e-3 | 1e-4 |
| NLP | 5e-6, 1.5e-5, 5e-5, 1.5e-4 | 5e-6 |

Only the learning rate changes. Epochs stay at 20 (knowledge tracing) and 10 (NLP), so a tuned rate
is the best rate for that number of epochs, not in general. No further rate is run under this
design, whatever it shows; a second step would need an amendment.

### Runs

- Knowledge tracing: 49 pairs x seeds 42, 1, 2 at 1e-4 = 147 runs, scripts/finetune_edubert.py
  (6e2f70315b430e873c2e94f032309aed, the version of the 294 runs of 14.11), --n_students 3000,
  --epochs 20, the same encoder checkpoints, v100-sxm2. --wandb is left out: in that script it only
  logs. Run names start with c4x_, not c4_, and logs go to their own folder, because the script of
  14.11 stops on any c4_ log outside its grid.
- NLP: 70 encoder-settings x seeds 42, 1, 2 at 5e-6 = 210 runs, scripts/task4_early_ft_det.py
  (9a6487a5ec294ea2b50b77b6d471fa73) around scripts/task4_early_ft.py
  (9c87a401c955fc90aca772e5c17cbf08), --epochs 10, V100-SXM2. Output folders start with b9x_, not
  b9_lr, because the script of 14.25 stops on any b9_lr run outside its grid.
- The recorded values at the other rates are reused: c4_lr_sweep_values.tsv
  (65b306fe583090d1ee44b51dddacf2db) and nlp_lr_sweep_values.tsv (5378abdb25a8c498b45492f9e25b5e51).

### One campaign per table: the rerun check

The new runs are compared with runs of earlier weeks, so the pilot reruns recorded runs first.

- NLP: the 14.25 campaign used deterministic GPU settings, so a rerun is expected to repeat it
  (15.17: 4 of 4 configurations, each pair on one node; across nodes untested, so a failed check can
  also come from the node). Rerun: rte, [CLS], seed 42, 7 encoders at 1.5e-5 (7 runs, own folder).
  Pass: the validation accuracy of all 10 epochs equals the recorded run in 7 of 7. Every new run
  must also have the same training split fingerprint (where the wrapper records one), row md5s, GPU
  type and library versions as the recorded run of the same encoder, setting and seed at 1.5e-5;
  otherwise the analysis stops.
- Knowledge tracing: this fine-tune sets no determinism flags, so reruns are not expected to be
  equal. Rerun: assist2017, 7 sources, seed 42 at 3e-4 (7 runs, own names). Pass: the mean over the
  7 sources of rerun minus recorded is at most 0.001 in absolute value (the tie margin of D1), for
  the test AUC (the gold) and for the best-epoch validation AUC (which chooses the rate), both as
  the 4 dp log values. All 14 differences are printed. This finds a shift between the two campaigns
  larger than the margin; it does not bound the noise of one run. 14.11 made no such check for its
  recorded 1e-3 runs.

If a benchmark's pilot gate fails, the rerun check included, no further run of that benchmark is
generated until an amendment is committed. The other benchmark goes on.

### Pilot

The reruns above plus the first new runs: NLP rte, [CLS], seed 42, 7 encoders at 5e-6; knowledge
tracing assist2017, 7 sources, seed 42 at 1e-4. 28 runs. The 14 new ones are part of the campaign.
Gate, one report per benchmark, before the rest is generated:

- NLP: the checks of the B9 pilot gate (analysis/paperB_b9_pilot_gate.py problems()) at the new
  rate;
- knowledge tracing: the checks of tools/c4_pilot_gate.py (settings read from the checkpoint's saved
  config, 20 epoch lines, finite losses and validation AUC, a test AUC);
- the rerun check.

A non-finite loss at a lower rate fails the gate. The gate prints no accuracy, no AUC and no
collapse count of a run at a new rate; it prints rerun differences and run times.

### Jobs

New generators for the new names and folders, three seeds per job, on the recorded #SBATCH settings;
queues on a login node's local /tmp, submitted with tools/drip_submit.sh. Knowledge tracing on ednet
takes 23 to 36 minutes per run (12.22), so its jobs get 4 hours.

## Outcomes (each benchmark on its own)

"Three-rate" is the recorded grid and "four-rate" the grid with the new rate. The three-rate numbers
are recomputed first and must equal 14.11 (with the intervals corrected in 15.9) and 14.25, or the
script stops: the choice counts, the H-score and LogME rank correlation, top-1, regret and gap on
the recorded and tuned golds.

1. Ranking at the new rate against the reference rate (knowledge tracing 1e-3, NLP 5e-5; three-seed
   means, seeds 42, 1, 2): Kendall tau-b, Spearman rho, same top-1 set, and whether the ranking
   changes by the recorded rule and seed-noise reference of each section.
2. Four-rate tuned gold, by the recorded rules: knowledge tracing, the rate with the highest
   three-seed mean best-epoch validation AUC, its three-seed mean test AUC as the value; NLP,
   leave-one-seed-out on validation accuracy after epoch 10. Ties: one that includes the reference
   rate goes to it, any other to the lowest tied rate (the recorded rules, extended to four rates).
   Reported: choices per rate (49 pairs; 210 leave-one-out choices and 70 in-sample ones), also per
   target and per task; the tuned ranking against the same comparison ranking as in the recorded
   section (knowledge tracing: the six-seed gold; NLP: the 5e-5 ranking) and against the three-rate
   tuned ranking (Kendall tau-b, Spearman rho, same top-1 set; the change rule is not applied to
   this second comparison).
3. Headline numbers for H-score and LogME on the four-rate tuned gold: rank correlation, top-1,
   regret and the gap, with leave-one-cluster-out ranges, by each section's own code path. Intervals
   are equal-tail cluster bootstraps over the 7 targets or the 5 tasks, 20,000 resamples,
   random.Random(0): intervals.py cluster_ci on both benchmarks, on knowledge tracing in place of
   warning_metrics.cluster_ci, as corrected in 15.9. The change caused by the new rate: the gap on
   the four-rate minus the gap on the three-rate tuned gold, per ranking (NLP) or target (knowledge
   tracing), its mean and interval over the same resamples. NLP also reports four-rate minus fixed
   5e-5, as 14.25 did for three rates.
4. Failure size (D1) on the four-rate tuned golds, by docs/paperB_stats_design.md with
   docs/paperB_stats_amendment_b5.md (knowledge tracing) and docs/paperB_stats_amendment_b9.md
   (NLP).
5. The two knowledge-tracing failure targets, ASSISTments 2017 and Algebra 2006: H-score's picks and
   the tuned best. The target is not a failure if the picks all equal the best. If best, pick and
   both rates are those of 14.11 (Algebra 2006: junyi and algebra2006, both 3e-4), its recorded
   near-tie label stands. Otherwise the label is a near-tie when the best is ahead on fewer than 3
   of 3 seeds, and "open" when it is ahead on 3 of 3, because the D3 rule then needs a learner
   bootstrap, which this design does not include.
6. Run health at the new rates: failed runs by name; on NLP, runs at or below the majority-class
   accuracy after epoch 10. At a low rate such a run may be undertrained rather than collapsed; the
   report says so.

## Reading rules (fixed here)

- Edge. For each benchmark, the share of choices at the new lowest rate (49 pairs; 210 leave-one-out
  choices). Below one half: most choices lie inside the grid, and the limit "the best rate may lie
  below the grid" applies only to the choices still at the edge, which are counted. One half or
  more: the best rate may still lie below, and the section says so.
- Gap, knowledge tracing. H-score gap on the four-rate tuned gold: if its interval lies above zero,
  the fixed recipe does not drive the gap on the longer grid either. If not, "the gap depends on the
  rate" only when the four-rate minus three-rate interval excludes zero; otherwise "not settled".
  This departs from the C4 design, which reads any interval that includes zero as "the gap depends
  on the recipe"; the B9 wording is used on both benchmarks, and the section also says what the C4
  design's rule gives.
- Gap, NLP. The gap rule of the B9 design, with the four-rate tuned gold in the place of (c).
- A gap interval wholly below zero is named a reversed gap. Every other interval is reported as it
  is; one that spans zero is called inconclusive, which is not evidence of no effect.
- The outcome is reported whichever way it falls. 14.11 and 14.25 stay as recorded; the new section
  gives three-rate and four-rate numbers side by side.
- Failed runs. NLP: the rule of the B9 design with its amendment 1. Knowledge tracing: a run with no
  test AUC is listed; a new rate with a failed seed for a source is left out of that source's
  choice, and outcome 1 is not computed for that target. In the pilot such a run fails the gate
  instead. For both: a run stopped by an OSError before its first epoch line is resubmitted once;
  job kills, node faults and timeouts are resubmitted and are not failures.

## Runs and compute

| part | runs | GPU-hours |
|---|---|---|
| pilot reruns of recorded runs (7 NLP, 7 knowledge tracing) | 14 | under 2, Unverified |
| NLP at 5e-6 | 210 | about 26 (103.65 for the 840 runs of 14.25) |
| knowledge tracing at 1e-4 | 147 | about 14 (5.47 for 8 candidates on 7 targets at one seed, 12.22) |
| analysis (one CPU job) | 0 | none |

New files only: two generators, one pilot gate, one analysis script, each script with tests on
synthetic fixtures (at least one per definition: the four-rate choice and its ties, the edge rule,
the gap rules, the rerun check, the failed-run rule). The analysis imports the recorded scripts of
14.11 and 14.25 and pins them and every input by md5. The result goes to a new RESULTS.md 14.N
section under C4, Paper B.

## Evidence class and limits

Pre-specified once this note is committed before any code or run of it. It was written after the
three-rate results were read: the decision to extend rests on them, and so does the direction (down
only). The new runs, the four-rate golds and the numbers on them are new.

- One rate per benchmark is added. The highest rates were never chosen (0 of 49, 0 of 210), so the
  grid is not extended upward.
- Fixed epochs: a lower rate gets the same number of steps, so it can lose by undertraining.
- Knowledge tracing chooses on the validation split that also picks the epoch, and scores on test
  data. NLP chooses and scores on validation rows; on rte and airline the choice is in-sample with
  respect to rows (14.25).
- Three seeds per rate. The knowledge-tracing comparison with the six-seed gold mixes the rate with
  the seed count (14.11).
- The knowledge-tracing grid holds three sets of runs (recorded 1e-3, 14.11, this one); the rerun
  check covers one target, one seed and one rate. The NLP grid holds two (14.25, this one), checked
  on one setting, one seed and one rate.
- The published NLP gold's own recipe stays untested. The vision benchmark (14.14) already has 3
  rates per zoo, with the gold rate at a grid edge for 5 to 9 of the 11 or 12 models in each cell;
  it is not extended here.
- 7 targets and 5 tasks, so intervals are wide.
