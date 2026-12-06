# C4: learning-rate sweep for the StudentBERT fine-tuned gold

Prof. Hazra (task list of 2026-11-30, Paper B, C4): run a learning-rate sweep for all
source-target pairs, not only the failure targets, with 3 learning rates, and report whether the
fine-tuned gold ranking changes; a single fixed recipe is a standard reviewer objection. This file
fixes the runs, the outcomes and the reading rule before any code or run for C4 exists. Written on
2026-12-06.

## What is known and what is new

Known: the Paper B fine-tuned gold is the six-seed mean Track B N=3000 test AUC, pretrained view
(7 sources per target, the target's own encoder included), from executions.tsv
(92a3e5250b50727f911fe6f09d4b225b), one fixed recipe: scripts/finetune_edubert.py with Adam at
learning rate 1e-3 (no weight decay), batch 64, linear warmup over 10% of steps then linear decay
to zero, dropout 0.1, 20 epochs, the epoch with the best validation AUC tested, 3,000 target
learners (or the whole training split), seeds 42, 1, 2, 3, 4, 5. Every Paper B estimator result
(12.3, 14.1 to 14.9) is judged against that gold. No generator in slurm/generators/ runs
scripts/finetune_edubert.py on these pairs at another rate (the TG1 and N=3000 grids pass no --lr).

New: the same runs at two more learning rates, the rankings they give, a gold with the rate tuned
per candidate on validation, and the Paper B headline numbers recomputed on that gold. Evidence
class of the result: pre-specified (this file is committed before any C4 code or run).

## Runs

- Pairs: 7 targets (algebra2005, algebra2006, assist2009, assist2017, bridge2006, ednet, junyi) by
  7 source encoders = 49 pairs. Scratch is not a source and is not in the Paper B ranking, so it is
  not run.
- Learning rates: 3e-4, 1e-3, 3e-3 (a factor of 3 on each side of the recorded rate, so the
  recorded rate is the middle of the grid and a tuned choice at either edge is visible as such).
  Only the learning rate changes; every other setting is the recorded recipe.
- New runs: 3e-4 and 3e-3 at seeds 42, 1, 2: 49 x 2 x 3 = 294 runs, on v100-sxm2 (the pool C1
  used to match the N=3000 grid; the report states the GPU types of the reused 1e-3 runs), by a new
  generator that writes one job per run and skips any run a log
  already holds. At 1e-3 the recorded runs are reused: the per-seed values that the six-seed gold
  averages, seeds 42, 1, 2 for the three-rate comparisons. scripts/finetune_edubert.py is used as
  it is now (after bc69195, which only adds a refusal when a shared tensor does not fit and keeps
  the best state in memory instead of reloading it from disk, so the computation on these pairs is
  the recorded one); it is not edited.
- Pilot first: assist2017 (the cheapest target), all 7 sources, both new rates, seed 42 (14 runs).
  Gate, checked by a script before the rest is generated: every run ends with a test AUC, its log
  shows the intended rate, and no loss is NaN. A run that fails at 3e-3 for a numerical reason is
  not a gate failure; it is recorded as below.
- Compute: about 30 GPU-hours by the per-run times of 12.22 (EdNet most of it); Unverified until
  the pilot measures it.

## Outcomes

1. Per target and rate, the ranking of the 7 sources by three-seed mean test AUC (seeds 42, 1, 2).
   Against the 1e-3 ranking: Kendall tau-b, Spearman rho and whether the top-1 source is the
   same. Seed-noise reference: the same statistics between two disjoint three-seed halves of the
   recorded gold (seeds 42, 1, 2 against 3, 4, 5), per target.
2. Tuned gold: for each target and source, the rate with the highest three-seed mean validation
   AUC (best epoch); its three-seed mean test AUC is the tuned value. Ties in validation AUC go to
   1e-3. The tuned ranking against the recorded six-seed gold: the same statistics as outcome 1,
   and the count of sources per rate chosen.
3. Paper B headline numbers recomputed with the gold replaced by the tuned gold, by the same code
   path and candidate sets as their recorded versions: H-score's and LogME's Spearman with the
   fine-tuned ranking, top-1 and regret over the 21 rankings (12.3, 14.2), and the frozen-minus-
   fine-tuned rank-correlation gap (14.2, +0.2806 [+0.1412, +0.4388] for H-score on knowledge
   tracing). Intervals: cluster bootstrap over targets (regret_compute.boot_ci, 10,000 resamples,
   random.Random(0)). Before replacing the gold, the script reproduces each recorded value on the
   recorded gold and aborts if any differs.
4. The two failure targets under the tuned gold: whether ASSISTments 2017 is still a failure and
   Algebra 2006 still a near tie, by the D3 rule of 14.3 applied unchanged.

## Reading rule (fixed here)

- A target's ranking changes at a rate when its top-1 source differs from the 1e-3 top-1, or its
  Kendall tau-b with the 1e-3 ranking is below that target's seed-noise tau-b (outcome 1). Reported:
  the targets whose ranking changes, per rate and for the tuned gold.
- The fixed recipe is not driving the Paper B result if the H-score gap of outcome 3 on the tuned
  gold keeps an interval that excludes zero. Otherwise the report says plainly that the gap
  depends on the recipe. The other outcome 3 numbers are reported with their intervals, and an
  interval that spans zero is called inconclusive.
- Failed runs: a run with no test AUC (for example a NaN loss) is listed by name. A rate with a
  failed seed for a source is left out of that source's tuned choice; if a rate fails for every
  seed of a source, the report counts it and outcome 1 for that target and rate is not computed.

## Limitations

Three seeds per new rate (the recorded gold has six), so outcome 1 uses three seeds at every rate,
and the seed-noise reference is how the comparison is calibrated. One rate grid and one optimizer;
batch size, warmup, epochs and dropout are not swept. Validation-tuned rates are chosen on the same
validation split that picks the epoch. NLP is out of scope: its fine-tuned gold is published
results, not runs of ours. Quick-Tune draws random hyperparameters per run, so it has no fixed
recipe to sweep.
