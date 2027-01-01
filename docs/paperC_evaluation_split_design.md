# Paper C: 12.27 with separate selection and reference runs, and with every cost counted

Prof. Hazra (document "Paper C: First Four Tasks", 2027-01-01), Task 2 and Task 4. This file fixes the split, the
costs and the read-outs before `analysis/paperC_split_eval.py` reads real data. Written on 2027-01-01. No model is
trained. Task 3 (learned weight) and the repeat of 12.34 get their own design.

## What is known

Every result of 12.27 is known, and so are its two faults (12.31 items 5 to 7): on Quick-Tune the same runs give the
curves and the outcome and only one run per model is charged; on StudentBERT the selection seed is one of the six
seeds of the outcome. Not computed before: any regret with a split, the number of models with at least 4 complete
runs, and any cost with Quick-Tune scoring counted. The direction of the change is expected: regrets of
the methods that read curves should rise. Evidence class: pre-specified follow-up of a known analysis.

## StudentBERT

21 decisions of 12.27 (7 targets, estimator seeds 42, 1, 2), 8 candidates, same curves, scores and costs. Outcome: the
mean test AUC of the five fine-tuning seeds other than the decision's seed (`test_auc_reference` in
early_ft_epochs.tsv; each is the test AUC at that run's best validation epoch). The six-seed mean of the same values
must equal the recorded gold.

## Quick-Tune micro

- Complete run: at least 50 epochs, as in 12.27. A model enters a task with at least 4 complete runs, so that both sets
  hold at least 2. A task enters with at least 2 such models. Dropped models and tasks are counted in the report.
- Main split: 2 selection runs per model, all other complete runs are reference runs. Every model then costs the same number
  of runs. The runs are drawn without looking at any result: the run ids of a (task, model) pair are sorted and
  shuffled by `random.Random("<split>/<task>/<model>")`, and the first 2 are the selection runs. Main split: 0.
- Repeats: splits 1 to 20, same rule. Their regrets are reported as lowest, median and highest.
- Curve of a model: the median top-1 of its selection runs at each epoch. Outcome: the median epoch-50 top-1 of its
  reference runs (the recorded rule of 12.26 and 12.27).
- Side rows, which never replace the main split: the mean in place of the median (Task 3 uses averages), and half of the runs
  (rounded down) as selection runs.
- Fine-tuning cost of a model: the recorded training plus evaluation time, summed over all its selection runs.
- Scoring cost: extraction plus scoring time on the H200 times a ratio of 0, 0.5, 1, 2, 4 and 8, because Quick-Tune's
  hardware is not recorded. Ratio 1 is the main table.
- Scores: shrunk H-score (the recorded choice, also used by the override and warning rules), plain H-score, and the
  published regularized H-score (shrunk times 1 minus its stored shrinkage, 15.20).

## NLP

Not rerun here: its outcome in 12.27 is the published fine-tuned mean, which shares no run with the curves, and its
scoring is already counted. The NLP rows of 12.27 stand, with one limit: they keep the old tie rule,
so their early leader and halving use H-score's order at ties without paying for it.

## Methods

Those of 12.27 with the same budgets, rungs, factors, margins and random-number seeds: static, early leader, override, warning with abstention,
successive halving, and full fine-tuning on StudentBERT. One rule changes: in 12.27 ties in the early leader,
in halving and in full fine-tuning go to H-score's order, which uses the score without paying for it. Here they are
broken at random: the early leader and full fine-tuning take the mean over the tied candidates, halving the mean over
1,000 random orders (`random.Random(0)`, tasks or decisions in key order). The override and warning rules pay for the
score and keep its order. Methods without a score are evaluated once per task on Quick-Tune (30 tasks at most), not once per estimator seed.

## Checks that stop the run

1. The recorded rules on the recorded inputs reproduce every StudentBERT and Quick-Tune row of regret_compute.tsv.
2. The new Quick-Tune loader, given all runs, the median and one run's cost, gives the decisions of
   regret_compute.py exactly.
3. 614 pairs with at least 3 complete runs on 30 tasks (12.26).
4. Selection and reference runs never overlap.

## Reported

- Per benchmark: compute per decision, mean regret with a 95% cluster bootstrap interval over targets or tasks (10,000 resamples,
  `random.Random(0)`), decisions with zero regret, frontier. Beside each row: the recorded regret, and on
  Quick-Tune also the recorded rules on the models that remain, which separates the effect of the dropped models from
  the effect of the split.
- Quick-Tune: the side rows, the 20 repeats, and for each ratio the cost of static selection and which methods are
  on the frontier.
- For each score on Quick-Tune: the cheapest method without a score whose mean regret is at most the static
  choice's, and the ratio at which scoring would cost as much as that method.

All read-outs are descriptive. No method, budget or split is added after results are seen.

## Task 4: the 20 largest differences between the two NLP campaigns

`tools/ft_rerun_top.py` lists the 20 pairs with the largest difference in validation accuracy at epochs 1 to 3 from
ft_rerun_gap.tsv (cf318c68a1ae06a1f72739fda71cc5ee, 12.33), with both accuracies and the share of the largest class at that epoch. It checks that
data, settings and seed are equal and compares library versions and GPU type. Descriptive: the list and the
any-epoch column were already read from that table on 2027-01-01. No run is started.

## Limits

StudentBERT has 7 targets. On Quick-Tune two selection runs with random hyperparameters are a noisy view of a model,
the outcome mixes transfer with the luck of those hyperparameters, and curves and outcome use the same validation images. The
estimators may see those images too (12.25). StudentBERT costs are job times spread evenly over epochs, and the GPU of its
scoring jobs is not recorded.
