# Paper C: a transferability score combined with early results, with a weight learned from other tasks

Prof. Hazra (document "Paper C: First Four Tasks", 2027-01-01), Task 3: does a score help when it is combined with early results using a
weight learned from other tasks? This file fixes the rules before the analysis script reads real data. No model is trained. The repeat of
12.34 has its own design (docs/paperC_halving_split_design.md).

## What is known

All curves, outcomes and scores are recorded, and so are the results of 12.27, 12.34 and the corrected 12.27 (15.28). No learned weight and no
halving on a combined value has been computed on them. The weight code was tried on simulated data only. Evidence class: pre-specified analysis
of known data.

## Data

| | StudentBERT | NLP (provisional, 12.29) | Quick-Tune micro |
|---|---|---|---|
| Tasks | 7 targets | 5 tasks | the tasks of the corrected 12.27 |
| Decisions | 21: target and seed 42, 1, 2 | 90: task, pooling and seed (9) | task and score seed (3) |
| Early result V | validation AUC of the decision's seed | validation accuracy of the decision's seed, 10-epoch runs only | mean top-1 of the 2 selection runs, split 0 |
| Final result F | test AUC of the other five seeds | validation accuracy at epoch 10 of the other eight seeds | epoch-50 top-1 of the reference runs |
| Scores S | plain H-score, LogME (final layer) | plain H-score, LogME | plain and regularized H-score, LogME on 128 principal components |

- Quick-Tune uses means, not medians, because the steps below average V and F. The mean rows of the corrected 12.27 are its reference.
- StudentBERT scores are those of reversal_pairs.tsv (12.3). The time of LogME is the final-layer record (logme_kt_causal_L6) of the seven tg1_layerdiag7 files,
  whose extraction pass read every layer. The time of H-score is the one of 12.27.

## Choices the task does not fix

1. Quick-Tune LogME has no value for 876 of its 2,022 recorded scores (models with at least as many features as images). The main row uses LogME on the
   first 128 principal components (the pca128 variant of 12.26), which exists for all models. Those values were not saved, so they are computed again
   from the saved features, and the projection and scoring are timed on the CPU. They must reproduce the three pca128 LogME rows of 12.26. Side row: plain
   LogME on the models with a value for all three score seeds, in tasks with at least 4 such models.
2. The only NLP accuracy at epoch 10 is on validation data. It is used, in points. On RTE and Airline every seed has the same validation rows, so V and F share
   errors. Side row: the whole analysis on the other three tasks.
3. The fixed weight of 0.5 uses S and V on the scale of step 4, like the learned weight. Side row: both on the scale of step 2.
4. If the scale of step 4 is not defined at an epoch (mean(S F1), mean(V F1) or mean(F1 F2) is zero or negative), w = 0 there, and the fixed weight uses the scale of
   step 2 for both.
5. If V is equal for all models in the first round of a decision, that decision is left out when the weight of that start epoch is learned. When halving runs on it, V is
   divided by the mean first-round spread of the training decisions.
6. Every case under 4 and 5 is counted in the report.

## Learning the weight (steps 1 to 5 of the task)

1. One task is left out with all its seeds and poolings. Everything below is learned from the other tasks.
2. Per decision, over all models: S is divided by its standard deviation. V at every epoch is divided by the standard deviation of V at the first
   round of the schedule, when all models are still trained. In the training tasks, F is divided by the standard deviation of the average final result.
3. All products are averaged over model pairs and over the ordered choices of two different reference runs, then over the decisions of a task, then over
   tasks with equal weight. StudentBERT and NLP: the reference seed is the same for both models of a pair. Quick-Tune: runs are per model, so each model has its own two.
4. S is divided by mean(S F1) / mean(F1 F2), and V, per epoch, by mean(V F1) / mean(F1 F2).
5. A = mean[(S - F1)(S - F2)], E = mean[(V - F1)(V - F2)], C = mean[(S - F1)(V - F2)], w = (E - C) / (A + E - 2C), limited to 0 to 1. With both orders of
   F1 and F2, A + E - 2C equals mean (S - V) squared. If it is not positive, w = 0 and the case is reported.

V is scaled by the first round, so a weight belongs to a start epoch and an epoch. The halving factor does not change it.

## The three methods (steps 6 and 7)

- Learned: halving on w S + (1 - w) V. V alone: halving on V. Fixed: halving on 0.5 S + 0.5 V.
- Schedules: those of 12.34, factors 2 and 3. StudentBERT start 1, 2, 5; NLP rungs 1, 2, 3 and start 1, 2, 3; Quick-Tune start 1, 2, 3.
- Ties: mean over 1,000 random orders (`random.Random(0)`, decisions in key order; on Quick-Tune the three score seeds of a task share them). When no tie
  falls on a cut or on the final choice, the order cannot matter and one order is used.
- Cost: fine-tuning time of every selection run, plus, for the learned and fixed methods, extraction and scoring time of all models. The learned
  method pays for scoring also when w = 0. Quick-Tune scoring at ratio 1.
- Budgets: 10, 15, 20, 30, 40 and 50% of the time to train all candidates fully. A budget is shown only if all three methods have a schedule that fits for
  every left-out task; the others are listed.
- Schedule choice: for each left-out task, method and budget, among the schedules whose mean share of the full training time on the training tasks is within
  the budget, the one with the lowest mean normalized regret there (regret divided by the standard deviation of the average final results of the
  decision); ties go to the cheaper schedule. For the learned and fixed methods, a training task is scored with the weights learned without the left-out
  task, that task itself included. The share really used on the left-out task is printed and can be above the budget.

## Checks that stop the run

1. Simulated data, before any real file is read: for each data shape the mean weight is at most 0.05 for a useless score, and the 10th percentile is at least 0.1 for
   a good score (200 data sets per row).
2. V alone gives every U row of 12.34 on StudentBERT and NLP (recorded outcomes, 12.34's orders), and every halving row of the corrected 12.27 on
   StudentBERT and on Quick-Tune with means (regret and compute, within 1e-9).
3. The H-score records give the recorded pick and scoring time of every StudentBERT and NLP decision.
4. The 10-epoch NLP runs pass the checks of 12.29. No decision's own run is among its reference runs.
5. All inputs with a recorded md5 have that md5. No score is missing or not finite.

## Reported, whatever the result

- One table per dataset and score: per budget, the mean regret and compute of the three methods, and learned minus V alone and learned minus fixed, each with
  a 95% interval (bootstrap over tasks, 10,000 resamples, `random.Random(0)`). The side rows have the same table.
- The weight at each start epoch and epoch: mean, lowest and highest over the left-out tasks, and how often w = 0 and why.
- Quick-Tune main scores: the two differences for splits 1 to 20 (100 random orders), as lowest, median and highest.
- A table with one row per decision, method and budget.
- An interval that includes zero is called inconclusive. No score, budget, schedule or side row is added after results are seen.

## Limits

- StudentBERT has 7 tasks and NLP 5, so intervals will be wide. In the simulated check a useless score on 4 training tasks sometimes gets a small
  positive weight, so a small weight on NLP says little. The side row without RTE and Airline learns from 2 tasks.
- The bootstrap keeps weights and schedules fixed, so it does not include the uncertainty of learning them.
- Several scores and budgets are compared without a multiplicity correction.
- Regret is measured against the best of noisy average results (corrected 12.27), which affects all three methods.
- On NLP, V and F are both validation accuracy, and seeds can share validation rows also on the larger tasks. This favors V.
- Quick-Tune's hardware is not recorded, and its scores may use images on which its curves were validated (12.25).
