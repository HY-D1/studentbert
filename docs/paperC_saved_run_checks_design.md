# Paper C Tasks 1 and 4: saved models, one-class runs, and the sentence on reruns in 12.22

Prof. Hazra (document "Paper C: First Four Tasks", 2027-01-01), Task 1 (what was saved) and Task 4 item 3 (does a run
predict only one class). Written on 2027-01-01, before `analysis/paperC_saved_run_checks.py` was written. No model is trained or run.

## What is known

- Listed on the cluster on 2027-01-01: a model file exists for 336 of 336 StudentBERT runs.
- The list of `tools/ft_rerun_top.py` (197f79284ff2b93291ffc4fd03650516) compares a run with the largest class only, and shows 2 of 20 at the listed
  epoch. Read from the same list afterwards: with the smaller classes, 12 of the 20 have exactly one such run. For RTE and QNLI this
  follows from the largest share; for MNLI the other shares were inferred from repeated accuracies of other runs, not counted.
- 12.22 says that every StudentBERT run "was run twice (campaigns TG1 and N3000P)". In executions.tsv each run has one job, listed
  once for test AUC and once for calibration error. 36 runs also have an older copy in campaign W6, which is excluded there.

- While the script was written, part A was tried on the Mac on the recorded executions.tsv and cost table, without the model files: one
  job per run, 36 older copies, hours equal. Part B was tried on made-up data only.

Evidence class: descriptive. The 12 of 20 was known before; the class counts and the numbers for all 630 pairs were not.

## A. StudentBERT runs and models

Rows of executions.tsv chosen exactly as in `analysis/kt_finetune_cost.py` (12.22). Reported: runs, jobs per run, rows per run by metric, runs with an
older copy, runs whose model file exists and is not empty, and the GPU hours with each job counted once. The
hours must equal the recorded kt_finetune_cost.tsv within 1e-9, otherwise the run stops. File contents are not checked.

## B. One-class runs

- The validation rows of each task and seed are drawn again with the functions of `scripts/task4_early_ft.py`. The md5 of the rows and the
  share of the largest class must equal those in both run files, and the class names must be the expected ones, otherwise the run stops. Then the rows of each class are counted.
- A run looks like a one-class run at an epoch if its number of correct rows equals the count of one class. Predictions were not
  saved, so this is a sign and not a proof; a normal run can hit a class count by chance, most easily on RTE (277 rows).
- Reported: for the 20 largest differences, the class counts, and for each campaign the class that is matched at the listed epoch. For all 630
  pairs, at the epoch of their largest difference: one-class run in neither, exactly one, or both, for the 20 largest and the other
  610, and per task. Pairs with no difference are taken at epoch 1.

## Limits

This describes the recorded runs and does not show why a run ends in one class. It does not separate GPU arithmetic from a changed data or
encoder file (12.33, 15.17).
