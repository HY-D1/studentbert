# Paper C: 12.34 with separate selection and reference runs and every cost counted

Prof. Hazra (document "Paper C: First Four Tasks", 2027-01-01), Task 2 step 4: after 12.27, do the same for 12.34. This file fixes the rules before
the script reads real data. No model is trained.

## What is known

The results of 12.34, of the corrected 12.27 (15.28) and all inputs. The corrected 12.27 already has the uninformed halving rows with the same split. No
score-informed variant has been computed with the corrected split. Evidence class: pre-specified repeat of known data.

## What changes against 12.34

| | 12.34 | here |
|---|---|---|
| StudentBERT outcome | mean test AUC of six seeds | mean of the five seeds other than the decision's |
| Quick-Tune curves and outcome | medians of the same runs | median of 2 selection runs, and median of the other runs, as in docs/paperC_evaluation_split_design.md (models with at least 4 complete runs, split 0) |
| Quick-Tune cost | median cost of one run; scoring not counted | every selection run counted; scoring counted at ratio 1 |
| Scores | plain H-score on StudentBERT, shrunk on Quick-Tune | the same, and plain and regularized H-score on Quick-Tune |
| Noise floor | repeated hyperparameter draws on Quick-Tune | not repeated; its rule needs the runs that are now split |

NLP is not rerun, as in the corrected 12.27: its outcome in 12.34 is the published result, which shares no run with the early results, and its scoring time
was already counted.

## What stays

The variants U, I0, I1a, I1b, I2 and I3, schedules (start 1, 2, 5 on StudentBERT; 1, 2, 3 on Quick-Tune), factors 2 and 3, 1,000 random orders
for U, the matching rules and the intervals (bootstrap over targets or tasks, 10,000 resamples, `random.Random(0)`) are the functions of
analysis/prior_informed_halving.py, imported and not copied.

## Reported, whatever the result

1. Every variant and schedule: compute, mean regret with interval, regret in 12.34 beside it, and whether it is on the frontier.
2. Regret at matched compute: each informed configuration minus the U configuration at the nearest compute, with interval and both computes.
3. Compute saved at matched regret, with the interval that redoes the match in each resample.
4. The cheapest U configuration that reaches the regret of the score alone.
5. Quick-Tune, scoring at ratios 0, 0.5, 1, 2, 4 and 8: per score, ratio and variant, for how many of its configurations the interval of part 2 is below zero, includes zero or is
   above zero.
6. Quick-Tune, splits 1 to 20 (100 random orders): the difference of part 2 as lowest, median and highest, and in how many splits it is below zero.

An interval that includes zero is called inconclusive. No variant, score or ratio is added after results are seen.

## Checks that stop the run

- On the recorded decisions the same code gives every StudentBERT and Quick-Tune row of 12.34 (regret and compute, within 1e-9).
- The U rows equal the halving rows of the corrected 12.27 on StudentBERT. On Quick-Tune the random orders differ, so the largest difference is printed.
- All inputs with a recorded md5 have that md5.

## Limits

- The nearest U configuration can be cheaper or dearer than the informed one. Both computes are printed. An informed configuration dearer than every U
  configuration is compared with the dearest one.
- Several variants, scores and schedules are compared without a multiplicity correction.
- The limits of docs/paperC_evaluation_split_design.md apply: 2 selection runs are noisy, and the best model is picked from noisy reference results.
