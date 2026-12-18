# LogME in this repository: centered features and labels (an intercept)

## What the code does

- `src/estimators/logme.py:33-34` (`_prepare`) subtracts the column means from the features
  (`Fc = F - F.mean(axis=0, keepdims=True)`) and the mean from the label vector
  (`yc = y - y.mean()`) before the SVD and the evidence maximization.
- `logme()` (`src/estimators/logme.py:92`) calls `_prepare` once, so the whole target is
  centered. `logme_per_group()` (`src/estimators/logme.py:107`) calls it per group
  (lines 126 and 131), so each group gets its own feature and label means.
- `scripts/task4_score.py` (`logme_multiclass`) scores one binary indicator column per class
  with `logme()` and averages; each column is centered the same way.
- The earlier implementation, `scripts/compute_logme.py:41-42`, also centers both.
- Degrees of freedom: by default the Gaussian likelihood counts `n` samples
  (`src/estimators/logme.py:45`, `dof = n`); `centred_dof=True` counts `n - 1` for the removed
  mean. The default is used unless a caller passes the flag.

## How it differs from the published form

You et al. (LogME, ICML 2021) fit the Bayesian linear model `y = F w + noise` to the raw
features, with no bias term and no centering. Centering both `F` and `y` is equivalent to adding
an unpenalized intercept to that model (the intercept is profiled out at its least-squares
value), so the evidence here is the evidence of a linear model with an intercept. The two forms
agree only when the features and labels already have zero mean. With centering, a constant
shift of a feature or of the labels does not change the score; in the published form it can.

## Label for every LogME number in this repository

Every LogME value produced by the code above, in RESULTS.md and in the split result files, is
"LogME with intercept (centered features and labels)", not the uncentered published form.
No uncentered LogME has been computed here. The published_logme rows of RESULTS.md section 13
are external values copied from Bassignana et al. (EMNLP 2022;
configs/task4/bassignana2022_table2.tsv), not produced by this code, and this label does not
cover them.
