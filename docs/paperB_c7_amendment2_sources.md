# C7 amendment 2: estimator sources fixed at setup, and PED without ImageNet

Amends docs/paperB_c7_estimators_design.md (md5 8866ba38, unchanged) and
docs/paperB_c7_amendment1_ped_rescaling.md (md5 eca3f5a8, unchanged). Written on 2026-12-18,
before any C7 score is computed. It applies the design's source rule (official repository; else
the authors' printed listing; else a later paper's public code; else our own from the paper) and
amendment 1's fallback. No outcome, metric or reading rule changes.

## PED: run B is the main run

ImageNet-1k validation images were not found on the cluster (check of 2026-12-18), and Harry
decided on 2026-12-18 to treat them as unavailable ("just treat not exist"). By amendment 1, run B
(general_X = the candidate's own training features on the scored target) is PED's main run. The
report and the RESULTS.md reading say so in their first PED line, and PED's Outcome 4 values are
labelled "not the authors' rescaling". Run A is not run.

## Sources, as fixed at setup

| estimator | source | how it runs |
|---|---|---|
| SFDA | official repository TencentARC/SFDA at 3b7edf76 (SFDA/metrics.py 3a3302b6) | imported and called unchanged: SFDA_Score(X, y) |
| PED | official repository lixiaotong97/PED at e5af6e79 (PED/metrics.py dcc07c00) | imported and called unchanged: PED_Score with amendment 1's settings and general_X = X |
| TransRate | the authors' printed listing (Huang et al., ICML 2022, arXiv 2106.09362v4, appendix A.7) | transcribed line by line into src/estimators/transrate.py, eps 1e-4 as printed |
| GBC | the authors' code in google-research/google-research, stable_transfer/transferability/gbc.py at commit 5b09c22d73a9d35eb6c5d2a99b95677a45053466 (released with Agostinelli, Pándy, Uijlings, Mensink and Ferrari, ECCV 2022, the same group as the GBC paper); settings from its config_transferability_source_selection.py: gaussian_type spherical, PCA to 64 dimensions (features_targets_utils.pca_reduction: sklearn PCA, svd_solver full, output float32) | transcribed from TensorFlow to numpy into src/estimators/gbc.py, keeping its formulas exactly (including its spherical log term, which is not multiplied by the dimension, and the 1e-4 variance floor); no project environment has TensorFlow and none is installed for this |
| LEAD | no code found (search of 2026-12-18) | our implementation from the paper, a later step with its own tests; C7 rows for the other four estimators do not wait for it |

The design said no official GBC code was found on 2026-12-14; the stable_transfer code was found on
2026-12-18. The report labels each source as above (official, authors' listing, authors' code
transcribed, ours).

## Harness rules

- SFDA_Score and PED_Score get a fresh copy of the features on every call (SFDA_Score writes in
  place). Labels must be the integers 0 to K-1 or the harness stops.
- The two repositories both name their modules metrics, utils and models; the harness loads each
  repository's metrics module in turn and clears those names in between, so neither sees the
  other's code. The md5s of the files it loads are pinned and printed.
- Scores are on the C6 training features (at most 10,000 per target), the same array C6 used for
  H-score and LogME; features and labels are checked against C6's extract log and splits file as
  scripts/c6_score.py does.

## Order

This amendment, then the scorer (scripts/c7_score.py) and its tests, were written in the same
session on 2026-12-18; no C7 score on real features exists before Harry commits both.
