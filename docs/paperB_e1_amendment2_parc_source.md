# E1 amendment 2: the repository PARC comes from the PED clone

Amends docs/paperB_e1_amendment1_partB.md (commit ef9a2c8). Written on 2026-12-20, before any
NLEEP or PARC score on vision features exists.

## What was found

A smoke test of the drafted scorer on synthetic data (300 rows, 64 dimensions, 10 classes; on the
Mac, no project data) showed that SFDA/metrics.py PARC_Score raises NameError: the module calls
sklearn.decomposition.PCA (line 77) and sklearn.preprocessing.StandardScaler (line 111) but imports
only `from sklearn.decomposition import PCA`, never `import sklearn`. PED/metrics.py (pinned for C7
in scripts/c7_score.py, md5 dcc07c00066b171cdf0bde42f780770f) imports sklearn, and its PARC class
has the same statements as SFDA's apart from whitespace, one print and two commented lines; its
PARC_Score also passes the rows it samples when there are more than 15,000 (not reached here: at
most 10,000 training rows per target). On the smoke data the two NLEEP functions (identical text)
gave the same value under the same numpy seed, and the PED PARC_Score ran and repeated exactly.

## Changes

- parc_repo is PED/metrics.py PARC_Score(ratio=2), unchanged. nleep_repo stays SFDA/metrics.py
  NLEEP.
- The published values are in configs/e1/e1_published_tauw.tsv (the file amendment 1 names
  configs/e1/published_tauw.tsv; renamed so it cannot be confused with the C7 file of that name).
- Known difference stated for Outcome 3: our NLEEP is the mean log probability of the true label
  (src/estimators/nleep.py, leep_from_resp), the repository's is the mean probability without
  the log; across models the two need not rank alike.

Nothing else changes: variants, inputs, outcomes and the reading rule are those of amendment 1.
