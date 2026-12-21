# E1 amendment 3: Part A references, staged checks and inputs

Amends docs/paperB_e1_nleep_parc_check_design.md (commit 318cda0) for Part A only. Written on
2026-12-20, before any Part A code or run exists. Part B is recorded in RESULTS.md 14.19.

## What was found (2026-12-20, read through the GitHub API, nothing cloned or run)

- NLEEP: the google-research folder rank_ckpt that the design names holds one file, README.md
  (6,417 bytes): checkpoint links and fine-tuning pointers, no NLEEP code. No code by the NLEEP
  authors exists to run.
- PARC: github.com/dbolya/parc (linked from the paper's README), branch main at commit
  ddfca43a84d35328897d107d6f86e860b11801ce (2022-01-11), repository size 42 KB. methods.py
  (md5 fe287d95103c7b47476b2b3816724dad as served at that commit) defines feature_reduce
  (scikit-learn PCA, svd_solver randomized, random_state 1919, iterated_power 1),
  PARC.get_parc_correlation (StandardScaler on the reduced features, one minus the row
  correlations of features and one-hot labels, Spearman of the upper triangles, times 100) and
  LEEP.forward (Eq. 2 of the LEEP paper). methods.py imports constants (md5
  1c37820cf9cc0433ce93d0052f2f4163) and datasets, which imports torch, torchvision, pandas, PIL
  and tqdm.
- Known from reading, before any run: our recorded PARC (src/estimators/parc.py) uses an exact PCA
  (numpy SVD, no sign convention) and does not standardize; the official one standardizes each
  reduced column, uses an approximate randomized PCA with scikit-learn's sign convention, and
  scales by 100. Row correlations change with the sign and scale of columns, so the design's
  1e-6 equality of ours and the official is not expected. src/estimators/parc_scaled.py (commit
  76ae079, 2026-12-18; tests/test_parc_scaled.py on synthetic data only; no score recorded)
  standardizes like the official but keeps our PCA. Also known: 14.19 Outcome 3 (ours against
  the PED repository's PARC_Score on vision features, Spearman +0.8273 and +0.3455).

## References (replace the design's "Reference code" section)

- PARC: dbolya/parc at ddfca43, cloned on the cluster outside the studentbert clone; the md5 of
  methods.py and constants.py must equal the two above, or the setup step stops. Its functions
  run unchanged; the harness calls methods.feature_reduce and methods.PARC().get_parc_correlation
  and divides by 100.
- NLEEP: the design's fallback (no runnable author code), assembled from code we did not write:
  scikit-learn PCA(n_components=32, other arguments default), scikit-learn
  GaussianMixture(n_components=K, covariance_type="diag", random_state=seed, other arguments
  default) fitted and read with predict_proba on the reduced rows, and the PARC repository's
  methods.LEEP (src "probs") on those probabilities. Reported as "NLEEP reference assembled from
  scikit-learn and the PARC authors' LEEP", never as the NLEEP authors' code.
- Import: methods is imported with the clone on sys.path. If it fails only because a package that
  datasets or utils needs is missing, the harness registers empty modules named datasets and utils
  before the import (PARC, LEEP and feature_reduce use numpy, scipy, scikit-learn and constants
  only), and the report says so. Before each LEEP call the harness sets
  constants.num_classes[case] to the case's class count; no file is changed.

## Checks (replace the PARC and NLEEP bullets of Part A)

Each case gives features F and labels y. PARC uses the probe rows of our code,
probe_indices(y, 500, seed) from src/estimators/parc.py (all rows when n is at most 500), for
every side.

- P1, PARC after the PCA: on the probe rows, Z = pca(F_probe, 32) from src/estimators/nleep.py
  (the same reduction parc.py and parc_scaled.py compute inline). Check: |parc_scaled - official
  get_parc_correlation(Z, one-hot) / 100| at most 1e-6 on every case.
- P2, PARC end to end (the design's check): |parc - official / 100| at most 1e-6 on every case,
  where official is get_parc_correlation(feature_reduce(F_probe, 32), one-hot). Reported with its
  two parts: standardization (parc against parc_scaled) and PCA solver (parc_scaled against the
  official).
- P3, PARC ranks: Spearman correlation over the cases of a group between parc and the official,
  and between parc_scaled and the official; at least 0.95 to pass (threshold set here, after
  14.19 Outcome 3 was seen).
- L1, LEEP step: given our responsibilities (gmm_diag at K, PCA 32, the case seed), |our
  leep_from_resp - the PARC repository's LEEP| at most 1e-9 on every case, for K = 4, 8 and 16.
- L2, NLEEP end to end: ours (nleep at K, dim 32, the case seed) and the assembled reference;
  Spearman over the cases of a group at least 0.95 for each K (the design's check).
- Sign question (knowledge tracing only): the assembled reference judged on the 21 rankings of
  12.3 exactly as 12.3 judges our NLEEP, next to ours.

## Inputs and order

- Part A1 (first, one CPU job, environment that imports methods):
  synthetic: 50 cases, s = 0 to 49, rng = numpy default_rng(s), C = 2 + s % 4 classes, n = 400,
  d = 64; drawn in this order: labels = rng.permutation(arange(n) % C), means =
  rng.normal(0, 1, (C, d)) * 0.25 * (1 + s // 10), X = means[labels] + rng.normal(0, 1, (n, d));
  case seed s. All checks except the sign question.
  NLP: the saved features that task4_parc_scores.jsonl (RESULTS.md 12.21) scored, both poolings,
  PARC checks only (P1 to P3), case seed the file's seed. Before any comparison our recomputed
  parc must equal the recorded score within 1e-6 on every record, or the script stops.
- Part A2 (after A1 is recorded): knowledge tracing as in the design (12.3 features for scratch
  and the 7 encoders, 7 targets, seeds 42, 1, 2), recomputed with scripts/score_task2.py
  features_like_logme at the recorded arguments (n_students 3000, max_positions 50000), on the gpu
  partition as the recorded scores were; the recomputed parc and nleep (K = 4, 8, 16) must equal
  the pinned score files within 1e-6 on every record, or the script stops. All checks.
- Recorded as the next free RESULTS.md 14.N sections (A1, then A2), assigned to Paper B.

## Reading rule (adds to the design's)

- PARC: P1 passing means our PARC code computes the official distances and rank correlation;
  then a failed P2 is attributed to its two named parts, not to an implementation error, and P3
  says how far the rankings agree. P1 failing locates an implementation difference after the PCA.
- NLEEP: L1 passing means our LEEP step equals the PARC authors' LEEP; L2 is a rank agreement
  with a reference that shares our settings (diagonal mixture, PCA 32), not the NLEEP authors'
  code, and is reported as such.
- Every check is reported per group (synthetic, NLP, knowledge tracing) with k of n cases.

## Limitations

- No NLEEP author code exists, so Part A cannot show that our NLEEP equals the authors'
  implementation; it checks our LEEP step and the mixture pipeline against external code.
- The synthetic cases test code paths, not the knowledge-tracing setting.
- The P3 threshold was set after 14.19 Outcome 3 was known.
