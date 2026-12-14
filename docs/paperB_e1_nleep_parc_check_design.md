# E1: are our NLEEP and PARC implementations correct?

Prof. Hazra (task list of 2026-11-30, Paper B, E1): add a sanity check that our NLEEP and PARC
implementations reproduce a published result, since their negative correlations may look like
bugs; she is not sure and asks for a double check. This file fixes the reference code, the inputs,
the checks and the reading rule before any E1 code or run exists. Written on 2026-12-14.

## What is known

- Our code: src/estimators/nleep.py (md5 dd97910f0fc28f03ac70eacbfc339c99; PCA to 32
  dimensions, a diagonal-covariance mixture fitted by EM from k-means++ starts under a fixed seed,
  then LEEP on the responsibilities) and src/estimators/parc.py (md5
  7a0cc68bd4b9392c70070b31190badc5; settings in docs/parc_design.md, RESULTS.md 12.21).
- Results: NLEEP on knowledge tracing ranks negatively (12.3: mean Spearman -0.1837, -0.1531 and
  -0.3197 for K = 4, 8 and 16 over 21 rankings); PARC on knowledge tracing and NLP is in 12.21. The
  KT scores are in tg1_task2_kt_<target>.jsonl and tg1_parc_kt_<target>.jsonl, and the NLP PARC
  scores in task4_parc_scores.jsonl (md5s in RESULTS.md 12.21 and in the sections that pin the
  task2 files).
- A code reading compared both with their published formulas; no numerical check against
  reference code exists.

## Reference code (searched on 2026-12-14; confirmed when the setup step clones it)

- NLEEP (Li et al., CVPR 2021): the paper's arXiv v4 links official code in the google-research
  repository, folder rank_ckpt (contents not yet opened).
- PARC (Bolya, Mittapalli and Hoffman, NeurIPS 2021): official code released through the paper's
  project page (dbolya.github.io/parc).
- Both are cloned on the cluster outside the studentbert clone at a commit pinned in the setup log,
  with the md5 of every file used, and run unchanged through a new harness script. If a reference
  cannot be run (for example a framework it needs is missing from every project environment), the
  setup log says so and that estimator's Part A uses an independent implementation written from
  the paper (scikit-learn PCA and GaussianMixture for NLEEP), labeled as such.

## Part A: implementation check on identical inputs (CPU, now)

Inputs: (i) 50 synthetic labeled datasets (Gaussian classes, numpy default_rng seeds 0 to 49);
(ii) the knowledge-tracing causal features of 12.3 for the 7 sources, 7 targets and seeds 42, 1, 2,
recomputed with src/estimators/features.py unchanged; (iii) for PARC, the saved NLP features 12.21
scored. Before any comparison, our recomputed knowledge-tracing scores must equal the recorded
ones (the pinned score files above) within 1e-6, or the script aborts.

- PARC: ours and the reference on the same probe rows and the same PCA dimension (32). Check: the
  absolute difference is at most 1e-6 on every case. If the reference cannot take a given probe or
  dimension, both sides run at the reference's own settings through our function's arguments, and
  the report says which.
- NLEEP, LEEP step: given the same mixture responsibilities, our leep_from_resp and the
  reference's LEEP computation agree within 1e-9 on every case.
- NLEEP, end to end: ours and the reference, each with its own mixture fit, at K = 4, 8 and 16 and
  PCA 32. EM can stop at different local optima, so equality is not expected; the check is the
  Spearman correlation between the two sets of scores over all cases, at least 0.95 for each K.
- The sign question: the reference's scores judged against the fine-tuned gold on the 21
  knowledge-tracing rankings (12.3 judging, unchanged), next to ours. If the reference also ranks
  negatively, the negative correlation is a property of the estimator on these features.

## Part B: a published result (after the C6 features exist)

On the C6 standard zoo (docs/paperB_c6_vision_design.md) with the published golds, NLEEP and PARC
weighted Kendall tau (scipy.stats.weightedtau, defaults) next to the published values for the
same zoo and targets, copied into a pinned TSV with paper, table and page for every number and
checked against the PDF before the script runs. If no published value exists for an estimator on
this zoo, Part B is not run for it and the report says so. "Reproduced" means within 0.1 of the
published value on every target compared; otherwise the differences are reported.

## Reading rule (fixed here)

- Part A passes for an estimator if all of its checks above pass. Then the report says our
  implementation computes the published estimator and the negative knowledge-tracing correlations
  are not implementation errors.
- A failed check is reported with where the two sides diverge (PCA, mixture fit, LEEP step,
  distances or the final correlation). Any fix is a new design; nothing recorded is changed here.
- Part B is read only together with Part A: if Part A passed and Part B differs, the difference is
  attributed to inputs or settings (features, preprocessing, probe size), not to the
  implementation.

## Runs and compute

- Part A: 7 CPU jobs (short partition), one per target, recomputing the features and scoring both
  sides; the synthetic and NLP cases in one more CPU job. Time Unverified.
- Part B: one CPU job after the C6 features are recorded.
- Recorded as the next free RESULTS.md 14.N section (Part B as a later section), assigned to
  Paper B in tools/split_results_by_paper.py.

## Limitations

- The end-to-end NLEEP check is a rank agreement, not equality, because the mixture fits differ.
- The synthetic cases test the code path, not the knowledge-tracing setting; the knowledge-tracing
  and NLP cases test our settings, which may differ from the papers' defaults.
- Part B depends on C6 and on published values for this zoo existing.
