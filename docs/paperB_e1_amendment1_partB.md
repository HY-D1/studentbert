# E1 amendment 1: Part B on the C6 standard zoo

The E1 design (docs/paperB_e1_nleep_parc_check_design.md, committed in 318cda0 before any E1 code
or run) fixes Part B in outline: NLEEP and PARC weighted Kendall tau on the C6 standard zoo with
the published golds, next to published values copied into a pinned TSV, "reproduced" meaning
within 0.1 of the published value on every target compared, and Part B read only together with
Part A. This file fixes what that outline leaves open, before any NLEEP or PARC score on vision
features exists. Written on 2026-12-20. Part A (reference code that needs a download) is not run
and is not changed here.

## What is known when this file is written

- C6 (RESULTS.md 14.14): the standard-zoo features (training features, at most 10,000 per target)
  and golds; C7 (14.15): SFDA, PED, TransRate, GBC and LEAD on the same features, with weighted
  tau against the LogME Table 5 accuracies next to published values (configs/c7/published_tauw.tsv).
- The published values below. No NLEEP or PARC score on any vision feature exists.
- The SFDA and PED repositories cloned for C7 (pinned in scripts/c7_score.py, REPO_FILES) contain
  their own NLEEP and PARC functions (SFDA/metrics.py NLEEP and PARC_Score); the SFDA paper says it
  re-implements NLEEP in its framework, so these functions produced its NLEEP column.

## Published values (configs/e1/published_tauw.tsv, pinned by md5)

Checked against the rendered PDF pages on 2026-12-20:

- Shao et al. 2022 (SFDA, arXiv 2207.03036 v2, PDF md5 6b0f82e57fb5be8b65b79f677fe1c5a3), Table 1,
  page 10: NLEEP CF-100 0.823, Pets 0.599. No PARC row.
- Hu et al. 2024 (LEAD, arXiv 2507.14559 v1, PDF md5 c69fe090344ec2b04ae9717f7eda61e5), Table 1,
  page 6: Nleep CIFAR100 0.686, Pets 0.686; PARC CIFAR100 -0.092, Pets 0.114.

The two NLEEP values on CIFAR-100 differ by 0.137, more than the 0.1 bar, so each paper is a
separate reference with its own verdict; neither is preferred. Their zoos are the 11 supervised
CNNs of the C6 standard zoo (LEAD adds DenseNet-161) and their golds are their own fine-tuning
results. The original NLEEP and PARC papers report other benchmarks and are not used.

## Scores

Inputs: the C6 standard-zoo training features of cifar100 and pets (the two targets with
published values), each checked against its extract_log md5, with the training labels checked
against the splits file, as scripts/c7_score.py does. One score per (target, model, variant):

- nleep_ours_k4, nleep_ours_k8, nleep_ours_k16: src/estimators/nleep.py at the settings recorded
  for knowledge tracing (12.3): PCA to 32 dimensions, K = 4, 8, 16, seed 42.
- nleep_ours_pub: src/estimators/nleep.py at the published settings as the SFDA evaluation script
  sets them: PCA dimension = the number of components sklearn PCA(n_components=0.8) keeps on the
  same features, K = 5 x classes (1 x classes on pets, as SFDA/evaluate_metric_group1_cpu.py line
  85), seed 42. Our mixture stays diagonal; the SFDA function's is full covariance.
- nleep_repo: SFDA/metrics.py NLEEP unchanged, component_ratio 5 (1 on pets); numpy's global
  random state is seeded with 42 before each call, since sklearn GaussianMixture then draws from it.
- parc_ours: src/estimators/parc.py at the recorded settings (probe 500 with at least two rows per
  class, PCA 32, seed 42).
- parc_repo: SFDA/metrics.py PARC_Score(ratio=2) unchanged (all training rows, PCA 32 by sklearn,
  features standardized after PCA, result times 100).

A score that is not finite or raises is recorded as not scorable; a variant with any unscorable
model on a target is reported and left out of that target's comparisons.

## Outcomes

1. Weighted tau (scipy.stats.weightedtau, defaults, as analysis/paperB_c7_estimators.py tau_w) of
   each variant against the published golds of configs/c6/logme2021_table5.tsv (9 of the 11
   models; the "published golds" of the E1 design), per target, next to the published values.
2. The same against the C6 standard-zoo gold (mean over seeds 42, 1, 2, all 11 models),
   descriptive.
3. Agreement on identical inputs, descriptive: Spearman correlation over the 11 models per target
   between nleep_ours_pub and nleep_repo, and between parc_ours and parc_repo; and the largest
   absolute difference of parc_ours and parc_repo divided by 100 (scales differ by the factor 100).

## Reading rule

- For each variant and each paper that reports the estimator: "within 0.1 of <paper>" if its
  Outcome 1 weighted tau is within 0.1 of that paper's value on both targets; otherwise the two
  differences are reported.
- If a repo variant is within 0.1 of a paper and the matching ours variant is not, the report
  says our settings or implementation differ from that paper's in a way that changes the ranking.
  If neither is, the difference lies in inputs or golds (our features, zoo, fine-tuning) and Part
  B cannot judge our implementation. If both are, Part B finds no sign of an implementation
  difference.
- As the E1 design fixes, Part B alone does not establish that our code computes the published
  estimator; that needs Part A. Outcome 3 compares our code with the SFDA repository's
  re-implementation, not with the original authors' code.

## Runs and compute

- scripts/e1_score.py: one CPU job per (target, variant group); nleep_repo and nleep_ours_pub on
  cifar100 (K = 500) run one job per model (11 jobs; the SFDA paper reports about 1.7e4 s for its
  11 CIFAR-100 NLEEP scores). Each job prints the node and thread count, since mixture fits may
  depend on them (14.18 found the logistic refit does); there is no rerun gate.
- analysis/paperB_e1_partb.py: outcomes 1 to 3 from the score files, pinned inputs.
- Tests on synthetic fixtures. Recorded as the next free RESULTS.md 14.N section, Paper B.

## Limitations

- Different golds and fine-tuning from both papers; LEAD's zoo has one more model.
- Seed 42 only for the mixture fits; NLEEP at other seeds may rank differently.
- The PARC variants differ by design (probe size and standardization); B8 (her decision on the
  standardized PARC) is not decided here and nothing recorded is rescored.
- Part A not run; see the reading rule.
