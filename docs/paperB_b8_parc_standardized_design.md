# Paper B B8: PARC rescored with standardized features (design)

Drafted 2026-12-21 and finalized 2026-12-22, when Harry decided to run it (context decision log;
where any result appears in Paper B stays Prof. Hazra's).

Basis read on 2026-12-21: repo HEAD 3b4cf3f, RESULTS.md md5 fe4b5475437de7d11b1318b3bd6ebab1.
Every "line" below is a line of that RESULTS.md or of the named file at HEAD 3b4cf3f.

## Why

- Plan row B8 (context/plan_finish_papers_2026-12-19.md line 44): "amendment, new KT and NLP
  scorer wrappers (the old ones are pinned), CPU jobs, 15.x correction", waiting on her yes.
- Item 7 of the update Harry sent on 2026-12-20 (context/weekly_update_2026-12-19.md line 29;
  the wording as sent, lines 60 to 63): our PARC computes feature distances from unscaled PCA
  features, the original implementation standardizes them first, and he asked whether to rescore
  PARC and record it next to the current numbers. No answer yet; Harry decided on 2026-12-22 to
  run it without waiting.
- This note amends docs/parc_design.md (md5 359effa3f201685de2cfcd48dbcb5bc8, pinned in
  RESULTS.md 12.21, line 2140) by adding one variant. That file, 12.21 and every recorded PARC
  number stay as they are.

## What is known

Code (md5s checked on 2026-12-21):

- src/estimators/parc.py (7a0cc68bd4b9392c70070b31190badc5, pinned in 12.21 line 2141): centers
  the probe rows, exact SVD, keeps up to 32 components (lines 56 to 61), then computes the
  distances on those components without scaling them (lines 64 to 68).
- src/estimators/parc_scaled.py (bc44ab07fab6d4ea9589f5e8e31db218, commit 76ae079, pinned in
  14.22 line 7161 and 14.23 line 7263): imports probe_indices, N_PROBE and DIM from parc.py (line
  6) and repeats its SVD, distance and rank code; `diff` of the two files shows one added step,
  the per-column standardization of the components (lines 23 and 24).
- tests/test_parc_scaled.py (87ab8d8999cadc2f72086cbdd37ec38d) checks parc_scaled against a
  StandardScaler recipe within 1e-12 (line 34) and that the score moves on uneven columns (line
  42). It does not test a change of ranking.
- The scorers behind 12.21, pinned there (lines 2141 and 2142), are not edited:
  scripts/score_parc.py (4bcfccd6a14b6add6b9a4af26d6c0293; parc at line 55, estimator
  parc_kt_causal) and scripts/task4_score_parc.py (ff529ab75b1e1bb0a19ce2bbbe23f33d; parc at line
  34, estimator parc). Hence new wrappers.

Recorded results:

- 12.21 (pre-specified): recorded PARC on knowledge tracing (KT), pretrained view rho -0.2347
  over 21 rankings, top-1 1/21, 5 negative picks (line 2161); practical view rho -0.2596 (line
  2162). On NLP, frozen gold +0.2821 and tuned gold -0.0131 over 30 rankings (lines 2172 and
  2173). Score files: tg1_parc_kt_<target>.jsonl (7 files) and task4_parc_scores.jsonl (md5s at
  lines 2145 to 2150).
- 14.22, Part A1 (pre-specified), NLP, 210 records (line 7177; read lines 7197 to 7205): P1 holds
  on 210 of 210, so parc_scaled computes the official distances and rank correlation after the
  PCA. The difference from the official has a standardization part up to 3.2e-01 and a
  PCA-solver part up to 2.0e-02. Spearman with the official over the 210 cases: +0.9465 for the
  recorded parc, +0.9921 for parc_scaled.
- 14.23, Part A2 (pre-specified), KT, 168 cases (line 7285; read lines 7351 to 7360): P1 holds on
  168 of 168; standardization part up to 1.1e-01, PCA-solver part up to 7.3e-03; Spearman with the
  official +0.8130 (parc) and +0.9164 (parc_scaled).
- Together: parc_scaled is the official computation except for the PCA solver, and the recorded
  PARC differs from parc_scaled by the standardization alone. These agreements pool all cases
  across targets; none says how either variant ranks candidates against a gold.
- 15.1 PB-1 (lines 7492 to 7501; table lines 7696 and 7697): negative-pick counts depend on the
  sign source. Recorded PARC: pretrained 5 under the evaluator sign, 6 under the builder sign;
  practical 3 and 4. The one cell where the two signs differ is junyi n3000 src:assist2017
  (lines 7495 and 7496).
- 14.19 (vision, C6 standard zoo): its parc_ours is the same unscaled parc (scripts/e1_score.py
  lines 19 and 68 to 69). Not in B8 (decision 3 below).

Already computed, not yet judged against any gold: the P2_standardization rows of
benchmark_final/e1_parta/e1_parta_a1.tsv (927c254a101268cfaefb690a20a30109, 14.22 line 7163) and
benchmark_final/e1_parta/e1_parta_a2.tsv (ae426bc12d84bdc144b4f908ffc1a808, 14.23 lines 7267 and
7268) hold,
per case, the recorded parc (column "ours") and parc_scaled (column "reference") at full precision
(analysis/paperB_e1_parta.py lines 189 and 336; analysis/paperB_e1_parta2.py lines 213 and 229).
14.23 calls parc_scaled "in no recorded result" (lines 7356 and 7357). A text search of the
project's reports, context, inbox, analysis, scripts and benchmark_final folders on 2026-12-22 found
parc_scaled compared only with the official PARC (14.22, 14.23), never ranked against a gold; Harry
confirms this before the commit, and any such look is stated in the report.

## What would be computed

The comparison that isolates the mechanism: parc against parc_scaled on the same cases, the same
features, the same probe rows (probe_indices at the same seed), the same PCA (same SVD, 32
components), the same distance and rank code, and the same gold, evaluator, tie rules and
metrics. The only difference is lines 23 and 24 of parc_scaled.py.

Cases (fixed): KT, scratch and the 7 full encoders on the 7 targets at estimator seeds 42, 1 and 2
(168 cases; 12.21 line 2136). NLP, the 105 Task 4 feature files with two poolings (210 records;
14.22 lines 7144 and 7145): 7 encoders on agnews, airline, mnli, qnli and rte (14 rows each in
configs/task4/bassignana2022_table2.tsv; SciERC excluded in 13.1, line 3968) at seeds 42, 1 and 2.
Settings as docs/parc_design.md: probe of 500 with at least two per class, PCA to 32, probe seed
the estimator seed (KT) or the feature file's seed (NLP), no depth heuristic.

Step 1, KT scores: new scripts/score_parc_scaled_kt.py, one job per target, CPU. It reads the
Part A2 features kept at /projects/algl/dai.hany/e1_parta2/features/<target>/ (manifest.jsonl and
one npz per candidate and seed; analysis/paperB_e1_parta2.py lines 98 to 117; kept by decision,
context/decisions_log.md line 309). It stops before writing unless: the recorded
tg1_parc_kt_<target>.jsonl has its 12.21 md5; every npz has its manifest md5; the manifest
covers exactly the 24 (candidate, seed) pairs of the recorded file with the recorded
sample_fingerprint and positions_used (as analysis/paperB_e1_parta2.py lines 173 to 195); every
case has probe 500 and PCA 32; the recomputed parc equals the recorded score within 1e-6 (the
recorded tolerance of 14.23, line 7279); and parc_scaled equals the e1_parta_a2.tsv
P2_standardization "reference" of the same case within 1e-6. Each record is the recorded record
with estimator parc_scaled_kt_causal, the new score, the parc_scaled info and its scoring time.
Output tg1_parc_scaled_kt_<target>.jsonl; an existing output is refused.
Fallback, only if the features folder is gone or an npz md5 fails: the same wrapper extracts
with scripts/score_task2.py features_like_logme (md5 9fc21193f246aaff2c40178cef75251b) at the
recorded arguments (n_students 3000, max_positions 50000) on the gpu partition, 7 GPU jobs as in
12.21 (slurm/generators/gen_parc_jobs.sh), and every gate above still applies.

Step 2, NLP scores: new scripts/task4_score_parc_scaled.py, one CPU job. It reads the Task 4
feature files (/projects/algl/dai.hany/task4/features in task4_score_parc.py line 10; that this is
still the folder 14.22 read is Unverified) and stops unless: task4_parc_scores.jsonl has md5
5ebda1c51835cba7eca0b45a4b33e6a6; there are 105 files and each (file, pooling) key appears once in
the recorded file; features are finite (as task4_score_parc.py line 31); the recomputed parc
equals the recorded score within 1e-6 (14.22, line 7170); and parc_scaled equals the
e1_parta_a1.tsv nlp P2_standardization "reference" of the same case within 1e-6. Records as
task4_score_parc.py with estimator parc_scaled. Output task4_parc_scaled_scores.jsonl.

Interpreter for steps 1 and 2: qt, the environment of 14.22 and 14.23 (lines 7150 and 7242), so
the cross-check against the e1_parta tables compares like with like.

Step 3, evaluation, existing code unchanged:
- KT: analysis/evaluate_estimators.py (932d47edb25ee618c9af0b241e77eb22) on the 7 recorded and 7
  new KT files, benchmark_final/executions.tsv (92a3e5250b50727f911fe6f09d4b225b, 14.23 line
  7279), defaults margin 0.001 and 20,000 resamples (lines 220 and 221). Stops unless its
  parc_kt_causal rows equal benchmark_final/parc_estimators_summary.tsv
  (d2a05f591c19c208778469ba542179ff, 12.21 line 2144) apart from timing columns, and its other
  rows equal the 12.7 summary (md5 a82f6da1cd995a4d13fd4c6a825969a6, parc_report.py line 27).
- NLP: analysis/task4_evaluate.py (bcb74e0ded1b80212dba8e2a3b9d71b5) run twice, on the recorded
  file (must reproduce benchmark_final/task4_parc_summary.tsv, 9f83da2b69115ea0d0d6d6d406ba102b,
  12.21 line 2145, apart from timing columns) and on the new file.

Step 4, report: new analysis/paperB_b8_parc_scaled.py reads only the pinned score files and the
evaluator outputs, prints settings and input md5s, and computes the outcomes below.

## Outcomes and reading rules (fixed before any parc_scaled ranking is judged)

Per-ranking values: the rho column of the evaluator cells files, written at full precision
(evaluate_estimators.py lines 298 to 302; task4_evaluate.py lines 155 to 161). The script stops
unless each estimator's mean rho, rounded to 4 dp, equals its summary row and the parc rows equal
12.21 (lines 2161, 2162, 2172 and 2173). Arithmetic in Decimal from full-precision values, rounded
once to 4 dp, ties half away from zero; no displayed value is subtracted. Interval: 95% cluster
bootstrap, equal-tail (analysis/intervals.py cluster_ci and equal_tail, lines 10 to 34), 20,000
resamples, seed 0, clusters the 7 KT targets or the 5 NLP tasks, with the leave-one-cluster-out
range beside it (as analysis/paperB_stats.py line 158). Domains are read separately and never
pooled.

O1, primary, one per domain: the paired difference rho(parc_scaled) minus rho(parc), per ranking,
against the fine-tuned gold: KT pretrained view (21 rankings), NLP tuned gold (30 rankings). Report
the mean, the interval, the range, and k of n rankings above, below and exactly equal. Reading:
an interval wholly above zero reads "on this benchmark the standardization raises PARC's agreement
with the fine-tuned gold"; wholly below zero, "lowers it"; spanning zero, inconclusive, and no
difference is claimed.

O2, secondary, the sign question for PARC (the rule 14.23 used for NLEEP): the mean rho of
parc_scaled, and of the recorded parc, on the same two sets of rankings, each with the same
interval.
Reading: if parc_scaled's KT interval lies wholly below zero, the negative KT ranking of 12.21
does not come from the omitted standardization; if it spans zero, inconclusive; if wholly above,
reported as found. The same rule is read on the NLP tuned gold. It says nothing about the PCA
solver, the probe size or the features, which both variants share.

O3, descriptive: the KT practical view and the NLP frozen gold, the O1 difference with the same
interval, no reading rule.

O4, descriptive: the full 12.21 rows for parc_scaled next to the reproduced parc rows (every
column the evaluators print, both views and both golds), the own-encoder picks, and the top
pretrained pick per target and seed in the 12.21 format (highest score, ties broken by candidate
name, as analysis/parc_report.py line 67).

O5, descriptive, the size of the mechanism: within each ranking, the Spearman between the parc and
parc_scaled scores over the candidates (KT 7 encoders, scratch left out; NLP 7 encoders): mean,
lowest, highest, the number of rankings with the same order, and the number where the top pick
changes.

Negative picks (in O4): under the evaluator sign (evaluate_estimators.annotate, line 100, a fresh
random.Random(0) per cell, line 106), as 12.21 prints them, and under the builder sign, computed
as the evaluator count plus the rankings whose pick is assist2017 on junyi (the only cell where
the signs differ, 15.1 lines 7495 and 7496). Check: this rule gives the recorded parc 6
(pretrained) and 4 (practical), as 15.1 lines 7696 and 7697; the script stops otherwise. Each
count names its source.

## Runs

- Test job: 1 CPU job (short partition) running the new tests, "N passed, 0 failed".
- KT scoring: 7 CPU jobs, one per target, 24 cases each, each case 50,000 rows of 256 dimensions
  (14.23 lines 7240 and 7241). Time per job Unverified (each case is one SVD of a 500-row probe
  and two 500 x 500 correlation matrices).
- NLP scoring: 1 CPU job, 210 records. Time Unverified.
- Evaluation and report: 1 CPU job.
- Patcher: 1 CPU job, three runs (ok, skip, skip).
- Total 11 CPU jobs, no GPU. Fallback only: 7 GPU jobs (step 1). No generator is needed: the
  cluster block submits the jobs with sbatch --wrap.
- Harry hours: 4.5 h in the plan (plan line 44); an estimate, Unverified.

Files written later (none exists yet):

- docs/: this note, committed before any of the files below.
- scripts/score_parc_scaled_kt.py and scripts/task4_score_parc_scaled.py (the wrappers).
- analysis/paperB_b8_parc_scaled.py (gates of step 3 and outcomes O1 to O5).
- tests/test_score_parc_scaled_kt.py, tests/test_task4_score_parc_scaled.py and
  tests/test_paperB_b8_parc_scaled.py on synthetic fixtures, at least one per definition: each
  gate, the paired difference, the cluster interval and range, k of n, the within-ranking
  agreement, the pick tie rule and the builder-sign count.
- tools/patches/patch_results_section15_<N>_b8_parc_scaled.py writing a new 15.x correction (its
  number is the next free one when written), the matching "15.<N>": "B" entry in
  tools/split_results_by_paper.py, and the regenerated split files. 12.21 is not changed, so the
  12.21 pin in analysis/make_paperB_assets.py (lines 71 and 72) holds.

## Evidence class and limits

- Pre-specified once this note is committed to docs/ before the wrappers or the report compute
  any result. Disclosed: the per-case parc_scaled scores already exist in the e1_parta tables and
  their agreement with the official is recorded (14.22, 14.23); outcomes O1 to O5 are fixed
  knowing that, and no evaluation of parc_scaled against a gold is recorded.
- parc_scaled is not the official end to end: the PCA-solver part remains (up to 7.3e-03 on KT and
  2.0e-02 on NLP; 14.23 line 7285, 14.22 line 7177).
- The KT features come from the kept Part A2 folder, which no RESULTS.md section pins (decisions_log
  line 309); the recorded-score gate ties them back to 12.21.
- Clusters are few (7 targets, 5 tasks), so intervals can be wide. Two primary tests, one per
  domain, no multiplicity correction.
- The comparison isolates the standardization only: PCA dimension, probe size and the depth
  heuristic stay as docs/parc_design.md fixes them. Vision PARC (14.19) is not covered.

## Decisions taken (Harry, 2026-12-22)

1. Rescore now, without waiting for Prof. Hazra (item 7 of the update sent 2026-12-20 asked her).
2. The 15.x section keeps both variants; whether the standardized numbers appear in Paper B beside
   the recorded PARC rows (Tables 3 and 5 take PARC from 12.21, analysis/make_paperB_assets.py line
   29), in their place or not at all is Prof. Hazra's call.
3. Vision PARC (14.19, parc_ours, 22 target and model pairs) is not included; it would need its own
   wrapper.
4. Primary views as above: KT pretrained view and NLP tuned gold; the KT practical view and NLP
   frozen gold are descriptive.
5. The official end-to-end PARC is not added as a third variant; its agreement with parc_scaled is
   already recorded (14.22, 14.23).
