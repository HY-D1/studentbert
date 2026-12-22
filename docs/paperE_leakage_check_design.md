# Paper E: leakage-safe evaluation check for knowledge tracing, next-skill and dropout (design)

Written 2026-12-22, before any script or run it governs. The check script and its tests are
written after this note is committed and are tested on synthetic fixtures only. No number below
was computed from the data for this check; the processed data were not opened for it.

## Why

Prof. Hazra's plan (2026-11-25) lists for Paper E ("Does Pretraining Transfer Across Educational
Prediction Tasks?") "verify dropout reproducibility and leakage-safe evaluation". RESULTS.md 15.13
covers the first half and takes the K-censoring of 8.1 as recorded. This note fixes a check of the
second half: whether any recorded Paper E evaluation (sections 2.1, 2.2, 3, 8.1, 8.2, the section 8
Junyi dropout bullet, 15.13) can see its label, or test learners, during training or selection.

## Known before the check (descriptive, from the code at commit 71f8249)

1. Splits. Each preprocessor draws a learner-level 80/10/10 split, seed 42 by default
   (scripts/preprocess_assistments2017.py lines 64, 68 and 118 to 132;
   scripts/preprocess_ednet_zip.py lines 65, 69 and 175 to 182; scripts/preprocess_junyi.py lines
   75, 87 and 136 to 143), into one splits.json per processed dataset. Pretraining reads the train split only
   (scripts/pretrain_edubert.py line 119) and keeps the encoder at its best training MLM loss
   (lines 211 to 216); KT fine-tuning (scripts/finetune_edubert.py lines 201 to 205) and the
   downstream tasks (scripts/downstream_edubert.py lines 84 to 87) read the same file. The split is
   by learner, not by time.
2. EdNet learner ids come from member file names (u<number>), with a hash fallback for other names
   (scripts/preprocess_ednet_zip.py lines 105 to 110), so id uniqueness is checked, not assumed.
3. Dropout label. scripts/build_dropout_labels_npz.py lines 29 to 41: label 1 if and only if a
   learner's total interaction count is at or below the 25th percentile of totals among learners
   with at least --min_interactions interactions (default 5); the threshold is taken over all
   splits. The other builder, scripts/build_dropout_labels.py, uses raw CSV totals (default minimum
   20). RESULTS.md does not record which builder made each label file; commit 33058ed states that
   the eligibility minimum is 5 on all seven processed datasets. scripts/downstream_edubert.py
   lines 165 to 179 stop if any learner has no label.
4. Dropout input. The model reads the first K interactions (scripts/downstream_edubert.py lines
   108 to 110 and 120 to 121) and mean-pools the encoder states over real tokens (lines 192 to
   197). A learner with fewer than K interactions therefore gives a shorter input, and a short total
   is what label 1 means, so the input length can carry the label when the total is below K. Each
   preprocessor keeps learners with at least 10 interactions (MIN_INTERACTIONS = 10), so no input
   is shorter than K at K = 5 or 10.
5. Censoring. --window_censor (lines 94 to 101) drops learners whose total is at most K from every
   split. Only the K = 100 and 200 runs of slurm/w7_dropoutK_censored.sbatch use it; the 8.1 grid
   (slurm/w6_dropoutK_*.sbatch, K = 5, 10, 20, 50, 100, 200) and the 8.2 grid (slurm/w7_de_*.sbatch,
   K = 5 and 10) ran without it.
6. RESULTS.md 8.1 (line 377) calls K at most 50 the clean points and records the leak share only
   for K = 100 and 200. scripts/check_dropout_leak.py counts label-1 learners with total below K
   over all splits pooled and prints the share rounded to a whole percent.
7. Next-skill and KT use causal masks (scripts/downstream_edubert.py lines 209 to 221;
   scripts/finetune_edubert.py lines 88 to 101). tests/test_kt_baseline_leakage.py tests DKT, AKT
   and SAINT+, not the EduBERT models.
8. Model selection uses the validation metric only (scripts/downstream_edubert.py lines 530 to
   556). f1_at_rate (lines 254 to 266) sets its threshold from the evaluated set's own positive
   rate; RESULTS.md records no F1 value, so this is noted and not checked.

## Checks and reading rules (fixed now)

Inputs, on the cluster: ../processed/{assist2017, ednet, junyi}/ sequences.npz, splits.json and
dropout_labels.json, and the encoder checkpoints that the 8.1 and 8.2 sbatch files load. The
script prints the md5 of every input and stops if one is missing.

- L1. Length channel (primary). For each dataset and each K of the recorded grids (assist2017: K =
  5, 10, 20, 50; ednet and junyi: K = 5, 10), count, per split and per label, the learners whose
  total is below K. Reading: a (dataset, K) cell is length-clean if and only if the count is 0 in
  train, val and test. A nonzero count is reported exactly, as "n of m test learners (k with label
  1) have inputs shorter than K", with the same for train and val; recorded cells at that K are then
  not leakage-safe by this design, and whether to rerun them with --window_censor is Prof. Hazra's
  call. Known 4 implies 0 at K = 5 and 10; a nonzero count there is a finding about the data.
- L2. Label definition (descriptive). Print the _meta block of each dropout_labels.json
  (definition, min_interactions, threshold, counts, positive rate) and confirm that every learner
  in sequences.npz has a label. A label file without _meta, or a learner without a label, is a
  finding.
- L3. Split integrity. Per dataset: learner ids unique in sequences.npz; train, val and test
  pairwise disjoint; their union equal to the ids in sequences.npz. Pass if and only if all three
  hold for all three datasets.
- L4. Split provenance (descriptive). md5 and modification time of each splits.json, against the
  modification time and the stored config (processed_dir) of each encoder checkpoint pretrained on
  that dataset. Consistent if each splits.json is older than those checkpoints and the stored
  processed_dir names the same folder. Modification times are weak evidence, so L4 gives no
  verdict beyond "consistent" or "not consistent".
- L5. Train-only threshold (sensitivity, descriptive). Recompute the label threshold from the
  training split's eligible totals with the minimum and quantile of L2; count the val and test
  learners whose label would change. Reported as counts; no rerun follows from it by this design.
- L6. Causality (code test, no data). A new test, tests/test_edubert_causality.py: for
  EduBERTForNextSkill (scripts/downstream_edubert.py) and the KT model of scripts/finetune_edubert.py,
  with padded batches and in train and eval mode, changing the skill, the answer or the time bin
  at position p changes no output at positions before p. Pass if and only if the test passes; a
  failure is a finding for every EduBERT KT and next-skill result.

## Not covered (stated limits)

- Timestamp ties and the Junyi timestamp format (raw data), skills seen only in val or test (the
  skill vocabulary is built over all learners, flagged in scripts/preprocess_assistments2017.py
  lines 31 to 33), and learners shared across datasets (ids cannot show it) are not checked.
- L1 covers the input-length route only. With a full window of K interactions the input holds no
  later interactions, so the label, which depends on the total, enters only through what the
  first K interactions predict about it; that is the task, not a leak.
- The threshold is set on all splits (known 3); L5 measures its effect and does not change it.

## Run and record

One CPU job (sbatch -p short) runs analysis/paperE_leakage_check.py with a new --out folder and
writes paperE_leakage_check.md. The audit follows skill audit-outputs; the result is recorded
through a patcher as the next free 15.x section (15.14 is reserved for the Paper D stage 2
result), assigned paper "O" in tools/split_results_by_paper.py. Evidence class: pre-specified,
provided this note is committed before the script exists in the repository.
