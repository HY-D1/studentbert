# Paper E: ASSIST2017 dropout at K = 20 and 50 with window censoring (design)

Written 2026-12-22, before any run it governs. The generator, the analysis script and its tests are
written after this note is committed, and are tested on synthetic fixtures only.

## Why

RESULTS.md 15.15 (L1, the length channel) found 6 of 8 dropout cells length-clean. ASSIST2017 at
K = 20 and K = 50 are not: at K = 20, 3 of 1366 train learners have a total below K; at K = 50, 10
of 1366 train and 1 of 172 test learners do; all of them have label 1. The input is the first K
interactions (scripts/downstream_edubert.py lines 120 to 121), so for those learners the input
length shows the label. By the 15.15 reading rule the recorded 8.1 cells at K = 20 and 50, and the
15.13 deterministic reruns of them, are not leakage-safe, and whether to rerun them with
--window_censor was left open. Harry decided on 2026-12-22 to run it (context decision log; how any
result enters Paper E stays Prof. Hazra's).

## Known before the runs (descriptive)

- --window_censor (scripts/downstream_edubert.py, md5 c0c5e229037a045ae1e056510f204923, lines 94
  to 101 and 435 to 436) keeps, in every split (train, val and test, lines 498 to 500 and 515 to
  517), only learners with total > K, and prints one line per split: `window_censor: kept X/Y
  students with total_len > K`. It removes learners with total equal to K as well as those below
  K, so it removes at least the 15.15 L1 counts.
- No recorded 8.1 grid run uses it (15.15: the three w6 grid files hold no --window_censor; only
  the K = 100 and 200 runs of slurm/w7_dropoutK_censored.sbatch do).
- The 15.13 deterministic, uncensored values at K = 20 and 50 (RESULTS.md 15.13 per-seed table):
  indomain minus scratch -0.0390 [-0.0748, -0.0190] at K = 20 (0 of 3 seeds positive) and -0.0372
  [-0.0651, +0.0007] at K = 50 (spans zero); ednet minus scratch spans zero at both K; junyi minus
  scratch -0.0276 [-0.0452, -0.0044] at K = 20 and +0.0045 [+0.0005, +0.0072] at K = 50.
- Inputs as checked by 15.15: ../processed/assist2017 sequences.npz
  0006239d1f187ebaccfee00f6329ae2e, splits.json 9868cd385233334a521209428434c105,
  dropout_labels.json 818fb85ca429e396c065d30bace9f7b7; encoders (../checkpoints)
  edubert_assist2017_pretrain_full_encoder.pt e44d549fe95b71a49607f77808796286,
  edubert_ednet_pretrain_full_encoder.pt aa1f3f581b7a37c689f742fc9cc99e44,
  edubert_junyi_pretrain_full_encoder.pt df122098183e4ab48963872d9b2a1a54.

## Runs

24 runs: ASSIST2017; K in 20, 50; conditions scratch, indomain (assist2017 encoder), ednet, junyi;
seeds 42, 1, 2; 30 epochs. Each is the 15.13 stage B1 command
(slurm/generators/gen_paperE_dropout_det.sh) through the deterministic wrapper
scripts/downstream_edubert_det.py (md5 a3590ea0f75a23b797d81b51b6ba4f37, unchanged) with two
changes: `--window_censor` is added, and the run_type prefix is detc_
(detc_<condition>_dropout_k<K>_seed<S>), so no 15.13 log or checkpoint is overwritten. No --wandb;
one run per job; v100-sxm2; 1 h wall and 32G per job, as stage B1. A new generator,
slurm/generators/gen_paperE_dropout_censored.sh, writes the 24 sbatch files to a drip queue on a
login node's /tmp; logs go to dropcens_logs/ under the code root.

## Outcomes (fixed before the runs)

analysis/paperE_dropout_censored.py reads the 24 logs and computes everything with Decimal from the
4 dp `test AUC          :` banners, rounding once at the end (4 dp, half away from zero). Intervals:
analysis/intervals.py boot_ci (md5 967f98569941d0c66223244dd6698543), 20,000 resamples over seeds,
seed 0, equal-tail 95%, as 15.13.

0. Gates (the script stops otherwise): each log holds the wrapper line `deterministic=True`, exactly
   one test AUC banner, epoch lines 1 to 30, the encoder line of its condition, and exactly three
   window_censor lines (train, val, test in that order). The inputs have the md5s above. For each K
   the printed Y equals the eligible split sizes (learners of the split that have a label: 1366,
   170 and 172 in 15.15 L1) and the printed X equals the count of those learners with total > K,
   both computed by the script from sequences.npz, splits.json and dropout_labels.json
   (load_dataset of analysis/paperE_leakage_check.py, md5 be4b8a3c569d2670399bb4aa6043cc08,
   imported unchanged). The script also reads the 15.13 per-seed rows for K = 20 and 50 from
   RESULTS.md (each row exactly once) and stops unless their means equal the 15.13 means.
1. Censoring counts (reported): per K and split, eligible, kept, and removed (below K and equal to
   K separately, with the label-1 count of each).
2. Primary: condition minus scratch under censoring, paired by seed, for indomain, ednet and junyi
   at K = 20 and 50: mean, interval, side of zero, k of 3 seeds positive. Reading rule, against the
   15.13 deterministic uncensored interval of the same contrast and K: "holds" if the censored
   interval is on the same side of zero (or both span zero); "not reproduced" if the uncensored one
   excludes zero and the censored one spans it; "reversed" if they exclude zero on opposite sides;
   "new side" if the uncensored one spans zero and the censored one excludes it. For indomain the
   recorded 8.1 interval is shown beside it; 15.13 found it equal in side at both K.
3. Censored against uncensored, per cell (descriptive): per seed, censored minus 15.13 uncensored
   test AUC, and the mean over seeds. No interval and no reading: the two sets differ in the test
   learners as well as in the short training inputs (outcome 1).
4. Collapse count (descriptive): runs with test AUC at or below 0.5200, per cell, as 15.13.

## Evidence class and limits

Pre-specified once this note is committed before the generator and the analysis script exist. The
counts in outcome 1 follow from the data and 15.15 and are known in part before the runs; the AUCs
are not. Three seeds per cell, as 8.1. Determinism comes from the wrapper, whose repeats agreed
exactly in 15.13 stage A; no repeat is run here. Censoring changes the evaluated learners, so
outcome 2 (both arms on the same censored learners) answers whether the condition-minus-scratch
readings survive removing the leak, while outcome 3 cannot separate the leak from the change of
learners. The comparison that isolates the leak alone (uncensored-trained models scored on the
censored test set) is not run. K = 5 and 10 are length-clean (15.15) and are not rerun; EdNet and
Junyi dropout are not part of this grid. Other leakage routes named in 15.15 (timestamp ties,
skills seen only in val or test, the threshold set over all splits) are not addressed. The result
goes to RESULTS.md as a new 15.x section assigned to Other papers; claims and framing for Paper E
are Prof. Hazra's.
