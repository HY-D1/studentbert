# Paper E: dropout reproducibility under deterministic GPU settings (design)

Written 2026-12-21, before any run it governs. The deterministic wrapper, the analysis script and
their tests are written after this note is committed and are tested on synthetic fixtures only.

## Why

Prof. Hazra's plan (2026-11-25) lists for Paper E ("Does Pretraining Transfer Across Educational
Prediction Tasks?") "verify dropout reproducibility and leakage-safe evaluation". RESULTS.md
section 8 records two dropout grids whose reruns disagree:

- 8.1 (ASSIST2017, K-sweep): the reproduction check (RESULTS.md line 390) reran the 12 K = 50
  cells with the same command, checkpoints and seed; same-seed absolute differences were min
  0.0012, median 0.0134, max 0.0435.
- 8.2 (EdNet): seven seed and condition pairs ran twice and the copies disagree (line 410), up to
  fromassist k5 s6 at 0.5364 against 0.7159.

src/utils.py set_seed (line 17) seeds Python, NumPy and torch but does not request deterministic
GPU kernels (its own note, line 24), and scripts/downstream_edubert.py (md5
c0c5e229037a045ae1e056510f204923) has no such option. So the recorded spread may be GPU
nondeterminism, possibly amplified by runs that collapse to AUC near 0.5 (many 8.2 cells sit at
0.50 to 0.52). This note fixes a test of that, and fresh deterministic values for the cells behind
the section 8 dropout readings.

## Known before the runs (descriptive, from the code)

scripts/downstream_edubert.py lines 492 to 497: for the dropout task `--n_students` is ignored
("Training uses the full eligible training split. A run name containing nNNNN does not describe
this cohort"; commit 33058ed, 2026-09-11). The 8.2 runs pass `--n_students 3000`
(slurm/w7_de_*.sbatch), so the 8.2 heading "EdNet dropout at n3000" does not describe the training
cohort. RESULTS.md does not say so yet; the 15.x section that records this experiment states it.

## Wrapper

scripts/downstream_edubert_det.py, modelled on scripts/task4_early_ft_det.py: sets
CUBLAS_WORKSPACE_CONFIG=:4096:8 before torch is imported, `torch.use_deterministic_algorithms(True)`
(no warn_only, so an operation without a deterministic kernel stops the run), cudnn.deterministic
True, cudnn.benchmark False, prints one line `deterministic=True cublas=:4096:8`, then runs
downstream_edubert.main() unchanged. downstream_edubert.py itself is not edited.

## Runs

All runs use the recorded command lines (slurm/w6_dropoutK_s2.sbatch for 8.1,
slurm/w7_de_*.sbatch for 8.2) through the wrapper, with three changes: the run_type gets the
prefix det_ (so no checkpoint `<run_name>_best.pt` of a recorded run is overwritten), no
`--wandb`, and one run per job. GPU type v100-sxm2 throughout.

- Stage A, determinism check (4 runs): two cells, each run twice: 8.1 indomain K = 50 seed 42,
  and 8.2 fromassist k5 seed 6 (the most discrepant duplicate).
- Stage B1, 8.1 clean grid (48 runs): ASSIST2017, conditions scratch, indomain, ednet, junyi; K in
  5, 10, 20, 50; seeds 42, 1, 2; 30 epochs.
- Stage B2, 8.2 cells behind the two recorded EdNet effects (32 runs): scratch k5, indomain k5,
  scratch k10, fromjunyi k10; seeds 1 to 7 and 42; 15 epochs; `--n_students 3000` kept as recorded
  (ignored by the code, see above).

84 runs in all. Wall limits: 1 h per B1 run (the recorded 8.1 job held 24 runs under one 6 h
limit, and its K = 200 rows exist); 6 h per stage A 8.2 run and B2 run, as recorded. Actual
runtimes Unverified.

## Outcomes (fixed before the runs)

Per-seed values are the 4 dp `test AUC          :` banners of the logs.
analysis/paperE_dropout_det.py computes everything from them with Decimal and rounds once at the
end (4 dp, half away from zero). Each log must hold the wrapper's `deterministic=True` line and
exactly one banner, or the script stops.

1. Determinism (stage A): for each of the two cells, the two repeats agree exactly on the test AUC
   banner and on every `epoch ... val_AUC=` line. Pass only if both cells agree. If stage A fails,
   stage B values are still reported, labelled "deterministic setting not achieved", and no
   reproducibility reading is made from them.
2. Recorded readings re-derived on the deterministic runs (primary). The paired difference
   condition minus scratch by seed, mean, 95% percentile bootstrap over seeds
   (analysis/intervals.py boot_ci, 20,000 resamples, seed 0) and k of n seeds positive, for:
   - 8.1, indomain minus scratch at K = 5, 10, 20, 50 (recorded, line 370: -0.0376
     [-0.0541,-0.0264], -0.0456 [-0.0597,-0.0350], -0.0390 [-0.0748,-0.0190], -0.0373
     [-0.0651,+0.0007]);
   - 8.1, ednet and junyi minus scratch at the same K (no recorded interval; reported as found);
   - 8.2, indomain k5 minus scratch k5 (recorded, line 413: +0.0902 [+0.0153, +0.1601], 4/6) and
     fromjunyi k10 minus scratch k10 (line 414: +0.0952, 8/8; line 370: [+0.0569,+0.1315]).
   Reading rule per recorded interval: "holds" if the deterministic interval excludes zero on the
   same side; "not reproduced" if it spans zero; "reversed" if it excludes zero on the other side.
   The K = 50 indomain interval, which spans zero as recorded, "holds" if the new one also spans
   zero.
3. Cell means against the recorded table (descriptive): per cell, the deterministic mean against
   the recorded mean (8.1 table, 8.2 table), and whether the difference is within the recorded
   same-seed spread (max 0.0435, line 390). No interval.
4. Collapse count (descriptive): per stage, the number of runs with test AUC at or below 0.5200
   (the 8.2 table holds values from 0.4995 to 0.5238 next to values near 0.70), reported per cell.

## Evidence class and limits

Pre-specified once this note is committed before the wrapper and the analysis script exist.
Determinism makes a rerun repeatable; it does not make one seed's value representative, so seed
variance (and collapse) still decides the intervals. Deterministic kernels can differ numerically
from the default ones, so outcome 3 is descriptive only. Junyi dropout and the next-skill grids
are not rerun. Leakage-safe evaluation for dropout (the K-censoring of 8.1) is taken as recorded.
Claims and framing for Paper E are Prof. Hazra's; the result goes to RESULTS.md as a new 15.x
follow-up section assigned to Other papers, with the cohort note above.
