# Paper C C2: NLP rerun gap, stage 2 (design)

Drafted 2026-12-21 and finalized 2026-12-22, when Harry decided to run it (context decision log;
the use of any result in the papers stays Prof. Hazra's). Written before any run it governs. The
generator, the analysis script and its tests are written only after this note is committed to
docs/, and are tested on synthetic fixtures only.

## Why

Prof. Hazra's third ask of 2026-11-25: find what caused the gap between the earlier and the newer
NLP runs (context/project_state.md lines 80 to 81). Her plan of that day lists the "NLP
reproducibility investigation" for Paper C (context/hazra_paper_plan_2026-11-25.md line 21).
Stage 1 (RESULTS.md 12.33) found that the gap fits GPU nondeterminism but did not test it; its
design names stage 2 as repeat runs with and without determinism flags
(context/designs/nlp_rerun_gap_design.md lines 43 to 44; RESULTS.md line 3398). The plan keeps C2
for her decision (context/plan_finish_papers_2026-12-19.md line 52); Harry decided on 2026-12-22 to
run it without waiting.

## What stage 1 found

RESULTS.md 12.33 (from line 3326), 630 pairs, each 10-epoch rerun against the recorded 3-epoch run
at the same path:

- torch, transformers and GPU name differ in 0 of 630; val_majority differs in 0 of 630 (lines
  3355 to 3359).
- Pairs with gap 0: 246 at epoch 1 and 142 at epoch 3; median gap 0.0014 and 0.0050 (lines 3363
  to 3365); 115 pairs equal at epoch 1 but not at epoch 3 (line 3367).
- 32 pairs above 0.05, exactly one run collapsed in 8 (line 3368); 25 of the 32 on RTE (line
  3386); 14 on roberta-base and 10 on twitter-roberta (lines 3378 and 3374).
- Not ruled out (lines 3395 to 3399): the run files record row indices, not text, so a change of
  dataset content with the same label shares remains possible. The fine-tune sets no determinism
  flags (also context/designs/nlp_rerun_gap_design.md lines 12 to 13).

Per-pair values: benchmark_final/ft_rerun_gap.tsv, md5 cf318c68a1ae06a1f72739fda71cc5ee (pinned at
RESULTS.md line 3348). This draft read the copy with the same md5 at
inbox/c1_rerun_gap_2026-12-01/ft_rerun_gap.tsv. Counted from its collapsed_old and collapsed_new
columns, the 32 pairs above 0.05 split into 8 with exactly one run collapsed, 2 with both and 22
with neither.

## Design

The comparison that isolates the mechanism: one configuration (encoder, task, pooling, seed) run
several times in one job on one GPU, with the same code, data cache and seed. Inside such a job
the inputs, node and GPU are the same for every run, so a difference between runs can only come
from the GPU computation itself (for example the order in which it sums). So:

- plain repeats (scripts/task4_early_ft.py unchanged, md5 9c87a401c955fc90aca772e5c17cbf08, pinned
  at RESULTS.md line 3347) that differ show run-to-run nondeterminism on fixed inputs;
- deterministic repeats (scripts/task4_early_ft_det.py, md5 9a6487a5ec294ea2b50b77b6d471fa73,
  commit c7e91e0) that agree exactly show that the deterministic setting removes it.

The wrapper sets CUBLAS_WORKSPACE_CONFIG=:4096:8 (task4_early_ft_det.py line 34) before torch is
imported (task4_early_ft.py imports it inside main, line 79), then
torch.use_deterministic_algorithms(True) without warn_only, cudnn.deterministic True and
cudnn.benchmark False (lines 37 to 39). It runs task4_early_ft.main unchanged and adds
deterministic, cublas_workspace and train_fingerprint to the run record (lines 40 to 44). Without
warn_only, an operation with no deterministic kernel stops the run. The wrapper has run only under
a test with a stubbed fine-tune (tests/test_task4_early_ft_det.py lines 26 to 36); whether it
completes a real run is Unverified.

Configurations. Rule: in each of the two main collapse strata of the 32 pairs above 0.05, the
largest gap overall and the largest gap on RTE. Exactly one run collapsed (8 pairs): K1 and K2.
Neither collapsed (22 pairs): K3 and K4. The 2 pairs with both runs collapsed are not sampled.
Values from the TSV (line numbers in it), gap = largest val_acc gap at epochs 1 to 3, rounded once.

| id | encoder, task, pooling, seed | rerun folder | gap | collapsed | TSV line |
|---|---|---|---|---|---|
| K1 | roberta-base, mnli, mean, 42 | early_ft10 | 0.4730 | old only | 127 |
| K2 | roberta-base, rte, cls, 7 | early_ft10_p3 | 0.2094 | rerun only | 627 |
| K3 | cardiffnlp/twitter-roberta-base, qnli, cls, 6 | early_ft10_p3 | 0.2065 | neither | 560 |
| K4 | roberta-base, rte, mean, 42 | early_ft10 | 0.1408 | neither | 211 |

The recorded old run of each is at the same path in early_ft (K1, K4) or early_ft_p3 (K2, K3)
(RESULTS.md line 3338). K1 is also the largest gap of all 630 (RESULTS.md line 3365), and K2 the
largest of seed group 6, 7, 8 (12.29, line 2926).

Seeds: each configuration's own seed, in every repeat. No new seeds: identical inputs are the
point.

Epochs: 3 (--epochs 3). The learning rate is constant (AdamW with no scheduler, task4_early_ft.py
lines 125 to 126) and the shuffling generator advances one epoch at a time (lines 140 and 152), so
epochs 1 to 3 of a 3-epoch run are the same computation as epochs 1 to 3 of a 10-epoch run. Stage 1
compared the two the same way (tools/compare_ft_epochs.py line 23, OVERLAP = 3).

Repeats: per configuration, one job runs P1, D1, P2, D2, P3 in that order (P plain, D
deterministic), 3 plain and 2 deterministic. Each repeat writes to its own new folder under
/projects/algl/dai.hany/task4/rerun_gap_s2/ (p1, p2, p3, d1, d2): the plain script skips an
existing output (task4_early_ft.py lines 85 to 87) and the wrapper refuses one
(task4_early_ft_det.py lines 32 to 33). Job settings as recorded for the reruns
(slurm/generators/gen_nlp_ft10_jobs.sh lines 34 to 46: gpu partition, v100-sxm2, d1020 excluded,
t4 environment, HF_HOME), with --epochs 3 and the new out_dir. Each job also prints its hostname
and GPU driver version, which the run records lack (task4_early_ft.py lines 141 to 146).

Equality: exact, no tolerance. Two runs are equal when train_loss, val_acc and val_loss are equal
as floats at each of epochs 1 to 3 (json.dumps writes a float's full value). Determinism is an
exact property, and stage 1 also counted gap 0 exactly (tools/ft_rerun_gap.py line 68). Size: a
val_acc gap above 0.05, strictly greater, as in stage 1 (tools/ft_rerun_gap.py line 15). val_acc
is correct rows over n_val (task4_early_ft.py line 174), so a gap is a whole number of validation
rows. Collapse: as in stage 1, val_acc within 1e-12 of val_majority at any of epochs 1 to 3
(tools/ft_rerun_gap.py lines 18 to 19).

## Outcomes and reading rules (fixed before the runs)

A new tools/ft_rerun_gap_s2.py computes every read-out. No intervals: 4 configurations, and the
read-outs are exact comparisons and counts.

1. Determinism check (precondition): per configuration, D1 and D2 equal and with the same
   train_fingerprint. Passes only if all 4 configurations pass and no D run stopped.
2. Run-to-run variation without flags (primary): per configuration, for the 3 plain pairs (P1-P2,
   P1-P3, P2-P3), equal or not and the largest val_acc gap at epochs 1 to 3; collapsed runs per
   arm. Summary: k of 4 configurations with an unequal plain pair, and k of 4 with a plain gap
   above 0.05.
3. Against the recorded runs (descriptive): per configuration, each plain run against the recorded
   old run and the recorded rerun, after the validity checks of compare_ft_epochs.compare (same
   data indices and settings): equal or not on epochs 1 to 3, and the largest val_acc gap. D runs
   are listed but not read: deterministic kernels may sum in another order, so agreement with plain
   runs is not expected.
4. Inputs between the campaigns (descriptive, no GPU, from the pinned TSV): per configuration,
   (a) whether some pair with the same seed group, task and seed has an epoch-1 training-loss
   difference (loss1_diff) of exactly 0, and (b) whether some pair with the same seed group and
   encoder has one. Identical epoch-1 training loss needs identical inputs. The training sample
   depends on task size, sample size and seed only (scripts/task4_extract.py lines 47 to 50), so
   (a) shows that the configuration's training text reached both campaigns unchanged, and (b) the
   same for the encoder's weights and tokenizer. One-sided: a nonzero difference shows nothing.
5. Cost of the deterministic setting (descriptive): per configuration, mean epoch_s and
   peak_gpu_mb of the D runs against the P runs (task4_early_ft.py lines 175 and 179), and the
   error line of any D run that stopped.

Reading rules:

- A. A D pair differs or a D run stops: "deterministic setting not achieved". Read-out 2 is still
  reported, as run-to-run variation on fixed inputs, without attributing it to the kernels the
  flags control.
- B. The precondition passes, at least 1 of 4 configurations has an unequal plain pair, and at
  least 1 of 4 has a plain gap above 0.05: "GPU nondeterminism explains the gap as far as this test
  shows: it produces gaps of the recorded size on fixed inputs, and the deterministic setting
  removes it". For each configuration with a plain gap above 0.05: if read-outs 4(a) and 4(b) both
  hold, "a change of data or encoder between the campaigns is ruled out for this configuration";
  otherwise "not ruled out".
- C. The precondition passes and at least 1 plain pair is unequal, but no plain gap is above 0.05:
  "nondeterminism present and removed by the setting; whether it accounts for the large gaps is
  inconclusive". The configurations were chosen for their large recorded gaps, so smaller repeat
  gaps are expected even if nondeterminism is the cause (regression to the mean).
- D. Every plain pair equal in all 4 configurations: "not explained by run-to-run nondeterminism".
  The gap then needs something that changed between the campaigns (data, encoder files, node or
  driver); read-out 3 shows which recorded run the new runs equal, read-out 4 which inputs were
  unchanged.
- Any other combination is reported as found.

## Runs and compute

20 runs in 4 jobs (12 plain, 8 deterministic), one job per configuration. Mean seconds per epoch of
each configuration's rerun, from inbox/nlp_noise_2026-11-25/ft10cmp630_12135579.log (job 12135579;
the column is the rerun's mean epoch_s, tools/compare_ft_epochs.py line 38): K1 52.6 (log line
128), K2 24.0 (line 634), K3 58.3 (line 567), K4 23.9 (line 212). That log is not pinned in
RESULTS.md; its seed-group GPU-hour totals (lines 213, 426 and 639: 25.334, 25.377, 25.312) agree
with 12.29 (RESULTS.md lines 2924 to 2926: 25.33, 25.38, 25.31).

- Training time at plain speed: 15 epochs per configuration (5 runs x 3) times its mean epoch
  seconds, summed: 15 x 158.8 s = 2,382 s, about 0.66 GPU-hours.
- Not included: model and data loading per run (the clock starts after loading,
  task4_early_ft.py line 147) and the deterministic slowdown. Both Unverified; read-out 5 measures
  the slowdown.
- Wall limit 1 h per job; Unverified that the deterministic runs fit, the job log shows. Four jobs
  fit the gpu QOS of about 4 running jobs.
- The plan's "about 12 GPU runs" (plan line 52) becomes 20: a 3-epoch run trains for 72 to 175 s
  at plain speed (3 x 23.9 s to 3 x 58.3 s), so the third plain repeat and the fourth
  configuration cost minutes. Harry's time per the plan: 3 h (same line).

Cost of the deterministic setting: not recorded anywhere (RESULTS.md 12.33 does not say, and the
wrapper has not run for real). Read-out 5 gives it.

New files when it runs (none written now): slurm/generators/gen_nlp_rerun_gap_s2.sh,
tools/ft_rerun_gap_s2.py, tests/test_ft_rerun_gap_s2.py. The script pins the md5 of
task4_early_ft.py, task4_early_ft_det.py, tools/compare_ft_epochs.py
(16fbc8a6b27de3bec529729e1dec032e), tools/ft_rerun_gap.py (efcf95e7f1350328ae1edbc62eeb0f94) and
the TSV; requires exactly 5 runs per configuration (3 without a deterministic field, 2 with
deterministic true and cublas_workspace ":4096:8") or stops; and refuses to overwrite its output.
Tests on synthetic run records, at least one per definition: exact equality, the strict 0.05
threshold, collapse, the arm labels, and the one-sided rule of read-out 4. Pinned files are reused
unchanged.

## Evidence class and limits

- Pre-specified once committed to docs/ before the generator, script and tests exist. The
  configurations were chosen from stage 1's per-pair values; the runs that are scored do not exist
  yet. Read-out 4 uses the pinned TSV, which was read while drafting, and the comparison log shows
  per-run identity in epochs 1 to 3 (for example log lines 107 and 209). loss1_diff was not
  tabulated, but read-out 4 is not blind, so it stays descriptive.
- 4 configurations of 630, all on roberta-type encoders (roberta-base and twitter-roberta hold 24
  of the 32 large gaps, RESULTS.md lines 3374 and 3378). The 2 pairs with both runs collapsed and
  the 142 pairs equal at epoch 3 are not sampled.
- One node per configuration. Repeats inside a job hold the node fixed, so differences between
  nodes or drivers (not in the run records) are untested.
- Outcome B shows that nondeterminism can produce gaps of this size and that the setting removes
  it; it does not show that each recorded gap came from it.
- Read-out 4 covers training text and encoder files, not validation text (only val_majority is
  known equal, in 630 of 630). It assumes each campaign read one copy of the cached data (shared
  HF_HOME, gen_nlp_ft10_jobs.sh line 43); Unverified for the recorded 3-epoch campaigns.
- Nothing is rescored: the NLP results of 12.15, 12.16 and 12.18 to 12.20 (recorded runs) and 12.29
  (reruns) stay as recorded (RESULTS.md lines 3342 to 3343). Reruns and the use of the wrapper in
  later runs are Prof. Hazra's calls.
- Recording: a new RESULTS.md 15.x section through a patcher in tools/patches/, assigned to Shared
  as 12.33 is; where it goes in a paper is Prof. Hazra's call.

## Decisions taken (Harry, 2026-12-22)

1. Run stage 2 now, without waiting for Prof. Hazra.
2. The 4 configurations above, no wider set.
3. Whether later NLP runs use the deterministic wrapper, and whether the recorded NLP sections need
   a note, stay Prof. Hazra's calls after the result.
4. Recorded as Shared, as 12.33.
5. No node-to-node check.
