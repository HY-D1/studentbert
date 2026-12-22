# Paper D: SAINT+ time shift, amendment 1, the other five datasets

Amends docs/paperD_saint_time_shift_design.md (5d4ce512, commit 933a462). Drafted on 2026-12-21
while the stage 1 runs were queued and before any stage 1 result was seen; committed after the
stage 1 report was read and recorded (RESULTS.md 15.12) and before any stage 2 run. Harry's yes to
the 60 runs came on 2026-12-21, after 15.12 was recorded. The outcomes and their definitions are
unchanged from the draft; the changes since are this paragraph, the separate logs folder and queue,
the node exclusion, the stage 1 check in the report script and the closing table of readings.

## Why

The design covers ASSIST2017 and Algebra2006 only and names the other five datasets as needing an
amendment. RESULTS.md section 1 records SAINT+ as the highest baseline on 5 of 7 datasets; a table
for Paper D needs the shifted model on every row, not two.

## Runs

Same recipe, models, seeds and run-name prefix as the design (base3_<model>_<ds>_seed<S>), on the
five remaining datasets, with the base2 budgets of slurm/generators/gen_baselines_uniform.sh:

| dataset | budget | wall per run (base2) |
|---|---|---|
| ednet | --n_students 20000 | 4 h |
| junyi | --n_students 40000 | 4 h |
| algebra2005 | --n_students 100000 | 2 h |
| bridge2006 | --n_students 100000 | 2 h |
| assist2009 | --n_students 100000 | 2 h |

2 models x 5 datasets x 6 seeds = 60 runs, at most 4 x 24 + 2 x 36 = 168 GPU-h of wall limits;
actual runtimes Unverified. A new generator (slurm/generators/gen_paperd_saint_shift_stage2.sh)
writes them to a new queue (/tmp/<user>_queue_saintshift2) with logs in a new folder
(saintshift2_logs), so the stage 1 folder stays as recorded; the stage 1 generator is not changed.
The jobs exclude nodes c0615 and d1020 (a Paper E job was cancelled on d1020 on 2026-12-21, cause
unverified); the node is not part of the recipe, and the GPU type stays v100-sxm2.

## Outcomes

The design's outcomes 1 to 3, per dataset, unchanged (paired B minus A over 6 seeds, bootstrap
20,000 resamples seed 0, reading rule as written; shifted mean against the section 1 row; A against
the section 1.1 per-seed values with the 0.005 tolerance). A new script
(analysis/paperD_saint_shift_stage2.py) reads the five datasets and computes the outcomes with the
stage 1 script's own function (dataset_block, imported from analysis/paperD_saint_shift.py, md5
pinned), so the definitions are the same code; the stage 1 script stays as run. Before writing, it
recomputes the two stage 1 dataset blocks from saintshift_logs and stops unless each equals the
recorded stage 1 report (md5 pinned) line for line. Completeness as in the design: exactly one
completed log (banner, one test AUC, 30 epoch lines) per model, dataset and seed, or the script
stops; a log of a dataset outside the five also stops it. No pooled mean over datasets; the report
closes with the outcome 1 reading of all seven datasets and the count of datasets by reading
(wholly below zero, spans zero, wholly above zero).

## Evidence class and limits

Pre-specified for stage 2, since this note is committed before the first stage 2 run; the stage 1
result was known when it was committed, and the 15.x section says so. Limits as in the design
(shift and placement not separated; 4 dp banners; AUC only). Algebra2005 has one recorded SAINT+
seed far below the others (section 1.1: seed 4 at 0.7800 against 0.8270 to 0.8420), so its
outcome 3 may report a non-reproduction and its paired interval may be wide. Claims and framing for
Paper D are Prof. Hazra's; the result goes to RESULTS.md as a new 15.x section assigned to Other
papers.
