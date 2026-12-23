# Section 5 truncation rerun with the pretrained positional table kept (design)

Written 2026-12-23, before any run, wrapper, generator or analysis script it governs exists. Harry
decided on 2026-12-23 to run it (held on 2026-12-22). Claims and framing stay with Prof. Hazra.

## Why

RESULTS.md section 5 reads a regime flip on ASSISTments 2017: with each learner cut to the most
recent K interactions, the correct_only encoder leads skill_only at K = 10 and trails it at K = 512,
with skills (102) and learners fixed. RESULTS.md 15.11 found that all 18 pretrained cells below K =
512 dropped the encoder's pretrained positional table at load (the model was built with K rows),
while the 3 cells at K = 512 kept it. So every reading that sets K < 512 against K = 512 mixes K
with the table. Section 9 rests its causal claim on this one manipulation. 15.11 names the test:
rerun with --model_max_len 512.

A second open point is data quantity. Truncation also cuts training interactions (13,660 at K = 10
against 518,536 at K = 512). Section 5 answers this with the scratch curve only. Part B looks at it
with fewer learners at the full window.

## Known before the runs

- All section 5 means, and correct_only minus skill_only (D below) per K from the recorded runs' W&B
  test AUCs, with the interval rule of this note:

| K | recorded D | 95% interval | seeds positive |
|---|---|---|---|
| 10 | +0.0121 | [+0.0032, +0.0212] | 4 of 6 |
| 20 | +0.0028 | [-0.0002, +0.0057] | 4 of 6 |
| 40 | +0.0089 | [+0.0049, +0.0129] | 6 of 6 |
| 80 | +0.0060 | [-0.0026, +0.0127] | 5 of 6 |
| 160 | +0.0046 | [-0.0010, +0.0083] | 5 of 6 |
| 320 | +0.0010 | [-0.0060, +0.0054] | 5 of 6 |
| 512 | -0.0265 | [-0.0280, -0.0253] | 0 of 6 |

  So the recorded bracket between K = 320 and 512 rests on means: by the rule of outcome 3 the
  recorded runs bracket the sign change between 40 and 512. (Section 5 prints +0.0033 for the lower
  end at K = 10; the resampling seed differs.)
- A full-window quantity match for K = 320 exists: the section 4 assist2017 runs on 1,000 learners
  (about 380,000 interactions; K = 320 keeps 376,117) give D = -0.0240 [-0.0262, -0.0222], 0 of 6
  seeds positive. They stay skill-driven. Their epoch budget was not checked here. Part B extends
  the match to the quantities of K = 10 and K = 40, where the drop is far larger.
- The K = 512 cells and the scratch cells never lost a pretrained table, so their new values are
  expected near the recorded ones. The 18 pretrained cells below 512 are new.
- Input counts, from sequences.npz (0006239d1f187ebaccfee00f6329ae2e) and splits.json
  (9868cd385233334a521209428434c105): 1,366 training learners; training interactions kept at
  K = 10, 20, 40, 80, 160, 320, 512: 13,660, 27,303, 54,528, 108,463, 210,048, 376,117, 518,536.
  At K = 512, 43.8% of training learners are still cut, so it is the model's full window, not the
  full sequence.

## Runs

Script scripts/finetune_edubert.py (6e2f70315b430e873c2e94f032309aed), unchanged, through a new
wrapper scripts/finetune_edubert_det.py that sets the same flags as
scripts/downstream_edubert_det.py (CUBLAS_WORKSPACE_CONFIG=:4096:8,
torch.use_deterministic_algorithms(True), deterministic cuDNN, benchmark off) and prints the same
`deterministic=True` line. Every run passes --model_max_len 512. Encoders as in section 5 (EdNet
source: full, skill_only, correct_only) plus scratch. Seeds 42, 1, 2, 3, 4, 5. Batch 64, learning
rate 1e-3 and the other settings are the script defaults, as recorded. One GPU type (v100-sxm2), no
W&B, a new checkpoint folder so no recorded checkpoint is overwritten.

- Pilot: full at K = 10 and skill_only at K = 512, seed 42, each run twice (4 runs; the first copy
  of each belongs to Part A).
- Part A, truncation: 4 conditions x K in 10, 20, 40, 80, 160, 320, 512 x 6 seeds = 168 runs,
  --max_seq_len K, 30 epochs. The K = 512 and scratch cells run again so that the table is one
  campaign at one table size.
- Part B, quantity match at full window: 4 conditions x 2 sizes x 6 seeds = 48 runs, --max_seq_len
  512, --n_students 36 or 144. The sizes are the training interactions at K = 10 and K = 40 divided
  by the mean per learner at K = 512 (379.60): 35.99 and 143.65, rounded. Learners are drawn by the
  script from the seed, so the conditions of one seed share them. Optimizer steps match
  Part A (22 steps x 30 epochs = 660): 36 learners give 1 step per epoch, so 660 epochs; 144 give 3,
  so 220 epochs. Validation and test learners are the full splits.

218 runs in all. Compute is not estimated; the pilot measures it.

## Outcomes and reading rules (fixed here)

Values are the 4 dp `test AUC` banners, computed in Decimal and rounded once. Intervals: paired by
seed, analysis/intervals.py boot_ci, 20,000 resamples, seed 0, 95%, seeds passed in the order
42, 1, 2, 3, 4, 5, with k of 6 seeds. D(cell) is correct_only minus skill_only, paired by seed.

1. Pilot: both pairs agree on the test AUC and every epoch's val_AUC line. If a run stops with a
   determinism error or a pair differs, nothing else is generated until an amendment is committed.
2. Flip (primary). D(K = 10), D(K = 512) and the paired change D(10) minus D(512).
   - "Holds with the table kept": D(10) wholly above zero and D(512) wholly below zero.
   - "Not supported with the table kept": D(10) wholly below zero, or D(512) wholly above zero.
   - Otherwise "inconclusive". The change D(10) minus D(512) is reported beside it and does not
     replace the rule.
3. Location of the sign change. D at all seven K. The recorded bracket (between K = 320 and 512)
   "holds" if D(320) is wholly above zero and D(512) wholly below; otherwise the report gives the
   largest K with D wholly above zero and the smallest larger K with D wholly below zero, or says
   that no bracket exists.
4. Gains from K = 320 to 512. For full and for skill_only: the gain minus the scratch gain, paired
   by seed. The recorded reading holds for an encoder if the interval is wholly above zero, is
   contradicted if it is wholly below, and is inconclusive otherwise.
5. Quantity (Part B). D at the full window with 36 and with 144 learners. The size of 36 is read
   against Part A's K = 10 and 144 against K = 40. The reading is made only where Part A's D at that
   K is wholly above zero; otherwise D is reported without one.
   - Wholly below zero: with this many training interactions the skill-driven order stays, so the
     smaller quantity alone does not produce the order seen at that K.
   - Wholly above zero: this reduction (fewer learners, more passes) also gives the
     correctness-driven order, so the order at that K cannot be credited to sequence length alone.
   - Spans zero: inconclusive.
   Beside it, descriptive: D at each size minus D at K = 512 with all learners, which share the test
   sequences.
6. Descriptive: the 7 x 4 table of means and the 2 x 4 table of Part B; each encoder minus scratch
   at every K; the new mean minus the recorded mean per cell (below 512 this mixes the table,
   the deterministic kernels, the GPU type and the random stream, because a 512-row table shifts the
   draws for the KT head and the batch order; at 512 it shows the campaign difference). Also the
   training interactions actually drawn per seed in Part B.

An interval that spans zero is called inconclusive. A result against section 5 is recorded as such.
A run killed by the scheduler or a node is resubmitted; a run that stops on a script error is listed
and its cell is not read.

## Evidence class and limits

Pre-specified once this note is committed before the wrapper, the generator and the analysis exist.
The section 5 values were known when the rules were written.

- One dataset, one source, one model size. At K = 10 the test set gives 1,548 predictions (172
  learners, 9 each); the intervals cover seeds, not test learners. Six seeds, and a percentile
  interval on six values is narrow.
- Truncation still lowers horizon, skill composition and evaluation length together; Part B
  separates training quantity only. Part B evaluates on 512-step test sequences and Part A on K-step
  ones, so their AUC levels are not comparable; only the sign of D is read across them.
- Part B matches distinct training interactions (on average over draws) and optimizer steps. It does
  not match passes (660 and 220 epochs against 30, with as many validation checks to choose the
  checkpoint from), the number of learners, or tokens per step (at most 640 at K = 10, about 13,700
  with 36 learners). All conditions share these.
- Part B draws few learners, so its seed variance includes the draw.

## Files to be written after this note is committed

scripts/finetune_edubert_det.py, a generator in slurm/generators/, analysis/section5_rerun.py, and
their tests on synthetic logs. The analysis pins the md5s of the scripts, encoders and data, needs
exactly one completed log per run, and refuses to overwrite a report. The result goes to a new
RESULTS.md 15.x section assigned to Other papers; section 5 itself is not edited.
