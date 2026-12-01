# C1: own-encoder skill-table control

Prof. Hazra and Dr. Dinesh (task list of 2026-11-30, Paper B, experiment C1): the own encoder
keeps its trained skill embeddings while every foreign encoder starts its skill table at random,
which alone could explain why the own encoder leads at epoch 1 and loses by epochs 2 to 3. Reset
the own encoder's table too, or map the datasets to a shared skill space, and report whether the
failure mode survives. This file fixes the experiment before any C1 code or run exists. Written on
2026-11-30.

Choice: reset, not a shared skill space. The seven skill vocabularies are disjoint and of
different sizes (RESULTS.md 0.1), and no mapping between them exists; building one would be a new
research question. A reset gives the own encoder exactly what every foreign encoder gets.

What is known (descriptive): the own encoder leads validation at epoch 1 on both failure targets
(12.8); on ASSISTments 2017 EdNet leads from epoch 2 on, while on Algebra 2006 Junyi leads at
epochs 3 to 9 and the own encoder again from epoch 10 (12.8); the estimator-side reset was scored
on Algebra 2006 only (12.9). New and pre-specified
here: the fine-tune with the own table reset on all 7 targets, the estimator-side reset on all 7
targets, and the outcomes below.

## Treatment

- For each target T, a copy of `edubert_T_pretrain_full_encoder.pt` with every tensor whose name
  starts with `skill_emb.` or `skill_head.` removed (the vocabulary prefixes of
  src/estimators/features.py), written by a new tool `tools/strip_skill_table.py` to a new folder
  `../checkpoints/c1_ownreset/`; every other field of the checkpoint is kept. The tool records the
  md5 of the input and output and the removed tensor names.
- Fine-tuning: `scripts/finetune_edubert.py` unchanged (it is named in RESULTS.md 12.8, so it is
  not edited). With the skill tensors absent, its shape rule loads the copy exactly as it loads a
  foreign encoder: the skill table and head keep the seed's random start. Recipe identical to the
  N=3000 grid of 12.1 (slurm/generators/gen_tg1_jobs.sh, queue trackb7): `--init pretrained
  --n_students 3000 --epochs 20` and the script's defaults, seeds 42, 1, 2, 3, 4, 5, V100-SXM2.
  Run names `c1_T_ownreset_n3000_seedS` (new names, so no existing checkpoint is overwritten).
  42 runs, about 4 to 5 GPU-hours from the 12.22 costs (estimate, Unverified), written by a new
  generator `slurm/generators/gen_c1_ownreset_jobs.sh`.
- Estimator side: `scripts/diagnose_logme.py` unchanged on each target with the own encoder as the
  candidate, seeds 42, 1, 2, as in 12.9; its `_skillrand` final-layer H-score and LogME are the
  reset scores, and its trained-table final layer must reproduce the 7 x 7 scores (the script
  checks this).

## Pilot gate (before the 42 runs)

One run, ASSISTments 2017 seed 42. It passes when: the tool's removed names equal the tensors a
foreign encoder skips on that target (the "skipped ... vocab-specific tensors" line of an existing
trackb7 log for ASSISTments 2017); the run's "loaded K/K tensors" count equals the loaded count of
that foreign run; it completes 20 epochs with no traceback and a test AUC in its log. The full set
starts only if all three hold.

## Outcomes (the analysis script and its tests come after this file is committed)

Per target, with the reset own encoder ("own-reset") beside the original own encoder ("own") and
the six foreign encoders, gold the six-seed mean test AUC in the pretrained view (12.3):

1. Fine-tuned: own-reset minus own, paired by seed, with the seed range; own-reset's rank among
   the 7 sources when it replaces own; on ASSISTments 2017 and Algebra 2006, the fine-tuned best
   foreign encoder minus own-reset.
2. Trajectory: validation AUC of own-reset at epochs 1, 2, 3 and 20 against own and the best
   foreign encoder (same seed); whether own-reset leads at epoch 1 and whether it has lost the lead
   by epoch 3, counted over the 6 seeds.
3. Estimator side: H-score's and LogME's pick and the 12.3 metrics (rho, top-1, regret over 21
   rankings) with own-reset scored by `_skillrand` in place of own, judged against the gold with
   own-reset in place of own.

The failure mode is said to survive when, with the table reset on both sides, an estimator still
picks a candidate that full fine-tuning beats by more than the 0.001 AUC margin on ASSISTments
2017 (the robust failure, D3), and the early-lead pattern of 12.8 is said to survive when
own-reset leads at epoch 1 and has lost the lead by epoch 3 on at least 5 of 6 seeds there. Both
are reported for Algebra 2006 as well, with its near-tie status. Intervals: paired over seeds for
outcome 1, cluster bootstrap over targets (`warning_metrics.cluster_ci`) for outcome 3.

## Limitations

The reset removes the trained table but keeps every layer trained alongside it, so a remaining
advantage could still come from in-domain pretraining of the other layers; that is the intended
comparison with foreign encoders, which also keep their layers. One recipe and one budget (N=3000,
20 epochs), as in the grid. KT only.
