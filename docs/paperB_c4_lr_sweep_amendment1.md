# C4 amendment 1: where the pilot gate reads the learning rate

Amends docs/paperB_c4_lr_sweep_design.md (commit 7c12550). Written on 2026-12-06, while writing the
generator and the gate, before any C4 run.

## What changes

The design's pilot gate checks that each run's "log shows the intended rate". The log of
scripts/finetune_edubert.py does not print the learning rate (its first line gives run, init,
train students and seed only), and the script is not edited. The gate therefore reads the rate,
with epochs, batch size, warmup fraction, target learners, seed, encoder and target, from the
config the script saves in the run's best checkpoint (vars(args), in
../checkpoints/<run>_best.pt), which is the value the run used. The log checks stay: 20 epoch
lines, every training loss and validation AUC finite, no traceback, a test AUC.

A run with a non-finite loss or validation AUC at 3e-3 is listed as a numerical failure and is not
a gate failure, as the design says; at 3e-4 it is a gate failure.

## What does not change

Runs, rates, seeds, outcomes, the reading rule and every other part of the design.
