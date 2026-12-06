# C2 amendment 1: the NLP reproduction from 12.30

Amends docs/paperB_c2_racing_design.md (commit 66236ad). Written on 2026-12-06, after the script
and its synthetic tests were written and before the script was run on any real data.

## What changes

The design's second reproduction names two 12.30 values. The NLP one, the early leader at 3
epochs minus static (-1.59 [-3.21, -0.17]), cannot be reproduced from C2's inputs: 12.30 builds its
NLP decisions from the 10-epoch reruns of 12.28 (analysis/noise_floor.py calls
nlp_budget_extension.extend on the 12.27 decisions), and those reruns are a separate campaign whose
epoch-3 values differ from the 3-epoch runs that 12.27 and C2 read. That reproduction is dropped.
The StudentBERT one (successive halving started at 1 epoch minus static, -0.0006 [-0.0011,
-0.0001]) stays, since 12.30 and C2 read the same StudentBERT decisions. NLP stays covered by the
first reproduction (every NLP row of regret_compute.tsv at full precision).

## What does not change

Decisions, inputs, methods, outcomes, the verdict rule and every other part of the design. C2 keeps
the 12.27 NLP curves (one campaign per table, and the campaign on which the rule's results were
recorded), so the design's limitation reads: the 12.27 NLP curves stop at epoch 3; the 10-epoch
reruns of 12.28 exist but are not used.
