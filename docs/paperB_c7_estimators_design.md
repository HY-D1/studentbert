# C7: SFDA, PED, LEAD, TransRate and GBC on the vision benchmark

Prof. Hazra (task list of 2026-11-30, Paper B, C7): run SFDA, PED, LEAD, TransRate and GBC on the
vision benchmark using the official code; not on knowledge tracing, since these estimators assume
class geometry that a binary correctness task does not have. This file fixes the code sources, the
inputs, the outcomes and the reading rule before any C7 code or run exists. Written on 2026-12-14.

## Code sources (searched on 2026-12-14; confirmed when the setup step clones them)

- SFDA (Shao et al., ECCV 2022): official repository github.com/TencentARC/SFDA.
- PED (Li et al., ICCV 2023): official repository github.com/lixiaotong97/PED (named in search
  results; Unverified until cloned).
- LEAD (Hu et al., CVPR 2024): no official repository found.
- TransRate (Huang et al., ICML 2022): no repository found; the paper's appendix (A.7) prints a
  Python implementation.
- GBC (Pandy et al., CVPR 2022): no official repository found.

Rule, fixed here, in order: the official repository; else the authors' own printed listing; else
an implementation in a public repository of a later paper that compares the estimator on this
zoo (named and pinned at setup); else our own implementation from the paper's equations. The
report labels each estimator's source (official, authors' listing, third-party, ours). Each
repository is cloned on the cluster outside the studentbert clone at a commit pinned in the setup
log, with the md5 of every file used; nothing is copied into this repository. Estimator code runs
unchanged; a new harness script calls it.

## Inputs and settings

- The C6 features (docs/paperB_c6_vision_design.md): pooled penultimate features of the training
  images (at most 10,000 per target) for both zoos on the 4 targets, with their labels; the C6
  golds (seed-mean and single-seed) and the C6 frozen logistic reference.
- Each estimator at the default settings of its code or paper, not tuned on our golds.
- Inputs beyond features and labels (for example source logits) are decided from the paper or code
  at setup. A candidate an estimator cannot score (for example a model without a source
  classifier head) is listed as not scorable, never imputed, and the rankings for that estimator
  use the scorable candidates only, with the count stated.

## Outcomes (per estimator, zoo and target)

1. As C6 Outcome 2: rho_frozen, rho_tuned, gap = rho_frozen minus rho_tuned, top-1 and regret
   against the gold, next to H-score and LogME from C6.
2. Weighted Kendall tau against the gold (scipy.stats.weightedtau with its defaults), the metric
   these papers report, for comparability only.
3. C6 hypothesis comparisons H1 and H2 on the gap, per added estimator, as counts (on the mean gold
   and in k of 3 single-seed golds).
4. Comparability check, descriptive and not a gate: on the standard zoo with the published golds
   (C6's pinned TSV), our weighted tau next to the values the SFDA, PED and LEAD papers publish
   for the same targets, copied into a pinned TSV with paper, table and page for every number and
   checked against the PDF before the script runs (which targets they cover is Unverified now).
5. Seconds per score for each estimator.

## Reading rule (fixed here)

The question is whether the frozen-to-fine-tuned gap seen with H-score and LogME also holds for
these estimators. Per estimator, the gap is computed on the 8 (zoo, target) cells on the mean
gold. "The gap holds" if it is positive on at least 6 of 8 cells; "no gap" if it is positive on at
most 2 of 8; otherwise "mixed". Counts on the single-seed golds are reported next to it. With 4
targets per zoo there is no interval over targets; the reading is a count, not a significance
claim.

## Runs and compute

- CPU jobs on the cached C6 features (short partition), one per estimator and zoo; no GPU and no
  fine-tuning. Time Unverified; Outcome 5 records it.
- Runs only after the C6 features and golds exist and are recorded.
- Recorded as the next free RESULTS.md 14.N section, assigned to Paper B in
  tools/split_results_by_paper.py.

## Limitations

- Official code was found for 2 of the 5 estimators (SFDA, PED); the other three use the sources
  of the rule above, and the report says which.
- Our features differ from the published settings (training cap, each checkpoint's own
  preprocessing), so Outcome 4 differences can come from inputs, not from the estimator code.
- Published defaults may have been chosen on the authors' benchmarks.
- Some estimators may not score the self-supervised or CLIP-style candidates, which shrinks their
  rankings in the heterogeneous zoo.
- Not run on knowledge tracing (her instruction), so these estimators have no knowledge-tracing
  numbers.
