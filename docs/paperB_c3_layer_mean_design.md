# C3: layer-mean features for H-score and LogME

Prof. Hazra (task list of 2026-11-30, Paper B, C3): Garbas, Ploner and Akbik (Findings of ACL 2024,
"Choose Your Transformer") report that averaging representations over layers raised the
correlation with fine-tuned ranks from 0.58 to 0.86 for LogME and from 0.65 to 0.88 for H-score;
if this closes much of our frozen-to-fine-tuned gap, the story changes, so it must be known before
writing. This file fixes the features, the outcomes and the reading rule before any C3 code or run
exists. Written on 2026-12-14.

## What the paper does (read 2026-12-14 from the ACL Anthology PDF)

- Layer mean: the mean of all hidden representations of the transformer (their Section 3.2);
  their per-layer figures index the encoder layers (12 for BERT-base), so the embedding output is
  read here as not included. They also report "best layer" and "average of scores".
- Their H-score is the regularized version of Ibrahim et al. (2023), not the plain form.
- Their numbers are Pearson correlations between estimator scores and fine-tuned scores over 20
  language models, per dataset, averaged over 6 datasets (their Table 3: H-score 0.6481 to
  0.8797, LogME 0.5807 to 0.8636). Paper B uses Spearman over 7 candidates per ranking, averaged
  over rankings, so the two are not the same quantity.

## What is known and what is new

Known (descriptive, already seen): per-layer scores of the knowledge-tracing encoders exist in
tg1_layerdiag7_kt_<target>.jsonl (scripts/diagnose_logme.py, layers L0 to L6, plain H-score and
LogME); 12.4 reports per-layer LogME rank correlations on three targets and 12.9 the per-layer
H-score diagnostic on Algebra 2006. No layer-mean feature has been computed in either domain, and
no shrunk H-score on knowledge tracing. NLP last-layer features and scores exist (task4_extract.py,
task4_score.py, which already scores a shrunk H-score; RESULTS.md 13, 14).

New: H-score and LogME on layer-mean features in both domains, the Paper B headline numbers on
them, and the gap they leave. Evidence class: pre-specified (this file is committed before any C3
code or run).

## Features

- Knowledge tracing: the 7 source encoders (pretrained view, trained skill tables as recorded, no
  scratch), 7 targets, estimator seeds 42, 1, 2, the positions scripts/diagnose_logme.py selects
  (3,000 target learners, at most 50,000 positions, the same sample per seed). Last layer: the L6
  output, as now. Layer mean: the elementwise mean of the L1 to L6 outputs at the same positions.
  A new script reuses diagnose_logme.layer_features unchanged (it is not edited).
- NLP: the 7 encoders, 5 tasks (Airline included, as in 13.1), seeds 42, 1, 2, the same 10,000
  training examples per task and seed (task4_extract.sample_indices), max length 256, both
  poolings (first token and mean over non-padding subwords). Last layer: as now. Layer mean: the
  mean over the encoder layers (hidden states 1 to the last, embedding output excluded) of the
  pooled vectors; pooling and layer averaging are both averages, so the order does not matter. A
  new extractor writes both; scripts/task4_extract.py is not edited.
- Secondary feature (both domains): the layer mean with the embedding output included (L0 to L6;
  hidden states 0 to the last), to show whether that reading choice matters.
- Estimators on every feature set: plain H-score and LogME (the Paper B estimators; knowledge
  tracing LogME is the pooled logme_kt_causal form, NLP LogME the multiclass mean evidence of
  task4_score.py), and the shrunk H-score (Ledoit-Wolf, src/estimators/hscore.py shrink=True),
  which is closer to the regularized H-score the paper uses.

## Reproduction before any new number (abort on a difference)

- Knowledge tracing: the new L6 plain H-score and LogME scores equal the tg1_layerdiag7 L6 scores
  within a relative 1e-4 per target, seed and candidate, and give the 12.3 values (H-score +0.5221,
  11/21, 0.0012; LogME +0.4507, 10/21, 0.0017).
- NLP: the new last-layer scores equal task4_scores.jsonl (the file 14 pins) within a relative
  1e-4 per task, pooling, seed and encoder, and give the 14.2 values (H-score +0.3429, 10/30,
  2.70; LogME +0.3405, 13/30, 2.46).
- Both: the recorded 14.2 gaps (knowledge tracing +0.2806 for both estimators; NLP H-score
  +0.4583, LogME +0.4440) reproduce from the last-layer scores.

## Outcomes

Rankings and gold exactly as in 14.2: knowledge tracing 21 rankings against the six-seed Track B
N=3000 fine-tuned gold; NLP 30 rankings (10 settings) against the published fine-tuned results
with the 13 tie rule. Frozen side: knowledge tracing the 12.10 logistic readout gold
(frozen_gold_cells.tsv, lambda 1e-4), NLP the published frozen results; neither changes here.

1. Primary, per domain and estimator (plain H-score, LogME): mean Spearman with the fine-tuned gold
   on last-layer and on layer-mean scores, and the paired per-ranking difference (layer mean minus
   last layer) with a cluster-bootstrap interval over targets or tasks (analysis/paperB_stats.summarize,
   warning_metrics.cluster_ci, 20,000 resamples, random.Random(0), with the leave-one-out range);
   top-1 and regret on both.
2. The gap on layer-mean scores: their Spearman with the frozen gold minus their Spearman with the
   fine-tuned gold, with the same interval, next to the recorded gap; and the share of the
   recorded gap closed, the outcome 1 difference divided by the recorded gap (point value).
3. Secondary, shrunk H-score: outcomes 1 and 2 for it, and the four cells plain or shrunk by last
   layer or layer mean, so the effect of layer averaging is separated from that of
   regularization.
4. Secondary, the embedding-included layer mean: outcome 1 for it.
5. Descriptive, the paper's metric: the Pearson correlation between scores and fine-tuned values
   per ranking, mean over rankings, last layer against layer mean.

## Reading rule (fixed here)

Per domain and estimator (plain H-score and LogME), from outcome 1:
- "closes much of the gap" if the layer-mean increase in fine-tuned Spearman is at least half of
  the recorded 14.2 gap and its interval excludes zero;
- "improves, but closes less than half of the gap" if the interval excludes zero and the increase
  is below half;
- "no clear change" (inconclusive) if the interval includes zero;
- "worse" if the interval lies below zero.
Half is fixed here because a gap reduced by half or more would change how much of the Paper B
story rests on the frozen-to-fine-tuned shift. The secondary rows are reported without a verdict.

## Runs and compute

Feature extraction on GPU: knowledge tracing 7 targets x 7 encoders x 3 seeds = 147 passes; NLP 7
encoders x 5 tasks x 3 seeds = 105 passes; scoring on CPU. A few GPU-hours in all, Unverified until
the first jobs report their times. Outputs go to a new folder; the existing feature and score
files are not touched. Result recorded as RESULTS.md 14.12 (Paper B).

## Limitations

Our candidate sets are small (7 per ranking against their 20), so per-ranking correlations are
coarse; their correlation is Pearson, ours Spearman (outcome 5 bridges this descriptively). The
knowledge-tracing encoders have 6 layers and the NLP encoders 6 or 12, so "layer mean" averages
different depths. The embedding-exclusion reading is ours (outcome 4 reports the other). The NLP
gold is published results from one recipe; the knowledge-tracing gold is one recipe (C4 tests
three rates). Best layer and average of scores are not run: the task names layer-mean features,
and best layer picks the layer on the same scores it is judged by.
