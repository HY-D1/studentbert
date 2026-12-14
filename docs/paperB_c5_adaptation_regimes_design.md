# C5: the frozen-to-fine-tuned gap as adaptation deepens

Prof. Hazra (task list of 2026-11-30, Paper B, C5): measure the frozen-to-fine-tuned gap as
adaptation deepens (linear probe, LoRA or last-block tuning, full fine-tuning, and LP-FT, Kumar et
al., ICLR 2022), on knowledge tracing and a small vision subset. It answers the expected "what
about LoRA?" question and tests a more general finding: the gap grows with adaptation depth. This
file fixes the regimes, the recipe, the outcomes and the reading rule before any C5 code or run
exists. Written on 2026-12-14.

## Hypothesis (fixed before any run)

The shift between frozen and adapted rankings grows with adaptation depth: probe < last block <
full fine-tuning. LP-FT is expected to fall between probe and full fine-tuning (it starts the full
fine-tune from a trained head). The last-block regime is chosen over LoRA: it is the other option
in her text, needs no new dependency, and applies the same way to the 6-layer knowledge-tracing
encoder and to the vision models.

## What is known and what is new

Known (recorded): full fine-tuning golds (12.3: Track B, N=3000, 20 epochs, learning rate 1e-3,
six seeds) and the frozen logistic reference (12.10, 14.9). Known in vision: nothing until C6 runs.

New: probe, last-block and LP-FT golds on knowledge tracing, and the same on a vision subset after
C6; the gap per regime. Evidence class: pre-specified (this file is committed before any C5 code
or run).

## Regimes, knowledge tracing

A new script imports scripts/finetune_edubert.py unchanged (EduBERTForKT, run_epoch,
make_lr_lambda, the loading of transferable tensors, the 3,000-learner draw) and changes only which
tensors train. Everything else is the gold recipe: Adam, learning rate 1e-3, batch 64, warmup
fraction 0.1, 20 epochs, best epoch by validation AUC, test AUC at that epoch.

- Probe (P): every tensor loaded from the source checkpoint is frozen; the tensors the loader does
  not transfer (the target's skill table and skill head for a foreign source, and the KT head)
  train. Freezing exactly the loaded tensors treats own and foreign sources the way the loader
  already does.
- Last block (B): P, plus the last of the 6 encoder layers trains. The script aborts if the
  backbone does not hold exactly 6 layers.
- Full (F): the recorded gold. For like-for-like seeds, F here is the mean over seeds 42, 1, 2 of
  the recorded runs (executions.tsv); the six-seed gold of 12.3 is reported next to it.
- LP-FT: P for 5 epochs (best validation epoch kept), then the full gold recipe (20 epochs, all
  tensors, learning rate 1e-3, warmup 0.1) from that state. The only difference from F is that the
  untransferred tensors start trained, not random.
- run_epoch is reused unchanged, so dropout stays active in frozen layers during training, as in
  the full fine-tune.
- Pairs and seeds: all 49 source-target pairs (7 sources, 7 targets), seeds 42, 1, 2; run names
  c5_<regime>_<target>_from<source>_n3000_seed<seed>.

## Regimes, vision subset (after C6)

- Candidates and targets fixed now: the 12-model heterogeneous zoo of
  docs/paperB_c6_vision_design.md, on CIFAR-100 and EuroSAT.
- P: the C6 frozen logistic reference (no new runs). F: the C6 gold. B: last block (the last ViT
  block, or the last ConvNeXt stage) plus a new head. LP-FT: the head starts from the C6 logistic
  readout (its standardization folded into the linear layer), then full fine-tuning with the C6
  recipe.
- B and LP-FT use the C6 recipe at the learning rate C6 chose for F on that (model, target); seeds
  42, 1, 2.

## Outcomes (per domain and regime)

For each regime r, the gold of r is the seed-mean test AUC (knowledge tracing) or test accuracy
(vision).

1. Shift, estimator-free: Spearman correlation between the frozen reference (12.10 R0 on knowledge
   tracing; the C6 logistic reference on vision) and the gold of r, per target; mean over targets.
   Lower means a larger shift.
2. Per estimator (H-score, LogME): rho_tuned against the gold of r, gap_r = rho_frozen minus
   rho_tuned (rho_frozen as 14.2 or C6), top-1 and regret against the gold of r.
3. Paired differences over targets: shift and gap of B minus P, F minus B, and F minus LP-FT, each
   with a 95% cluster bootstrap interval over targets and the leave-one-target-out range
   (paperB_stats.summarize) on knowledge tracing. Vision has 2 targets: per-target values only.
4. Descriptive: test AUC or accuracy by regime (does deeper adaptation pay?), and how often each
   regime's best candidate differs from F's.

## Reading rule (fixed here; knowledge tracing, per estimator and for the shift)

- "Supported": B minus P and F minus B are both positive (larger gap, lower shift correlation) with
  intervals that exclude zero.
- "Partly supported": both point estimates in the predicted direction, at least one interval spans
  zero (inconclusive).
- "Not supported": either point estimate in the opposite direction.

LP-FT is reported against P and F without a rule. Vision is reported per target as a direction
count (the predicted order holds on k of 2 targets), descriptive.

## Runs and compute

- Knowledge tracing: 49 pairs x 3 new regimes x 3 seeds = 441 runs; F needs no runs. Time per run
  is Unverified; P and B train fewer tensors but run the same forward passes, LP-FT runs 25
  epochs. Rough total 100 to 150 GPU-hours if a run takes about 0.3 GPU-hours, Unverified. A
  pilot (one target, 7 sources, seed 42, the 3 regimes: 21 runs) measures it; if it projects more
  than 150 GPU-hours, the seeds become 42 and 1 through an amendment before launch. Pilot runs
  count as main runs if nothing changes.
- Vision: 12 models x 2 targets x 2 regimes (B, LP-FT) x 3 seeds = 144 runs, after C6.
- Recorded as the next free RESULTS.md 14.N section (knowledge tracing first, vision as a later
  section), assigned to Paper B in tools/split_results_by_paper.py.

## Limitations

- Last-block tuning stands in for LoRA; a LoRA regime is not run.
- One learning rate per regime (the gold rate on knowledge tracing, C6's rate for F on vision);
  shallower regimes might prefer other rates (C4 tests rates for full fine-tuning only).
- Knowledge-tracing probes still train the target skill table for foreign sources, which the
  frozen readout of 12.10 does not (its reset tensors stay at their random start), so P is not the
  same quantity as the 12.10 reference.
- 7 targets on knowledge tracing and 2 on vision; vision is descriptive.
