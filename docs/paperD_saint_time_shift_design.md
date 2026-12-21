# Paper D: SAINT+ with the response-time stream shifted (design)

Written 2026-12-21, before any run it governs. The generator, the analysis script and its tests are
written with this note and tested on synthetic fixtures only; no run of the shifted model exists.

## Why

Prof. Hazra's plan (2026-11-25) lists for Paper D ("When Response Time Leaks the Answer: Temporal
Leakage in Knowledge Tracing") "complete leakage-safe experiments". RESULTS.md section 1 records
SAINT+ as the highest baseline on 5 of 7 datasets and carries a response-time caveat: in
src/models/saint_plus.py the response-time bin is added to the encoder input unshifted (line 74,
`enc_in = self.skill_emb(skill) + self.pos_emb(pos) + self.time_emb(time_bin)`), and the causal mask
admits the diagonal (line 65, `diagonal=1`), so the prediction at step t sees the response time of
step t. tests/test_kt_baseline_leakage.py (test_old_saint_time_bin_leaks_and_shifted_does_not)
confirms this for the recorded model and its absence for the shifted one. The 2026-12-18 audit
(item 11) added src/models/saint_plus_shifted.py and a draft block C; this note fixes the
experiment before it runs.

## The two models

- A, `--model saint` (src/models/saint_plus.py, md5 cd2a660d10cc03762a78930c1127ceb1): the recorded
  SAINT+.
- B, `--model saint_shifted` (src/models/saint_plus_shifted.py, md5
  15055afec2f1aef4bd99df7161171bcf): the encoder gets skill and position only (line 13); the
  decoder gets the previous step's correctness and the previous step's time bin, with 0 at
  position 0 (lines 14 to 18). B changes two things relative to A: the time stream is shifted by
  one step, and it moves from the encoder to the decoder. This experiment does not separate the
  two; any difference is the effect of the pair.

Same weights shapes in both (the test test_shifted_loads_the_old_weights), same training script
scripts/train_baseline.py (md5 fe2d682310bb437f1c9d6a47246f12fa).

## Runs

Two datasets, both models, 6 seeds (42, 1, 2, 3, 4, 5): 24 runs, one run per job.

- ASSIST2017: the dataset of the audit's block C, the cheapest (1 h wall per run in base2); SAINT+
  is below DKT there (section 1: 0.6290 against 0.6974).
- Algebra2006: the row where SAINT+ leads DKT by the most (0.8748 against 0.8028), so the one where a
  time leak would matter most for the table's ranking.

Recipe: the recorded base2 command line (slurm/generators/gen_baselines_uniform.sh), with only the
model and the run name changed: `scripts/train_baseline.py --model {saint,saint_shifted}
--processed_dir ../processed/<ds> <budget> --seed <S> --epochs 30 --run_type
base3_<model>_<ds>_seed<S>` (budget: none for assist2017, the full training split; `--n_students
100000` for algebra2006, its full split); defaults otherwise (batch 64, lr 1e-3, warm-up 0.1,
dropout the model default 0.1, max_seq_len 512); no `--wandb`. GPU type v100-sxm2 as in base2.
The new prefix base3_ cannot collide with any recorded log. Generator:
slurm/generators/gen_paperd_saint_shift.sh (queue for tools/drip_submit.sh).

A, run again under the current code, is the same-code control: the code changed since base2
(scripts/train_baseline.py and src/data/dataset.py gained options that default to the old
behaviour), and GPU nondeterminism can move a seed. The primary comparison uses only the new runs.

## Outcomes (fixed before the runs)

Per-seed values are the 4 dp test AUC banners of the logs (`test AUC     : 0.xxxx`), the only
per-seed record without W&B; a difference of two banners carries at most 0.0001 of rounding.
analysis/paperD_saint_shift.py computes everything from these values with Decimal, rounds once at
the end (4 dp, half away from zero), and reports each dataset separately (no mean over datasets).

1. Primary, per dataset: the paired difference B minus A, per seed, its mean, a 95% percentile
   bootstrap interval over the 6 seed differences (analysis/intervals.py boot_ci, 20,000
   resamples, seed 0) and k of 6 seeds with B below A. Reading rule: an interval wholly below zero
   reads "the recorded SAINT+ result on this dataset depends on the time stream as recorded
   (shift and placement together)"; an interval that spans zero is inconclusive; an interval
   wholly above zero is reported as found.
2. Descriptive, per dataset: the shifted mean against the section 1 row (DKT, AKT, SAINT+ means of
   that row), stating where B would rank among the three baselines. No interval: the section 1
   means come from other runs.
3. Reproduction check, descriptive, per dataset: A (new) against the recorded section 1.1 per-seed
   values, seed by seed: the mean difference and the largest absolute difference. If any absolute
   difference exceeds 0.005, the report says the current code or hardware does not reproduce the
   recorded cells; the primary outcome is unaffected (it uses new runs only).

Completeness: exactly one completed log (banner, test AUC, 30 epoch lines) per model, dataset and
seed, or the script stops. Incomplete logs (no banner) are listed and ignored.

## Evidence class and limits

Pre-specified once this note is committed before the first run. Two datasets of seven; the other
five (and the shifted model in any other table) need an amendment and Harry's yes, since they cost
about 60 more runs. The experiment cannot say which of the two changes (shift, placement) drives
a difference. AUC only; ECE is printed by the script but not analysed. Claims and framing for
Paper D are Prof. Hazra's; the result goes to RESULTS.md as a new 15.x follow-up section assigned
to Other papers.
