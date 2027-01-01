# Paper B, final tasks: own NLP runs at the tuned rate, LP-FT on DTD, missing numbers, main figure

Prof. Hazra (document "Paper B: Final Experiment Tasks Before Writing", received 2026-12-31) asks for five
tasks. This file fixes the gold, the tests, the runs and the readings before any code or run of them. Written
on 2026-12-31.

## What is known

1. The seed-noise test on our own NLP runs at 5e-5 with 6 seeds (14.28): H-score gap +0.1560, mean fake gap
   +0.2064, p 0.7651; LogME +0.1512, +0.1999, p 0.7631.
2. The mean gaps of our own runs at the tuned rate (14.27): H-score +0.2702 [+0.1214, +0.4190], LogME +0.2786
   [+0.1226, +0.4405], and per setting the agreement with the published fine-tuned ranking. At 5e-5 on seeds
   42, 1, 2: +0.2988 and +0.2500.
3. Which runs collapsed: 8 of 420 at 5e-5, 144 of 210 at 1.5e-4, none at 1.5e-5 or 5e-6.
4. Every vision result with three and five seeds (14.29 to 14.35), and LP-FT on 11 of the 19 cases below their
   reference (14.34): 5 of 11 reach it.

Not computed before this file: the seed-noise test (reliability, fake gaps, p) on any NLP gold at a tuned rate,
on the 5e-5 gold with seeds 42, 1, 2, or without collapsed runs; any LP-FT run on DTD. So the tests are fixed
after the gaps they use were read, and are pre-specified only in this sense.

A trial on simulated data only (300 repeats, 1,000 fake draws) was run before this file, with 7 models and 10
settings: without a shift p was below 0.05 in at most 4.0% of repeats with 3 seeds and 1.0% with 6 seeds. Two more
simulated trials of the test on tables with lost runs gave at most 1.0% (300 repeats, 1,000 draws) and 3.0%
(200 repeats, 500 draws) without a shift.

## Task 1: our own NLP runs at the tuned rate

Gold. The four-rate tuned gold of 14.27, as recorded: rates 5e-6, 1.5e-5, 5e-5 and 1.5e-4; for each setting,
encoder and held-out seed the rate with the highest mean validation accuracy after epoch 10 on the two other
seeds (exact ties: 5e-5, then the lower rate); the value of the seed is its validation accuracy at that rate.
Seeds 42, 1, 2, so 3 seeds in each of the 10 settings. No run is added: 3 is the minimum she set, and adding
seeds after a p-value is read would change the test. Test splits were never read, so the rate choice and the
score use validation rows of different seeds; on rte and airline all seeds share the same rows.

Test. 5a and 5b of docs/paperB_seed_noise_and_checks_design.md, unchanged (analysis/paperB_seed_noise.py
a9f254f845608d488ff4c9b55748032f): 2,000 fake draws, default_rng(0), p = (1 + count) / 2,001.

Main result: H-score, all 10 settings, the tuned gold. LogME is reported beside it.

Her rule, fixed here and not changed later: "if H-score has p below 0.05 at the tuned rate, the NLP claim also
covers our own runs. If not, it covers only the published results. In both cases the paper reports the 5e-5
result."

Side rows, which never replace the main row:

- tuned gold, reliable settings only (R at least 0.5 and lower limit above 0), her second check;
- 5e-5 on seeds 42, 1, 2: the recorded 5e-5 row has 6 seeds and the tuned row 3, so this row separates the
  rate from the number of seeds;
- one rate per setting and encoder for all three seeds (highest three-seed mean, chosen in sample): shows
  whether a rate that differs between held-out seeds matters;
- the three-rate tuned gold of 14.25 (without 5e-6);
- 5e-5 with 6 seeds without the collapsed runs (below).

Table 1b, per setting: published gap, gap at 5e-5 (6 seeds), gap at the tuned rate, for H-score and LogME;
Spearman correlation between the published fine-tuned means and ours, at 5e-5 and at the tuned rate; collapsed
runs among the 42 at 5e-5 and among the 21 used in the tuned gold.

Collapse rule (1c). Written in docs/paperB_b9_c4_nlp_design.md (outcome 4; commit da06606, 2026-12-23) before
the runs of that campaign: a run is collapsed if its validation accuracy after epoch 10 is at or below the
accuracy of always predicting the largest class of its validation rows. The script applies it again to all
1,050 runs and prints, per rate, how close the nearest other run is to that line. Collapsed runs stay in every
main row.

Without collapsed runs (side check only). Removing runs leaves different numbers of seeds per encoder. In a
setting with a removed run, encoder effects and seed effects are fitted together by least squares; an encoder's
mean is its effect plus the average seed effect; MSE is the residual sum of squares over N - M - S + 1 (N runs,
M encoders, S seeds); the number of seeds in the test is the harmonic mean over the encoders. With no run
removed this equals the recorded test. An encoder without any run left stops the script.

Frozen ranking (1d): for our own runs the gap uses the published frozen means (Bassignana et al. 2022, table 2),
as in 14.25 to 14.28. We have no frozen readout of our own on the NLP benchmark.

Simulated check, printed before the results: 7 models, 10 settings, 6 and 3 seeds, correlations 1.0, 0.8, 0.5,
R 0.3, 0.6, 0.9, 500 repeats, 2,000 draws, with sim_case() of the script above. Pass as in 5d: without a shift p is
below 0.05 in at most 7% of repeats in each of the 6 cases, and with correlation 0.5 and R 0.9 in at least 80%
at both sizes. If it fails, the p-values are still printed, with the failure beside them, and Prof. Hazra is
told before any use. The simulation has no rate choice in it.

## Task 2: LP-FT on the 8 remaining DTD cases

Cases: the 8 rows "not run" of 3_adaptation_3a.tsv (50815e1a34bb386f9c0a609df4d222d0), left out by the cap of 30
runs: 5 of the heterogeneous zoo and 3 of the standard zoo. 24 runs, seeds 42, 1, 2. Recipe, rates, readouts,
start check (within 1.0 point of the frozen reference on the validation images) and code as in 14.34
(scripts/c6x_adapt.py e84eb59d3cf870967cfec7203cdb0837); only the cap changes, for DTD only. New runs go to
their own folder.

Precision: 16-bit mixed precision as before. If a case stops at its start check, which happens before any
training step, all its seeds run in float32 as in amendment 3 of the vision design, and the report says so. No
other reason leads to float32. If the start check fails again, or the second try below fails, the case is
listed as failed, without LP-FT runs. The report script needs every run on the list, so in that event alone a
new script makes the same report without this case.

A run stopped by an error, a node fault or a timeout is sent again once. A run that finishes with a poor
accuracy is a result and stays. The report is made once, after all runs are complete.

Report: a case reaches the reference if its correct test images over the three seeds are at least three times
those of the reference, as in 14.34. Count over the 8 cases, and over all 19. Also the number of cases below
the reference with the five-seed gold (14.35), which cases enter and leave the list, and whether each of them
has LP-FT runs. Fine-tuning stays the main result.

## Task 3: DTD in the standard zoo

No new analysis. The reason (fewer training images than features for 4 of the 11 models, so the H-score of these models
sits at its maximum and LogME has no finite value), the dates of the rule, and the recorded mean gap with DTD
scored on training plus validation images are taken from the designs and from 14.29, 14.31 and 14.35.

## Task 4: missing numbers

- 4a: mean gap of our own NLP runs at 5e-5 (6 seeds) and at the tuned rate, H-score and LogME.
- 4b, 4c: recorded in 14.35; printed again with the lowest fake gap.
- 4d: mean correlation with the frozen and with the fine-tuned ranking, per vision zoo, five seeds.
- 4e: heterogeneous zoo without BloodMNIST and EuroSAT, five seeds: mean gap. This row was chosen after the
  results were read and is descriptive; no p-value is computed for it.
- 4f: R with limits for every target of every setting: knowledge tracing, published NLP, our own NLP at 5e-5
  and at the tuned rate, both vision zoos with five seeds.

Intervals: cluster bootstrap over the targets, for NLP over the 5 tasks (20,000 resamples, random.Random(0),
equal-tail 95%), then the leave-one-group-out range. An interval that spans zero is inconclusive.

## Task 5: data of the main figure

Rows: knowledge tracing, published NLP, our own NLP at 5e-5 (6 seeds), our own NLP at the tuned rate, standard
zoo and heterogeneous zoo with five seeds. Per row and score: the lowest of the 2,000 fake mean gaps of the
test itself, their 95% point, the real mean gap and p. The fake gaps are drawn again with the same generator
and must give the recorded mean, 95% point and p.

Agreement: the gap is above the 95% point exactly when p is below 0.05. The script prints this for every row.
The 95% point is interpolated between two fake gaps, so a gap between these two can have p = 101 / 2,001 =
0.0505 and lie above the point. Any disagreement is reported to Prof. Hazra before the figure is used. The
figures (H-score, and LogME for the appendix) are drawn by a later script from the recorded numbers.

## Order and reproduction

One run of the analysis script gives Tasks 1, 4 and 5. It first reproduces the recorded rows of the tests and the
reliability (14.28, 14.35), the two vision mean gaps, the intervals and the agreement values of 14.27, and
stops if one differs. Task 2 has its own script after the runs.

This comparison was tried on the recorded files, without knowledge tracing, before this file was committed: all
70 values and lines agreed. The trial printed only that count; no fake gap or p of a gold at a tuned rate, on
seeds 42, 1, 2 or without collapsed runs was computed.

## Limits

- The tuned row has 3 seeds and the 5e-5 row 6, so the two differ in more than the rate.
- The cls and mean settings of one task share their data, and the test treats the 10 settings as independent.
- Choosing the rate on two seeds adds noise that the test sees only through the residuals.
- p of 0.05 or more means the gap could be seed noise. It is not evidence that there is no gap.
- Vision: three of the five seeds were read before the other two were run.
