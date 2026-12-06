# A1/A2: the frozen reference selector on the estimators' rankings, with F1 on the same rankings

Prof. Hazra (feedback of 2026-12-01, Paper B, items A1, A2 and F1): the "oracle bound" claim is
neither new nor logically required, since a score computed from frozen features is not limited by
frozen readout accuracy. Check it on our own data: score the frozen reference on the same 21 KT
rankings as H-score and LogME (Spearman correlation with the fine-tuned gold, top-1, tied-with-best
rate, regret), compare per setting on NLP, and recompute the F1 split on the same rankings. If any
metric favors an estimator over the reference, the bound claim cannot stand. A2 renames the
"frozen oracle" to the "frozen reference selector": it ranks candidates by frozen readout
performance on held-out test labels, so it is not a usable method. This file fixes the analysis
before any code for it exists. Written on 2026-12-06.

## What is known and what is new

Known (descriptive, RESULTS.md 12.10, 14 and 14.7): the reference judged once per target, on its
frozen test AUC averaged over the three estimator seeds (frozen_gold_report.py averages over seeds
before judging): rho +0.5510, top-1 5/7, regret 0.0007 on KT; on NLP, one published frozen result
per setting: rho +0.5036, top-1 4/10, regret 1.85 points. H-score and LogME on KT over 21 rankings
(target by estimator seed): rho +0.5221 and +0.4507, top-1 11/21 and 10/21, tied 14/21 and 13/21,
regret 0.0012 and 0.0017. F1 in 14.7 used the seed-averaged KT reference as the shift.

New: the KT reference judged per estimator seed, so that it is scored on the same 21 rankings; the
paired comparisons below; F1 with a per-ranking shift. No per-seed reference ranking has been
judged before this file. Evidence class of the result: descriptive (no new data, no new compute,
no threshold tuned on the outcome), with the comparison rule fixed here before the numbers exist.

## Reference selector

- KT: for target T and estimator seed s, the reference score of each of the 7 sources is its
  `frozen_test_auc` in `frozen_gold_kt_T.jsonl` (scripts/frozen_gold_kt.py) for the primary
  readout of 12.10 (`frozen_linear`, L2 penalty 1e-4) and seed s, with s in 42, 1, 2. The frozen
  features of seed s use the same learner draw, position cap, vocabulary loading and random start
  as the estimators' seed s (12.10), so reference and estimator rankings are paired by seed.
- NLP: unchanged, the published frozen result per setting as in 14 (one value per setting, so it
  has no seeds).

## Judging (as 12.3 and 14)

Gold: KT, six-seed mean Track B N=3000 test AUC, pretrained view (7 sources); NLP, the
task4_ceiling gold of 14. Per ranking: Spearman correlation of scores with the gold, top-1 (the
pick is the gold best), tied (the pick is within the margin of the gold best: 0.001 AUC on KT, 0.1
points on NLP), regret (gold best minus gold of the pick). The KT judging uses
evaluate_estimators.annotate and judge, as 12.10 does.

## Outcomes

1. KT, 21 rankings: mean rho, top-1 k/21, tied k/21 and mean regret of the reference, next to
   H-score and LogME from the same loader as 14 (paperB_stats.load_kt). Per target: the
   reference's pick and regret for each seed.
2. KT, paired: for each estimator and metric, estimator minus reference over the 21 rankings, with
   a 95% cluster bootstrap interval over targets (warning_metrics.cluster_ci, as 14) and the
   leave-one-target-out range (paperB_stats.summarize).
3. NLP, 10 settings: each estimator's per-setting value is the mean over its three seeds of rho,
   top-1, tied and regret (so its top-1 is a fraction of 10 settings, 13/30 rankings being 4.33 of
   10); the reference's value is its one ranking per setting. Estimator minus reference per
   setting, with a cluster bootstrap interval over tasks and the leave-one-task-out range.
4. F1 on the same rankings, KT: unit (target, seed), 21 units grouped by target; total = the
   estimator's regret on that ranking, shift = the reference's regret on the same target and seed,
   estimation = total minus shift; normalized by the target's random-pick regret (gold best minus
   gold mean over the 7 sources, as 14.7); the same rows as 14.7 (total, shift, estimation, and the
   ties-as-zero variant). NLP F1 has one reference value per setting, so it equals 14.7 by
   construction; it is recomputed and must reproduce 14.7.

Comparison rule (her words, fixed here): for each domain and estimator, a metric favors the
estimator when the estimator's value over the same rankings is better than the reference's (rho,
top-1 or tied higher, regret lower). If any metric favors an estimator, the report says the bound
claim is contradicted by our data, naming the metrics. Point values decide; the intervals say
whether each difference is distinguishable from zero, and an interval that spans zero is called
inconclusive.

## Reproductions (the script aborts if any fails)

- The reference judged on the seed-averaged frozen AUC reproduces 12.10 per target (frozen best,
  rho, top-1, regret, rows of frozen_gold_cells.tsv 46008bba) and its means +0.5510, 5/7, 0.0007.
- H-score and LogME reproduce the KT values of 14 above; the NLP reference and estimators
  reproduce the NLP values of 14 (reference +0.5036, 4/10, 1.85).
- NLP F1 reproduces 14.7 (H-score total 2.70, shift 1.85, estimation +0.85; LogME 2.46, 1.85,
  +0.61) and the KT random-pick regret 0.0067.
- Every target has 7 sources with a primary-readout value for each of the 3 seeds.

The 7 jsonl files are not pinned in RESULTS.md (12.10 pins only the cells and report); their md5s
are recorded in the report, and the first reproduction is the content check.

## Limitations

A per-seed reference uses one train draw, so it is noisier than the seed mean behind 12.10, and the
7-ranking figures of 12.10 stay as they are. The NLP reference is a published result with no seed
variation, so the NLP comparison pairs one ranking with a three-seed mean; the domains' references
differ (E2). 7 targets and 5 NLP tasks, so every interval is wide.
