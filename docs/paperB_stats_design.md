# Paper B statistics on existing results: D1 to D5, E3 and F1

Prof. Hazra and Dr. Dinesh (task list of 2026-11-30, Paper B): do the statistics tasks D1 to D6
now on the existing results, as reusable scripts that are rerun on the new results (vision
benchmark, learning-rate sweep, adaptation regimes) as they arrive; E3, a table separating
pre-specified from exploratory analyses; F1, one figure splitting each estimator's selection error
into a frozen-to-fine-tuned shift part and an estimation part. This file fixes every quantity
before `analysis/paperB_stats.py` exists. Written on 2026-11-30. D6 (readout regularization, MLP
readout) needs new frozen fits and gets its own design; sections A and B of her task document
were not received, so F1 follows the definition in her F1 text and may be amended once A1 and A2
arrive.

Status, stated plainly: every number below is computed from results that already exist and were
seen (RESULTS.md 12.3, 12.7, 12.10 to 12.12, 12.15 to 12.20, 13.1). The rankings, regrets,
counts and detector metrics are known; new here are the seed-SD ratios, the cluster intervals and
leave-one-out ranges for the headline numbers, the paired intervals at matched coverage, the
early-epoch rank agreement of D5, the shift and estimation parts of F1 and their normalization,
and the E3 table. The analysis is descriptive: it adds uncertainty and decomposition to known
results and changes no rule, threshold or decision. Its definitions are fixed here, before any of
the new quantities is computed; the inputs exist only on the cluster, so nothing was test-run on
real data.

Results go into RESULTS.md section 14 ("Paper B tasks"), one subsection per task, each title
starting with the task identifier, all assigned to Paper B in tools/split_results_by_paper.py.

## Inputs (pinned by md5; the script stops on a mismatch)

Files under benchmark_final/ unless a path is given:

| file | md5 | used for |
|---|---|---|
| executions.tsv | 92a3e5250b50727f911fe6f09d4b225b | KT per-seed test AUC (D1, D3, F1) |
| estimators_cells.tsv | 3a69311ffa9b0d90befdb7287f4ce632 | KT per-ranking results (12.3) |
| frozen_gold_cells.tsv | 46008bbac2b0e3fba6b62b7f52359d73 | KT frozen reference (12.10) |
| reversal_pairs.tsv | 8f57558d142869b3e34a35ad18d095f7 | KT warning signal (12.17, 12.20) |
| trajectories.tsv | e93329cbc69ae8a3af843c544d43793b | KT early-epoch validation (D5) |
| warning_metrics.tsv | e0f40b73114194830b854e155a47c4b7 | 12.20 detector rows (D4) |
| warning_metrics_coverage.tsv | 4865675cb63b56d50ed18ccb719bb505 | 12.20 coverage rows (D4) |
| task4_scores.jsonl (task4 root) | 9dfe5d930681ec04d79cb52c149bbc4e | NLP scores (13.1) |
| configs/task4/bassignana2022_table2.tsv | 62dee49cdd471e280430885e28d6dd9d | NLP gold |

The NLP head-pair files and early fine-tunes of the three seed sets are read through
`analysis/warning_metrics.py` (pinned fb524748), which checks each against its report.

Code reused unchanged (imported, never edited): `analysis/warning_metrics.py` (loaders, AUROC,
`cluster_ci`), `analysis/evaluate_estimators.py` (`load_gold`, `annotate`, `spearman`),
`analysis/task4_evaluate.py` (`load_gold`, `load_scores`, `evaluate`, `judge`) and
`analysis/task4_ceiling.py` (`cells`). Reuse on new results: the inputs are command-line
arguments; the reproduction checks below are enforced when an input has its pinned md5 and are
reported as "not applicable" otherwise.

## Common definitions

- Domains and units. Knowledge tracing (KT): 7 targets, 21 rankings (estimator seeds 42, 1, 2),
  candidates the 7 pretrained sources (the pretrained view of 12.3; scratch excluded), gold the
  six-seed mean fine-tuned test AUC at N=3000 as `annotate` computes it, regret in AUC. NLP: 5
  tasks, 10 settings (task x pooling), 30 rankings (seeds 42, 1, 2), 7 encoders, gold the
  published fine-tuned mean over 5 seeds, regret in accuracy points. The 8-setting set of section
  13 (without Airline) is reported beside the 10-setting set of 13.1.
- Effective sample size. The independent units are the 7 KT targets and the 5 NLP tasks: the
  three estimator seeds of a target share one gold, and the two poolings of a task share its data
  and gold source. Every count is reported with both its unit count and its ranking count.
- Intervals. Cluster bootstrap over targets (KT) or tasks (NLP) with `warning_metrics.cluster_ci`
  unchanged: 20,000 resamples, `random.Random(0)`, percentile 95% interval, resamples with an
  undefined value dropped. Because 7 and 5 clusters give coarse intervals, every interval is
  reported with the leave-one-cluster-out range (the statistic's minimum and maximum when each
  cluster is removed in turn). An interval that spans zero is called inconclusive.
- Rounding. Full precision throughout (Decimal at the end), rounded once, half away from zero:
  4 places in AUC, 2 in points, 4 for correlations, 2 for ratios. Parts rounded separately need
  not add to a rounded total; the report says so where it happens.

## D1. Practical significance of each failure

For every ranking with nonzero regret, per estimator (H-score, LogME; KT 21 and NLP 30 rankings):

- regret = gold of the best candidate minus gold of the pick;
- KT seed SD: the pooled sample SD (n - 1) of the six per-seed test AUCs of the pick and of the
  best, sqrt((s_pick^2 + s_best^2) / 2); secondary: the sample SD of the six per-seed paired
  differences (best minus pick, seeds matched by seed number), and the number of seeds on which
  the best beats the pick;
- NLP seed SD: the pooled published tuned SD (5 seeds) of the pick and the best; no per-seed
  values exist. The MNLI mean-pooled rows whose tuned SDs repeat SciERC's in the published table
  (section 13) are flagged, and the summary is given with and without them;
- ratio = regret / seed SD; a failure below 1 is "within one seed SD".

Summary per estimator and domain: mean regret with interval and range; mean regret when a pick
tied with the best (the `equivalent` column of 12.3, the 0.1-point or interval rule of section 13)
counts as zero; the number of failures below 1 and below 2 seed SDs; the tie margin (0.001 AUC,
0.1 points); the median seed SD over the candidates. The 12.30 noise floor (0.0003 AUC) is quoted
with its 12.31 limitation, not recomputed.

## D2. Effective sample size and target-level intervals for the headline numbers

The manuscript's own list of headline numbers was not received, so the list is fixed here and
may grow by amendment: per domain, for H-score and LogME, mean Spearman rho against the fine-tuned
gold, top-1 share, tied-with-best share and mean regret; the same against frozen performance; the
paired difference of rho against frozen and against fine-tuned gold (the paper's central gap);
the frozen reference selector's rho, top-1 share and mean regret (KT 12.10, NLP 13.1); and, at
epoch 3, the warning rule's catch rate and false-alarm rate per NLP seed set. Each number is given
with its unit count, ranking count, interval and leave-one-out range. The Wilson intervals of
12.16 are quoted beside the cluster intervals for the warning counts.

## D3. Which failure target is robust

A table for ASSISTments 2017 and Algebra 2006: H-score's pick per estimator seed, its regret,
the D1 ratio, the seeds on which the fine-tuned best beats the pick (of 6), the frozen reference's
pick and regret, and the learner-bootstrap test intervals of 12.11 and 12.12 (quoted from
RESULTS.md, each line checked to occur exactly once). Wording rule, fixed now: a target is called
a robust failure when its learner-bootstrap test interval excludes zero and the best beats the
pick on at least 5 of 6 seeds; otherwise a near-tie, with the reason named. The report adds one
suggested sentence for the manuscript written under this rule.

## D4. The warning signal as a detector, toned down

Recomputed with the loaders and metrics of `warning_metrics.py`: per NLP seed set (42, 1, 2;
3, 4, 5; 6, 7, 8), the pooled NLP set and StudentBERT, at epochs 1 to 3: precision, recall, share
overtaken (the base rate), AUROC with interval for the early signal and the frozen margin. These
must equal the pinned 12.20 rows (the script stops otherwise). New, at matched coverage: in each
bootstrap resample, the followed set is recomputed and the margin set takes the same number of
recommendations with the largest frozen margins; reported are the paired differences (mean regret
of the rule's followed set minus that of following every recommendation, and minus that of the
margin set) with intervals and ranges. Following every recommendation equals a random choice of
the same size in expectation, so it is the chance comparison. Evidence class: post hoc and
exploratory (12.20, 12.32); about 10 settings, 5 task clusters. Wording rule, fixed now: "lower
regret" is written only where the paired interval lies below zero, otherwise "lower in point
estimate; the interval includes zero". The report adds one suggested sentence under this rule.

## D5. Why the short proxy ranks poorly while the warning rule works

Descriptive, StudentBERT only (NLP has no separate proxy). A side-by-side of the two budgets:
the proxy (scripts/fewshot_proxy.py, 12.3) fine-tunes on 50 or 200 learners of the training
split for 5 epochs under its own complete warm-up and decay schedule and is scored by its best
epoch's AUC on 100 other training learners; the rule reads the validation AUC after epochs 1, 2
and 3 of the full fine-tune (N=3000, or the whole training split on the five smaller targets)
under the 20-epoch schedule. Agreement with the fine-tuned gold, per ranking (21), 7 sources:

- proxy: rho, top-1 and regret from estimators_cells.tsv (must equal 12.3: +0.3027 and +0.2211);
- early ranking at epoch k = 1, 2, 3: rho of the validation AUCs of the fine-tune whose seed equals
  the estimator seed (trajectories.tsv) with the gold, `spearman` with tied ranks averaged; top-1
  and regret of the epoch-k leader (ties go to H-score's order, as in 12.27);
- the rule's own question, whether H-score's pick still leads at epoch k: caught and false alarms
  (must equal 12.17 and 12.20).

Each with interval and range. Limitation stated in the report: data size, epochs and schedule
differ together, so the comparison cannot say which of them matters; and the rule answers a
narrower question (keep one pick or not) than ranking all candidates.

## E3. Pre-specified against exploratory analyses

A table of the Paper B sections (12.3 to 12.21, 12.32, 13, 13.1), one row per section part,
built from a mapping written in the script. Classes: pre-specified (a design file in docs/
committed before the script that computed the result, as RESULTS.md records it); designed before
the run without a commit record; descriptive (summarizes or recomputes known results, no new
rule); retrospective (a rule applied to data that existed before the rule); post hoc (defined
after its results were seen). Every row carries a short quote from RESULTS.md that supports its
class, checked to occur exactly once, so the table fails loudly if RESULTS.md is quoted wrongly.

## F1. Shift and estimation parts of each estimator's regret

Per domain and estimator (H-score, LogME): total = the estimator's mean regret over its rankings;
shift = the frozen reference selector's mean regret (KT: the logistic readout of 12.10, L2 1e-4,
7 rankings; NLP: the published frozen means, 10 settings); estimation = total minus shift. Every
target and setting has exactly three estimator seeds, so this equals the mean over targets of the
per-target differences, and the intervals resample targets or tasks. Normalization within a
domain: the regret of a random pick, the mean over targets or settings of the best gold minus the
mean gold over the same candidates; each part is also reported divided by it. A negative
estimation part (the estimator beats the frozen reference) is reported as such. Also given: the
per-target parts, the 8-setting NLP variant, and the parts with tied picks counted as zero. The
figure is a stacked bar chart, one bar per estimator and domain, in normalized units, written by
the same script (PDF and PNG). The frozen references differ between domains (logistic readout on
KT, published frozen results on NLP; E2), which the figure's note states.

## Reproduction checks (stop on failure, when the input has its pinned md5)

12.3: H-score +0.5221, 11/21, 14/21, 0.0012; LogME +0.4507, 10/21, 13/21, 0.0017; proxies
+0.3027 and +0.2211. 12.10: oracle +0.5510, 5/7, 0.0007; H-score +0.8027 / +0.5221; LogME
+0.7313 / +0.4507. 12.12: per-target H-score regrets 0.002971, 0.003445, 0.001727, 0.000527.
13.1: H-score tuned +0.3429, 10/30, 2.70, frozen +0.8012; LogME tuned +0.3405, 13/30, 2.46,
frozen +0.7845; oracle +0.5036, 4/10, 1.85. 12.20: every row of warning_metrics.tsv and
warning_metrics_coverage.tsv.

## Outputs

`benchmark_final/paperB_stats_report.md` (one part per task), `paperB_stats.tsv` (long format:
task, domain, estimator, quantity, value, interval, range, units, rankings) and
`paperB_f1.pdf` / `paperB_f1.png`; the report lists every output's md5.

## Limitations

The KT results are retrospective and the NLP detector analysis is post hoc (12.20, 12.32); new
intervals add uncertainty to them but do not make them confirmatory. Seven and five clusters
make every interval coarse. The NLP warning results use the original 3-epoch runs, which the
10-epoch reruns did not reproduce exactly (12.29). The NLP seed SD is the published one, not ours.
