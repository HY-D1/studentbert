# Paper C: trajectories, compute, Quick-Tune, multi-fidelity and selective trust

Generated from RESULTS.md (md5 6a82d8a20848d8c6139f3d6b8f393fac) by tools/split_results_by_paper.py. Do not edit: RESULTS.md stays the record, and every section below is copied from it unchanged. Sections, with the md5 of their text:

- 12.22: 6392724f81af44ab39099997ca3282d3
- 12.23: 93b91e8062ad824a3ccfde33ef9b5980
- 12.24: 79b884997aa661cc928c29d23e7e2f60
- 12.25: 8dc9e8ad9a1fc7c97351adfed5a7e6e4
- 12.26: c693e05224dcea69825a0c916412b632
- 12.27: df90cccbdf4689f68030cc59be843a95
- 12.28: d4a3b48cb1b9f972f25ab0c227cec2b4
- 12.29: 1941de4498107feb47c7ffbb55f2069f
- 12.30: 31c2e841fff3d5946d105ce993a5925d
- 12.31: 4f712713ef0b12879146f0ce0dd81cd7
- 12.34: 3a4b5108ff64cfd8a2e98bcdf2432173
- 15.2: 790b4223bcb977a1dc097691ce348e27
- 15.7: 1976822dc878fc4fb0450d5c7f7495ec
- 15.20: e49852849dc32077d2cfeb119038d98c
- 15.28: 5be413f87197368d89972c1d89d1d537
- 15.30: 78bdca884060307fc86c0c11ac2df91f
- 15.31: 61464c564a44663481035b06f6339791

---

### 12.22 Measured cost of fully fine-tuning every StudentBERT candidate (analysis/kt_finetune_cost.py, commit 4c8e75c, job 11631444)

Task: Prof. Hazra (Nov 2026) asked for the measured cost of fully fine-tuning all candidates on one
KT target, toward a regret-versus-compute analysis. Source: the runs behind the Track B gold in
executions.tsv (task kt, valid for the primary analysis, 20 epochs, 3,000 target learners or the
whole training split). Every target, candidate and seed was run twice (campaigns TG1 and N3000P); a
rerun is not part of a method's cost, so each counts once, at the median elapsed time of its copies.
Elapsed is the scheduler's wall-clock time for a one-GPU job, including start-up, data loading and
evaluation, so it is an upper bound on training time.

Files (md5): kt_finetune_cost.py f0470c7cd0b60990e8955bb9439d846d, executions.tsv
92a3e5250b50727f911fe6f09d4b225b, kt_finetune_cost_report.md 19400b9033fa169bb7f78d1269d624f2,
kt_finetune_cost.tsv 8d48cdbf826faab22a1cccce4fd81d89.

Report as written by analysis/kt_finetune_cost.py (heading lowered two levels):


Source: executions.tsv (md5 92a3e5250b50727f911fe6f09d4b225b). One run per target, candidate and seed (20 epochs, 3,000 target learners or the whole training split), at the median elapsed time of its copies; wall-clock of a one-GPU job.

| target | fine-tunes | all candidates x 6 seeds (GPU-h) | one seed, all 8 candidates (GPU-h) | minutes per fine-tune | GPU | copies per run |
|---|---|---|---|---|---|---|
| algebra2005 | 48 | 0.71 | 0.12 | 0.8 to 1.0 | v100-sxm2 | 2 |
| algebra2006 | 48 | 1.34 | 0.22 | 1.5 to 1.8 | v100-sxm2 | 2 |
| assist2009 | 48 | 2.70 | 0.45 | 3.2 to 3.7 | v100-sxm2 | 2 |
| assist2017 | 48 | 1.53 | 0.26 | 1.8 to 2.3 | v100-sxm2 | 2 |
| bridge2006 | 48 | 1.13 | 0.19 | 1.3 to 1.6 | v100-sxm2 | 2 |
| ednet | 48 | 19.83 | 3.30 | 23.3 to 35.9 | v100-sxm2 | 2 |
| junyi | 48 | 5.56 | 0.93 | 6.5 to 9.5 | v100-sxm2 | 2 |

Whole grid (7 targets x 8 candidates x 6 seeds): 32.8 GPU-hours.

Files: kt_finetune_cost.tsv 8d48cdbf826faab22a1cccce4fd81d89

_Read: fully fine-tuning all 8 candidates once, at one seed, costs 0.12 to 0.45 GPU-hours on the
five smaller targets, 0.93 on Junyi Academy and 3.30 on EdNet, all on V100-SXM2; the whole 7 by 8 by
6 grid took 32.8 GPU-hours. Candidates cost about the same within a target, so the target's size
sets the cost. With 20 epochs of similar length, one epoch is roughly a twentieth of a full
fine-tune, an approximation until per-epoch times are recorded._
### 12.23 Per-epoch trajectories and compute for every candidate (analysis/trajectory_table.py, commit 9302502, job 11634489)

Task: Prof. Hazra (Nov 2026) asked to keep, for every check, each candidate's per-epoch ranking
trajectory and compute cost. One table holds, per candidate per epoch, the validation score, the
rank among the candidates of its ranking and the epoch and cumulative seconds: StudentBERT (7
targets x 8 candidates x 6 seeds, epochs 1 to 20; cost the measured run time spread evenly over its
epochs), the NLP short fine-tunes (three seed sets, epochs 1 to 3; cost measured per epoch) and
Quick-Tune (Pineda Arango et al., ICLR 2024; epochs 1 to 50; cost the recorded training and
evaluation time per epoch). The design was committed before the table was built.

Quick-Tune rule A (Harry's choice, approved by Prof. Hazra): every Quick-Tune run uses its own
random hyperparameters, and no configuration is shared across models on any task
(analysis/qt_inspect.py), so each model on each task is represented by its first complete 50-epoch
run in file order, a rule that uses no result. Limitation: the models are therefore not compared
under identical hyperparameters, and a model can rank low because its run drew poor settings rather
than because it transfers worse. This limitation is stated wherever Quick-Tune results are used.

Files (md5): trajectory_design.md 9da80165f872ca8e572a0782afe474eb, trajectory_table.py
5040a7fe5ea64f355ac875ed391cd88e, qt_inspect.py c811fac46ece2136aace4cff051c6ea8,
trajectories_report.md 5b0d4c16558db76ddc6f32d0e35f2b52, trajectories.tsv
e93329cbc69ae8a3af843c544d43793b, early_ft_epochs.tsv 602d8f8e997384835453edcc45e8e6da,
executions.tsv 92a3e5250b50727f911fe6f09d4b225b, micro.zip ed189adccce30d8b7f4a6e52b8f0caae,
mini.zip 0560bb028c2ea3c03cfb11165e9a6d87, extended.zip 7619c2a3c6d5e13b410037037bfe577a.

Report as written by analysis/trajectory_table.py:


Definitions in docs/trajectory_design.md. Rows per benchmark: nlp_early 1890, quicktune_extended 24250, quicktune_micro 33700, quicktune_mini 31900, studentbert 6720.

- studentbert: 336 runs from early_ft_epochs.tsv (md5 602d8f8e997384835453edcc45e8e6da), cost from executions.tsv (md5 92a3e5250b50727f911fe6f09d4b225b)
- nlp_early: 210 runs from /projects/algl/dai.hany/task4/early_ft
- nlp_early: 210 runs from /projects/algl/dai.hany/task4/early_ft_fresh
- nlp_early: 210 runs from /projects/algl/dai.hany/task4/early_ft_p3
- quicktune_micro: rule A chose 674 runs on 30 tasks (models per task min 20, max 24; all 24 models on 4 tasks); runs shorter than 50 epochs not used: 2563; micro.zip md5 ed189adccce30d8b7f4a6e52b8f0caae
- quicktune_mini: rule A chose 638 runs on 30 tasks (models per task min 12, max 24; all 24 models on 11 tasks); runs shorter than 50 epochs not used: 2035; mini.zip md5 0560bb028c2ea3c03cfb11165e9a6d87
- quicktune_extended: rule A chose 485 runs on 26 tasks (models per task min 6, max 23; all 24 models on 0 tasks); runs shorter than 50 epochs not used: 2146; extended.zip md5 7619c2a3c6d5e13b410037037bfe577a

Files: trajectories.tsv e93329cbc69ae8a3af843c544d43793b

_Read: rule A keeps 20 to 24 models on every micro task, 12 to 24 on mini and 6 to 23 on extended,
where many runs end before 50 epochs; all 24 models have a complete run on 4 micro and 11 mini tasks
and on no extended task. Candidate sets therefore differ by task, and every Quick-Tune regret is
judged within its task's own set._
### 12.24 Trajectory and compute analysis: StudentBERT and Quick-Tune (analysis/trajectory_analysis.py, commit 1790a07, job 11762159)

Task: Prof. Hazra (Nov 2026) asked for the pre-specified trajectory and compute analysis on
StudentBERT and Quick-Tune. Definitions: docs/trajectory_design.md and
docs/trajectory_amendment1.md, committed with the script before the run; the script reproduced the
warning-rule and early-leader results of 12.17, 12.18 and 12.20 at epochs 1 to 3 before reporting.
The analysis is descriptive: the StudentBERT outcomes were seen before, and the script was test-run
on the StudentBERT scores with stand-in costs while it was written. Quick-Tune uses rule A (12.23),
so its models are not compared under identical hyperparameters.

Files (md5): trajectory_design.md 9da80165f872ca8e572a0782afe474eb, trajectory_amendment1.md
9fb6a874c0d025e0678735381a26f5ce, trajectory_analysis.py 4e524cb49c5da4fead0aea6ffa0417ac,
trajectory_analysis_report.md 0e04cb3dccee6bf136ac3ee8a376c763, trajectory_analysis.tsv
b6fb4d2fb7d63ce1b2aa8ee7f57e5a85, trajectories.tsv e93329cbc69ae8a3af843c544d43793b,
reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7.

Report as written by analysis/trajectory_analysis.py (headings lowered two levels):


Pre-specified in docs/trajectory_design.md and docs/trajectory_amendment1.md; descriptive (StudentBERT results were seen before). Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7. Compute: StudentBERT per-epoch costs are measured run times spread evenly over epochs; Quick-Tune costs are the recorded per-epoch times. Quick-Tune models are not compared under identical hyperparameters (rule A).

#### StudentBERT (21 recommendations, retrospective)

| budget (epochs) | compute per decision (GPU-h) | early leader regret | followed by the rule | regret of followed | overtaken among followed |
|---|---|---|---|---|---|
| 0 (H-score alone) | 0 | 0.0012 | 21/21 | 0.0012 | 7 |
| 1 | 0.039 | 0.0031 | 17/21 | 0.0009 | 6 |
| 2 | 0.078 | 0.0010 | 12/21 | 0.0003 | 1 |
| 3 | 0.118 | 0.0006 | 12/21 | 0.0009 | 1 |
| 5 | 0.196 | 0.0006 | 10/21 | 0.0010 | 1 |
| 10 | 0.392 | 0.0021 | 5/21 | 0.0007 | 2 |
| 20 | 0.784 | 0.0017 | 10/21 | 0.0009 | 4 |

- overtaken (7): the decision settles at epochs [7, 14, 20]; never within 20 epochs: 4. Compute at settling, as a share of fine-tuning all 8 candidates for 20 epochs: median 0.70, range 0.35 to 1.00.
- not overtaken (14): the decision settles at epochs [3, 7, 10, 11, 12, 14]; never within 20 epochs: 8. Compute at settling, as a share of fine-tuning all 8 candidates for 20 epochs: median 0.52, range 0.15 to 0.70.

Settling per recommendation (target, seed, overtaken, epoch): algebra2005 1 no 3; algebra2005 2 no 7; algebra2005 42 yes 7; algebra2006 1 yes never; algebra2006 2 yes never; algebra2006 42 yes never; assist2009 1 no never; assist2009 2 no never; assist2009 42 no never; assist2017 1 yes never; assist2017 2 yes 20; assist2017 42 yes 14; bridge2006 1 no 14; bridge2006 2 no never; bridge2006 42 no never; ednet 1 no 10; ednet 2 no 11; ednet 42 no 12; junyi 1 no never; junyi 2 no never; junyi 42 no never.

#### Quick-Tune micro (30 tasks, 20 to 24 models per task; rule A)

| budget (epochs) | compute per decision (GPU-h) | early leader regret (points) | early leader tied with the best |
|---|---|---|---|
| 1 | 0.13 | 20.69 | 4/30 |
| 2 | 0.26 | 17.11 | 10/30 |
| 3 | 0.38 | 9.74 | 11/30 |
| 5 | 0.64 | 5.58 | 17/30 |
| 10 | 1.28 | 4.22 | 18/30 |
| 20 | 2.57 | 1.57 | 21/30 |
| 30 | 3.90 | 0.46 | 22/30 |
| 40 | 5.26 | 0.02 | 29/30 |
| 50 | 6.62 | 0.00 | 30/30 |

- Winner detection: settles by epoch 1 on 1, by 3 on 4, by 5 on 5, by 10 on 10 and by 20 on 13 of 30 tasks; median settling epoch 26; compute at settling as a share of running all candidates for 50 epochs: median 0.49.

#### Quick-Tune mini (30 tasks, 12 to 24 models per task; rule A)

| budget (epochs) | compute per decision (GPU-h) | early leader regret (points) | early leader tied with the best |
|---|---|---|---|
| 1 | 0.39 | 18.06 | 5/30 |
| 2 | 0.78 | 14.80 | 8/30 |
| 3 | 1.18 | 8.25 | 13/30 |
| 5 | 1.96 | 6.96 | 14/30 |
| 10 | 3.93 | 1.69 | 19/30 |
| 20 | 7.86 | 1.31 | 24/30 |
| 30 | 11.92 | 0.25 | 27/30 |
| 40 | 16.13 | 0.07 | 29/30 |
| 50 | 20.33 | 0.00 | 30/30 |

- Winner detection: settles by epoch 1 on 2, by 3 on 6, by 5 on 8, by 10 on 15 and by 20 on 18 of 30 tasks; median settling epoch 12; compute at settling as a share of running all candidates for 50 epochs: median 0.25.

#### Quick-Tune extended (26 tasks, 6 to 23 models per task; rule A)

| budget (epochs) | compute per decision (GPU-h) | early leader regret (points) | early leader tied with the best |
|---|---|---|---|
| 1 | 1.57 | 9.56 | 7/26 |
| 2 | 3.14 | 13.61 | 11/26 |
| 3 | 4.71 | 13.89 | 11/26 |
| 5 | 7.85 | 5.53 | 11/26 |
| 10 | 15.69 | 1.59 | 18/26 |
| 20 | 31.38 | 0.56 | 20/26 |
| 30 | 47.06 | 0.27 | 22/26 |
| 40 | 62.73 | 0.20 | 24/26 |
| 50 | 78.39 | 0.00 | 26/26 |

- Winner detection: settles by epoch 1 on 4, by 3 on 9, by 5 on 9, by 10 on 14 and by 20 on 19 of 26 tasks; median settling epoch 10; compute at settling as a share of running all candidates for 50 epochs: median 0.20.

Files: trajectory_analysis.tsv b6fb4d2fb7d63ce1b2aa8ee7f57e5a85

_Read: on StudentBERT (retrospective; costs are run times spread evenly over epochs), fine-tuning
all 8 candidates at one seed costs 0.039 GPU-hours per epoch and 0.78 for all 20. After 2 or 3
epochs, 10 to 15% of that, the warning rule follows 12 of 21 recommendations with mean regret 0.0003
and 0.0009 AUC, and after 3 to 5 epochs the early leader halves H-score's regret (0.0006 against
0.0012). A longer budget does not help: the early leader's regret rises to 0.0021 after 10 epochs
and 0.0017 after 20, worse than H-score alone, which suggests that one seed's validation ranking
late in training is a noisy guide to the six-seed test gold. The strict detection rule accordingly
settles on only 3 of the 7 overtaken recommendations within 20 epochs; on Algebra 2006 and one
ASSISTments 2017 seed the own encoder regains the validation lead late. On Quick-Tune, early leaders
are poor: their mean regret is 21, 18 and 10 points after one epoch on micro, mini and extended, 5.5
to 7.0 after five, and 0.6 to 1.6 after twenty. The eventual winner is the stable early leader by
epoch 10 on 10 of 30 micro, 15 of 30 mini and 14 of 26 extended tasks, at a median of 49%, 25% and
20% of the compute of running every candidate for 50 epochs. The epoch-50 score defines the final
ranking, so regret there is zero by construction. H-score's choice does not yet exist on Quick-Tune,
so these numbers describe how fast the eventual winner emerges, not when an H-score reversal becomes
detectable._
### 12.25 H-score on Quick-Tune micro (analysis/qt_reversal.py, commit c930810, job 11808894; post-hoc diagnostic analysis/qt_diagnostics.py, commit e748869, job 11809464)

Task: Prof. Hazra (Nov 2026) asked whether H-score can be computed on the Quick-Tune tasks and
whether their curves can show when a reversal becomes detectable. Design: docs/qt_hscore_design.md
and docs/trajectory_amendment2.md, both committed before any feature or score existed. The 30
Meta-Album micro tasks (40 images per class, 20 classes, 19 on DOG and PNU) were fetched from
OpenML; frozen features of the 24 models were extracted on an H200 with each model's own
preprocessing; H-score, shrunk H-score and LogME (the NLP estimator code) scored each task's rule A
candidates on stratified halves at seeds 42, 1 and 2. The recommendation, fixed in advance, is the
shrunk H-score's choice; plain H-score and LogME are secondary rows. Limitations: rule A (12.23;
models are not compared under identical hyperparameters) and the image split (the estimators may see
images on which Quick-Tune's curves were validated).

Files (md5): qt_hscore_design.md 9131a8e9221faf387cb4ff3c9d87fcf1, trajectory_amendment2.md
8859f77870d589845fc5d373a6cae773, qt_fetch_metaalbum.py 0850a7b55419bc5acd752956d136287f,
qt_extract_features.py 49f0d1fcdba7442465f3a306fb2b3f2b, qt_score.py
3ace18aa5aee44106002d00f7a78defb, qt_reversal.py 1877ad66cf8d54f28fddf358aa9c2791, qt_diagnostics.py
8bb9857c7a93b2825c300085d902a585, trajectories.tsv e93329cbc69ae8a3af843c544d43793b,
qt_reversal_report.md 5b6c386718ae4818c81be9eb4410bf48, qt_reversal.tsv
9fc1b8f63f4978e6b9728edc2d02a1cf, qt_diagnostics_11809464.log 2507c1726127b85679ed7d9729214224,
metaalbum_micro_report.json 1700e621ccce6d64692db92068378006, extract_log.jsonl
50ea8a9ba8fd20713c25211fd30c6f8e, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea.

Pre-specified result, as written by analysis/qt_reversal.py (headings lowered two levels):


Pre-specified in docs/qt_hscore_design.md and docs/trajectory_amendment2.md. Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e. Limitations: rule A (models not compared under identical hyperparameters) and the image split (the estimators may see images on which Quick-Tune's curves were validated).

#### Estimators against the epoch-50 ranking (30 tasks x 3 seeds)

| estimator | candidates scored | rankings | mean Spearman | top-1 tied with the best | mean regret (points) |
|---|---|---|---|---|---|
| hscore_shrunk | 2022/2022 | 90 | +0.11 | 5/90 | 56.54 |
| hscore | 2022/2022 | 90 | +0.17 | 4/90 | 34.46 |
| logme | 1146/2022 | 90 | +0.05 | 0/90 | 60.09 |

Undefined scores (features interpolate the labels exactly), by estimator: logme 876. Where an estimator is undefined for some candidates, its ranking covers the rest.

#### Warning rule on shrunk H-score's choice (90 recommendations, 85 overtaken)

| budget (epochs) | compute per decision (GPU-h) | caught | false alarms | followed | regret of followed (points) |
|---|---|---|---|---|---|
| 0 (H-score alone) | 0 | 0/85 | 0/5 | 90/90 | 56.54 |
| 1 | 0.13 | 82/85 | 5/5 | 3/90 | 25.62 |
| 2 | 0.26 | 82/85 | 5/5 | 3/90 | 25.62 |
| 3 | 0.38 | 82/85 | 5/5 | 3/90 | 25.62 |
| 5 | 0.64 | 82/85 | 1/5 | 7/90 | 1.34 |
| 10 | 1.28 | 81/85 | 1/5 | 8/90 | 1.83 |
| 20 | 2.57 | 85/85 | 1/5 | 4/90 | 0.00 |
| 30 | 3.90 | 82/85 | 1/5 | 7/90 | 1.34 |
| 40 | 5.26 | 85/85 | 0/5 | 5/90 | 0.00 |
| 50 | 6.62 | 85/85 | 0/5 | 5/90 | 0.00 |

- overtaken (85): the decision settles by epoch 1 on 75, by 3 on 75, by 10 on 78, by 50 on 85; median settling epoch 1; compute at settling as a share of 50 epochs for all candidates: median 0.02.

- not overtaken (5): the decision settles by epoch 1 on 0, by 3 on 0, by 10 on 4, by 50 on 5; median settling epoch 5; compute at settling as a share of 50 epochs for all candidates: median 0.10.

Frozen-feature extraction for a task's candidates (all 800 or 760 images): mean 2.9 GPU-minutes on NVIDIA H200; the fine-tuning compute above is Quick-Tune's recorded time on its own, unrecorded hardware, so the two are reported side by side and not added.

Files: qt_reversal.tsv 9fc1b8f63f4978e6b9728edc2d02a1cf

Post-hoc diagnostic, added after the result above to explain it; it changes no rule and no result (output of analysis/qt_diagnostics.py, job 11809464):

```
Rule A runs: 674; ending near chance (top-1 <= 10 at epoch 50): 257
Near-chance share and mean final top-1 by model (dimension):
  xcit_nano_12_p8_384_dist (128): 23/30 near chance, mean final 16.3
  edgenext_xx_small (168): 9/30 near chance, mean final 32.9
  edgenext_x_small (192): 13/30 near chance, mean final 33.5
  xcit_tiny_12_p8_384_dist (192): 16/30 near chance, mean final 22.2
  xcit_tiny_24_p8_384_dist (192): 13/30 near chance, mean final 29.9
  dla46x_c (256): 9/30 near chance, mean final 25.7
  edgenext_small (304): 11/30 near chance, mean final 35.1
  mobilevit_xxs (320): 13/30 near chance, mean final 22.6
  deit3_small_patch16_384_in21ft1k (384): 16/30 near chance, mean final 27.5
  mobilevit_xs (384): 11/30 near chance, mean final 21.6
  mobilevitv2_075 (384): 13/30 near chance, mean final 24.3
  volo_d1_384 (384): 3/30 near chance, mean final 46.9
  xcit_small_12_p8_384_dist (384): 13/30 near chance, mean final 33.1
  volo_d3_448 (512): 8/30 near chance, mean final 47.5
  beit_base_patch16_384 (768): 18/30 near chance, mean final 21.7
  convnext_small_384_in22ft1k (768): 4/30 near chance, mean final 55.8
  volo_d4_448 (768): 4/26 near chance, mean final 51.1
  volo_d5_448 (768): 1/23 near chance, mean final 56.3
  volo_d5_512 (768): 1/5 near chance, mean final 43.1
  beit_large_patch16_512 (1024): 16/20 near chance, mean final 7.8
  swinv2_base_window12to24_192to384_22kft1k (1024): 7/30 near chance, mean final 52.7
  tf_efficientnet_b4_ns (1792): 15/30 near chance, mean final 36.0
  tf_efficientnet_b6_ns (2304): 14/30 near chance, mean final 25.4
  tf_efficientnet_b7_ns (2560): 6/30 near chance, mean final 39.2
Mean Spearman of final top-1 with feature dimension, per task: +0.12
Mean regret of a random candidate: 50.88 points
hscore_shrunk: picks [('tf_efficientnet_b6_ns', 27), ('beit_large_patch16_512', 25), ('tf_efficientnet_b7_ns', 16), ('swinv2_base_window12to24_192to384_22kft1k', 14), ('beit_base_patch16_384', 6), ('tf_efficientnet_b4_ns', 2)]; mean final of picks 27.7; picks near chance 39/90; mean Spearman of score with dimension +0.93
hscore: picks [('volo_d3_448', 47), ('volo_d4_448', 15), ('volo_d5_448', 10), ('volo_d5_512', 5), ('convnext_small_384_in22ft1k', 3), ('volo_d1_384', 2)]; mean final of picks 49.7; picks near chance 15/90; mean Spearman of score with dimension +0.88
logme: picks [('deit3_small_patch16_384_in21ft1k', 49), ('edgenext_small', 20), ('xcit_small_12_p8_384_dist', 13), ('xcit_tiny_24_p8_384_dist', 5), ('volo_d1_384', 3)]; mean final of picks 24.1; picks near chance 51/90; mean Spearman of score with dimension +0.44
Mean best final top-1 per task: 84.2
```

_Read: under the pre-specified rule, shrunk H-score's choice is overtaken on 85 of 90
recommendations, with a mean regret of 56.5 points, more than the 50.9 of a random candidate. The
post-hoc diagnostic shows two causes. First, 257 of the 674 rule A runs (38%) end near chance (top-1
at most 10 points at epoch 50), among them 16 of the 20 BEiT-large runs: under rule A a model's
final accuracy mostly reflects whether its one sampled configuration worked, and it barely relates
to feature dimension (mean Spearman +0.12). Second, with 400 images (380 on DOG and PNU) H-score
largely tracks feature dimension (mean Spearman of score with dimension +0.93 for shrunk and +0.88
for plain H-score): shrunk H-score picks EfficientNet-B6, BEiT-large, EfficientNet-B7 or SwinV2 on
82 of 90 recommendations. Plain H-score picks a VOLO model on at least 79 of 90 and does better
(mean regret 34.5); the pre-specified primary is not changed after the fact. LogME is undefined for
876 of the 2,022 candidate scores, where the feature dimension is at least the number of images.
Quick-Tune under rule A therefore cannot test whether an estimator's choice is overtaken after
fine-tuning, and the warning and detection rows above are not interpreted. Another representation of
each model, such as its best final accuracy over all its complete runs, would need its own
pre-specified analysis._
### 12.26 Quick-Tune micro: model-level outcome and dimension control (analysis/qt_model_level.py, commit ef899da, job 11851877)

Task: Prof. Hazra's reply to 12.25 (Nov 2026) asked for a model-level outcome that aggregates each
model's complete runs, with best-run accuracy only as a sensitivity analysis, since the best single
run rewards lucky hyperparameters and drifts toward selecting a model together with its tuning; and
for a check of the conclusions after controlling for representation dimensionality.
docs/trajectory_amendment3.md fixed both before the run. Outcome: each model's median (primary),
mean or best final top-1 over all its complete 50-epoch runs on a task, for models with at least 3
such runs. Scores: the 12.25 scores (raw), and the same estimators on each model's features
projected on their top 128 principal components, computed from the scored images without labels
(pca128). The recommendation is again the shrunk H-score's choice. This is a follow-up to 12.25, not
a replacement; rule A is not used here, and the outcome instead averages over Quick-Tune's sampled
hyperparameters. Remaining limitation: the estimators may see images on which Quick-Tune's curves
were validated.

Files (md5): trajectory_amendment3.md 68997af8cd801ebca198776b2626c181, qt_model_level.py
498ccccb5d9ed6de7a71417d1a1c40b2, qt_score.py 3ace18aa5aee44106002d00f7a78defb, qt_reversal.py
1877ad66cf8d54f28fddf358aa9c2791, qt_model_level_report.md dfdeb25cd579b43651df73b1e7239f0f,
qt_model_level.tsv a83777a3aebb5a13c9a2659f5acf6223, qt_scores.jsonl
b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e, micro.zip
ed189adccce30d8b7f4a6e52b8f0caae.

Report as written by analysis/qt_model_level.py (headings lowered two levels):


Pre-specified in docs/trajectory_amendment3.md. Inputs: qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e. Model-task pairs with complete runs: 674; included (at least 3 complete runs): 614 on 30 tasks; excluded: 60. Complete runs per included pair: median 10, range 3 to 23.

#### Outcome: median final top-1 over complete runs (primary)

Random model: mean regret 43.76 points. Outcome against log-dimension: mean Spearman +0.22.

| features | estimator | rankings | Spearman with outcome | partial, controlling log-dimension | score with log-dimension | top-1 tied with the best | mean regret (points) |
|---|---|---|---|---|---|---|---|
| raw | hscore_shrunk | 90 | +0.21 | +0.04 | +0.93 | 6/90 | 40.56 |
| raw | hscore | 90 | +0.27 | +0.18 | +0.90 | 7/90 | 26.23 |
| raw | logme | 90 | +0.12 | +0.10 | +0.44 | 6/90 | 45.57 |
| pca128 | hscore_shrunk | 90 | +0.20 |  | +0.67 | 4/90 | 47.89 |
| pca128 | hscore | 90 | +0.22 |  | +0.70 | 9/90 | 40.91 |
| pca128 | logme | 90 | +0.20 |  | +0.66 | 7/90 | 36.21 |

#### Outcome: mean final top-1 over complete runs

Random model: mean regret 31.30 points. Outcome against log-dimension: mean Spearman +0.24.

| features | estimator | rankings | Spearman with outcome | partial, controlling log-dimension | score with log-dimension | top-1 tied with the best | mean regret (points) |
|---|---|---|---|---|---|---|---|
| raw | hscore_shrunk | 90 | +0.27 | +0.16 | +0.93 | 6/90 | 28.02 |
| raw | hscore | 90 | +0.32 | +0.24 | +0.90 | 7/90 | 18.88 |
| raw | logme | 90 | +0.19 | +0.21 | +0.44 | 3/90 | 31.11 |
| pca128 | hscore_shrunk | 90 | +0.29 |  | +0.67 | 4/90 | 31.74 |
| pca128 | hscore | 90 | +0.29 |  | +0.70 | 14/90 | 26.95 |
| pca128 | logme | 90 | +0.28 |  | +0.66 | 13/90 | 24.21 |

#### Outcome: best final top-1 over complete runs

Random model: mean regret 20.30 points. Outcome against log-dimension: mean Spearman +0.24.

| features | estimator | rankings | Spearman with outcome | partial, controlling log-dimension | score with log-dimension | top-1 tied with the best | mean regret (points) |
|---|---|---|---|---|---|---|---|
| raw | hscore_shrunk | 90 | +0.34 | +0.32 | +0.93 | 22/90 | 14.42 |
| raw | hscore | 90 | +0.31 | +0.24 | +0.90 | 13/90 | 13.52 |
| raw | logme | 90 | +0.28 | +0.36 | +0.44 | 9/90 | 11.94 |
| pca128 | hscore_shrunk | 90 | +0.41 |  | +0.67 | 32/90 | 11.00 |
| pca128 | hscore | 90 | +0.40 |  | +0.70 | 26/90 | 11.67 |
| pca128 | logme | 90 | +0.38 |  | +0.66 | 28/90 | 9.97 |

Files: qt_model_level.tsv a83777a3aebb5a13c9a2659f5acf6223

_Read: against a model's typical fine-tuned accuracy (the median over 614 model-task pairs with 3 to
23 complete runs), every estimator agrees only weakly, with mean Spearman +0.12 to +0.27.
Controlling for log feature dimension leaves almost nothing of the shrunk H-score's correlation
(partial +0.04), and its choice does about as well as a random model (mean regret 40.56 against
43.76 points): its apparent signal was mostly feature size. Plain H-score keeps a modest signal
(partial +0.18) and a clearly lower regret (26.23). Projecting every model on 128 principal
components does not remove the link to size, since the scores still correlate +0.66 to +0.70 with
the original dimension, and the outcome itself rises slightly with dimension (+0.22); size and
transferability cannot be fully separated here, and the partial correlation is the cleaner control.
With best-run accuracy, the sensitivity outcome, all correlations are higher (+0.28 to +0.41) and
regrets lower, as expected when lucky settings are rewarded. The conclusion of 12.25 therefore holds
with a model-level outcome and with dimension controlled: on Quick-Tune micro, H-score predicts a
model's typical fine-tuned accuracy only weakly, and its shrunk form hardly at all once feature size
is accounted for._
### 12.27 Regret against compute: static, early leader, override, abstention, halving (analysis/regret_compute.py, commit 935ce90, job 11919022)

Task: Prof. Hazra (Nov 2026) asked, as the key experiment for the methods question, for a
regret-versus-compute comparison of H-score (static selection), the early leader, our warning and
override rule, and successive halving, under the same pre-specified criteria, with each method's
place on the frontier. docs/regret_compute_design.md was committed before the script existed.
H-score's, the early leader's and the rule's results were known before (12.13 to 12.26); successive
halving, the common compute accounting and the frontier are new, and the script was test-run on the
StudentBERT scores with stand-in costs while it was written. Decisions: 21 on StudentBERT (8
candidates, six-seed test gold), 90 on NLP (7 encoders, published fine-tuned gold; every method
stops at epoch 3, where the curves end) and 90 on Quick-Tune micro (models with at least 3 complete
runs, median curves and the model-level median outcome of 12.26). Compute is GPU-hours per decision:
StudentBERT's per-epoch costs are measured run times spread evenly over epochs and its scoring jobs'
GPU is not recorded; NLP is V100-SXM2 time; Quick-Tune's fine-tuning time is its own on unrecorded
hardware, so the static points' H200 scoring time is shown but counted as zero for the frontier. The
frontier is the set of points that no other point beats on both mean compute and mean regret, among
the methods that choose on every decision; abstention is reported beside it.

Files (md5): regret_compute_design.md 4dc6393deea651bf59aa8144e1ce1608, regret_compute.py
fd4288700ffd9af74fe92911371935ae, regret_compute_figure.py 1ef0df36f93e72b3a2c9f09627f4bb20,
regret_compute_report.md fe8155d94f0d79572f9df5af382f7908, regret_compute.tsv
d77242c6243450571be358a5661c5ca6, trajectories.tsv e93329cbc69ae8a3af843c544d43793b,
reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, nlp_head_pairs.tsv
d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1,
p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, qt_scores.jsonl
b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e. The frontier
figure, benchmark_final/regret_compute_frontier.pdf, is drawn from regret_compute.tsv by
analysis/regret_compute_figure.py.

Report as written by analysis/regret_compute.py (headings lowered two levels):


Pre-specified in docs/regret_compute_design.md (H-score, early leader and rule results were known before; successive halving, the common compute accounting and the frontier are new; the script was test-run on the StudentBERT scores with stand-in costs while it was written, and no definition changed after that). StudentBERT reproduces RESULTS.md 12.17, 12.18 and 12.24. Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e.

#### studentbert (test AUC)

21 decisions, 8 candidates; compute is cluster GPU time (fine-tunes on V100-SXM2; the scoring jobs' GPU is not in their records).

| method | setting | compute per decision (GPU-h) | chosen | mean regret [95% cluster CI] | zero regret | on the frontier |
|---|---|---|---|---|---|---|
| static H-score |  | 0.008 | 21/21 | 0.0012 [0.0002, 0.0023] | 11 | yes |
| early leader | epoch 1 | 0.039 | 21/21 | 0.0031 [0.0007, 0.0070] | 8 |  |
| override rule | epoch 1 | 0.047 | 21/21 | 0.0031 [0.0007, 0.0070] | 8 |  |
| warning, abstain | epoch 1 | 0.047 | 17/21 | 0.0009 [0.0001, 0.0018] | 8 |  |
| early leader | epoch 2 | 0.078 | 21/21 | 0.0010 [0.0002, 0.0025] | 13 |  |
| override rule | epoch 2 | 0.086 | 21/21 | 0.0011 [0.0002, 0.0025] | 13 |  |
| warning, abstain | epoch 2 | 0.086 | 12/21 | 0.0003 [0.0000, 0.0008] | 8 |  |
| early leader | epoch 3 | 0.118 | 21/21 | 0.0006 [0.0000, 0.0016] | 18 | yes |
| override rule | epoch 3 | 0.125 | 21/21 | 0.0006 [0.0001, 0.0016] | 17 |  |
| warning, abstain | epoch 3 | 0.125 | 12/21 | 0.0009 [0.0000, 0.0024] | 10 |  |
| early leader | epoch 5 | 0.196 | 21/21 | 0.0006 [0.0000, 0.0016] | 18 | yes |
| override rule | epoch 5 | 0.204 | 21/21 | 0.0005 [0.0000, 0.0015] | 19 | yes |
| warning, abstain | epoch 5 | 0.204 | 10/21 | 0.0010 [0.0000, 0.0026] | 9 |  |
| early leader | epoch 10 | 0.392 | 21/21 | 0.0021 [0.0004, 0.0041] | 11 |  |
| override rule | epoch 10 | 0.400 | 21/21 | 0.0017 [0.0003, 0.0034] | 13 |  |
| warning, abstain | epoch 10 | 0.400 | 5/21 | 0.0007 [0.0000, 0.0017] | 3 |  |
| early leader | epoch 20 | 0.784 | 21/21 | 0.0017 [0.0005, 0.0034] | 8 |  |
| override rule | epoch 20 | 0.792 | 21/21 | 0.0017 [0.0004, 0.0034] | 7 |  |
| warning, abstain | epoch 20 | 0.792 | 10/21 | 0.0009 [0.0000, 0.0019] | 5 |  |
| successive halving | start 1 | 0.078 | 21/21 | 0.0007 [0.0002, 0.0013] | 13 | yes |
| successive halving | start 2 | 0.157 | 21/21 | 0.0007 [0.0001, 0.0015] | 15 |  |
| successive halving | start 5 | 0.394 | 21/21 | 0.0013 [0.0004, 0.0024] | 9 |  |
| successive halving (factor 3) | start 1 | 0.068 | 21/21 | 0.0008 [0.0000, 0.0018] | 15 | yes |
| successive halving (factor 3) | start 2 | 0.138 | 21/21 | 0.0014 [0.0002, 0.0034] | 11 |  |
| successive halving (factor 3) | start 5 | 0.344 | 21/21 | 0.0009 [0.0004, 0.0014] | 11 |  |
| full fine-tuning | best validation | 0.784 | 21/21 | 0.0003 [0.0000, 0.0006] | 15 | yes |

#### nlp (points)

90 decisions, 7 encoders; curves stop at epoch 3, so every method stops there; compute is V100-SXM2 time.

| method | setting | compute per decision (GPU-h) | chosen | mean regret [95% cluster CI] | zero regret | on the frontier |
|---|---|---|---|---|---|---|
| static H-score |  | 0.029 | 90/90 | 2.59 [1.00, 3.93] | 32 | yes |
| early leader | epoch 1 | 0.085 | 90/90 | 1.64 [0.46, 3.33] | 40 | yes |
| override rule | epoch 1 | 0.115 | 90/90 | 2.16 [0.60, 4.05] | 34 |  |
| warning, abstain | epoch 1 | 0.115 | 25/90 | 0.70 [0.00, 2.08] | 17 |  |
| early leader | epoch 2 | 0.169 | 90/90 | 1.50 [0.43, 3.28] | 38 |  |
| override rule | epoch 2 | 0.199 | 90/90 | 2.06 [0.47, 3.95] | 35 |  |
| warning, abstain | epoch 2 | 0.199 | 20/90 | 0.90 [0.00, 3.45] | 16 |  |
| early leader | epoch 3 | 0.253 | 90/90 | 0.97 [0.27, 2.03] | 48 | yes |
| override rule | epoch 3 | 0.283 | 90/90 | 1.61 [0.39, 3.09] | 45 |  |
| warning, abstain | epoch 3 | 0.283 | 24/90 | 0.50 [0.00, 1.56] | 17 |  |
| successive halving | rungs 1,2,3 | 0.158 | 90/90 | 1.26 [0.43, 2.69] | 41 | yes |
| successive halving (factor 3) | rungs 1,2,3 | 0.121 | 90/90 | 1.62 [0.42, 3.64] | 36 | yes |

#### quicktune (top-1 points)

90 decisions, models with at least 3 complete runs, median curves; fine-tuning compute is Quick-Tune's recorded time on its own hardware; the static methods' compute is H200 scoring time, shown in its column but treated as zero for the frontier, since it is not on the same axis.

| method | setting | compute per decision (GPU-h) | chosen | mean regret [95% cluster CI] | zero regret | on the frontier |
|---|---|---|---|---|---|---|
| static H-score |  | 0.040 | 90/90 | 40.56 [30.41, 51.01] | 6 |  |
| static plain H-score |  | 0.039 | 90/90 | 26.23 [19.82, 33.08] | 6 | yes |
| early leader | epoch 1 | 0.094 | 90/90 | 33.58 [24.30, 43.13] | 12 |  |
| override rule | epoch 1 | 0.094 | 90/90 | 32.44 [23.62, 41.64] | 12 |  |
| warning, abstain | epoch 1 | 0.094 | 3/90 | 16.56 [16.56, 16.56] | 0 |  |
| early leader | epoch 2 | 0.189 | 90/90 | 15.18 [9.28, 21.94] | 21 | yes |
| override rule | epoch 2 | 0.189 | 90/90 | 15.18 [9.28, 21.94] | 21 | yes |
| warning, abstain | epoch 2 | 0.189 | 0/90 | nan [nan, nan] | 0 |  |
| early leader | epoch 3 | 0.283 | 90/90 | 13.20 [7.82, 19.70] | 27 | yes |
| override rule | epoch 3 | 0.283 | 90/90 | 13.20 [7.82, 19.70] | 27 | yes |
| warning, abstain | epoch 3 | 0.283 | 0/90 | nan [nan, nan] | 0 |  |
| early leader | epoch 5 | 0.474 | 90/90 | 9.79 [5.01, 15.74] | 36 |  |
| override rule | epoch 5 | 0.474 | 90/90 | 9.79 [5.01, 15.74] | 36 |  |
| warning, abstain | epoch 5 | 0.474 | 3/90 | 0.00 [0.00, 0.00] | 3 |  |
| early leader | epoch 10 | 0.953 | 90/90 | 1.06 [0.33, 1.97] | 72 | yes |
| override rule | epoch 10 | 0.953 | 90/90 | 1.06 [0.33, 1.97] | 72 | yes |
| warning, abstain | epoch 10 | 0.953 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
| early leader | epoch 20 | 1.911 | 90/90 | 1.08 [0.24, 2.18] | 72 |  |
| override rule | epoch 20 | 1.911 | 90/90 | 1.08 [0.24, 2.18] | 72 |  |
| warning, abstain | epoch 20 | 1.911 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
| early leader | epoch 30 | 2.901 | 90/90 | 0.25 [0.00, 0.62] | 81 | yes |
| override rule | epoch 30 | 2.901 | 90/90 | 0.25 [0.00, 0.62] | 81 | yes |
| warning, abstain | epoch 30 | 2.901 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
| early leader | epoch 40 | 3.923 | 90/90 | 0.02 [0.00, 0.06] | 87 | yes |
| override rule | epoch 40 | 3.923 | 90/90 | 0.02 [0.00, 0.06] | 87 | yes |
| warning, abstain | epoch 40 | 3.923 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
| early leader | epoch 50 | 4.946 | 90/90 | 0.00 [0.00, 0.00] | 90 | yes |
| override rule | epoch 50 | 4.946 | 90/90 | 0.00 [0.00, 0.00] | 90 | yes |
| warning, abstain | epoch 50 | 4.946 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
| successive halving | start 1 | 0.417 | 90/90 | 9.30 [5.42, 13.56] | 36 | yes |
| successive halving | start 2 | 0.932 | 90/90 | 2.51 [0.72, 4.72] | 69 | yes |
| successive halving | start 3 | 1.459 | 90/90 | 2.67 [0.08, 7.31] | 78 |  |
| successive halving (factor 3) | start 1 | 0.287 | 90/90 | 11.65 [6.68, 17.76] | 27 | yes |
| successive halving (factor 3) | start 2 | 0.657 | 90/90 | 4.28 [2.13, 6.77] | 48 | yes |
| successive halving (factor 3) | start 3 | 0.987 | 90/90 | 3.43 [0.26, 8.53] | 72 |  |

Files: regret_compute.tsv d77242c6243450571be358a5661c5ca6

_Read: static selection is always the cheapest point and never good enough once a little fine-tuning
is allowed. A simple multi-fidelity method matches or beats the override rule on every benchmark. On
StudentBERT, successive halving started at one epoch reaches 0.0007 AUC at 0.078 GPU-hours per
decision, a tenth of fully fine-tuning every candidate (0.784 GPU-hours, 0.0003 when chosen by best
validation), against 0.0012 for H-score alone; the early leader reaches 0.0006 at 3 epochs, and the
override's best point, 0.0005 at 5 epochs, lies within the others' intervals. On NLP the override
rule is never on the frontier: it keeps H-score's choice when the margin is not cleared, and its
regret stays above the early leader's at every budget (1.61 against 0.97 points at 3 epochs); the
frontier is H-score, the early leader at 1 and 3 epochs and successive halving. On Quick-Tune the
override equals the early leader from 2 epochs on, because H-score's choice is always far behind,
and the early leader and successive halving share the frontier (1.06 points at 10 epochs, 2.51 for
halving at similar compute). What the rule adds is the warning: with abstention, the decisions it
follows have the lowest regret (0.0003 AUC on 12 of 21 at 2 epochs on StudentBERT, 0.50 points on 24
of 90 at 3 epochs on NLP), at partial coverage, and on Quick-Tune it follows almost none (0 to 6 of
90; regret prints as nan where none is followed). On StudentBERT every method gets worse beyond
about 5 epochs (the early leader 0.0021 at 10 epochs, halving 0.0013 when started at 5), the
non-monotonicity of 12.24. StudentBERT is retrospective, NLP is truncated at 3 epochs, and
Quick-Tune's outcome shares its curves with the methods' trajectories, so its regret at 50 epochs is
zero by construction._
### 12.28 Selective trust in the static recommendation: coverage, compute and transfer (analysis/selective_trust.py, commit b90163f, job 11951748)

Task: Prof. Hazra (Nov 2026), for Paper C: the promising part of the rule is the warning, or
selective-trust, signal. She asked when the static (H-score) recommendation can be trusted, when to
abstain or keep evaluating, how much compute that decision needs, and whether one common threshold
transfers across domains or each domain needs its own budget, with the early leader and successive
halving (12.27) as the multi-fidelity comparisons. docs/selective_trust_design.md (commit c8ca7dd)
and its amendments 1 (882de48: area, ties, pooling, budget rule, intervals, references) and 2
(992bd44: an equal-domain-weight sensitivity analysis of the transfer test) were committed before
analysis/selective_trust.py (b90163f), which was not run on real data before this job; its tests use
synthetic decisions. Evidence classes: the rule at t = 0 was known before (12.17, 12.20, 12.27) and
is reproduced exactly, decision by decision and in every 12.27 warning row (the run stops
otherwise); the threshold family, the normalized units, the area, the transfer test and its
sensitivity analysis, the budget question and the reference points are pre-specified. Decisions and
costs are those of 12.27, loaded by its code: 21 on StudentBERT, 90 on NLP (curves to epoch 3) and
90 on Quick-Tune micro. Compute per decision is frozen scoring plus k epochs of every candidate;
Quick-Tune's scoring stays off the fine-tuning axis, so its trust-all row shows 0.000 GPU-hours
where 12.27's static row shows 0.040, and the share of full compute divides by fine-tuning alone, so
StudentBERT's share at 20 epochs is 1.010.

Files (md5): selective_trust_design.md f63bfdc6bc0df97a97fb2fc97ef0eddd,
selective_trust_amendment_1.md de8a55b63b442dd2d1f28bb7bb2c1c9e, selective_trust_amendment_2.md
e8c9ae36be77cfb3fd887b1a6f0a82f2, selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0,
test_selective_trust.py 38cbc5781baa722f080d80fe7610d98a, regret_compute.py
fd4288700ffd9af74fe92911371935ae, selective_trust_report.md 6d8abb21cfb3fea5ea23b1c9bd3a7ee3,
selective_trust.tsv afde26b12e7cf0a30472b35febc94e65, trajectories.tsv
e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7,
tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl
d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924,
tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl
38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2,
tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv
d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1,
p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl
9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e,
task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl
b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e.
selective_trust.tsv holds the full grid (domain, budget and threshold: coverage, selective regret
raw and normalized, compute), 741 rows.

Report as written by analysis/selective_trust.py (headings lowered two levels):


Evidence classes: the rule at t = 0 (trust the static choice unless another candidate is strictly ahead) was known before (RESULTS.md 12.17, 12.20 and 12.27) and is reproduced here exactly, decision by decision and in every 12.27 "warning, abstain" row. The threshold family, the normalized units, the area, the leave-one-domain-out transfer and its equal-domain-weight sensitivity analysis, the budget question and the reference points are pre-specified in docs/selective_trust_design.md (commit c8ca7dd), amendment 1 (commit 882de48) and amendment 2, committed before this script. The script was not run on real data before this run (the inputs are on the cluster only); its tests use synthetic decisions. Static choice: H-score (shrunk H-score on Quick-Tune). Signal: the normalized lead L (the static choice's validation score minus the best other candidate's, over the spread of all candidates at epoch k; 0 when the spread is 0); trust when L >= t, t from -1.00 to 1.00 in steps of 0.05. Normalized regret: regret over the domain's mean regret of a random candidate. Targets: normalized selective regret at most 0.10, coverage at least 0.50. Intervals: 95% cluster bootstrap over targets or tasks, 10,000 resamples, random.Random(0).

Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e. Design files: selective_trust_design.md f63bfdc6bc0df97a97fb2fc97ef0eddd, selective_trust_amendment_1.md de8a55b63b442dd2d1f28bb7bb2c1c9e, selective_trust_amendment_2.md e8c9ae36be77cfb3fd887b1a6f0a82f2. regret_compute.py fd4288700ffd9af74fe92911371935ae.

#### studentbert (test AUC)

21 decisions. Mean regret of a random candidate (the normalizer): 0.007540 test AUC. Fine-tuning every candidate fully: 0.784 GPU-h per decision.

At t = 0 (the common fixed rule) at each budget, with the area under the normalized selective-regret curve over all thresholds and the multi-fidelity references of 12.27 at the nearest compute (method setting: mean regret at GPU-h).

| budget | compute per decision (GPU-h) | share of full compute | trusted, coverage [95% CI] | selective regret [95% CI] | normalized [95% CI] | area (from coverage) | early leader | successive halving | successive halving (factor 3) |
|---|---|---|---|---|---|---|---|---|---|
| 0 (trust all) | 0.008 | 0.010 | 21/21, 1.000 [1.000, 1.000] | 0.0012 [0.0002, 0.0023] | 0.164 [0.033, 0.301] | n/a | epoch 1: 0.0031 at 0.039 | start 1: 0.0007 at 0.078 | start 1: 0.0008 at 0.068 |
| epoch 1 | 0.047 | 0.060 | 17/21, 0.810 [0.619, 0.952] | 0.0009 [0.0001, 0.0018] | 0.122 [0.012, 0.244] | 0.080 (from 0.048) | epoch 1: 0.0031 at 0.039 | start 1: 0.0007 at 0.078 | start 1: 0.0008 at 0.068 |
| epoch 2 | 0.086 | 0.110 | 12/21, 0.571 [0.238, 0.857] | 0.0003 [0.0000, 0.0008] | 0.037 [0.000, 0.100] | 0.056 (from 0.048) | epoch 2: 0.0010 at 0.078 | start 1: 0.0007 at 0.078 | start 1: 0.0008 at 0.068 |
| epoch 3 | 0.125 | 0.160 | 12/21, 0.571 [0.238, 0.857] | 0.0009 [0.0000, 0.0024] | 0.120 [0.000, 0.322] | 0.098 (from 0.048) | epoch 3: 0.0006 at 0.118 | start 2: 0.0007 at 0.157 | start 2: 0.0014 at 0.138 |
| epoch 5 | 0.204 | 0.260 | 10/21, 0.476 [0.143, 0.857] | 0.0010 [0.0000, 0.0026] | 0.137 [0.000, 0.343] | 0.099 (from 0.048) | epoch 5: 0.0006 at 0.196 | start 2: 0.0007 at 0.157 | start 2: 0.0014 at 0.138 |
| epoch 10 | 0.400 | 0.510 | 5/21, 0.238 [0.048, 0.476] | 0.0007 [0.0000, 0.0017] | 0.092 [0.000, 0.229] | 0.181 (from 0.048) | epoch 10: 0.0021 at 0.392 | start 5: 0.0013 at 0.394 | start 5: 0.0009 at 0.344 |
| epoch 20 | 0.792 | 1.010 | 10/21, 0.476 [0.190, 0.762] | 0.0009 [0.0000, 0.0019] | 0.115 [0.006, 0.248] | 0.112 (from 0.048) | epoch 20: 0.0017 at 0.784 | start 5: 0.0013 at 0.394 | start 5: 0.0009 at 0.344 |

#### nlp (points)

90 decisions. Mean regret of a random candidate (the normalizer): 3.3633 points. NLP curves stop at epoch 3, so there is no full-compute share.

At t = 0 (the common fixed rule) at each budget, with the area under the normalized selective-regret curve over all thresholds and the multi-fidelity references of 12.27 at the nearest compute (method setting: mean regret at GPU-h).

| budget | compute per decision (GPU-h) | share of full compute | trusted, coverage [95% CI] | selective regret [95% CI] | normalized [95% CI] | area (from coverage) | early leader | successive halving | successive halving (factor 3) |
|---|---|---|---|---|---|---|---|---|---|
| 0 (trust all) | 0.029 | n/a | 90/90, 1.000 [1.000, 1.000] | 2.59 [1.00, 3.93] | 0.770 [0.296, 1.170] | n/a | epoch 1: 1.64 at 0.085 | rungs 1,2,3: 1.26 at 0.158 | rungs 1,2,3: 1.62 at 0.121 |
| epoch 1 | 0.115 | n/a | 25/90, 0.278 [0.078, 0.533] | 0.70 [0.00, 2.08] | 0.208 [0.000, 0.620] | 0.472 (from 0.011) | epoch 1: 1.64 at 0.085 | rungs 1,2,3: 1.26 at 0.158 | rungs 1,2,3: 1.62 at 0.121 |
| epoch 2 | 0.199 | n/a | 20/90, 0.222 [0.089, 0.444] | 0.90 [0.00, 3.45] | 0.269 [0.000, 1.026] | 0.526 (from 0.011) | epoch 2: 1.50 at 0.169 | rungs 1,2,3: 1.26 at 0.158 | rungs 1,2,3: 1.62 at 0.121 |
| epoch 3 | 0.283 | n/a | 24/90, 0.267 [0.067, 0.522] | 0.50 [0.00, 1.56] | 0.149 [0.000, 0.465] | 0.424 (from 0.022) | epoch 3: 0.97 at 0.253 | rungs 1,2,3: 1.26 at 0.158 | rungs 1,2,3: 1.62 at 0.121 |

#### quicktune (top-1 points)

90 decisions. Mean regret of a random candidate (the normalizer): 43.7596 top-1 points. Fine-tuning every candidate fully: 4.946 GPU-h per decision.

At t = 0 (the common fixed rule) at each budget, with the area under the normalized selective-regret curve over all thresholds and the multi-fidelity references of 12.27 at the nearest compute (method setting: mean regret at GPU-h).

| budget | compute per decision (GPU-h) | share of full compute | trusted, coverage [95% CI] | selective regret [95% CI] | normalized [95% CI] | area (from coverage) | early leader | successive halving | successive halving (factor 3) |
|---|---|---|---|---|---|---|---|---|---|
| 0 (trust all) | 0.000 | 0.000 | 90/90, 1.000 [1.000, 1.000] | 40.56 [30.41, 51.01] | 0.927 [0.695, 1.166] | n/a | epoch 1: 33.58 at 0.094 | start 1: 9.30 at 0.417 | start 1: 11.65 at 0.287 |
| epoch 1 | 0.094 | 0.019 | 3/90, 0.033 [0.000, 0.100] | 16.56 [16.56, 16.56] | 0.378 [0.378, 0.378] | 0.815 (from 0.033) | epoch 1: 33.58 at 0.094 | start 1: 9.30 at 0.417 | start 1: 11.65 at 0.287 |
| epoch 2 | 0.189 | 0.038 | 0/90, 0.000 [0.000, 0.000] | n/a | n/a | 0.710 (from 0.033) | epoch 2: 15.18 at 0.189 | start 1: 9.30 at 0.417 | start 1: 11.65 at 0.287 |
| epoch 3 | 0.283 | 0.057 | 0/90, 0.000 [0.000, 0.000] | n/a | n/a | 0.571 (from 0.033) | epoch 3: 13.20 at 0.283 | start 1: 9.30 at 0.417 | start 1: 11.65 at 0.287 |
| epoch 5 | 0.474 | 0.096 | 3/90, 0.033 [0.000, 0.100] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.520 (from 0.033) | epoch 5: 9.79 at 0.474 | start 1: 9.30 at 0.417 | start 2: 4.28 at 0.657 |
| epoch 10 | 0.953 | 0.193 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.438 (from 0.033) | epoch 10: 1.06 at 0.953 | start 2: 2.51 at 0.932 | start 3: 3.43 at 0.987 |
| epoch 20 | 1.911 | 0.386 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.423 (from 0.067) | epoch 20: 1.08 at 1.911 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
| epoch 30 | 2.901 | 0.587 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.428 (from 0.033) | epoch 30: 0.25 at 2.901 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
| epoch 40 | 3.923 | 0.793 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.416 (from 0.033) | epoch 40: 0.02 at 3.923 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
| epoch 50 | 4.946 | 1.000 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.433 (from 0.033) | epoch 50: 0.00 at 4.946 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |

#### Leave-one-domain-out threshold transfer (k = 1, 2, 3)

The threshold is chosen on the two other domains (the highest pooled coverage with pooled normalized selective regret at most 0.10; ties to the largest t of the band) and applied to the held-out domain, beside the held-out domain's own best threshold under the same target. Primary rule: the source domains pooled by decision (amendment 1). Sensitivity analysis (amendment 2): each source domain weighted equally, coverage above zero required in both. "none": no threshold qualifies.

| budget | held out | rule | source threshold [band] | source coverage, normalized regret | held-out trusted, coverage [95% CI] | held-out normalized regret [95% CI] | at the band's smallest t: coverage, normalized regret | own best threshold [band] | own trusted, coverage [95% CI] | own normalized regret [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| epoch 1 | studentbert | primary (by decision) | 0.30 [0.30, 0.30] | 0.011, 0.000 | 6/21, 0.286 [0.095, 0.476] | 0.050 [0.000, 0.149] | 6/21, 0.286 [0.095, 0.476]; 0.050 [0.000, 0.149] | 0.20 [0.20, 0.20] | 9/21, 0.429 [0.190, 0.667] | 0.085 [0.012, 0.235] |
| epoch 1 | studentbert | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | n/a | 0.20 [0.20, 0.20] | 9/21, 0.429 [0.190, 0.667] | 0.085 [0.012, 0.235] |
| epoch 1 | nlp | primary (by decision) | 0.20 [0.20, 0.20] | 0.081, 0.085 | 7/90, 0.078 [0.022, 0.133] | 0.352 [0.000, 0.639] | 7/90, 0.078 [0.022, 0.133]; 0.352 [0.000, 0.639] | 0.30 [0.30, 0.30] | 2/90, 0.022 [0.000, 0.067] | 0.000 [0.000, 0.000] |
| epoch 1 | nlp | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | n/a | 0.30 [0.30, 0.30] | 2/90, 0.022 [0.000, 0.067] | 0.000 [0.000, 0.000] |
| epoch 1 | quicktune | primary (by decision) | 0.30 [0.30, 0.30] | 0.072, 0.037 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | none | n/a | n/a |
| epoch 1 | quicktune | sensitivity analysis (equal domain weight) | 0.30 [0.30, 0.30] | 0.154, 0.025 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | none | n/a | n/a |
| epoch 2 | studentbert | primary (by decision) | 0.30 [0.25, 0.30] | 0.017, 0.000 | 4/21, 0.190 [0.000, 0.476] | 0.017 [0.000, 0.070] | 5/21, 0.238 [0.000, 0.524]; 0.028 [0.000, 0.070] | -0.10 [-0.25, -0.10] | 17/21, 0.810 [0.524, 1.000] | 0.099 [0.012, 0.217] |
| epoch 2 | studentbert | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | n/a | -0.10 [-0.25, -0.10] | 17/21, 0.810 [0.524, 1.000] | 0.099 [0.012, 0.217] |
| epoch 2 | nlp | primary (by decision) | -0.10 [-0.25, -0.10] | 0.153, 0.099 | 29/90, 0.322 [0.200, 0.522] | 0.473 [0.084, 1.215] | 46/90, 0.511 [0.356, 0.733]; 0.534 [0.165, 1.089] | 0.30 [0.25, 0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
| epoch 2 | nlp | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | n/a | 0.30 [0.25, 0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
| epoch 2 | quicktune | primary (by decision) | 0.25 [0.25, 0.25] | 0.072, 0.017 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | -0.40 [-0.45, -0.40] | 3/90, 0.033 [0.000, 0.100] | 0.057 [0.057, 0.057] |
| epoch 2 | quicktune | sensitivity analysis (equal domain weight) | 0.25 [0.25, 0.25] | 0.136, 0.014 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | -0.40 [-0.45, -0.40] | 3/90, 0.033 [0.000, 0.100] | 0.057 [0.057, 0.057] |
| epoch 3 | studentbert | primary (by decision) | 0.10 [0.10, 0.10] | 0.094, 0.075 | 8/21, 0.381 [0.095, 0.714] | 0.171 [0.000, 0.685] | 8/21, 0.381 [0.095, 0.714]; 0.171 [0.000, 0.685] | 0.15 [0.15, 0.15] | 5/21, 0.238 [0.000, 0.571] | 0.000 [0.000, 0.000] |
| epoch 3 | studentbert | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | n/a | 0.15 [0.15, 0.15] | 5/21, 0.238 [0.000, 0.571] | 0.000 [0.000, 0.000] |
| epoch 3 | nlp | primary (by decision) | 0.15 [0.15, 0.15] | 0.045, 0.000 | 13/90, 0.144 [0.044, 0.300] | 0.098 [0.000, 0.479] | 13/90, 0.144 [0.044, 0.300]; 0.098 [0.000, 0.479] | 0.10 [0.10, 0.10] | 17/90, 0.189 [0.044, 0.411] | 0.075 [0.000, 0.479] |
| epoch 3 | nlp | sensitivity analysis (equal domain weight) | -0.35 [-0.35, -0.35] | 0.493, 0.076 | 54/90, 0.600 [0.378, 0.822] | 0.570 [0.227, 1.104] | 54/90, 0.600 [0.378, 0.822]; 0.570 [0.227, 1.104] | 0.10 [0.10, 0.10] | 17/90, 0.189 [0.044, 0.411] | 0.075 [0.000, 0.479] |
| epoch 3 | quicktune | primary (by decision) | 0.15 [0.15, 0.15] | 0.162, 0.071 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | -0.30 [-0.35, -0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
| epoch 3 | quicktune | sensitivity analysis (equal domain weight) | 0.15 [0.15, 0.15] | 0.191, 0.049 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | -0.30 [-0.35, -0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |

#### The domain-specific budget

Per domain, the smallest budget (k = 0, trusting every decision, checked first) at which some threshold reaches normalized selective regret at most 0.10 with coverage at least 0.50, with the highest-coverage such threshold (ties to the largest t).

| domain | smallest budget | threshold [band] | trusted, coverage [95% CI] | normalized selective regret [95% CI] | compute per decision (GPU-h) | share of full compute |
|---|---|---|---|---|---|---|
| studentbert | epoch 2 | -0.10 [-0.25, -0.10] | 17/21, 0.810 [0.524, 1.000] | 0.099 [0.012, 0.217] | 0.086 | 0.110 |
| nlp | not reached | n/a | n/a | n/a | n/a | n/a |
| quicktune | not reached | n/a | n/a | n/a | n/a | n/a |

Limitations: StudentBERT is retrospective; NLP stops at epoch 3; Quick-Tune's outcome shares its curves with the signal, so its selective regret at 50 epochs is zero by construction; the t = 0 results were known before. Quick-Tune's frozen scoring (H200) is off the fine-tuning compute axis, as in 12.27.

Files: selective_trust.tsv afde26b12e7cf0a30472b35febc94e65

_Read: in these data no single threshold carries across domains, and only one domain reaches the
targets within its budgets. At t = 0, StudentBERT trusts 17/21 decisions at 1 epoch (normalized
selective regret 0.122) and 12/21 at 2 epochs (0.037), NLP trusts 20/90 to 25/90 (0.149 to 0.269),
and Quick-Tune at most 6/90. Only StudentBERT meets the pre-specified targets (normalized selective
regret at most 0.10 with coverage at least 0.50): at 2 epochs with t = -0.10 it trusts 17/21 at
0.099 [0.012, 0.217], for 0.086 GPU-hours per decision, 0.110 of fully fine-tuning every candidate;
the point sits at the target and its interval spans it. NLP, whose curves stop at 3 epochs, and
Quick-Tune, up to 50, do not reach the targets. A threshold chosen on the two other domains misses
on the held-out one: held-out Quick-Tune trusts 0/90 at every shared budget; held-out NLP has
normalized selective regret 0.352 and 0.473 at 1 and 2 epochs and 0.098 on 13/90 at 3; held-out
StudentBERT stays under the target at 1 and 2 epochs (0.050 and 0.017) but trusts fewer decisions
than its own best threshold (6/21 against 9/21, 4/21 against 17/21), and has 0.171 at 3 epochs. The
equal-domain-weight sensitivity analysis finds no qualifying threshold in 5 of the 9 cases; where it
differs from the primary rule (NLP held out at 3 epochs, t = -0.35), the held-out regret is 0.570.
At StudentBERT's operating point the multi-fidelity references choose on every decision at similar
compute (the early leader 0.0010 AUC at 0.078 GPU-hours, successive halving 0.0007 at 0.078, against
a normalizer of 0.007540), so at that compute selective trust is not shown to beat successive
halving on regret; what it adds is knowing which decisions to evaluate further. Intervals are wide
(7 StudentBERT targets, 5 NLP tasks). StudentBERT is retrospective, NLP stops at 3 epochs,
Quick-Tune's outcome shares its curves with the signal, and the t = 0 results were known before._
### 12.29 NLP selective trust at 1, 2, 3, 5 and 10 epochs: coverage, regret and compute (analysis/nlp_budget_extension.py, commit 6f269bf, job 12136024)

Task: Prof. Hazra (2026-11-20 and 11-23), for Paper C: extend the NLP early fine-tuning runs to 5
and 10 epochs with the same models, tasks, seeds, decision rule, threshold and compute accounting,
without new tuning, and report coverage, regret and compute at 1, 2, 3, 5 and 10 epochs, whether NLP
ever reaches the selective-trust target, where the curve flattens or gets worse, the best budget
against successive halving and the early leader at similar compute, and whether the useful budget is
still domain-dependent. docs/nlp_budget_extension_design.md (commit 29652a2) fixed the runs, rules
and read-outs before any run; the 630 runs (7 encoders x 5 tasks x 2 poolings x 9 seeds) were rerun
from the pretrained encoders to 10 epochs with scripts/task4_early_ft.py unchanged
(slurm/generators/gen_nlp_ft10_jobs.sh, commit 998efa3; 210 jobs, all COMPLETED, 76.02 GPU-hours on
V100-SXM2), after a 5-run protocol check. analysis/nlp_budget_extension.py (commit 3b542c0) was not
run on real data before its first run (job 12135671); a report label (the factor-3 row of item 4)
and the limitation wording on epochs 1 to 3 were then corrected (commit 6f269bf) and the analysis
rerun (job 12136024) with identical tables (the two table files have the same md5 in both runs).
Evidence classes: the results up to epoch 3 were known before (12.27, 12.28); epochs 4 to 10, the
budgets 5 and 10 and the read-outs are pre-specified and descriptive. Every NLP budget, including 1
to 3, comes from the new runs, so 12.28 stays as recorded.

Files (md5): nlp_budget_extension_design.md d82d64f47e3d23f35a94316446a0041b,
nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840, test_nlp_budget_extension.py
94a8f7bbd4fab16aff25b83450b3ffc5, selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0,
regret_compute.py fd4288700ffd9af74fe92911371935ae, compare_ft_epochs.py
16fbc8a6b27de3bec529729e1dec032e, gen_nlp_ft10_jobs.sh 8038b2ea85aa01443c800a6a891e604b,
task4_early_ft.py 9c87a401c955fc90aca772e5c17cbf08, nlp_budget_extension_report.md
6737d85651b7bedb453967c3674e1333, nlp_budget_extension.tsv adb591aa86fbaed5a606da575b2c288f,
nlp_budget_extension_references.tsv 2e655e0112e3d896d70a75f36579b0e0, trajectories.tsv
e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7,
tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl
d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924,
tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl
38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2,
tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv
d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1,
p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl
9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e,
task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl
b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e. The 630 new
runs are pinned by the manifest md5 in the report; the tables hold the full threshold grid and the
reference rows.

Report as written by analysis/nlp_budget_extension.py (headings lowered two levels):


Evidence classes: the runs, rules and read-outs are fixed in docs/nlp_budget_extension_design.md (commit 29652a2), committed before any run; the results up to epoch 3 were known before (RESULTS.md 12.27 and 12.28); epochs 4 to 10, the budgets 5 and 10, the flattening and worsening read-outs and the transfer test at 5 and 10 are new; all read-outs are descriptive. Every NLP budget comes from the new 10-epoch runs (one campaign). Rules as in RESULTS.md 12.28 (analysis/selective_trust.py, imported): trust when the normalized lead L >= t, t from -1.00 to 1.00 in steps of 0.05, t = 0 the common fixed rule, normalized regret over a random candidate's mean regret, targets 0.10 and 0.50, 95% cluster bootstrap over the 5 tasks (10,000 resamples, random.Random(0)). The script was not run on real data before this run; its tests use synthetic decisions.

Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e. Design files: selective_trust_design.md f63bfdc6bc0df97a97fb2fc97ef0eddd, selective_trust_amendment_1.md de8a55b63b442dd2d1f28bb7bb2c1c9e, selective_trust_amendment_2.md e8c9ae36be77cfb3fd887b1a6f0a82f2, nlp_budget_extension_design.md d82d64f47e3d23f35a94316446a0041b. Code: selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, compare_ft_epochs.py 16fbc8a6b27de3bec529729e1dec032e, regret_compute.py fd4288700ffd9af74fe92911371935ae. New runs: 630 (manifest md5 b9301dfc082b1e045459546c26521f56).

Checks passed: the recorded NLP, StudentBERT and Quick-Tune decisions reproduce every RESULTS.md 12.27 "warning, abstain" row; the reference rows reproduce the 12.27 early leader and successive-halving rows on the recorded runs; every new run has epochs 1 to 10 and the data and settings of its recorded run; the normalizer is unchanged.

#### The new runs against the recorded 3-epoch runs

| seed group | runs | epochs 1 to 3 identical | largest validation-accuracy difference | GPU-hours (10 epochs) |
|---|---|---|---|---|
| 42, 1, 2 | 210 | 44 | 0.4730 | 25.33 |
| 3, 4, 5 | 210 | 40 | 0.4475 | 25.38 |
| 6, 7, 8 | 210 | 42 | 0.2094 | 25.31 |

t = 0 at 1, 2 and 3 epochs, new runs beside RESULTS.md 12.28 (trusted decisions, mean selective regret in points):

| budget | new runs | RESULTS.md 12.28 |
|---|---|---|
| epoch 1 | 26, 1.27 | 25, 0.70 |
| epoch 2 | 20, 0.73 | 20, 0.90 |
| epoch 3 | 21, 0.47 | 24, 0.50 |

#### 1. Per budget

90 decisions. Mean regret of a random candidate (the normalizer): 3.3633 points. At t = 0, with the area under the normalized selective-regret curve over all thresholds, the highest-coverage threshold that meets normalized selective regret <= 0.10 at that budget, and the references at the nearest compute (method setting: mean regret in points at GPU-h).

| budget | compute per decision (GPU-h) | trusted, coverage [95% CI] | selective regret [95% CI] | normalized [95% CI] | area (from coverage) | best threshold [band]: trusted, coverage [95% CI]; normalized [95% CI] | early leader | successive halving | successive halving (factor 3) |
|---|---|---|---|---|---|---|---|---|---|
| 0 (trust all) | 0.029 | 90/90, 1.000 [1.000, 1.000] | 2.59 [1.00, 3.93] | 0.770 [0.296, 1.170] | n/a | n/a | epoch 1: 1.64 at 0.086 | rungs 1,2,3: 1.35 at 0.158 | rungs 1,2,3: 1.56 at 0.122 |
| epoch 1 | 0.115 | 26/90, 0.289 [0.111, 0.522] | 1.27 [0.13, 3.80] | 0.377 [0.039, 1.129] | 0.514 (from 0.011) | 0.40 [0.35, 0.40]: 1/90, 0.011 [0.000, 0.033]; 0.000 [0.000, 0.000] | epoch 1: 1.64 at 0.086 | rungs 1,2,3: 1.35 at 0.158 | rungs 1,2,3: 1.56 at 0.122 |
| epoch 2 | 0.199 | 20/90, 0.222 [0.056, 0.433] | 0.73 [0.00, 3.45] | 0.217 [0.000, 1.026] | 0.479 (from 0.044) | 0.15 [0.15, 0.15]: 7/90, 0.078 [0.000, 0.211]; 0.091 [0.000, 0.639] | epoch 2: 1.21 at 0.170 | start 1: 1.43 at 0.183 | start 1: 1.28 at 0.158 |
| epoch 3 | 0.283 | 21/90, 0.233 [0.044, 0.467] | 0.47 [0.00, 1.48] | 0.139 [0.000, 0.439] | 0.394 (from 0.011) | 0.15 [0.10, 0.15]: 11/90, 0.122 [0.000, 0.322]; 0.075 [0.000, 0.412] | epoch 3: 1.00 at 0.254 | start 2: 1.34 at 0.363 | start 2: 1.32 at 0.315 |
| epoch 5 | 0.452 | 21/90, 0.233 [0.100, 0.422] | 0.74 [0.00, 2.07] | 0.219 [0.000, 0.614] | 0.432 (from 0.033) | 0.10 [0.10, 0.10]: 14/90, 0.156 [0.011, 0.389]; 0.046 [0.000, 0.639] | epoch 5: 1.00 at 0.423 | start 3: 1.10 at 0.498 | start 3: 0.95 at 0.472 |
| epoch 10 | 0.874 | 29/90, 0.322 [0.144, 0.556] | 0.75 [0.00, 1.81] | 0.223 [0.000, 0.540] | 0.410 (from 0.011) | 0.60 [0.45, 0.60]: 1/90, 0.011 [0.000, 0.033]; 0.000 [0.000, 0.000] | epoch 10: 1.02 at 0.845 | start 3: 1.10 at 0.498 | start 3: 0.95 at 0.472 |

#### 2. The domain-specific budget for NLP (k = 0, 1, 2, 3, 5, 10)

The smallest budget (k = 0, trusting every decision, checked first) at which some threshold reaches normalized selective regret at most 0.10 with coverage at least 0.50, with the highest-coverage such threshold (ties to the largest t).

Not reached at any budget up to 10 epochs.

#### 3. Does more budget help

k* is the budget with the lowest mean normalized regret (ties to the lower compute). Flattening is the smallest budget k after which no larger budget lowers the mean normalized regret by more than 0.02. Worsening lists every budget larger than k* with a higher mean normalized regret, with a 95% paired cluster-bootstrap interval of R(k) minus R(k*) on the same resampled tasks. For successive halving the configurations are ordered by compute per decision. Coverage at t = 0: 0 (trust all) 90/90, epoch 1 26/90, epoch 2 20/90, epoch 3 21/90, epoch 5 21/90, epoch 10 29/90.

- selective trust at t = 0 (normalized selective regret over the trusted decisions): lowest mean normalized regret (k*) at epoch 3, 0.139 at 0.283 GPU-h; flattening at epoch 3 (0.139); larger budgets with a higher mean normalized regret than k*:
  - epoch 5: 0.219, difference 0.080 [-0.020, 0.410], 2 resamples without a trusted decision left out
  - epoch 10: 0.223, difference 0.084 [-0.010, 0.349], 2 resamples without a trusted decision left out
- early leader (normalized regret over all 90 decisions): lowest mean normalized regret (k*) at epoch 3, 0.296 at 0.254 GPU-h; flattening at epoch 3 (0.296); larger budgets with a higher mean normalized regret than k*:
  - epoch 5: 0.297, difference 0.000 [-0.065, 0.058]
  - epoch 10: 0.302, difference 0.006 [-0.067, 0.065]
- successive halving (normalized regret over all 90 decisions): lowest mean normalized regret (k*) at start 3, 0.327 at 0.498 GPU-h; flattening at start 3 (0.327); no larger budget has a higher mean normalized regret than k*.
- successive halving (factor 3) (normalized regret over all 90 decisions): lowest mean normalized regret (k*) at start 3, 0.282 at 0.472 GPU-h; flattening at start 3 (0.282); no larger budget has a higher mean normalized regret than k*.

#### 4. The best budget against the references at similar compute

| method | k* | compute (GPU-h) | normalized regret | early leader | successive halving | successive halving (factor 3) |
|---|---|---|---|---|---|---|
| selective trust at t = 0 | epoch 3 | 0.283 | 0.139 | epoch 3: 0.296 [0.097, 0.602] at 0.254 | start 2: 0.399 [0.104, 0.883] at 0.363 | start 2: 0.392 [0.130, 0.798] at 0.315 |
| early leader | epoch 3 | 0.254 | 0.296 | epoch 3: 0.296 [0.097, 0.602] at 0.254 | start 1: 0.426 [0.116, 0.892] at 0.183 | start 2: 0.392 [0.130, 0.798] at 0.315 |
| successive halving | start 3 | 0.498 | 0.327 | epoch 5: 0.297 [0.118, 0.548] at 0.423 | start 3: 0.327 [0.132, 0.608] at 0.498 | start 3: 0.282 [0.082, 0.587] at 0.472 |
| successive halving (factor 3) | start 3 | 0.472 | 0.282 | epoch 5: 0.297 [0.118, 0.548] at 0.423 | start 3: 0.327 [0.132, 0.608] at 0.498 | start 3: 0.282 [0.082, 0.587] at 0.472 |

Selective regret is over the trusted decisions only; the references are over all 90 decisions.

#### 5. Secondary: leave-one-domain-out threshold transfer at k = 5 and 10

As in RESULTS.md 12.28: the threshold is chosen on the two other domains and applied to the held-out one, beside its own best threshold. StudentBERT and Quick-Tune as in 12.28, NLP from the 10-epoch runs. "none": no threshold qualifies.

| budget | held out | rule | source threshold [band] | source coverage, normalized regret | held-out trusted, coverage [95% CI] | held-out normalized regret [95% CI] | own best threshold [band] | own trusted, coverage [95% CI] | own normalized regret [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| epoch 5 | studentbert | primary (by decision) | 0.10 [0.10, 0.10] | 0.094, 0.038 | 8/21, 0.381 [0.095, 0.714] | 0.171 [0.000, 0.685] | 0.15 [0.15, 0.15] | 7/21, 0.333 [0.048, 0.667] | 0.000 [0.000, 0.000] |
| epoch 5 | studentbert | sensitivity analysis (equal domain weight) | 0.05 [0.05, 0.05] | 0.122, 0.067 | 10/21, 0.476 [0.143, 0.857] | 0.137 [0.000, 0.343] | 0.15 [0.15, 0.15] | 7/21, 0.333 [0.048, 0.667] | 0.000 [0.000, 0.000] |
| epoch 5 | nlp | primary (by decision) | 0.15 [0.15, 0.15] | 0.090, 0.000 | 12/90, 0.133 [0.011, 0.322] | 0.053 [0.000, 0.639] | 0.10 [0.10, 0.10] | 14/90, 0.156 [0.011, 0.389] | 0.046 [0.000, 0.639] |
| epoch 5 | nlp | sensitivity analysis (equal domain weight) | -0.30 [-0.30, -0.30] | 0.493, 0.086 | 49/90, 0.544 [0.278, 0.811] | 0.442 [0.132, 0.982] | 0.10 [0.10, 0.10] | 14/90, 0.156 [0.011, 0.389] | 0.046 [0.000, 0.639] |
| epoch 5 | quicktune | primary (by decision) | 0.10 [0.10, 0.10] | 0.198, 0.091 | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] | 0.35 [-0.30, 0.35] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
| epoch 5 | quicktune | sensitivity analysis (equal domain weight) | 0.15 [0.15, 0.15] | 0.233, 0.027 | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] | 0.35 [-0.30, 0.35] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
| epoch 10 | studentbert | primary (by decision) | 0.05 [0.05, 0.05] | 0.150, 0.094 | 4/21, 0.190 [0.048, 0.381] | 0.057 [0.000, 0.229] | 0.00 [0.00, 0.00] | 5/21, 0.238 [0.048, 0.476] | 0.092 [0.000, 0.229] |
| epoch 10 | studentbert | sensitivity analysis (equal domain weight) | -0.10 [-0.10, -0.10] | 0.217, 0.098 | 10/21, 0.476 [0.190, 0.714] | 0.269 [0.075, 0.412] | 0.00 [0.00, 0.00] | 5/21, 0.238 [0.048, 0.476] | 0.092 [0.000, 0.229] |
| epoch 10 | nlp | primary (by decision) | 0.00 [0.00, 0.00] | 0.099, 0.042 | 29/90, 0.322 [0.144, 0.556] | 0.223 [0.000, 0.540] | 0.60 [0.45, 0.60] | 1/90, 0.011 [0.000, 0.033] | 0.000 [0.000, 0.000] |
| epoch 10 | nlp | sensitivity analysis (equal domain weight) | 0.00 [0.00, 0.00] | 0.152, 0.046 | 29/90, 0.322 [0.144, 0.556] | 0.223 [0.000, 0.540] | 0.60 [0.45, 0.60] | 1/90, 0.011 [0.000, 0.033] | 0.000 [0.000, 0.000] |
| epoch 10 | quicktune | primary (by decision) | 0.60 [0.45, 0.60] | 0.009, 0.000 | 0/90, 0.000 [0.000, 0.000] | n/a | -0.30 [-0.30, -0.30] | 12/90, 0.133 [0.033, 0.267] | 0.050 [0.000, 0.107] |
| epoch 10 | quicktune | sensitivity analysis (equal domain weight) | 0.05 [0.05, 0.05] | 0.212, 0.089 | 6/90, 0.067 [0.000, 0.167] | 0.000 [0.000, 0.000] | -0.30 [-0.30, -0.30] | 12/90, 0.133 [0.033, 0.267] | 0.050 [0.000, 0.107] |

Limitations: five NLP tasks make the intervals wide; the outcome is the published fully fine-tuned performance, not epoch 10 of these 10,000-example runs; epochs 1 to 3 differ from the recorded runs in most runs, by up to the largest difference in the table above (GPU nondeterminism), so every budget comes from the new runs; the NLP result up to epoch 3 was known before this extension was designed.

Files: nlp_budget_extension.tsv adb591aa86fbaed5a606da575b2c288f, nlp_budget_extension_references.tsv 2e655e0112e3d896d70a75f36579b0e0

_Read: more early fine-tuning does not bring NLP to the selective-trust target. At t = 0 the trusted
decisions are 26/90, 20/90, 21/90, 21/90 and 29/90 at 1, 2, 3, 5 and 10 epochs, with normalized
selective regret 0.377, 0.217, 0.139, 0.219 and 0.223, for 0.115 to 0.874 GPU-hours per decision. No
budget up to 10 epochs reaches normalized selective regret at most 0.10 with coverage at least 0.50;
the highest coverage under the regret target is 14/90 (0.156) at 5 epochs. Selective trust and the
early leader are lowest at 3 epochs (0.139 and 0.296) and flatten there; at 5 and 10 epochs
selective trust is higher by 0.080 [-0.020, 0.410] and 0.084 [-0.010, 0.349], and the early leader
by 0.000 and 0.006, intervals that span zero, so a worsening is not shown. Successive halving is
lowest at its largest configuration (start 3: 0.327 at 0.498 GPU-hours; factor 3: 0.282 at 0.472).
Near 0.25 to 0.28 GPU-hours, selective trust at 3 epochs has 0.139 over its 21 trusted decisions,
the early leader at 3 epochs 0.296 over all 90, and successive halving 0.392 to 0.399; selective
regret counts only the trusted decisions, so these are not like for like. With 12.28 (StudentBERT
reaches the target at 2 epochs, Quick-Tune does not), NLP's answer stays not reached up to 10
epochs; at 5 and 10 epochs a threshold chosen on the two other domains still misses on some held-out
domains (held-out StudentBERT 0.171 at 5 epochs, held-out NLP 0.442 under equal domain weight at 5,
held-out Quick-Tune 0/90 at 10). The reruns did not replay the recorded first epochs exactly (44, 40
and 42 of 210 runs per seed group repeat epochs 1 to 3; the largest difference is 0.4730), and the t
= 0 rows at 1 to 3 epochs moved with them (1.27 points at 1 epoch against 0.70 in 12.28). Five tasks
make the intervals wide, and the outcome is the published fully fine-tuned performance._
### 12.30 Noise floor per domain, and every method relative to it (analysis/noise_floor.py, commit 6f269bf, job 12136043)

Task: Prof. Hazra (2026-11-24, before drafting Paper C): a noise-floor analysis per domain, to show
whether the regret differences between methods are meaningfully above the variability from using one
validation seed instead of the multi-seed final outcome, with methods reported relative to the floor
and paired bootstrap uncertainty. The floor and read-outs follow a design written on 2026-11-24
before analysis/noise_floor.py; at Harry's request the design is kept outside the repository, so no
commit documents its date, and the analysis is described as designed before the run, not as
pre-specified. The script (commit 4d49821) was not run on real data before its first run (job
12135833); after the audit its Quick-Tune wording was corrected, as marked in the report, and it was
rerun (commit 6f269bf, job 12136043) with the same table (noise_floor.tsv has the same md5 in both
runs). Floor: the regret of choosing by one seed's (or one run's) complete fine-tuning, the best
validation score over its epochs; StudentBERT and Quick-Tune decisions as in 12.27, NLP from the
10-epoch campaign of 12.29. The StudentBERT floor at the estimator seeds is the 12.27 row full
fine-tuning, best validation, known before. Descriptive.

Files (md5): noise_floor.py fcc5c16b485fc061a04ff43599851224, test_noise_floor.py
5c20425bfe2eb6cee8d399aaa6f66d4f, nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840,
reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, regret_compute.py
fd4288700ffd9af74fe92911371935ae, noise_floor_report.md c0b276810b4dfd6c3fc7ca05e9c996fc,
noise_floor.tsv 39a48176dd549371d5b56cd89a781834, executions.tsv 92a3e5250b50727f911fe6f09d4b225b,
trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv
8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa,
tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl
5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff,
tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl
59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0,
nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv
9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c,
task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl
20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220,
qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl
50ea8a9ba8fd20713c25211fd30c6f8e. The design file is outside the repository and is not pinned.

Report as written by analysis/noise_floor.py (headings lowered two levels):


Evidence classes: the floor and the read-outs follow a design written on 2026-11-24 before this script, kept outside the repository at Harry's request, so no commit documents its date; the read-outs are descriptive. The StudentBERT floor at the estimator seeds is the RESULTS.md 12.27 row "full fine-tuning, best validation", known before. NLP uses the 10-epoch campaign of analysis/nlp_budget_extension.py. Floor: the regret, against the domain's outcome, of choosing by one seed's (or one run's) complete fine-tuning, the best validation score over its epochs. Excess: the mean over the decisions a method follows of its regret minus the decision's floor, with a 95% paired cluster bootstrap (targets or tasks, 10,000 resamples, random.Random(0)). The script was not run on real data before this run; its tests use synthetic data.

Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e, executions.tsv 92a3e5250b50727f911fe6f09d4b225b. Design files: selective_trust_design.md f63bfdc6bc0df97a97fb2fc97ef0eddd, selective_trust_amendment_1.md de8a55b63b442dd2d1f28bb7bb2c1c9e, selective_trust_amendment_2.md e8c9ae36be77cfb3fd887b1a6f0a82f2, nlp_budget_extension_design.md d82d64f47e3d23f35a94316446a0041b. Code: nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840, reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, regret_compute.py fd4288700ffd9af74fe92911371935ae. NLP 10-epoch runs: 630 (manifest md5 b9301dfc082b1e045459546c26521f56).

Checks passed: the recorded decisions of all three domains reproduce every RESULTS.md 12.27 "warning, abstain" row; every StudentBERT and Quick-Tune method row reproduces its 12.27 row; the NLP reference rows reproduce 12.27 on the recorded runs; the 10-epoch runs match their recorded runs in data and settings; the Quick-Tune run medians reproduce the 12.27 curves; the executions.tsv 6-seed means reproduce the StudentBERT gold.

#### studentbert (test AUC)

Primary floor: 0.0003 [0.0000, 0.0006] test AUC, normalized 0.033; zero regret on 15 of 21 decisions.

Spread over the 6 fine-tuning seeds (each seed's pick, mean over the 7 targets; ties to the candidate name): seed 1 0.0004, seed 2 0.0009, seed 3 0.0001, seed 4 0.0001, seed 5 0.0004, seed 42 0.0003; range 0.0001 to 0.0009.

Secondary, the seed oracle (the best test AUC of one seed against the 6-seed mean): seed 1 0.0002, seed 2 0.0002, seed 3 0.0000, seed 4 0.0001, seed 5 0.0000, seed 42 0.0001; mean 0.0001.

| method | setting | decisions followed | compute (GPU-h) | regret | floor on those decisions | excess over the floor [95% CI] | normalized excess [95% CI] | reading | difference from the static choice [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| static H-score |  | 21/21 | 0.008 | 0.0012 | 0.0003 | 0.0010 [0.0000, 0.0020] | 0.131 [0.003, 0.269] | above the floor | n/a |
| early leader | epoch 1 | 21/21 | 0.039 | 0.0031 | 0.0003 | 0.0029 [0.0004, 0.0068] | 0.383 [0.050, 0.908] | above the floor | 0.0019 [0.0000, 0.0049] |
| override rule | epoch 1 | 21/21 | 0.047 | 0.0031 | 0.0003 | 0.0029 [0.0004, 0.0068] | 0.383 [0.050, 0.908] | above the floor | 0.0019 [0.0000, 0.0049] |
| warning, abstain | epoch 1 | 17/21 | 0.047 | 0.0009 | 0.0003 | 0.0006 [-0.0000, 0.0016] | 0.084 [-0.002, 0.210] | not distinguishable from the floor | 0.0000 [0.0000, 0.0000] |
| early leader | epoch 2 | 21/21 | 0.078 | 0.0010 | 0.0003 | 0.0008 [-0.0002, 0.0023] | 0.101 [-0.022, 0.309] | not distinguishable from the floor | -0.0002 [-0.0013, 0.0007] |
| override rule | epoch 2 | 21/21 | 0.086 | 0.0011 | 0.0003 | 0.0008 [-0.0002, 0.0024] | 0.107 [-0.026, 0.315] | not distinguishable from the floor | -0.0002 [-0.0010, 0.0006] |
| warning, abstain | epoch 2 | 12/21 | 0.086 | 0.0003 | 0.0003 | 0.0000 [-0.0001, 0.0001] | 0.001 [-0.013, 0.016] | not distinguishable from the floor | 0.0000 [0.0000, 0.0000] |
| early leader | epoch 3 | 21/21 | 0.118 | 0.0006 | 0.0003 | 0.0004 [-0.0004, 0.0015] | 0.048 [-0.058, 0.200] | not distinguishable from the floor | -0.0006 [-0.0016, 0.0001] |
| override rule | epoch 3 | 21/21 | 0.125 | 0.0006 | 0.0003 | 0.0004 [-0.0004, 0.0015] | 0.051 [-0.058, 0.204] | not distinguishable from the floor | -0.0006 [-0.0015, 0.0002] |
| warning, abstain | epoch 3 | 12/21 | 0.125 | 0.0009 | 0.0001 | 0.0008 [-0.0001, 0.0024] | 0.110 [-0.015, 0.316] | not distinguishable from the floor | 0.0000 [0.0000, 0.0000] |
| early leader | epoch 5 | 21/21 | 0.196 | 0.0006 | 0.0003 | 0.0003 [-0.0005, 0.0015] | 0.046 [-0.063, 0.198] | not distinguishable from the floor | -0.0006 [-0.0016, 0.0001] |
| override rule | epoch 5 | 21/21 | 0.204 | 0.0005 | 0.0003 | 0.0003 [-0.0005, 0.0014] | 0.034 [-0.070, 0.189] | not distinguishable from the floor | -0.0007 [-0.0016, -0.0000] |
| warning, abstain | epoch 5 | 10/21 | 0.204 | 0.0010 | 0.0000 | 0.0010 [-0.0002, 0.0026] | 0.132 [-0.026, 0.343] | not distinguishable from the floor | 0.0000 [0.0000, 0.0000] |
| early leader | epoch 10 | 21/21 | 0.392 | 0.0021 | 0.0003 | 0.0019 [0.0000, 0.0039] | 0.249 [0.002, 0.522] | above the floor | 0.0009 [-0.0017, 0.0037] |
| override rule | epoch 10 | 21/21 | 0.400 | 0.0017 | 0.0003 | 0.0014 [0.0000, 0.0032] | 0.187 [0.000, 0.427] | not distinguishable from the floor | 0.0004 [-0.0018, 0.0029] |
| warning, abstain | epoch 10 | 5/21 | 0.400 | 0.0007 | 0.0007 | 0.0000 [0.0000, 0.0000] | 0.000 [0.000, 0.000] | not distinguishable from the floor | 0.0000 [0.0000, 0.0000] |
| early leader | epoch 20 | 21/21 | 0.784 | 0.0017 | 0.0003 | 0.0015 [0.0003, 0.0032] | 0.197 [0.045, 0.427] | above the floor | 0.0005 [-0.0014, 0.0027] |
| override rule | epoch 20 | 21/21 | 0.792 | 0.0017 | 0.0003 | 0.0014 [0.0002, 0.0032] | 0.188 [0.028, 0.422] | above the floor | 0.0004 [-0.0013, 0.0026] |
| warning, abstain | epoch 20 | 10/21 | 0.792 | 0.0009 | 0.0004 | 0.0005 [0.0000, 0.0014] | 0.062 [0.000, 0.182] | not distinguishable from the floor | 0.0000 [0.0000, 0.0000] |
| successive halving | start 1 | 21/21 | 0.078 | 0.0007 | 0.0003 | 0.0004 [-0.0002, 0.0011] | 0.058 [-0.022, 0.144] | not distinguishable from the floor | -0.0006 [-0.0011, -0.0001] |
| successive halving | start 2 | 21/21 | 0.157 | 0.0007 | 0.0003 | 0.0005 [-0.0002, 0.0013] | 0.064 [-0.024, 0.167] | not distinguishable from the floor | -0.0005 [-0.0016, 0.0007] |
| successive halving | start 5 | 21/21 | 0.394 | 0.0013 | 0.0003 | 0.0011 [0.0002, 0.0022] | 0.140 [0.032, 0.292] | above the floor | 0.0001 [-0.0016, 0.0018] |
| successive halving (factor 3) | start 1 | 21/21 | 0.068 | 0.0008 | 0.0003 | 0.0006 [-0.0004, 0.0017] | 0.075 [-0.052, 0.228] | not distinguishable from the floor | -0.0004 [-0.0009, -0.0000] |
| successive halving (factor 3) | start 2 | 21/21 | 0.138 | 0.0014 | 0.0003 | 0.0012 [-0.0001, 0.0032] | 0.153 [-0.018, 0.428] | not distinguishable from the floor | 0.0002 [-0.0012, 0.0016] |
| successive halving (factor 3) | start 5 | 21/21 | 0.344 | 0.0009 | 0.0003 | 0.0006 [0.0001, 0.0013] | 0.086 [0.019, 0.166] | above the floor | -0.0003 [-0.0017, 0.0009] |
| full fine-tuning | best validation | 21/21 | 0.784 | 0.0003 | 0.0003 | 0.0000 [0.0000, 0.0000] | 0.000 [0.000, 0.000] | not distinguishable from the floor | -0.0010 [-0.0020, -0.0000] |

#### nlp (points)

Primary floor: 0.93 [0.16, 1.97] points, normalized 0.278; zero regret on 54 of 90 decisions.

Spread over the 9 estimator seeds (mean over 10 decisions each): seed 1 1.12, seed 2 1.22, seed 3 1.82, seed 4 0.72, seed 5 0.34, seed 6 0.33, seed 7 0.91, seed 8 0.93, seed 42 1.03; range 0.33 to 1.82. The NLP outcome is the published fully fine-tuned performance, so this floor includes the difference between these 10,000-example runs and the published protocol.

Secondary, within the protocol (one seed's epoch-10 pick against the mean epoch-10 validation accuracy of the other 8 seeds, validation points, not subtracted from the methods): 1.33.

| method | setting | decisions followed | compute (GPU-h) | regret | floor on those decisions | excess over the floor [95% CI] | normalized excess [95% CI] | reading | difference from the static choice [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| static H-score |  | 90/90 | 0.029 | 2.59 | 0.93 | 1.65 [0.16, 3.21] | 0.492 [0.047, 0.953] | above the floor | n/a |
| early leader | epoch 1 | 90/90 | 0.086 | 1.64 | 0.93 | 0.71 [-0.04, 1.45] | 0.210 [-0.012, 0.431] | not distinguishable from the floor | -0.95 [-2.53, 0.47] |
| override rule | epoch 1 | 90/90 | 0.115 | 2.02 | 0.93 | 1.09 [0.13, 2.17] | 0.324 [0.039, 0.646] | above the floor | -0.57 [-2.13, 0.59] |
| warning, abstain | epoch 1 | 26/90 | 0.115 | 1.27 | 0.78 | 0.49 [-0.13, 2.18] | 0.145 [-0.037, 0.647] | not distinguishable from the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 2 | 90/90 | 0.170 | 1.21 | 0.93 | 0.28 [-0.15, 0.68] | 0.083 [-0.046, 0.202] | not distinguishable from the floor | -1.37 [-2.93, 0.16] |
| override rule | epoch 2 | 90/90 | 0.199 | 2.13 | 0.93 | 1.19 [0.08, 2.59] | 0.354 [0.023, 0.770] | above the floor | -0.46 [-2.40, 1.52] |
| warning, abstain | epoch 2 | 20/90 | 0.199 | 0.73 | 0.48 | 0.24 [-0.20, 2.56] | 0.073 [-0.061, 0.761] | not distinguishable from the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 3 | 90/90 | 0.254 | 1.00 | 0.93 | 0.06 [-0.13, 0.21] | 0.018 [-0.039, 0.062] | not distinguishable from the floor | -1.59 [-3.21, -0.17] |
| override rule | epoch 3 | 90/90 | 0.283 | 1.59 | 0.93 | 0.66 [-0.02, 1.34] | 0.196 [-0.005, 0.398] | not distinguishable from the floor | -0.99 [-2.71, 0.38] |
| warning, abstain | epoch 3 | 21/90 | 0.283 | 0.47 | 0.55 | -0.08 [-0.17, 0.00] | -0.025 [-0.052, 0.000] | not distinguishable from the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 5 | 90/90 | 0.423 | 1.00 | 0.93 | 0.06 [-0.19, 0.34] | 0.019 [-0.057, 0.102] | not distinguishable from the floor | -1.59 [-3.09, -0.26] |
| override rule | epoch 5 | 90/90 | 0.452 | 1.42 | 0.93 | 0.48 [0.01, 1.17] | 0.143 [0.002, 0.348] | above the floor | -1.17 [-2.81, -0.02] |
| warning, abstain | epoch 5 | 21/90 | 0.452 | 0.74 | 0.39 | 0.35 [-0.30, 1.53] | 0.103 [-0.090, 0.456] | not distinguishable from the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 10 | 90/90 | 0.845 | 1.02 | 0.93 | 0.08 [-0.15, 0.33] | 0.024 [-0.044, 0.098] | not distinguishable from the floor | -1.57 [-3.02, -0.21] |
| override rule | epoch 10 | 90/90 | 0.874 | 1.62 | 0.93 | 0.68 [0.04, 1.41] | 0.203 [0.011, 0.419] | above the floor | -0.97 [-2.60, 0.31] |
| warning, abstain | epoch 10 | 29/90 | 0.874 | 0.75 | 0.60 | 0.15 [-0.48, 1.03] | 0.044 [-0.143, 0.307] | not distinguishable from the floor | 0.00 [0.00, 0.00] |
| successive halving | rungs 1,2,3 | 90/90 | 0.158 | 1.35 | 0.93 | 0.42 [-0.23, 1.10] | 0.124 [-0.069, 0.326] | not distinguishable from the floor | -1.24 [-2.96, 0.43] |
| successive halving | start 1 | 90/90 | 0.183 | 1.43 | 0.93 | 0.50 [-0.19, 1.19] | 0.148 [-0.057, 0.353] | not distinguishable from the floor | -1.16 [-2.87, 0.36] |
| successive halving | start 2 | 90/90 | 0.363 | 1.34 | 0.93 | 0.41 [-0.09, 1.05] | 0.121 [-0.027, 0.313] | not distinguishable from the floor | -1.25 [-3.07, 0.45] |
| successive halving | start 3 | 90/90 | 0.498 | 1.10 | 0.93 | 0.16 [0.04, 0.29] | 0.049 [0.011, 0.087] | above the floor | -1.49 [-3.05, -0.05] |
| successive halving (factor 3) | rungs 1,2,3 | 90/90 | 0.122 | 1.56 | 0.93 | 0.63 [-0.10, 1.49] | 0.187 [-0.031, 0.444] | not distinguishable from the floor | -1.03 [-2.84, 0.70] |
| successive halving (factor 3) | start 1 | 90/90 | 0.158 | 1.28 | 0.93 | 0.35 [-0.15, 0.91] | 0.103 [-0.043, 0.269] | not distinguishable from the floor | -1.31 [-3.01, 0.29] |
| successive halving (factor 3) | start 2 | 90/90 | 0.315 | 1.32 | 0.93 | 0.38 [-0.10, 0.87] | 0.114 [-0.030, 0.258] | not distinguishable from the floor | -1.27 [-2.97, 0.27] |
| successive halving (factor 3) | start 3 | 90/90 | 0.472 | 0.95 | 0.93 | 0.02 [-0.31, 0.30] | 0.005 [-0.092, 0.091] | not distinguishable from the floor | -1.64 [-3.25, -0.26] |

#### quicktune (top-1 points)

Primary floor: 23.62 [19.58, 27.62] top-1 points, normalized 0.540; zero regret on 0 of 90 decisions.

Spread over the 10000 draws of one run per model (2.5th and 97.5th percentiles of the mean floor): 15.02 to 32.73. Ties go to the model name. Added after the first run (2026-11-25): every Quick-Tune run has its own random hyperparameters (docs/trajectory_design.md, rule A), so one run per model measures the variability of a hyperparameter draw, not of a seed; the methods read curves that are medians over the same runs that define the outcome, so this floor is not comparable with them and the readings below are not a seed-noise comparison.

| method | setting | decisions followed | compute (GPU-h) | regret | floor on those decisions | excess over the floor [95% CI] | normalized excess [95% CI] | reading | difference from the static choice [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| static H-score |  | 90/90 | 0.040 | 40.56 | 23.62 | 16.95 [8.59, 25.53] | 0.387 [0.196, 0.584] | above the floor | n/a |
| early leader | epoch 1 | 90/90 | 0.094 | 33.58 | 23.62 | 9.96 [-0.27, 20.44] | 0.228 [-0.006, 0.467] | not distinguishable from the floor | -6.98 [-20.84, 7.47] |
| override rule | epoch 1 | 90/90 | 0.094 | 32.44 | 23.62 | 8.83 [-1.15, 19.27] | 0.202 [-0.026, 0.440] | not distinguishable from the floor | -8.12 [-21.72, 6.17] |
| warning, abstain | epoch 1 | 3/90 | 0.094 | 16.56 | 9.72 | 6.84 [6.84, 6.84] | 0.156 [0.156, 0.156] | above the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 2 | 90/90 | 0.189 | 15.18 | 23.62 | -8.44 [-14.96, -1.60] | -0.193 [-0.342, -0.036] | below the floor | -25.39 [-36.86, -14.01] |
| override rule | epoch 2 | 90/90 | 0.189 | 15.18 | 23.62 | -8.44 [-14.96, -1.60] | -0.193 [-0.342, -0.036] | below the floor | -25.39 [-36.86, -14.01] |
| warning, abstain | epoch 2 | 0 | 0.189 | n/a | n/a | n/a | n/a | n/a | n/a |
| early leader | epoch 3 | 90/90 | 0.283 | 13.20 | 23.62 | -10.42 [-16.87, -3.49] | -0.238 [-0.386, -0.080] | below the floor | -27.37 [-39.26, -15.42] |
| override rule | epoch 3 | 90/90 | 0.283 | 13.20 | 23.62 | -10.42 [-16.87, -3.49] | -0.238 [-0.386, -0.080] | below the floor | -27.37 [-39.26, -15.42] |
| warning, abstain | epoch 3 | 0 | 0.283 | n/a | n/a | n/a | n/a | n/a | n/a |
| early leader | epoch 5 | 90/90 | 0.474 | 9.79 | 23.62 | -13.83 [-19.90, -7.50] | -0.316 [-0.455, -0.171] | below the floor | -30.77 [-41.70, -19.85] |
| override rule | epoch 5 | 90/90 | 0.474 | 9.79 | 23.62 | -13.83 [-19.90, -7.50] | -0.316 [-0.455, -0.171] | below the floor | -30.77 [-41.70, -19.85] |
| warning, abstain | epoch 5 | 3/90 | 0.474 | 0.00 | 8.69 | -8.69 [-8.69, -8.69] | -0.199 [-0.199, -0.199] | below the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 10 | 90/90 | 0.953 | 1.06 | 23.62 | -22.55 [-26.96, -18.06] | -0.515 [-0.616, -0.413] | below the floor | -39.50 [-50.09, -29.24] |
| override rule | epoch 10 | 90/90 | 0.953 | 1.06 | 23.62 | -22.55 [-26.96, -18.06] | -0.515 [-0.616, -0.413] | below the floor | -39.50 [-50.09, -29.24] |
| warning, abstain | epoch 10 | 6/90 | 0.953 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 20 | 90/90 | 1.911 | 1.08 | 23.62 | -22.53 [-26.83, -18.11] | -0.515 [-0.613, -0.414] | below the floor | -39.48 [-50.23, -29.06] |
| override rule | epoch 20 | 90/90 | 1.911 | 1.08 | 23.62 | -22.53 [-26.83, -18.11] | -0.515 [-0.613, -0.414] | below the floor | -39.48 [-50.23, -29.06] |
| warning, abstain | epoch 20 | 6/90 | 1.911 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 30 | 90/90 | 2.901 | 0.25 | 23.62 | -23.37 [-27.27, -19.43] | -0.534 [-0.623, -0.444] | below the floor | -40.31 [-50.68, -30.18] |
| override rule | epoch 30 | 90/90 | 2.901 | 0.25 | 23.62 | -23.37 [-27.27, -19.43] | -0.534 [-0.623, -0.444] | below the floor | -40.31 [-50.68, -30.18] |
| warning, abstain | epoch 30 | 6/90 | 2.901 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 40 | 90/90 | 3.923 | 0.02 | 23.62 | -23.59 [-27.60, -19.57] | -0.539 [-0.631, -0.447] | below the floor | -40.54 [-50.95, -30.39] |
| override rule | epoch 40 | 90/90 | 3.923 | 0.02 | 23.62 | -23.59 [-27.60, -19.57] | -0.539 [-0.631, -0.447] | below the floor | -40.54 [-50.95, -30.39] |
| warning, abstain | epoch 40 | 6/90 | 3.923 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
| early leader | epoch 50 | 90/90 | 4.946 | 0.00 | 23.62 | -23.62 [-27.62, -19.58] | -0.540 [-0.631, -0.447] | below the floor | -40.56 [-51.01, -30.41] |
| override rule | epoch 50 | 90/90 | 4.946 | 0.00 | 23.62 | -23.62 [-27.62, -19.58] | -0.540 [-0.631, -0.447] | below the floor | -40.56 [-51.01, -30.41] |
| warning, abstain | epoch 50 | 6/90 | 4.946 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
| successive halving | start 1 | 90/90 | 0.417 | 9.30 | 23.62 | -14.31 [-19.41, -9.15] | -0.327 [-0.444, -0.209] | below the floor | -31.26 [-42.64, -19.98] |
| successive halving | start 2 | 90/90 | 0.932 | 2.51 | 23.62 | -21.11 [-25.91, -16.21] | -0.482 [-0.592, -0.371] | below the floor | -38.05 [-49.30, -26.93] |
| successive halving | start 3 | 90/90 | 1.459 | 2.67 | 23.62 | -20.95 [-25.95, -15.55] | -0.479 [-0.593, -0.355] | below the floor | -37.90 [-48.09, -28.08] |
| successive halving (factor 3) | start 1 | 90/90 | 0.287 | 11.65 | 23.62 | -11.96 [-17.68, -5.90] | -0.273 [-0.404, -0.135] | below the floor | -28.91 [-39.63, -18.20] |
| successive halving (factor 3) | start 2 | 90/90 | 0.657 | 4.28 | 23.62 | -19.34 [-24.50, -14.11] | -0.442 [-0.560, -0.322] | below the floor | -36.29 [-47.14, -25.40] |
| successive halving (factor 3) | start 3 | 90/90 | 0.987 | 3.43 | 23.62 | -20.19 [-25.46, -14.55] | -0.461 [-0.582, -0.332] | below the floor | -37.14 [-47.58, -26.83] |

Limitations: StudentBERT has 7 targets and NLP 5 tasks, so intervals are wide; the NLP floor includes the protocol difference to the published outcome; the Quick-Tune floor measures hyperparameter-draw variability and is not comparable with the methods; the StudentBERT floor at the estimator seeds was known before (12.27).

Files: noise_floor.tsv 39a48176dd549371d5b56cd89a781834

_Read: on StudentBERT and NLP the static choice's regret is above the seed floor, and most
multi-fidelity rows are not distinguishable from it. StudentBERT's floor is 0.0003 [0.0000, 0.0006]
test AUC (15 of 21 decisions at zero; 0.0001 to 0.0009 over the 6 seeds; the seed oracle, which no
selection rule can remove, 0.0001); the static H-score choice is above it by 0.0010 [0.0000,
0.0020], the early leader at 2, 3 and 5 epochs and successive halving started at 1 or 2 epochs are
not distinguishable from it, and the early leader at 1, 10 and 20 epochs is above it. NLP's floor is
0.93 [0.16, 1.97] points (0.33 to 1.82 over the 9 seeds; 1.33 validation points within the
protocol); the static choice is above it by 1.65 [0.16, 3.21], the early leader is not
distinguishable from it at any budget (0.71 [-0.04, 1.45] at 1 epoch, 0.06 [-0.13, 0.21] at 3), the
override rule is above it at 1, 2, 5 and 10 epochs, and successive halving is not distinguishable
from it except at start 3 (0.16 [0.04, 0.29]). The static choice's excess over the floor (0.0010
AUC, 1.65 points) is larger than the floor itself (0.0003, 0.93). On Quick-Tune the floor (23.62
top-1 points) measures a hyperparameter draw, not a seed, and is not comparable with the methods,
which read median curves over the same runs that define the outcome; the Quick-Tune rows are not a
seed-noise comparison. StudentBERT has 7 targets and NLP 5 tasks, and the NLP floor includes the
protocol difference to the published outcome._
### 12.31 Corrections and added limitations for 12.24 to 12.30 (audit of 2026-11-25)

Task: an audit of the record (Harry, 2026-11-25) checked the readings of 12.24 to 12.30 against
their tables, design files, code and commit history, and found eight places where a reading says
more than the evidence or leaves out a limitation. This section corrects them. It changes no number
and runs no analysis (descriptive). The earlier sections stay as recorded, because the record is
append-only and the split files list each section's md5; read each of them with the item below that
names it. Every number below is printed in the section it cites, except the accuracy points of item
1, which convert a printed fraction.

Files (md5): scripts/task4_early_ft.py 9c87a401c955fc90aca772e5c17cbf08, tools/compare_ft_epochs.py
16fbc8a6b27de3bec529729e1dec032e, docs/nlp_budget_extension_design.md
d82d64f47e3d23f35a94316446a0041b, docs/qt_hscore_design.md 9131a8e9221faf387cb4ff3c9d87fcf1,
docs/trajectory_amendment2.md 8859f77870d589845fc5d373a6cae773, docs/selective_trust_design.md
f63bfdc6bc0df97a97fb2fc97ef0eddd, analysis/regret_compute.py fd4288700ffd9af74fe92911371935ae,
analysis/noise_floor.py fcc5c16b485fc061a04ff43599851224, docs/regret_compute_design.md
4dc6393deea651bf59aa8144e1ce1608.

1. 12.29, the reruns. The table "The new runs against the recorded 3-epoch runs" gives the largest
   validation-accuracy differences 0.4730, 0.4475 and 0.2094 without a unit, and the _Read_ repeats
   0.4730. They are fractions of validation accuracy, that is 47.30, 44.75 and 20.94 accuracy points
   (val_acc is correct / len(va), scripts/task4_early_ft.py line 174, checked to lie in [0, 1] at
   line 61; the difference is abs(a["val_acc"] - b["val_acc"]), tools/compare_ft_epochs.py line 35).
   The limitations name the cause "(GPU nondeterminism)". That is the cause the design expected
   ("Epochs 1 to 3 may differ slightly from the recorded runs (GPU nondeterminism)",
   docs/nlp_budget_extension_design.md), not a tested one: the check confirms only that each new run
   has the data and settings of its recorded run, and differences of up to 47.30 points are not
   slight. The decision of 12.29 to take every budget from the new runs is unaffected.

2. 12.25, the design order. "Design: docs/qt_hscore_design.md and docs/trajectory_amendment2.md,
   both committed before any feature or score existed" holds for the design, committed in 404c1f7
   (2026-11-10 17:06) as fixed before extraction, together with the feature extraction script. It
   does not hold for amendment 2, committed in c930810 (2026-11-10 20:38), which opens: "Follows
   `docs/qt_hscore_design.md`, whose features now exist for all 30 micro tasks and 24 models (job
   11805425; 720 files)." Amendment 2 was committed after the features existed and before any score:
   it is committed with analysis/qt_score.py and analysis/qt_reversal.py before either runs on the
   real features, as it states.

3. 12.24, the early leader on StudentBERT. "after 3 to 5 epochs the early leader halves H-score's
   regret (0.0006 against 0.0012)" and "A longer budget does not help: the early leader's regret
   rises to 0.0021 after 10 epochs and 0.0017 after 20, worse than H-score alone" compare point
   estimates. The paired differences from the static choice in 12.30 span zero at each of these
   budgets: -0.0006 [-0.0016, 0.0001] at 3 and at 5 epochs, 0.0009 [-0.0017, 0.0037] at 10 and
   0.0005 [-0.0014, 0.0027] at 20. Neither the halving nor the later worsening is shown.

4. 12.28 and 12.29, the StudentBERT operating point. The budget and threshold at which "Only
   StudentBERT meets the pre-specified targets" (2 epochs, t = -0.10: 17/21 at 0.099 [0.012, 0.217])
   are chosen on the same 21 decisions on which they are scored (docs/selective_trust_design.md,
   Reported, item 4: the smallest budget at which some threshold reaches the targets), so this point
   is in-sample and optimistic. The design's out-of-sample test is the leave-one-domain-out transfer
   (Reported, item 3): there a threshold chosen on the two other domains gives held-out StudentBERT
   0.171 at 5 epochs (12.29). 12.28 adds that "the point sits at the target and its interval spans
   it"; the phrase "StudentBERT reaches the target at 2 epochs" in 12.29 carries the same caveat.

5. 12.27, the _Read_. (a) "On StudentBERT every method gets worse beyond about 5 epochs": in the
   12.27 table the early leader (0.0006 at 5 epochs, 0.0021 at 10), the override rule (0.0005,
   0.0017) and successive halving (0.0007 started at 2, 0.0013 started at 5) are higher later, but
   warning, abstain is not (0.0010 at 5, 0.0007 at 10), nor is successive halving with factor 3
   (0.0014 started at 2, 0.0009 started at 5); all of these are point estimates (item 3). (b)
   "static selection is always the cheapest point and never good enough once a little fine-tuning is
   allowed": by the paired differences from the static choice in 12.30, on NLP the early leader at
   3, 5 and 10 epochs (-1.59 [-3.21, -0.17], -1.59 [-3.09, -0.26], -1.57 [-3.02, -0.21]), the
   override rule at 5 epochs (-1.17 [-2.81, -0.02]) and successive halving started at 3 (-1.49
   [-3.05, -0.05]; with factor 3, -1.64 [-3.25, -0.26]) have lower regret than static, and every
   other NLP row, including all at 1 and 2 epochs, has an interval that includes zero. On
   StudentBERT only successive halving started at 1 epoch is clearly lower (-0.0006 [-0.0011,
   -0.0001]); three intervals end at a printed -0.0000 (successive halving with factor 3 started at
   1, the override rule at 5 epochs, full fine-tuning), and every early-leader interval includes or
   touches zero. On Quick-Tune the early leader and the override rule are lower from 2 epochs on but
   not at 1 epoch (-6.98 [-20.84, 7.47] and -8.12 [-21.72, 6.17]), and there the methods read the
   same runs that define the outcome (12.27, 12.30).

6. Quick-Tune compute in 12.27 to 12.30. Each model's curve is the median over its complete runs (at
   least 3; median 10 per included pair, 12.26), while its compute is the median of one run's time
   per epoch (analysis/regret_compute.py lines 267 to 271). The Quick-Tune methods are therefore
   charged for one run per model while their curves summarize several, which understates their
   compute relative to the information they use. No number changes; this is a limitation of the
   Quick-Tune fine-tuning compute in 12.27 to 12.30.

7. 12.30, the StudentBERT floor. The floor chooses by one seed's best validation score
   (analysis/noise_floor.py lines 80 to 81), and that seed's test AUC is one of the six averaged
   into the gold (lines 122 to 123 check each decision's outcome against the 6-seed mean; 12.30
   lists the same six seeds, 1, 2, 3, 4, 5 and 42, for the spread and for the seed oracle). The
   choosing seed thus also enters the outcome, which biases the StudentBERT floor downward
   (optimistic); the NLP floor is measured against the published outcome, which our runs do not
   enter. Separately, "The static choice's excess over the floor (0.0010 AUC, 1.65 points) is larger
   than the floor itself (0.0003, 0.93)" compares point estimates: the excess intervals [0.0000,
   0.0020] and [0.16, 3.21] contain 0.0003 and 0.93.

8. 12.27, the design order. "docs/regret_compute_design.md was committed before the script existed"
   should read "before the script was committed": the design is commit ef198fe (2026-11-16 18:16:56)
   and the script, 441 lines with 67 lines of tests, commit 935ce90 seven minutes later (18:24:04).
   12.27 already states that "the script was test-run on the StudentBERT scores with stand-in costs
   while it was written".

_Read: no number in 12.24 to 12.30 changes. Items 3, 5 and 7 narrow three readings to what the
intervals show: on StudentBERT no early-leader difference from the static choice excludes zero as
printed, longer budgets are not shown to hurt, and the static choice's excess over the seed floor is
not shown to exceed the floor. Item 4 marks StudentBERT's operating point as in-sample; items 6 and
7 add two limitations (Quick-Tune compute is charged for one run, the StudentBERT floor is
optimistic); items 1, 2 and 8 correct statements of fact. What stands: on NLP the early leader at 3,
5 and 10 epochs, the override rule at 5 and successive halving at its largest setting have lower
regret than the static choice with intervals that exclude zero, and on StudentBERT successive
halving started at 1 epoch does._
### 12.34 Prior-informed successive halving: compute saved at matched regret and regret at matched compute (analysis/prior_informed_halving.py, commit 1c3446e, job 12739841)

Task: Prof. Hazra (2026-11-24, after a prior-work check and before drafting Paper C) asked for a
prior-informed successive-halving test at matched regret and compute, that is, how much fine-tuning
compute the transferability score saves; on 2026-11-25 she asked for compute saved at matched regret
and regret at matched compute, both with paired confidence intervals (her wording paraphrased).
Design: context/designs/prior_informed_halving_design.md (written 2026-11-24, md5
15972f6a2577988f30f2ea51ad74252d; the variants U, I0, I1a, I1b, I2 and I3, rungs, accounting and
read-outs) and its amendment 1 (written 2026-11-26, md5 58b7f385228052ccc8ead06b8c8197c5; the
intervals for compute saved at matched regret, with the match redone in each resample), both written
before any real-data run and kept outside the repository at Harry's request (2026-11-24), so no
commit documents their dates: the analysis is designed before the run, not pre-specified; the
design's docs/noise_floor_design.md means context/designs/noise_floor_design.md. Runs: the first
real-data job (12285002, code 47b36cc) aborted at the reproduction check before any result, and
commit 45fdb7f made the script sum the fine-tune cost in candidate order, as regret_compute does.
The first completed run (job 12286693, code 45fdb7f, report af4c9d421b7aa016e511037fbb99c74c) ranked
H-score among all candidates in I2, not among the survivors as the design reads; a code audit found
this before that report was downloaded (note of 2026-12-01), and commit bc69195 fixed it and made
U's zero-regret count an expected count over the random orders
(context/designs/prior_informed_halving_note_2026-12-01.md, md5 572dab6ab7811ee609789d7ec640c878).
Its rerun r2 (job 12292893, report c91e701a0a59d759daf3a9d73503b689, table
5a9ce3dccc911e96524e3c2cc692d9c9) differs from the first completed run only in the I2 rows, the
zero-regret column (U's values; one decimal throughout), a note defining that column and the Files
line. The 2026-12-18 code audit found that the percentile's upper index is off by one when resamples
drop; commit 76ae079 changed pct in analysis/prior_informed_halving.py (lines 183 to 188) to the
equal-tail index xs[n - 1 - int(0.025 n)], the formula of analysis/intervals.py equal_tail. A
2026-12-19 check found that r2 dropped resamples in 132 of its 203 percentile calls (none kept in
8), and in 116 of them the kept count is not a multiple of 40, where the old index int(0.975 n) - 1
is one below the equal-tail index. The run recorded here, r3 (job 12739841, commit 1c3446e,
prior_informed_halving.py 9e8f31704210e0ef6bf2e8fe6c171200, the r2 arguments with a new --out;
d42f28f, an output guard, and 76ae079 are the script's only changes since r2), writes the same table
as r2; its report differs from r2's in 13 lines: the Inputs line (adds selective_trust.py), the
Files line and 16 interval upper ends in 11 table rows, all higher; no point value, lower end or
exclusion of zero changes. The r3 interval index is a post hoc correction made after r2's results
were known; it moves only upper ends. The report's sentence that the script was not run on real data
before this run is fixed text in the script and is true of none of the three reports. Offline replay
of recorded curves; descriptive.

Files (md5): prior_informed_halving.py 9e8f31704210e0ef6bf2e8fe6c171200,
test_prior_informed_halving.py f1631d368b632887fdc4abcd836e8a8a, noise_floor.py
fcc5c16b485fc061a04ff43599851224, selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0,
regret_compute.py fd4288700ffd9af74fe92911371935ae, nlp_budget_extension.py
39d08a0959e4f99f5c01510912b2b840, trajectories.tsv e93329cbc69ae8a3af843c544d43793b,
reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl
268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49,
tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl
f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0,
tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl
bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579,
p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv
9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e,
task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl
34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea,
extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e, prior_informed_halving_r3_report.md
58c6ea7833538d026259e1f9b4d1f1d9, prior_informed_halving_r3.tsv 5a9ce3dccc911e96524e3c2cc692d9c9,
pih_r3_12739841.log 6f0e52c567e0d7b7d91565cbd4facb4a. The design files are outside the repository
and are cited, not pinned: context/designs/prior_informed_halving_design.md
15972f6a2577988f30f2ea51ad74252d, context/designs/prior_informed_halving_amendment_1.md
58b7f385228052ccc8ead06b8c8197c5, context/designs/prior_informed_halving_note_2026-12-01.md
572dab6ab7811ee609789d7ec640c878.

Check lines, verbatim from the run log:

- `checks: 12.27 rows reproduced, halving reproduced, 10-epoch runs match their recorded runs, Quick-Tune medians reproduced`
- `wrote prior_informed_halving_r3.tsv and prior_informed_halving_r3_report.md md5 58c6ea7833538d026259e1f9b4d1f1d9`

Report as written by analysis/prior_informed_halving.py (headings lowered two levels):


Evidence classes: the variants, rungs, accounting and read-outs follow a design written on 2026-11-24 before this script, kept outside the repository at Harry's request, so no commit documents its date; the intervals for compute saved at matched regret come from its amendment 1, written on 2026-11-26 after Prof. Hazra asked for paired intervals and before this script ran on real data, also kept outside the repository; the read-outs are descriptive. Successive halving at the 12.27 rungs (I0) was known before and is reproduced here decision by decision. U averages each decision over random candidate orders; the informed variants pay the frozen scoring time (off the axis on Quick-Tune, as in 12.27). Regret is against each domain's outcome; normalized by a random candidate's mean regret; 95% cluster bootstrap over targets or tasks (10,000 resamples, random.Random(0)). Offline replay of recorded curves, not new training. The script was not run on real data before this run; its tests use synthetic data.

Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e. Design files: selective_trust_design.md f63bfdc6bc0df97a97fb2fc97ef0eddd, selective_trust_amendment_1.md de8a55b63b442dd2d1f28bb7bb2c1c9e, selective_trust_amendment_2.md e8c9ae36be77cfb3fd887b1a6f0a82f2, nlp_budget_extension_design.md d82d64f47e3d23f35a94316446a0041b. Code: noise_floor.py fcc5c16b485fc061a04ff43599851224, selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, regret_compute.py fd4288700ffd9af74fe92911371935ae. NLP 10-epoch runs: 630 (manifest md5 b9301dfc082b1e045459546c26521f56). Random orders per decision: 1000.

Checks passed: the recorded decisions reproduce every RESULTS.md 12.27 "warning, abstain" row; the halving here equals regret_compute's halving for every decision, rung schedule and factor; the 10-epoch runs match their recorded runs; the Quick-Tune run medians reproduce the 12.27 curves.

#### studentbert (test AUC)

21 decisions, 36 configurations (6 variants: U uninformed (random order); I0 tie-break only; I1a prune to ceil(n/2); I1b prune to ceil(n/4); I2 prior in the ranking; I3 protected pick).

Zero regret counts decisions whose pick has zero regret; for U it is the expected count over the random orders (each decision adds its share of zero-regret orders).

| variant | factor | rungs | compute (GPU-h) | regret [95% CI] | normalized | zero regret | excess over the noise floor [95% CI] | frontier |
|---|---|---|---|---|---|---|---|---|
| U | 2 | start 1 | 0.078 | 0.0007 [0.0002, 0.0013] | 0.091 | 13.0 | 0.0004 [-0.0002, 0.0011] |  |
| U | 2 | start 2 | 0.157 | 0.0007 [0.0001, 0.0015] | 0.099 | 14.5 | 0.0005 [-0.0002, 0.0013] |  |
| U | 2 | start 5 | 0.394 | 0.0013 [0.0004, 0.0024] | 0.174 | 9.0 | 0.0011 [0.0002, 0.0022] |  |
| U | 3 | start 1 | 0.068 | 0.0008 [0.0001, 0.0018] | 0.109 | 14.5 | 0.0006 [-0.0004, 0.0017] |  |
| U | 3 | start 2 | 0.138 | 0.0014 [0.0002, 0.0034] | 0.186 | 11.0 | 0.0012 [-0.0001, 0.0032] |  |
| U | 3 | start 5 | 0.344 | 0.0009 [0.0004, 0.0014] | 0.119 | 11.0 | 0.0006 [0.0001, 0.0013] |  |
| I0 | 2 | start 1 | 0.085 | 0.0007 [0.0002, 0.0013] | 0.091 | 13.0 | 0.0004 [-0.0002, 0.0011] |  |
| I0 | 2 | start 2 | 0.165 | 0.0007 [0.0001, 0.0015] | 0.098 | 15.0 | 0.0005 [-0.0002, 0.0013] |  |
| I0 | 2 | start 5 | 0.402 | 0.0013 [0.0004, 0.0024] | 0.174 | 9.0 | 0.0011 [0.0002, 0.0022] |  |
| I0 | 3 | start 1 | 0.076 | 0.0008 [0.0000, 0.0018] | 0.108 | 15.0 | 0.0006 [-0.0004, 0.0017] |  |
| I0 | 3 | start 2 | 0.146 | 0.0014 [0.0002, 0.0034] | 0.186 | 11.0 | 0.0012 [-0.0001, 0.0032] |  |
| I0 | 3 | start 5 | 0.351 | 0.0009 [0.0004, 0.0014] | 0.119 | 11.0 | 0.0006 [0.0001, 0.0013] |  |
| I1a | 2 | start 1 | 0.037 | 0.0013 [0.0002, 0.0029] | 0.178 | 11.0 | 0.0011 [-0.0002, 0.0027] |  |
| I1a | 2 | start 2 | 0.065 | 0.0011 [0.0002, 0.0025] | 0.143 | 12.0 | 0.0008 [-0.0001, 0.0024] |  |
| I1a | 2 | start 5 | 0.152 | 0.0014 [0.0003, 0.0027] | 0.187 | 14.0 | 0.0012 [-0.0000, 0.0026] |  |
| I1a | 3 | start 1 | 0.046 | 0.0007 [0.0000, 0.0016] | 0.096 | 15.0 | 0.0005 [-0.0004, 0.0015] | yes |
| I1a | 3 | start 2 | 0.085 | 0.0013 [0.0002, 0.0033] | 0.177 | 11.0 | 0.0011 [-0.0001, 0.0031] |  |
| I1a | 3 | start 5 | 0.200 | 0.0010 [0.0004, 0.0016] | 0.132 | 11.0 | 0.0007 [0.0001, 0.0014] |  |
| I1b | 2 | start 1 | 0.017 | 0.0015 [0.0006, 0.0023] | 0.196 | 10.0 | 0.0012 [0.0003, 0.0022] | yes |
| I1b | 2 | start 2 | 0.027 | 0.0013 [0.0002, 0.0032] | 0.172 | 13.0 | 0.0010 [-0.0002, 0.0031] | yes |
| I1b | 2 | start 5 | 0.056 | 0.0007 [0.0000, 0.0016] | 0.087 | 18.0 | 0.0004 [-0.0004, 0.0015] | yes |
| I1b | 3 | start 1 | 0.017 | 0.0015 [0.0006, 0.0023] | 0.196 | 10.0 | 0.0012 [0.0003, 0.0022] | yes |
| I1b | 3 | start 2 | 0.027 | 0.0013 [0.0002, 0.0032] | 0.172 | 13.0 | 0.0010 [-0.0002, 0.0031] | yes |
| I1b | 3 | start 5 | 0.056 | 0.0007 [0.0000, 0.0016] | 0.087 | 18.0 | 0.0004 [-0.0004, 0.0015] | yes |
| I2 | 2 | start 1 | 0.086 | 0.0012 [0.0002, 0.0023] | 0.164 | 11.0 | 0.0010 [0.0000, 0.0020] |  |
| I2 | 2 | start 2 | 0.165 | 0.0012 [0.0002, 0.0023] | 0.164 | 11.0 | 0.0010 [0.0000, 0.0020] |  |
| I2 | 2 | start 5 | 0.399 | 0.0012 [0.0002, 0.0023] | 0.164 | 11.0 | 0.0010 [0.0000, 0.0020] |  |
| I2 | 3 | start 1 | 0.076 | 0.0007 [0.0001, 0.0016] | 0.099 | 12.0 | 0.0005 [-0.0000, 0.0014] |  |
| I2 | 3 | start 2 | 0.146 | 0.0013 [0.0003, 0.0023] | 0.169 | 9.0 | 0.0010 [0.0001, 0.0021] |  |
| I2 | 3 | start 5 | 0.354 | 0.0013 [0.0004, 0.0023] | 0.177 | 10.0 | 0.0011 [0.0002, 0.0021] |  |
| I3 | 2 | start 1 | 0.086 | 0.0007 [0.0002, 0.0013] | 0.091 | 13.0 | 0.0004 [-0.0002, 0.0011] |  |
| I3 | 2 | start 2 | 0.165 | 0.0005 [0.0000, 0.0013] | 0.064 | 16.0 | 0.0002 [-0.0002, 0.0010] | yes |
| I3 | 2 | start 5 | 0.404 | 0.0012 [0.0004, 0.0024] | 0.165 | 9.0 | 0.0010 [0.0002, 0.0022] |  |
| I3 | 3 | start 1 | 0.076 | 0.0008 [0.0000, 0.0018] | 0.109 | 16.0 | 0.0006 [-0.0004, 0.0017] |  |
| I3 | 3 | start 2 | 0.146 | 0.0012 [0.0002, 0.0026] | 0.153 | 12.0 | 0.0009 [-0.0001, 0.0025] |  |
| I3 | 3 | start 5 | 0.352 | 0.0009 [0.0004, 0.0014] | 0.119 | 11.0 | 0.0006 [0.0001, 0.0013] |  |

Regret at matched compute (each informed configuration against the U configuration at the nearest compute, ties to the lower; difference informed minus U, paired over decisions):

| variant | factor | rungs | compute | U at nearest compute | U compute | regret difference [95% CI] |
|---|---|---|---|---|---|---|
| I0 | 2 | start 1 | 0.085 | factor 2, start 1 | 0.078 | 0.0000 [0.0000, 0.0000] |
| I0 | 2 | start 2 | 0.165 | factor 2, start 2 | 0.157 | -0.0000 [-0.0000, 0.0000] |
| I0 | 2 | start 5 | 0.402 | factor 2, start 5 | 0.394 | 0.0000 [0.0000, 0.0000] |
| I0 | 3 | start 1 | 0.076 | factor 2, start 1 | 0.078 | 0.0001 [-0.0003, 0.0007] |
| I0 | 3 | start 2 | 0.146 | factor 3, start 2 | 0.138 | 0.0000 [0.0000, 0.0000] |
| I0 | 3 | start 5 | 0.351 | factor 3, start 5 | 0.344 | 0.0000 [0.0000, 0.0000] |
| I1a | 2 | start 1 | 0.037 | factor 3, start 1 | 0.068 | 0.0005 [0.0001, 0.0010] |
| I1a | 2 | start 2 | 0.065 | factor 3, start 1 | 0.068 | 0.0003 [-0.0003, 0.0009] |
| I1a | 2 | start 5 | 0.152 | factor 2, start 2 | 0.157 | 0.0007 [-0.0010, 0.0025] |
| I1a | 3 | start 1 | 0.046 | factor 3, start 1 | 0.068 | -0.0001 [-0.0007, 0.0004] |
| I1a | 3 | start 2 | 0.085 | factor 2, start 1 | 0.078 | 0.0006 [-0.0004, 0.0023] |
| I1a | 3 | start 5 | 0.200 | factor 2, start 2 | 0.157 | 0.0002 [-0.0010, 0.0014] |
| I1b | 2 | start 1 | 0.017 | factor 3, start 1 | 0.068 | 0.0007 [-0.0001, 0.0015] |
| I1b | 2 | start 2 | 0.027 | factor 3, start 1 | 0.068 | 0.0005 [-0.0003, 0.0016] |
| I1b | 2 | start 5 | 0.056 | factor 3, start 1 | 0.068 | -0.0002 [-0.0005, 0.0000] |
| I1b | 3 | start 1 | 0.017 | factor 3, start 1 | 0.068 | 0.0007 [-0.0001, 0.0015] |
| I1b | 3 | start 2 | 0.027 | factor 3, start 1 | 0.068 | 0.0005 [-0.0003, 0.0016] |
| I1b | 3 | start 5 | 0.056 | factor 3, start 1 | 0.068 | -0.0002 [-0.0005, 0.0000] |
| I2 | 2 | start 1 | 0.086 | factor 2, start 1 | 0.078 | 0.0006 [0.0001, 0.0011] |
| I2 | 2 | start 2 | 0.165 | factor 2, start 2 | 0.157 | 0.0005 [-0.0007, 0.0016] |
| I2 | 2 | start 5 | 0.399 | factor 2, start 5 | 0.394 | -0.0001 [-0.0018, 0.0016] |
| I2 | 3 | start 1 | 0.076 | factor 2, start 1 | 0.078 | 0.0001 [-0.0006, 0.0006] |
| I2 | 3 | start 2 | 0.146 | factor 3, start 2 | 0.138 | -0.0001 [-0.0016, 0.0012] |
| I2 | 3 | start 5 | 0.354 | factor 3, start 5 | 0.344 | 0.0004 [-0.0008, 0.0017] |
| I3 | 2 | start 1 | 0.086 | factor 2, start 1 | 0.078 | 0.0000 [0.0000, 0.0000] |
| I3 | 2 | start 2 | 0.165 | factor 2, start 2 | 0.157 | -0.0003 [-0.0008, 0.0000] |
| I3 | 2 | start 5 | 0.404 | factor 2, start 5 | 0.394 | -0.0001 [-0.0002, 0.0000] |
| I3 | 3 | start 1 | 0.076 | factor 2, start 1 | 0.078 | 0.0001 [-0.0003, 0.0007] |
| I3 | 3 | start 2 | 0.146 | factor 3, start 2 | 0.138 | -0.0003 [-0.0008, 0.0000] |
| I3 | 3 | start 5 | 0.352 | factor 3, start 5 | 0.344 | 0.0000 [0.0000, 0.0000] |

Compute saved at matched regret (for each U configuration, the cheapest configuration of each informed variant with mean regret at most U's; saving is U's compute minus that configuration's; intervals from amendment 1: the match is redone in each of the 10,000 resamples, percentiles over the resamples with a match; the regret difference is the matched configuration minus U, paired over decisions; 30 pairs):

| U configuration | U compute | U regret | variant | cheapest matching configuration | its compute | saving (GPU-h) [95% CI] | share of U's compute [95% CI] | resamples without a match | regret difference [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| factor 2, start 1 | 0.078 | 0.0007 | I0 | factor 2, start 1 | 0.085 | -0.008 [-0.010, 0.009] | -0.098 [-0.215, 0.057] | 0 | 0.0000 [0.0000, 0.0000] |
| factor 2, start 1 | 0.078 | 0.0007 | I1a | none | n/a | n/a [-0.170, 0.073] | n/a [-1.552, 0.548] | 1875 | n/a |
| factor 2, start 1 | 0.078 | 0.0007 | I1b | factor 2, start 5 | 0.056 | 0.021 [0.004, 0.114] | 0.274 [0.156, 0.684] | 4190 | -0.0000 [-0.0005, 0.0007] |
| factor 2, start 1 | 0.078 | 0.0007 | I2 | none | n/a | n/a [-0.002, 0.010] | n/a [-0.086, 0.061] | 5892 | n/a |
| factor 2, start 1 | 0.078 | 0.0007 | I3 | factor 2, start 1 | 0.086 | -0.008 [-0.010, 0.009] | -0.100 [-0.222, 0.057] | 0 | 0.0000 [0.0000, 0.0000] |
| factor 2, start 2 | 0.157 | 0.0007 | I0 | factor 2, start 1 | 0.085 | 0.071 [-0.010, 0.168] | 0.455 [-0.096, 0.534] | 0 | -0.0001 [-0.0010, 0.0008] |
| factor 2, start 2 | 0.157 | 0.0007 | I1a | factor 3, start 1 | 0.046 | 0.111 [-0.041, 0.251] | 0.706 [-0.240, 0.783] | 2991 | -0.0000 [-0.0011, 0.0012] |
| factor 2, start 2 | 0.157 | 0.0007 | I1b | factor 2, start 5 | 0.056 | 0.100 [0.028, 0.284] | 0.640 [0.578, 0.904] | 4257 | -0.0001 [-0.0011, 0.0008] |
| factor 2, start 2 | 0.157 | 0.0007 | I2 | factor 3, start 1 | 0.076 | 0.081 [0.019, 0.177] | 0.516 [0.450, 0.536] | 4825 | -0.0000 [-0.0012, 0.0012] |
| factor 2, start 2 | 0.157 | 0.0007 | I3 | factor 2, start 1 | 0.086 | 0.071 [-0.010, 0.168] | 0.454 [-0.100, 0.534] | 0 | -0.0001 [-0.0010, 0.0008] |
| factor 2, start 5 | 0.394 | 0.0013 | I0 | factor 3, start 1 | 0.076 | 0.319 [0.010, 0.681] | 0.808 [0.088, 0.815] | 0 | -0.0005 [-0.0021, 0.0011] |
| factor 2, start 5 | 0.394 | 0.0013 | I1a | factor 3, start 1 | 0.046 | 0.348 [0.066, 0.767] | 0.883 [0.500, 0.914] | 642 | -0.0006 [-0.0021, 0.0008] |
| factor 2, start 5 | 0.394 | 0.0013 | I1b | factor 2, start 2 | 0.027 | 0.367 [0.112, 0.815] | 0.931 [0.834, 0.962] | 2095 | -0.0000 [-0.0021, 0.0026] |
| factor 2, start 5 | 0.394 | 0.0013 | I2 | factor 3, start 1 | 0.076 | 0.318 [0.105, 0.690] | 0.807 [0.784, 0.815] | 2147 | -0.0006 [-0.0020, 0.0006] |
| factor 2, start 5 | 0.394 | 0.0013 | I3 | factor 3, start 1 | 0.076 | 0.318 [0.036, 0.682] | 0.808 [0.110, 0.815] | 0 | -0.0005 [-0.0021, 0.0012] |
| factor 3, start 1 | 0.068 | 0.0008 | I0 | factor 3, start 1 | 0.076 | -0.008 [-0.011, -0.005] | -0.113 [-0.254, -0.074] | 0 | -0.0000 [-0.0000, 0.0000] |
| factor 3, start 1 | 0.068 | 0.0008 | I1a | factor 3, start 1 | 0.046 | 0.022 [-0.069, 0.052] | 0.322 [-1.381, 0.368] | 1240 | -0.0001 [-0.0007, 0.0004] |
| factor 3, start 1 | 0.068 | 0.0008 | I1b | factor 2, start 5 | 0.056 | 0.011 [0.001, 0.086] | 0.169 [0.027, 0.753] | 216 | -0.0002 [-0.0005, 0.0000] |
| factor 3, start 1 | 0.068 | 0.0008 | I2 | factor 3, start 1 | 0.076 | -0.008 [-0.011, -0.004] | -0.117 [-0.249, -0.075] | 4867 | -0.0001 [-0.0013, 0.0009] |
| factor 3, start 1 | 0.068 | 0.0008 | I3 | factor 3, start 1 | 0.076 | -0.008 [-0.028, -0.005] | -0.115 [-0.382, -0.077] | 40 | -0.0000 [-0.0000, 0.0000] |
| factor 3, start 2 | 0.138 | 0.0014 | I0 | factor 3, start 1 | 0.076 | 0.062 [-0.009, 0.139] | 0.451 [-0.103, 0.473] | 0 | -0.0006 [-0.0018, 0.0005] |
| factor 3, start 2 | 0.138 | 0.0014 | I1a | factor 2, start 1 | 0.037 | 0.101 [0.021, 0.223] | 0.735 [0.523, 0.758] | 1294 | -0.0001 [-0.0010, 0.0010] |
| factor 3, start 2 | 0.138 | 0.0014 | I1b | factor 2, start 2 | 0.027 | 0.111 [0.024, 0.257] | 0.803 [0.522, 0.894] | 497 | -0.0001 [-0.0007, 0.0004] |
| factor 3, start 2 | 0.138 | 0.0014 | I2 | factor 3, start 1 | 0.076 | 0.062 [0.014, 0.143] | 0.449 [0.374, 0.472] | 2961 | -0.0007 [-0.0031, 0.0012] |
| factor 3, start 2 | 0.138 | 0.0014 | I3 | factor 3, start 1 | 0.076 | 0.062 [-0.009, 0.139] | 0.450 [-0.103, 0.472] | 0 | -0.0006 [-0.0018, 0.0005] |
| factor 3, start 5 | 0.344 | 0.0009 | I0 | factor 3, start 1 | 0.076 | 0.268 [-0.008, 0.570] | 0.780 [-0.047, 0.788] | 0 | -0.0001 [-0.0012, 0.0012] |
| factor 3, start 5 | 0.344 | 0.0009 | I1a | factor 3, start 1 | 0.046 | 0.297 [0.049, 0.663] | 0.866 [0.427, 0.901] | 2046 | -0.0002 [-0.0012, 0.0009] |
| factor 3, start 5 | 0.344 | 0.0009 | I1b | factor 2, start 5 | 0.056 | 0.287 [0.094, 0.686] | 0.836 [0.808, 0.954] | 3128 | -0.0002 [-0.0013, 0.0011] |
| factor 3, start 5 | 0.344 | 0.0009 | I2 | factor 3, start 1 | 0.076 | 0.268 [0.089, 0.590] | 0.779 [0.754, 0.788] | 3779 | -0.0002 [-0.0011, 0.0007] |
| factor 3, start 5 | 0.344 | 0.0009 | I3 | factor 3, start 1 | 0.076 | 0.268 [-0.008, 0.570] | 0.779 [-0.037, 0.788] | 0 | -0.0001 [-0.0012, 0.0013] |

The static H-score choice (0.0012): the cheapest U configuration with mean regret at most this is factor 3, start 1 at 0.068 GPU-h per decision (0.0008; 95% CI of that compute with the match redone in each resample [0.019, 0.144], no match in 65 of 10,000 resamples).

#### nlp (points)

90 decisions, 48 configurations (6 variants: U uninformed (random order); I0 tie-break only; I1a prune to ceil(n/2); I1b prune to ceil(n/4); I2 prior in the ranking; I3 protected pick).

Zero regret counts decisions whose pick has zero regret; for U it is the expected count over the random orders (each decision adds its share of zero-regret orders).

| variant | factor | rungs | compute (GPU-h) | regret [95% CI] | normalized | zero regret | excess over the noise floor [95% CI] | frontier |
|---|---|---|---|---|---|---|---|---|
| U | 2 | rungs 1,2,3 | 0.158 | 1.37 [0.43, 2.99] | 0.408 | 44.0 | 0.44 [-0.22, 1.13] | yes |
| U | 2 | start 1 | 0.183 | 1.45 [0.43, 2.99] | 0.431 | 39.0 | 0.52 [-0.15, 1.18] |  |
| U | 2 | start 2 | 0.364 | 1.35 [0.35, 3.00] | 0.402 | 46.5 | 0.42 [-0.09, 1.08] |  |
| U | 2 | start 3 | 0.498 | 1.09 [0.44, 2.07] | 0.324 | 43.3 | 0.16 [-0.01, 0.29] |  |
| U | 3 | rungs 1,2 (of 1,2,3) | 0.122 | 1.56 [0.49, 3.40] | 0.465 | 40.0 | 0.63 [-0.10, 1.49] | yes |
| U | 3 | start 1 | 0.158 | 1.28 [0.38, 2.80] | 0.382 | 40.5 | 0.35 [-0.18, 0.94] | yes |
| U | 3 | start 2 | 0.315 | 1.32 [0.44, 2.68] | 0.393 | 40.5 | 0.39 [-0.10, 0.87] |  |
| U | 3 | start 3 | 0.472 | 0.94 [0.29, 1.87] | 0.279 | 50.0 | 0.00 [-0.31, 0.33] | yes |
| I0 | 2 | rungs 1,2,3 | 0.188 | 1.35 [0.41, 2.97] | 0.402 | 45.0 | 0.42 [-0.23, 1.10] |  |
| I0 | 2 | start 1 | 0.212 | 1.43 [0.39, 3.00] | 0.426 | 41.0 | 0.50 [-0.19, 1.19] |  |
| I0 | 2 | start 2 | 0.393 | 1.34 [0.35, 2.97] | 0.399 | 47.0 | 0.41 [-0.09, 1.05] |  |
| I0 | 2 | start 3 | 0.527 | 1.10 [0.44, 2.05] | 0.327 | 43.0 | 0.16 [0.04, 0.29] |  |
| I0 | 3 | rungs 1,2 (of 1,2,3) | 0.151 | 1.56 [0.49, 3.40] | 0.465 | 41.0 | 0.63 [-0.10, 1.49] | yes |
| I0 | 3 | start 1 | 0.188 | 1.28 [0.38, 2.77] | 0.381 | 41.0 | 0.35 [-0.15, 0.91] | yes |
| I0 | 3 | start 2 | 0.344 | 1.32 [0.44, 2.68] | 0.392 | 41.0 | 0.38 [-0.10, 0.87] |  |
| I0 | 3 | start 3 | 0.502 | 0.95 [0.27, 1.98] | 0.282 | 52.0 | 0.02 [-0.31, 0.30] |  |
| I1a | 2 | rungs 1,2,3 | 0.103 | 1.80 [0.47, 3.63] | 0.536 | 45.0 | 0.87 [-0.12, 1.86] | yes |
| I1a | 2 | start 1 | 0.103 | 1.80 [0.47, 3.63] | 0.536 | 45.0 | 0.87 [-0.12, 1.86] | yes |
| I1a | 2 | start 2 | 0.176 | 1.65 [0.60, 3.01] | 0.492 | 40.0 | 0.72 [0.01, 1.48] |  |
| I1a | 2 | start 3 | 0.251 | 1.37 [0.68, 2.18] | 0.408 | 44.0 | 0.44 [-0.04, 1.09] |  |
| I1a | 3 | rungs 1,2 (of 1,2,3) | 0.103 | 1.80 [0.47, 3.63] | 0.536 | 45.0 | 0.87 [-0.12, 1.86] | yes |
| I1a | 3 | start 1 | 0.127 | 1.61 [0.47, 3.09] | 0.477 | 44.0 | 0.67 [-0.12, 1.50] |  |
| I1a | 3 | start 2 | 0.226 | 1.66 [0.65, 2.93] | 0.493 | 40.0 | 0.72 [0.09, 1.46] |  |
| I1a | 3 | start 3 | 0.326 | 1.49 [0.60, 2.62] | 0.443 | 45.0 | 0.56 [-0.06, 1.28] |  |
| I1b | 2 | rungs 1,2,3 | 0.054 | 2.54 [0.88, 4.29] | 0.755 | 33.0 | 1.60 [0.34, 2.86] | yes |
| I1b | 2 | start 1 | 0.054 | 2.54 [0.88, 4.29] | 0.755 | 33.0 | 1.60 [0.34, 2.86] | yes |
| I1b | 2 | start 2 | 0.079 | 2.51 [0.90, 4.33] | 0.747 | 31.0 | 1.58 [0.35, 2.81] | yes |
| I1b | 2 | start 3 | 0.104 | 2.51 [1.03, 4.13] | 0.746 | 30.0 | 1.57 [0.53, 2.62] |  |
| I1b | 3 | rungs 1,2 (of 1,2,3) | 0.054 | 2.54 [0.88, 4.29] | 0.755 | 33.0 | 1.60 [0.34, 2.86] | yes |
| I1b | 3 | start 1 | 0.054 | 2.54 [0.88, 4.29] | 0.755 | 33.0 | 1.60 [0.34, 2.86] | yes |
| I1b | 3 | start 2 | 0.079 | 2.51 [0.90, 4.33] | 0.747 | 31.0 | 1.58 [0.35, 2.81] | yes |
| I1b | 3 | start 3 | 0.104 | 2.51 [1.03, 4.13] | 0.746 | 30.0 | 1.57 [0.53, 2.62] |  |
| I2 | 2 | rungs 1,2,3 | 0.188 | 2.76 [1.14, 4.25] | 0.822 | 28.0 | 1.83 [0.33, 3.33] |  |
| I2 | 2 | start 1 | 0.212 | 2.76 [1.14, 4.25] | 0.822 | 28.0 | 1.83 [0.33, 3.33] |  |
| I2 | 2 | start 2 | 0.394 | 2.72 [1.10, 4.17] | 0.809 | 29.0 | 1.79 [0.29, 3.29] |  |
| I2 | 2 | start 3 | 0.527 | 2.70 [1.08, 4.13] | 0.803 | 30.0 | 1.77 [0.27, 3.26] |  |
| I2 | 3 | rungs 1,2 (of 1,2,3) | 0.151 | 2.55 [1.00, 4.10] | 0.759 | 33.0 | 1.62 [0.37, 2.86] |  |
| I2 | 3 | start 1 | 0.187 | 2.55 [1.09, 3.98] | 0.759 | 34.0 | 1.62 [0.50, 2.74] |  |
| I2 | 3 | start 2 | 0.344 | 2.60 [1.10, 4.14] | 0.773 | 30.0 | 1.66 [0.54, 2.79] |  |
| I2 | 3 | start 3 | 0.502 | 2.27 [0.91, 3.53] | 0.676 | 38.0 | 1.34 [0.30, 2.38] |  |
| I3 | 2 | rungs 1,2,3 | 0.191 | 1.36 [0.44, 2.91] | 0.403 | 44.0 | 0.42 [-0.16, 1.06] |  |
| I3 | 2 | start 1 | 0.217 | 1.46 [0.41, 3.00] | 0.433 | 40.0 | 0.52 [-0.14, 1.19] |  |
| I3 | 2 | start 2 | 0.404 | 1.27 [0.38, 2.67] | 0.377 | 49.0 | 0.33 [-0.09, 0.78] |  |
| I3 | 2 | start 3 | 0.534 | 1.03 [0.44, 1.83] | 0.306 | 44.0 | 0.09 [-0.13, 0.29] |  |
| I3 | 3 | rungs 1,2 (of 1,2,3) | 0.166 | 1.52 [0.44, 3.29] | 0.451 | 43.0 | 0.58 [-0.11, 1.40] |  |
| I3 | 3 | start 1 | 0.198 | 1.30 [0.39, 2.79] | 0.386 | 42.0 | 0.36 [-0.10, 0.90] |  |
| I3 | 3 | start 2 | 0.367 | 1.22 [0.45, 2.32] | 0.364 | 43.0 | 0.29 [-0.05, 0.63] | yes |
| I3 | 3 | start 3 | 0.528 | 0.87 [0.27, 1.75] | 0.260 | 53.0 | -0.06 [-0.36, 0.25] | yes |

Regret at matched compute (each informed configuration against the U configuration at the nearest compute, ties to the lower; difference informed minus U, paired over decisions):

| variant | factor | rungs | compute | U at nearest compute | U compute | regret difference [95% CI] |
|---|---|---|---|---|---|---|
| I0 | 2 | rungs 1,2,3 | 0.188 | factor 2, start 1 | 0.183 | -0.10 [-0.34, 0.06] |
| I0 | 2 | start 1 | 0.212 | factor 2, start 1 | 0.183 | -0.02 [-0.05, 0.00] |
| I0 | 2 | start 2 | 0.393 | factor 2, start 2 | 0.364 | -0.01 [-0.03, 0.00] |
| I0 | 2 | start 3 | 0.527 | factor 2, start 3 | 0.498 | 0.01 [-0.05, 0.08] |
| I0 | 3 | rungs 1,2 (of 1,2,3) | 0.151 | factor 2, rungs 1,2,3 | 0.158 | 0.19 [0.02, 0.42] |
| I0 | 3 | start 1 | 0.188 | factor 2, start 1 | 0.183 | -0.17 [-0.43, 0.03] |
| I0 | 3 | start 2 | 0.344 | factor 2, start 2 | 0.364 | -0.03 [-0.33, 0.21] |
| I0 | 3 | start 3 | 0.502 | factor 2, start 3 | 0.498 | -0.14 [-0.29, 0.02] |
| I1a | 2 | rungs 1,2,3 | 0.103 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.24 [-0.11, 0.67] |
| I1a | 2 | start 1 | 0.103 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.24 [-0.11, 0.67] |
| I1a | 2 | start 2 | 0.176 | factor 2, start 1 | 0.183 | 0.20 [-0.06, 0.48] |
| I1a | 2 | start 3 | 0.251 | factor 3, start 2 | 0.315 | 0.05 [-0.66, 0.58] |
| I1a | 3 | rungs 1,2 (of 1,2,3) | 0.103 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.24 [-0.11, 0.67] |
| I1a | 3 | start 1 | 0.127 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.04 [-0.47, 0.59] |
| I1a | 3 | start 2 | 0.226 | factor 2, start 1 | 0.183 | 0.21 [-0.09, 0.48] |
| I1a | 3 | start 3 | 0.326 | factor 3, start 2 | 0.315 | 0.17 [-0.33, 0.69] |
| I1b | 2 | rungs 1,2,3 | 0.054 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.98 [0.05, 2.02] |
| I1b | 2 | start 1 | 0.054 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.98 [0.05, 2.02] |
| I1b | 2 | start 2 | 0.079 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.95 [0.16, 1.95] |
| I1b | 2 | start 3 | 0.104 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.95 [0.17, 1.92] |
| I1b | 3 | rungs 1,2 (of 1,2,3) | 0.054 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.98 [0.05, 2.02] |
| I1b | 3 | start 1 | 0.054 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.98 [0.05, 2.02] |
| I1b | 3 | start 2 | 0.079 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.95 [0.16, 1.95] |
| I1b | 3 | start 3 | 0.104 | factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 0.95 [0.17, 1.92] |
| I2 | 2 | rungs 1,2,3 | 0.188 | factor 2, start 1 | 0.183 | 1.31 [-0.01, 2.87] |
| I2 | 2 | start 1 | 0.212 | factor 2, start 1 | 0.183 | 1.31 [-0.01, 2.87] |
| I2 | 2 | start 2 | 0.394 | factor 2, start 2 | 0.364 | 1.37 [-0.21, 3.07] |
| I2 | 2 | start 3 | 0.527 | factor 2, start 3 | 0.498 | 1.61 [0.19, 3.07] |
| I2 | 3 | rungs 1,2 (of 1,2,3) | 0.151 | factor 2, rungs 1,2,3 | 0.158 | 1.18 [0.12, 2.51] |
| I2 | 3 | start 1 | 0.187 | factor 2, start 1 | 0.183 | 1.10 [0.27, 2.17] |
| I2 | 3 | start 2 | 0.344 | factor 2, start 2 | 0.364 | 1.25 [0.22, 2.45] |
| I2 | 3 | start 3 | 0.502 | factor 2, start 3 | 0.498 | 1.18 [0.22, 2.15] |
| I3 | 2 | rungs 1,2,3 | 0.191 | factor 2, start 1 | 0.183 | -0.10 [-0.34, 0.06] |
| I3 | 2 | start 1 | 0.217 | factor 2, start 1 | 0.183 | 0.01 [-0.04, 0.06] |
| I3 | 2 | start 2 | 0.404 | factor 2, start 2 | 0.364 | -0.08 [-0.33, 0.08] |
| I3 | 2 | start 3 | 0.534 | factor 2, start 3 | 0.498 | -0.06 [-0.26, 0.08] |
| I3 | 3 | rungs 1,2 (of 1,2,3) | 0.166 | factor 3, start 1 | 0.158 | 0.23 [0.04, 0.49] |
| I3 | 3 | start 1 | 0.198 | factor 2, start 1 | 0.183 | -0.15 [-0.43, 0.09] |
| I3 | 3 | start 2 | 0.367 | factor 2, start 2 | 0.364 | -0.13 [-0.67, 0.23] |
| I3 | 3 | start 3 | 0.528 | factor 2, start 3 | 0.498 | -0.22 [-0.36, -0.04] |

Compute saved at matched regret (for each U configuration, the cheapest configuration of each informed variant with mean regret at most U's; saving is U's compute minus that configuration's; intervals from amendment 1: the match is redone in each of the 10,000 resamples, percentiles over the resamples with a match; the regret difference is the matched configuration minus U, paired over decisions; 40 pairs):

| U configuration | U compute | U regret | variant | cheapest matching configuration | its compute | saving (GPU-h) [95% CI] | share of U's compute [95% CI] | resamples without a match | regret difference [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| factor 2, rungs 1,2,3 | 0.158 | 1.37 | I0 | factor 2, rungs 1,2,3 | 0.188 | -0.029 [-0.038, -0.020] | -0.185 [-0.190, -0.181] | 0 | -0.02 [-0.03, -0.01] |
| factor 2, rungs 1,2,3 | 0.158 | 1.37 | I1a | factor 2, start 3 | 0.251 | -0.092 [-0.102, 0.059] | -0.584 [-0.619, 0.363] | 4542 | -0.00 [-0.91, 0.66] |
| factor 2, rungs 1,2,3 | 0.158 | 1.37 | I1b | none | n/a | n/a [0.062, 0.110] | n/a [0.649, 0.656] | 9903 | n/a |
| factor 2, rungs 1,2,3 | 0.158 | 1.37 | I2 | none | n/a | n/a [-0.326, 0.005] | n/a [-2.326, 0.039] | 9477 | n/a |
| factor 2, rungs 1,2,3 | 0.158 | 1.37 | I3 | factor 2, rungs 1,2,3 | 0.191 | -0.032 [-0.473, -0.009] | -0.204 [-2.335, -0.055] | 94 | -0.02 [-0.08, 0.06] |
| factor 2, start 1 | 0.183 | 1.45 | I0 | factor 2, rungs 1,2,3 | 0.188 | -0.005 [-0.007, 0.041] | -0.026 [-0.036, 0.181] | 0 | -0.10 [-0.34, 0.06] |
| factor 2, start 1 | 0.183 | 1.45 | I1a | factor 2, start 3 | 0.251 | -0.068 [-0.080, 0.078] | -0.370 [-0.399, 0.448] | 3096 | -0.08 [-0.90, 0.41] |
| factor 2, start 1 | 0.183 | 1.45 | I1b | none | n/a | n/a [0.080, 0.136] | n/a [0.698, 0.701] | 9920 | n/a |
| factor 2, start 1 | 0.183 | 1.45 | I2 | none | n/a | n/a [-0.240, 0.023] | n/a [-1.731, 0.171] | 9627 | n/a |
| factor 2, start 1 | 0.183 | 1.45 | I3 | factor 2, rungs 1,2,3 | 0.191 | -0.008 [-0.348, 0.025] | -0.042 [-1.822, 0.126] | 46 | -0.10 [-0.34, 0.06] |
| factor 2, start 2 | 0.364 | 1.35 | I0 | factor 2, rungs 1,2,3 | 0.188 | 0.176 [-0.036, 0.245] | 0.484 [-0.080, 0.577] | 0 | -0.00 [-0.20, 0.14] |
| factor 2, start 2 | 0.364 | 1.35 | I1a | none | n/a | n/a [0.083, 0.306] | n/a [0.298, 0.723] | 4987 | n/a |
| factor 2, start 2 | 0.364 | 1.35 | I1b | none | n/a | n/a [0.193, 0.414] | n/a [0.849, 0.849] | 9889 | n/a |
| factor 2, start 2 | 0.364 | 1.35 | I2 | none | n/a | n/a [-0.027, 0.221] | n/a [-0.084, 0.584] | 9369 | n/a |
| factor 2, start 2 | 0.364 | 1.35 | I3 | factor 3, start 1 | 0.198 | 0.166 [-0.214, 0.225] | 0.456 [-0.465, 0.542] | 0 | -0.05 [-0.21, 0.07] |
| factor 2, start 3 | 0.498 | 1.09 | I0 | factor 3, start 3 | 0.502 | -0.004 [-0.025, 0.442] | -0.008 [-0.058, 0.695] | 76 | -0.14 [-0.29, 0.02] |
| factor 2, start 3 | 0.498 | 1.09 | I1a | none | n/a | n/a [0.147, 0.511] | n/a [0.488, 0.800] | 7994 | n/a |
| factor 2, start 3 | 0.498 | 1.09 | I1b | none | n/a | n/a [0.271, 0.603] | n/a [0.887, 0.891] | 9889 | n/a |
| factor 2, start 3 | 0.498 | 1.09 | I2 | none | n/a | n/a [0.060, 0.417] | n/a [0.202, 0.693] | 9877 | n/a |
| factor 2, start 3 | 0.498 | 1.09 | I3 | factor 3, start 3 | 0.528 | -0.031 [-0.040, 0.412] | -0.062 [-0.085, 0.674] | 16 | -0.22 [-0.36, -0.04] |
| factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 1.56 | I0 | factor 3, rungs 1,2 (of 1,2,3) | 0.151 | -0.029 [-0.066, -0.026] | -0.241 [-0.544, -0.236] | 0 | -0.00 [-0.00, 0.00] |
| factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 1.56 | I1a | factor 2, start 3 | 0.251 | -0.129 [-0.149, 0.024] | -1.056 [-1.115, 0.185] | 3015 | -0.19 [-1.33, 0.55] |
| factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 1.56 | I1b | none | n/a | n/a [0.011, 0.073] | n/a [0.145, 0.557] | 9814 | n/a |
| factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 1.56 | I2 | none | n/a | n/a [-0.331, -0.017] | n/a [-3.110, -0.231] | 8783 | n/a |
| factor 3, rungs 1,2 (of 1,2,3) | 0.122 | 1.56 | I3 | factor 3, rungs 1,2 (of 1,2,3) | 0.166 | -0.044 [-0.087, -0.029] | -0.362 [-0.559, -0.313] | 5 | -0.05 [-0.13, 0.04] |
| factor 3, start 1 | 0.158 | 1.28 | I0 | factor 3, start 1 | 0.188 | -0.029 [-0.396, -0.020] | -0.186 [-2.190, -0.181] | 0 | -0.00 [-0.04, 0.03] |
| factor 3, start 1 | 0.158 | 1.28 | I1a | none | n/a | n/a [-0.095, 0.067] | n/a [-0.616, 0.368] | 5817 | n/a |
| factor 3, start 1 | 0.158 | 1.28 | I1b | none | n/a | n/a [0.066, 0.110] | n/a [0.655, 0.657] | 9920 | n/a |
| factor 3, start 1 | 0.158 | 1.28 | I2 | none | n/a | n/a [-0.173, 0.005] | n/a [-1.475, 0.056] | 9649 | n/a |
| factor 3, start 1 | 0.158 | 1.28 | I3 | factor 3, start 2 | 0.367 | -0.208 [-0.476, -0.027] | -1.317 [-2.349, -0.216] | 0 | -0.06 [-0.48, 0.24] |
| factor 3, start 2 | 0.315 | 1.32 | I0 | factor 3, start 1 | 0.188 | 0.127 [-0.188, 0.211] | 0.404 [-0.598, 0.520] | 0 | -0.04 [-0.17, 0.12] |
| factor 3, start 2 | 0.315 | 1.32 | I1a | none | n/a | n/a [0.044, 0.255] | n/a [0.188, 0.681] | 5259 | n/a |
| factor 3, start 2 | 0.315 | 1.32 | I1b | none | n/a | n/a [0.163, 0.350] | n/a [0.826, 0.827] | 9889 | n/a |
| factor 3, start 2 | 0.315 | 1.32 | I2 | none | n/a | n/a [-0.117, 0.171] | n/a [-0.658, 0.522] | 9664 | n/a |
| factor 3, start 2 | 0.315 | 1.32 | I3 | factor 3, start 1 | 0.198 | 0.117 [-0.062, 0.187] | 0.373 [-0.181, 0.493] | 0 | -0.02 [-0.17, 0.12] |
| factor 3, start 3 | 0.472 | 0.94 | I0 | none | n/a | n/a [-0.046, 0.372] | n/a [-0.114, 0.602] | 5894 | n/a |
| factor 3, start 3 | 0.472 | 0.94 | I1a | none | n/a | n/a [0.121, 0.461] | n/a [0.463, 0.789] | 9797 | n/a |
| factor 3, start 3 | 0.472 | 0.94 | I1b | none | n/a | n/a [0.255, 0.380] | n/a [0.881, 0.884] | 9953 | n/a |
| factor 3, start 3 | 0.472 | 0.94 | I2 | none | n/a | n/a [0.195, 0.242] | n/a [0.673, 0.674] | 9976 | n/a |
| factor 3, start 3 | 0.472 | 0.94 | I3 | factor 3, start 3 | 0.528 | -0.056 [-0.075, -0.036] | -0.119 [-0.143, -0.091] | 0 | -0.06 [-0.13, -0.01] |

The static H-score choice (2.59): the cheapest U configuration with mean regret at most this is factor 3, rungs 1,2 (of 1,2,3) at 0.122 GPU-h per decision (1.56; 95% CI of that compute with the match redone in each resample [0.100, 0.354], no match in 4 of 10,000 resamples).

#### quicktune (top-1 points)

90 decisions, 36 configurations (6 variants: U uninformed (random order); I0 tie-break only; I1a prune to ceil(n/2); I1b prune to ceil(n/4); I2 prior in the ranking; I3 protected pick).

Zero regret counts decisions whose pick has zero regret; for U it is the expected count over the random orders (each decision adds its share of zero-regret orders).

| variant | factor | rungs | compute (GPU-h) | regret [95% CI] | normalized | zero regret | excess over the noise floor [95% CI] | frontier |
|---|---|---|---|---|---|---|---|---|
| U | 2 | start 1 | 0.402 | 11.15 [6.52, 16.41] | 0.255 | 30.2 | -12.47 [-17.76, -7.24] |  |
| U | 2 | start 2 | 0.912 | 3.87 [1.13, 7.46] | 0.088 | 65.0 | -19.74 [-24.79, -14.75] |  |
| U | 2 | start 3 | 1.441 | 2.88 [0.17, 7.63] | 0.066 | 78.0 | -20.74 [-25.81, -15.28] |  |
| U | 3 | start 1 | 0.279 | 11.81 [6.93, 17.93] | 0.270 | 26.6 | -11.81 [-17.46, -5.75] |  |
| U | 3 | start 2 | 0.646 | 5.58 [2.66, 9.12] | 0.127 | 47.1 | -18.04 [-23.29, -12.81] | yes |
| U | 3 | start 3 | 0.969 | 3.62 [0.26, 9.11] | 0.083 | 72.0 | -19.99 [-25.42, -14.04] |  |
| I0 | 2 | start 1 | 0.417 | 9.30 [5.42, 13.56] | 0.213 | 36.0 | -14.31 [-19.41, -9.15] |  |
| I0 | 2 | start 2 | 0.932 | 2.51 [0.72, 4.72] | 0.057 | 69.0 | -21.11 [-25.91, -16.21] | yes |
| I0 | 2 | start 3 | 1.459 | 2.67 [0.08, 7.31] | 0.061 | 78.0 | -20.95 [-25.95, -15.55] |  |
| I0 | 3 | start 1 | 0.287 | 11.65 [6.68, 17.76] | 0.266 | 27.0 | -11.96 [-17.68, -5.90] |  |
| I0 | 3 | start 2 | 0.657 | 4.28 [2.13, 6.77] | 0.098 | 48.0 | -19.34 [-24.50, -14.11] | yes |
| I0 | 3 | start 3 | 0.987 | 3.43 [0.26, 8.53] | 0.078 | 72.0 | -20.19 [-25.46, -14.55] |  |
| I1a | 2 | start 1 | 0.215 | 13.17 [8.26, 18.27] | 0.301 | 30.0 | -10.45 [-16.39, -4.33] |  |
| I1a | 2 | start 2 | 0.485 | 7.51 [3.68, 12.65] | 0.172 | 39.0 | -16.10 [-21.68, -10.39] | yes |
| I1a | 2 | start 3 | 0.752 | 5.13 [1.59, 10.22] | 0.117 | 54.0 | -18.49 [-23.89, -12.92] |  |
| I1a | 3 | start 1 | 0.225 | 14.93 [8.59, 22.26] | 0.341 | 27.0 | -8.68 [-15.13, -1.75] |  |
| I1a | 3 | start 2 | 0.502 | 5.77 [3.26, 8.57] | 0.132 | 42.0 | -17.85 [-22.97, -12.60] | yes |
| I1a | 3 | start 3 | 0.767 | 5.12 [1.55, 10.23] | 0.117 | 55.0 | -18.50 [-23.66, -13.10] |  |
| I1b | 2 | start 1 | 0.090 | 30.30 [20.72, 40.39] | 0.692 | 17.0 | 6.68 [-2.51, 16.14] | yes |
| I1b | 2 | start 2 | 0.182 | 10.45 [4.50, 17.90] | 0.239 | 45.0 | -13.16 [-20.31, -5.33] | yes |
| I1b | 2 | start 3 | 0.279 | 7.83 [2.74, 14.70] | 0.179 | 51.0 | -15.79 [-22.09, -8.93] | yes |
| I1b | 3 | start 1 | 0.066 | 32.94 [23.14, 43.48] | 0.753 | 9.0 | 9.33 [-0.20, 19.32] | yes |
| I1b | 3 | start 2 | 0.132 | 19.26 [10.39, 29.44] | 0.440 | 39.0 | -4.36 [-14.47, 6.46] | yes |
| I1b | 3 | start 3 | 0.206 | 8.50 [3.14, 15.47] | 0.194 | 48.0 | -15.12 [-21.69, -8.07] | yes |
| I2 | 2 | start 1 | 0.481 | 42.73 [32.54, 52.98] | 0.976 | 4.0 | 19.11 [10.65, 27.37] |  |
| I2 | 2 | start 2 | 1.020 | 39.83 [29.58, 50.24] | 0.910 | 8.0 | 16.21 [8.04, 24.58] |  |
| I2 | 2 | start 3 | 1.546 | 40.08 [29.76, 50.73] | 0.916 | 6.0 | 16.46 [8.00, 25.24] |  |
| I2 | 3 | start 1 | 0.335 | 28.36 [18.01, 39.35] | 0.648 | 28.0 | 4.75 [-3.60, 13.38] |  |
| I2 | 3 | start 2 | 0.728 | 29.48 [17.65, 41.27] | 0.674 | 29.0 | 5.86 [-4.48, 16.10] |  |
| I2 | 3 | start 3 | 1.103 | 24.48 [13.83, 36.08] | 0.559 | 30.0 | 0.87 [-8.85, 11.41] |  |
| I3 | 2 | start 1 | 0.429 | 9.30 [5.42, 13.56] | 0.213 | 36.0 | -14.31 [-19.41, -9.15] |  |
| I3 | 2 | start 2 | 0.954 | 2.23 [0.46, 4.42] | 0.051 | 72.0 | -21.39 [-26.05, -16.65] | yes |
| I3 | 2 | start 3 | 1.473 | 2.67 [0.08, 7.31] | 0.061 | 78.0 | -20.95 [-25.95, -15.55] |  |
| I3 | 3 | start 1 | 0.300 | 11.65 [6.68, 17.76] | 0.266 | 27.0 | -11.96 [-17.68, -5.90] |  |
| I3 | 3 | start 2 | 0.679 | 3.56 [1.68, 5.74] | 0.081 | 51.0 | -20.06 [-24.98, -14.97] | yes |
| I3 | 3 | start 3 | 1.030 | 2.82 [0.11, 7.55] | 0.065 | 72.0 | -20.79 [-25.83, -15.36] |  |

Regret at matched compute (each informed configuration against the U configuration at the nearest compute, ties to the lower; difference informed minus U, paired over decisions):

| variant | factor | rungs | compute | U at nearest compute | U compute | regret difference [95% CI] |
|---|---|---|---|---|---|---|
| I0 | 2 | start 1 | 0.417 | factor 2, start 1 | 0.402 | -1.85 [-6.09, 0.60] |
| I0 | 2 | start 2 | 0.932 | factor 2, start 2 | 0.912 | -1.36 [-4.31, 0.29] |
| I0 | 2 | start 3 | 1.459 | factor 2, start 3 | 1.441 | -0.21 [-0.57, 0.00] |
| I0 | 3 | start 1 | 0.287 | factor 3, start 1 | 0.279 | -0.16 [-1.29, 1.35] |
| I0 | 3 | start 2 | 0.657 | factor 3, start 2 | 0.646 | -1.30 [-3.95, 0.05] |
| I0 | 3 | start 3 | 0.987 | factor 3, start 3 | 0.969 | -0.19 [-0.58, 0.00] |
| I1a | 2 | start 1 | 0.215 | factor 3, start 1 | 0.279 | 1.36 [-5.39, 6.70] |
| I1a | 2 | start 2 | 0.485 | factor 2, start 1 | 0.402 | -3.63 [-7.07, -0.66] |
| I1a | 2 | start 3 | 0.752 | factor 3, start 2 | 0.646 | -0.45 [-3.38, 2.55] |
| I1a | 3 | start 1 | 0.225 | factor 3, start 1 | 0.279 | 3.12 [0.19, 6.45] |
| I1a | 3 | start 2 | 0.502 | factor 2, start 1 | 0.402 | -5.38 [-10.79, -0.86] |
| I1a | 3 | start 3 | 0.767 | factor 3, start 2 | 0.646 | -0.46 [-3.41, 2.62] |
| I1b | 2 | start 1 | 0.090 | factor 3, start 1 | 0.279 | 18.49 [9.88, 28.06] |
| I1b | 2 | start 2 | 0.182 | factor 3, start 1 | 0.279 | -1.35 [-6.45, 3.97] |
| I1b | 2 | start 3 | 0.279 | factor 3, start 1 | 0.279 | -3.98 [-9.24, 1.35] |
| I1b | 3 | start 1 | 0.066 | factor 3, start 1 | 0.279 | 21.14 [12.11, 31.02] |
| I1b | 3 | start 2 | 0.132 | factor 3, start 1 | 0.279 | 7.45 [-0.20, 16.01] |
| I1b | 3 | start 3 | 0.206 | factor 3, start 1 | 0.279 | -3.31 [-8.68, 2.14] |
| I2 | 2 | start 1 | 0.481 | factor 2, start 1 | 0.402 | 31.58 [21.93, 41.43] |
| I2 | 2 | start 2 | 1.020 | factor 3, start 3 | 0.969 | 36.20 [25.86, 46.72] |
| I2 | 2 | start 3 | 1.546 | factor 2, start 3 | 1.441 | 37.20 [27.09, 47.66] |
| I2 | 3 | start 1 | 0.335 | factor 3, start 1 | 0.279 | 16.55 [6.29, 27.69] |
| I2 | 3 | start 2 | 0.728 | factor 3, start 2 | 0.646 | 23.90 [12.28, 35.40] |
| I2 | 3 | start 3 | 1.103 | factor 3, start 3 | 0.969 | 20.86 [10.90, 31.97] |
| I3 | 2 | start 1 | 0.429 | factor 2, start 1 | 0.402 | -1.85 [-6.09, 0.60] |
| I3 | 2 | start 2 | 0.954 | factor 3, start 3 | 0.969 | -1.39 [-7.08, 2.46] |
| I3 | 2 | start 3 | 1.473 | factor 2, start 3 | 1.441 | -0.21 [-0.57, 0.00] |
| I3 | 3 | start 1 | 0.300 | factor 3, start 1 | 0.279 | -0.16 [-1.29, 1.35] |
| I3 | 3 | start 2 | 0.679 | factor 3, start 2 | 0.646 | -2.02 [-5.37, 0.03] |
| I3 | 3 | start 3 | 1.030 | factor 3, start 3 | 0.969 | -0.80 [-2.20, 0.00] |

Compute saved at matched regret (for each U configuration, the cheapest configuration of each informed variant with mean regret at most U's; saving is U's compute minus that configuration's; intervals from amendment 1: the match is redone in each of the 10,000 resamples, percentiles over the resamples with a match; the regret difference is the matched configuration minus U, paired over decisions; 30 pairs):

| U configuration | U compute | U regret | variant | cheapest matching configuration | its compute | saving (GPU-h) [95% CI] | share of U's compute [95% CI] | resamples without a match | regret difference [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| factor 2, start 1 | 0.402 | 11.15 | I0 | factor 2, start 1 | 0.417 | -0.015 [-0.255, 0.131] | -0.038 [-0.641, 0.314] | 0 | -1.85 [-6.09, 0.60] |
| factor 2, start 1 | 0.402 | 11.15 | I1a | factor 2, start 2 | 0.485 | -0.084 [-0.120, 0.199] | -0.208 [-0.324, 0.480] | 0 | -3.63 [-7.07, -0.66] |
| factor 2, start 1 | 0.402 | 11.15 | I1b | factor 2, start 2 | 0.182 | 0.220 [0.113, 0.270] | 0.548 [0.291, 0.660] | 1265 | -0.69 [-6.65, 5.24] |
| factor 2, start 1 | 0.402 | 11.15 | I2 | none | n/a | n/a [-0.752, -0.316] | n/a [-2.022, -0.766] | 9901 | n/a |
| factor 2, start 1 | 0.402 | 11.15 | I3 | factor 2, start 1 | 0.429 | -0.028 [-0.278, 0.119] | -0.069 [-0.699, 0.284] | 0 | -1.85 [-6.09, 0.60] |
| factor 2, start 2 | 0.912 | 3.87 | I0 | factor 2, start 2 | 0.932 | -0.020 [-0.106, 0.287] | -0.022 [-0.119, 0.304] | 0 | -1.36 [-4.31, 0.29] |
| factor 2, start 2 | 0.912 | 3.87 | I1a | none | n/a | n/a [0.129, 0.447] | n/a [0.145, 0.478] | 6581 | n/a |
| factor 2, start 2 | 0.912 | 3.87 | I1b | none | n/a | n/a [0.601, 0.777] | n/a [0.679, 0.801] | 9590 | n/a |
| factor 2, start 2 | 0.912 | 3.87 | I2 | none | n/a | n/a n/a | n/a n/a | 10000 | n/a |
| factor 2, start 2 | 0.912 | 3.87 | I3 | factor 3, start 2 | 0.679 | 0.233 [-0.130, 0.269] | 0.255 [-0.143, 0.283] | 0 | -0.31 [-4.13, 2.79] |
| factor 2, start 3 | 1.441 | 2.88 | I0 | factor 2, start 2 | 0.932 | 0.508 [-0.034, 0.993] | 0.353 [-0.023, 0.703] | 0 | -0.37 [-5.75, 3.35] |
| factor 2, start 3 | 1.441 | 2.88 | I1a | none | n/a | n/a [0.817, 1.178] | n/a [0.618, 0.840] | 8500 | n/a |
| factor 2, start 3 | 1.441 | 2.88 | I1b | none | n/a | n/a [1.136, 1.264] | n/a [0.798, 0.875] | 9992 | n/a |
| factor 2, start 3 | 1.441 | 2.88 | I2 | none | n/a | n/a n/a | n/a n/a | 10000 | n/a |
| factor 2, start 3 | 1.441 | 2.88 | I3 | factor 2, start 2 | 0.954 | 0.486 [-0.044, 0.984] | 0.337 [-0.031, 0.696] | 0 | -0.65 [-6.05, 3.12] |
| factor 3, start 1 | 0.279 | 11.81 | I0 | factor 3, start 1 | 0.287 | -0.007 [-0.390, -0.001] | -0.025 [-1.391, -0.003] | 0 | -0.16 [-1.29, 1.35] |
| factor 3, start 1 | 0.279 | 11.81 | I1a | factor 2, start 2 | 0.485 | -0.206 [-0.238, 0.076] | -0.736 [-0.903, 0.265] | 0 | -4.30 [-7.58, -1.33] |
| factor 3, start 1 | 0.279 | 11.81 | I1b | factor 2, start 2 | 0.182 | 0.098 [0.012, 0.141] | 0.350 [0.041, 0.506] | 623 | -1.35 [-6.45, 3.97] |
| factor 3, start 1 | 0.279 | 11.81 | I2 | none | n/a | n/a [-0.871, -0.063] | n/a [-3.480, -0.224] | 9886 | n/a |
| factor 3, start 1 | 0.279 | 11.81 | I3 | factor 3, start 1 | 0.300 | -0.021 [-0.411, -0.012] | -0.074 [-1.472, -0.040] | 0 | -0.16 [-1.29, 1.35] |
| factor 3, start 2 | 0.646 | 5.58 | I0 | factor 3, start 2 | 0.657 | -0.012 [-0.298, 0.221] | -0.018 [-0.467, 0.345] | 0 | -1.30 [-3.95, 0.05] |
| factor 3, start 2 | 0.646 | 5.58 | I1a | factor 2, start 3 | 0.752 | -0.107 [-0.142, 0.189] | -0.165 [-0.225, 0.286] | 1371 | -0.45 [-3.38, 2.55] |
| factor 3, start 2 | 0.646 | 5.58 | I1b | none | n/a | n/a [0.337, 0.502] | n/a [0.544, 0.735] | 8010 | n/a |
| factor 3, start 2 | 0.646 | 5.58 | I2 | none | n/a | n/a n/a | n/a n/a | 10000 | n/a |
| factor 3, start 2 | 0.646 | 5.58 | I3 | factor 3, start 2 | 0.679 | -0.034 [-0.309, 0.211] | -0.053 [-0.481, 0.329] | 0 | -2.02 [-5.37, 0.03] |
| factor 3, start 3 | 0.969 | 3.62 | I0 | factor 2, start 2 | 0.932 | 0.036 [-0.026, 0.533] | 0.038 [-0.027, 0.562] | 0 | -1.11 [-6.80, 2.69] |
| factor 3, start 3 | 0.969 | 3.62 | I1a | none | n/a | n/a [0.203, 0.704] | n/a [0.211, 0.758] | 7044 | n/a |
| factor 3, start 3 | 0.969 | 3.62 | I1b | none | n/a | n/a [0.665, 0.849] | n/a [0.703, 0.821] | 9899 | n/a |
| factor 3, start 3 | 0.969 | 3.62 | I2 | none | n/a | n/a n/a | n/a n/a | 10000 | n/a |
| factor 3, start 3 | 0.969 | 3.62 | I3 | factor 3, start 2 | 0.679 | 0.289 [-0.071, 0.524] | 0.299 [-0.074, 0.551] | 0 | -0.06 [-5.87, 3.83] |

The static H-score choice (40.56): the cheapest U configuration with mean regret at most this is factor 3, start 1 at 0.279 GPU-h per decision (11.81; 95% CI of that compute with the match redone in each resample [0.254, 0.306], no match in 0 of 10,000 resamples).

Limitations: offline replay of recorded curves; StudentBERT has 7 targets and NLP 5 tasks; on Quick-Tune the outcome comes from the same curves as the signal, its scoring is off the axis and its noise floor measures a hyperparameter draw, not a seed; several variants are compared without a multiplicity correction; successive halving at the 12.27 rungs was known before.

Files: prior_informed_halving_r3.tsv 5a9ce3dccc911e96524e3c2cc692d9c9

_Read: the score's compute value differs by domain and by variant. The static H-score pick's regret
(0.0012 test AUC on StudentBERT, 2.59 points on NLP, 40.56 top-1 points on Quick-Tune) is reached,
with a mean regret at or below it (no interval for that difference), by the cheapest uninformed (U)
configuration tested in each domain: 0.068 GPU-h per decision on StudentBERT (regret 0.0008; [0.019,
0.144], no match in 65 of 10,000 resamples), 0.122 on NLP (1.56; [0.100, 0.354], 4 without a match)
and 0.279 on Quick-Tune (11.81; [0.254, 0.306]); no cheaper schedule was tested, so these are upper
bounds on the compute needed. At matched compute (the U configuration at the nearest compute, not an
equal one), no informed configuration on StudentBERT has a lower regret than U with an interval that
excludes zero (0 of 30), and two have a higher one (I1a and I2 at factor 2, start 1: 0.0005 [0.0001,
0.0010] and 0.0006 [0.0001, 0.0011]). On NLP 15 of 40 have a higher regret (I1b at 8 of 8, 0.95 to
0.98, for example 0.98 [0.05, 2.02]; I2 at 5 of 8, 1.10 [0.27, 2.17] to 1.61 [0.19, 3.07]; I0 and I3
at factor 3, rungs 1,2: 0.19 [0.02, 0.42] and 0.23 [0.04, 0.49]) and 1 has a lower one (I3 at factor
3, start 3: -0.22 [-0.36, -0.04], at 0.528 against U's 0.498 GPU-h). On Quick-Tune 9 of 30 have a
higher regret (I2 at 6 of 6, 16.55 [6.29, 27.69] to 37.20 [27.09, 47.66]; I1b at start 1, 18.49
[9.88, 28.06] and 21.14 [12.11, 31.02]; I1a at factor 3, start 1, 3.12 [0.19, 6.45]) and 2 a lower
one (I1a at start 2: -3.63 [-7.07, -0.66] and -5.38 [-10.79, -0.86], at 0.485 and 0.502 against U's
0.402 GPU-h). At matched regret, each saving interval covers only the resamples with a match. On
StudentBERT, against factor 2, start 5 (0.394 GPU-h, regret 0.0013) every informed variant saves
0.318 to 0.367 GPU-h (5 of 5; for example I1b 0.367 [0.112, 0.815]), but U's own factor 3, start 1
(0.068 GPU-h, 0.0008) also has a lower regret, and I0 (the score as a tie-break only) saves 0.319,
so changing U's schedule alone reaches a lower regret at less compute than I0, I2 and I3 (0.068
against 0.076 GPU-h); against U's cheapest configuration (factor 3, start 1) only I1b saves with an
interval above zero (0.011 [0.001, 0.086], no match in 216 of 10,000 resamples), and I0, I2 and I3
cost more (-0.008 each, about the scoring time; for example I0 -0.008 [-0.011, -0.005]). On NLP none
of the 18 of 40 pairs with a full-data match saves compute with an interval above zero; the 14
intervals above zero belong to pairs without a full-data match, with 4987 to 9976 of 10,000
resamples without a match; where I0 matches (7 of 8), it costs more at 5 (interval below zero at 3,
for example -0.029 [-0.038, -0.020]). On Quick-Tune only I1b saves compute with a full-data match
and an interval above zero (0.220 [0.113, 0.270], 1265 without a match; 0.098 [0.012, 0.141], 623).
100 matched-compute and 100 matched-regret pairs are compared without a multiplicity correction,
StudentBERT has 7 targets and NLP 5 tasks, and on Quick-Tune the outcome comes from the same curves
as the signal and the scoring is off the axis._

### 15.2 Paper C corrections (sections 12.22 to 12.31)

Task: the Paper C items of the cross-check (sections 12.22 to 12.31). Evidence class: post hoc;
analysis/crosscheck_20261208_paperC.py recomputes the floor under both tie-breaking rules, the 12.27
differences from the static choice, the LogME scores by feature dimension and number of images, and
the exact ties, and aborts unless it reproduces the values 12.22 to 12.31 print.

Files (md5): analysis/crosscheck_20261208_paperC.py 98bf5aafc7ca8e36ed2f8aa8b0e34a67,
tests/test_crosscheck_20261208_paperC.py 3a1924df5b5f2f3dab3fec0515049049,
crosscheck_20261208_paperC_report.md d225580fa37b50b8073006e2b16880c0; the report is written to
benchmark_final/ on the cluster.

Corrections:

- PC-1 (12.30, 12.31). The StudentBERT floor (0.0003, zero regret on 15 of 21 decisions) breaks ties
  in best validation AUC by H-score order (regret_compute.full_best_val); the spread over the
  fine-tuning seeds breaks them by candidate name (noise_floor.argmax_by_name), as its text says. 3
  of the 21 decisions tie at the 4 dp of the recorded validation AUC (assist2009/2, assist2009/42,
  bridge2006/2). By candidate name the floor is 0.0005 (0.000521290) with zero regret on 14 of 21;
  by H-score order 0.0003 (0.000252089) with 15 of 21. Both printed values are right for their rule;
  the floor's rule was not stated, so the floor and the seed spread are not on the same rule.
- PC-2 (12.31, item 5(b)). It corrects the 12.27 reading, which is on the recorded 3-epoch NLP runs,
  with 12.30's NLP differences, which come from the 10-epoch reruns (12.29). On the recorded 3-epoch
  runs (table PC-2 below) only the early leader at epoch 3 has an interval that excludes zero, -1.62
  [-3.23, -0.15]; the override rule at epoch 3 is -0.98 [-2.67, 0.38] and successive halving over
  rungs 1,2,3 -1.33 [-2.99, 0.28]. Item 5(b) holds for the reruns; for the 12.27 campaign it holds
  only for the early leader at epoch 3.
- PC-3 (12.29). "Near 0.25 to 0.28 GPU-hours ... successive halving 0.392 to 0.399": those
  successive-halving points are at 0.315 (factor 3, start 2, 0.392) and 0.363 (start 2, 0.399)
  GPU-hours in the 12.29 table, not near 0.25 to 0.28.
- PC-4 (12.25). "LogME is undefined for 876 of the 2,022 candidate scores, where the feature
  dimension is at least the number of images": 882 of the 2,022 scores have feature dimension at
  least the number of images; LogME is undefined for 876 of them and defined for 6 (mobilevitv2_075
  on DOG and PNU, dimension 384, 380 images, seeds 1, 2, 42), and no score with dimension below the
  number of images is undefined. Read: LogME is undefined for 876 of the 2,022 candidate scores, all
  of them with feature dimension at least the number of images.
- PC-5 (12.22 to 12.31). 20 cells are exact decimal ties printed toward zero (table PC-5 below, each
  with its value by the rule), among them the NLP mean regret 181/200 (printed 0.90, by the rule
  0.91) of 12.27, 12.28 and 12.29, and 25.625 (printed 25.62, by the rule 25.63) at budgets 1 to 3
  in 12.25. Each changes the printed value by one unit in its last place.

Report as written by analysis/crosscheck_20261208_paperC.py, its title replaced by this heading and
its headings lowered two levels:

Post-hoc diagnostic for the cross-check of 2026-12-08; it changes no rule and no result.

Evidence class: post hoc, descriptive. Fix-list items PC-1, PC-2, PC-4 and PC-5 (PC-3 needs no computation). Rounding: exact Fractions, rounded once, ties half away from zero (Decimal ROUND_HALF_UP). Intervals: regret_compute.boot_ci, cluster bootstrap over targets or tasks, 10,000 resamples, random.Random(0), percentile 95%.

Inputs: benchmark_final/trajectories.tsv e93329cbc69ae8a3af843c544d43793b, benchmark_final/reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, benchmark_final/executions.tsv 92a3e5250b50727f911fe6f09d4b225b, benchmark_final/nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, benchmark_final/p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, benchmark_final/p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, benchmark_final/regret_compute.tsv d77242c6243450571be358a5661c5ca6, benchmark_final/noise_floor.tsv 39a48176dd549371d5b56cd89a781834, benchmark_final/selective_trust.tsv afde26b12e7cf0a30472b35febc94e65, benchmark_final/trajectory_analysis.tsv b6fb4d2fb7d63ce1b2aa8ee7f57e5a85, benchmark_final/kt_finetune_cost.tsv 8d48cdbf826faab22a1cccce4fd81d89, benchmark_final/qt_reversal.tsv 9fc1b8f63f4978e6b9728edc2d02a1cf, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, features/extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e, micro/micro/unnormalized_args_table.csv ae6347588476031b1a4c3d7d90ee464a, micro/micro/eval_top1.json 3a6a9423328d49aa0e24b9ef3a49d839, micro/micro/train_time.json 9e9a7f4709143249f08ddcaa04081606, micro/micro/eval_time.json 5deca7e8e41dcf78fdf15a9994641424.

NLP run folders (manifest md5 over the run files the 90 decisions read): early_ft 276749db158d4e289dd9a66c154968f2, early_ft10 03722c008cfa70adbf8a91c592a8ba68, early_ft_fresh cc28bb00ad46807d18523f285fa97eea, early_ft10_fresh 1163176cc8046a6fc1ed9ed5470da142, early_ft_p3 e7cefaa9a159a781f016c9a2ef3894f4, early_ft10_p3 95b2925aae20af771c20a6cbcdf86061.

Code: regret_compute.py fd4288700ffd9af74fe92911371935ae, selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, noise_floor.py fcc5c16b485fc061a04ff43599851224, nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840, reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, compare_ft_epochs.py 16fbc8a6b27de3bec529729e1dec032e, trajectory_analysis.py 4e524cb49c5da4fead0aea6ffa0417ac, kt_finetune_cost.py f0470c7cd0b60990e8955bb9439d846d, qt_reversal.py 1877ad66cf8d54f28fddf358aa9c2791, qt_model_level.py 498ccccb5d9ed6de7a71417d1a1c40b2, qt_diagnostics.py 8bb9857c7a93b2825c300085d902a585.

#### 1. PC-1: the StudentBERT floor and its tie-breaking rule (RESULTS.md 12.30)

21 decisions (7 targets x estimator seeds 42, 1, 2). Best validation AUC: the highest validation AUC of each candidate over its 20 epochs at the decision's seed. Rule F, the floor's rule: regret_compute.full_best_val, ties by H-score order. Rule N, the rule of the per-seed spread: noise_floor.argmax_by_name, ties by candidate name. Regret in test AUC, exact, shown at 6 places.

| decision | best validation AUC | candidates at the top | pick, rule F | regret, rule F | pick, rule N | regret, rule N | picks differ |
|---|---|---|---|---|---|---|---|
| algebra2005/1 | 0.7936 | src:junyi | src:junyi | 0.000000 | src:junyi | 0.000000 |  |
| algebra2005/2 | 0.7956 | src:junyi | src:junyi | 0.000000 | src:junyi | 0.000000 |  |
| algebra2005/42 | 0.7978 | src:junyi | src:junyi | 0.000000 | src:junyi | 0.000000 |  |
| algebra2006/1 | 0.7932 | src:algebra2006 | src:algebra2006 | 0.001727 | src:algebra2006 | 0.001727 |  |
| algebra2006/2 | 0.7913 | src:algebra2006 | src:algebra2006 | 0.001727 | src:algebra2006 | 0.001727 |  |
| algebra2006/42 | 0.7956 | src:junyi | src:junyi | 0.000000 | src:junyi | 0.000000 |  |
| assist2009/1 | 0.8891 | src:junyi | src:junyi | 0.000394 | src:junyi | 0.000394 |  |
| assist2009/2 | 0.8898 | src:algebra2006, src:assist2009 | src:assist2009 | 0.000000 | src:algebra2006 | 0.001845 | yes |
| assist2009/42 | 0.8901 | src:ednet, src:junyi | src:junyi | 0.000394 | src:ednet | 0.002017 | yes |
| assist2017/1 | 0.7009 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |
| assist2017/2 | 0.701 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |
| assist2017/42 | 0.7054 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |
| bridge2006/1 | 0.7888 | src:bridge2006 | src:bridge2006 | 0.000527 | src:bridge2006 | 0.000527 |  |
| bridge2006/2 | 0.7882 | src:algebra2006, src:bridge2006 | src:bridge2006 | 0.000527 | src:algebra2006 | 0.002711 | yes |
| bridge2006/42 | 0.7883 | src:junyi | src:junyi | 0.000000 | src:junyi | 0.000000 |  |
| ednet/1 | 0.6727 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |
| ednet/2 | 0.6741 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |
| ednet/42 | 0.6734 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |
| junyi/1 | 0.7404 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |
| junyi/2 | 0.7411 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |
| junyi/42 | 0.74 | src:ednet | src:ednet | 0.000000 | src:ednet | 0.000000 |  |

Decisions whose picks differ: 3 of 21 (assist2009/2, assist2009/42, bridge2006/2); each has 2 or more candidates tied at the top.

| rule | mean regret over the 21 decisions (exact, 9 places) | rounded once (4 places) | zero regret |
|---|---|---|---|
| F, H-score order (the floor) | 0.000252089 | 0.0003 | 15 of 21 |
| N, candidate name | 0.000521290 | 0.0005 | 14 of 21 |

| estimator seed | floor, rule F (mean over its 7 decisions) | per-seed spread, rule N (mean over the 7 targets) |
|---|---|---|
| 1 | 0.000378134 (0.0004) | 0.000378134 (0.0004) |
| 2 | 0.000321901 (0.0003) | 0.000897573 (0.0009) |
| 42 | 0.000056233 (0.0001) | 0.000288164 (0.0003) |

Mean of the per-seed spread at seeds 1, 2, 42: 0.000521290 (0.0005), equal to the rule N mean above.

check: PC-1 floor by H-score order 0.0003 (0.000252089), by candidate name 0.0005 (0.000521290); zero regret 15 and 14 of 21; 3 decisions differ (assist2009/2, assist2009/42, bridge2006/2)

#### 2. PC-2: difference from the static H-score choice on the recorded 3-epoch NLP runs (the 12.27 campaign)

90 decisions on the recorded runs of 12.27 (curves to epoch 3). Difference: the method's regret minus the static choice's regret, in points (negative: the method has lower regret). Interval as in 12.30: regret_compute.boot_ci, cluster bootstrap over the 5 tasks, 10,000 resamples, random.Random(0), percentile 95%. The last column is the same computation on the 10-epoch reruns of 12.30 (it reproduces 12.30).

| method | setting | recorded 3-epoch runs [95% CI] | interval excludes zero | 10-epoch reruns (12.30) [95% CI] |
|---|---|---|---|---|
| early leader | epoch 1 | -0.95 [-2.65, 0.54] | no | -0.95 [-2.53, 0.47] |
| early leader | epoch 2 | -1.09 [-2.85, 0.55] | no | -1.37 [-2.93, 0.16] |
| early leader | epoch 3 | -1.62 [-3.23, -0.15] | yes | -1.59 [-3.21, -0.17] |
| override rule | epoch 1 | -0.43 [-2.22, 1.17] | no | -0.57 [-2.13, 0.59] |
| override rule | epoch 2 | -0.53 [-2.41, 1.06] | no | -0.46 [-2.40, 1.52] |
| override rule | epoch 3 | -0.98 [-2.67, 0.38] | no | -0.99 [-2.71, 0.38] |
| successive halving | rungs 1,2,3 | -1.33 [-2.99, 0.28] | no | -1.24 [-2.96, 0.43] |
| successive halving (factor 3) | rungs 1,2,3 | -0.97 [-2.83, 0.85] | no | -1.03 [-2.84, 0.70] |

Exact decimal arithmetic and the 12.30 path (binary values, regret_compute.boot_ci floats) print the same text in every cell.

check: PC-2 on the recorded 3-epoch runs 1 of 8 intervals exclude zero: early leader epoch 3 -1.62 [-3.23, -0.15]

#### 3. PC-4: LogME and the number of images on Quick-Tune micro (RESULTS.md 12.25)

Rule A candidates: 674 (task, model) pairs; LogME scores on them: 2022 (3 seeds). Number of images: the field n of each score record (the images scored); feature dimension: its field dim, equal to the extraction log for every score.

| LogME scores | count |
|---|---|
| all | 2022 |
| feature dimension at least the number of images | 882 |
| of these, LogME undefined | 876 |
| of these, LogME defined | 6 |
| LogME undefined with feature dimension below the number of images | 0 |

Defined although the feature dimension is at least the number of images: mobilevitv2_075 on DOG (dimension 384, 380 images; seeds 1, 2, 42); mobilevitv2_075 on PNU (dimension 384, 380 images; seeds 1, 2, 42).

check: PC-4 882 of 2022 LogME scores have feature dimension at least the number of images; LogME undefined for 876 of them, defined for 6 (mobilevitv2_075 on DOG (dimension 384, 380 images; seeds 1, 2, 42); mobilevitv2_075 on PNU (dimension 384, 380 images; seeds 1, 2, 42)); undefined with dimension below the image count 0

#### 4. PC-5: exact decimal ties printed toward zero (RESULTS.md 12.22 to 12.31)

Each value is recomputed from the inputs in exact arithmetic: NLP outcomes as the 2-place decimals they are, Quick-Tune values as their exact binary values, elapsed times as whole seconds, StudentBERT compute as the exact sum of the recorded per-epoch costs; interval endpoints are the exact means of the same regret_compute.boot_ci resamples. Stored: the value the section's code formats, as a float. Printed: the section's formatter applied to the stored value; it equals the text of RESULTS.md (md5 9d78685f46477fb34dd6c65d3403d076) in every cell. Record's rule: the exact value rounded once, ties half away from zero. Every listed cell is an exact tie at its printed precision.

| cell | section | row | column | exact (Fraction) | exact (6 places) | stored | printed | record's rule | note |
|---|---|---|---|---|---|---|---|---|---|
| C1 | 12.22 | junyi | minutes per fine-tune, lower end | 131/20 | 6.550000 | 6.55 | 6.5 | 6.6 | elapsed times in whole seconds |
| C2 | 12.24 StudentBERT | not overtaken (14) | compute at settling as a share of 20 epochs, median | 21/40 | 0.525000 | 0.5249999999999999 | 0.52 | 0.53 | exact cumulative compute: the running sum of the recorded per-epoch cost epoch_s; the stored cumulative_s is that sum in floating point |
| C3 | 12.24 Quick-Tune mini | budget 40 | early leader regret (points) | 3/40 | 0.075000 | 0.075 | 0.07 | 0.08 |  |
| C4 | 12.25 warning rule on shrunk H-score's choice | budget 1 | regret of followed (points) | 205/8 | 25.625000 | 25.625 | 25.62 | 25.63 | an exact binary value; Python's format rounds the half to even |
| C5 | 12.25 warning rule on shrunk H-score's choice | budget 2 | regret of followed (points) | 205/8 | 25.625000 | 25.625 | 25.62 | 25.63 | an exact binary value; Python's format rounds the half to even |
| C6 | 12.25 warning rule on shrunk H-score's choice | budget 3 | regret of followed (points) | 205/8 | 25.625000 | 25.625 | 25.62 | 25.63 | an exact binary value; Python's format rounds the half to even |
| C7 | 12.27 nlp (points) | warning, abstain, epoch 2 | mean regret | 181/200 | 0.905000 | 0.9049999999999983 | 0.90 | 0.91 |  |
| C8 | 12.27 quicktune (top-1 points) | override rule, epoch 1 | mean regret 95% cluster CI, lower end | 189/8 | 23.625000 | 23.625 | 23.62 | 23.63 | an exact binary value; Python's format rounds the half to even |
| C9 | 12.27 quicktune (top-1 points) | early leader, epoch 30 | mean regret 95% cluster CI, upper end | 5/8 | 0.625000 | 0.625 | 0.62 | 0.63 | an exact binary value; Python's format rounds the half to even |
| C10 | 12.27 quicktune (top-1 points) | override rule, epoch 30 | mean regret 95% cluster CI, upper end | 5/8 | 0.625000 | 0.625 | 0.62 | 0.63 | an exact binary value; Python's format rounds the half to even |
| C11 | 12.28 nlp (points) | epoch 2 (t = 0) | selective regret | 181/200 | 0.905000 | 0.9049999999999983 | 0.90 | 0.91 |  |
| C12 | 12.29 the new runs against the recorded 3-epoch runs | epoch 2 | RESULTS.md 12.28 | 181/200 | 0.905000 | 0.9049999999999983 | 0.90 | 0.91 | the 12.28 value, printed from selective_trust.EXPECTED_T0 |
| C13 | 12.29 1. Per budget | epoch 10 (t = 0) | selective regret 95% CI, upper end | 363/200 | 1.815000 | 1.8149999999999953 | 1.81 | 1.82 |  |
| C14 | 12.30 nlp (points) | spread over the 9 estimator seeds | seed 6 | 67/200 | 0.335000 | 0.3349999999999994 | 0.33 | 0.34 |  |
| C15 | 12.30 nlp (points) | spread over the 9 estimator seeds | range, lower end | 67/200 | 0.335000 | 0.3349999999999994 | 0.33 | 0.34 |  |
| C16 | 12.30 nlp (points) | early leader, epoch 2 | excess over the floor 95% CI, lower end | -31/200 | -0.155000 | -0.1549999999999994 | -0.15 | -0.16 |  |
| C17 | 12.30 nlp (points) | warning, abstain, epoch 2 | excess over the floor | 49/200 | 0.245000 | 0.24499999999999958 | 0.24 | 0.25 |  |
| C18 | 12.30 nlp (points) | warning, abstain, epoch 2 | excess over the floor 95% CI, lower end | -41/200 | -0.205000 | -0.20499999999999902 | -0.20 | -0.21 |  |
| C19 | 12.30 nlp (points) | successive halving (factor 3), start 2 | difference from the static choice 95% CI, lower end | -119/40 | -2.975000 | -2.974999999999997 | -2.97 | -2.98 |  |
| C20 | 12.31 | NLP floor sentence (over the 9 seeds) | range, lower end | 67/200 | 0.335000 | 0.3349999999999994 | 0.33 | 0.34 | the 12.30 range, repeated |

Cells: 20; printed one unit toward zero in 20 of them.

Bootstrap intervals of 12.24 to 12.26: these sections print none (their modules, trajectory_analysis.py, qt_reversal.py, qt_model_level.py, qt_diagnostics.py, draw no resamples), so there were no interval cells to scan. Interval cells of 12.27 to 12.30 other than those listed were not scanned by this script.

check: PC-5 20 exact-tie cells, 20 printed toward zero; C1 12.22, junyi, minutes per fine-tune, lower end: 6.5 -> 6.6; C2 12.24 StudentBERT, not overtaken (14), compute at settling as a share of 20 epochs, median: 0.52 -> 0.53; C3 12.24 Quick-Tune mini, budget 40, early leader regret (points): 0.07 -> 0.08; C4 12.25 warning rule on shrunk H-score's choice, budget 1, regret of followed (points): 25.62 -> 25.63; C5 12.25 warning rule on shrunk H-score's choice, budget 2, regret of followed (points): 25.62 -> 25.63; C6 12.25 warning rule on shrunk H-score's choice, budget 3, regret of followed (points): 25.62 -> 25.63; C7 12.27 nlp (points), warning, abstain, epoch 2, mean regret: 0.90 -> 0.91; C8 12.27 quicktune (top-1 points), override rule, epoch 1, mean regret 95% cluster CI, lower end: 23.62 -> 23.63; C9 12.27 quicktune (top-1 points), early leader, epoch 30, mean regret 95% cluster CI, upper end: 0.62 -> 0.63; C10 12.27 quicktune (top-1 points), override rule, epoch 30, mean regret 95% cluster CI, upper end: 0.62 -> 0.63; C11 12.28 nlp (points), epoch 2 (t = 0), selective regret: 0.90 -> 0.91; C12 12.29 the new runs against the recorded 3-epoch runs, epoch 2, RESULTS.md 12.28: 0.90 -> 0.91; C13 12.29 1. Per budget, epoch 10 (t = 0), selective regret 95% CI, upper end: 1.81 -> 1.82; C14 12.30 nlp (points), spread over the 9 estimator seeds, seed 6: 0.33 -> 0.34; C15 12.30 nlp (points), spread over the 9 estimator seeds, range, lower end: 0.33 -> 0.34; C16 12.30 nlp (points), early leader, epoch 2, excess over the floor 95% CI, lower end: -0.15 -> -0.16; C17 12.30 nlp (points), warning, abstain, epoch 2, excess over the floor: 0.24 -> 0.25; C18 12.30 nlp (points), warning, abstain, epoch 2, excess over the floor 95% CI, lower end: -0.20 -> -0.21; C19 12.30 nlp (points), successive halving (factor 3), start 2, difference from the static choice 95% CI, lower end: -2.97 -> -2.98; C20 12.31, NLP floor sentence (over the 9 seeds), range, lower end: 0.33 -> 0.34

#### Check lines

check: PC-1 floor by H-score order 0.0003 (0.000252089), by candidate name 0.0005 (0.000521290); zero regret 15 and 14 of 21; 3 decisions differ (assist2009/2, assist2009/42, bridge2006/2)
check: PC-2 on the recorded 3-epoch runs 1 of 8 intervals exclude zero: early leader epoch 3 -1.62 [-3.23, -0.15]
check: PC-4 882 of 2022 LogME scores have feature dimension at least the number of images; LogME undefined for 876 of them, defined for 6 (mobilevitv2_075 on DOG (dimension 384, 380 images; seeds 1, 2, 42); mobilevitv2_075 on PNU (dimension 384, 380 images; seeds 1, 2, 42)); undefined with dimension below the image count 0
check: PC-5 20 exact-tie cells, 20 printed toward zero; C1 12.22, junyi, minutes per fine-tune, lower end: 6.5 -> 6.6; C2 12.24 StudentBERT, not overtaken (14), compute at settling as a share of 20 epochs, median: 0.52 -> 0.53; C3 12.24 Quick-Tune mini, budget 40, early leader regret (points): 0.07 -> 0.08; C4 12.25 warning rule on shrunk H-score's choice, budget 1, regret of followed (points): 25.62 -> 25.63; C5 12.25 warning rule on shrunk H-score's choice, budget 2, regret of followed (points): 25.62 -> 25.63; C6 12.25 warning rule on shrunk H-score's choice, budget 3, regret of followed (points): 25.62 -> 25.63; C7 12.27 nlp (points), warning, abstain, epoch 2, mean regret: 0.90 -> 0.91; C8 12.27 quicktune (top-1 points), override rule, epoch 1, mean regret 95% cluster CI, lower end: 23.62 -> 23.63; C9 12.27 quicktune (top-1 points), early leader, epoch 30, mean regret 95% cluster CI, upper end: 0.62 -> 0.63; C10 12.27 quicktune (top-1 points), override rule, epoch 30, mean regret 95% cluster CI, upper end: 0.62 -> 0.63; C11 12.28 nlp (points), epoch 2 (t = 0), selective regret: 0.90 -> 0.91; C12 12.29 the new runs against the recorded 3-epoch runs, epoch 2, RESULTS.md 12.28: 0.90 -> 0.91; C13 12.29 1. Per budget, epoch 10 (t = 0), selective regret 95% CI, upper end: 1.81 -> 1.82; C14 12.30 nlp (points), spread over the 9 estimator seeds, seed 6: 0.33 -> 0.34; C15 12.30 nlp (points), spread over the 9 estimator seeds, range, lower end: 0.33 -> 0.34; C16 12.30 nlp (points), early leader, epoch 2, excess over the floor 95% CI, lower end: -0.15 -> -0.16; C17 12.30 nlp (points), warning, abstain, epoch 2, excess over the floor: 0.24 -> 0.25; C18 12.30 nlp (points), warning, abstain, epoch 2, excess over the floor 95% CI, lower end: -0.20 -> -0.21; C19 12.30 nlp (points), successive halving (factor 3), start 2, difference from the static choice 95% CI, lower end: -2.97 -> -2.98; C20 12.31, NLP floor sentence (over the 9 seeds), range, lower end: 0.33 -> 0.34

_Read: apart from exact ties, no Paper C table contradicts its data. The floor's tie-breaking rule
moves it from 0.0003 to 0.0005 on 3 tied decisions; 12.31's item 5(b) holds for the 10-epoch reruns,
and on the recorded 3-epoch runs only for the early leader at epoch 3; 20 exact ties are printed
toward zero._

### 15.7 Follow-up: Paper C (sections 12.30, 12.31; 15.2)

Task: the PC-1 and PC-5 questions of 15.5. Evidence class: post hoc; the values are in parts F2 and
F4 of the report in 15.5.

Corrections:

- PC-6 (15.2, PC-1; 12.30). At full precision (the W&B best validation AUC; report part F2) the 3
  decisions tied at 4 dp are not tied: assist2009/2 src:assist2009 0.8898185717070637 against
  src:algebra2006 0.8898129580291839 (gap 5.6e-06); assist2009/42 src:junyi 0.890141957458791
  against src:ednet 0.8900517360885482 (gap 9e-05); bridge2006/2 src:bridge2006 0.7881895089572664
  against src:algebra2006 0.7881806954865563 (gap 8.8e-06). In each the higher one is the pick of
  the floor's rule (H-score order), so at full precision no decision is tied, the pick is that of
  the floor's rule in 21 of 21, and the floor is 0.0003 (0.000252089, zero regret on 15 of 21).
  PC-1's candidate-name value 0.0005 comes only from the 4 dp values; the gaps are small, so the
  full-precision order itself is a difference of a few millionths of AUC in two of the three.
- PC-7 (12.30, 12.30 Read). The spread over the 6 fine-tuning seeds, "seed 1 0.0004, seed 2 0.0009,
  seed 3 0.0001, seed 4 0.0001, seed 5 0.0004, seed 42 0.0003; range 0.0001 to 0.0009", rests on the
  same 3 ties (3 of the 42 target-seed cells tie at 4 dp, and the candidate name picks the source
  with the lower full-precision AUC in each). At full precision no cell ties and the spread is seed
  1 0.0004, seed 2 0.0003, seed 3 0.0001, seed 4 0.0001, seed 5 0.0004, seed 42 0.0001; range 0.0001
  to 0.0004. Both readings are in the report; the 12.30 Read's "0.0001 to 0.0009 over the 6 seeds"
  is the recorded rule's, and at full precision it is 0.0001 to 0.0004.
- PC-8 (15.2, PC-5). Each stored Quick-Tune accuracy the PC-5 cells read lies within 3.61e-06 of 100
  k / n, with n the smallest evaluation-set size (up to 20000) at which all 50 stored values of the
  run lie within 1e-05 of such a multiple (report part F4). n is inferred from the values, not read
  from Quick-Tune's split code. A run whose values are all equal (11, 18 and 152 runs in the three
  sets) fits a coarser grid, so for it n is not an evaluation-set size; every other run has n of at
  least 76. Every inferred n divides the largest n of its task, and the largest deviation is far
  below the smallest grid spacing (0.0177). On these snapped values every Quick-Tune cell of PC-5
  (C3, C4 to C6, C8 to C10) has the same exact value as on the stored binary values, with no change
  of leader, choice or followed set, so the 7 ties hold on both readings. The snapped values remain
  an inference, not a measurement.

_Read: at full precision the 3 ties behind the StudentBERT floor resolve to the floor's own picks,
so the floor is 0.0003 with no ties; the seed spread is 0.0001 to 0.0004 at full precision against
0.0001 to 0.0009 by the recorded rule; the 7 Quick-Tune ties of PC-5 hold on the snapped
accuracies._

### 15.20 Paper C: shrunk H-score against the regularized H-score, Quick-Tune (12.25 to 12.31, 12.34, 15.2)

Task: the 2026-12-17 code audit found that src/estimators/hscore.py with shrink=True (lines 40 to
58) returns tr(Sigma_alpha^-1 Sigma_z), while the published regularized H-score (Ibrahim et al.,
arXiv 2110.06893, Eq. 2, as read in that audit) is H_alpha = (1 - alpha) times that value, with
alpha the Ledoit-Wolf shrinkage of each candidate. Harry decided on 2026-12-22 to compute how the
recorded shrunk H-score results change under the published form where alpha is stored with the score
(stages 0 and 1 of the design). Design: docs/hscore_regularized_correction_design.md (commit
ea9614e, 2026-12-22), committed before the script (commit 480c85b). Evidence class: pre-specified;
the read-outs are descriptive. Run: one CPU job, 12854099, 2026-12-23. The report is
benchmark_final/hscore_regularized_stage1/hscore_regularized_correction_report.md; before any
conversion the job reproduced the recorded outputs on the unconverted scores and stops otherwise.
The recorded sections are not edited: their values are correct for the form the code defines. This
section holds the Paper C part; 15.19 holds the Paper B part.

Files (md5): docs/hscore_regularized_correction_design.md 529e6a70722efcee08c5332f8101f60e,
analysis/hscore_regularized_correction.py 870daa8cb5252d05f33bfb2d711e75af,
tests/test_hscore_regularized_correction.py 811a1ae8d02cdf2fa275cf0e3b33ea26,
src/estimators/hscore.py a52aeac0e6fe032547ce04535dd3492a, src/estimators/hscore_regularized.py
e2f7155ca658f51294ad02466f21bd0b, analysis/qt_reversal.py 1877ad66cf8d54f28fddf358aa9c2791,
analysis/qt_diagnostics.py 8bb9857c7a93b2825c300085d902a585, analysis/qt_model_level.py
498ccccb5d9ed6de7a71417d1a1c40b2, analysis/regret_compute.py fd4288700ffd9af74fe92911371935ae,
analysis/selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, analysis/nlp_budget_extension.py
39d08a0959e4f99f5c01510912b2b840, analysis/noise_floor.py fcc5c16b485fc061a04ff43599851224,
analysis/prior_informed_halving.py 9e8f31704210e0ef6bf2e8fe6c171200, report
hscore_regularized_correction_report.md df6d0a42d31fb74568647d71c4a06213.

Recorded lines this concerns, quoted (section in brackets):

- (12.25) "_Read: under the pre-specified rule, shrunk H-score's choice is overtaken on 85 of 90"
- (12.25) "recommendations, with a mean regret of 56.5 points, more than the 50.9 of a random candidate."
- (12.25) "largely tracks feature dimension (mean Spearman of score with dimension +0.93 for shrunk and +0.88"
- (12.25) "for plain H-score): shrunk H-score picks EfficientNet-B6, BEiT-large, EfficientNet-B7 or SwinV2 on
82 of 90 recommendations."
- (12.26) "(partial +0.04), and its choice does about as well as a random model (mean regret 40.56 against"
- (12.26) "With best-run accuracy, the sensitivity outcome, all correlations are higher (+0.28 to +0.41) and"
- (12.27) "override equals the early leader from 2 epochs on, because H-score's choice is always far behind,"
- (12.27) "of 90 at 3 epochs on NLP), at partial coverage, and on Quick-Tune it follows almost none (0 to 6 of"
- (12.28) "and Quick-Tune at most 6/90."
- (12.28) "on the held-out one: held-out Quick-Tune trusts 0/90 at every shared budget;"
- (12.28) "equal-domain-weight sensitivity analysis finds no qualifying threshold in 5 of the 9 cases; where it"
- (12.28) "differs from the primary rule (NLP held out at 3 epochs, t = -0.35), the held-out regret is 0.570."
- (12.29) "domains (held-out StudentBERT 0.171 at 5 epochs, held-out NLP 0.442 under equal domain weight at 5,"
- (12.31) "not at 1 epoch (-6.98 [-20.84, 7.47] and -8.12 [-21.72, 6.17]), and there the methods read the"
- (12.34) "(0.0012 test AUC on StudentBERT, 2.59 points on NLP, 40.56 top-1 points on Quick-Tune) is reached,"
- (12.34) "3, start 3: -0.22 [-0.36, -0.04], at 0.528 against U's 0.498 GPU-h). On Quick-Tune 9 of 30 have a"
- (12.34) "higher regret (I2 at 6 of 6, 16.55 [6.29, 27.69] to 37.20 [27.09, 47.66]; I1b at start 1, 18.49"
- (12.34) "one (I1a at start 2: -3.63 [-7.07, -0.66] and -5.38 [-10.79, -0.86], at 0.485 and 0.502 against U's"
- (12.34) "and an interval above zero (0.220 [0.113, 0.270], 1265 without a match; 0.098 [0.012, 0.141], 623)."

Report by analysis/hscore_regularized_correction.py (this section's rows and blocks), headings lowered, the title to ####, "Against" put before a section number:

#### Shrunk H-score against the regularized H-score, Stage 1 route (a)

#### 1. Order change per ranking (descriptive)

Top-1: the highest score, ties to the candidate name (regret_compute.py line 81). Spearman between the two forms over the ranking's candidates, average ranks for ties. Alpha spread: largest minus smallest shrinkage in the ranking.

| rankings | n | top-1 changes | Spearman mean | Spearman min | below 1 | undefined | alpha spread median | alpha spread max |
|---|---|---|---|---|---|---|---|---|
| Quick-Tune rule A | 90 | 63/90 | 0.9759 | 0.9043 | 90 | 0 | 0.069404 | 0.167881 |
| Quick-Tune decisions | 90 | 46/90 | 0.9767 | 0.9221 | 90 | 0 | 0.069404 | 0.167881 |

#### 2 and 3. Recomputed numbers and readings

Each changed line: recorded (the reproduction, equal to the recorded outputs), then regularized, at the recorded rounding. Lines that carry input md5s or file names are counted apart and are not results.

##### Against 12.25 estimators and warning rule

Reading: picks change (rankings: Quick-Tune rule A; changed result lines 14; provenance lines 2).
- recorded: | hscore_shrunk | 2022/2022 | 90 | +0.11 | 5/90 | 56.54 |
  regularized: | hscore_shrunk | 2022/2022 | 90 | +0.11 | 8/90 | 52.75 |
- recorded: ## Warning rule on shrunk H-score's choice (90 recommendations, 85 overtaken)
  regularized: ## Warning rule on shrunk H-score's choice (90 recommendations, 82 overtaken)
- recorded: | 0 (H-score alone) | 0 | 0/85 | 0/5 | 90/90 | 56.54 |
  regularized: | 0 (H-score alone) | 0 | 0/82 | 0/8 | 90/90 | 52.75 |
- recorded: | 1 | 0.13 | 82/85 | 5/5 | 3/90 | 25.62 |
  regularized: | 1 | 0.13 | 82/82 | 8/8 | 0/90 | none followed |
- recorded: | 2 | 0.26 | 82/85 | 5/5 | 3/90 | 25.62 |
  regularized: | 2 | 0.26 | 82/82 | 8/8 | 0/90 | none followed |
- recorded: | 3 | 0.38 | 82/85 | 5/5 | 3/90 | 25.62 |
  regularized: | 3 | 0.38 | 82/82 | 8/8 | 0/90 | none followed |
- recorded: | 5 | 0.64 | 82/85 | 1/5 | 7/90 | 1.34 |
  regularized: | 5 | 0.64 | 82/82 | 5/8 | 3/90 | 0.00 |
- recorded: | 10 | 1.28 | 81/85 | 1/5 | 8/90 | 1.83 |
  regularized: | 10 | 1.28 | 82/82 | 5/8 | 3/90 | 0.00 |
- recorded: | 20 | 2.57 | 85/85 | 1/5 | 4/90 | 0.00 |
  regularized: | 20 | 2.57 | 82/82 | 5/8 | 3/90 | 0.00 |
- recorded: | 30 | 3.90 | 82/85 | 1/5 | 7/90 | 1.34 |
  regularized: | 30 | 3.90 | 79/82 | 5/8 | 6/90 | 0.62 |
- recorded: | 40 | 5.26 | 85/85 | 0/5 | 5/90 | 0.00 |
  regularized: | 40 | 5.26 | 82/82 | 0/8 | 8/90 | 0.00 |
- recorded: | 50 | 6.62 | 85/85 | 0/5 | 5/90 | 0.00 |
  regularized: | 50 | 6.62 | 82/82 | 0/8 | 8/90 | 0.00 |
- recorded: - overtaken (85): the decision settles by epoch 1 on 75, by 3 on 75, by 10 on 78, by 50 on 85; median settling epoch 1; compute at settling as a share of 50 epochs for all candidates: median 0.02.
  regularized: - overtaken (82): the decision settles by epoch 1 on 76, by 3 on 76, by 10 on 76, by 50 on 82; median settling epoch 1.0; compute at settling as a share of 50 epochs for all candidates: median 0.02.
- recorded: - not overtaken (5): the decision settles by epoch 1 on 0, by 3 on 0, by 10 on 4, by 50 on 5; median settling epoch 5; compute at settling as a share of 50 epochs for all candidates: median 0.10.
  regularized: - not overtaken (8): the decision settles by epoch 1 on 0, by 3 on 0, by 10 on 3, by 50 on 8; median settling epoch 36.0; compute at settling as a share of 50 epochs for all candidates: median 0.70.

##### Against 12.25 post-hoc diagnostic

Reading: picks change (rankings: Quick-Tune rule A; changed result lines 1; provenance lines 0).
- recorded: hscore_shrunk: picks [('tf_efficientnet_b6_ns', 27), ('beit_large_patch16_512', 25), ('tf_efficientnet_b7_ns', 16), ('swinv2_base_window12to24_192to384_22kft1k', 14), ('beit_base_patch16_384', 6), ('tf_efficientnet_b4_ns', 2)]; mean final of picks 27.7; picks near chance 39/90; mean Spearman of score with dimension +0.93
  regularized: hscore_shrunk: picks [('tf_efficientnet_b7_ns', 51), ('tf_efficientnet_b6_ns', 21), ('beit_large_patch16_512', 12), ('swinv2_base_window12to24_192to384_22kft1k', 3), ('tf_efficientnet_b4_ns', 3)]; mean final of picks 31.5; picks near chance 39/90; mean Spearman of score with dimension +0.95

##### Against 12.26 raw rows

Reading: picks change (rankings: Quick-Tune decisions; changed result lines 3; provenance lines 0).
- recorded outcome median (RESULTS.md line none verbatim)
- recorded | raw | hscore_shrunk | 90 | +0.21 | +0.04 | +0.93 | 6/90 | 40.56 | (RESULTS.md line 2518)
- recorded | raw | hscore | 90 | +0.27 | +0.18 | +0.90 | 7/90 | 26.23 | (RESULTS.md line 2519)
- recorded | raw | logme | 90 | +0.12 | +0.10 | +0.44 | 6/90 | 45.57 | (RESULTS.md line 2520)
- recorded outcome mean (RESULTS.md line none verbatim)
- recorded | raw | hscore_shrunk | 90 | +0.27 | +0.16 | +0.93 | 6/90 | 28.02 | (RESULTS.md line 2531)
- recorded | raw | hscore | 90 | +0.32 | +0.24 | +0.90 | 7/90 | 18.88 | (RESULTS.md line 2532)
- recorded | raw | logme | 90 | +0.19 | +0.21 | +0.44 | 3/90 | 31.11 | (RESULTS.md line 2533)
- recorded outcome best (RESULTS.md line none verbatim)
- recorded | raw | hscore_shrunk | 90 | +0.34 | +0.32 | +0.93 | 22/90 | 14.42 | (RESULTS.md line 2544)
- recorded | raw | hscore | 90 | +0.31 | +0.24 | +0.90 | 13/90 | 13.52 | (RESULTS.md line 2545)
- recorded | raw | logme | 90 | +0.28 | +0.36 | +0.44 | 9/90 | 11.94 | (RESULTS.md line 2546)
- recorded: | raw | hscore_shrunk | 90 | +0.21 | +0.04 | +0.93 | 6/90 | 40.56 |
  regularized: | raw | hscore_shrunk | 90 | +0.21 | +0.00 | +0.94 | 3/90 | 41.98 |
- recorded: | raw | hscore_shrunk | 90 | +0.27 | +0.16 | +0.93 | 6/90 | 28.02 |
  regularized: | raw | hscore_shrunk | 90 | +0.27 | +0.13 | +0.94 | 6/90 | 31.25 |
- recorded: | raw | hscore_shrunk | 90 | +0.34 | +0.32 | +0.93 | 22/90 | 14.42 |
  regularized: | raw | hscore_shrunk | 90 | +0.32 | +0.28 | +0.94 | 4/90 | 25.82 |

##### Against 12.27 Quick-Tune block

Reading: picks change (rankings: Quick-Tune decisions; changed result lines 18; provenance lines 2).
- recorded: | static H-score |  | 0.040 | 90/90 | 40.56 [30.41, 51.01] | 6 |  |
  regularized: | static H-score |  | 0.040 | 90/90 | 41.98 [32.24, 51.77] | 3 |  |
- recorded: | override rule | epoch 1 | 0.094 | 90/90 | 32.44 [23.62, 41.64] | 12 |  |
  regularized: | override rule | epoch 1 | 0.094 | 90/90 | 33.20 [24.04, 42.53] | 12 |  |
- recorded: | warning, abstain | epoch 1 | 0.094 | 3/90 | 16.56 [16.56, 16.56] | 0 |  |
  regularized: | warning, abstain | epoch 1 | 0.094 | 0/90 | nan [nan, nan] | 0 |  |
- recorded: | warning, abstain | epoch 2 | 0.189 | 0/90 | nan [nan, nan] | 0 |  |
  regularized: | warning, abstain | epoch 2 | 0.189 | 3/90 | 0.94 [0.94, 0.94] | 0 |  |
- recorded: | early leader | epoch 5 | 0.474 | 90/90 | 9.79 [5.01, 15.74] | 36 |  |
  regularized: | early leader | epoch 5 | 0.474 | 90/90 | 9.79 [5.01, 15.74] | 36 | yes |
- recorded: | override rule | epoch 5 | 0.474 | 90/90 | 9.79 [5.01, 15.74] | 36 |  |
  regularized: | override rule | epoch 5 | 0.474 | 90/90 | 9.79 [5.01, 15.74] | 36 | yes |
- recorded: | warning, abstain | epoch 5 | 0.474 | 3/90 | 0.00 [0.00, 0.00] | 3 |  |
  regularized: | warning, abstain | epoch 5 | 0.474 | 0/90 | nan [nan, nan] | 0 |  |
- recorded: | warning, abstain | epoch 10 | 0.953 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
  regularized: | warning, abstain | epoch 10 | 0.953 | 3/90 | 0.00 [0.00, 0.00] | 3 |  |
- recorded: | warning, abstain | epoch 20 | 1.911 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
  regularized: | warning, abstain | epoch 20 | 1.911 | 3/90 | 0.00 [0.00, 0.00] | 3 |  |
- recorded: | early leader | epoch 30 | 2.901 | 90/90 | 0.25 [0.00, 0.62] | 81 | yes |
  regularized: | early leader | epoch 30 | 2.901 | 90/90 | 0.10 [0.00, 0.29] | 84 | yes |
- recorded: | override rule | epoch 30 | 2.901 | 90/90 | 0.25 [0.00, 0.62] | 81 | yes |
  regularized: | override rule | epoch 30 | 2.901 | 90/90 | 0.14 [0.00, 0.33] | 81 |  |
- recorded: | warning, abstain | epoch 30 | 2.901 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
  regularized: | warning, abstain | epoch 30 | 2.901 | 3/90 | 0.00 [0.00, 0.00] | 3 |  |
- recorded: | override rule | epoch 40 | 3.923 | 90/90 | 0.02 [0.00, 0.06] | 87 | yes |
  regularized: | override rule | epoch 40 | 3.923 | 90/90 | 0.05 [0.00, 0.14] | 84 |  |
- recorded: | warning, abstain | epoch 40 | 3.923 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
  regularized: | warning, abstain | epoch 40 | 3.923 | 3/90 | 0.00 [0.00, 0.00] | 3 |  |
- recorded: | warning, abstain | epoch 50 | 4.946 | 6/90 | 0.00 [0.00, 0.00] | 6 |  |
  regularized: | warning, abstain | epoch 50 | 4.946 | 3/90 | 0.00 [0.00, 0.00] | 3 |  |
- recorded: | successive halving | start 1 | 0.417 | 90/90 | 9.30 [5.42, 13.56] | 36 | yes |
  regularized: | successive halving | start 1 | 0.419 | 90/90 | 11.76 [6.50, 18.09] | 33 |  |
- recorded: | successive halving (factor 3) | start 1 | 0.287 | 90/90 | 11.65 [6.68, 17.76] | 27 | yes |
  regularized: | successive halving (factor 3) | start 1 | 0.290 | 90/90 | 11.65 [6.68, 17.76] | 27 | yes |
- recorded: | successive halving (factor 3) | start 2 | 0.657 | 90/90 | 4.28 [2.13, 6.77] | 48 | yes |
  regularized: | successive halving (factor 3) | start 2 | 0.656 | 90/90 | 4.28 [2.13, 6.77] | 48 | yes |

##### Against 12.28

Reading: picks change (rankings: Quick-Tune decisions; changed result lines 19; provenance lines 2).
- recorded: | 0 (trust all) | 0.000 | 0.000 | 90/90, 1.000 [1.000, 1.000] | 40.56 [30.41, 51.01] | 0.927 [0.695, 1.166] | n/a | epoch 1: 33.58 at 0.094 | start 1: 9.30 at 0.417 | start 1: 11.65 at 0.287 |
  regularized: | 0 (trust all) | 0.000 | 0.000 | 90/90, 1.000 [1.000, 1.000] | 41.98 [32.24, 51.77] | 0.959 [0.737, 1.183] | n/a | epoch 1: 33.58 at 0.094 | start 1: 11.76 at 0.419 | start 1: 11.65 at 0.290 |
- recorded: | epoch 1 | 0.094 | 0.019 | 3/90, 0.033 [0.000, 0.100] | 16.56 [16.56, 16.56] | 0.378 [0.378, 0.378] | 0.815 (from 0.033) | epoch 1: 33.58 at 0.094 | start 1: 9.30 at 0.417 | start 1: 11.65 at 0.287 |
  regularized: | epoch 1 | 0.094 | 0.019 | 0/90, 0.000 [0.000, 0.000] | n/a | n/a | 1.016 (from 0.011) | epoch 1: 33.58 at 0.094 | start 1: 11.76 at 0.419 | start 1: 11.65 at 0.290 |
- recorded: | epoch 2 | 0.189 | 0.038 | 0/90, 0.000 [0.000, 0.000] | n/a | n/a | 0.710 (from 0.033) | epoch 2: 15.18 at 0.189 | start 1: 9.30 at 0.417 | start 1: 11.65 at 0.287 |
  regularized: | epoch 2 | 0.189 | 0.038 | 3/90, 0.033 [0.000, 0.100] | 0.94 [0.94, 0.94] | 0.021 [0.021, 0.021] | 0.769 (from 0.033) | epoch 2: 15.18 at 0.189 | start 1: 11.76 at 0.419 | start 1: 11.65 at 0.290 |
- recorded: | epoch 3 | 0.283 | 0.057 | 0/90, 0.000 [0.000, 0.000] | n/a | n/a | 0.571 (from 0.033) | epoch 3: 13.20 at 0.283 | start 1: 9.30 at 0.417 | start 1: 11.65 at 0.287 |
  regularized: | epoch 3 | 0.283 | 0.057 | 0/90, 0.000 [0.000, 0.000] | n/a | n/a | 0.682 (from 0.033) | epoch 3: 13.20 at 0.283 | start 1: 11.76 at 0.419 | start 1: 11.65 at 0.290 |
- recorded: | epoch 5 | 0.474 | 0.096 | 3/90, 0.033 [0.000, 0.100] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.520 (from 0.033) | epoch 5: 9.79 at 0.474 | start 1: 9.30 at 0.417 | start 2: 4.28 at 0.657 |
  regularized: | epoch 5 | 0.474 | 0.096 | 0/90, 0.000 [0.000, 0.000] | n/a | n/a | 0.580 (from 0.033) | epoch 5: 9.79 at 0.474 | start 1: 11.76 at 0.419 | start 2: 4.28 at 0.656 |
- recorded: | epoch 10 | 0.953 | 0.193 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.438 (from 0.033) | epoch 10: 1.06 at 0.953 | start 2: 2.51 at 0.932 | start 3: 3.43 at 0.987 |
  regularized: | epoch 10 | 0.953 | 0.193 | 3/90, 0.033 [0.000, 0.100] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.514 (from 0.033) | epoch 10: 1.06 at 0.953 | start 2: 2.51 at 0.932 | start 3: 3.43 at 0.987 |
- recorded: | epoch 20 | 1.911 | 0.386 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.423 (from 0.067) | epoch 20: 1.08 at 1.911 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
  regularized: | epoch 20 | 1.911 | 0.386 | 3/90, 0.033 [0.000, 0.100] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.476 (from 0.033) | epoch 20: 1.08 at 1.911 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
- recorded: | epoch 30 | 2.901 | 0.587 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.428 (from 0.033) | epoch 30: 0.25 at 2.901 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
  regularized: | epoch 30 | 2.901 | 0.587 | 3/90, 0.033 [0.000, 0.100] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.480 (from 0.033) | epoch 30: 0.10 at 2.901 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
- recorded: | epoch 40 | 3.923 | 0.793 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.416 (from 0.033) | epoch 40: 0.02 at 3.923 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
  regularized: | epoch 40 | 3.923 | 0.793 | 3/90, 0.033 [0.000, 0.100] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.468 (from 0.033) | epoch 40: 0.02 at 3.923 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
- recorded: | epoch 50 | 4.946 | 1.000 | 6/90, 0.067 [0.000, 0.167] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.433 (from 0.033) | epoch 50: 0.00 at 4.946 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
  regularized: | epoch 50 | 4.946 | 1.000 | 3/90, 0.033 [0.000, 0.100] | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 0.473 (from 0.033) | epoch 50: 0.00 at 4.946 | start 3: 2.67 at 1.459 | start 3: 3.43 at 0.987 |
- recorded: | epoch 2 | studentbert | primary (by decision) | 0.30 [0.25, 0.30] | 0.017, 0.000 | 4/21, 0.190 [0.000, 0.476] | 0.017 [0.000, 0.070] | 5/21, 0.238 [0.000, 0.524]; 0.028 [0.000, 0.070] | -0.10 [-0.25, -0.10] | 17/21, 0.810 [0.524, 1.000] | 0.099 [0.012, 0.217] |
  regularized: | epoch 2 | studentbert | primary (by decision) | 0.30 [0.25, 0.30] | 0.033, 0.011 | 4/21, 0.190 [0.000, 0.476] | 0.017 [0.000, 0.070] | 5/21, 0.238 [0.000, 0.524]; 0.028 [0.000, 0.070] | -0.10 [-0.25, -0.10] | 17/21, 0.810 [0.524, 1.000] | 0.099 [0.012, 0.217] |
- recorded: | epoch 2 | studentbert | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | n/a | -0.10 [-0.25, -0.10] | 17/21, 0.810 [0.524, 1.000] | 0.099 [0.012, 0.217] |
  regularized: | epoch 2 | studentbert | sensitivity analysis (equal domain weight) | 0.30 [0.25, 0.30] | 0.033, 0.011 | 4/21, 0.190 [0.000, 0.476] | 0.017 [0.000, 0.070] | 5/21, 0.238 [0.000, 0.524]; 0.028 [0.000, 0.070] | -0.10 [-0.25, -0.10] | 17/21, 0.810 [0.524, 1.000] | 0.099 [0.012, 0.217] |
- recorded: | epoch 2 | nlp | primary (by decision) | -0.10 [-0.25, -0.10] | 0.153, 0.099 | 29/90, 0.322 [0.200, 0.522] | 0.473 [0.084, 1.215] | 46/90, 0.511 [0.356, 0.733]; 0.534 [0.165, 1.089] | 0.30 [0.25, 0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
  regularized: | epoch 2 | nlp | primary (by decision) | -0.10 [-0.25, -0.10] | 0.180, 0.087 | 29/90, 0.322 [0.200, 0.522] | 0.473 [0.084, 1.215] | 46/90, 0.511 [0.356, 0.733]; 0.534 [0.165, 1.089] | 0.30 [0.25, 0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
- recorded: | epoch 2 | nlp | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | n/a | 0.30 [0.25, 0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
  regularized: | epoch 2 | nlp | sensitivity analysis (equal domain weight) | -0.30 [-0.35, -0.30] | 0.445, 0.096 | 50/90, 0.556 [0.378, 0.756] | 0.572 [0.184, 1.093] | 54/90, 0.600 [0.411, 0.789]; 0.621 [0.218, 1.139] | 0.30 [0.25, 0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
- recorded: | epoch 2 | quicktune | primary (by decision) | 0.25 [0.25, 0.25] | 0.072, 0.017 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | -0.40 [-0.45, -0.40] | 3/90, 0.033 [0.000, 0.100] | 0.057 [0.057, 0.057] |
  regularized: | epoch 2 | quicktune | primary (by decision) | 0.25 [0.25, 0.25] | 0.072, 0.017 | 3/90, 0.033 [0.000, 0.100] | 0.021 [0.021, 0.021] | 3/90, 0.033 [0.000, 0.100]; 0.021 [0.021, 0.021] | 0.35 [-0.45, 0.35] | 3/90, 0.033 [0.000, 0.100] | 0.021 [0.021, 0.021] |
- recorded: | epoch 2 | quicktune | sensitivity analysis (equal domain weight) | 0.25 [0.25, 0.25] | 0.136, 0.014 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | -0.40 [-0.45, -0.40] | 3/90, 0.033 [0.000, 0.100] | 0.057 [0.057, 0.057] |
  regularized: | epoch 2 | quicktune | sensitivity analysis (equal domain weight) | 0.25 [0.25, 0.25] | 0.136, 0.014 | 3/90, 0.033 [0.000, 0.100] | 0.021 [0.021, 0.021] | 3/90, 0.033 [0.000, 0.100]; 0.021 [0.021, 0.021] | 0.35 [-0.45, 0.35] | 3/90, 0.033 [0.000, 0.100] | 0.021 [0.021, 0.021] |
- recorded: | epoch 3 | nlp | sensitivity analysis (equal domain weight) | -0.35 [-0.35, -0.35] | 0.493, 0.076 | 54/90, 0.600 [0.378, 0.822] | 0.570 [0.227, 1.104] | 54/90, 0.600 [0.378, 0.822]; 0.570 [0.227, 1.104] | 0.10 [0.10, 0.10] | 17/90, 0.189 [0.044, 0.411] | 0.075 [0.000, 0.479] |
  regularized: | epoch 3 | nlp | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | n/a | 0.10 [0.10, 0.10] | 17/90, 0.189 [0.044, 0.411] | 0.075 [0.000, 0.479] |
- recorded: | epoch 3 | quicktune | primary (by decision) | 0.15 [0.15, 0.15] | 0.162, 0.071 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | -0.30 [-0.35, -0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
  regularized: | epoch 3 | quicktune | primary (by decision) | 0.15 [0.15, 0.15] | 0.162, 0.071 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | none | n/a | n/a |
- recorded: | epoch 3 | quicktune | sensitivity analysis (equal domain weight) | 0.15 [0.15, 0.15] | 0.191, 0.049 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | -0.30 [-0.35, -0.30] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
  regularized: | epoch 3 | quicktune | sensitivity analysis (equal domain weight) | 0.15 [0.15, 0.15] | 0.191, 0.049 | 0/90, 0.000 [0.000, 0.000] | n/a | 0/90, 0.000 [0.000, 0.000]; n/a | none | n/a | n/a |

##### Against 12.29 item 5

Reading: picks change (rankings: Quick-Tune decisions; changed result lines 12; provenance lines 1).
- recorded: | epoch 5 | studentbert | primary (by decision) | 0.10 [0.10, 0.10] | 0.094, 0.038 | 8/21, 0.381 [0.095, 0.714] | 0.171 [0.000, 0.685] | 0.15 [0.15, 0.15] | 7/21, 0.333 [0.048, 0.667] | 0.000 [0.000, 0.000] |
  regularized: | epoch 5 | studentbert | primary (by decision) | 0.10 [0.10, 0.10] | 0.078, 0.046 | 8/21, 0.381 [0.095, 0.714] | 0.171 [0.000, 0.685] | 0.15 [0.15, 0.15] | 7/21, 0.333 [0.048, 0.667] | 0.000 [0.000, 0.000] |
- recorded: | epoch 5 | studentbert | sensitivity analysis (equal domain weight) | 0.05 [0.05, 0.05] | 0.122, 0.067 | 10/21, 0.476 [0.143, 0.857] | 0.137 [0.000, 0.343] | 0.15 [0.15, 0.15] | 7/21, 0.333 [0.048, 0.667] | 0.000 [0.000, 0.000] |
  regularized: | epoch 5 | studentbert | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | 0.15 [0.15, 0.15] | 7/21, 0.333 [0.048, 0.667] | 0.000 [0.000, 0.000] |
- recorded: | epoch 5 | nlp | primary (by decision) | 0.15 [0.15, 0.15] | 0.090, 0.000 | 12/90, 0.133 [0.011, 0.322] | 0.053 [0.000, 0.639] | 0.10 [0.10, 0.10] | 14/90, 0.156 [0.011, 0.389] | 0.046 [0.000, 0.639] |
  regularized: | epoch 5 | nlp | primary (by decision) | 0.15 [0.15, 0.15] | 0.063, 0.000 | 12/90, 0.133 [0.011, 0.322] | 0.053 [0.000, 0.639] | 0.10 [0.10, 0.10] | 14/90, 0.156 [0.011, 0.389] | 0.046 [0.000, 0.639] |
- recorded: | epoch 5 | nlp | sensitivity analysis (equal domain weight) | -0.30 [-0.30, -0.30] | 0.493, 0.086 | 49/90, 0.544 [0.278, 0.811] | 0.442 [0.132, 0.982] | 0.10 [0.10, 0.10] | 14/90, 0.156 [0.011, 0.389] | 0.046 [0.000, 0.639] |
  regularized: | epoch 5 | nlp | sensitivity analysis (equal domain weight) | none | n/a | n/a | n/a | 0.10 [0.10, 0.10] | 14/90, 0.156 [0.011, 0.389] | 0.046 [0.000, 0.639] |
- recorded: | epoch 5 | quicktune | primary (by decision) | 0.10 [0.10, 0.10] | 0.198, 0.091 | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] | 0.35 [-0.30, 0.35] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
  regularized: | epoch 5 | quicktune | primary (by decision) | 0.10 [0.10, 0.10] | 0.198, 0.091 | 0/90, 0.000 [0.000, 0.000] | n/a | none | n/a | n/a |
- recorded: | epoch 5 | quicktune | sensitivity analysis (equal domain weight) | 0.15 [0.15, 0.15] | 0.233, 0.027 | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] | 0.35 [-0.30, 0.35] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
  regularized: | epoch 5 | quicktune | sensitivity analysis (equal domain weight) | 0.15 [0.15, 0.15] | 0.233, 0.027 | 0/90, 0.000 [0.000, 0.000] | n/a | none | n/a | n/a |
- recorded: | epoch 10 | studentbert | primary (by decision) | 0.05 [0.05, 0.05] | 0.150, 0.094 | 4/21, 0.190 [0.048, 0.381] | 0.057 [0.000, 0.229] | 0.00 [0.00, 0.00] | 5/21, 0.238 [0.048, 0.476] | 0.092 [0.000, 0.229] |
  regularized: | epoch 10 | studentbert | primary (by decision) | 0.60 [0.45, 0.60] | 0.006, 0.000 | 0/21, 0.000 [0.000, 0.000] | n/a | 0.00 [0.00, 0.00] | 5/21, 0.238 [0.048, 0.476] | 0.092 [0.000, 0.229] |
- recorded: | epoch 10 | studentbert | sensitivity analysis (equal domain weight) | -0.10 [-0.10, -0.10] | 0.217, 0.098 | 10/21, 0.476 [0.190, 0.714] | 0.269 [0.075, 0.412] | 0.00 [0.00, 0.00] | 5/21, 0.238 [0.048, 0.476] | 0.092 [0.000, 0.229] |
  regularized: | epoch 10 | studentbert | sensitivity analysis (equal domain weight) | -0.10 [-0.10, -0.10] | 0.200, 0.098 | 10/21, 0.476 [0.190, 0.714] | 0.269 [0.075, 0.412] | 0.00 [0.00, 0.00] | 5/21, 0.238 [0.048, 0.476] | 0.092 [0.000, 0.229] |
- recorded: | epoch 10 | nlp | primary (by decision) | 0.00 [0.00, 0.00] | 0.099, 0.042 | 29/90, 0.322 [0.144, 0.556] | 0.223 [0.000, 0.540] | 0.60 [0.45, 0.60] | 1/90, 0.011 [0.000, 0.033] | 0.000 [0.000, 0.000] |
  regularized: | epoch 10 | nlp | primary (by decision) | 0.00 [0.00, 0.00] | 0.072, 0.057 | 29/90, 0.322 [0.144, 0.556] | 0.223 [0.000, 0.540] | 0.60 [0.45, 0.60] | 1/90, 0.011 [0.000, 0.033] | 0.000 [0.000, 0.000] |
- recorded: | epoch 10 | nlp | sensitivity analysis (equal domain weight) | 0.00 [0.00, 0.00] | 0.152, 0.046 | 29/90, 0.322 [0.144, 0.556] | 0.223 [0.000, 0.540] | 0.60 [0.45, 0.60] | 1/90, 0.011 [0.000, 0.033] | 0.000 [0.000, 0.000] |
  regularized: | epoch 10 | nlp | sensitivity analysis (equal domain weight) | 0.00 [0.00, 0.00] | 0.136, 0.046 | 29/90, 0.322 [0.144, 0.556] | 0.223 [0.000, 0.540] | 0.60 [0.45, 0.60] | 1/90, 0.011 [0.000, 0.033] | 0.000 [0.000, 0.000] |
- recorded: | epoch 10 | quicktune | primary (by decision) | 0.60 [0.45, 0.60] | 0.009, 0.000 | 0/90, 0.000 [0.000, 0.000] | n/a | -0.30 [-0.30, -0.30] | 12/90, 0.133 [0.033, 0.267] | 0.050 [0.000, 0.107] |
  regularized: | epoch 10 | quicktune | primary (by decision) | 0.60 [0.45, 0.60] | 0.009, 0.000 | 0/90, 0.000 [0.000, 0.000] | n/a | 0.05 [-0.30, 0.05] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
- recorded: | epoch 10 | quicktune | sensitivity analysis (equal domain weight) | 0.05 [0.05, 0.05] | 0.212, 0.089 | 6/90, 0.067 [0.000, 0.167] | 0.000 [0.000, 0.000] | -0.30 [-0.30, -0.30] | 12/90, 0.133 [0.033, 0.267] | 0.050 [0.000, 0.107] |
  regularized: | epoch 10 | quicktune | sensitivity analysis (equal domain weight) | 0.05 [0.05, 0.05] | 0.212, 0.089 | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] | 0.05 [-0.30, 0.05] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
- interval includes zero [False, True, False, False, True] -> [False, True, True, True, True]: | epoch 10 | quicktune | primary (by decision) | 0.60 [0.45, 0.60] | 0.009, 0.000 | 0/90, 0.000 [0.000, 0.000] | n/a | 0.05 [-0.30, 0.05] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |
- interval includes zero [False, True, True, False, False, True] -> [False, True, True, True, True, True]: | epoch 10 | quicktune | sensitivity analysis (equal domain weight) | 0.05 [0.05, 0.05] | 0.212, 0.089 | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] | 0.05 [-0.30, 0.05] | 3/90, 0.033 [0.000, 0.100] | 0.000 [0.000, 0.000] |

##### Against 12.30 Quick-Tune block

Reading: picks change (rankings: Quick-Tune decisions; changed result lines 33; provenance lines 2).
- recorded: | static H-score |  | 90/90 | 0.040 | 40.56 | 23.62 | 16.95 [8.59, 25.53] | 0.387 [0.196, 0.584] | above the floor | n/a |
  regularized: | static H-score |  | 90/90 | 0.040 | 41.98 | 23.62 | 18.36 [9.29, 27.41] | 0.420 [0.212, 0.626] | above the floor | n/a |
- recorded: | early leader | epoch 1 | 90/90 | 0.094 | 33.58 | 23.62 | 9.96 [-0.27, 20.44] | 0.228 [-0.006, 0.467] | not distinguishable from the floor | -6.98 [-20.84, 7.47] |
  regularized: | early leader | epoch 1 | 90/90 | 0.094 | 33.58 | 23.62 | 9.96 [-0.27, 20.44] | 0.228 [-0.006, 0.467] | not distinguishable from the floor | -8.40 [-21.14, 4.21] |
- recorded: | override rule | epoch 1 | 90/90 | 0.094 | 32.44 | 23.62 | 8.83 [-1.15, 19.27] | 0.202 [-0.026, 0.440] | not distinguishable from the floor | -8.12 [-21.72, 6.17] |
  regularized: | override rule | epoch 1 | 90/90 | 0.094 | 33.20 | 23.62 | 9.58 [-0.48, 20.04] | 0.219 [-0.011, 0.458] | not distinguishable from the floor | -8.78 [-21.54, 3.77] |
- recorded: | warning, abstain | epoch 1 | 3/90 | 0.094 | 16.56 | 9.72 | 6.84 [6.84, 6.84] | 0.156 [0.156, 0.156] | above the floor | 0.00 [0.00, 0.00] |
  regularized: | warning, abstain | epoch 1 | 0 | 0.094 | n/a | n/a | n/a | n/a | n/a | n/a |
- recorded: | early leader | epoch 2 | 90/90 | 0.189 | 15.18 | 23.62 | -8.44 [-14.96, -1.60] | -0.193 [-0.342, -0.036] | below the floor | -25.39 [-36.86, -14.01] |
  regularized: | early leader | epoch 2 | 90/90 | 0.189 | 15.18 | 23.62 | -8.44 [-14.96, -1.60] | -0.193 [-0.342, -0.036] | below the floor | -26.80 [-36.29, -17.39] |
- recorded: | override rule | epoch 2 | 90/90 | 0.189 | 15.18 | 23.62 | -8.44 [-14.96, -1.60] | -0.193 [-0.342, -0.036] | below the floor | -25.39 [-36.86, -14.01] |
  regularized: | override rule | epoch 2 | 90/90 | 0.189 | 15.18 | 23.62 | -8.44 [-14.96, -1.60] | -0.193 [-0.342, -0.036] | below the floor | -26.80 [-36.29, -17.39] |
- recorded: | warning, abstain | epoch 2 | 0 | 0.189 | n/a | n/a | n/a | n/a | n/a | n/a |
  regularized: | warning, abstain | epoch 2 | 3/90 | 0.189 | 0.94 | 20.77 | -19.83 [-19.83, -19.83] | -0.453 [-0.453, -0.453] | below the floor | 0.00 [0.00, 0.00] |
- recorded: | early leader | epoch 3 | 90/90 | 0.283 | 13.20 | 23.62 | -10.42 [-16.87, -3.49] | -0.238 [-0.386, -0.080] | below the floor | -27.37 [-39.26, -15.42] |
  regularized: | early leader | epoch 3 | 90/90 | 0.283 | 13.20 | 23.62 | -10.42 [-16.87, -3.49] | -0.238 [-0.386, -0.080] | below the floor | -28.78 [-39.19, -18.34] |
- recorded: | override rule | epoch 3 | 90/90 | 0.283 | 13.20 | 23.62 | -10.42 [-16.87, -3.49] | -0.238 [-0.386, -0.080] | below the floor | -27.37 [-39.26, -15.42] |
  regularized: | override rule | epoch 3 | 90/90 | 0.283 | 13.20 | 23.62 | -10.42 [-16.87, -3.49] | -0.238 [-0.386, -0.080] | below the floor | -28.78 [-39.19, -18.34] |
- recorded: | early leader | epoch 5 | 90/90 | 0.474 | 9.79 | 23.62 | -13.83 [-19.90, -7.50] | -0.316 [-0.455, -0.171] | below the floor | -30.77 [-41.70, -19.85] |
  regularized: | early leader | epoch 5 | 90/90 | 0.474 | 9.79 | 23.62 | -13.83 [-19.90, -7.50] | -0.316 [-0.455, -0.171] | below the floor | -32.19 [-42.87, -21.54] |
- recorded: | override rule | epoch 5 | 90/90 | 0.474 | 9.79 | 23.62 | -13.83 [-19.90, -7.50] | -0.316 [-0.455, -0.171] | below the floor | -30.77 [-41.70, -19.85] |
  regularized: | override rule | epoch 5 | 90/90 | 0.474 | 9.79 | 23.62 | -13.83 [-19.90, -7.50] | -0.316 [-0.455, -0.171] | below the floor | -32.19 [-42.87, -21.54] |
- recorded: | warning, abstain | epoch 5 | 3/90 | 0.474 | 0.00 | 8.69 | -8.69 [-8.69, -8.69] | -0.199 [-0.199, -0.199] | below the floor | 0.00 [0.00, 0.00] |
  regularized: | warning, abstain | epoch 5 | 0 | 0.474 | n/a | n/a | n/a | n/a | n/a | n/a |
- recorded: | early leader | epoch 10 | 90/90 | 0.953 | 1.06 | 23.62 | -22.55 [-26.96, -18.06] | -0.515 [-0.616, -0.413] | below the floor | -39.50 [-50.09, -29.24] |
  regularized: | early leader | epoch 10 | 90/90 | 0.953 | 1.06 | 23.62 | -22.55 [-26.96, -18.06] | -0.515 [-0.616, -0.413] | below the floor | -40.91 [-50.65, -31.17] |
- recorded: | override rule | epoch 10 | 90/90 | 0.953 | 1.06 | 23.62 | -22.55 [-26.96, -18.06] | -0.515 [-0.616, -0.413] | below the floor | -39.50 [-50.09, -29.24] |
  regularized: | override rule | epoch 10 | 90/90 | 0.953 | 1.06 | 23.62 | -22.55 [-26.96, -18.06] | -0.515 [-0.616, -0.413] | below the floor | -40.91 [-50.65, -31.17] |
- recorded: | warning, abstain | epoch 10 | 6/90 | 0.953 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
  regularized: | warning, abstain | epoch 10 | 3/90 | 0.953 | 0.00 | 18.87 | -18.87 [-18.87, -18.87] | -0.431 [-0.431, -0.431] | below the floor | 0.00 [0.00, 0.00] |
- recorded: | early leader | epoch 20 | 90/90 | 1.911 | 1.08 | 23.62 | -22.53 [-26.83, -18.11] | -0.515 [-0.613, -0.414] | below the floor | -39.48 [-50.23, -29.06] |
  regularized: | early leader | epoch 20 | 90/90 | 1.911 | 1.08 | 23.62 | -22.53 [-26.83, -18.11] | -0.515 [-0.613, -0.414] | below the floor | -40.89 [-50.95, -30.84] |
- recorded: | override rule | epoch 20 | 90/90 | 1.911 | 1.08 | 23.62 | -22.53 [-26.83, -18.11] | -0.515 [-0.613, -0.414] | below the floor | -39.48 [-50.23, -29.06] |
  regularized: | override rule | epoch 20 | 90/90 | 1.911 | 1.08 | 23.62 | -22.53 [-26.83, -18.11] | -0.515 [-0.613, -0.414] | below the floor | -40.89 [-50.95, -30.84] |
- recorded: | warning, abstain | epoch 20 | 6/90 | 1.911 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
  regularized: | warning, abstain | epoch 20 | 3/90 | 1.911 | 0.00 | 18.87 | -18.87 [-18.87, -18.87] | -0.431 [-0.431, -0.431] | below the floor | 0.00 [0.00, 0.00] |
- recorded: | early leader | epoch 30 | 90/90 | 2.901 | 0.25 | 23.62 | -23.37 [-27.27, -19.43] | -0.534 [-0.623, -0.444] | below the floor | -40.31 [-50.68, -30.18] |
  regularized: | early leader | epoch 30 | 90/90 | 2.901 | 0.10 | 23.62 | -23.51 [-27.50, -19.52] | -0.537 [-0.628, -0.446] | below the floor | -41.87 [-51.72, -32.11] |
- recorded: | override rule | epoch 30 | 90/90 | 2.901 | 0.25 | 23.62 | -23.37 [-27.27, -19.43] | -0.534 [-0.623, -0.444] | below the floor | -40.31 [-50.68, -30.18] |
  regularized: | override rule | epoch 30 | 90/90 | 2.901 | 0.14 | 23.62 | -23.48 [-27.46, -19.48] | -0.537 [-0.627, -0.445] | below the floor | -41.84 [-51.70, -32.08] |
- recorded: | warning, abstain | epoch 30 | 6/90 | 2.901 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
  regularized: | warning, abstain | epoch 30 | 3/90 | 2.901 | 0.00 | 18.87 | -18.87 [-18.87, -18.87] | -0.431 [-0.431, -0.431] | below the floor | 0.00 [0.00, 0.00] |
- recorded: | early leader | epoch 40 | 90/90 | 3.923 | 0.02 | 23.62 | -23.59 [-27.60, -19.57] | -0.539 [-0.631, -0.447] | below the floor | -40.54 [-50.95, -30.39] |
  regularized: | early leader | epoch 40 | 90/90 | 3.923 | 0.02 | 23.62 | -23.59 [-27.60, -19.57] | -0.539 [-0.631, -0.447] | below the floor | -41.96 [-51.73, -32.24] |
- recorded: | override rule | epoch 40 | 90/90 | 3.923 | 0.02 | 23.62 | -23.59 [-27.60, -19.57] | -0.539 [-0.631, -0.447] | below the floor | -40.54 [-50.95, -30.39] |
  regularized: | override rule | epoch 40 | 90/90 | 3.923 | 0.05 | 23.62 | -23.56 [-27.56, -19.52] | -0.538 [-0.630, -0.446] | below the floor | -41.92 [-51.73, -32.17] |
- recorded: | warning, abstain | epoch 40 | 6/90 | 3.923 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
  regularized: | warning, abstain | epoch 40 | 3/90 | 3.923 | 0.00 | 18.87 | -18.87 [-18.87, -18.87] | -0.431 [-0.431, -0.431] | below the floor | 0.00 [0.00, 0.00] |
- recorded: | early leader | epoch 50 | 90/90 | 4.946 | 0.00 | 23.62 | -23.62 [-27.62, -19.58] | -0.540 [-0.631, -0.447] | below the floor | -40.56 [-51.01, -30.41] |
  regularized: | early leader | epoch 50 | 90/90 | 4.946 | 0.00 | 23.62 | -23.62 [-27.62, -19.58] | -0.540 [-0.631, -0.447] | below the floor | -41.98 [-51.77, -32.24] |
- recorded: | override rule | epoch 50 | 90/90 | 4.946 | 0.00 | 23.62 | -23.62 [-27.62, -19.58] | -0.540 [-0.631, -0.447] | below the floor | -40.56 [-51.01, -30.41] |
  regularized: | override rule | epoch 50 | 90/90 | 4.946 | 0.00 | 23.62 | -23.62 [-27.62, -19.58] | -0.540 [-0.631, -0.447] | below the floor | -41.98 [-51.77, -32.24] |
- recorded: | warning, abstain | epoch 50 | 6/90 | 4.946 | 0.00 | 13.78 | -13.78 [-18.87, -8.69] | -0.315 [-0.431, -0.199] | below the floor | 0.00 [0.00, 0.00] |
  regularized: | warning, abstain | epoch 50 | 3/90 | 4.946 | 0.00 | 18.87 | -18.87 [-18.87, -18.87] | -0.431 [-0.431, -0.431] | below the floor | 0.00 [0.00, 0.00] |
- recorded: | successive halving | start 1 | 90/90 | 0.417 | 9.30 | 23.62 | -14.31 [-19.41, -9.15] | -0.327 [-0.444, -0.209] | below the floor | -31.26 [-42.64, -19.98] |
  regularized: | successive halving | start 1 | 90/90 | 0.419 | 11.76 | 23.62 | -11.86 [-17.67, -5.82] | -0.271 [-0.404, -0.133] | below the floor | -30.22 [-41.05, -19.51] |
- recorded: | successive halving | start 2 | 90/90 | 0.932 | 2.51 | 23.62 | -21.11 [-25.91, -16.21] | -0.482 [-0.592, -0.371] | below the floor | -38.05 [-49.30, -26.93] |
  regularized: | successive halving | start 2 | 90/90 | 0.932 | 2.51 | 23.62 | -21.11 [-25.91, -16.21] | -0.482 [-0.592, -0.371] | below the floor | -39.47 [-50.07, -28.78] |
- recorded: | successive halving | start 3 | 90/90 | 1.459 | 2.67 | 23.62 | -20.95 [-25.95, -15.55] | -0.479 [-0.593, -0.355] | below the floor | -37.90 [-48.09, -28.08] |
  regularized: | successive halving | start 3 | 90/90 | 1.459 | 2.67 | 23.62 | -20.95 [-25.95, -15.55] | -0.479 [-0.593, -0.355] | below the floor | -39.31 [-48.91, -29.90] |
- recorded: | successive halving (factor 3) | start 1 | 90/90 | 0.287 | 11.65 | 23.62 | -11.96 [-17.68, -5.90] | -0.273 [-0.404, -0.135] | below the floor | -28.91 [-39.63, -18.20] |
  regularized: | successive halving (factor 3) | start 1 | 90/90 | 0.290 | 11.65 | 23.62 | -11.96 [-17.68, -5.90] | -0.273 [-0.404, -0.135] | below the floor | -30.32 [-41.07, -19.64] |
- recorded: | successive halving (factor 3) | start 2 | 90/90 | 0.657 | 4.28 | 23.62 | -19.34 [-24.50, -14.11] | -0.442 [-0.560, -0.322] | below the floor | -36.29 [-47.14, -25.40] |
  regularized: | successive halving (factor 3) | start 2 | 90/90 | 0.656 | 4.28 | 23.62 | -19.34 [-24.50, -14.11] | -0.442 [-0.560, -0.322] | below the floor | -37.70 [-48.63, -26.56] |
- recorded: | successive halving (factor 3) | start 3 | 90/90 | 0.987 | 3.43 | 23.62 | -20.19 [-25.46, -14.55] | -0.461 [-0.582, -0.332] | below the floor | -37.14 [-47.58, -26.83] |
  regularized: | successive halving (factor 3) | start 3 | 90/90 | 0.987 | 3.43 | 23.62 | -20.19 [-25.46, -14.55] | -0.461 [-0.582, -0.332] | below the floor | -38.55 [-48.33, -29.00] |

##### Against 12.34 Quick-Tune block

Reading: picks change (rankings: Quick-Tune decisions; changed result lines 81; provenance lines 2).
- recorded: | I0 | 2 | start 1 | 0.417 | 9.30 [5.42, 13.56] | 0.213 | 36.0 | -14.31 [-19.41, -9.15] |  |
  regularized: | I0 | 2 | start 1 | 0.419 | 11.76 [6.50, 18.09] | 0.269 | 33.0 | -11.86 [-17.67, -5.82] |  |
- recorded: | I0 | 3 | start 1 | 0.287 | 11.65 [6.68, 17.76] | 0.266 | 27.0 | -11.96 [-17.68, -5.90] |  |
  regularized: | I0 | 3 | start 1 | 0.290 | 11.65 [6.68, 17.76] | 0.266 | 27.0 | -11.96 [-17.68, -5.90] |  |
- recorded: | I0 | 3 | start 2 | 0.657 | 4.28 [2.13, 6.77] | 0.098 | 48.0 | -19.34 [-24.50, -14.11] | yes |
  regularized: | I0 | 3 | start 2 | 0.656 | 4.28 [2.13, 6.77] | 0.098 | 48.0 | -19.34 [-24.50, -14.11] | yes |
- recorded: | I1a | 2 | start 1 | 0.215 | 13.17 [8.26, 18.27] | 0.301 | 30.0 | -10.45 [-16.39, -4.33] |  |
  regularized: | I1a | 2 | start 1 | 0.225 | 15.46 [9.03, 22.77] | 0.353 | 26.0 | -8.15 [-14.86, -0.95] |  |
- recorded: | I1a | 2 | start 2 | 0.485 | 7.51 [3.68, 12.65] | 0.172 | 39.0 | -16.10 [-21.68, -10.39] | yes |
  regularized: | I1a | 2 | start 2 | 0.497 | 8.27 [4.34, 13.45] | 0.189 | 37.0 | -15.34 [-21.10, -9.51] |  |
- recorded: | I1a | 2 | start 3 | 0.752 | 5.13 [1.59, 10.22] | 0.117 | 54.0 | -18.49 [-23.89, -12.92] |  |
  regularized: | I1a | 2 | start 3 | 0.753 | 5.64 [2.05, 10.74] | 0.129 | 52.0 | -17.98 [-23.51, -12.31] |  |
- recorded: | I1a | 3 | start 1 | 0.225 | 14.93 [8.59, 22.26] | 0.341 | 27.0 | -8.68 [-15.13, -1.75] |  |
  regularized: | I1a | 3 | start 1 | 0.231 | 15.97 [9.24, 23.55] | 0.365 | 24.0 | -7.64 [-14.31, -0.39] |  |
- recorded: | I1a | 3 | start 2 | 0.502 | 5.77 [3.26, 8.57] | 0.132 | 42.0 | -17.85 [-22.97, -12.60] | yes |
  regularized: | I1a | 3 | start 2 | 0.513 | 6.26 [3.72, 9.08] | 0.143 | 41.0 | -17.36 [-22.43, -12.21] | yes |
- recorded: | I1a | 3 | start 3 | 0.767 | 5.12 [1.55, 10.23] | 0.117 | 55.0 | -18.50 [-23.66, -13.10] |  |
  regularized: | I1a | 3 | start 3 | 0.783 | 6.01 [2.26, 11.20] | 0.137 | 52.0 | -17.60 [-22.60, -12.36] |  |
- recorded: | I1b | 2 | start 1 | 0.090 | 30.30 [20.72, 40.39] | 0.692 | 17.0 | 6.68 [-2.51, 16.14] | yes |
  regularized: | I1b | 2 | start 1 | 0.095 | 26.70 [17.02, 36.98] | 0.610 | 15.0 | 3.08 [-5.98, 12.69] | yes |
- recorded: | I1b | 2 | start 2 | 0.182 | 10.45 [4.50, 17.90] | 0.239 | 45.0 | -13.16 [-20.31, -5.33] | yes |
  regularized: | I1b | 2 | start 2 | 0.192 | 12.46 [5.55, 20.74] | 0.285 | 39.0 | -11.16 [-19.30, -2.26] | yes |
- recorded: | I1b | 2 | start 3 | 0.279 | 7.83 [2.74, 14.70] | 0.179 | 51.0 | -15.79 [-22.09, -8.93] | yes |
  regularized: | I1b | 2 | start 3 | 0.293 | 8.02 [2.98, 14.79] | 0.183 | 42.0 | -15.59 [-21.90, -8.73] | yes |
- recorded: | I1b | 3 | start 1 | 0.066 | 32.94 [23.14, 43.48] | 0.753 | 9.0 | 9.33 [-0.20, 19.32] | yes |
  regularized: | I1b | 3 | start 1 | 0.071 | 35.39 [24.64, 46.54] | 0.809 | 9.0 | 11.77 [1.21, 22.53] | yes |
- recorded: | I1b | 3 | start 2 | 0.132 | 19.26 [10.39, 29.44] | 0.440 | 39.0 | -4.36 [-14.47, 6.46] | yes |
  regularized: | I1b | 3 | start 2 | 0.140 | 18.69 [10.41, 28.07] | 0.427 | 30.0 | -4.93 [-14.76, 5.59] | yes |
- recorded: | I1b | 3 | start 3 | 0.206 | 8.50 [3.14, 15.47] | 0.194 | 48.0 | -15.12 [-21.69, -8.07] | yes |
  regularized: | I1b | 3 | start 3 | 0.217 | 9.28 [3.75, 16.40] | 0.212 | 42.0 | -14.34 [-21.14, -6.97] | yes |
- recorded: | I2 | 2 | start 1 | 0.481 | 42.73 [32.54, 52.98] | 0.976 | 4.0 | 19.11 [10.65, 27.37] |  |
  regularized: | I2 | 2 | start 1 | 0.500 | 44.35 [35.03, 53.62] | 1.014 | 0.0 | 20.74 [11.75, 29.42] |  |
- recorded: | I2 | 2 | start 2 | 1.020 | 39.83 [29.58, 50.24] | 0.910 | 8.0 | 16.21 [8.04, 24.58] |  |
  regularized: | I2 | 2 | start 2 | 1.046 | 41.17 [31.64, 50.70] | 0.941 | 3.0 | 17.56 [8.70, 26.26] |  |
- recorded: | I2 | 2 | start 3 | 1.546 | 40.08 [29.76, 50.73] | 0.916 | 6.0 | 16.46 [8.00, 25.24] |  |
  regularized: | I2 | 2 | start 3 | 1.596 | 39.76 [29.86, 49.73] | 0.909 | 3.0 | 16.15 [6.83, 25.50] |  |
- recorded: | I2 | 3 | start 1 | 0.335 | 28.36 [18.01, 39.35] | 0.648 | 28.0 | 4.75 [-3.60, 13.38] |  |
  regularized: | I2 | 3 | start 1 | 0.343 | 32.40 [22.74, 42.15] | 0.741 | 13.0 | 8.79 [-0.17, 17.73] |  |
- recorded: | I2 | 3 | start 2 | 0.728 | 29.48 [17.65, 41.27] | 0.674 | 29.0 | 5.86 [-4.48, 16.10] |  |
  regularized: | I2 | 3 | start 2 | 0.718 | 31.41 [21.67, 41.45] | 0.718 | 15.0 | 7.80 [-1.85, 17.23] |  |
- recorded: | I2 | 3 | start 3 | 1.103 | 24.48 [13.83, 36.08] | 0.559 | 30.0 | 0.87 [-8.85, 11.41] |  |
  regularized: | I2 | 3 | start 3 | 1.114 | 25.31 [16.22, 35.06] | 0.578 | 20.0 | 1.69 [-7.74, 11.16] |  |
- recorded: | I3 | 2 | start 1 | 0.429 | 9.30 [5.42, 13.56] | 0.213 | 36.0 | -14.31 [-19.41, -9.15] |  |
  regularized: | I3 | 2 | start 1 | 0.435 | 11.67 [6.42, 18.02] | 0.267 | 33.0 | -11.95 [-17.74, -5.91] |  |
- recorded: | I3 | 2 | start 2 | 0.954 | 2.23 [0.46, 4.42] | 0.051 | 72.0 | -21.39 [-26.05, -16.65] | yes |
  regularized: | I3 | 2 | start 2 | 0.963 | 2.23 [0.46, 4.42] | 0.051 | 72.0 | -21.39 [-26.05, -16.65] | yes |
- recorded: | I3 | 2 | start 3 | 1.473 | 2.67 [0.08, 7.31] | 0.061 | 78.0 | -20.95 [-25.95, -15.55] |  |
  regularized: | I3 | 2 | start 3 | 1.481 | 2.67 [0.08, 7.31] | 0.061 | 78.0 | -20.95 [-25.95, -15.55] |  |
- recorded: | I3 | 3 | start 1 | 0.300 | 11.65 [6.68, 17.76] | 0.266 | 27.0 | -11.96 [-17.68, -5.90] |  |
  regularized: | I3 | 3 | start 1 | 0.312 | 11.65 [6.68, 17.76] | 0.266 | 27.0 | -11.96 [-17.68, -5.90] |  |
- recorded: | I3 | 3 | start 2 | 0.679 | 3.56 [1.68, 5.74] | 0.081 | 51.0 | -20.06 [-24.98, -14.97] | yes |
  regularized: | I3 | 3 | start 2 | 0.686 | 3.56 [1.68, 5.74] | 0.081 | 51.0 | -20.06 [-24.98, -14.97] | yes |
- recorded: | I3 | 3 | start 3 | 1.030 | 2.82 [0.11, 7.55] | 0.065 | 72.0 | -20.79 [-25.83, -15.36] |  |
  regularized: | I3 | 3 | start 3 | 1.029 | 3.43 [0.26, 8.53] | 0.078 | 72.0 | -20.19 [-25.46, -14.55] |  |
- recorded: | I0 | 2 | start 1 | 0.417 | factor 2, start 1 | 0.402 | -1.85 [-6.09, 0.60] |
  regularized: | I0 | 2 | start 1 | 0.419 | factor 2, start 1 | 0.402 | 0.61 [-0.30, 1.96] |
- recorded: | I0 | 3 | start 1 | 0.287 | factor 3, start 1 | 0.279 | -0.16 [-1.29, 1.35] |
  regularized: | I0 | 3 | start 1 | 0.290 | factor 3, start 1 | 0.279 | -0.16 [-1.29, 1.35] |
- recorded: | I0 | 3 | start 2 | 0.657 | factor 3, start 2 | 0.646 | -1.30 [-3.95, 0.05] |
  regularized: | I0 | 3 | start 2 | 0.656 | factor 3, start 2 | 0.646 | -1.30 [-3.95, 0.05] |
- recorded: | I1a | 2 | start 1 | 0.215 | factor 3, start 1 | 0.279 | 1.36 [-5.39, 6.70] |
  regularized: | I1a | 2 | start 1 | 0.225 | factor 3, start 1 | 0.279 | 3.65 [0.40, 7.60] |
- recorded: | I1a | 2 | start 2 | 0.485 | factor 2, start 1 | 0.402 | -3.63 [-7.07, -0.66] |
  regularized: | I1a | 2 | start 2 | 0.497 | factor 2, start 1 | 0.402 | -2.87 [-6.16, -0.10] |
- recorded: | I1a | 2 | start 3 | 0.752 | factor 3, start 2 | 0.646 | -0.45 [-3.38, 2.55] |
  regularized: | I1a | 2 | start 3 | 0.753 | factor 3, start 2 | 0.646 | 0.06 [-2.42, 2.79] |
- recorded: | I1a | 3 | start 1 | 0.225 | factor 3, start 1 | 0.279 | 3.12 [0.19, 6.45] |
  regularized: | I1a | 3 | start 1 | 0.231 | factor 3, start 1 | 0.279 | 4.16 [0.91, 7.87] |
- recorded: | I1a | 3 | start 2 | 0.502 | factor 2, start 1 | 0.402 | -5.38 [-10.79, -0.86] |
  regularized: | I1a | 3 | start 2 | 0.513 | factor 2, start 1 | 0.402 | -4.89 [-9.96, -0.86] |
- recorded: | I1a | 3 | start 3 | 0.767 | factor 3, start 2 | 0.646 | -0.46 [-3.41, 2.62] |
  regularized: | I1a | 3 | start 3 | 0.783 | factor 2, start 2 | 0.912 | 2.14 [-0.45, 4.89] |
- recorded: | I1b | 2 | start 1 | 0.090 | factor 3, start 1 | 0.279 | 18.49 [9.88, 28.06] |
  regularized: | I1b | 2 | start 1 | 0.095 | factor 3, start 1 | 0.279 | 14.89 [6.28, 24.61] |
- recorded: | I1b | 2 | start 2 | 0.182 | factor 3, start 1 | 0.279 | -1.35 [-6.45, 3.97] |
  regularized: | I1b | 2 | start 2 | 0.192 | factor 3, start 1 | 0.279 | 0.65 [-5.05, 6.54] |
- recorded: | I1b | 2 | start 3 | 0.279 | factor 3, start 1 | 0.279 | -3.98 [-9.24, 1.35] |
  regularized: | I1b | 2 | start 3 | 0.293 | factor 3, start 1 | 0.279 | -3.79 [-9.07, 1.51] |
- recorded: | I1b | 3 | start 1 | 0.066 | factor 3, start 1 | 0.279 | 21.14 [12.11, 31.02] |
  regularized: | I1b | 3 | start 1 | 0.071 | factor 3, start 1 | 0.279 | 23.58 [13.40, 34.43] |
- recorded: | I1b | 3 | start 2 | 0.132 | factor 3, start 1 | 0.279 | 7.45 [-0.20, 16.01] |
  regularized: | I1b | 3 | start 2 | 0.140 | factor 3, start 1 | 0.279 | 6.88 [-0.27, 14.68] |
- recorded: | I1b | 3 | start 3 | 0.206 | factor 3, start 1 | 0.279 | -3.31 [-8.68, 2.14] |
  regularized: | I1b | 3 | start 3 | 0.217 | factor 3, start 1 | 0.279 | -2.53 [-8.18, 3.26] |
- recorded: | I2 | 2 | start 1 | 0.481 | factor 2, start 1 | 0.402 | 31.58 [21.93, 41.43] |
  regularized: | I2 | 2 | start 1 | 0.500 | factor 2, start 1 | 0.402 | 33.20 [23.97, 42.87] |
- recorded: | I2 | 2 | start 2 | 1.020 | factor 3, start 3 | 0.969 | 36.20 [25.86, 46.72] |
  regularized: | I2 | 2 | start 2 | 1.046 | factor 3, start 3 | 0.969 | 37.55 [28.14, 47.06] |
- recorded: | I2 | 2 | start 3 | 1.546 | factor 2, start 3 | 1.441 | 37.20 [27.09, 47.66] |
  regularized: | I2 | 2 | start 3 | 1.596 | factor 2, start 3 | 1.441 | 36.88 [27.31, 46.75] |
- recorded: | I2 | 3 | start 1 | 0.335 | factor 3, start 1 | 0.279 | 16.55 [6.29, 27.69] |
  regularized: | I2 | 3 | start 1 | 0.343 | factor 2, start 1 | 0.402 | 21.26 [11.28, 31.31] |
- recorded: | I2 | 3 | start 2 | 0.728 | factor 3, start 2 | 0.646 | 23.90 [12.28, 35.40] |
  regularized: | I2 | 3 | start 2 | 0.718 | factor 3, start 2 | 0.646 | 25.83 [16.00, 36.09] |
- recorded: | I2 | 3 | start 3 | 1.103 | factor 3, start 3 | 0.969 | 20.86 [10.90, 31.97] |
  regularized: | I2 | 3 | start 3 | 1.114 | factor 3, start 3 | 0.969 | 21.69 [13.13, 31.23] |
- recorded: | I3 | 2 | start 1 | 0.429 | factor 2, start 1 | 0.402 | -1.85 [-6.09, 0.60] |
  regularized: | I3 | 2 | start 1 | 0.435 | factor 2, start 1 | 0.402 | 0.52 [-0.43, 1.88] |
- recorded: | I3 | 2 | start 2 | 0.954 | factor 3, start 3 | 0.969 | -1.39 [-7.08, 2.46] |
  regularized: | I3 | 2 | start 2 | 0.963 | factor 3, start 3 | 0.969 | -1.39 [-7.08, 2.46] |
- recorded: | I3 | 2 | start 3 | 1.473 | factor 2, start 3 | 1.441 | -0.21 [-0.57, 0.00] |
  regularized: | I3 | 2 | start 3 | 1.481 | factor 2, start 3 | 1.441 | -0.21 [-0.57, 0.00] |
- recorded: | I3 | 3 | start 1 | 0.300 | factor 3, start 1 | 0.279 | -0.16 [-1.29, 1.35] |
  regularized: | I3 | 3 | start 1 | 0.312 | factor 3, start 1 | 0.279 | -0.16 [-1.29, 1.35] |
- recorded: | I3 | 3 | start 2 | 0.679 | factor 3, start 2 | 0.646 | -2.02 [-5.37, 0.03] |
  regularized: | I3 | 3 | start 2 | 0.686 | factor 3, start 2 | 0.646 | -2.02 [-5.37, 0.03] |
- recorded: | I3 | 3 | start 3 | 1.030 | factor 3, start 3 | 0.969 | -0.80 [-2.20, 0.00] |
  regularized: | I3 | 3 | start 3 | 1.029 | factor 3, start 3 | 0.969 | -0.19 [-0.58, 0.00] |
- recorded: | factor 2, start 1 | 0.402 | 11.15 | I0 | factor 2, start 1 | 0.417 | -0.015 [-0.255, 0.131] | -0.038 [-0.641, 0.314] | 0 | -1.85 [-6.09, 0.60] |
  regularized: | factor 2, start 1 | 0.402 | 11.15 | I0 | factor 3, start 2 | 0.656 | -0.255 [-0.286, 0.127] | -0.634 [-0.752, 0.305] | 0 | -6.87 [-12.21, -2.52] |
- recorded: | factor 2, start 1 | 0.402 | 11.15 | I1a | factor 2, start 2 | 0.485 | -0.084 [-0.120, 0.199] | -0.208 [-0.324, 0.480] | 0 | -3.63 [-7.07, -0.66] |
  regularized: | factor 2, start 1 | 0.402 | 11.15 | I1a | factor 2, start 2 | 0.497 | -0.095 [-0.133, -0.059] | -0.236 [-0.357, -0.140] | 0 | -2.87 [-6.16, -0.10] |
- recorded: | factor 2, start 1 | 0.402 | 11.15 | I1b | factor 2, start 2 | 0.182 | 0.220 [0.113, 0.270] | 0.548 [0.291, 0.660] | 1265 | -0.69 [-6.65, 5.24] |
  regularized: | factor 2, start 1 | 0.402 | 11.15 | I1b | factor 3, start 3 | 0.217 | 0.184 [0.090, 0.265] | 0.459 [0.233, 0.645] | 1453 | -1.87 [-8.16, 4.57] |
- recorded: | factor 2, start 1 | 0.402 | 11.15 | I2 | none | n/a | n/a [-0.752, -0.316] | n/a [-2.022, -0.766] | 9901 | n/a |
  regularized: | factor 2, start 1 | 0.402 | 11.15 | I2 | none | n/a | n/a [-0.778, -0.634] | n/a [-2.128, -1.382] | 9962 | n/a |
- recorded: | factor 2, start 1 | 0.402 | 11.15 | I3 | factor 2, start 1 | 0.429 | -0.028 [-0.278, 0.119] | -0.069 [-0.699, 0.284] | 0 | -1.85 [-6.09, 0.60] |
  regularized: | factor 2, start 1 | 0.402 | 11.15 | I3 | factor 3, start 2 | 0.686 | -0.284 [-0.313, 0.108] | -0.707 [-0.823, 0.259] | 0 | -7.59 [-13.12, -2.96] |
- recorded: | factor 2, start 2 | 0.912 | 3.87 | I0 | factor 2, start 2 | 0.932 | -0.020 [-0.106, 0.287] | -0.022 [-0.119, 0.304] | 0 | -1.36 [-4.31, 0.29] |
  regularized: | factor 2, start 2 | 0.912 | 3.87 | I0 | factor 2, start 2 | 0.932 | -0.020 [-0.106, 0.280] | -0.022 [-0.119, 0.299] | 0 | -1.36 [-4.31, 0.29] |
- recorded: | factor 2, start 2 | 0.912 | 3.87 | I1a | none | n/a | n/a [0.129, 0.447] | n/a [0.145, 0.478] | 6581 | n/a |
  regularized: | factor 2, start 2 | 0.912 | 3.87 | I1a | none | n/a | n/a [0.123, 0.433] | n/a [0.138, 0.460] | 7850 | n/a |
- recorded: | factor 2, start 2 | 0.912 | 3.87 | I1b | none | n/a | n/a [0.601, 0.777] | n/a [0.679, 0.801] | 9590 | n/a |
  regularized: | factor 2, start 2 | 0.912 | 3.87 | I1b | none | n/a | n/a [0.587, 0.756] | n/a [0.664, 0.781] | 9652 | n/a |
- recorded: | factor 2, start 2 | 0.912 | 3.87 | I3 | factor 3, start 2 | 0.679 | 0.233 [-0.130, 0.269] | 0.255 [-0.143, 0.283] | 0 | -0.31 [-4.13, 2.79] |
  regularized: | factor 2, start 2 | 0.912 | 3.87 | I3 | factor 3, start 2 | 0.686 | 0.227 [-0.132, 0.254] | 0.248 [-0.145, 0.270] | 0 | -0.31 [-4.13, 2.79] |
- recorded: | factor 2, start 3 | 1.441 | 2.88 | I0 | factor 2, start 2 | 0.932 | 0.508 [-0.034, 0.993] | 0.353 [-0.023, 0.703] | 0 | -0.37 [-5.75, 3.35] |
  regularized: | factor 2, start 3 | 1.441 | 2.88 | I0 | factor 2, start 2 | 0.932 | 0.509 [-0.035, 0.824] | 0.353 [-0.024, 0.553] | 0 | -0.37 [-5.75, 3.35] |
- recorded: | factor 2, start 3 | 1.441 | 2.88 | I1a | none | n/a | n/a [0.817, 1.178] | n/a [0.618, 0.840] | 8500 | n/a |
  regularized: | factor 2, start 3 | 1.441 | 2.88 | I1a | none | n/a | n/a [0.835, 0.990] | n/a [0.618, 0.655] | 8836 | n/a |
- recorded: | factor 2, start 3 | 1.441 | 2.88 | I1b | none | n/a | n/a [1.136, 1.264] | n/a [0.798, 0.875] | 9992 | n/a |
  regularized: | factor 2, start 3 | 1.441 | 2.88 | I1b | none | n/a | n/a n/a | n/a n/a | 10000 | n/a |
- recorded: | factor 2, start 3 | 1.441 | 2.88 | I3 | factor 2, start 2 | 0.954 | 0.486 [-0.044, 0.984] | 0.337 [-0.031, 0.696] | 0 | -0.65 [-6.05, 3.12] |
  regularized: | factor 2, start 3 | 1.441 | 2.88 | I3 | factor 2, start 2 | 0.963 | 0.478 [-0.058, 0.803] | 0.332 [-0.040, 0.535] | 0 | -0.65 [-6.05, 3.12] |
- recorded: | factor 3, start 1 | 0.279 | 11.81 | I0 | factor 3, start 1 | 0.287 | -0.007 [-0.390, -0.001] | -0.025 [-1.391, -0.003] | 0 | -0.16 [-1.29, 1.35] |
  regularized: | factor 3, start 1 | 0.279 | 11.81 | I0 | factor 3, start 1 | 0.290 | -0.011 [-0.409, -0.005] | -0.038 [-1.498, -0.020] | 0 | -0.16 [-1.29, 1.35] |
- recorded: | factor 3, start 1 | 0.279 | 11.81 | I1a | factor 2, start 2 | 0.485 | -0.206 [-0.238, 0.076] | -0.736 [-0.903, 0.265] | 0 | -4.30 [-7.58, -1.33] |
  regularized: | factor 3, start 1 | 0.279 | 11.81 | I1a | factor 2, start 2 | 0.497 | -0.217 [-0.251, -0.178] | -0.777 [-0.954, -0.607] | 0 | -3.54 [-6.66, -0.74] |
- recorded: | factor 3, start 1 | 0.279 | 11.81 | I1b | factor 2, start 2 | 0.182 | 0.098 [0.012, 0.141] | 0.350 [0.041, 0.506] | 623 | -1.35 [-6.45, 3.97] |
  regularized: | factor 3, start 1 | 0.279 | 11.81 | I1b | factor 3, start 3 | 0.217 | 0.062 [-0.024, 0.134] | 0.222 [-0.088, 0.482] | 772 | -2.53 [-8.18, 3.26] |
- recorded: | factor 3, start 1 | 0.279 | 11.81 | I2 | none | n/a | n/a [-0.871, -0.063] | n/a [-3.480, -0.224] | 9886 | n/a |
  regularized: | factor 3, start 1 | 0.279 | 11.81 | I2 | none | n/a | n/a [-0.900, -0.783] | n/a [-3.710, -2.527] | 9961 | n/a |
- recorded: | factor 3, start 1 | 0.279 | 11.81 | I3 | factor 3, start 1 | 0.300 | -0.021 [-0.411, -0.012] | -0.074 [-1.472, -0.040] | 0 | -0.16 [-1.29, 1.35] |
  regularized: | factor 3, start 1 | 0.279 | 11.81 | I3 | factor 3, start 1 | 0.312 | -0.033 [-0.438, -0.023] | -0.118 [-1.601, -0.079] | 0 | -0.16 [-1.29, 1.35] |
- recorded: | factor 3, start 2 | 0.646 | 5.58 | I0 | factor 3, start 2 | 0.657 | -0.012 [-0.298, 0.221] | -0.018 [-0.467, 0.345] | 0 | -1.30 [-3.95, 0.05] |
  regularized: | factor 3, start 2 | 0.646 | 5.58 | I0 | factor 3, start 2 | 0.656 | -0.011 [-0.298, -0.001] | -0.017 [-0.467, -0.002] | 0 | -1.30 [-3.95, 0.05] |
- recorded: | factor 3, start 2 | 0.646 | 5.58 | I1a | factor 2, start 3 | 0.752 | -0.107 [-0.142, 0.189] | -0.165 [-0.225, 0.286] | 1371 | -0.45 [-3.38, 2.55] |
  regularized: | factor 3, start 2 | 0.646 | 5.58 | I1a | none | n/a | n/a [-0.151, 0.150] | n/a [-0.239, 0.229] | 2436 | n/a |
- recorded: | factor 3, start 2 | 0.646 | 5.58 | I1b | none | n/a | n/a [0.337, 0.502] | n/a [0.544, 0.735] | 8010 | n/a |
  regularized: | factor 3, start 2 | 0.646 | 5.58 | I1b | none | n/a | n/a [0.326, 0.484] | n/a [0.521, 0.708] | 8243 | n/a |
- recorded: | factor 3, start 2 | 0.646 | 5.58 | I3 | factor 3, start 2 | 0.679 | -0.034 [-0.309, 0.211] | -0.053 [-0.481, 0.329] | 0 | -2.02 [-5.37, 0.03] |
  regularized: | factor 3, start 2 | 0.646 | 5.58 | I3 | factor 3, start 2 | 0.686 | -0.040 [-0.318, -0.029] | -0.062 [-0.497, -0.044] | 0 | -2.02 [-5.37, 0.03] |
- recorded: | factor 3, start 3 | 0.969 | 3.62 | I0 | factor 2, start 2 | 0.932 | 0.036 [-0.026, 0.533] | 0.038 [-0.027, 0.562] | 0 | -1.11 [-6.80, 2.69] |
  regularized: | factor 3, start 3 | 0.969 | 3.62 | I0 | factor 2, start 2 | 0.932 | 0.037 [-0.026, 0.329] | 0.038 [-0.027, 0.334] | 0 | -1.11 [-6.80, 2.69] |
- recorded: | factor 3, start 3 | 0.969 | 3.62 | I1a | none | n/a | n/a [0.203, 0.704] | n/a [0.211, 0.758] | 7044 | n/a |
  regularized: | factor 3, start 3 | 0.969 | 3.62 | I1a | none | n/a | n/a [0.191, 0.479] | n/a [0.202, 0.485] | 7785 | n/a |
- recorded: | factor 3, start 3 | 0.969 | 3.62 | I1b | none | n/a | n/a [0.665, 0.849] | n/a [0.703, 0.821] | 9899 | n/a |
  regularized: | factor 3, start 3 | 0.969 | 3.62 | I1b | none | n/a | n/a [0.653, 0.825] | n/a [0.684, 0.804] | 9925 | n/a |
- recorded: | factor 3, start 3 | 0.969 | 3.62 | I3 | factor 3, start 2 | 0.679 | 0.289 [-0.071, 0.524] | 0.299 [-0.074, 0.551] | 0 | -0.06 [-5.87, 3.83] |
  regularized: | factor 3, start 3 | 0.969 | 3.62 | I3 | factor 3, start 2 | 0.686 | 0.283 [-0.071, 0.306] | 0.292 [-0.075, 0.310] | 0 | -0.06 [-5.87, 3.83] |
- recorded: The static H-score choice (40.56): the cheapest U configuration with mean regret at most this is factor 3, start 1 at 0.279 GPU-h per decision (11.81; 95% CI of that compute with the match redone in each resample [0.254, 0.306], no match in 0 of 10,000 resamples).
  regularized: The static H-score choice (41.98): the cheapest U configuration with mean regret at most this is factor 3, start 1 at 0.279 GPU-h per decision (11.81; 95% CI of that compute with the match redone in each resample [0.254, 0.306], no match in 0 of 10,000 resamples).
- interval includes zero [False, True] -> [False, False]: | I1b | 3 | start 1 | 0.071 | 35.39 [24.64, 46.54] | 0.809 | 9.0 | 11.77 [1.21, 22.53] | yes |
- interval includes zero [True] -> [False]: | I1a | 2 | start 1 | 0.225 | factor 3, start 1 | 0.279 | 3.65 [0.40, 7.60] |
- interval includes zero [True, True, True] -> [True, True, False]: | factor 2, start 1 | 0.402 | 11.15 | I0 | factor 3, start 2 | 0.656 | -0.255 [-0.286, 0.127] | -0.634 [-0.752, 0.305] | 0 | -6.87 [-12.21, -2.52] |
- interval includes zero [True, True, False] -> [False, False, False]: | factor 2, start 1 | 0.402 | 11.15 | I1a | factor 2, start 2 | 0.497 | -0.095 [-0.133, -0.059] | -0.236 [-0.357, -0.140] | 0 | -2.87 [-6.16, -0.10] |
- interval includes zero [True, True, True] -> [True, True, False]: | factor 2, start 1 | 0.402 | 11.15 | I3 | factor 3, start 2 | 0.686 | -0.284 [-0.313, 0.108] | -0.707 [-0.823, 0.259] | 0 | -7.59 [-13.12, -2.96] |
- interval includes zero [True, True, False] -> [False, False, False]: | factor 3, start 1 | 0.279 | 11.81 | I1a | factor 2, start 2 | 0.497 | -0.217 [-0.251, -0.178] | -0.777 [-0.954, -0.607] | 0 | -3.54 [-6.66, -0.74] |
- interval includes zero [False, False, True] -> [True, True, True]: | factor 3, start 1 | 0.279 | 11.81 | I1b | factor 3, start 3 | 0.217 | 0.062 [-0.024, 0.134] | 0.222 [-0.088, 0.482] | 772 | -2.53 [-8.18, 3.26] |
- interval includes zero [True, True, True] -> [False, False, True]: | factor 3, start 2 | 0.646 | 5.58 | I0 | factor 3, start 2 | 0.656 | -0.011 [-0.298, -0.001] | -0.017 [-0.467, -0.002] | 0 | -1.30 [-3.95, 0.05] |
- interval includes zero [True, True, True] -> [False, False, True]: | factor 3, start 2 | 0.646 | 5.58 | I3 | factor 3, start 2 | 0.686 | -0.040 [-0.318, -0.029] | -0.062 [-0.497, -0.044] | 0 | -2.02 [-5.37, 0.03] |

##### Against 15.2 PC-5 cells C4 to C6, C8 to C10

Reading: picks change (rankings: Quick-Tune rule A, Quick-Tune decisions; changed result lines 6; provenance lines 0).
- recorded: | C4 | stored 25.625 | printed 25.62 | exact 205/8 | record's rule 25.63 | exact tie at 2 places yes |
  regularized: | C4 | none followed |
- recorded: | C5 | stored 25.625 | printed 25.62 | exact 205/8 | record's rule 25.63 | exact tie at 2 places yes |
  regularized: | C5 | none followed |
- recorded: | C6 | stored 25.625 | printed 25.62 | exact 205/8 | record's rule 25.63 | exact tie at 2 places yes |
  regularized: | C6 | none followed |
- recorded: | C8 | stored 23.625 | printed 23.62 | exact 189/8 | record's rule 23.63 | exact tie at 2 places yes |
  regularized: | C8 | stored 24.037280701754387 | printed 24.04 | exact 67658930257138167/2814749767106560 | record's rule 24.04 | exact tie at 2 places no |
- recorded: | C9 | stored 0.625 | printed 0.62 | exact 5/8 | record's rule 0.63 | exact tie at 2 places yes |
  regularized: | C9 | stored 0.2916666666666667 | printed 0.29 | exact 7/24 | record's rule 0.29 | exact tie at 2 places no |
- recorded: | C10 | stored 0.625 | printed 0.62 | exact 5/8 | record's rule 0.63 | exact tie at 2 places yes |
  regularized: | C10 | stored 0.3333333333333333 | printed 0.33 | exact 1/3 | record's rule 0.33 | exact tie at 2 places no |

Reading the copied blocks: "recorded" is the reproduction, equal to the recorded output;
"regularized" is the same recorded code on H_alpha = (1.0 - shrinkage) * score
(src/estimators/hscore_regularized.py line 12), with the recorded estimator names kept; RESULTS.md
line numbers are at md5 527e8d88, and "line none verbatim" means that no line holds the string as
written. The report's opening paragraphs, md5 lists and its section 4 (a number search with mostly
false hits) are not copied; the prose of the named sections was read in full instead, and the lines
above are those that state a result that changes. What each becomes: 12.25, overtaken on 82 of 90
with a mean regret of 52.75 (random 50.88), dimension correlation +0.95, and picks EfficientNet-B7
on 51, EfficientNet-B6 on 21, BEiT-large on 12, SwinV2 on 3 and EfficientNet-B4 on 3, so the four
models named there are the pick on 87 of 90 (recorded 82); 12.26, median outcome: partial +0.00 and
regret 41.98 (random 43.76); mean outcome: regret 28.02 becomes 31.25 (random 31.30); best-run
outcome: regret 14.42 becomes 25.82 (random 20.30), top-1 22/90 becomes 4/90 and partial +0.32
becomes +0.28; 12.27, the override rule no longer equals the early leader at 30 epochs (0.14 against
0.10) and 40 epochs (0.05 against 0.02), abstention follows 0 to 3 of 90, and on the compute
frontier successive halving (factor 2, start 1) and the override at 30 and 40 epochs leave while the
early leader and the override at 5 epochs join; 12.28, at most 3/90 at t = 0, held-out Quick-Tune
trusts 3/90 at 2 epochs (normalized regret 0.021, equal to its own best) and 0/90 at 1 and 3, the
equal-weight analysis has no threshold in 4 of the 9 cases, and NLP held out at 3 epochs is now one
of them (at 2 epochs it has t = -0.30 with held-out regret 0.572); 12.29, equal-weight NLP and
StudentBERT at 5 epochs have no threshold, held-out StudentBERT at 10 epochs trusts 0/21 under the
primary rule (recorded 4/21), and held-out Quick-Tune at 5 epochs trusts 0/90 under both rules
(recorded 3/90); 12.31 item 5, -8.40 [-21.14, 4.21] and -8.78 [-21.54, 3.77], still spanning zero,
and still below zero from 2 epochs on; 12.34, the static choice is at 41.98 and is reached by the
same U configuration, 10 of 30 informed configurations have a higher regret than U at matched
compute (I2 at 6 of 6, 21.26 [11.28, 31.31] to 37.55 [28.14, 47.06]; I1b at start 1, 14.89 [6.28,
24.61] and 23.58 [13.40, 34.43]; I1a at start 1, 3.65 [0.40, 7.60] and 4.16 [0.91, 7.87]) and 2 of
30 a lower one (I1a at start 2, -2.87 [-6.16, -0.10] and -4.89 [-9.96, -0.86], at 0.497 and 0.513
GPU-h). The two I1b savings use another matched configuration than recorded (factor 3, start 3 at
0.217 GPU-h, not factor 2, start 2 at 0.182), with 1453 and 772 of 10,000 resamples without a match.
The StudentBERT and NLP rows change only in the threshold transfer of 12.28 and 12.29, where
Quick-Tune is a source domain. The exact ties C4 to C6 and C8 to C10 of 15.2, and what 15.5 (F4) and
15.7 (PC-8) say about the same cells, belong to the recorded form. Unchanged: the 12.28 result that
Quick-Tune does not reach the selective-trust target, and the 12.30 reading of the static choice
(above the floor; 3 warning rows of 12.30 change reading). The report lists the intervals whose
relation to zero changes only for rows with the same number of intervals in both forms. Not
recomputed: the pca128 rows of 12.26 (design, stage 2). The count of 6 of 16 below is taken from the
matched-regret rows of the job's regularized prior_informed_halving_r3_report.md, and 2 of 17 from
the same rows of its recorded form. Limits of 12.25 to 12.34 that stay: rule A, the image split,
outcomes that share their curves with the methods, and no multiplicity correction. No paired
difference between the two forms was computed, so none of the regret changes has an interval. Which
form Paper C uses is Prof. Hazra's call.

_Read: on Quick-Tune the published form changes the picks: the top candidate differs in 63 of 90
rule A rankings and in 46 of 90 model-level decisions, because the shrinkage varies across
candidates (median spread 0.069404). Under rule A and for the median outcome the static choice reads
as before: its mean regret goes from 56.54 to 52.75 points under rule A and from 40.56 to 41.98 at
model level, and its correlation with the median outcome after controlling for feature dimension
from +0.04 to +0.00. For the best-run outcome of 12.26 it does not: the regret goes from 14.42 to
25.82 points and top-1 from 22/90 to 4/90, which moves the choice from below to above the mean
regret of a random model given in 12.26. Readings of single configurations change. In 12.34 the
saving of I1b against uninformed halving at factor 3, start 1 is 0.062 [-0.024, 0.134] GPU-hours, no
longer above zero (recorded 0.098 [0.012, 0.141]); against factor 2, start 1 it stays above zero,
0.184 [0.090, 0.265] (recorded 0.220 [0.113, 0.270]), and I1a at factor 2, start 1 now has a higher
regret than uninformed halving at matched compute (3.65 [0.40, 7.60]). Among the matched-regret
pairs with a full-data match, the informed variant costs more, with an interval below zero, in 6 of
16 (recorded 2 of 17). In 12.27 successive halving at factor 2, start 1 leaves the frontier (regret
11.76, recorded 9.30). Selective trust still follows almost no Quick-Tune decision (0 to 3 of 90 at
t = 0). These are changes of point values and of intervals read one at a time; no interval was
computed for the difference between the two forms._

### 15.28 Paper C: 12.27 with separate selection and reference runs and every cost counted

Task: Prof. Hazra (document "Paper C: First Four Tasks", received 2027-01-01), Task 2: split each
Quick-Tune model's complete runs into selection and reference sets, count every selection run and
the scoring time, use the other five seeds as the outcome on StudentBERT, and repeat 12.27. For
12.27 it addresses the shared runs and the one-run cost named in 12.31 (items 5 and 6) and the
selection seed in the outcome (raised for 12.30 in item 7). Design:
docs/paperC_evaluation_split_design.md (commit d1acf67), one commit before the script and its test
(f1527be), which were already written by then, and before the run, all on 2027-01-01. Evidence
class: pre-specified follow-up of a known analysis; the results of 12.27 were known, no regret with
a split was. The NLP rows of 12.27 are not repeated: their outcome is the published fine-tuned mean
and shares no run with the curves. They keep the tie rule of 12.27, in which H-score's order breaks
ties without being paid for. 12.34 is not repeated here.

Run: cluster job 13189010 (CPU, 2027-01-01, COMPLETED 0:0, 3 min 36 s), once, after its 7 tests
passed. The script first reproduces every StudentBERT and Quick-Tune row of 12.27 and stops if one
differs. On the Mac the report was rebuilt from the printed output with the same md5, and its column
"12.27" compared with 12.27 (no difference).

Files (md5): docs/paperC_evaluation_split_design.md da3b8505857d65ccb7dec07f32a90c2a,
analysis/paperC_split_eval.py 46d5f8e472b6b21dd22d31235100d748, tests/test_paperC_split_eval.py
2b6b7e5bfc6b8e614d82077e89394539, analysis/regret_compute.py fd4288700ffd9af74fe92911371935ae,
analysis/prior_informed_halving.py 9e8f31704210e0ef6bf2e8fe6c171200, paperC_split_eval_report.md
20d19dd60869a9c43569288a4e7783f3. The data files are listed in the report.

Report as written by analysis/paperC_split_eval.py (headings lowered two levels):

Design: docs/paperC_evaluation_split_design.md. Checks passed: the recorded rules give every StudentBERT and Quick-Tune row of 12.27; the new loader gives its Quick-Tune decisions; the six-seed means give the recorded gold; selection and reference runs never overlap. Random orders for ties: 1000. Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e, early_ft_epochs.tsv 602d8f8e997384835453edcc45e8e6da, regret_compute.tsv d77242c6243450571be358a5661c5ca6, unnormalized_args_table.csv ae6347588476031b1a4c3d7d90ee464a, eval_top1.json 3a6a9423328d49aa0e24b9ef3a49d839, train_time.json 9e9a7f4709143249f08ddcaa04081606, eval_time.json 5deca7e8e41dcf78fdf15a9994641424.

#### studentbert (test AUC)

21 decisions; outcome: the five seeds other than the decision's. Static H-score is plain H-score here.

| method | setting | compute per decision (GPU-h) | chosen | mean regret [95% CI] | zero regret | on the frontier | 12.27 |
|---|---|---|---|---|---|---|---|
| static H-score |  | 0.008 | 21/21 | 0.0013 [0.0003, 0.0025] | 11.0 | yes | 0.0012 |
| early leader | epoch 1 | 0.039 | 21/21 | 0.0033 [0.0007, 0.0074] | 8.0 |  | 0.0031 |
| override rule | epoch 1 | 0.047 | 21/21 | 0.0033 [0.0007, 0.0074] | 8.0 |  | 0.0031 |
| warning, abstain | epoch 1 | 0.047 | 17/21 | 0.0009 [0.0001, 0.0018] | 8.0 |  | 0.0009 |
| early leader | epoch 2 | 0.078 | 21/21 | 0.0010 [0.0001, 0.0025] | 13.0 |  | 0.0010 |
| override rule | epoch 2 | 0.086 | 21/21 | 0.0010 [0.0001, 0.0025] | 13.0 |  | 0.0011 |
| warning, abstain | epoch 2 | 0.086 | 12/21 | 0.0003 [0.0000, 0.0008] | 8.0 |  | 0.0003 |
| early leader | epoch 3 | 0.118 | 21/21 | 0.0007 [0.0000, 0.0019] | 17.5 |  | 0.0006 |
| override rule | epoch 3 | 0.125 | 21/21 | 0.0007 [0.0001, 0.0019] | 17.0 |  | 0.0006 |
| warning, abstain | epoch 3 | 0.125 | 12/21 | 0.0011 [0.0000, 0.0028] | 10.0 |  | 0.0009 |
| early leader | epoch 5 | 0.196 | 21/21 | 0.0007 [0.0000, 0.0018] | 18.0 |  | 0.0006 |
| override rule | epoch 5 | 0.204 | 21/21 | 0.0006 [0.0000, 0.0017] | 19.0 | yes | 0.0005 |
| warning, abstain | epoch 5 | 0.204 | 10/21 | 0.0012 [0.0000, 0.0030] | 9.0 |  | 0.0010 |
| early leader | epoch 10 | 0.392 | 21/21 | 0.0022 [0.0004, 0.0042] | 11.5 |  | 0.0021 |
| override rule | epoch 10 | 0.400 | 21/21 | 0.0017 [0.0004, 0.0035] | 13.0 |  | 0.0017 |
| warning, abstain | epoch 10 | 0.400 | 5/21 | 0.0008 [0.0000, 0.0019] | 3.0 |  | 0.0007 |
| early leader | epoch 20 | 0.784 | 21/21 | 0.0018 [0.0006, 0.0035] | 8.0 |  | 0.0017 |
| override rule | epoch 20 | 0.792 | 21/21 | 0.0017 [0.0005, 0.0035] | 7.0 |  | 0.0017 |
| warning, abstain | epoch 20 | 0.792 | 10/21 | 0.0009 [0.0000, 0.0019] | 5.0 |  | 0.0009 |
| successive halving | start 1 | 0.078 | 21/21 | 0.0007 [0.0002, 0.0013] | 13.0 | yes | 0.0007 |
| successive halving | start 2 | 0.157 | 21/21 | 0.0007 [0.0001, 0.0015] | 14.5 |  | 0.0007 |
| successive halving | start 5 | 0.394 | 21/21 | 0.0013 [0.0004, 0.0025] | 9.0 |  | 0.0013 |
| successive halving (factor 3) | start 1 | 0.068 | 21/21 | 0.0008 [0.0001, 0.0018] | 14.5 | yes | 0.0008 |
| successive halving (factor 3) | start 2 | 0.138 | 21/21 | 0.0015 [0.0002, 0.0035] | 11.0 |  | 0.0014 |
| successive halving (factor 3) | start 5 | 0.344 | 21/21 | 0.0009 [0.0004, 0.0015] | 11.0 |  | 0.0009 |
| full fine-tuning | best validation | 0.784 | 21/21 | 0.0004 [0.0001, 0.0008] | 14.5 | yes | 0.0003 |

#### quicktune (top-1 points)

Models (model and task pairs): 614 in 12.27, 586 kept (at least 4 complete runs, in a task with at least 2 such models), 28 dropped. Tasks: 30 in 12.27, 30 kept, 0 dropped. Models per kept task: 17 to 21. Complete runs per kept pair: median 10.0, 4 to 23; 2 for selection, the rest for reference.

Main split 0, scoring at ratio 1. Last columns: mean regret in 12.27, and under the rules of 12.27 on the models that remain.

| method | setting | compute per decision (GPU-h) | chosen | mean regret [95% CI] | zero regret | on the frontier | 12.27 | 12.27 rules, remaining models |
|---|---|---|---|---|---|---|---|---|
| static H-score |  | 0.037 | 90/90 | 41.01 [31.57, 50.41] | 3.0 |  | 40.56 | 39.35 |
| static plain H-score |  | 0.037 | 90/90 | 28.10 [21.16, 35.63] | 8.0 | yes | 26.23 | 26.33 |
| static regularized H-score |  | 0.037 | 90/90 | 39.75 [29.99, 49.76] | 6.0 |  | none | none |
| early leader | epoch 1 | 0.184 | 30/30 | 33.42 [22.84, 44.16] | 4.0 |  | 33.58 | 33.19 |
| override rule | epoch 1 | 0.221 | 90/90 | 33.99 [23.21, 45.03] | 12.0 |  | 32.44 | 32.06 |
| warning, abstain | epoch 1 | 0.221 | 9/90 | 62.29 [48.44, 83.75] | 0.0 |  | 16.56 | 16.56 |
| early leader | epoch 2 | 0.369 | 30/30 | 26.48 [17.39, 36.06] | 4.0 | yes | 15.18 | 12.26 |
| override rule | epoch 2 | 0.406 | 90/90 | 27.35 [17.78, 37.32] | 12.0 |  | 15.18 | 12.26 |
| warning, abstain | epoch 2 | 0.406 | 2/90 | 69.06 [69.06, 69.06] | 0.0 |  | none | none |
| early leader | epoch 3 | 0.554 | 30/30 | 24.43 [16.16, 33.46] | 4.0 |  | 13.20 | 12.66 |
| override rule | epoch 3 | 0.591 | 90/90 | 24.36 [16.10, 33.39] | 12.0 |  | 13.20 | 12.66 |
| warning, abstain | epoch 3 | 0.591 | 0/90 | none followed | 0.0 |  | none | none |
| early leader | epoch 5 | 0.926 | 30/30 | 20.95 [14.43, 28.22] | 4.0 | yes | 9.79 | 9.26 |
| override rule | epoch 5 | 0.963 | 90/90 | 20.88 [14.36, 28.16] | 12.0 | yes | 9.79 | 9.26 |
| warning, abstain | epoch 5 | 0.963 | 0/90 | none followed | 0.0 |  | 0.00 | 0.00 |
| early leader | epoch 10 | 1.859 | 30/30 | 20.88 [14.03, 28.26] | 5.0 |  | 1.06 | 0.74 |
| override rule | epoch 10 | 1.896 | 90/90 | 20.88 [14.03, 28.26] | 15.0 |  | 1.06 | 0.74 |
| warning, abstain | epoch 10 | 1.896 | 3/90 | 13.75 [13.75, 13.75] | 0.0 |  | 0.00 | 0.00 |
| early leader | epoch 20 | 3.729 | 30/30 | 18.08 [11.01, 25.88] | 8.0 | yes | 1.08 | 1.03 |
| override rule | epoch 20 | 3.765 | 90/90 | 18.08 [11.01, 25.88] | 24.0 |  | 1.08 | 1.03 |
| warning, abstain | epoch 20 | 3.765 | 3/90 | 13.75 [13.75, 13.75] | 0.0 |  | 0.00 | 0.00 |
| early leader | epoch 30 | 5.676 | 30/30 | 21.39 [14.34, 28.92] | 5.0 |  | 0.25 | 0.35 |
| override rule | epoch 30 | 5.713 | 90/90 | 21.17 [14.18, 28.73] | 15.0 |  | 0.25 | 0.35 |
| warning, abstain | epoch 30 | 5.713 | 3/90 | 13.75 [13.75, 13.75] | 0.0 |  | 0.00 | 0.00 |
| early leader | epoch 40 | 7.698 | 30/30 | 22.05 [13.70, 30.98] | 9.0 |  | 0.02 | 0.00 |
| override rule | epoch 40 | 7.735 | 90/90 | 20.55 [12.47, 29.31] | 27.0 |  | 0.02 | 0.00 |
| warning, abstain | epoch 40 | 7.735 | 0/90 | none followed | 0.0 |  | 0.00 | 0.00 |
| early leader | epoch 50 | 9.720 | 30/30 | 22.24 [13.93, 31.17] | 8.5 |  | 0.00 | 0.00 |
| override rule | epoch 50 | 9.757 | 90/90 | 22.20 [13.90, 31.13] | 27.0 |  | 0.00 | 0.00 |
| warning, abstain | epoch 50 | 9.757 | 0/90 | none followed | 0.0 |  | 0.00 | 0.00 |
| successive halving | start 1 | 0.697 | 30/30 | 24.61 [17.25, 32.66] | 3.0 |  | 9.30 | 9.13 |
| successive halving | start 2 | 1.541 | 30/30 | 24.52 [16.63, 33.31] | 3.0 |  | 2.51 | 1.76 |
| successive halving | start 3 | 2.364 | 30/30 | 21.05 [14.42, 28.38] | 3.9 |  | 2.67 | 3.02 |
| successive halving (factor 3) | start 1 | 0.501 | 30/30 | 22.55 [15.96, 29.77] | 3.6 | yes | 11.65 | 12.55 |
| successive halving (factor 3) | start 2 | 1.131 | 30/30 | 19.88 [13.28, 27.19] | 4.5 | yes | 4.28 | 3.26 |
| successive halving (factor 3) | start 3 | 1.681 | 30/30 | 20.08 [13.29, 27.52] | 4.0 |  | 3.43 | 3.93 |

##### Scoring cost ratios

Regrets do not depend on the ratio. Ratio: seconds on Quick-Tune's hardware for one second on the H200.

| ratio | static H-score | static plain H-score | static regularized H-score (GPU-h) | on the frontier |
|---|---|---|---|---|
| 0 | 0.000 | 0.000 | 0.000 | static plain H-score; early leader epoch 2; override rule epoch 5; early leader epoch 20; successive halving (factor 3) start 1; successive halving (factor 3) start 2 |
| 0.5 | 0.018 | 0.018 | 0.018 | static plain H-score; early leader epoch 2; early leader epoch 5; override rule epoch 5; early leader epoch 20; successive halving (factor 3) start 1; successive halving (factor 3) start 2 |
| 1 | 0.037 | 0.037 | 0.037 | static plain H-score; early leader epoch 2; early leader epoch 5; override rule epoch 5; early leader epoch 20; successive halving (factor 3) start 1; successive halving (factor 3) start 2 |
| 2 | 0.073 | 0.073 | 0.073 | static plain H-score; early leader epoch 2; early leader epoch 5; override rule epoch 5; early leader epoch 20; successive halving (factor 3) start 1; successive halving (factor 3) start 2 |
| 4 | 0.147 | 0.146 | 0.147 | static plain H-score; early leader epoch 2; early leader epoch 5; override rule epoch 5; early leader epoch 20; successive halving (factor 3) start 1; successive halving (factor 3) start 2 |
| 8 | 0.294 | 0.293 | 0.294 | static plain H-score; early leader epoch 1; early leader epoch 2; early leader epoch 5; early leader epoch 20; successive halving (factor 3) start 1; successive halving (factor 3) start 2 |

- static H-score (41.01): the cheapest method without a score at or below it is early leader epoch 1 (33.42) at 0.184 GPU-h; scoring costs as much at a ratio of 5.0.
- static plain H-score (28.10): the cheapest method without a score at or below it is early leader epoch 2 (26.48) at 0.369 GPU-h; scoring costs as much at a ratio of 10.1.
- static regularized H-score (39.75): the cheapest method without a score at or below it is early leader epoch 1 (33.42) at 0.184 GPU-h; scoring costs as much at a ratio of 5.0.

##### Side row: mean in place of median

| method | setting | compute per decision (GPU-h) | chosen | mean regret [95% CI] | zero regret | on the frontier | main split |
|---|---|---|---|---|---|---|---|
| static H-score |  | 0.037 | 90/90 | 32.25 [25.52, 39.18] | 3.0 |  | 41.01 |
| static plain H-score |  | 0.037 | 90/90 | 22.09 [16.78, 27.68] | 16.0 | yes | 28.10 |
| static regularized H-score |  | 0.037 | 90/90 | 33.31 [25.38, 41.76] | 6.0 |  | 39.75 |
| early leader | epoch 1 | 0.184 | 30/30 | 24.04 [17.50, 30.75] | 5.0 |  | 33.42 |
| override rule | epoch 1 | 0.221 | 90/90 | 24.55 [17.77, 31.54] | 15.0 |  | 33.99 |
| warning, abstain | epoch 1 | 0.221 | 9/90 | 45.22 [33.75, 62.08] | 0.0 |  | 62.29 |
| early leader | epoch 2 | 0.369 | 30/30 | 20.34 [14.64, 26.05] | 5.0 | yes | 26.48 |
| override rule | epoch 2 | 0.406 | 90/90 | 20.84 [14.86, 27.01] | 15.0 |  | 27.35 |
| warning, abstain | epoch 2 | 0.406 | 2/90 | 54.18 [54.18, 54.18] | 0.0 |  | 69.06 |
| early leader | epoch 3 | 0.554 | 30/30 | 18.83 [14.17, 23.54] | 4.0 | yes | 24.43 |
| override rule | epoch 3 | 0.591 | 90/90 | 18.75 [14.05, 23.45] | 12.0 | yes | 24.36 |
| warning, abstain | epoch 3 | 0.591 | 0/90 | none followed | 0.0 |  | none |
| early leader | epoch 5 | 0.926 | 30/30 | 17.70 [13.44, 22.02] | 4.0 | yes | 20.95 |
| override rule | epoch 5 | 0.963 | 90/90 | 17.62 [13.34, 21.96] | 12.0 | yes | 20.88 |
| warning, abstain | epoch 5 | 0.963 | 0/90 | none followed | 0.0 |  | none |
| early leader | epoch 10 | 1.859 | 30/30 | 19.52 [15.01, 24.28] | 4.0 |  | 20.88 |
| override rule | epoch 10 | 1.896 | 90/90 | 19.52 [15.01, 24.28] | 12.0 |  | 20.88 |
| warning, abstain | epoch 10 | 1.896 | 3/90 | 14.20 [14.20, 14.20] | 0.0 |  | 13.75 |
| early leader | epoch 20 | 3.729 | 30/30 | 18.61 [13.96, 23.33] | 4.0 |  | 18.08 |
| override rule | epoch 20 | 3.765 | 90/90 | 18.61 [13.96, 23.33] | 12.0 |  | 18.08 |
| warning, abstain | epoch 20 | 3.765 | 3/90 | 14.20 [14.20, 14.20] | 0.0 |  | 13.75 |
| early leader | epoch 30 | 5.676 | 30/30 | 19.25 [15.07, 23.33] | 4.0 |  | 21.39 |
| override rule | epoch 30 | 5.713 | 90/90 | 18.89 [14.75, 22.98] | 12.0 |  | 21.17 |
| warning, abstain | epoch 30 | 5.713 | 3/90 | 14.20 [14.20, 14.20] | 0.0 |  | 13.75 |
| early leader | epoch 40 | 7.698 | 30/30 | 19.60 [13.76, 25.86] | 6.0 |  | 22.05 |
| override rule | epoch 40 | 7.735 | 90/90 | 18.59 [12.96, 24.71] | 18.0 |  | 20.55 |
| warning, abstain | epoch 40 | 7.735 | 0/90 | none followed | 0.0 |  | none |
| early leader | epoch 50 | 9.720 | 30/30 | 20.12 [14.43, 26.31] | 5.5 |  | 22.24 |
| override rule | epoch 50 | 9.757 | 90/90 | 19.58 [13.73, 25.85] | 18.0 |  | 22.20 |
| warning, abstain | epoch 50 | 9.757 | 0/90 | none followed | 0.0 |  | none |
| successive halving | start 1 | 0.697 | 30/30 | 22.51 [17.90, 27.39] | 1.0 |  | 24.61 |
| successive halving | start 2 | 1.541 | 30/30 | 21.73 [16.64, 27.07] | 3.0 |  | 24.52 |
| successive halving | start 3 | 2.364 | 30/30 | 19.52 [15.06, 24.15] | 3.5 |  | 21.05 |
| successive halving (factor 3) | start 1 | 0.501 | 30/30 | 19.87 [15.76, 24.01] | 2.6 | yes | 22.55 |
| successive halving (factor 3) | start 2 | 1.131 | 30/30 | 19.50 [15.30, 23.88] | 2.5 |  | 19.88 |
| successive halving (factor 3) | start 3 | 1.681 | 30/30 | 18.70 [14.14, 23.51] | 3.0 |  | 20.08 |

##### Side row: half of the runs

| method | setting | compute per decision (GPU-h) | chosen | mean regret [95% CI] | zero regret | on the frontier | main split |
|---|---|---|---|---|---|---|---|
| static H-score |  | 0.037 | 90/90 | 39.19 [30.17, 48.45] | 3.0 |  | 41.01 |
| static plain H-score |  | 0.037 | 90/90 | 28.63 [21.35, 36.25] | 7.0 | yes | 28.10 |
| static regularized H-score |  | 0.037 | 90/90 | 40.81 [30.94, 50.88] | 9.0 |  | 39.75 |
| early leader | epoch 1 | 0.401 | 30/30 | 33.22 [24.34, 42.37] | 2.5 |  | 33.42 |
| override rule | epoch 1 | 0.437 | 90/90 | 34.36 [25.01, 44.18] | 9.0 |  | 33.99 |
| warning, abstain | epoch 1 | 0.437 | 9/90 | 53.65 [19.38, 83.13] | 0.0 |  | 62.29 |
| early leader | epoch 2 | 0.801 | 30/30 | 24.70 [16.72, 33.20] | 4.0 | yes | 26.48 |
| override rule | epoch 2 | 0.838 | 90/90 | 26.49 [17.97, 35.47] | 12.0 |  | 27.35 |
| warning, abstain | epoch 2 | 0.838 | 0/90 | none followed | 0.0 |  | 69.06 |
| early leader | epoch 3 | 1.203 | 30/30 | 30.65 [21.66, 40.11] | 3.0 |  | 24.43 |
| override rule | epoch 3 | 1.239 | 90/90 | 30.65 [21.66, 40.11] | 9.0 |  | 24.36 |
| warning, abstain | epoch 3 | 1.239 | 0/90 | none followed | 0.0 |  | none |
| early leader | epoch 5 | 2.010 | 30/30 | 24.19 [16.32, 32.57] | 5.0 |  | 20.95 |
| override rule | epoch 5 | 2.046 | 90/90 | 24.19 [16.32, 32.57] | 15.0 |  | 20.88 |
| warning, abstain | epoch 5 | 2.046 | 0/90 | none followed | 0.0 |  | none |
| early leader | epoch 10 | 4.033 | 30/30 | 18.75 [10.68, 27.85] | 9.5 | yes | 20.88 |
| override rule | epoch 10 | 4.069 | 90/90 | 19.71 [11.34, 29.08] | 27.0 |  | 20.88 |
| warning, abstain | epoch 10 | 4.069 | 0/90 | none followed | 0.0 |  | 13.75 |
| early leader | epoch 20 | 8.089 | 30/30 | 23.07 [13.66, 33.48] | 9.0 |  | 18.08 |
| override rule | epoch 20 | 8.125 | 90/90 | 23.07 [13.66, 33.48] | 27.0 |  | 18.08 |
| warning, abstain | epoch 20 | 8.125 | 0/90 | none followed | 0.0 |  | 13.75 |
| early leader | epoch 30 | 12.299 | 30/30 | 24.85 [15.52, 34.53] | 8.0 |  | 21.39 |
| override rule | epoch 30 | 12.336 | 90/90 | 24.64 [15.30, 34.37] | 24.0 |  | 21.17 |
| warning, abstain | epoch 30 | 12.336 | 7/90 | 65.63 [13.13, 86.25] | 0.0 |  | 13.75 |
| early leader | epoch 40 | 16.664 | 30/30 | 26.29 [16.16, 36.96] | 8.0 |  | 22.05 |
| override rule | epoch 40 | 16.700 | 90/90 | 25.98 [15.76, 36.78] | 24.0 |  | 20.55 |
| warning, abstain | epoch 40 | 16.700 | 10/90 | 48.75 [10.31, 78.94] | 0.0 |  | none |
| early leader | epoch 50 | 21.029 | 30/30 | 25.09 [15.76, 35.19] | 6.5 |  | 22.24 |
| override rule | epoch 50 | 21.066 | 90/90 | 25.05 [15.69, 35.15] | 21.0 |  | 22.20 |
| warning, abstain | epoch 50 | 21.066 | 7/90 | 42.86 [9.38, 86.25] | 0.0 |  | none |
| successive halving | start 1 | 1.581 | 30/30 | 21.83 [14.20, 30.03] | 6.7 | yes | 24.61 |
| successive halving | start 2 | 3.214 | 30/30 | 21.66 [13.66, 30.25] | 8.7 |  | 24.52 |
| successive halving | start 3 | 5.008 | 30/30 | 25.97 [16.30, 36.54] | 8.0 |  | 21.05 |
| successive halving (factor 3) | start 1 | 1.103 | 30/30 | 23.31 [15.62, 31.71] | 4.7 | yes | 22.55 |
| successive halving (factor 3) | start 2 | 2.313 | 30/30 | 21.38 [13.49, 30.08] | 7.3 | yes | 19.88 |
| successive halving (factor 3) | start 3 | 3.480 | 30/30 | 23.83 [15.00, 33.21] | 7.0 |  | 20.08 |

##### 20 more random splits (mean regret)

| method | setting | main split | lowest | median | highest |
|---|---|---|---|---|---|
| static H-score |  | 41.01 | 32.45 | 38.34 | 42.85 |
| static plain H-score |  | 28.10 | 21.77 | 26.94 | 29.70 |
| static regularized H-score |  | 39.75 | 33.74 | 39.50 | 43.68 |
| early leader | epoch 1 | 33.42 | 26.07 | 31.91 | 37.60 |
| override rule | epoch 1 | 33.99 | 25.83 | 31.89 | 37.64 |
| warning, abstain | epoch 1 | 62.29 | 0.00 | 44.28 | 86.25 |
| early leader | epoch 2 | 26.48 | 14.48 | 27.75 | 33.00 |
| override rule | epoch 2 | 27.35 | 14.03 | 27.87 | 33.00 |
| warning, abstain | epoch 2 | 69.06 | 0.00 | 19.56 | 69.06 |
| early leader | epoch 3 | 24.43 | 19.21 | 24.96 | 33.74 |
| override rule | epoch 3 | 24.36 | 19.21 | 24.96 | 33.74 |
| warning, abstain | epoch 3 | none | 0.00 | 21.79 | 68.44 |
| early leader | epoch 5 | 20.95 | 17.01 | 22.02 | 32.43 |
| override rule | epoch 5 | 20.88 | 17.01 | 22.02 | 32.43 |
| warning, abstain | epoch 5 | none | 0.00 | 7.50 | 46.93 |
| early leader | epoch 10 | 20.88 | 15.31 | 20.75 | 27.02 |
| override rule | epoch 10 | 20.88 | 15.31 | 20.57 | 27.02 |
| warning, abstain | epoch 10 | 13.75 | 0.00 | 9.19 | 58.55 |
| early leader | epoch 20 | 18.08 | 15.26 | 21.37 | 26.19 |
| override rule | epoch 20 | 18.08 | 15.26 | 21.04 | 26.19 |
| warning, abstain | epoch 20 | 13.75 | 3.20 | 11.88 | 48.44 |
| early leader | epoch 30 | 21.39 | 11.65 | 20.78 | 25.48 |
| override rule | epoch 30 | 21.17 | 11.31 | 20.85 | 25.48 |
| warning, abstain | epoch 30 | 13.75 | 3.20 | 11.17 | 55.00 |
| early leader | epoch 40 | 22.05 | 14.61 | 20.30 | 24.37 |
| override rule | epoch 40 | 20.55 | 14.61 | 20.40 | 24.87 |
| warning, abstain | epoch 40 | none | 3.44 | 20.08 | 43.36 |
| early leader | epoch 50 | 22.24 | 14.11 | 20.88 | 24.94 |
| override rule | epoch 50 | 22.20 | 14.11 | 20.88 | 25.23 |
| warning, abstain | epoch 50 | none | 3.20 | 17.19 | 43.36 |
| successive halving | start 1 | 24.61 | 17.81 | 22.61 | 30.75 |
| successive halving | start 2 | 24.52 | 15.29 | 21.39 | 27.95 |
| successive halving | start 3 | 21.05 | 14.49 | 20.67 | 26.15 |
| successive halving (factor 3) | start 1 | 22.55 | 18.64 | 24.70 | 33.35 |
| successive halving (factor 3) | start 2 | 19.88 | 13.83 | 21.75 | 28.69 |
| successive halving (factor 3) | start 3 | 20.08 | 13.68 | 21.79 | 29.44 |

Files: paperC_split_eval.tsv 78b4227f395fb46f5e1f28f9c836d798

Definitions, functions of analysis/paperC_split_eval.py: the StudentBERT outcome held_out() (line
53), the split of the runs split() (line 120), curve, cost and outcome of a model model() (line
129), ties in the early leader tied() (line 168), halving over random orders halving() (line 183),
the cost ratios at_ratio() (line 237).

_Read: on StudentBERT the correction changes the regrets little. H-score alone has a mean regret of
0.0013 AUC (0.0012 in 12.27), the early leader at epoch 3 has 0.0007 (0.0006), halving from epoch 1
has 0.0007 (0.0007) and full fine-tuning 0.0004 (0.0003). On Quick-Tune it changes them a lot. 586
of 614 model and task pairs and all 30 tasks remain. The early leader goes from 1.06 to 20.88 points
at epoch 10 and from 0.00 to 22.24 at epoch 50, and halving with factor 3 from epoch 2 goes from
4.28 to 19.88. Dropping the models is not the reason: under the rules of 12.27 the remaining models
give 0.74, 0.00 and 3.26. So the low Quick-Tune regrets in the reading of 12.27 (1.06 and 2.51) do
not hold once the runs are separated; at epoch 50 zero was automatic there. That the warning follows
few decisions still holds (0 to 9 of 90). The split also leaves 2 selection runs per model and fewer
reference runs, which adds noise, and the tie rule changed; these effects are not separated. With
half of the runs for selection the early leader has 18.75 at epoch 10 and 25.09 at epoch 50; it is
lower than on the main split at 3 of its 9 budgets and higher at 6. Plain H-score, which reads no
curve, has 28.10 [21.16, 35.63] (26.23 in 12.27). It is on the frontier at all six cost ratios
tested; scoring would cost as much as the early leader at epoch 2, which has a lower regret, at a
ratio of 10.1. The lowest regret of a method that chooses on every task is 18.08 [11.01, 25.88], for
the early leader and the override rule at epoch 20; the early leader needs 3.729 GPU-hours there
against 0.037 for scoring at ratio 1. It is the lowest of many rows on one split. Over 20 more
splits the early leader at epoch 20 has a median of 21.37 (15.26 to 26.19), halving with factor 3
from epoch 2 has 21.75 (13.83 to 28.69) and plain H-score 26.94 (21.77 to 29.70). The intervals of
these methods overlap and no paired difference was computed, so none is shown to be better than
plain H-score. The early leader at epoch 2 is below it on the main split (26.48) and above it in the
median of the other splits (27.75); at epoch 3 it is below it in both (24.43 and 24.96). Shrunk and
regularized H-score have higher mean regret on the main split, 41.01 and 39.75. Limits: the best
model of a task is picked from noisy reference medians, some from 2 runs, so every Quick-Tune regret
here probably includes noise that no method can remove; its size was not measured. Curves and
outcome use the same validation images, which the estimators may also have seen. StudentBERT has 7
targets. Quick-Tune's hardware is not recorded, so ratio 1 is an assumption._

### 15.30 Paper C: a score combined with early results, with a weight learned from other tasks

Task: Prof. Hazra (document "Paper C: First Four Tasks", received 2027-01-01), Task 3: does a score
help when it is combined with early results using a weight learned from other tasks? Halving on w S
+ (1 - w) V is compared with halving on the early result V alone and with a fixed weight of 0.5.

Design: docs/paperC_learned_weight_design.md (commit 8ea6f08), one commit before the scripts and
tests (6fe70f3), which were already written by then and had been tried on simulated data only, and
before the run, all on 2027-01-01. Evidence class: pre-specified analysis of known data: every
curve, outcome and score was recorded before, and so were the results of 12.27, 12.34 and 15.28. No
model was trained. NLP is provisional (12.29).

Run: cluster job 13191398 (CPU, 2027-01-01, COMPLETED 0:0, 1 h 47 min, shared with 15.31), once,
after its 14 tests and the one test of analysis/paperC_pca_logme.py passed. That script computed the
1,842 LogME values on 128 principal components (file paperC_qt_logme_pca128.jsonl, md5
d574700b0d36e26e1432b9685e5bb370) and they reproduce the three pca128 LogME rows of 12.26. On the
Mac the means, shares and differences of every budget row were computed again from
paperC_learned_weight.tsv with separate code, and the intervals with other random resamples; they
agree.

Files (md5): docs/paperC_learned_weight_design.md 768377892eebe8149ab27d4d1c0172d7,
analysis/paperC_learned_weight.py 5f166a968af63e169c06545323e977fe, analysis/paperC_pca_logme.py
166e5f7dc72d48d7387c2455498a76f2, tests/test_paperC_learned_weight.py
ca26b65468c13aecf9c9ae6231c2a137, tests/test_paperC_pca_logme.py d0aa5dcceb65cfa7e6a4b31a96a608c3,
analysis/paperC_split_eval.py 46d5f8e472b6b21dd22d31235100d748, analysis/prior_informed_halving.py
9e8f31704210e0ef6bf2e8fe6c171200, analysis/nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840,
paperC_learned_weight_report.md 28488cba34476483c52e40ad85527fe1. The data files are listed in the
report.

Report as written by analysis/paperC_learned_weight.py (headings lowered two levels):

Design: docs/paperC_learned_weight_design.md. Checks passed: the simulated data below; V alone gives the U rows of 12.34 (StudentBERT, NLP) and the halving rows of the corrected 12.27 (StudentBERT, and Quick-Tune with means); the H-score records are those of 12.27; the 10-epoch NLP runs match their recorded runs; the reference runs give the outcomes. Random orders for ties: 1000. Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, early_ft_epochs.tsv 602d8f8e997384835453edcc45e8e6da, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, paperC_split_eval.tsv 78b4227f395fb46f5e1f28f9c836d798, prior_informed_halving_r3.tsv 5a9ce3dccc911e96524e3c2cc692d9c9, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e, paperC_qt_logme_pca128.jsonl d574700b0d36e26e1432b9685e5bb370, unnormalized_args_table.csv ae6347588476031b1a4c3d7d90ee464a, eval_top1.json 3a6a9423328d49aa0e24b9ef3a49d839, train_time.json 9e9a7f4709143249f08ddcaa04081606, eval_time.json 5deca7e8e41dcf78fdf15a9994641424; 630 NLP 10-epoch runs (manifest md5 b9301dfc082b1e045459546c26521f56).

Negative differences favor the learned weight.

#### Simulated data

| data shape | score | mean w | 10th to 90th percentile |
|---|---|---|---|
| studentbert | useless | 0.014 | 0.000 to 0.046 |
| studentbert | good | 0.460 | 0.281 to 0.619 |
| nlp | useless | 0.026 | 0.000 to 0.073 |
| nlp | good | 0.502 | 0.296 to 0.704 |
| quicktune | useless | 0.001 | 0.000 to 0.003 |
| quicktune | good | 0.484 | 0.440 to 0.536 |

Passed (200 simulated data sets per row).

#### studentbert (test AUC)

##### plain H-score

21 decisions, 7 tasks, 8 to 8 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15% | 0.0009 | 0.086 (11.8%) | 0.0009 | 0.077 (9.6%) | 0.0004 | 0.085 (11.6%) | -0.0000 [-0.0005, 0.0004] | 0.0005 [-0.0001, 0.0017] | 0.0009 | 0.076 (10.7%) | -0.0000 [-0.0001, 0.0000] |
| 20% | 0.0011 | 0.125 (14.0%) | 0.0009 | 0.077 (9.6%) | 0.0004 | 0.085 (11.6%) | 0.0001 [-0.0002, 0.0004] | 0.0007 [-0.0000, 0.0019] | 0.0009 | 0.076 (10.7%) | 0.0001 [-0.0001, 0.0004] |
| 30% | 0.0011 | 0.125 (14.0%) | 0.0013 | 0.080 (11.2%) | 0.0004 | 0.085 (11.6%) | -0.0002 [-0.0010, 0.0004] | 0.0007 [-0.0000, 0.0019] | 0.0009 | 0.076 (10.7%) | 0.0001 [-0.0001, 0.0004] |
| 40% | 0.0011 | 0.125 (14.0%) | 0.0013 | 0.080 (11.2%) | 0.0004 | 0.085 (11.6%) | -0.0002 [-0.0010, 0.0004] | 0.0007 [-0.0000, 0.0019] | 0.0009 | 0.076 (10.7%) | 0.0001 [-0.0001, 0.0004] |
| 50% | 0.0011 | 0.125 (14.0%) | 0.0013 | 0.080 (11.2%) | 0.0004 | 0.085 (11.6%) | -0.0002 [-0.0010, 0.0004] | 0.0007 [-0.0000, 0.0019] | 0.0009 | 0.076 (10.7%) | 0.0001 [-0.0001, 0.0004] |

Budgets without a schedule that fits for all three methods and every left-out task: 10%.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.695 | 0.662 | 0.735 | 0/7 |  | 0/21 |
| 1 | 2 | 0.523 | 0.437 | 0.626 | 0/7 |  | 0/21 |
| 1 | 3 | 0.373 | 0.305 | 0.470 | 0/7 |  | 0/21 |
| 1 | 4 | 0.336 | 0.271 | 0.408 | 0/7 |  | 0/21 |
| 2 | 2 | 0.487 | 0.387 | 0.600 | 0/7 |  | 0/21 |
| 2 | 4 | 0.374 | 0.304 | 0.469 | 0/7 |  | 0/21 |
| 2 | 6 | 0.464 | 0.389 | 0.601 | 0/7 |  | 0/21 |
| 2 | 8 | 0.505 | 0.413 | 0.669 | 0/7 |  | 0/21 |
| 5 | 5 | 0.279 | 0.178 | 0.380 | 0/7 |  | 0/21 |
| 5 | 10 | 0.806 | 0.681 | 0.925 | 0/7 |  | 0/21 |
| 5 | 15 | 0.805 | 0.665 | 0.917 | 0/7 |  | 0/21 |
| 5 | 20 | 0.753 | 0.611 | 0.868 | 0/7 |  | 0/21 |

##### LogME

21 decisions, 7 tasks, 8 to 8 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15% | 0.0005 | 0.089 (12.4%) | 0.0009 | 0.077 (9.6%) | 0.0004 | 0.089 (12.4%) | -0.0005 [-0.0015, 0.0002] | 0.0000 [-0.0003, 0.0004] | 0.0004 | 0.089 (12.4%) | 0.0000 [-0.0002, 0.0004] |
| 20% | 0.0010 | 0.090 (13.5%) | 0.0009 | 0.077 (9.6%) | 0.0004 | 0.089 (12.4%) | 0.0001 [-0.0002, 0.0004] | 0.0006 [-0.0002, 0.0018] | 0.0004 | 0.089 (12.4%) | 0.0006 [-0.0002, 0.0018] |
| 30% | 0.0010 | 0.090 (13.5%) | 0.0013 | 0.080 (11.2%) | 0.0004 | 0.089 (12.4%) | -0.0003 [-0.0011, 0.0004] | 0.0006 [-0.0002, 0.0018] | 0.0004 | 0.089 (12.4%) | 0.0006 [-0.0002, 0.0018] |
| 40% | 0.0010 | 0.090 (13.5%) | 0.0013 | 0.080 (11.2%) | 0.0004 | 0.089 (12.4%) | -0.0003 [-0.0011, 0.0004] | 0.0006 [-0.0002, 0.0018] | 0.0004 | 0.089 (12.4%) | 0.0006 [-0.0002, 0.0018] |
| 50% | 0.0010 | 0.090 (13.5%) | 0.0013 | 0.080 (11.2%) | 0.0004 | 0.089 (12.4%) | -0.0003 [-0.0011, 0.0004] | 0.0006 [-0.0002, 0.0018] | 0.0004 | 0.089 (12.4%) | 0.0006 [-0.0002, 0.0018] |

Budgets without a schedule that fits for all three methods and every left-out task: 10%.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.432 | 0.334 | 0.526 | 0/7 |  | 0/21 |
| 1 | 2 | 0.330 | 0.228 | 0.434 | 0/7 |  | 0/21 |
| 1 | 3 | 0.220 | 0.154 | 0.296 | 0/7 |  | 0/21 |
| 1 | 4 | 0.186 | 0.123 | 0.242 | 0/7 |  | 0/21 |
| 2 | 2 | 0.291 | 0.183 | 0.396 | 0/7 |  | 0/21 |
| 2 | 4 | 0.206 | 0.136 | 0.263 | 0/7 |  | 0/21 |
| 2 | 6 | 0.276 | 0.192 | 0.392 | 0/7 |  | 0/21 |
| 2 | 8 | 0.313 | 0.241 | 0.475 | 0/7 |  | 0/21 |
| 5 | 5 | 0.128 | 0.047 | 0.196 | 0/7 |  | 0/21 |
| 5 | 10 | 0.629 | 0.502 | 0.834 | 0/7 |  | 0/21 |
| 5 | 15 | 0.631 | 0.461 | 0.821 | 0/7 |  | 0/21 |
| 5 | 20 | 0.567 | 0.410 | 0.762 | 0/7 |  | 0/21 |

#### nlp (validation accuracy at epoch 10, points; provisional, 12.29)

##### plain H-score

90 decisions, 5 tasks, 7 to 7 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20% | 1.75 | 0.151 (18.0%) | 1.57 | 0.150 (17.1%) | 2.04 | 0.151 (18.0%) | 0.18 [-0.24, 0.88] | -0.29 [-0.65, 0.04] | 1.92 | 0.151 (18.0%) | -0.17 [-0.46, 0.05] |
| 30% | 1.76 | 0.174 (20.7%) | 1.57 | 0.170 (19.7%) | 1.87 | 0.188 (22.3%) | 0.19 [-0.23, 0.70] | -0.11 [-0.39, 0.16] | 1.67 | 0.187 (22.3%) | 0.09 [-0.16, 0.32] |
| 40% | 1.76 | 0.174 (20.7%) | 1.70 | 0.224 (26.6%) | 1.87 | 0.188 (22.3%) | 0.05 [-0.42, 0.57] | -0.11 [-0.39, 0.16] | 1.67 | 0.187 (22.3%) | 0.09 [-0.16, 0.32] |
| 50% | 1.86 | 0.252 (30.3%) | 1.32 | 0.364 (43.3%) | 1.87 | 0.188 (22.3%) | 0.55 [0.11, 1.03] | -0.00 [-0.37, 0.45] | 1.67 | 0.187 (22.3%) | 0.19 [-0.13, 0.56] |

Budgets without a schedule that fits for all three methods and every left-out task: 10%, 15%.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.287 | 0.207 | 0.388 | 0/5 |  | 0/90 |
| 1 | 2 | 0.299 | 0.202 | 0.363 | 0/5 |  | 0/90 |
| 1 | 3 | 0.275 | 0.203 | 0.336 | 0/5 |  | 0/90 |
| 1 | 4 | 0.302 | 0.209 | 0.381 | 0/5 |  | 0/90 |
| 2 | 2 | 0.245 | 0.170 | 0.300 | 0/5 |  | 0/90 |
| 2 | 4 | 0.297 | 0.206 | 0.389 | 0/5 |  | 0/90 |
| 2 | 6 | 0.308 | 0.217 | 0.397 | 0/5 |  | 0/90 |
| 2 | 8 | 0.301 | 0.202 | 0.366 | 0/5 |  | 0/90 |
| 3 | 3 | 0.230 | 0.171 | 0.287 | 0/5 |  | 0/90 |
| 3 | 6 | 0.320 | 0.222 | 0.416 | 0/5 |  | 0/90 |
| 3 | 9 | 0.419 | 0.244 | 0.533 | 0/5 |  | 0/90 |
| 3 | 10 | 0.414 | 0.218 | 0.529 | 0/5 |  | 0/90 |

##### plain H-score, without RTE and Airline

54 decisions, 3 tasks, 7 to 7 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20% | 1.97 | 0.193 (17.9%) | 1.26 | 0.155 (14.4%) | 2.11 | 0.193 (17.8%) | 0.70 [-0.05, 2.05] | -0.15 [-0.40, 0.02] | 1.94 | 0.193 (17.9%) | 0.03 [-0.06, 0.12] |
| 30% | 1.74 | 0.224 (20.9%) | 1.26 | 0.155 (14.4%) | 2.00 | 0.250 (23.1%) | 0.48 [-0.19, 1.68] | -0.26 [-0.60, 0.01] | 1.92 | 0.239 (22.2%) | -0.18 [-0.38, 0.03] |
| 40% | 1.74 | 0.224 (20.9%) | 1.52 | 0.232 (22.2%) | 2.00 | 0.250 (23.1%) | 0.22 [-0.19, 0.90] | -0.26 [-0.60, 0.01] | 1.92 | 0.239 (22.2%) | -0.18 [-0.38, 0.03] |
| 50% | 1.74 | 0.224 (20.9%) | 1.53 | 0.251 (24.2%) | 2.00 | 0.250 (23.1%) | 0.21 [-0.19, 0.87] | -0.26 [-0.60, 0.01] | 1.92 | 0.239 (22.2%) | -0.18 [-0.38, 0.03] |

Budgets without a schedule that fits for all three methods and every left-out task: 10%, 15%.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.238 | 0.093 | 0.361 | 0/3 |  | 0/54 |
| 1 | 2 | 0.296 | 0.125 | 0.393 | 0/3 |  | 0/54 |
| 1 | 3 | 0.235 | 0.103 | 0.305 | 0/3 |  | 0/54 |
| 1 | 4 | 0.260 | 0.083 | 0.359 | 0/3 |  | 0/54 |
| 2 | 2 | 0.237 | 0.106 | 0.311 | 0/3 |  | 0/54 |
| 2 | 4 | 0.247 | 0.078 | 0.353 | 0/3 |  | 0/54 |
| 2 | 6 | 0.251 | 0.084 | 0.350 | 0/3 |  | 0/54 |
| 2 | 8 | 0.296 | 0.118 | 0.390 | 0/3 |  | 0/54 |
| 3 | 3 | 0.200 | 0.096 | 0.265 | 0/3 |  | 0/54 |
| 3 | 6 | 0.250 | 0.081 | 0.356 | 0/3 |  | 0/54 |
| 3 | 9 | 0.281 | 0.104 | 0.384 | 0/3 |  | 0/54 |
| 3 | 10 | 0.227 | 0.073 | 0.324 | 0/3 |  | 0/54 |

##### LogME

90 decisions, 5 tasks, 7 to 7 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20% | 1.87 | 0.157 (18.7%) | 1.57 | 0.150 (17.1%) | 1.66 | 0.157 (18.7%) | 0.30 [-0.30, 1.18] | 0.21 [-0.04, 0.59] | 1.85 | 0.157 (18.7%) | 0.02 [-0.01, 0.06] |
| 30% | 1.73 | 0.194 (23.1%) | 1.57 | 0.170 (19.7%) | 1.57 | 0.193 (23.0%) | 0.16 [-0.44, 0.99] | 0.16 [-0.16, 0.62] | 1.70 | 0.193 (23.0%) | 0.03 [-0.06, 0.12] |
| 40% | 1.73 | 0.194 (23.1%) | 1.70 | 0.224 (26.6%) | 1.57 | 0.193 (23.0%) | 0.03 [-0.66, 0.84] | 0.16 [-0.16, 0.62] | 1.70 | 0.193 (23.0%) | 0.03 [-0.06, 0.12] |
| 50% | 1.73 | 0.194 (23.1%) | 1.32 | 0.364 (43.3%) | 1.57 | 0.193 (23.0%) | 0.41 [-0.10, 1.00] | 0.16 [-0.16, 0.62] | 1.80 | 0.213 (26.7%) | -0.07 [-0.30, 0.10] |

Budgets without a schedule that fits for all three methods and every left-out task: 10%, 15%.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.352 | 0.174 | 0.522 | 0/5 |  | 0/90 |
| 1 | 2 | 0.348 | 0.249 | 0.465 | 0/5 |  | 0/90 |
| 1 | 3 | 0.321 | 0.229 | 0.442 | 0/5 |  | 0/90 |
| 1 | 4 | 0.353 | 0.257 | 0.493 | 0/5 |  | 0/90 |
| 2 | 2 | 0.289 | 0.199 | 0.397 | 0/5 |  | 0/90 |
| 2 | 4 | 0.349 | 0.229 | 0.506 | 0/5 |  | 0/90 |
| 2 | 6 | 0.357 | 0.247 | 0.511 | 0/5 |  | 0/90 |
| 2 | 8 | 0.352 | 0.252 | 0.475 | 0/5 |  | 0/90 |
| 3 | 3 | 0.271 | 0.168 | 0.388 | 0/5 |  | 0/90 |
| 3 | 6 | 0.370 | 0.263 | 0.533 | 0/5 |  | 0/90 |
| 3 | 9 | 0.466 | 0.298 | 0.643 | 0/5 |  | 0/90 |
| 3 | 10 | 0.464 | 0.271 | 0.644 | 0/5 |  | 0/90 |

##### LogME, without RTE and Airline

54 decisions, 3 tasks, 7 to 7 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20% | 2.01 | 0.199 (18.5%) | 1.26 | 0.155 (14.4%) | 2.30 | 0.199 (18.4%) | 0.74 [0.00, 2.12] | -0.29 [-0.67, -0.02] | 2.19 | 0.199 (18.4%) | -0.18 [-0.39, 0.04] |
| 30% | 1.86 | 0.214 (20.0%) | 1.26 | 0.155 (14.4%) | 2.19 | 0.230 (21.5%) | 0.60 [0.00, 1.68] | -0.33 [-0.97, -0.01] | 2.09 | 0.246 (22.8%) | -0.23 [-0.52, 0.08] |
| 40% | 1.86 | 0.214 (20.0%) | 1.52 | 0.232 (22.2%) | 2.19 | 0.230 (21.5%) | 0.34 [0.00, 0.90] | -0.33 [-0.97, -0.01] | 2.09 | 0.246 (22.8%) | -0.23 [-0.52, 0.08] |
| 50% | 1.84 | 0.299 (27.1%) | 1.53 | 0.251 (24.2%) | 2.25 | 0.298 (27.8%) | 0.31 [-0.05, 0.87] | -0.41 [-0.97, -0.06] | 2.09 | 0.246 (22.8%) | -0.24 [-0.52, 0.03] |

Budgets without a schedule that fits for all three methods and every left-out task: 10%, 15%.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.169 | 0.033 | 0.276 | 0/3 |  | 0/54 |
| 1 | 2 | 0.228 | 0.063 | 0.331 | 0/3 |  | 0/54 |
| 1 | 3 | 0.179 | 0.053 | 0.256 | 0/3 |  | 0/54 |
| 1 | 4 | 0.198 | 0.034 | 0.282 | 0/3 |  | 0/54 |
| 2 | 2 | 0.178 | 0.053 | 0.254 | 0/3 |  | 0/54 |
| 2 | 4 | 0.183 | 0.033 | 0.274 | 0/3 |  | 0/54 |
| 2 | 6 | 0.190 | 0.039 | 0.274 | 0/3 |  | 0/54 |
| 2 | 8 | 0.227 | 0.058 | 0.322 | 0/3 |  | 0/54 |
| 3 | 3 | 0.148 | 0.050 | 0.200 | 0/3 |  | 0/54 |
| 3 | 6 | 0.189 | 0.037 | 0.281 | 0/3 |  | 0/54 |
| 3 | 9 | 0.216 | 0.053 | 0.303 | 0/3 |  | 0/54 |
| 3 | 10 | 0.165 | 0.028 | 0.250 | 0/3 |  | 0/54 |

#### quicktune (top-1 points)

##### plain H-score

90 decisions, 30 tasks, 17 to 21 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10% | 17.52 | 0.651 (6.7%) | 19.87 | 0.501 (5.1%) | 18.29 | 0.608 (6.3%) | -2.34 [-5.89, 0.77] | -0.77 [-2.12, 0.00] | 18.12 | 0.620 (6.4%) | -0.59 [-1.58, 0.00] |
| 15% | 17.52 | 0.651 (6.7%) | 22.74 | 0.590 (6.1%) | 20.50 | 0.675 (6.9%) | -5.22 [-9.63, -1.29] | -2.98 [-6.24, -0.57] | 18.12 | 0.620 (6.4%) | -0.59 [-1.58, 0.00] |
| 20% | 18.10 | 0.692 (7.2%) | 19.18 | 1.637 (16.9%) | 20.50 | 0.675 (6.9%) | -1.08 [-5.26, 2.80] | -2.40 [-5.56, -0.20] | 18.12 | 0.620 (6.4%) | -0.02 [-0.59, 0.54] |
| 30% | 19.38 | 0.728 (7.6%) | 19.18 | 1.637 (16.9%) | 20.06 | 1.794 (18.7%) | 0.21 [-2.85, 3.36] | -0.68 [-2.22, 0.78] | 20.06 | 1.728 (18.0%) | -0.68 [-1.55, -0.04] |
| 40% | 19.38 | 0.728 (7.6%) | 19.18 | 1.637 (16.9%) | 20.06 | 1.794 (18.7%) | 0.21 [-2.85, 3.36] | -0.68 [-2.22, 0.78] | 20.06 | 1.728 (18.0%) | -0.68 [-1.55, -0.04] |
| 50% | 19.38 | 0.728 (7.6%) | 19.18 | 1.637 (16.9%) | 20.06 | 1.794 (18.7%) | 0.21 [-2.85, 3.36] | -0.68 [-2.22, 0.78] | 20.06 | 1.728 (18.0%) | -0.68 [-1.55, -0.04] |

Budgets without a schedule that fits for all three methods and every left-out task: none.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.811 | 0.776 | 0.847 | 0/30 |  | 0/90 |
| 1 | 2 | 0.617 | 0.594 | 0.651 | 0/30 |  | 0/90 |
| 1 | 3 | 0.518 | 0.493 | 0.550 | 0/30 |  | 0/90 |
| 1 | 4 | 0.462 | 0.432 | 0.499 | 0/30 |  | 0/90 |
| 1 | 8 | 0.413 | 0.377 | 0.450 | 0/30 |  | 0/90 |
| 1 | 9 | 0.386 | 0.356 | 0.417 | 0/30 |  | 0/90 |
| 1 | 16 | 0.368 | 0.339 | 0.405 | 0/30 |  | 0/90 |
| 2 | 2 | 0.555 | 0.529 | 0.589 | 0/30 |  | 0/90 |
| 2 | 4 | 0.413 | 0.385 | 0.446 | 0/30 |  | 0/90 |
| 2 | 6 | 0.383 | 0.334 | 0.414 | 0/30 |  | 0/90 |
| 2 | 8 | 0.373 | 0.329 | 0.406 | 0/30 |  | 0/90 |
| 2 | 16 | 0.353 | 0.292 | 0.386 | 0/30 |  | 0/90 |
| 2 | 18 | 0.334 | 0.288 | 0.364 | 0/30 |  | 0/90 |
| 2 | 32 | 0.374 | 0.337 | 0.415 | 0/30 |  | 0/90 |
| 3 | 3 | 0.451 | 0.431 | 0.481 | 0/30 |  | 0/90 |
| 3 | 6 | 0.356 | 0.323 | 0.385 | 0/30 |  | 0/90 |
| 3 | 9 | 0.316 | 0.276 | 0.341 | 0/30 |  | 0/90 |
| 3 | 12 | 0.322 | 0.279 | 0.349 | 0/30 |  | 0/90 |
| 3 | 24 | 0.321 | 0.290 | 0.352 | 0/30 |  | 0/90 |
| 3 | 27 | 0.344 | 0.309 | 0.378 | 0/30 |  | 0/90 |
| 3 | 48 | 0.346 | 0.317 | 0.381 | 0/30 |  | 0/90 |

##### regularized H-score

90 decisions, 30 tasks, 17 to 21 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10% | 20.47 | 0.763 (7.8%) | 19.87 | 0.501 (5.1%) | 18.69 | 0.901 (9.3%) | 0.60 [-4.13, 5.62] | 1.77 [-2.01, 6.36] | 19.57 | 0.630 (6.5%) | 0.89 [-4.49, 6.55] |
| 15% | 21.29 | 0.784 (8.0%) | 22.74 | 0.590 (6.1%) | 17.52 | 1.322 (13.6%) | -1.45 [-6.82, 4.20] | 3.77 [-1.10, 9.37] | 22.00 | 0.707 (7.2%) | -0.71 [-5.46, 4.06] |
| 20% | 21.17 | 1.705 (17.5%) | 19.18 | 1.637 (16.9%) | 18.68 | 1.844 (19.0%) | 1.99 [-3.28, 7.98] | 2.49 [-2.19, 7.69] | 23.28 | 0.797 (8.2%) | -2.12 [-7.34, 3.08] |
| 30% | 16.60 | 2.753 (28.4%) | 19.18 | 1.637 (16.9%) | 15.24 | 1.978 (20.3%) | -2.58 [-7.28, 1.72] | 1.36 [-2.33, 6.16] | 13.64 | 2.767 (28.5%) | 2.96 [0.21, 7.42] |
| 40% | 16.60 | 2.753 (28.4%) | 19.18 | 1.637 (16.9%) | 15.24 | 1.978 (20.3%) | -2.58 [-7.28, 1.72] | 1.36 [-2.33, 6.16] | 13.64 | 2.767 (28.5%) | 2.96 [0.21, 7.42] |
| 50% | 16.60 | 2.753 (28.4%) | 19.18 | 1.637 (16.9%) | 15.24 | 1.978 (20.3%) | -2.58 [-7.28, 1.72] | 1.36 [-2.33, 6.16] | 13.64 | 2.767 (28.5%) | 2.96 [0.21, 7.42] |

Budgets without a schedule that fits for all three methods and every left-out task: none.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.827 | 0.791 | 0.862 | 0/30 |  | 0/90 |
| 1 | 2 | 0.630 | 0.594 | 0.667 | 0/30 |  | 0/90 |
| 1 | 3 | 0.532 | 0.505 | 0.579 | 0/30 |  | 0/90 |
| 1 | 4 | 0.475 | 0.445 | 0.530 | 0/30 |  | 0/90 |
| 1 | 8 | 0.425 | 0.399 | 0.480 | 0/30 |  | 0/90 |
| 1 | 9 | 0.398 | 0.367 | 0.447 | 0/30 |  | 0/90 |
| 1 | 16 | 0.378 | 0.347 | 0.433 | 0/30 |  | 0/90 |
| 2 | 2 | 0.568 | 0.536 | 0.604 | 0/30 |  | 0/90 |
| 2 | 4 | 0.426 | 0.395 | 0.477 | 0/30 |  | 0/90 |
| 2 | 6 | 0.395 | 0.345 | 0.445 | 0/30 |  | 0/90 |
| 2 | 8 | 0.385 | 0.339 | 0.436 | 0/30 |  | 0/90 |
| 2 | 16 | 0.362 | 0.298 | 0.413 | 0/30 |  | 0/90 |
| 2 | 18 | 0.343 | 0.293 | 0.391 | 0/30 |  | 0/90 |
| 2 | 32 | 0.385 | 0.346 | 0.444 | 0/30 |  | 0/90 |
| 3 | 3 | 0.464 | 0.430 | 0.507 | 0/30 |  | 0/90 |
| 3 | 6 | 0.368 | 0.333 | 0.415 | 0/30 |  | 0/90 |
| 3 | 9 | 0.326 | 0.284 | 0.368 | 0/30 |  | 0/90 |
| 3 | 12 | 0.330 | 0.286 | 0.375 | 0/30 |  | 0/90 |
| 3 | 24 | 0.330 | 0.296 | 0.378 | 0/30 |  | 0/90 |
| 3 | 27 | 0.354 | 0.317 | 0.406 | 0/30 |  | 0/90 |
| 3 | 48 | 0.356 | 0.325 | 0.408 | 0/30 |  | 0/90 |

##### LogME on 128 principal components

90 decisions, 30 tasks, 17 to 21 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10% | 16.79 | 0.831 (8.6%) | 19.87 | 0.501 (5.1%) | 18.72 | 0.842 (8.7%) | -3.08 [-6.96, 0.59] | -1.94 [-5.74, 1.09] | 19.59 | 0.607 (6.3%) | -2.81 [-8.01, 1.34] |
| 15% | 18.20 | 0.890 (9.3%) | 22.74 | 0.590 (6.1%) | 20.11 | 0.983 (10.2%) | -4.54 [-9.36, -0.17] | -1.91 [-6.45, 2.10] | 20.81 | 1.174 (12.0%) | -2.61 [-7.56, 1.35] |
| 20% | 19.31 | 1.073 (11.2%) | 19.18 | 1.637 (16.9%) | 17.15 | 1.802 (18.6%) | 0.14 [-4.78, 4.68] | 2.17 [-1.78, 6.09] | 16.35 | 1.854 (19.1%) | 2.96 [-0.59, 6.74] |
| 30% | 19.31 | 1.073 (11.2%) | 19.18 | 1.637 (16.9%) | 17.54 | 1.830 (18.9%) | 0.14 [-4.78, 4.68] | 1.77 [-2.09, 5.61] | 16.45 | 2.692 (27.8%) | 2.87 [-0.25, 6.08] |
| 40% | 19.31 | 1.073 (11.2%) | 19.18 | 1.637 (16.9%) | 17.54 | 1.830 (18.9%) | 0.14 [-4.78, 4.68] | 1.77 [-2.09, 5.61] | 16.45 | 2.692 (27.8%) | 2.87 [-0.25, 6.08] |
| 50% | 19.31 | 1.073 (11.2%) | 19.18 | 1.637 (16.9%) | 17.54 | 1.830 (18.9%) | 0.14 [-4.78, 4.68] | 1.77 [-2.09, 5.61] | 16.45 | 2.692 (27.8%) | 2.87 [-0.25, 6.08] |

Budgets without a schedule that fits for all three methods and every left-out task: none.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.879 | 0.851 | 0.908 | 0/30 |  | 0/90 |
| 1 | 2 | 0.715 | 0.678 | 0.748 | 0/30 |  | 0/90 |
| 1 | 3 | 0.621 | 0.592 | 0.661 | 0/30 |  | 0/90 |
| 1 | 4 | 0.568 | 0.535 | 0.617 | 0/30 |  | 0/90 |
| 1 | 8 | 0.518 | 0.489 | 0.568 | 0/30 |  | 0/90 |
| 1 | 9 | 0.492 | 0.467 | 0.536 | 0/30 |  | 0/90 |
| 1 | 16 | 0.473 | 0.450 | 0.522 | 0/30 |  | 0/90 |
| 2 | 2 | 0.659 | 0.627 | 0.695 | 0/30 |  | 0/90 |
| 2 | 4 | 0.521 | 0.491 | 0.567 | 0/30 |  | 0/90 |
| 2 | 6 | 0.488 | 0.444 | 0.535 | 0/30 |  | 0/90 |
| 2 | 8 | 0.478 | 0.437 | 0.525 | 0/30 |  | 0/90 |
| 2 | 16 | 0.456 | 0.400 | 0.503 | 0/30 |  | 0/90 |
| 2 | 18 | 0.436 | 0.395 | 0.480 | 0/30 |  | 0/90 |
| 2 | 32 | 0.479 | 0.449 | 0.530 | 0/30 |  | 0/90 |
| 3 | 3 | 0.557 | 0.529 | 0.596 | 0/30 |  | 0/90 |
| 3 | 6 | 0.460 | 0.431 | 0.505 | 0/30 |  | 0/90 |
| 3 | 9 | 0.418 | 0.380 | 0.457 | 0/30 |  | 0/90 |
| 3 | 12 | 0.422 | 0.384 | 0.464 | 0/30 |  | 0/90 |
| 3 | 24 | 0.422 | 0.396 | 0.467 | 0/30 |  | 0/90 |
| 3 | 27 | 0.448 | 0.418 | 0.494 | 0/30 |  | 0/90 |
| 3 | 48 | 0.450 | 0.425 | 0.497 | 0/30 |  | 0/90 |

##### plain LogME, models that have it

90 decisions, 30 tasks, 9 to 13 models.

| budget | learned: regret | learned: GPU-h (share) | V alone: regret | V alone: GPU-h (share) | fixed 0.5: regret | fixed 0.5: GPU-h (share) | learned - V alone [95% CI] | learned - fixed 0.5 [95% CI] | fixed 0.5, step 2 scale: regret | fixed 0.5, step 2 scale: GPU-h (share) | learned - it [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10% | 14.89 | 0.243 (6.4%) | 12.77 | 0.374 (9.7%) | 14.62 | 0.233 (6.2%) | 2.12 [-3.74, 9.00] | 0.27 [-0.31, 1.04] | 12.34 | 0.224 (5.9%) | 2.55 [-1.56, 7.87] |
| 15% | 14.17 | 0.456 (12.1%) | 12.77 | 0.374 (9.7%) | 13.96 | 0.481 (12.8%) | 1.40 [-3.06, 7.02] | 0.21 [-2.34, 2.55] | 13.59 | 0.438 (11.6%) | 0.58 [-4.89, 6.38] |
| 20% | 14.50 | 0.474 (12.6%) | 13.00 | 0.378 (9.8%) | 13.81 | 0.673 (17.8%) | 1.50 [-2.91, 7.13] | 0.69 [-1.99, 3.18] | 14.09 | 0.458 (12.1%) | 0.41 [-5.05, 6.17] |
| 30% | 14.50 | 0.474 (12.6%) | 13.00 | 0.378 (9.8%) | 13.81 | 0.673 (17.8%) | 1.50 [-2.91, 7.13] | 0.69 [-1.99, 3.18] | 14.09 | 0.458 (12.1%) | 0.41 [-5.05, 6.17] |
| 40% | 14.50 | 0.474 (12.6%) | 13.00 | 0.378 (9.8%) | 13.81 | 0.673 (17.8%) | 1.50 [-2.91, 7.13] | 0.69 [-1.99, 3.18] | 14.09 | 0.458 (12.1%) | 0.41 [-5.05, 6.17] |
| 50% | 14.50 | 0.474 (12.6%) | 13.00 | 0.378 (9.8%) | 13.81 | 0.673 (17.8%) | 1.50 [-2.91, 7.13] | 0.69 [-1.99, 3.18] | 14.09 | 0.458 (12.1%) | 0.41 [-5.05, 6.17] |

Budgets without a schedule that fits for all three methods and every left-out task: none.

Weight of the score, over the left-out tasks:

| start epoch | epoch | mean w | lowest | highest | w = 0 | why no scale or not positive | decisions without first-round spread |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 0.777 | 0.703 | 0.844 | 0/30 |  | 0/90 |
| 1 | 2 | 0.591 | 0.509 | 0.698 | 0/30 |  | 0/90 |
| 1 | 3 | 0.540 | 0.451 | 0.669 | 0/30 |  | 0/90 |
| 1 | 4 | 0.476 | 0.395 | 0.590 | 0/30 |  | 0/90 |
| 1 | 8 | 0.392 | 0.316 | 0.485 | 0/30 |  | 0/90 |
| 1 | 9 | 0.340 | 0.277 | 0.419 | 0/30 |  | 0/90 |
| 2 | 2 | 0.543 | 0.468 | 0.619 | 0/30 |  | 0/90 |
| 2 | 4 | 0.416 | 0.358 | 0.493 | 0/30 |  | 0/90 |
| 2 | 6 | 0.356 | 0.310 | 0.423 | 0/30 |  | 0/90 |
| 2 | 8 | 0.356 | 0.311 | 0.419 | 0/30 |  | 0/90 |
| 2 | 16 | 0.336 | 0.294 | 0.392 | 0/30 |  | 0/90 |
| 2 | 18 | 0.332 | 0.288 | 0.387 | 0/30 |  | 0/90 |
| 3 | 3 | 0.471 | 0.408 | 0.538 | 0/30 |  | 0/90 |
| 3 | 6 | 0.344 | 0.290 | 0.403 | 0/30 |  | 0/90 |
| 3 | 9 | 0.296 | 0.254 | 0.352 | 0/30 |  | 0/90 |
| 3 | 12 | 0.315 | 0.275 | 0.373 | 0/30 |  | 0/90 |
| 3 | 24 | 0.350 | 0.310 | 0.405 | 0/30 |  | 0/90 |
| 3 | 27 | 0.356 | 0.315 | 0.410 | 0/30 |  | 0/90 |

##### 20 more random splits

| score | budget | difference | splits | lowest | median | highest | below zero |
|---|---|---|---|---|---|---|---|
| plain H-score | 10% | learned - V alone | 20 | -9.35 | -1.73 | 0.62 | 18 |
| plain H-score | 10% | learned - fixed 0.5 | 20 | -3.54 | -0.58 | 2.38 | 12 |
| plain H-score | 15% | learned - V alone | 20 | -7.44 | -1.64 | 4.27 | 16 |
| plain H-score | 15% | learned - fixed 0.5 | 20 | -1.50 | 0.53 | 2.33 | 8 |
| plain H-score | 20% | learned - V alone | 20 | -7.93 | -1.45 | 5.96 | 13 |
| plain H-score | 20% | learned - fixed 0.5 | 20 | -1.24 | 0.84 | 2.63 | 4 |
| plain H-score | 30% | learned - V alone | 20 | -7.95 | -1.38 | 5.96 | 12 |
| plain H-score | 30% | learned - fixed 0.5 | 20 | -1.91 | 0.55 | 6.14 | 5 |
| plain H-score | 40% | learned - V alone | 20 | -7.95 | -1.36 | 6.60 | 12 |
| plain H-score | 40% | learned - fixed 0.5 | 20 | -1.91 | 0.50 | 6.80 | 4 |
| plain H-score | 50% | learned - V alone | 20 | -7.95 | -1.36 | 6.60 | 12 |
| plain H-score | 50% | learned - fixed 0.5 | 20 | -1.91 | 0.50 | 6.80 | 4 |
| regularized H-score | 10% | learned - V alone | 20 | -6.55 | -1.33 | 4.51 | 17 |
| regularized H-score | 10% | learned - fixed 0.5 | 20 | -5.55 | -0.99 | 4.03 | 13 |
| regularized H-score | 15% | learned - V alone | 20 | -7.27 | -1.54 | 2.23 | 17 |
| regularized H-score | 15% | learned - fixed 0.5 | 20 | -8.60 | -0.57 | 3.02 | 12 |
| regularized H-score | 20% | learned - V alone | 20 | -9.80 | -2.11 | 2.93 | 15 |
| regularized H-score | 20% | learned - fixed 0.5 | 20 | -6.88 | -0.99 | 2.90 | 13 |
| regularized H-score | 30% | learned - V alone | 20 | -9.23 | -2.21 | 1.92 | 15 |
| regularized H-score | 30% | learned - fixed 0.5 | 20 | -5.60 | -0.12 | 3.88 | 11 |
| regularized H-score | 40% | learned - V alone | 20 | -9.23 | -2.21 | 1.92 | 15 |
| regularized H-score | 40% | learned - fixed 0.5 | 20 | -5.60 | -0.08 | 4.54 | 11 |
| regularized H-score | 50% | learned - V alone | 20 | -9.23 | -2.21 | 1.92 | 15 |
| regularized H-score | 50% | learned - fixed 0.5 | 20 | -5.60 | -0.08 | 4.54 | 11 |
| LogME on 128 principal components | 10% | learned - V alone | 20 | -5.03 | -2.92 | 2.54 | 17 |
| LogME on 128 principal components | 10% | learned - fixed 0.5 | 20 | -2.87 | 0.35 | 3.90 | 9 |
| LogME on 128 principal components | 15% | learned - V alone | 20 | -8.53 | -2.93 | 3.03 | 16 |
| LogME on 128 principal components | 15% | learned - fixed 0.5 | 20 | -3.45 | 0.12 | 3.89 | 9 |
| LogME on 128 principal components | 20% | learned - V alone | 20 | -8.29 | -3.35 | 3.08 | 17 |
| LogME on 128 principal components | 20% | learned - fixed 0.5 | 20 | -5.65 | 0.36 | 2.21 | 8 |
| LogME on 128 principal components | 30% | learned - V alone | 20 | -6.99 | -3.96 | 1.54 | 18 |
| LogME on 128 principal components | 30% | learned - fixed 0.5 | 20 | -7.81 | -0.07 | 2.32 | 11 |
| LogME on 128 principal components | 40% | learned - V alone | 20 | -6.99 | -3.96 | 1.54 | 18 |
| LogME on 128 principal components | 40% | learned - fixed 0.5 | 20 | -7.81 | -0.07 | 2.32 | 11 |
| LogME on 128 principal components | 50% | learned - V alone | 20 | -6.99 | -3.96 | 1.54 | 18 |
| LogME on 128 principal components | 50% | learned - fixed 0.5 | 20 | -7.81 | -0.07 | 2.32 | 11 |

Files: paperC_learned_weight.tsv 49d74e32b0a41d1e02dd7bc8652966f0

Definitions, functions of analysis/paperC_learned_weight.py: products over pairs of models moments()
(line 118), the weight solve() (line 134), the combined value fuse() (line 155), the schedule choice
per left-out task evaluate() (line 247), the simulated check simulated_check() (line 345). From the
table: the mean share of a method is within the budget in every row, but on single left-out
decisions it can be above it, as the design allows, for the three methods at most in 40 of 90 in the
main rows (learned weight, regularized H-score, Quick-Tune, budget 30%). On Quick-Tune, V alone
changes its schedule between the 10% and 15% budgets on 5 of the 30 tasks (factor 3, start 1 to
start 2) and has a higher regret on each of them.

_Read: in these data a score with a learned weight is not shown to help over the early result alone.
StudentBERT: in all 10 rows the interval of learned minus V alone includes zero; the differences are
-0.0005 to 0.0001 AUC. NLP (provisional): the learned weight has the higher mean regret in all 8
main rows, by 0.03 to 0.55 points, and 7 of the 8 intervals include zero. The other one, plain
H-score at 50% (0.55 [0.11, 1.03]), compares 30.3% of the full training time with 43.3% for V alone.
Without RTE and Airline it is higher in all 8 rows too (0.21 to 0.74); 5 of these intervals include
zero, and the 3 LogME intervals printed from 0.00 start just above zero, because the learned weight
is worse on each of the 3 tasks. Quick-Tune: 2 of the 18 main intervals are below zero, both at the
15% budget: plain H-score -5.22 [-9.63, -1.29] and LogME on 128 principal components -4.54 [-9.36,
-0.17]; 16 include zero. Both depend on the schedules chosen for V alone, which is worse at 15%
(22.74) than at 10% (19.87). For plain H-score the learned rows are the same at both budgets, so the
change from -2.34 [-5.89, 0.77] at 10% comes from V alone only. LogME has -3.08 [-6.96, 0.59] at
10%. In both gains the learned weight uses more compute than V alone (6.7% and 9.3% of the full time
against 6.1%). For regularized H-score all 6 intervals include zero. Plain LogME, on the models that
have it, is higher in all 6 rows (1.40 to 2.12), all inconclusive. Over 20 more splits the median
difference is below zero in all 18 rows (-1.33 to -3.96), and 12 to 18 of the 20 splits are below
zero. These splits reuse the same tasks and runs and have no interval, so they show a direction and
are not a test. Learned against fixed 0.5: no main interval excludes zero on StudentBERT (the
learned weight has the higher mean in every row) or NLP, and 2 of 18 do on Quick-Tune (plain
H-score, 15%: -2.98 [-6.24, -0.57]; 20%: -2.40 [-5.56, -0.20]); over the 20 splits the medians are
-0.99 to 0.84. With the fixed weight on the scale of step 2 these two differences are -0.59 [-1.58,
0.00] and -0.02 [-0.59, 0.54], and 6 of the 18 main Quick-Tune intervals exclude zero in opposite
directions, each at 30%, 40% and 50%: plain H-score -0.68 [-1.55, -0.04] and regularized H-score
2.96 [0.21, 7.42]. So whether learning the weight is better than a fixed one depends on the score
and the scale, and no general gain is shown. In a side row with 3 tasks (NLP LogME without RTE and
Airline) the learned weight is below fixed 0.5 in 4 of 4 rows but above V alone. Weights: w was
never 0, every scale was defined and every first round had spread. The means over the left-out tasks
are 0.128 to 0.806 on StudentBERT, 0.230 to 0.466 in the main NLP rows and 0.316 to 0.879 in the
main Quick-Tune rows, against 0.001 to 0.026 for a useless score in the simulated data. So the mean
weight is above that level without a clear gain in regret; single weights can be small (0.047 on
StudentBERT), and with 4 training tasks a small weight on NLP says little. On Quick-Tune w is
highest at epoch 1. On StudentBERT it does not fall steadily: with start epoch 5 and H-score it is
0.279 at epoch 5 and 0.806 at epoch 10. Compute: a budget is an upper limit, and the methods use
different shares of it. With plain H-score at 20% to 50% on Quick-Tune the learned weight uses 7.2%
to 7.6% and V alone 16.9%, with differences of -1.08 to 0.21 that include zero; this is not a saving
from the score, because V alone has 19.87 at 5.1% under the 10% budget. In other rows the learned
weight uses more, for example regularized H-score at 30% to 50% (28.4% against 16.9%). Neighboring
budgets often give the same schedules, so the rows are not independent. Limits: StudentBERT has 7
tasks and NLP 5; the intervals keep weights and schedules fixed; several scores and budgets are
compared without a multiplicity correction; on NLP both V and the final result are validation
accuracy, which favors V; on Quick-Tune the best model is picked from noisy reference results
(15.28) and the hardware is not recorded._

### 15.31 Paper C: 12.34 with separate selection and reference runs and every cost counted

Task: Prof. Hazra (document "Paper C: First Four Tasks", received 2027-01-01), Task 2 step 4: after
12.27 (15.28), do the same for 12.34. StudentBERT uses the other five seeds as the outcome.
Quick-Tune uses 2 selection runs, all counted in the cost, the other complete runs as the outcome,
and counts scoring. Plain and regularized H-score are added on Quick-Tune. NLP is not repeated: its
outcome in 12.34 is the published result, which shares no run with the early results, and its
scoring time was already counted.

Design: docs/paperC_halving_split_design.md (commit 8ea6f08), one commit before the script and its
test (6fe70f3), which were already written by then, and before the run, all on 2027-01-01. Evidence
class: pre-specified repeat of a known analysis; the results of 12.34 and 15.28, with the uninformed
rows, were known, no informed variant with the split was.

Run: cluster job 13191398 (the job of 15.30), once, after its 3 tests passed. The script first
reproduces every StudentBERT and Quick-Tune row of 12.34 and stops if one differs. On the Mac every
regret, interval and frontier mark was compared with paperC_halving_split.tsv and every difference
at matched compute was computed again from it; they agree.

Files (md5): docs/paperC_halving_split_design.md 7b6c4e0892ceefd94fac4be45a2c8ccb,
analysis/paperC_halving_split.py 5519a7ed717fa1b62c42ee7303e18c71,
tests/test_paperC_halving_split.py e2e7229eb8050e2765101b7e22a5e7ae, analysis/paperC_split_eval.py
46d5f8e472b6b21dd22d31235100d748, analysis/prior_informed_halving.py
9e8f31704210e0ef6bf2e8fe6c171200, paperC_halving_split_report.md 2e4f1ce7becb35eeffcc2328e79c7f93.
The data files are listed in the report.

Report as written by analysis/paperC_halving_split.py (headings lowered two levels):

Design: docs/paperC_halving_split_design.md. Checks passed: the same code gives every StudentBERT and Quick-Tune row of 12.34 on the recorded decisions, and the U rows of StudentBERT are the halving rows of the corrected 12.27. On Quick-Tune the largest difference from those rows is 0.02 points, from other random orders. Random orders: 1000. Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, early_ft_epochs.tsv 602d8f8e997384835453edcc45e8e6da, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, paperC_split_eval.tsv 78b4227f395fb46f5e1f28f9c836d798, prior_informed_halving_r3.tsv 5a9ce3dccc911e96524e3c2cc692d9c9, qt_scores.jsonl b7f48f2f5c6ee9c45ce17201a6d2f9ea, extract_log.jsonl 50ea8a9ba8fd20713c25211fd30c6f8e, unnormalized_args_table.csv ae6347588476031b1a4c3d7d90ee464a, eval_top1.json 3a6a9423328d49aa0e24b9ef3a49d839, train_time.json 9e9a7f4709143249f08ddcaa04081606, eval_time.json 5deca7e8e41dcf78fdf15a9994641424.

Negative differences favor the score.

#### studentbert, plain H-score (test AUC)

21 decisions, 7 tasks. Variants: U uninformed (random order); I0 tie-break only; I1a prune to ceil(n/2); I1b prune to ceil(n/4); I2 prior in the ranking; I3 protected pick.

| variant | schedule | compute (GPU-h) | regret [95% CI] | regret in 12.34 | on the frontier |
|---|---|---|---|---|---|
| U | factor 2, start 1 | 0.078 | 0.0007 [0.0002, 0.0013] | 0.0007 | yes |
| U | factor 2, start 2 | 0.157 | 0.0007 [0.0001, 0.0015] | 0.0007 |  |
| U | factor 2, start 5 | 0.394 | 0.0013 [0.0004, 0.0025] | 0.0013 |  |
| U | factor 3, start 1 | 0.068 | 0.0008 [0.0001, 0.0018] | 0.0008 |  |
| U | factor 3, start 2 | 0.138 | 0.0015 [0.0002, 0.0035] | 0.0014 |  |
| U | factor 3, start 5 | 0.344 | 0.0009 [0.0004, 0.0015] | 0.0009 |  |
| I0 | factor 2, start 1 | 0.085 | 0.0007 [0.0002, 0.0013] | 0.0007 |  |
| I0 | factor 2, start 2 | 0.165 | 0.0007 [0.0001, 0.0015] | 0.0007 |  |
| I0 | factor 2, start 5 | 0.402 | 0.0013 [0.0004, 0.0025] | 0.0013 |  |
| I0 | factor 3, start 1 | 0.076 | 0.0008 [0.0001, 0.0018] | 0.0008 |  |
| I0 | factor 3, start 2 | 0.146 | 0.0015 [0.0002, 0.0035] | 0.0014 |  |
| I0 | factor 3, start 5 | 0.351 | 0.0009 [0.0004, 0.0015] | 0.0009 |  |
| I1a | factor 2, start 1 | 0.037 | 0.0013 [0.0001, 0.0028] | 0.0013 |  |
| I1a | factor 2, start 2 | 0.065 | 0.0011 [0.0002, 0.0026] | 0.0011 |  |
| I1a | factor 2, start 5 | 0.152 | 0.0015 [0.0003, 0.0028] | 0.0014 |  |
| I1a | factor 3, start 1 | 0.046 | 0.0008 [0.0001, 0.0016] | 0.0007 | yes |
| I1a | factor 3, start 2 | 0.085 | 0.0014 [0.0002, 0.0034] | 0.0013 |  |
| I1a | factor 3, start 5 | 0.200 | 0.0010 [0.0004, 0.0016] | 0.0010 |  |
| I1b | factor 2, start 1 | 0.017 | 0.0015 [0.0006, 0.0024] | 0.0015 | yes |
| I1b | factor 2, start 2 | 0.027 | 0.0013 [0.0001, 0.0034] | 0.0013 | yes |
| I1b | factor 2, start 5 | 0.056 | 0.0007 [0.0000, 0.0019] | 0.0007 | yes |
| I1b | factor 3, start 1 | 0.017 | 0.0015 [0.0006, 0.0024] | 0.0015 | yes |
| I1b | factor 3, start 2 | 0.027 | 0.0013 [0.0001, 0.0034] | 0.0013 | yes |
| I1b | factor 3, start 5 | 0.056 | 0.0007 [0.0000, 0.0019] | 0.0007 | yes |
| I2 | factor 2, start 1 | 0.086 | 0.0013 [0.0003, 0.0025] | 0.0012 |  |
| I2 | factor 2, start 2 | 0.165 | 0.0013 [0.0003, 0.0025] | 0.0012 |  |
| I2 | factor 2, start 5 | 0.399 | 0.0013 [0.0003, 0.0025] | 0.0012 |  |
| I2 | factor 3, start 1 | 0.076 | 0.0007 [0.0001, 0.0016] | 0.0007 |  |
| I2 | factor 3, start 2 | 0.146 | 0.0014 [0.0004, 0.0025] | 0.0013 |  |
| I2 | factor 3, start 5 | 0.354 | 0.0014 [0.0004, 0.0025] | 0.0013 |  |
| I3 | factor 2, start 1 | 0.086 | 0.0007 [0.0002, 0.0013] | 0.0007 |  |
| I3 | factor 2, start 2 | 0.165 | 0.0005 [0.0000, 0.0013] | 0.0005 | yes |
| I3 | factor 2, start 5 | 0.404 | 0.0013 [0.0004, 0.0024] | 0.0012 |  |
| I3 | factor 3, start 1 | 0.076 | 0.0009 [0.0001, 0.0021] | 0.0008 |  |
| I3 | factor 3, start 2 | 0.146 | 0.0012 [0.0002, 0.0029] | 0.0012 |  |
| I3 | factor 3, start 5 | 0.352 | 0.0009 [0.0004, 0.0015] | 0.0009 |  |

Regret at matched compute (informed minus the U configuration at the nearest compute):

| variant | schedule | compute | nearest U | its compute | difference [95% CI] |
|---|---|---|---|---|---|
| I0 | factor 2, start 1 | 0.085 | factor 2, start 1 | 0.078 | 0.0000 [0.0000, 0.0000] |
| I0 | factor 2, start 2 | 0.165 | factor 2, start 2 | 0.157 | -0.0000 [-0.0000, 0.0000] |
| I0 | factor 2, start 5 | 0.402 | factor 2, start 5 | 0.394 | 0.0000 [0.0000, 0.0000] |
| I0 | factor 3, start 1 | 0.076 | factor 2, start 1 | 0.078 | 0.0002 [-0.0003, 0.0008] |
| I0 | factor 3, start 2 | 0.146 | factor 3, start 2 | 0.138 | 0.0000 [0.0000, 0.0000] |
| I0 | factor 3, start 5 | 0.351 | factor 3, start 5 | 0.344 | 0.0000 [0.0000, 0.0000] |
| I1a | factor 2, start 1 | 0.037 | factor 3, start 1 | 0.068 | 0.0005 [-0.0000, 0.0011] |
| I1a | factor 2, start 2 | 0.065 | factor 3, start 1 | 0.068 | 0.0003 [-0.0004, 0.0011] |
| I1a | factor 2, start 5 | 0.152 | factor 2, start 2 | 0.157 | 0.0007 [-0.0010, 0.0025] |
| I1a | factor 3, start 1 | 0.046 | factor 3, start 1 | 0.068 | -0.0001 [-0.0006, 0.0004] |
| I1a | factor 3, start 2 | 0.085 | factor 2, start 1 | 0.078 | 0.0007 [-0.0005, 0.0026] |
| I1a | factor 3, start 5 | 0.200 | factor 2, start 2 | 0.157 | 0.0002 [-0.0009, 0.0013] |
| I1b | factor 2, start 1 | 0.017 | factor 3, start 1 | 0.068 | 0.0007 [-0.0001, 0.0015] |
| I1b | factor 2, start 2 | 0.027 | factor 3, start 1 | 0.068 | 0.0005 [-0.0005, 0.0018] |
| I1b | factor 2, start 5 | 0.056 | factor 3, start 1 | 0.068 | -0.0001 [-0.0006, 0.0003] |
| I1b | factor 3, start 1 | 0.017 | factor 3, start 1 | 0.068 | 0.0007 [-0.0001, 0.0015] |
| I1b | factor 3, start 2 | 0.027 | factor 3, start 1 | 0.068 | 0.0005 [-0.0005, 0.0018] |
| I1b | factor 3, start 5 | 0.056 | factor 3, start 1 | 0.068 | -0.0001 [-0.0006, 0.0003] |
| I2 | factor 2, start 1 | 0.086 | factor 2, start 1 | 0.078 | 0.0006 [0.0000, 0.0014] |
| I2 | factor 2, start 2 | 0.165 | factor 2, start 2 | 0.157 | 0.0006 [-0.0007, 0.0017] |
| I2 | factor 2, start 5 | 0.399 | factor 2, start 5 | 0.394 | -0.0000 [-0.0018, 0.0017] |
| I2 | factor 3, start 1 | 0.076 | factor 2, start 1 | 0.078 | 0.0001 [-0.0005, 0.0006] |
| I2 | factor 3, start 2 | 0.146 | factor 3, start 2 | 0.138 | -0.0001 [-0.0015, 0.0012] |
| I2 | factor 3, start 5 | 0.354 | factor 3, start 5 | 0.344 | 0.0005 [-0.0008, 0.0019] |
| I3 | factor 2, start 1 | 0.086 | factor 2, start 1 | 0.078 | 0.0000 [0.0000, 0.0000] |
| I3 | factor 2, start 2 | 0.165 | factor 2, start 2 | 0.157 | -0.0002 [-0.0007, 0.0000] |
| I3 | factor 2, start 5 | 0.404 | factor 2, start 5 | 0.394 | -0.0001 [-0.0002, 0.0000] |
| I3 | factor 3, start 1 | 0.076 | factor 2, start 1 | 0.078 | 0.0003 [-0.0003, 0.0011] |
| I3 | factor 3, start 2 | 0.146 | factor 3, start 2 | 0.138 | -0.0002 [-0.0007, 0.0000] |
| I3 | factor 3, start 5 | 0.352 | factor 3, start 5 | 0.344 | 0.0000 [0.0000, 0.0000] |

Compute saved at matched regret (the cheapest configuration of a variant with a mean regret at most U's; the match is redone in each of the 10,000 resamples):

| U | its compute | its regret | variant | cheapest match | its compute | saving (GPU-h) [95% CI] | resamples without a match |
|---|---|---|---|---|---|---|---|
| factor 2, start 1 | 0.078 | 0.0007 | I0 | factor 2, start 1 | 0.085 | -0.008 [-0.010, 0.009] | 0 |
| factor 2, start 1 | 0.078 | 0.0007 | I1a | none | n/a | n/a [-0.183, 0.073] | 3036 |
| factor 2, start 1 | 0.078 | 0.0007 | I1b | none | n/a | n/a [0.004, 0.115] | 5139 |
| factor 2, start 1 | 0.078 | 0.0007 | I2 | none | n/a | n/a [-0.002, 0.010] | 6023 |
| factor 2, start 1 | 0.078 | 0.0007 | I3 | factor 2, start 1 | 0.086 | -0.008 [-0.010, 0.009] | 0 |
| factor 2, start 2 | 0.157 | 0.0007 | I0 | factor 2, start 1 | 0.085 | 0.071 [-0.010, 0.168] | 0 |
| factor 2, start 2 | 0.157 | 0.0007 | I1a | none | n/a | n/a [-0.053, 0.251] | 3412 |
| factor 2, start 2 | 0.157 | 0.0007 | I1b | factor 2, start 5 | 0.056 | 0.100 [0.028, 0.284] | 4687 |
| factor 2, start 2 | 0.157 | 0.0007 | I2 | factor 3, start 1 | 0.076 | 0.081 [0.019, 0.177] | 4805 |
| factor 2, start 2 | 0.157 | 0.0007 | I3 | factor 2, start 1 | 0.086 | 0.071 [-0.010, 0.168] | 0 |
| factor 2, start 5 | 0.394 | 0.0013 | I0 | factor 3, start 1 | 0.076 | 0.319 [0.011, 0.683] | 0 |
| factor 2, start 5 | 0.394 | 0.0013 | I1a | factor 2, start 1 | 0.037 | 0.358 [0.065, 0.767] | 629 |
| factor 2, start 5 | 0.394 | 0.0013 | I1b | factor 2, start 2 | 0.027 | 0.367 [0.112, 0.815] | 2431 |
| factor 2, start 5 | 0.394 | 0.0013 | I2 | factor 3, start 1 | 0.076 | 0.318 [0.105, 0.690] | 2068 |
| factor 2, start 5 | 0.394 | 0.0013 | I3 | factor 3, start 1 | 0.076 | 0.318 [0.036, 0.682] | 0 |
| factor 3, start 1 | 0.068 | 0.0008 | I0 | factor 3, start 1 | 0.076 | -0.008 [-0.011, -0.005] | 0 |
| factor 3, start 1 | 0.068 | 0.0008 | I1a | factor 3, start 1 | 0.046 | 0.022 [-0.069, 0.052] | 699 |
| factor 3, start 1 | 0.068 | 0.0008 | I1b | factor 2, start 5 | 0.056 | 0.011 [0.001, 0.091] | 2772 |
| factor 3, start 1 | 0.068 | 0.0008 | I2 | factor 3, start 1 | 0.076 | -0.008 [-0.011, -0.004] | 4565 |
| factor 3, start 1 | 0.068 | 0.0008 | I3 | factor 2, start 1 | 0.086 | -0.018 [-0.031, -0.006] | 41 |
| factor 3, start 2 | 0.138 | 0.0015 | I0 | factor 3, start 1 | 0.076 | 0.062 [-0.009, 0.139] | 0 |
| factor 3, start 2 | 0.138 | 0.0015 | I1a | factor 2, start 1 | 0.037 | 0.101 [0.021, 0.223] | 1228 |
| factor 3, start 2 | 0.138 | 0.0015 | I1b | factor 2, start 2 | 0.027 | 0.111 [0.024, 0.257] | 424 |
| factor 3, start 2 | 0.138 | 0.0015 | I2 | factor 3, start 1 | 0.076 | 0.062 [0.014, 0.141] | 2805 |
| factor 3, start 2 | 0.138 | 0.0015 | I3 | factor 3, start 1 | 0.076 | 0.062 [-0.009, 0.139] | 0 |
| factor 3, start 5 | 0.344 | 0.0009 | I0 | factor 3, start 1 | 0.076 | 0.268 [-0.008, 0.570] | 0 |
| factor 3, start 5 | 0.344 | 0.0009 | I1a | factor 3, start 1 | 0.046 | 0.297 [0.048, 0.664] | 2125 |
| factor 3, start 5 | 0.344 | 0.0009 | I1b | factor 2, start 5 | 0.056 | 0.287 [0.096, 0.691] | 3508 |
| factor 3, start 5 | 0.344 | 0.0009 | I2 | factor 3, start 1 | 0.076 | 0.268 [0.088, 0.590] | 3601 |
| factor 3, start 5 | 0.344 | 0.0009 | I3 | factor 2, start 1 | 0.086 | 0.258 [-0.008, 0.568] | 0 |

The score alone has a mean regret of 0.0013 at 0.008 GPU-h. The cheapest U configuration that reaches it is factor 3, start 1 (0.0008) at 0.068 GPU-h. Interval of that compute [0.019, 0.144], no match in 137 resamples.

#### quicktune, shrunk H-score (top-1 points)

90 decisions, 30 tasks. Variants: U uninformed (random order); I0 tie-break only; I1a prune to ceil(n/2); I1b prune to ceil(n/4); I2 prior in the ranking; I3 protected pick.

| variant | schedule | compute (GPU-h) | regret [95% CI] | regret in 12.34 | on the frontier |
|---|---|---|---|---|---|
| U | factor 2, start 1 | 0.697 | 24.60 [17.25, 32.63] | 11.15 |  |
| U | factor 2, start 2 | 1.541 | 24.52 [16.63, 33.31] | 3.87 |  |
| U | factor 2, start 3 | 2.364 | 21.02 [14.39, 28.37] | 2.88 |  |
| U | factor 3, start 1 | 0.501 | 22.54 [15.94, 29.76] | 11.81 |  |
| U | factor 3, start 2 | 1.131 | 19.88 [13.27, 27.18] | 5.58 | yes |
| U | factor 3, start 3 | 1.681 | 20.08 [13.29, 27.52] | 3.62 |  |
| I0 | factor 2, start 1 | 0.737 | 24.54 [17.11, 32.58] | 9.30 |  |
| I0 | factor 2, start 2 | 1.580 | 24.52 [16.63, 33.31] | 2.51 |  |
| I0 | factor 2, start 3 | 2.426 | 20.70 [13.98, 28.07] | 2.67 |  |
| I0 | factor 3, start 1 | 0.543 | 22.38 [15.71, 29.60] | 11.65 |  |
| I0 | factor 3, start 2 | 1.170 | 19.64 [12.91, 27.03] | 4.28 | yes |
| I0 | factor 3, start 3 | 1.719 | 20.08 [13.29, 27.52] | 3.43 |  |
| I1a | factor 2, start 1 | 0.427 | 27.87 [18.15, 38.25] | 13.17 |  |
| I1a | factor 2, start 2 | 0.846 | 29.16 [19.24, 39.74] | 7.51 |  |
| I1a | factor 2, start 3 | 1.265 | 24.01 [15.31, 33.63] | 5.13 |  |
| I1a | factor 3, start 1 | 0.415 | 22.09 [13.82, 31.39] | 14.93 | yes |
| I1a | factor 3, start 2 | 0.845 | 27.51 [17.75, 37.92] | 5.77 |  |
| I1a | factor 3, start 3 | 1.250 | 22.81 [14.61, 31.81] | 5.12 |  |
| I1b | factor 2, start 1 | 0.208 | 27.65 [17.66, 37.90] | 30.30 | yes |
| I1b | factor 2, start 2 | 0.386 | 31.43 [20.45, 42.81] | 10.45 |  |
| I1b | factor 2, start 3 | 0.561 | 25.07 [14.98, 36.09] | 7.83 |  |
| I1b | factor 3, start 1 | 0.167 | 28.94 [18.87, 39.36] | 32.94 | yes |
| I1b | factor 3, start 2 | 0.304 | 27.34 [17.08, 38.03] | 19.26 | yes |
| I1b | factor 3, start 3 | 0.435 | 27.03 [16.77, 37.84] | 8.50 |  |
| I2 | factor 2, start 1 | 0.939 | 42.36 [32.74, 51.75] | 42.73 |  |
| I2 | factor 2, start 2 | 1.852 | 41.90 [32.74, 51.02] | 39.83 |  |
| I2 | factor 2, start 3 | 2.862 | 42.89 [33.23, 52.59] | 40.08 |  |
| I2 | factor 3, start 1 | 0.653 | 35.59 [25.90, 45.44] | 28.36 |  |
| I2 | factor 3, start 2 | 1.313 | 39.91 [29.31, 50.33] | 29.48 |  |
| I2 | factor 3, start 3 | 1.998 | 35.71 [24.77, 46.51] | 24.48 |  |
| I3 | factor 2, start 1 | 0.761 | 24.41 [16.97, 32.41] | 9.30 |  |
| I3 | factor 2, start 2 | 1.619 | 24.52 [16.63, 33.31] | 2.23 |  |
| I3 | factor 2, start 3 | 2.462 | 20.70 [13.98, 28.07] | 2.67 |  |
| I3 | factor 3, start 1 | 0.575 | 22.38 [15.71, 29.60] | 11.65 |  |
| I3 | factor 3, start 2 | 1.225 | 19.64 [12.91, 27.03] | 3.56 |  |
| I3 | factor 3, start 3 | 1.824 | 20.08 [13.29, 27.52] | 2.82 |  |

Regret at matched compute (informed minus the U configuration at the nearest compute):

| variant | schedule | compute | nearest U | its compute | difference [95% CI] |
|---|---|---|---|---|---|
| I0 | factor 2, start 1 | 0.737 | factor 2, start 1 | 0.697 | -0.06 [-0.46, 0.32] |
| I0 | factor 2, start 2 | 1.580 | factor 2, start 2 | 1.541 | 0.00 [0.00, 0.00] |
| I0 | factor 2, start 3 | 2.426 | factor 2, start 3 | 2.364 | -0.32 [-0.94, 0.00] |
| I0 | factor 3, start 1 | 0.543 | factor 3, start 1 | 0.501 | -0.16 [-0.48, 0.00] |
| I0 | factor 3, start 2 | 1.170 | factor 3, start 2 | 1.131 | -0.24 [-0.71, 0.00] |
| I0 | factor 3, start 3 | 1.719 | factor 3, start 3 | 1.681 | 0.00 [0.00, 0.00] |
| I1a | factor 2, start 1 | 0.427 | factor 3, start 1 | 0.501 | 5.33 [-3.97, 15.82] |
| I1a | factor 2, start 2 | 0.846 | factor 2, start 1 | 0.697 | 4.56 [-4.78, 15.02] |
| I1a | factor 2, start 3 | 1.265 | factor 3, start 2 | 1.131 | 4.13 [-1.26, 11.62] |
| I1a | factor 3, start 1 | 0.415 | factor 3, start 1 | 0.501 | -0.44 [-8.21, 8.38] |
| I1a | factor 3, start 2 | 0.845 | factor 2, start 1 | 0.697 | 2.92 [-7.49, 14.11] |
| I1a | factor 3, start 3 | 1.250 | factor 3, start 2 | 1.131 | 2.93 [-2.12, 9.62] |
| I1b | factor 2, start 1 | 0.208 | factor 3, start 1 | 0.501 | 5.11 [-3.76, 14.70] |
| I1b | factor 2, start 2 | 0.386 | factor 3, start 1 | 0.501 | 8.89 [-1.19, 19.51] |
| I1b | factor 2, start 3 | 0.561 | factor 3, start 1 | 0.501 | 2.53 [-7.65, 13.23] |
| I1b | factor 3, start 1 | 0.167 | factor 3, start 1 | 0.501 | 6.40 [-1.86, 15.55] |
| I1b | factor 3, start 2 | 0.304 | factor 3, start 1 | 0.501 | 4.80 [-4.46, 14.80] |
| I1b | factor 3, start 3 | 0.435 | factor 3, start 1 | 0.501 | 4.50 [-4.82, 14.62] |
| I2 | factor 2, start 1 | 0.939 | factor 3, start 2 | 1.131 | 22.48 [12.74, 32.84] |
| I2 | factor 2, start 2 | 1.852 | factor 3, start 3 | 1.681 | 21.82 [12.66, 31.63] |
| I2 | factor 2, start 3 | 2.862 | factor 2, start 3 | 2.364 | 21.86 [11.95, 32.41] |
| I2 | factor 3, start 1 | 0.653 | factor 2, start 1 | 0.697 | 10.99 [0.59, 21.91] |
| I2 | factor 3, start 2 | 1.313 | factor 3, start 2 | 1.131 | 20.04 [10.49, 30.19] |
| I2 | factor 3, start 3 | 1.998 | factor 3, start 3 | 1.681 | 15.64 [5.38, 26.47] |
| I3 | factor 2, start 1 | 0.761 | factor 2, start 1 | 0.697 | -0.19 [-0.61, 0.23] |
| I3 | factor 2, start 2 | 1.619 | factor 3, start 3 | 1.681 | 4.45 [-0.31, 11.03] |
| I3 | factor 2, start 3 | 2.462 | factor 2, start 3 | 2.364 | -0.32 [-0.94, 0.00] |
| I3 | factor 3, start 1 | 0.575 | factor 3, start 1 | 0.501 | -0.16 [-0.48, 0.00] |
| I3 | factor 3, start 2 | 1.225 | factor 3, start 2 | 1.131 | -0.24 [-0.71, 0.00] |
| I3 | factor 3, start 3 | 1.824 | factor 3, start 3 | 1.681 | 0.00 [0.00, 0.00] |

Compute saved at matched regret (the cheapest configuration of a variant with a mean regret at most U's; the match is redone in each of the 10,000 resamples):

| U | its compute | its regret | variant | cheapest match | its compute | saving (GPU-h) [95% CI] | resamples without a match |
|---|---|---|---|---|---|---|---|
| factor 2, start 1 | 0.697 | 24.60 | I0 | factor 3, start 1 | 0.543 | 0.154 [-0.476, 0.196] | 3 |
| factor 2, start 1 | 0.697 | 24.60 | I1a | factor 3, start 1 | 0.415 | 0.282 [-0.613, 0.332] | 1639 |
| factor 2, start 1 | 0.697 | 24.60 | I1b | none | n/a | n/a [0.103, 0.591] | 5054 |
| factor 2, start 1 | 0.697 | 24.60 | I2 | none | n/a | n/a [-1.389, 0.091] | 9705 |
| factor 2, start 1 | 0.697 | 24.60 | I3 | factor 3, start 1 | 0.575 | 0.122 [-0.506, 0.165] | 2 |
| factor 2, start 2 | 1.541 | 24.52 | I0 | factor 3, start 1 | 0.543 | 0.998 [0.306, 1.104] | 0 |
| factor 2, start 2 | 1.541 | 24.52 | I1a | factor 3, start 1 | 0.415 | 1.126 [0.223, 1.250] | 1943 |
| factor 2, start 2 | 1.541 | 24.52 | I1b | none | n/a | n/a [0.907, 1.503] | 5193 |
| factor 2, start 2 | 1.541 | 24.52 | I2 | none | n/a | n/a [-0.526, 1.006] | 9589 |
| factor 2, start 2 | 1.541 | 24.52 | I3 | factor 3, start 1 | 0.575 | 0.966 [0.249, 1.072] | 0 |
| factor 2, start 3 | 2.364 | 21.02 | I0 | factor 3, start 2 | 1.170 | 1.194 [0.597, 1.938] | 0 |
| factor 2, start 3 | 2.364 | 21.02 | I1a | none | n/a | n/a [1.043, 2.107] | 4426 |
| factor 2, start 3 | 2.364 | 21.02 | I1b | none | n/a | n/a [1.667, 2.315] | 7601 |
| factor 2, start 3 | 2.364 | 21.02 | I2 | none | n/a | n/a [0.300, 1.754] | 9983 |
| factor 2, start 3 | 2.364 | 21.02 | I3 | factor 3, start 2 | 1.225 | 1.139 [0.485, 1.907] | 0 |
| factor 3, start 1 | 0.501 | 22.54 | I0 | factor 3, start 1 | 0.543 | -0.042 [-0.047, -0.037] | 0 |
| factor 3, start 1 | 0.501 | 22.54 | I1a | factor 3, start 1 | 0.415 | 0.087 [-0.821, 0.110] | 3046 |
| factor 3, start 1 | 0.501 | 22.54 | I1b | none | n/a | n/a [-0.090, 0.364] | 6618 |
| factor 3, start 1 | 0.501 | 22.54 | I2 | none | n/a | n/a [-1.586, -0.134] | 9872 |
| factor 3, start 1 | 0.501 | 22.54 | I3 | factor 3, start 1 | 0.575 | -0.074 [-0.086, -0.063] | 0 |
| factor 3, start 2 | 1.131 | 19.88 | I0 | factor 3, start 2 | 1.170 | -0.038 [-0.044, 0.630] | 0 |
| factor 3, start 2 | 1.131 | 19.88 | I1a | none | n/a | n/a [-0.182, 0.786] | 6002 |
| factor 3, start 2 | 1.131 | 19.88 | I1b | none | n/a | n/a [0.497, 1.022] | 8223 |
| factor 3, start 2 | 1.131 | 19.88 | I2 | none | n/a | n/a n/a | 10000 |
| factor 3, start 2 | 1.131 | 19.88 | I3 | factor 3, start 2 | 1.225 | -0.093 [-0.110, 0.598] | 0 |
| factor 3, start 3 | 1.681 | 20.08 | I0 | factor 3, start 2 | 1.170 | 0.511 [-0.042, 1.193] | 0 |
| factor 3, start 3 | 1.681 | 20.08 | I1a | none | n/a | n/a [0.383, 1.369] | 5797 |
| factor 3, start 3 | 1.681 | 20.08 | I1b | none | n/a | n/a [1.020, 1.590] | 8099 |
| factor 3, start 3 | 1.681 | 20.08 | I2 | none | n/a | n/a [-0.326, 1.025] | 9991 |
| factor 3, start 3 | 1.681 | 20.08 | I3 | factor 3, start 2 | 1.225 | 0.456 [-0.172, 1.159] | 0 |

The score alone has a mean regret of 41.01 at 0.037 GPU-h. The cheapest U configuration that reaches it is factor 3, start 1 (22.54) at 0.501 GPU-h. Interval of that compute [0.454, 0.548], no match in 0 resamples.

#### quicktune, plain H-score (top-1 points)

90 decisions, 30 tasks. Variants: U uninformed (random order); I0 tie-break only; I1a prune to ceil(n/2); I1b prune to ceil(n/4); I2 prior in the ranking; I3 protected pick.

| variant | schedule | compute (GPU-h) | regret [95% CI] | regret in 12.34 | on the frontier |
|---|---|---|---|---|---|
| U | factor 2, start 1 | 0.697 | 24.60 [17.25, 32.63] |  |  |
| U | factor 2, start 2 | 1.541 | 24.52 [16.63, 33.31] |  |  |
| U | factor 2, start 3 | 2.364 | 21.02 [14.39, 28.37] |  |  |
| U | factor 3, start 1 | 0.501 | 22.54 [15.94, 29.76] |  |  |
| U | factor 3, start 2 | 1.131 | 19.88 [13.27, 27.18] |  |  |
| U | factor 3, start 3 | 1.681 | 20.08 [13.29, 27.52] |  |  |
| I0 | factor 2, start 1 | 0.734 | 24.38 [17.02, 32.42] |  |  |
| I0 | factor 2, start 2 | 1.580 | 24.52 [16.63, 33.31] |  |  |
| I0 | factor 2, start 3 | 2.422 | 20.70 [13.98, 28.07] |  |  |
| I0 | factor 3, start 1 | 0.541 | 22.54 [15.94, 29.76] |  |  |
| I0 | factor 3, start 2 | 1.171 | 19.96 [13.38, 27.26] |  |  |
| I0 | factor 3, start 3 | 1.723 | 20.08 [13.29, 27.52] |  |  |
| I1a | factor 2, start 1 | 0.451 | 27.18 [18.87, 36.33] |  |  |
| I1a | factor 2, start 2 | 0.896 | 25.37 [16.94, 34.73] |  |  |
| I1a | factor 2, start 3 | 1.385 | 20.32 [13.46, 27.71] |  |  |
| I1a | factor 3, start 1 | 0.435 | 19.40 [12.95, 26.33] |  | yes |
| I1a | factor 3, start 2 | 0.894 | 21.30 [13.61, 30.14] |  |  |
| I1a | factor 3, start 3 | 1.331 | 21.45 [14.35, 29.30] |  |  |
| I1b | factor 2, start 1 | 0.234 | 28.48 [20.03, 37.71] |  |  |
| I1b | factor 2, start 2 | 0.435 | 26.39 [18.64, 34.75] |  | yes |
| I1b | factor 2, start 3 | 0.640 | 23.77 [16.12, 31.97] |  |  |
| I1b | factor 3, start 1 | 0.188 | 28.20 [19.96, 37.32] |  | yes |
| I1b | factor 3, start 2 | 0.341 | 27.16 [19.43, 35.57] |  | yes |
| I1b | factor 3, start 3 | 0.488 | 24.60 [17.44, 32.40] |  |  |
| I2 | factor 2, start 1 | 1.016 | 26.50 [19.39, 34.11] |  |  |
| I2 | factor 2, start 2 | 2.032 | 28.13 [21.21, 35.65] |  |  |
| I2 | factor 2, start 3 | 3.053 | 28.93 [21.88, 36.45] |  |  |
| I2 | factor 3, start 1 | 0.692 | 26.73 [19.53, 34.37] |  |  |
| I2 | factor 3, start 2 | 1.367 | 27.89 [19.93, 36.47] |  |  |
| I2 | factor 3, start 3 | 2.077 | 27.07 [19.37, 35.59] |  |  |
| I3 | factor 2, start 1 | 0.771 | 24.04 [16.56, 32.11] |  |  |
| I3 | factor 2, start 2 | 1.606 | 24.52 [16.63, 33.31] |  |  |
| I3 | factor 2, start 3 | 2.439 | 20.41 [13.69, 27.83] |  |  |
| I3 | factor 3, start 1 | 0.593 | 22.76 [16.15, 29.86] |  |  |
| I3 | factor 3, start 2 | 1.224 | 19.79 [13.17, 27.16] |  |  |
| I3 | factor 3, start 3 | 1.795 | 20.43 [13.69, 27.86] |  |  |

Regret at matched compute (informed minus the U configuration at the nearest compute):

| variant | schedule | compute | nearest U | its compute | difference [95% CI] |
|---|---|---|---|---|---|
| I0 | factor 2, start 1 | 0.734 | factor 2, start 1 | 0.697 | -0.22 [-0.56, 0.05] |
| I0 | factor 2, start 2 | 1.580 | factor 2, start 2 | 1.541 | 0.00 [0.00, 0.00] |
| I0 | factor 2, start 3 | 2.422 | factor 2, start 3 | 2.364 | -0.32 [-0.94, 0.00] |
| I0 | factor 3, start 1 | 0.541 | factor 3, start 1 | 0.501 | -0.00 [-0.00, 0.00] |
| I0 | factor 3, start 2 | 1.171 | factor 3, start 2 | 1.131 | 0.08 [0.00, 0.25] |
| I0 | factor 3, start 3 | 1.723 | factor 3, start 3 | 1.681 | 0.00 [0.00, 0.00] |
| I1a | factor 2, start 1 | 0.451 | factor 3, start 1 | 0.501 | 4.64 [-3.31, 13.43] |
| I1a | factor 2, start 2 | 0.896 | factor 2, start 1 | 0.697 | 0.77 [-6.46, 8.81] |
| I1a | factor 2, start 3 | 1.385 | factor 2, start 2 | 1.541 | -4.20 [-11.05, 0.95] |
| I1a | factor 3, start 1 | 0.435 | factor 3, start 1 | 0.501 | -3.14 [-9.40, 2.96] |
| I1a | factor 3, start 2 | 0.894 | factor 2, start 1 | 0.697 | -3.30 [-10.80, 4.64] |
| I1a | factor 3, start 3 | 1.331 | factor 3, start 2 | 1.131 | 1.58 [-1.83, 5.67] |
| I1b | factor 2, start 1 | 0.234 | factor 3, start 1 | 0.501 | 5.94 [-2.47, 15.01] |
| I1b | factor 2, start 2 | 0.435 | factor 3, start 1 | 0.501 | 3.85 [-3.57, 11.29] |
| I1b | factor 2, start 3 | 0.640 | factor 2, start 1 | 0.697 | -0.83 [-10.31, 8.31] |
| I1b | factor 3, start 1 | 0.188 | factor 3, start 1 | 0.501 | 5.66 [-2.36, 14.60] |
| I1b | factor 3, start 2 | 0.341 | factor 3, start 1 | 0.501 | 4.63 [-3.10, 12.96] |
| I1b | factor 3, start 3 | 0.488 | factor 3, start 1 | 0.501 | 2.06 [-4.95, 9.04] |
| I2 | factor 2, start 1 | 1.016 | factor 3, start 2 | 1.131 | 6.62 [-0.84, 14.22] |
| I2 | factor 2, start 2 | 2.032 | factor 2, start 3 | 2.364 | 7.11 [-0.31, 14.65] |
| I2 | factor 2, start 3 | 3.053 | factor 2, start 3 | 2.364 | 7.91 [0.15, 15.66] |
| I2 | factor 3, start 1 | 0.692 | factor 2, start 1 | 0.697 | 2.13 [-6.56, 10.58] |
| I2 | factor 3, start 2 | 1.367 | factor 2, start 2 | 1.541 | 3.37 [-6.31, 12.93] |
| I2 | factor 3, start 3 | 2.077 | factor 2, start 3 | 2.364 | 6.05 [-1.90, 13.72] |
| I3 | factor 2, start 1 | 0.771 | factor 2, start 1 | 0.697 | -0.56 [-1.40, 0.00] |
| I3 | factor 2, start 2 | 1.606 | factor 2, start 2 | 1.541 | 0.00 [0.00, 0.00] |
| I3 | factor 2, start 3 | 2.439 | factor 2, start 3 | 2.364 | -0.61 [-1.49, 0.00] |
| I3 | factor 3, start 1 | 0.593 | factor 3, start 1 | 0.501 | 0.22 [-2.00, 3.43] |
| I3 | factor 3, start 2 | 1.224 | factor 3, start 2 | 1.131 | -0.09 [-0.52, 0.25] |
| I3 | factor 3, start 3 | 1.795 | factor 3, start 3 | 1.681 | 0.36 [0.00, 1.04] |

Compute saved at matched regret (the cheapest configuration of a variant with a mean regret at most U's; the match is redone in each of the 10,000 resamples):

| U | its compute | its regret | variant | cheapest match | its compute | saving (GPU-h) [95% CI] | resamples without a match |
|---|---|---|---|---|---|---|---|
| factor 2, start 1 | 0.697 | 24.60 | I0 | factor 3, start 1 | 0.541 | 0.156 [-0.048, 0.197] | 0 |
| factor 2, start 1 | 0.697 | 24.60 | I1a | factor 3, start 1 | 0.435 | 0.261 [-0.642, 0.315] | 27 |
| factor 2, start 1 | 0.697 | 24.60 | I1b | factor 2, start 3 | 0.640 | 0.057 [0.033, 0.561] | 4084 |
| factor 2, start 1 | 0.697 | 24.60 | I2 | none | n/a | n/a [-1.427, 0.063] | 5700 |
| factor 2, start 1 | 0.697 | 24.60 | I3 | factor 3, start 1 | 0.593 | 0.104 [-0.087, 0.148] | 0 |
| factor 2, start 2 | 1.541 | 24.52 | I0 | factor 3, start 1 | 0.541 | 1.000 [0.285, 1.104] | 0 |
| factor 2, start 2 | 1.541 | 24.52 | I1a | factor 3, start 1 | 0.435 | 1.105 [0.241, 1.226] | 41 |
| factor 2, start 2 | 1.541 | 24.52 | I1b | factor 2, start 3 | 0.640 | 0.901 [0.844, 1.456] | 4042 |
| factor 2, start 2 | 1.541 | 24.52 | I2 | none | n/a | n/a [-0.591, 0.957] | 5725 |
| factor 2, start 2 | 1.541 | 24.52 | I3 | factor 3, start 1 | 0.593 | 0.948 [0.243, 1.051] | 0 |
| factor 2, start 3 | 2.364 | 21.02 | I0 | factor 3, start 2 | 1.171 | 1.192 [0.569, 1.937] | 0 |
| factor 2, start 3 | 2.364 | 21.02 | I1a | factor 3, start 1 | 0.435 | 1.928 [0.925, 2.088] | 655 |
| factor 2, start 3 | 2.364 | 21.02 | I1b | none | n/a | n/a [1.613, 2.262] | 7496 |
| factor 2, start 3 | 2.364 | 21.02 | I2 | none | n/a | n/a [0.244, 1.782] | 8787 |
| factor 2, start 3 | 2.364 | 21.02 | I3 | factor 3, start 2 | 1.224 | 1.139 [-0.077, 1.871] | 0 |
| factor 3, start 1 | 0.501 | 22.54 | I0 | factor 3, start 1 | 0.541 | -0.040 [-0.045, -0.036] | 0 |
| factor 3, start 1 | 0.501 | 22.54 | I1a | factor 3, start 1 | 0.435 | 0.066 [-0.861, 0.091] | 345 |
| factor 3, start 1 | 0.501 | 22.54 | I1b | none | n/a | n/a [-0.162, 0.335] | 5985 |
| factor 3, start 1 | 0.501 | 22.54 | I2 | none | n/a | n/a [-1.637, -0.171] | 7659 |
| factor 3, start 1 | 0.501 | 22.54 | I3 | factor 3, start 2 | 1.224 | -0.723 [-1.279, -0.073] | 1455 |
| factor 3, start 2 | 1.131 | 19.88 | I0 | none | n/a | n/a [-0.657, 0.638] | 2817 |
| factor 3, start 2 | 1.131 | 19.88 | I1a | factor 3, start 1 | 0.435 | 0.696 [-0.286, 0.768] | 2059 |
| factor 3, start 2 | 1.131 | 19.88 | I1b | none | n/a | n/a [0.426, 0.980] | 8454 |
| factor 3, start 2 | 1.131 | 19.88 | I2 | none | n/a | n/a [-0.965, 0.499] | 9294 |
| factor 3, start 2 | 1.131 | 19.88 | I3 | factor 3, start 2 | 1.224 | -0.093 [-0.722, 0.569] | 1644 |
| factor 3, start 3 | 1.681 | 20.08 | I0 | factor 3, start 2 | 1.171 | 0.510 [-0.046, 1.192] | 0 |
| factor 3, start 3 | 1.681 | 20.08 | I1a | factor 3, start 1 | 0.435 | 1.246 [0.264, 1.346] | 1938 |
| factor 3, start 3 | 1.681 | 20.08 | I1b | none | n/a | n/a [0.941, 1.540] | 8184 |
| factor 3, start 3 | 1.681 | 20.08 | I2 | none | n/a | n/a [-0.426, 1.060] | 9212 |
| factor 3, start 3 | 1.681 | 20.08 | I3 | factor 3, start 2 | 1.224 | 0.457 [-0.793, 1.132] | 2130 |

The score alone has a mean regret of 28.10 at 0.037 GPU-h. The cheapest U configuration that reaches it is factor 3, start 1 (22.54) at 0.501 GPU-h. Interval of that compute [0.456, 1.160], no match in 69 resamples.

#### quicktune, regularized H-score (top-1 points)

90 decisions, 30 tasks. Variants: U uninformed (random order); I0 tie-break only; I1a prune to ceil(n/2); I1b prune to ceil(n/4); I2 prior in the ranking; I3 protected pick.

| variant | schedule | compute (GPU-h) | regret [95% CI] | regret in 12.34 | on the frontier |
|---|---|---|---|---|---|
| U | factor 2, start 1 | 0.697 | 24.60 [17.25, 32.63] |  |  |
| U | factor 2, start 2 | 1.541 | 24.52 [16.63, 33.31] |  |  |
| U | factor 2, start 3 | 2.364 | 21.02 [14.39, 28.37] |  |  |
| U | factor 3, start 1 | 0.501 | 22.54 [15.94, 29.76] |  |  |
| U | factor 3, start 2 | 1.131 | 19.88 [13.27, 27.18] |  | yes |
| U | factor 3, start 3 | 1.681 | 20.08 [13.29, 27.52] |  |  |
| I0 | factor 2, start 1 | 0.737 | 24.54 [17.11, 32.58] |  |  |
| I0 | factor 2, start 2 | 1.580 | 24.52 [16.63, 33.31] |  |  |
| I0 | factor 2, start 3 | 2.426 | 20.70 [13.98, 28.07] |  |  |
| I0 | factor 3, start 1 | 0.543 | 22.38 [15.71, 29.60] |  |  |
| I0 | factor 3, start 2 | 1.173 | 19.64 [12.91, 27.03] |  | yes |
| I0 | factor 3, start 3 | 1.720 | 20.08 [13.29, 27.52] |  |  |
| I1a | factor 2, start 1 | 0.432 | 25.42 [16.32, 35.38] |  |  |
| I1a | factor 2, start 2 | 0.858 | 26.60 [17.22, 36.75] |  |  |
| I1a | factor 2, start 3 | 1.293 | 21.45 [13.56, 30.07] |  |  |
| I1a | factor 3, start 1 | 0.420 | 19.96 [12.44, 28.46] |  | yes |
| I1a | factor 3, start 2 | 0.867 | 24.95 [15.86, 34.81] |  |  |
| I1a | factor 3, start 3 | 1.265 | 23.28 [15.07, 32.44] |  |  |
| I1b | factor 2, start 1 | 0.209 | 29.90 [19.60, 40.27] |  |  |
| I1b | factor 2, start 2 | 0.397 | 30.29 [19.60, 41.28] |  |  |
| I1b | factor 2, start 3 | 0.579 | 24.51 [14.63, 35.29] |  |  |
| I1b | factor 3, start 1 | 0.171 | 29.15 [18.81, 39.67] |  | yes |
| I1b | factor 3, start 2 | 0.310 | 31.31 [20.90, 42.09] |  |  |
| I1b | factor 3, start 3 | 0.445 | 27.27 [17.46, 37.74] |  |  |
| I2 | factor 2, start 1 | 0.950 | 38.63 [29.31, 48.26] |  |  |
| I2 | factor 2, start 2 | 1.910 | 37.24 [27.90, 46.84] |  |  |
| I2 | factor 2, start 3 | 2.873 | 44.05 [34.39, 54.12] |  |  |
| I2 | factor 3, start 1 | 0.663 | 38.94 [29.52, 48.50] |  |  |
| I2 | factor 3, start 2 | 1.311 | 39.97 [30.00, 49.87] |  |  |
| I2 | factor 3, start 3 | 1.982 | 37.53 [27.06, 47.73] |  |  |
| I3 | factor 2, start 1 | 0.761 | 24.41 [16.97, 32.41] |  |  |
| I3 | factor 2, start 2 | 1.616 | 24.52 [16.63, 33.31] |  |  |
| I3 | factor 2, start 3 | 2.469 | 20.70 [13.98, 28.07] |  |  |
| I3 | factor 3, start 1 | 0.579 | 22.09 [15.47, 29.37] |  |  |
| I3 | factor 3, start 2 | 1.247 | 19.64 [12.91, 27.03] |  |  |
| I3 | factor 3, start 3 | 1.868 | 20.03 [13.24, 27.48] |  |  |

Regret at matched compute (informed minus the U configuration at the nearest compute):

| variant | schedule | compute | nearest U | its compute | difference [95% CI] |
|---|---|---|---|---|---|
| I0 | factor 2, start 1 | 0.737 | factor 2, start 1 | 0.697 | -0.06 [-0.46, 0.32] |
| I0 | factor 2, start 2 | 1.580 | factor 2, start 2 | 1.541 | 0.00 [0.00, 0.00] |
| I0 | factor 2, start 3 | 2.426 | factor 2, start 3 | 2.364 | -0.32 [-0.94, 0.00] |
| I0 | factor 3, start 1 | 0.543 | factor 3, start 1 | 0.501 | -0.16 [-0.48, 0.00] |
| I0 | factor 3, start 2 | 1.173 | factor 3, start 2 | 1.131 | -0.24 [-0.71, 0.00] |
| I0 | factor 3, start 3 | 1.720 | factor 3, start 3 | 1.681 | 0.00 [0.00, 0.00] |
| I1a | factor 2, start 1 | 0.432 | factor 3, start 1 | 0.501 | 2.88 [-5.54, 12.16] |
| I1a | factor 2, start 2 | 0.858 | factor 2, start 1 | 0.697 | 2.00 [-6.12, 11.03] |
| I1a | factor 2, start 3 | 1.293 | factor 3, start 2 | 1.131 | 1.57 [-1.79, 6.65] |
| I1a | factor 3, start 1 | 0.420 | factor 3, start 1 | 0.501 | -2.58 [-9.19, 4.42] |
| I1a | factor 3, start 2 | 0.867 | factor 2, start 1 | 0.697 | 0.35 [-9.00, 9.97] |
| I1a | factor 3, start 3 | 1.265 | factor 3, start 2 | 1.131 | 3.40 [-1.74, 10.05] |
| I1b | factor 2, start 1 | 0.209 | factor 3, start 1 | 0.501 | 7.36 [-1.59, 16.70] |
| I1b | factor 2, start 2 | 0.397 | factor 3, start 1 | 0.501 | 7.76 [-2.10, 18.14] |
| I1b | factor 2, start 3 | 0.579 | factor 3, start 1 | 0.501 | 1.97 [-8.00, 12.47] |
| I1b | factor 3, start 1 | 0.171 | factor 3, start 1 | 0.501 | 6.61 [-2.31, 16.22] |
| I1b | factor 3, start 2 | 0.310 | factor 3, start 1 | 0.501 | 8.77 [-1.05, 19.08] |
| I1b | factor 3, start 3 | 0.445 | factor 3, start 1 | 0.501 | 4.74 [-3.95, 14.03] |
| I2 | factor 2, start 1 | 0.950 | factor 3, start 2 | 1.131 | 18.76 [10.26, 27.79] |
| I2 | factor 2, start 2 | 1.910 | factor 3, start 3 | 1.681 | 17.17 [8.62, 26.33] |
| I2 | factor 2, start 3 | 2.873 | factor 2, start 3 | 2.364 | 23.03 [12.65, 34.06] |
| I2 | factor 3, start 1 | 0.663 | factor 2, start 1 | 0.697 | 14.34 [3.94, 24.78] |
| I2 | factor 3, start 2 | 1.311 | factor 3, start 2 | 1.131 | 20.09 [11.06, 29.56] |
| I2 | factor 3, start 3 | 1.982 | factor 3, start 3 | 1.681 | 17.46 [8.72, 26.79] |
| I3 | factor 2, start 1 | 0.761 | factor 2, start 1 | 0.697 | -0.19 [-0.61, 0.23] |
| I3 | factor 2, start 2 | 1.616 | factor 3, start 3 | 1.681 | 4.45 [-0.31, 11.03] |
| I3 | factor 2, start 3 | 2.469 | factor 2, start 3 | 2.364 | -0.32 [-0.94, 0.00] |
| I3 | factor 3, start 1 | 0.579 | factor 3, start 1 | 0.501 | -0.44 [-1.17, 0.00] |
| I3 | factor 3, start 2 | 1.247 | factor 3, start 2 | 1.131 | -0.24 [-0.71, 0.00] |
| I3 | factor 3, start 3 | 1.868 | factor 3, start 3 | 1.681 | -0.04 [-0.13, 0.00] |

Compute saved at matched regret (the cheapest configuration of a variant with a mean regret at most U's; the match is redone in each of the 10,000 resamples):

| U | its compute | its regret | variant | cheapest match | its compute | saving (GPU-h) [95% CI] | resamples without a match |
|---|---|---|---|---|---|---|---|
| factor 2, start 1 | 0.697 | 24.60 | I0 | factor 3, start 1 | 0.543 | 0.154 [-0.481, 0.196] | 3 |
| factor 2, start 1 | 0.697 | 24.60 | I1a | factor 3, start 1 | 0.420 | 0.277 [-0.128, 0.328] | 820 |
| factor 2, start 1 | 0.697 | 24.60 | I1b | factor 2, start 3 | 0.579 | 0.118 [0.078, 0.577] | 4571 |
| factor 2, start 1 | 0.697 | 24.60 | I2 | none | n/a | n/a [-1.319, 0.063] | 9917 |
| factor 2, start 1 | 0.697 | 24.60 | I3 | factor 3, start 1 | 0.579 | 0.118 [-0.500, 0.164] | 2 |
| factor 2, start 2 | 1.541 | 24.52 | I0 | factor 3, start 1 | 0.543 | 0.998 [0.303, 1.104] | 0 |
| factor 2, start 2 | 1.541 | 24.52 | I1a | factor 3, start 1 | 0.420 | 1.121 [0.600, 1.244] | 1042 |
| factor 2, start 2 | 1.541 | 24.52 | I1b | factor 2, start 3 | 0.579 | 0.962 [0.880, 1.480] | 4722 |
| factor 2, start 2 | 1.541 | 24.52 | I2 | none | n/a | n/a [-0.553, 0.933] | 9934 |
| factor 2, start 2 | 1.541 | 24.52 | I3 | factor 3, start 1 | 0.579 | 0.962 [0.228, 1.069] | 0 |
| factor 2, start 3 | 2.364 | 21.02 | I0 | factor 3, start 2 | 1.173 | 1.190 [0.595, 1.938] | 0 |
| factor 2, start 3 | 2.364 | 21.02 | I1a | factor 3, start 1 | 0.420 | 1.943 [1.055, 2.115] | 2779 |
| factor 2, start 3 | 2.364 | 21.02 | I1b | none | n/a | n/a [1.656, 2.302] | 7148 |
| factor 2, start 3 | 2.364 | 21.02 | I2 | none | n/a | n/a n/a | 10000 |
| factor 2, start 3 | 2.364 | 21.02 | I3 | factor 3, start 2 | 1.247 | 1.117 [0.454, 1.907] | 0 |
| factor 3, start 1 | 0.501 | 22.54 | I0 | factor 3, start 1 | 0.543 | -0.042 [-0.047, -0.037] | 0 |
| factor 3, start 1 | 0.501 | 22.54 | I1a | factor 3, start 1 | 0.420 | 0.081 [-0.763, 0.105] | 1751 |
| factor 3, start 1 | 0.501 | 22.54 | I1b | none | n/a | n/a [-0.111, 0.363] | 6174 |
| factor 3, start 1 | 0.501 | 22.54 | I2 | none | n/a | n/a [-1.516, -0.152] | 9972 |
| factor 3, start 1 | 0.501 | 22.54 | I3 | factor 3, start 1 | 0.579 | -0.078 [-0.091, -0.065] | 0 |
| factor 3, start 2 | 1.131 | 19.88 | I0 | factor 3, start 2 | 1.173 | -0.042 [-0.048, 0.630] | 0 |
| factor 3, start 2 | 1.131 | 19.88 | I1a | none | n/a | n/a [-0.192, 0.785] | 4203 |
| factor 3, start 2 | 1.131 | 19.88 | I1b | none | n/a | n/a [0.477, 0.996] | 7933 |
| factor 3, start 2 | 1.131 | 19.88 | I2 | none | n/a | n/a n/a | 10000 |
| factor 3, start 2 | 1.131 | 19.88 | I3 | factor 3, start 2 | 1.247 | -0.115 [-0.135, 0.596] | 0 |
| factor 3, start 3 | 1.681 | 20.08 | I0 | factor 3, start 2 | 1.173 | 0.508 [-0.043, 1.193] | 0 |
| factor 3, start 3 | 1.681 | 20.08 | I1a | factor 3, start 1 | 0.420 | 1.261 [0.370, 1.374] | 4006 |
| factor 3, start 3 | 1.681 | 20.08 | I1b | none | n/a | n/a [1.002, 1.577] | 7798 |
| factor 3, start 3 | 1.681 | 20.08 | I2 | none | n/a | n/a n/a | 10000 |
| factor 3, start 3 | 1.681 | 20.08 | I3 | factor 3, start 2 | 1.247 | 0.434 [-0.220, 1.161] | 0 |

The score alone has a mean regret of 39.75 at 0.037 GPU-h. The cheapest U configuration that reaches it is factor 3, start 1 (22.54) at 0.501 GPU-h. Interval of that compute [0.454, 0.549], no match in 0 resamples.

#### quicktune: scoring cost ratios

Seconds on Quick-Tune's hardware for one second on the H200. Counts of configurations by the interval of the regret difference at matched compute.

| score | ratio | variant | below zero | includes zero | above zero |
|---|---|---|---|---|---|
| shrunk H-score | 0 | I0 | 0 | 6 | 0 |
| shrunk H-score | 0 | I1a | 0 | 6 | 0 |
| shrunk H-score | 0 | I1b | 0 | 6 | 0 |
| shrunk H-score | 0 | I2 | 0 | 0 | 6 |
| shrunk H-score | 0 | I3 | 0 | 6 | 0 |
| shrunk H-score | 0.5 | I0 | 0 | 6 | 0 |
| shrunk H-score | 0.5 | I1a | 0 | 6 | 0 |
| shrunk H-score | 0.5 | I1b | 0 | 6 | 0 |
| shrunk H-score | 0.5 | I2 | 0 | 0 | 6 |
| shrunk H-score | 0.5 | I3 | 0 | 6 | 0 |
| shrunk H-score | 1 | I0 | 0 | 6 | 0 |
| shrunk H-score | 1 | I1a | 0 | 6 | 0 |
| shrunk H-score | 1 | I1b | 0 | 6 | 0 |
| shrunk H-score | 1 | I2 | 0 | 0 | 6 |
| shrunk H-score | 1 | I3 | 0 | 6 | 0 |
| shrunk H-score | 2 | I0 | 0 | 6 | 0 |
| shrunk H-score | 2 | I1a | 0 | 6 | 0 |
| shrunk H-score | 2 | I1b | 0 | 6 | 0 |
| shrunk H-score | 2 | I2 | 0 | 0 | 6 |
| shrunk H-score | 2 | I3 | 0 | 6 | 0 |
| shrunk H-score | 4 | I0 | 0 | 6 | 0 |
| shrunk H-score | 4 | I1a | 0 | 5 | 1 |
| shrunk H-score | 4 | I1b | 0 | 6 | 0 |
| shrunk H-score | 4 | I2 | 0 | 0 | 6 |
| shrunk H-score | 4 | I3 | 0 | 6 | 0 |
| shrunk H-score | 8 | I0 | 1 | 5 | 0 |
| shrunk H-score | 8 | I1a | 0 | 5 | 1 |
| shrunk H-score | 8 | I1b | 0 | 6 | 0 |
| shrunk H-score | 8 | I2 | 0 | 0 | 6 |
| shrunk H-score | 8 | I3 | 1 | 5 | 0 |
| plain H-score | 0 | I0 | 0 | 6 | 0 |
| plain H-score | 0 | I1a | 0 | 6 | 0 |
| plain H-score | 0 | I1b | 0 | 6 | 0 |
| plain H-score | 0 | I2 | 0 | 4 | 2 |
| plain H-score | 0 | I3 | 0 | 6 | 0 |
| plain H-score | 0.5 | I0 | 0 | 6 | 0 |
| plain H-score | 0.5 | I1a | 0 | 6 | 0 |
| plain H-score | 0.5 | I1b | 0 | 6 | 0 |
| plain H-score | 0.5 | I2 | 0 | 4 | 2 |
| plain H-score | 0.5 | I3 | 0 | 6 | 0 |
| plain H-score | 1 | I0 | 0 | 6 | 0 |
| plain H-score | 1 | I1a | 0 | 6 | 0 |
| plain H-score | 1 | I1b | 0 | 6 | 0 |
| plain H-score | 1 | I2 | 0 | 5 | 1 |
| plain H-score | 1 | I3 | 0 | 6 | 0 |
| plain H-score | 2 | I0 | 0 | 6 | 0 |
| plain H-score | 2 | I1a | 0 | 6 | 0 |
| plain H-score | 2 | I1b | 0 | 6 | 0 |
| plain H-score | 2 | I2 | 0 | 5 | 1 |
| plain H-score | 2 | I3 | 0 | 6 | 0 |
| plain H-score | 4 | I0 | 0 | 6 | 0 |
| plain H-score | 4 | I1a | 0 | 6 | 0 |
| plain H-score | 4 | I1b | 0 | 6 | 0 |
| plain H-score | 4 | I2 | 0 | 5 | 1 |
| plain H-score | 4 | I3 | 0 | 6 | 0 |
| plain H-score | 8 | I0 | 0 | 6 | 0 |
| plain H-score | 8 | I1a | 0 | 6 | 0 |
| plain H-score | 8 | I1b | 0 | 6 | 0 |
| plain H-score | 8 | I2 | 0 | 5 | 1 |
| plain H-score | 8 | I3 | 1 | 5 | 0 |
| regularized H-score | 0 | I0 | 0 | 6 | 0 |
| regularized H-score | 0 | I1a | 0 | 6 | 0 |
| regularized H-score | 0 | I1b | 0 | 6 | 0 |
| regularized H-score | 0 | I2 | 0 | 0 | 6 |
| regularized H-score | 0 | I3 | 0 | 6 | 0 |
| regularized H-score | 0.5 | I0 | 0 | 6 | 0 |
| regularized H-score | 0.5 | I1a | 0 | 6 | 0 |
| regularized H-score | 0.5 | I1b | 0 | 6 | 0 |
| regularized H-score | 0.5 | I2 | 0 | 0 | 6 |
| regularized H-score | 0.5 | I3 | 0 | 6 | 0 |
| regularized H-score | 1 | I0 | 0 | 6 | 0 |
| regularized H-score | 1 | I1a | 0 | 6 | 0 |
| regularized H-score | 1 | I1b | 0 | 6 | 0 |
| regularized H-score | 1 | I2 | 0 | 0 | 6 |
| regularized H-score | 1 | I3 | 0 | 6 | 0 |
| regularized H-score | 2 | I0 | 0 | 6 | 0 |
| regularized H-score | 2 | I1a | 0 | 6 | 0 |
| regularized H-score | 2 | I1b | 0 | 6 | 0 |
| regularized H-score | 2 | I2 | 0 | 0 | 6 |
| regularized H-score | 2 | I3 | 0 | 6 | 0 |
| regularized H-score | 4 | I0 | 0 | 6 | 0 |
| regularized H-score | 4 | I1a | 0 | 6 | 0 |
| regularized H-score | 4 | I1b | 0 | 6 | 0 |
| regularized H-score | 4 | I2 | 0 | 0 | 6 |
| regularized H-score | 4 | I3 | 1 | 5 | 0 |
| regularized H-score | 8 | I0 | 1 | 5 | 0 |
| regularized H-score | 8 | I1a | 0 | 6 | 0 |
| regularized H-score | 8 | I1b | 0 | 6 | 0 |
| regularized H-score | 8 | I2 | 0 | 0 | 6 |
| regularized H-score | 8 | I3 | 1 | 5 | 0 |

#### quicktune: 20 more random splits

Regret difference at matched compute.

| score | variant | schedule | lowest | median | highest | splits below zero |
|---|---|---|---|---|---|---|
| shrunk H-score | I0 | factor 2, start 1 | -2.44 | -0.03 | 0.61 | 10/20 |
| shrunk H-score | I0 | factor 2, start 2 | -1.49 | 0.00 | 1.60 | 9/20 |
| shrunk H-score | I0 | factor 2, start 3 | -1.04 | 0.00 | 1.30 | 7/20 |
| shrunk H-score | I0 | factor 3, start 1 | -2.35 | -0.07 | 1.01 | 11/20 |
| shrunk H-score | I0 | factor 3, start 2 | -0.34 | 0.00 | 0.34 | 5/20 |
| shrunk H-score | I0 | factor 3, start 3 | -0.49 | 0.00 | 1.34 | 4/20 |
| shrunk H-score | I1a | factor 2, start 1 | -7.84 | -1.49 | 3.18 | 14/20 |
| shrunk H-score | I1a | factor 2, start 2 | -8.65 | -3.83 | 2.36 | 18/20 |
| shrunk H-score | I1a | factor 2, start 3 | -7.40 | -2.38 | 1.68 | 18/20 |
| shrunk H-score | I1a | factor 3, start 1 | -8.76 | -1.83 | 4.40 | 13/20 |
| shrunk H-score | I1a | factor 3, start 2 | -7.02 | -2.87 | 3.45 | 15/20 |
| shrunk H-score | I1a | factor 3, start 3 | -10.32 | -2.43 | 4.36 | 16/20 |
| shrunk H-score | I1b | factor 2, start 1 | -3.97 | 2.75 | 8.91 | 5/20 |
| shrunk H-score | I1b | factor 2, start 2 | -5.97 | 0.13 | 8.07 | 10/20 |
| shrunk H-score | I1b | factor 2, start 3 | -6.23 | 0.86 | 7.74 | 9/20 |
| shrunk H-score | I1b | factor 3, start 1 | -1.83 | 5.80 | 12.74 | 1/20 |
| shrunk H-score | I1b | factor 3, start 2 | -4.51 | 1.95 | 7.88 | 8/20 |
| shrunk H-score | I1b | factor 3, start 3 | -8.59 | -0.23 | 6.35 | 11/20 |
| shrunk H-score | I2 | factor 2, start 1 | 6.30 | 16.83 | 22.18 | 0/20 |
| shrunk H-score | I2 | factor 2, start 2 | 9.80 | 16.86 | 23.80 | 0/20 |
| shrunk H-score | I2 | factor 2, start 3 | 11.60 | 17.35 | 23.39 | 0/20 |
| shrunk H-score | I2 | factor 3, start 1 | 5.33 | 10.68 | 18.81 | 0/20 |
| shrunk H-score | I2 | factor 3, start 2 | 0.12 | 11.35 | 18.62 | 0/20 |
| shrunk H-score | I2 | factor 3, start 3 | -0.57 | 11.89 | 18.96 | 1/20 |
| shrunk H-score | I3 | factor 2, start 1 | -2.44 | 0.00 | 1.31 | 9/20 |
| shrunk H-score | I3 | factor 2, start 2 | -6.11 | -0.68 | 2.11 | 14/20 |
| shrunk H-score | I3 | factor 2, start 3 | -2.64 | 0.00 | 1.30 | 8/20 |
| shrunk H-score | I3 | factor 3, start 1 | -2.76 | -0.06 | 0.72 | 10/20 |
| shrunk H-score | I3 | factor 3, start 2 | -2.21 | -0.05 | 1.38 | 11/20 |
| shrunk H-score | I3 | factor 3, start 3 | -1.11 | 0.00 | 1.34 | 5/20 |
| plain H-score | I0 | factor 2, start 1 | -1.88 | 0.00 | 0.61 | 9/20 |
| plain H-score | I0 | factor 2, start 2 | -1.49 | 0.00 | 1.60 | 8/20 |
| plain H-score | I0 | factor 2, start 3 | -0.23 | 0.00 | 1.30 | 8/20 |
| plain H-score | I0 | factor 3, start 1 | -0.88 | -0.04 | 1.01 | 12/20 |
| plain H-score | I0 | factor 3, start 2 | -0.34 | 0.00 | 0.34 | 5/20 |
| plain H-score | I0 | factor 3, start 3 | -0.49 | 0.00 | 1.34 | 3/20 |
| plain H-score | I1a | factor 2, start 1 | -9.30 | -2.38 | 4.01 | 15/20 |
| plain H-score | I1a | factor 2, start 2 | -9.72 | -3.10 | 2.53 | 17/20 |
| plain H-score | I1a | factor 2, start 3 | -9.74 | -1.94 | 4.69 | 14/20 |
| plain H-score | I1a | factor 3, start 1 | -7.12 | -2.26 | 5.99 | 15/20 |
| plain H-score | I1a | factor 3, start 2 | -9.57 | -2.80 | 3.50 | 17/20 |
| plain H-score | I1a | factor 3, start 3 | -10.47 | -2.20 | 5.44 | 17/20 |
| plain H-score | I1b | factor 2, start 1 | -6.61 | 1.20 | 6.99 | 8/20 |
| plain H-score | I1b | factor 2, start 2 | -12.38 | -2.84 | 4.76 | 14/20 |
| plain H-score | I1b | factor 2, start 3 | -7.25 | -3.12 | 3.00 | 17/20 |
| plain H-score | I1b | factor 3, start 1 | -3.00 | 2.51 | 11.25 | 6/20 |
| plain H-score | I1b | factor 3, start 2 | -7.69 | -1.07 | 6.28 | 13/20 |
| plain H-score | I1b | factor 3, start 3 | -10.19 | -3.26 | 3.73 | 17/20 |
| plain H-score | I2 | factor 2, start 1 | -1.60 | 5.68 | 9.68 | 1/20 |
| plain H-score | I2 | factor 2, start 2 | -2.77 | 5.80 | 9.67 | 3/20 |
| plain H-score | I2 | factor 2, start 3 | -1.96 | 6.41 | 8.71 | 1/20 |
| plain H-score | I2 | factor 3, start 1 | -8.03 | 2.23 | 9.80 | 6/20 |
| plain H-score | I2 | factor 3, start 2 | -2.66 | 1.87 | 7.12 | 6/20 |
| plain H-score | I2 | factor 3, start 3 | -8.03 | 3.44 | 8.64 | 3/20 |
| plain H-score | I3 | factor 2, start 1 | -2.75 | -0.57 | 1.22 | 14/20 |
| plain H-score | I3 | factor 2, start 2 | -5.77 | -0.03 | 2.11 | 11/20 |
| plain H-score | I3 | factor 2, start 3 | -1.02 | 0.00 | 1.32 | 7/20 |
| plain H-score | I3 | factor 3, start 1 | -2.85 | -0.75 | 0.92 | 16/20 |
| plain H-score | I3 | factor 3, start 2 | -2.64 | 0.00 | 0.56 | 8/20 |
| plain H-score | I3 | factor 3, start 3 | -0.53 | 0.00 | 1.34 | 7/20 |
| regularized H-score | I0 | factor 2, start 1 | -2.44 | 0.00 | 0.61 | 9/20 |
| regularized H-score | I0 | factor 2, start 2 | -1.49 | -0.02 | 1.60 | 10/20 |
| regularized H-score | I0 | factor 2, start 3 | -1.56 | -0.01 | 0.53 | 10/20 |
| regularized H-score | I0 | factor 3, start 1 | -2.35 | -0.07 | 1.01 | 11/20 |
| regularized H-score | I0 | factor 3, start 2 | -0.34 | 0.00 | 0.34 | 4/20 |
| regularized H-score | I0 | factor 3, start 3 | -0.49 | 0.00 | 1.34 | 3/20 |
| regularized H-score | I1a | factor 2, start 1 | -7.11 | -1.53 | 3.97 | 14/20 |
| regularized H-score | I1a | factor 2, start 2 | -9.54 | -3.20 | 0.31 | 19/20 |
| regularized H-score | I1a | factor 2, start 3 | -8.02 | -2.38 | 1.86 | 16/20 |
| regularized H-score | I1a | factor 3, start 1 | -7.38 | -1.15 | 2.47 | 12/20 |
| regularized H-score | I1a | factor 3, start 2 | -6.82 | -2.44 | 1.28 | 15/20 |
| regularized H-score | I1a | factor 3, start 3 | -10.12 | -1.93 | 3.61 | 15/20 |
| regularized H-score | I1b | factor 2, start 1 | 0.68 | 4.19 | 9.46 | 0/20 |
| regularized H-score | I1b | factor 2, start 2 | -5.23 | 1.62 | 8.66 | 6/20 |
| regularized H-score | I1b | factor 2, start 3 | -9.24 | -0.50 | 5.09 | 11/20 |
| regularized H-score | I1b | factor 3, start 1 | 2.04 | 5.99 | 12.82 | 0/20 |
| regularized H-score | I1b | factor 3, start 2 | -3.98 | 2.86 | 9.68 | 3/20 |
| regularized H-score | I1b | factor 3, start 3 | -6.68 | 0.66 | 6.57 | 9/20 |
| regularized H-score | I2 | factor 2, start 1 | 11.07 | 17.63 | 23.33 | 0/20 |
| regularized H-score | I2 | factor 2, start 2 | 10.35 | 18.20 | 22.84 | 0/20 |
| regularized H-score | I2 | factor 2, start 3 | 13.66 | 18.87 | 24.48 | 0/20 |
| regularized H-score | I2 | factor 3, start 1 | 2.96 | 13.52 | 19.69 | 0/20 |
| regularized H-score | I2 | factor 3, start 2 | 4.68 | 13.09 | 20.75 | 0/20 |
| regularized H-score | I2 | factor 3, start 3 | 1.59 | 12.81 | 19.53 | 0/20 |
| regularized H-score | I3 | factor 2, start 1 | -2.44 | -0.21 | 1.88 | 12/20 |
| regularized H-score | I3 | factor 2, start 2 | -6.11 | -0.46 | 2.11 | 12/20 |
| regularized H-score | I3 | factor 2, start 3 | -2.64 | -0.02 | 1.30 | 11/20 |
| regularized H-score | I3 | factor 3, start 1 | -2.04 | -0.07 | 1.09 | 11/20 |
| regularized H-score | I3 | factor 3, start 2 | -0.44 | 0.00 | 2.00 | 7/20 |
| regularized H-score | I3 | factor 3, start 3 | -0.62 | 0.00 | 1.34 | 4/20 |

Files: paperC_halving_split.tsv c682e80f654aa1e55db5a1e38ad912e8

Definitions: the variants, the match at the nearest compute matched_compute() (line 146), the match
at equal regret matched_regret() (line 160) and its resamples boot_matched() (line 191) are those of
analysis/prior_informed_halving.py. In analysis/paperC_halving_split.py: the tables part() (line
100), the cost ratios at_ratio() (line 82), the other splits split_part() (line 156). At full
precision the largest change of a StudentBERT mean regret from 12.34 is 0.00012 AUC (I3, factor 3,
start 1).

_Read: with separate runs no score-informed halving is shown to be better than the uninformed
configuration (U) at the nearest compute. StudentBERT hardly changes: no mean regret moves by more
than about 0.0001 AUC, and again none of the 30 informed configurations has a lower regret than the
nearest U with an interval that excludes zero. Of the two that were higher in 12.34, I1a at factor
2, start 1 now includes zero (0.0005 [-0.0000, 0.0011]) and I2 starts at 0.0000 as printed (0.0006
[0.0000, 0.0014]). Against U's cheapest configuration, the saving of I1b is 0.011 GPU-h [0.001,
0.091], but this interval covers only the resamples with a match, and 2772 of 10,000 now have none
(216 in 12.34), so a saving is not shown. Quick-Tune changes a lot: U has 2.88 to 11.81 points in
12.34 and 19.88 to 24.60 here. At cost ratio 1 none of the 90 informed configurations (3 scores) has
a regret below the nearest U with an interval that excludes zero. I2, which ranks by score and early
result together, is worse in 13 of 18 (6 of 6 with shrunk, 6 of 6 with regularized and 1 of 6 with
plain H-score); all other intervals include zero. The two gains of 12.34 on Quick-Tune (I1a at start
2, -3.63 and -5.38) are not shown on the main split: they are now 4.56 [-4.78, 15.02] and 2.92
[-7.49, 14.11]. Over the 20 other splits the medians of the same two are -3.83 and -2.87 (18 and 15
of 20 below zero), and 4.56 is above the highest value of the first (2.36), so the main split is
unusual for it. With regularized H-score the same two (-2.87 and -4.89 in 15.20) are now 2.00
[-6.12, 11.03] and 0.35 [-9.00, 9.97], with medians of -3.20 and -2.44. The intervals of I1b at
start 1 and of I1a at factor 3, start 1, above zero in 12.34, now include zero too. Intervals below
zero appear only at cost ratios 4 and 8, in 6 cases of I0 and I3. There the added scoring cost pairs
some of them with another U configuration; for example, U at factor 2, start 2 costs more than U at
factor 3, start 2 and has the higher regret (24.52 against 19.88). So this is not evidence for the
score. Compute at matched regret: many savings against U's other schedules are above zero, but U
itself reaches those regrets at less compute with factor 3, start 1 or 2. Against U's cheapest
configuration (factor 3, start 1, 0.501 GPU-h) no saving with a match on the full data is above
zero: I0 and I3 cost more with every score (intervals below zero; I0 -0.042, -0.040 and -0.042) and
I1a includes zero (for example plain H-score, 0.066 [-0.861, 0.091]). Against U's lowest regret
(factor 3, start 2, 19.88), pruning to half by plain H-score (I1a, factor 3, start 1) has 19.40 at
0.435 instead of 1.131 GPU-h, a saving of 0.696 [-0.286, 0.768] with 2059 resamples without a match,
so it is inconclusive. Its regret against the nearest U is -3.14 [-9.40, 2.96]. The score alone has
41.01 (shrunk), 28.10 (plain) and 39.75 (regularized) at 0.037 GPU-h; the cheapest U that reaches
these needs 0.501 GPU-h (0.279 in 12.34, where one run per model was counted). Over 20 more splits
the median difference of I1a is below zero in all 18 rows (-1.15 to -3.83, 12 to 19 of 20 splits
below zero), while on the main split 13 of these 18 differences are above zero; the splits share
tasks and runs and have no interval, so this is a direction and not a test. The median of I2 is
above zero in all 18 rows (1.87 to 18.87). Limits: the nearest U can be cheaper or dearer; several
variants, scores and schedules are compared without a multiplicity correction; StudentBERT has 7
tasks; 2 selection runs are noisy, and the best model is picked from noisy reference results
(15.28)._
