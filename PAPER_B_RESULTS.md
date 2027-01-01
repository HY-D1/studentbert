# Paper B: reliable transfer guidance (estimators, warning signal, fresh-seed validation)

Generated from RESULTS.md (md5 dff00b83e0406220735f312af182b634) by tools/split_results_by_paper.py. Do not edit: RESULTS.md stays the record, and every section below is copied from it unchanged. Sections, with the md5 of their text:

- 12.3: a990d4030a606f0669466ec1b8ceb3c4
- 12.4: 9c1bf912b795dbb1c64da6500d423ae1
- 12.5: 24111b7ea0383395d7c906bb2780db46
- 12.6: 440a9b1835a44f2486fb8ae07aa83ae9
- 12.7: b7233a5471120b8e692b66ab3c782c75
- 12.8: 8a6add40be551df0effca0961fefddec
- 12.9: 98f98c9786934378fc8ec730384444a6
- 12.10: 4c84cfa67e4a63d9c8b9b7326bf8a4e4
- 12.11: 739dd9d539ed35f074582cce0b85f6eb
- 12.12: ca439dbf3de60c8ff48a9ad1fb8c7721
- 12.13: 34dbf5effaea0c61fe7e34a9d9699441
- 12.14: 4e4a013e55831003f86033795d82510f
- 12.15: a30942c60bbb418813e7b2e53c1fe022
- 12.16: 9d110d55fea3e0fc82540026fc0f37bc
- 12.17: 8eae065b957bd2524b473bb8f6557d7a
- 12.18: b592641247dec5199fd3444364ff5f64
- 12.19: 0765011ab405c3a9a7dfd0eecd69f5fb
- 12.20: 5aa1046402a2904e5165dc5fc800ebce
- 12.21: 35befca5abd759e40fc16884fb8f2600
- 12.32: c96a040d218aa5d5f4561139f9fcdabb
- 13: d6160eb467f0df7fd498b04c329f4ca4
- 13.1: d7da7737332501c1243c1c91d8ca69c0
- 14: d5f02b4443d460aa4deda7450d762835
- 14.1: e32cb0a3106d5cd07766eb3ca315ad8d
- 14.2: a40b732558284c7251a2225ef286459b
- 14.3: 0eb9121fdbf3e7d648d22a09ff336cfe
- 14.4: b46a8a055369a18fbf2f4eca7b19dd64
- 14.5: 9e73bda8479af1b934cdab154a860402
- 14.6: 09b4a3ac186d1aaade719d5a41facab2
- 14.7: 50cbc67997ac9c8304c4c48047f58179
- 14.8: 2cb135c1dcebc736286961a2fa250151
- 14.9: 7feb0329f73872b276d963a3b32b2442
- 14.10: ae0d4f14a5451f8eb7be20bcded1dbf9
- 14.11: de8c10ef156380bb9620cdc64082169c
- 14.12: 97e921ab78dc99e41726d108b0574e9f
- 14.13: c7dc03cbc551383ff1a34f52420790a6
- 14.14: 1d08e900367775d087b95934ed54cd19
- 14.15: 39c2b51692ed9326619ac4ceecf008c0
- 14.16: 2829c3d17eba0026605a4dfd84bb2744
- 14.17: 35c0264b19247f66d75c6fb707cd9ad5
- 14.18: f83a8306ad898e56068c50c7ca0ecf93
- 14.19: a50764c4a88dea30a7a990c214c5f81e
- 14.20: 503191f53df0ab015c59fb1817900042
- 14.21: a2db7c85a9017a68a6fb3b3a58f0ff2b
- 14.22: 933e270e20cb394fc3aad9c80dfee431
- 14.23: d4afe7e69e36c6342a13f9978a87431f
- 14.24: 75fd609f656a96ed5508f087835bfed3
- 14.25: cc1598550a4cb2e253ffa1fe7ee2ab33
- 14.26: 7952e44772acde9d9c0270e48959e10d
- 14.27: 7ea123e6b4a4fc4f8134d5f31703ddda
- 14.28: fb20563cffda1087b2d50ff083c5f025
- 14.29: dcebccfac77231cdd7858ad6a4204336
- 14.30: 2dce64b0c6f0b420d687953bb8691f76
- 14.31: ec8ca8a38ef8109f49954439b54e9f06
- 14.32: 12deaf0afd27d5a7cbdd896d6e39d0c7
- 14.33: ebcc2c1364077a3de384c5d2dcc518f0
- 14.34: 839b9f74568234b244816d965dcdf994
- 14.35: 0e9472824887490b88d85dab8da3e93a
- 14.36: 86148b226212573f97370cc1f7e145a4
- 14.37: 6d7898a910841ee8e528acad0008a2b8
- 15.1: ef8cf9fcf91f18ccd8c98c3287b171fc
- 15.6: bb52bb11ca7377b51f9a6b4f0bee0f77
- 15.9: d1055ddbc255603b793d6b41cafb3f08
- 15.18: a0ee816b84b9b58fad54588b68dda73d
- 15.19: 0c4d9b64a73ad5e1746033231c650de5
- 15.24: 969fda02e1bc7564c8ec77daef0d10dd
- 15.27: 153549d53514c29d624d110edae962dc

---

### 12.3 Transferability estimators, KT, the seven N=3000 cells (pretrained view; 7 targets x 3 estimator seeds; the practical view, with scratch as an option, gives the same ordering)

| estimator | rankings | rho | top-1 | tied with best | regret mean / max | negative picks | own-encoder picks |
|---|---|---|---|---|---|---|---|
| hscore_kt_causal | 21 | +0.5221 | 11/21 | 14/21 | 0.0012 / 0.0103 | 0 | 15 |
| logme_kt_causal | 21 | +0.4507 | 10/21 | 13/21 | 0.0017 / 0.0103 | 0 | 14 |
| largest source | 7 | +0.4031 | 3/7 | 3/7 | 0.0038 / 0.0103 | 0 | 1 |
| fewshot_ft_fit200_e5 | 21 | +0.3027 | 5/21 | 8/21 | 0.0036 / 0.0103 | 3 | 12 |
| fewshot_ft_fit50_e5 | 21 | +0.2211 | 3/21 | 4/21 | 0.0038 / 0.0098 | 3 | 13 |
| logme_kt_causal_per_skill | 21 | +0.1003 | 2/21 | 5/21 | 0.0077 / 0.0278 | 5 | 8 |
| nleep_k4_kt_causal | 21 | -0.1837 | 1/21 | 2/21 | 0.0090 / 0.0278 | 6 | 1 |
| nleep_k8_kt_causal | 21 | -0.1531 | 2/21 | 2/21 | 0.0078 / 0.0278 | 4 | 0 |
| nleep_k16_kt_causal | 21 | -0.3197 | 2/21 | 2/21 | 0.0080 / 0.0278 | 2 | 0 |

hscore_shrunk makes the same pick as hscore in all 21 rankings (top-1 11/21, tied with best 14/21,
regret 0.0012 / 0.0103) at rho +0.5238; the largest-source rule has one ranking per target. Scores
use the leakage-safe causal features of src/estimators/features.py on the fine-tune's learner draw
(3,000 learners on EdNet and Junyi, the whole train split on the five smaller targets), capped at
50,000 positions.

_Read: H-score is the strongest estimator, narrowly ahead of LogME. Both beat the largest-source
rule on regret and rank correlation and never pick a negative-transfer source. NLEEP ranks the
candidates backwards, and a short fine-tuning proxy (5 epochs on 50 or 200 learners) is weak and
unstable._

### 12.4 The repeated failure: preference for the target's own encoder

H-score picks the target's own encoder in 15 of 21 rankings, LogME in 14 and the few-shot proxy in
12. That is right on EdNet and ASSISTments 2009, where in-domain is the best source (on ASSISTments
2009 Junyi and scratch are tied with it), not an error on Bridge 2006, where in-domain is tied with
Junyi, the best, and wrong for all three estimators on ASSISTments 2017 (EdNet best, also across
evaluation learners, 12.12) and Algebra 2006 (Junyi best). Ruled out as causes by the LogME
diagnostics (scripts/diagnose_logme.py, three
original targets): the trained skill table, since re-scoring the in-domain encoder with its skill
table at the random start leaves the ASSISTments 2017 pick unchanged on 3 of 3 seeds; and layer
choice, with rank correlation by layer L0 +0.20, L1 -0.40, L2 -0.40, L3 +0.04, L4 +0.24, L5 +0.62,
L6 +0.42, where L5 still picks in-domain on ASSISTments 2017. On Algebra 2006 the same diagnostics
point the other way (12.9). Per-skill LogME fails at every layer.

### 12.5 Budget hypothesis for that failure (not supported)

Hypothesis: the estimators see little target data, the in-domain encoder leads at small budgets,
and a larger foreign source overtakes it by N=3000. The KT budget sweep on ASSISTments 2017 (full
fine-tuning; N=25 to 1000 from the W3/W4 curves, 3 seeds, batch 32; N=3000 from the pinned grid,
6 seeds; gains against scratch, with the count of seeds in the direction of the mean):

| budget | in-domain | EdNet | Junyi | top-equivalent |
|---|---|---|---|---|
| 25 | +0.0103 (2/3) | +0.0149 (2/3) | -0.0012 (1/3) | ednet, assist2017, scratch |
| 50 | -0.0095 (3/3) | -0.0028 (3/3) | -0.0149 (3/3) | scratch |
| 100 | +0.0002 (1/3) | +0.0048 (3/3) | -0.0035 (3/3) | ednet |
| 200 | +0.0023 (2/3) | +0.0125 (3/3) | +0.0041 (2/3) | ednet |
| 500 | +0.0121 (3/3) | +0.0236 (3/3) | +0.0122 (3/3) | ednet |
| 1000 | +0.0205 (3/3) | +0.0269 (3/3) | +0.0170 (3/3) | ednet |
| 3000 | +0.0231 (6/6) | +0.0261 (6/6) | +0.0214 (6/6) | ednet |

_Read: EdNet leads at every budget from N=100 to 3,000 and the in-domain encoder never leads, so
scarce target data does not favour the in-domain encoder. The few-shot proxy still ranks it first
on both failure targets at seed 42, by small margins (ASSISTments 2017 at 200 learners, 0.6288
against 0.6270 for EdNet), which points to its short training rather than to data size. One
mechanism remains open and testable: every estimator samples target learners from the train split
(src/estimators/features.py), the in-domain encoder's own pretraining partition, while the gold is
measured on unseen test learners. Scoring the estimators on validation learners would test it._

### 12.6 Exposure test for that failure (validation learners against a size-matched train draw; 3 estimator seeds; exposure_v1/)

Both frozen-feature scorers re-run on the 7 x 7 grid with two more target samples: the
validation learners (--split val), which no encoder saw (pretraining reads the train split and
keeps its checkpoint by train loss), and a train draw with as many learners (--match_split val).
Same candidates, seeds and 50,000-position cap. Code 6ed04fe, with the decision rule fixed in
analysis/exposure_report.py before any validation score existed; walltimes 6f8c756. 28 jobs,
Slurm 10590371 to 10594649 (the Junyi validation Task 2 job 10591596 stalled on node d1020, was
cancelled after 1:03:23 with no output, and ran again as 10594649). Margin: in-domain score minus
the best other pretrained score, in each estimator's own units. Preferred: strictly top on at
least 2 of 3 seeds. Verdict: exposure if preferred on the matched train draw and not on
validation learners, representation if preferred on both, no preference if not preferred on the
train draw. Where the matched draw is the train draw (EdNet, Junyi) it reproduces the train-draw
scores exactly.

Files (md5): exposure_summary.tsv adfd97ebdd98d70c618e37ef385bd0f9,
estimators_summary.tsv 79715b91069b33d6bdbd7d88b5a0bdef,
estimators_cells.tsv 0801251bb479829d7a461fb1446923cf,
exposure_report.md 30c2dfd03a9c59cea6d5f6cf104e659d.

| estimator | target | learners train / matched / val | preferred train / matched / val | margin train / matched / val | verdict |
|---|---|---|---|---|---|
| hscore_kt_causal | assist2017 | 1366 / 170 / 170 | 3/3 / 3/3 / 1/3 | +0.004011 / +0.004526 / +0.000132 | exposure |
| hscore_kt_causal | ednet | 3000 / 3000 / 3000 | 3/3 / 3/3 / 3/3 | +0.004880 / +0.004880 / +0.006801 | representation |
| hscore_kt_causal | junyi | 3000 / 3000 / 3000 | 0/3 / 0/3 / 0/3 | -0.007527 / -0.007527 / -0.005422 | no preference |
| hscore_kt_causal | algebra2005 | 453 / 56 / 56 | 0/3 / 1/3 / 1/3 | -0.004664 / -0.001162 / -0.002097 | no preference |
| hscore_kt_causal | bridge2006 | 904 / 113 / 113 | 3/3 / 3/3 / 1/3 | +0.001512 / +0.002433 / -0.001275 | exposure |
| hscore_kt_causal | assist2009 | 2495 / 311 / 311 | 3/3 / 3/3 / 3/3 | +0.013193 / +0.014235 / +0.016371 | representation |
| hscore_kt_causal | algebra2006 | 1048 / 131 / 131 | 3/3 / 3/3 / 3/3 | +0.002125 / +0.003730 / +0.006013 | representation |
| logme_kt_causal | assist2017 | 1366 / 170 / 170 | 3/3 / 3/3 / 1/3 | +0.000939 / +0.001184 / -0.000965 | exposure |
| logme_kt_causal | ednet | 3000 / 3000 / 3000 | 2/3 / 2/3 / 3/3 | +0.000677 / +0.000677 / +0.001533 | representation |
| logme_kt_causal | junyi | 3000 / 3000 / 3000 | 0/3 / 0/3 / 0/3 | -0.008027 / -0.008027 / -0.007034 | no preference |
| logme_kt_causal | algebra2005 | 453 / 56 / 56 | 0/3 / 2/3 / 1/3 | -0.001788 / +0.000672 / -0.000900 | no preference |
| logme_kt_causal | bridge2006 | 904 / 113 / 113 | 3/3 / 3/3 / 2/3 | +0.001200 / +0.001844 / -0.000039 | representation |
| logme_kt_causal | assist2009 | 2495 / 311 / 311 | 3/3 / 3/3 / 3/3 | +0.008098 / +0.007405 / +0.010668 | representation |
| logme_kt_causal | algebra2006 | 1048 / 131 / 131 | 3/3 / 3/3 / 3/3 | +0.001744 / +0.002315 / +0.003353 | representation |

Estimator quality by target sample (the seven N=3000 cells, pretrained view, 21 rankings each):

| estimator | sample | rho | top-1 | tied with best | regret mean / max |
|---|---|---|---|---|---|
| hscore_kt_causal | train draw | +0.5221 | 11/21 | 14/21 | 0.0012 / 0.0103 |
| hscore_kt_causal | matched train draw | +0.4711 | 10/21 | 13/21 | 0.0015 / 0.0103 |
| hscore_kt_causal | validation learners | +0.5051 | 12/21 | 13/21 | 0.0019 / 0.0103 |
| logme_kt_causal | train draw | +0.4507 | 10/21 | 13/21 | 0.0017 / 0.0103 |
| logme_kt_causal | matched train draw | +0.4082 | 8/21 | 11/21 | 0.0021 / 0.0092 |
| logme_kt_causal | validation learners | +0.4473 | 11/21 | 13/21 | 0.0019 / 0.0103 |

Picks on the two failure targets and on Bridge 2006 (seeds 42, 1, 2; regret against the best source):

| target | estimator | sample | picks | mean regret |
|---|---|---|---|---|
| assist2017 | hscore_kt_causal | train draw | assist2017, assist2017, assist2017 | 0.0030 |
| assist2017 | hscore_kt_causal | matched train draw | assist2017, assist2017, assist2017 | 0.0030 |
| assist2017 | hscore_kt_causal | validation learners | assist2017, ednet, ednet | 0.0010 |
| assist2017 | logme_kt_causal | train draw | assist2017, assist2017, assist2017 | 0.0030 |
| assist2017 | logme_kt_causal | matched train draw | assist2017, assist2017, assist2017 | 0.0030 |
| assist2017 | logme_kt_causal | validation learners | assist2017, ednet, ednet | 0.0010 |
| algebra2006 | hscore_kt_causal | train draw | algebra2006, algebra2006, algebra2006 | 0.0017 |
| algebra2006 | hscore_kt_causal | matched train draw | algebra2006, algebra2006, algebra2006 | 0.0017 |
| algebra2006 | hscore_kt_causal | validation learners | algebra2006, algebra2006, algebra2006 | 0.0017 |
| algebra2006 | logme_kt_causal | train draw | algebra2006, algebra2006, algebra2006 | 0.0017 |
| algebra2006 | logme_kt_causal | matched train draw | algebra2006, algebra2006, algebra2006 | 0.0017 |
| algebra2006 | logme_kt_causal | validation learners | algebra2006, algebra2006, algebra2006 | 0.0017 |
| bridge2006 | hscore_kt_causal | train draw | bridge2006, bridge2006, bridge2006 | 0.0005 |
| bridge2006 | hscore_kt_causal | matched train draw | bridge2006, bridge2006, bridge2006 | 0.0005 |
| bridge2006 | hscore_kt_causal | validation learners | junyi, junyi, bridge2006 | 0.0002 |
| bridge2006 | logme_kt_causal | train draw | bridge2006, bridge2006, bridge2006 | 0.0005 |
| bridge2006 | logme_kt_causal | matched train draw | bridge2006, bridge2006, bridge2006 | 0.0005 |
| bridge2006 | logme_kt_causal | validation learners | bridge2006, junyi, bridge2006 | 0.0004 |

_Read: pretraining exposure explains the in-domain preference on ASSISTments 2017 and not on
Algebra 2006. On ASSISTments 2017 both estimators prefer the in-domain encoder on 3 of 3 seeds of
the matched train draw and on 1 of 3 with validation learners, where the other two seeds pick
EdNet, the best source. On Algebra 2006 the preference holds on every seed of every sample and its
margin grows on unseen learners, so it is not exposure; Junyi is the only top-equivalent source
across fine-tuning seeds (12.1) but not across evaluation learners (12.8, 12.11). On
Bridge 2006 the estimators disagree (exposure for
H-score, representation for LogME), but every pick there is tied with the best. Scoring
validation learners is not a fix: on the five smaller targets a validation split holds an eighth
as many learners as the train split, and in aggregate both estimators lose rank correlation and
gain regret; at matched size, unseen learners give the higher rank correlation and top-1. On
those five targets the train draw and the validation sample hold every learner of their split, so
there the three seeds differ only in the position subsample and the random skill tables; the
matched train draw is a different eighth of the train split at each seed._

### 12.7 Confidence signals, the foreign-source view and two simple rules (the seven N=3000 cells; analysis/estimator_signals.py, analysis/similarity_baseline.py, analysis/best_average_source.py)

Signals from analysis/estimator_signals.py over the 3 estimator seeds of each target: the modal
pick, the seeds that agree with it, and the margin of the pick over the runner-up divided by the
per-candidate seed SD, as that script writes it (6 dp). Mean regret is recomputed from
estimators_cells.tsv. The foreign-source view, from analysis/similarity_baseline.py, leaves the
target's own encoder out and judges every choice against the best foreign source. The best-average
rule (analysis/best_average_source.py, commit 5471edc) scores each source by minus its mean rank as
a foreign source on the other six targets, so no target's results enter its own scores; it re-judges
the largest-source rule as a check, which reproduces 12.3 exactly.

Files (md5): estimators_summary.tsv a82f6da1cd995a4d13fd4c6a825969a6, estimators_cells.tsv
3a69311ffa9b0d90befdb7287f4ce632, signals_main.tsv a3f4c0d80490904618a69ede169f5858,
similarity_summary.tsv 14ef5a915ca203eed44649da767ec66d, similarity_cells.tsv
f1ca3ab393d465df3dab7ef8c6d28ddd, best_average_cells.tsv 37a2d6d02d2232da2d06b73248b19596,
best_average_report.md 028f88245621a2bf83da55b9f346c4c9.

| estimator | target | modal pick | agreement | margin / seed SD | mean regret |
|---|---|---|---|---|---|
| hscore_kt_causal | assist2017 | assist2017 | 3/3 | 2.898999 | 0.0030 |
| hscore_kt_causal | ednet | ednet | 3/3 | 2.328283 | 0.0000 |
| hscore_kt_causal | junyi | ednet | 3/3 | 0.352872 | 0.0000 |
| hscore_kt_causal | algebra2005 | junyi | 2/3 | 1.442697 | 0.0034 |
| hscore_kt_causal | bridge2006 | bridge2006 | 3/3 | 0.768078 | 0.0005 |
| hscore_kt_causal | assist2009 | assist2009 | 3/3 | 3.045132 | 0.0000 |
| hscore_kt_causal | algebra2006 | algebra2006 | 3/3 | 0.748992 | 0.0017 |
| logme_kt_causal | assist2017 | assist2017 | 3/3 | 1.003681 | 0.0030 |
| logme_kt_causal | ednet | ednet | 2/3 | 0.784816 | 0.0031 |
| logme_kt_causal | junyi | ednet | 3/3 | 0.202392 | 0.0000 |
| logme_kt_causal | algebra2005 | junyi | 2/3 | 1.800205 | 0.0034 |
| logme_kt_causal | bridge2006 | bridge2006 | 3/3 | 0.276234 | 0.0005 |
| logme_kt_causal | assist2009 | assist2009 | 3/3 | 2.590958 | 0.0000 |
| logme_kt_causal | algebra2006 | algebra2006 | 3/3 | 1.105673 | 0.0017 |

Foreign-source view (the target's own encoder out; 7 targets):

| estimator | rankings | rho | top-1 | tied with best | regret mean / max | negative picks |
|---|---|---|---|---|---|---|
| best average (leave one target out) | 7 | +0.4699 | 5/7 | 5/7 | 0.0020 / 0.0093 | 1 |
| largest source | 7 | +0.3959 | 3/7 | 3/7 | 0.0037 / 0.0103 | 0 |
| hscore_shrunk_kt_causal | 21 | +0.3660 | 14/21 | 14/21 | 0.0024 / 0.0233 | 0 |
| hscore_kt_causal | 21 | +0.3578 | 14/21 | 14/21 | 0.0024 / 0.0233 | 0 |
| logme_kt_causal | 21 | +0.3442 | 13/21 | 13/21 | 0.0028 / 0.0233 | 0 |
| fewshot_ft_fit200_e5 | 21 | +0.1864 | 11/21 | 11/21 | 0.0028 / 0.0103 | 4 |
| similarity_labels | 7 | +0.1429 | 3/7 | 3/7 | 0.0058 / 0.0278 | 1 |
| similarity_inputs | 7 | +0.1184 | 3/7 | 3/7 | 0.0062 / 0.0278 | 1 |
| fewshot_ft_fit50_e5 | 21 | +0.0721 | 8/21 | 8/21 | 0.0048 / 0.0229 | 5 |
| logme_kt_causal_per_skill | 21 | +0.0503 | 8/21 | 8/21 | 0.0064 / 0.0278 | 6 |
| nleep_k8_kt_causal | 21 | -0.0721 | 2/21 | 3/21 | 0.0071 / 0.0278 | 4 |
| nleep_k4_kt_causal | 21 | -0.1755 | 1/21 | 2/21 | 0.0084 / 0.0278 | 6 |
| nleep_k16_kt_causal | 21 | -0.1891 | 2/21 | 2/21 | 0.0073 / 0.0278 | 2 |

Best-average rule against H-score, pretrained view (regret per target; the rule has one ranking per
target, H-score three):

| target | best-average pick | rule regret | H-score regret |
|---|---|---|---|
| assist2017 | junyi | 0.0047 | 0.0030 |
| ednet | junyi | 0.0045 | 0.0000 |
| junyi | junyi | 0.0023 | 0.0000 |
| algebra2005 | junyi | 0.0000 | 0.0034 |
| bridge2006 | junyi | 0.0000 | 0.0005 |
| assist2009 | junyi | 0.0004 | 0.0000 |
| algebra2006 | junyi | 0.0000 | 0.0017 |

Pretrained view, all targets: best average rho +0.4447, top-1 3/7, tied with best 4/7, regret 0.0017
/ 0.0047, 0 negative picks. Taking the lower of the two regrets on each target, a bound that reads
the gold, gives 0.0004.

_Read: the logged confidence signals do not flag the two wrong picks. On ASSISTments 2017 and
Algebra 2006, H-score and LogME pick the in-domain encoder on 3 of 3 seeds, and the 200-learner
few-shot proxy makes the same pick on at least 2 of 3; H-score's ASSISTments 2017 margin is 2.898999
seed SDs, while its correct Junyi pick has a margin of 0.352872. With the own encoder removed,
H-score picks Junyi on Algebra 2006 on every seed; the largest-source rule orders the foreign
sources better than H-score but H-score picks the winner more often; the dataset-similarity rules
are weak. The best-average rule picks Junyi on every target in the pretrained view: it is right on
Algebra 2006's test learners (12.11), has the highest rank correlation in the foreign-source
view, and trails H-score in the
pretrained view. H-score and the rule lose regret on different targets, and only ASSISTments 2017
defeats both. The foreign-view maximum of H-score, its shrunk form and LogME comes from one ranking,
ASSISTments 2017 at seed 42, where all three pick Bridge 2006._
### 12.8 Fine-tuning trajectories and the validation check (the two failure targets, N=3000, 6 seeds; analysis/finetune_trajectories.py)

Validation AUC per epoch from the fine-tune logs (4 dp, as scripts/finetune_edubert.py prints it);
best validation AUC from the W&B export at full precision, each value checked against its log; test
AUC is the benchmark value. The winner is the best source by mean test AUC (EdNet on ASSISTments
2017, Junyi on Algebra 2006).

Files (md5): trajectories_valtest.tsv 9088a58c14422e0a415d7e276dacf65c, trajectories_epochs.tsv
b493726aeac64d6f2f53c86a93954af7.

| target | winner minus own encoder | mean | seeds positive | per seed |
|---|---|---|---|---|
| assist2017 | best validation AUC | +0.0035 | 6/6 | +0.0008 +0.0033 +0.0037 +0.0069 +0.0015 +0.0048 |
| assist2017 | test AUC | +0.0030 | 6/6 | +0.0025 +0.0015 +0.0022 +0.0047 +0.0021 +0.0049 |
| algebra2006 | best validation AUC | +0.0001 | 3/6 | -0.0014 -0.0001 +0.0006 +0.0007 -0.0012 +0.0020 |
| algebra2006 | test AUC | +0.0017 | 6/6 | +0.0009 +0.0004 +0.0002 +0.0032 +0.0029 +0.0028 |

| target | epoch | leader | winner minus own | seeds winner ahead |
|---|---|---|---|---|
| assist2017 | 1 | assist2017 | -0.0103 | 1/6 |
| assist2017 | 2 | ednet | +0.0039 | 5/6 |
| assist2017 | 3 | ednet | +0.0137 | 6/6 |
| assist2017 | 5 | ednet | +0.0077 | 6/6 |
| assist2017 | 10 | ednet | +0.0029 | 6/6 |
| assist2017 | 15 | ednet | +0.0015 | 5/6 |
| assist2017 | 20 | ednet | +0.0022 | 5/6 |
| algebra2006 | 1 | algebra2006 | -0.0113 | 0/6 |
| algebra2006 | 2 | algebra2006 | -0.0002 | 2/6 |
| algebra2006 | 3 | junyi | +0.0024 | 6/6 |
| algebra2006 | 5 | junyi | +0.0023 | 6/6 |
| algebra2006 | 10 | algebra2006 | -0.0001 | 1/6 |
| algebra2006 | 15 | algebra2006 | -0.0014 | 2/6 |
| algebra2006 | 20 | algebra2006 | -0.0021 | 1/6 |

_Read: at epoch 1 of fine-tuning the own encoder leads on both targets, as the frozen scores say.
EdNet leads ASSISTments 2017 from epoch 2 on, and its validation and test learners agree (6 of 6
seeds on both). On Algebra 2006 Junyi leads the validation learners at epochs 3 to 9 and the own
encoder from epoch 10 on; at the best checkpoints the validation learners tie the two (+0.0001, 3/6
seeds) while the test learners favour Junyi (+0.0017, 6/6)._

### 12.9 Layer and skill-table diagnostic on Algebra 2006 (3 seeds, scratch and 7 encoders; scripts/diagnose_logme.py with H-score, analysis/layer_diag_report.py)

Each ranking of the 7 sources is judged against the fine-tuned gold as in 12.3. 'Skill table reset'
re-scores the in-domain encoder with its skill table at the fine-tune's random start, the table
every foreign encoder is scored with; nothing else changes. The final layer reproduces the 7 x 7
scores (within 6.64e-09 for H-score and 2.94e-09 for LogME).

Files (md5): layer_diag_algebra2006_report.md b40fdea796ce83f5ac146661ea7eafee,
layer_diag_algebra2006_cells.tsv e11f95f387d6eca99d6becf78e36df1b.

H-score:

| layer | variant | picks (seeds 1 2 42) | top-1 | tied with best | mean regret | mean rho |
|---|---|---|---|---|---|---|
| L0 | trained skill table | algebra2006, assist2009, bridge2006 | 0/3 | 0/3 | 0.0048 | -0.0595 |
| L0 | skill table reset | ednet, assist2009, bridge2006 | 0/3 | 0/3 | 0.0065 | -0.2500 |
| L1 | trained skill table | algebra2005, algebra2005, algebra2005 | 0/3 | 0/3 | 0.0102 | +0.0833 |
| L1 | skill table reset | algebra2005, algebra2005, algebra2005 | 0/3 | 0/3 | 0.0102 | +0.0714 |
| L2 | trained skill table | algebra2006, algebra2006, junyi | 1/3 | 1/3 | 0.0012 | +0.5357 |
| L2 | skill table reset | junyi, junyi, junyi | 3/3 | 3/3 | 0.0000 | +0.4405 |
| L3 | trained skill table | junyi, junyi, junyi | 3/3 | 3/3 | 0.0000 | +0.7143 |
| L3 | skill table reset | junyi, junyi, junyi | 3/3 | 3/3 | 0.0000 | +0.5952 |
| L4 | trained skill table | algebra2006, algebra2006, junyi | 1/3 | 1/3 | 0.0012 | +0.7619 |
| L4 | skill table reset | junyi, junyi, junyi | 3/3 | 3/3 | 0.0000 | +0.6310 |
| L5 | trained skill table | algebra2006, algebra2006, junyi | 1/3 | 1/3 | 0.0012 | +0.7381 |
| L5 | skill table reset | junyi, junyi, junyi | 3/3 | 3/3 | 0.0000 | +0.6071 |
| L6 | trained skill table | algebra2006, algebra2006, algebra2006 | 0/3 | 0/3 | 0.0017 | +0.7262 |
| L6 | skill table reset | junyi, junyi, algebra2006 | 2/3 | 2/3 | 0.0006 | +0.5952 |

LogME:

| layer | variant | picks (seeds 1 2 42) | top-1 | tied with best | mean regret | mean rho |
|---|---|---|---|---|---|---|
| L0 | trained skill table | algebra2006, bridge2006, bridge2006 | 0/3 | 0/3 | 0.0042 | +0.0952 |
| L0 | skill table reset | bridge2006, bridge2006, bridge2006 | 0/3 | 0/3 | 0.0055 | -0.0476 |
| L1 | trained skill table | algebra2005, algebra2005, algebra2005 | 0/3 | 0/3 | 0.0102 | +0.0238 |
| L1 | skill table reset | algebra2005, algebra2005, algebra2005 | 0/3 | 0/3 | 0.0102 | +0.0238 |
| L2 | trained skill table | algebra2006, algebra2006, junyi | 1/3 | 1/3 | 0.0012 | +0.4048 |
| L2 | skill table reset | junyi, algebra2005, junyi | 2/3 | 2/3 | 0.0034 | +0.3095 |
| L3 | trained skill table | algebra2006, algebra2006, junyi | 1/3 | 1/3 | 0.0012 | +0.6310 |
| L3 | skill table reset | junyi, junyi, junyi | 3/3 | 3/3 | 0.0000 | +0.5357 |
| L4 | trained skill table | algebra2006, algebra2006, junyi | 1/3 | 1/3 | 0.0012 | +0.7381 |
| L4 | skill table reset | junyi, junyi, junyi | 3/3 | 3/3 | 0.0000 | +0.6429 |
| L5 | trained skill table | algebra2006, algebra2006, junyi | 1/3 | 1/3 | 0.0012 | +0.7143 |
| L5 | skill table reset | junyi, junyi, junyi | 3/3 | 3/3 | 0.0000 | +0.5952 |
| L6 | trained skill table | algebra2006, algebra2006, algebra2006 | 0/3 | 0/3 | 0.0017 | +0.6548 |
| L6 | skill table reset | junyi, assist2017, algebra2006 | 1/3 | 1/3 | 0.0030 | +0.5238 |

_Read: on Algebra 2006, unlike ASSISTments 2017 (12.4), the trained skill table carries much of the
in-domain preference. With it reset, H-score's final layer picks Junyi on 2 of 3 seeds and LogME's
on 1 of 3, and at layers L2 to L5 H-score picks Junyi on every seed, as LogME does from L3. With the
trained table only H-score's L3 picks Junyi on every seed, and the final layer never does. The
frozen view grants a trained skill table to the in-domain encoder only; fine-tuning trains one for
every candidate._

### 12.10 Frozen gold: logistic readouts on the estimators' features, scored on test learners (all 7 targets, 3 seeds; scripts/frozen_gold_kt.py, analysis/frozen_gold_report.py)

A logistic readout of the estimators' own causal features (the same learner draw, position cap,
vocabulary loading and random start), fit on the train draw and scored on a fixed draw of test
learners, gives each candidate's frozen performance. The frozen oracle ranks the candidates by it
and is judged against the fine-tuned gold as in 12.3. The main readout is shared across skills with
an L2 penalty of 1e-4; the report also holds a 1e-2 penalty and a next-skill-bias readout. The
frozen-gold features match the estimators' within 4.3e-09.

Files (md5): frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, frozen_gold_report.md
10a1661f378626db33ebe8d537fd0f47.

| target | frozen best | own-encoder rank | tuned best | oracle rho | oracle top-1 | oracle regret | H-score rho, frozen / tuned | LogME rho, frozen / tuned |
|---|---|---|---|---|---|---|---|---|
| algebra2005 | src:junyi | 4 | src:junyi | +0.0714 | True | 0.0000 | +0.6548 / +0.3810 | +0.4881 / +0.3571 |
| algebra2006 | src:algebra2006 | 1 | src:junyi | +0.6429 | False | 0.0017 | +0.9524 / +0.7262 | +0.9405 / +0.6548 |
| assist2009 | src:assist2009 | 1 | src:assist2009 | +0.6071 | True | 0.0000 | +0.7738 / +0.4762 | +0.7738 / +0.4524 |
| assist2017 | src:assist2017 | 1 | src:ednet | +0.4286 | False | 0.0030 | +0.8214 / +0.1429 | +0.8214 / +0.1429 |
| bridge2006 | src:junyi | 2 | src:junyi | +0.7500 | True | 0.0000 | +0.7738 / +0.7976 | +0.7738 / +0.7976 |
| ednet | src:ednet | 1 | src:ednet | +0.4286 | True | 0.0000 | +0.8333 / +0.4524 | +0.8095 / +0.4762 |
| junyi | src:ednet | 3 | src:ednet | +0.9286 | True | 0.0000 | +0.8095 / +0.6786 | +0.5119 / +0.2738 |
| mean over 7 | | | | +0.5510 | 5/7 | 0.0007 | +0.8027 / +0.5221 | +0.7313 / +0.4507 |

_Read: knowing frozen performance exactly picks the fine-tuned winner on 5 of 7 targets (rank
correlation +0.5510, mean regret 0.0007, against 0.0012 for H-score) and misses exactly on
ASSISTments 2017 and Algebra 2006, where frozen performance on test learners prefers the own
encoder. H-score and LogME track frozen performance (+0.8027, +0.7313) far better than fine-tuned
performance (+0.5221, +0.4507, the 12.3 values reproduced). The estimators measure frozen
performance well; frozen performance is an imperfect guide to fine-tuned performance._

### 12.11 Learner-level bootstrap of the Algebra 2006 validation and test splits (in-domain against Junyi, 6 seeds; scripts/split_bootstrap_kt.py)

The 12 saved best checkpoints are re-scored on both splits as the fine-tune scores its test set;
every one reproduces its recorded test AUC within 1.7e-08. Learners are resampled 2,000 times (seed
0), the same resample for every checkpoint; the statistic is the mean over seeds of Junyi's AUC
minus the in-domain encoder's. The two splits hold disjoint learners and are resampled
independently.

Files (md5): split_bootstrap_algebra2006_summary.tsv 65d86026e7623b8887487935c7a5fcdd,
split_bootstrap_algebra2006_checks.json f07e604fc0bea2225f144f66dbde0e76.

| split | learners | positions | Junyi minus in-domain | 95% interval | P(>0) | seeds positive |
|---|---|---|---|---|---|---|
| val | 131 | 61866 | +0.0001 | [-0.0019, +0.0022] | 0.5255 | 3/6 |
| test | 131 | 58800 | +0.0017 | [-0.0001, +0.0035] | 0.9705 | 6/6 |
| test minus val |  |  | +0.0016 | [-0.0010, +0.0044] | 0.8835 |  |

_Read: once learners are resampled, neither split separates Junyi from the in-domain encoder: the
test interval includes zero, and the gap between the splits is within learner sampling. The Algebra
2006 difference of 12.1 holds across fine-tuning seeds, whose intervals the gold uses, but not
across evaluation learners, which the gold does not resample._
### 12.12 Learner-level bootstrap of the other two regret-bearing pairs (ASSISTments 2017 in-domain against EdNet, Algebra 2005 EdNet against Junyi, 6 seeds; scripts/split_bootstrap_kt.py), and H-score's regret by evidence status

The 12.11 design on the two other pairs where H-score is charged regret on a small target. On
ASSISTments 2017, a is the in-domain encoder and b is EdNet; on Algebra 2005, a is EdNet, H-score's
pick on its one wrong seed, and b is Junyi. The 24 saved best checkpoints reproduce their recorded
test AUC within 5.7e-08; 2,000 learner resamples (seed 0), the same for every checkpoint; the
statistic is the mean over seeds of b minus a. Each checkpoint was selected on the validation
learners, so the test interval is the clean one.

Files (md5): split_bootstrap_assist2017_summary.tsv 854f586525daaa32b90af656c357912b,
split_bootstrap_assist2017_checks.json 6fb893cae0c03e73d3b51664e0cde348,
split_bootstrap_algebra2005_summary.tsv 5570b3f70342d562607f4995f0a99b3c,
split_bootstrap_algebra2005_checks.json 761628948e0c744f4e65fa32b4c1e401, signals_main.tsv
a3f4c0d80490904618a69ede169f5858.

| target | b minus a | split | learners | positions | difference | 95% interval | P(>0) | seeds positive |
|---|---|---|---|---|---|---|---|---|
| assist2017 | EdNet minus in-domain | val | 170 | 60757 | +0.0035 | [+0.0010, +0.0061] | 0.9945 | 6/6 |
| assist2017 | EdNet minus in-domain | test | 172 | 63066 | +0.0030 | [+0.0003, +0.0057] | 0.9870 | 6/6 |
| assist2017 | EdNet minus in-domain | test minus val |  |  | -0.0005 | [-0.0043, +0.0032] | 0.3900 |  |
| algebra2005 | Junyi minus EdNet | val | 56 | 20936 | +0.0103 | [+0.0066, +0.0141] | 1.0000 | 6/6 |
| algebra2005 | Junyi minus EdNet | test | 58 | 22238 | +0.0103 | [+0.0075, +0.0132] | 1.0000 | 6/6 |
| algebra2005 | Junyi minus EdNet | test minus val |  |  | +0.0000 | [-0.0047, +0.0047] | 0.4910 |  |

H-score's mean regret over the 21 rankings of 12.3 (0.0012) by target: mean regret over its 3 seeds
as benchmark_final/signals_main.tsv writes it, and that value over 7.

| target | H-score pick, seeds | mean regret | share of the 21-ranking mean | evidence |
|---|---|---|---|---|
| assist2017 | assist2017, 3/3 | 0.002971 | 0.0004 | robust: across fine-tuning seeds (12.1) and evaluation learners on both splits (this section) |
| algebra2005 | junyi, 2/3 | 0.003445 | 0.0005 | gold robust across learners (this section); the miss is one estimator seed of 3 |
| algebra2006 | algebra2006, 3/3 | 0.001727 | 0.0002 | not separable across evaluation learners (12.11) |
| bridge2006 | bridge2006, 3/3 | 0.000527 | 0.0001 | the pick is tied with the best (12.1) |
| assist2009 | assist2009, 3/3 | 0.000000 | 0.0000 | no regret |
| ednet | ednet, 3/3 | 0.000000 | 0.0000 | no regret |
| junyi | ednet, 3/3 | 0.000000 | 0.0000 | no regret |
| all 7 | | | 0.0012 | |

_Read: on ASSISTments 2017 EdNet beats the in-domain encoder across evaluation learners on both
splits, +0.0035 [+0.0010, +0.0061] on validation and +0.0030 [+0.0003, +0.0057] on test, 6 of 6
seeds each, and the test gap is above the 0.001 margin, so the two are not top-equivalent at learner
level either; the re-scored differences equal 12.8 seed by seed. On Algebra 2005 Junyi beats EdNet
on both splits, +0.0103 [+0.0066, +0.0141] and +0.0103 [+0.0075, +0.0132], so H-score's one wrong
seed there is an estimator error (EdNet, last of 7 there in 12.1), not gold noise. Of H-score's
0.0012, 0.0004 comes from ASSISTments 2017, 0.0005 from the Algebra 2005 seed, 0.0002 from Algebra
2006, which the evaluation learners do not separate, and 0.0001 from the Bridge 2006 tie._
### 12.13 Reversal-aware signal pipeline, first version: pairs, leave-one-target-out reversal risk and a selective rule (2026-10-09; analysis/reversal_table.py, analysis/reversal_model.py, tools/reversal_pipeline.sh, jobs 10943035 and 10943165)

Task: Prof. Hazra's reversal-aware signal pipeline (Project_idea.pdf, added 2026-10-06), with her
decisions of 2026-10-08: candidate pairs as rows, every pair of a held-out target held out together,
near-ties their own class, the benchmark tie rule for the main label, Algebra 2006 ambiguous in the
robustness label, the 7 KT targets only.

Design. One row per target, estimator seed (42, 1, 2) and pair of the 8 candidates (7 encoders and
scratch), a being the candidate H-score ranks higher: 588 rows. Label from the Track B N=3000 gold,
6 fine-tuning seeds: near_tie if the paired bootstrap interval of gold(a) - gold(b) includes zero or
|d| <= 0.001 (the benchmark rule), otherwise stable or reversal: 314 stable, 162 near-tie, 112
reversal; the robustness label marks the Algebra 2006 in-domain/Junyi pair ambiguous (3 rows).
Features, none reading the held-out target's gold or any test split: frozen (H-score and LogME at
the final layer, margins, ranks), early fine-tuning (validation AUC at epochs 1 to 3 of the
fine-tune with the estimator's seed, slopes, ranks, gaps), history (each candidate as a foreign
source on the other targets), layers (H-score at layer 3, layer agreement, skill-table reset).
Model: L2-regularized logistic regression for P(reversal), fitted on stable and reversal pairs of
the training targets, features standardized on the training fold, penalty chosen inside each fold by
an inner leave-one-target-out. Recommendation: H-score's top pick, its risk the largest predicted
risk over the pairs it heads, abstain above 0.5 (fixed before any result).

Reproduction checks: H-score's pretrained regret is 0.0012 over 21 rankings with every per-target
value equal to 12.3 and 12.12; the skill-table reset flips Algebra 2006 to Junyi on seeds 1 and 2
(12.9); the ASSISTments 2017 in-domain encoder leads at epoch 1 and trails at epoch 3 (12.8). The
two pipeline runs wrote identical logs.

Files (md5): reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, reversal_pairs_targets.tsv
88746eb17c78250bd47a75d850ef8ec0, reversal_model_report.md d6684f62a402e4b7852e673bbde4d4e8,
reversal_model_recs.tsv d7b874b710acc7a2d611e987917fc426, reversal_model_pairs.tsv
aecb1dc3263881b08269010636c3be6a.

Report as written by analysis/reversal_model.py (headings lowered one level):


#### Main analysis (benchmark label)

Pairs fitted: 314 stable, 112 reversal; near-tie pairs predicted only (162, mean predicted risk 0.3257). Penalty per held-out target: algebra2005 10.0, algebra2006 10.0, assist2009 100.0, assist2017 100.0, bridge2006 100.0, ednet 100.0, junyi 10.0.

Pair-level AUC 0.8278, Brier 0.1406; per held-out target AUC: algebra2005 0.6833, algebra2006 0.8908, assist2009 0.7857, assist2017 0.8613, bridge2006 0.9344, ednet 1.0000, junyi 0.8864.

| predicted risk | pairs | mean predicted | observed reversal rate |
|---|---|---|---|
| 0.0 to 0.2 | 239 | 0.0744 | 0.0795 |
| 0.2 to 0.4 | 69 | 0.2827 | 0.2899 |
| 0.4 to 0.6 | 45 | 0.4904 | 0.5111 |
| 0.6 to 0.8 | 47 | 0.6998 | 0.6383 |
| 0.8 to 1.0 | 26 | 0.9044 | 0.7692 |

Recommendations judged: 21 (target x estimator seed).

| rule | followed | mean regret of followed | reversals caught | false alarms | missed |
|---|---|---|---|---|---|
| always follow H-score | 21 | 0.0012 | 0 | 0 | 7 |
| follow when risk <= 0.5 | 16 | 0.0015 | 1 | 4 | 6 |

AURC (lower is better): model 0.0015, frozen margin 0.0017, random 0.0012, oracle 0.0002.

#### Robustness (Algebra 2006 pair ambiguous)

Pairs fitted: 314 stable, 109 reversal; near-tie pairs predicted only (162, mean predicted risk 0.3186). Penalty per held-out target: algebra2005 10.0, algebra2006 10.0, assist2009 100.0, assist2017 100.0, bridge2006 100.0, ednet 100.0, junyi 10.0.

Pair-level AUC 0.8326, Brier 0.1381; per held-out target AUC: algebra2005 0.6991, algebra2006 0.9146, assist2009 0.8080, assist2017 0.8549, bridge2006 0.9385, ednet 1.0000, junyi 0.8794.

| predicted risk | pairs | mean predicted | observed reversal rate |
|---|---|---|---|
| 0.0 to 0.2 | 243 | 0.0724 | 0.0782 |
| 0.2 to 0.4 | 64 | 0.2886 | 0.2812 |
| 0.4 to 0.6 | 45 | 0.4911 | 0.5111 |
| 0.6 to 0.8 | 47 | 0.6953 | 0.6596 |
| 0.8 to 1.0 | 24 | 0.9018 | 0.7500 |

Recommendations judged: 18 (target x estimator seed).

| rule | followed | mean regret of followed | reversals caught | false alarms | missed |
|---|---|---|---|---|---|
| always follow H-score | 18 | 0.0012 | 0 | 0 | 4 |
| follow when risk <= 0.5 | 15 | 0.0014 | 0 | 3 | 4 |

AURC (lower is better): model 0.0017, frozen margin 0.0018, random 0.0012, oracle 0.0002.

#### Feature groups (main label)

| features | pair AUC | Brier | AURC |
|---|---|---|---|
| all | 0.8278 | 0.1406 | 0.0015 |
| frozen only | 0.7196 | 0.1796 | 0.0009 |
| all but frozen | 0.8852 | 0.1134 | 0.0010 |
| early only | 0.8848 | 0.1185 | 0.0012 |
| all but early | 0.8025 | 0.1472 | 0.0013 |
| history only | 0.7669 | 0.1602 | 0.0016 |
| all but history | 0.8037 | 0.1469 | 0.0014 |
| layers only | 0.4978 | 0.2026 | 0.0012 |
| all but layers | 0.8543 | 0.1278 | 0.0014 |

With 7 targets and 21 recommendations every calibration and selective estimate is coarse; read the counts, not only the rates.

Files: reversal_model_pairs.tsv aecb1dc3263881b08269010636c3be6a, reversal_model_recs.tsv d7b874b710acc7a2d611e987917fc426

| target | selected (seeds 42 / 1 / 2) | reversal probability | abstained | reversed |
|---|---|---|---|---|
| algebra2005 | ednet / junyi / junyi | 0.20 / 0.01 / 0.00 | 0/3 | 1/3 |
| algebra2006 | algebra2006 / algebra2006 / algebra2006 | 0.55 / 0.08 / 0.22 | 1/3 | 3/3 |
| assist2009 | assist2009 / assist2009 / assist2009 | 0.49 / 0.35 / 0.40 | 0/3 | 0/3 |
| assist2017 | assist2017 / assist2017 / assist2017 | 0.21 / 0.19 / 0.18 | 0/3 | 3/3 |
| bridge2006 | bridge2006 / bridge2006 / bridge2006 | 0.52 / 0.38 / 0.36 | 1/3 | 0/3 |
| ednet | ednet / ednet / ednet | 0.23 / 0.21 / 0.19 | 0/3 | 0/3 |
| junyi | ednet / ednet / ednet | 0.92 / 0.76 / 0.91 | 3/3 | 0/3 |

_Read: reversals between candidate pairs are predictable out of target (pair AUC 0.8278; calibration
close in the lower bins and overconfident in the top one, 0.9044 predicted against 0.7692 observed).
The recommendation rule does not yet help: abstaining above 0.5 follows 16 of 21 recommendations
with mean regret 0.0015, against 0.0012 for always following H-score, catching 1 reversal (Algebra
2006, seed 42) with 4 false alarms; it follows all three ASSISTments 2017 recommendations, which
reverse, and abstains on all three Junyi recommendations, whose EdNet pick is right. Its AURC
(0.0015) is above random (0.0012), while the frozen features alone give 0.0009. Early fine-tuning is
the strongest group for pairs (AUC 0.8848 alone) and the layer group carries no signal (0.4978
alone). With 7 targets and 21 recommendations every estimate here is coarse. Nothing was tuned after
these results were seen; changing the model to fit them would be research-history leakage in the
sense of the project constraints._
### 12.14 Reversal-aware signal pipeline, version 2: the H-score recommendation as the target (analysis/reversal_model_v2.py, design frozen in commit ccd1655 before its first run, job 11042633)

Task: Prof. Hazra's feedback on 12.13. Rows are only the pairs headed by H-score's pick, 7
alternatives per recommendation (147 rows; 123 stable, 13 near-tie, 11 reversal on the main label);
the target is whether the alternative overtakes the pick after fine-tuning; the pairwise risks are
combined by noisy-OR into a recommendation-level risk (the largest pairwise risk reported beside
it); features are frozen, early fine-tuning and history, without the layer group (early fine-tuning
alone as a variant); the all-pairs model of 12.13, and the same model with version 2's features, are
the baselines. Leave-one-target-out throughout; the penalty and the threshold are chosen inside each
fold from the training targets' out-of-fold predictions (the threshold by Youden's J), and a fixed
0.5 is reported beside it. Primary, fixed before the run: the head-pair model with frozen, early and
history features, noisy-OR risk and the fold-chosen threshold.

Reproduction check: the 12.13 all-pairs model, scored by its own rule (largest pairwise risk,
threshold 0.5), follows 16 of 21 recommendations, catches 1 of 7 reversals with 4 false alarms,
selective regret 0.0015, as in 12.13.

Files (md5): reversal_model_v2.py 47d206c63749bdc2eb0cee6fdda62d7b, reversal_model_v2_report.md
f145e45fee795193ad885100af7295be, reversal_model_v2_recs.tsv 1f8d84f8a598452c4ba74404526b2438,
reversal_model_v2_pairs.tsv 34fff18c059bab71fc1c6ce29ab3bd34.

Report as written by analysis/reversal_model_v2.py (headings lowered one level):


Primary (fixed before results): head: frozen + early + history, noisy-OR risk, fold-chosen threshold.

#### Main label

Recommendations judged: 21, of which 7 reversed. Always following H-score: mean regret 0.0012 (also the AURC of a random order); frozen margin AURC 0.0017.

| model | risk | threshold | followed | caught | false alarms | selective regret | AURC | Brier |
|---|---|---|---|---|---|---|---|---|
| head: frozen + early + history | noisy-or | fold-chosen | 9/21 | 0/7 | 12 | 0.0027 | 0.0027 | 0.3294 |
| head: frozen + early + history | noisy-or | fixed 0.5 | 15/21 | 0/7 | 6 | 0.0017 | 0.0027 | 0.3294 |
| head: frozen + early + history | max | fold-chosen | 6/21 | 3/7 | 12 | 0.0026 | 0.0027 | 0.3059 |
| head: frozen + early + history | max | fixed 0.5 | 21/21 | 0/7 | 0 | 0.0012 | 0.0027 | 0.3059 |
| head: early only | noisy-or | fold-chosen | 14/21 | 0/7 | 7 | 0.0019 | 0.0028 | 0.3503 |
| head: early only | noisy-or | fixed 0.5 | 13/21 | 0/7 | 8 | 0.0020 | 0.0028 | 0.3503 |
| head: early only | max | fold-chosen | 19/21 | 0/7 | 2 | 0.0014 | 0.0031 | 0.3381 |
| head: early only | max | fixed 0.5 | 20/21 | 0/7 | 1 | 0.0013 | 0.0031 | 0.3381 |
| all pairs: version 1 (12.13) | noisy-or | fold-chosen | 3/21 | 6/7 | 12 | 0.0034 | 0.0016 | 0.4285 |
| all pairs: version 1 (12.13) | noisy-or | fixed 0.5 | 7/21 | 4/7 | 10 | 0.0020 | 0.0016 | 0.4285 |
| all pairs: version 1 (12.13) | max | fold-chosen | 2/21 | 7/7 | 12 | 0.0000 | 0.0015 | 0.3665 |
| all pairs: version 1 (12.13) | max | fixed 0.5 | 16/21 | 1/7 | 4 | 0.0015 | 0.0015 | 0.3665 |
| all pairs: version 2 features | noisy-or | fold-chosen | 3/21 | 6/7 | 12 | 0.0034 | 0.0016 | 0.3815 |
| all pairs: version 2 features | noisy-or | fixed 0.5 | 9/21 | 3/7 | 9 | 0.0017 | 0.0016 | 0.3815 |
| all pairs: version 2 features | max | fold-chosen | 2/21 | 7/7 | 12 | 0.0000 | 0.0014 | 0.3261 |
| all pairs: version 2 features | max | fixed 0.5 | 16/21 | 0/7 | 5 | 0.0016 | 0.0014 | 0.3261 |

Primary model, fold-chosen thresholds (noisy-OR): algebra2005 0.0699, algebra2006 1.0000, assist2009 0.2088, assist2017 1.0000, bridge2006 0.2150, ednet 0.2098, junyi 0.2238; penalties: algebra2005 1.0, algebra2006 100.0, assist2009 100.0, assist2017 100.0, bridge2006 100.0, ednet 100.0, junyi 100.0.

| primary, noisy-OR risk | recommendations | mean predicted | observed reversal rate |
|---|---|---|---|
| 0.00 to 0.25 | 3 | 0.0076 | 0.3333 |
| 0.25 to 0.50 | 12 | 0.4203 | 0.5000 |
| 0.50 to 0.75 | 6 | 0.5828 | 0.0000 |
| 0.75 to 1.00 | 0 | nan | nan |

| target | seed | selected | noisy-OR risk | fold threshold | abstain | reversed |
|---|---|---|---|---|---|---|
| algebra2005 | 1 | src:junyi | 0.0028 | 0.0699 | 0 | 0 |
| algebra2005 | 2 | src:junyi | 0.0188 | 0.0699 | 0 | 0 |
| algebra2005 | 42 | src:ednet | 0.0011 | 0.0699 | 0 | 1 |
| algebra2006 | 1 | src:algebra2006 | 0.2855 | 1.0000 | 0 | 1 |
| algebra2006 | 2 | src:algebra2006 | 0.3339 | 1.0000 | 0 | 1 |
| algebra2006 | 42 | src:algebra2006 | 0.3232 | 1.0000 | 0 | 1 |
| assist2009 | 1 | src:assist2009 | 0.6407 | 0.2088 | 1 | 0 |
| assist2009 | 2 | src:assist2009 | 0.6075 | 0.2088 | 1 | 0 |
| assist2009 | 42 | src:assist2009 | 0.5734 | 0.2088 | 1 | 0 |
| assist2017 | 1 | src:assist2017 | 0.4245 | 1.0000 | 0 | 1 |
| assist2017 | 2 | src:assist2017 | 0.3940 | 1.0000 | 0 | 1 |
| assist2017 | 42 | src:assist2017 | 0.3932 | 1.0000 | 0 | 1 |
| bridge2006 | 1 | src:bridge2006 | 0.4673 | 0.2150 | 1 | 0 |
| bridge2006 | 2 | src:bridge2006 | 0.4773 | 0.2150 | 1 | 0 |
| bridge2006 | 42 | src:bridge2006 | 0.4731 | 0.2150 | 1 | 0 |
| ednet | 1 | src:ednet | 0.4970 | 0.2098 | 1 | 0 |
| ednet | 2 | src:ednet | 0.4756 | 0.2098 | 1 | 0 |
| ednet | 42 | src:ednet | 0.4991 | 0.2098 | 1 | 0 |
| junyi | 1 | src:ednet | 0.5180 | 0.2238 | 1 | 0 |
| junyi | 2 | src:ednet | 0.5468 | 0.2238 | 1 | 0 |
| junyi | 42 | src:ednet | 0.6106 | 0.2238 | 1 | 0 |

#### Robustness label (Algebra 2006 pair ambiguous)

Recommendations judged: 18, of which 4 reversed. Always following H-score: mean regret 0.0012 (also the AURC of a random order); frozen margin AURC 0.0018.

| model | risk | threshold | followed | caught | false alarms | selective regret | AURC | Brier |
|---|---|---|---|---|---|---|---|---|
| head: frozen + early + history | noisy-or | fold-chosen | 18/18 | 0/4 | 0 | 0.0012 | 0.0024 | 0.4188 |
| head: frozen + early + history | noisy-or | fixed 0.5 | 15/18 | 0/4 | 3 | 0.0014 | 0.0024 | 0.4188 |
| head: frozen + early + history | max | fold-chosen | 18/18 | 0/4 | 0 | 0.0012 | 0.0024 | 0.3137 |
| head: frozen + early + history | max | fixed 0.5 | 16/18 | 0/4 | 2 | 0.0013 | 0.0024 | 0.3137 |
| head: early only | noisy-or | fold-chosen | 18/18 | 0/4 | 0 | 0.0012 | 0.0024 | 0.3249 |
| head: early only | noisy-or | fixed 0.5 | 18/18 | 0/4 | 0 | 0.0012 | 0.0024 | 0.3249 |
| head: early only | max | fold-chosen | 18/18 | 0/4 | 0 | 0.0012 | 0.0024 | 0.2270 |
| head: early only | max | fixed 0.5 | 18/18 | 0/4 | 0 | 0.0012 | 0.0024 | 0.2270 |
| all pairs: version 1 (12.13) | noisy-or | fold-chosen | 3/18 | 3/4 | 12 | 0.0034 | 0.0016 | 0.3844 |
| all pairs: version 1 (12.13) | noisy-or | fixed 0.5 | 7/18 | 2/4 | 9 | 0.0019 | 0.0016 | 0.3844 |
| all pairs: version 1 (12.13) | max | fold-chosen | 2/18 | 4/4 | 12 | 0.0000 | 0.0017 | 0.3220 |
| all pairs: version 1 (12.13) | max | fixed 0.5 | 15/18 | 0/4 | 3 | 0.0014 | 0.0017 | 0.3220 |
| all pairs: version 2 features | noisy-or | fold-chosen | 2/18 | 4/4 | 12 | 0.0000 | 0.0015 | 0.3307 |
| all pairs: version 2 features | noisy-or | fixed 0.5 | 7/18 | 3/4 | 8 | 0.0015 | 0.0015 | 0.3307 |
| all pairs: version 2 features | max | fold-chosen | 2/18 | 4/4 | 12 | 0.0000 | 0.0012 | 0.2788 |
| all pairs: version 2 features | max | fixed 0.5 | 15/18 | 0/4 | 3 | 0.0014 | 0.0012 | 0.2788 |

Primary model, fold-chosen thresholds (noisy-OR): algebra2005 1.0000, algebra2006 1.0000, assist2009 1.0000, assist2017 1.0000, bridge2006 1.0000, ednet 1.0000, junyi 1.0000; penalties: algebra2005 0.01, algebra2006 100.0, assist2009 100.0, assist2017 0.01, bridge2006 100.0, ednet 100.0, junyi 100.0.

| primary, noisy-OR risk | recommendations | mean predicted | observed reversal rate |
|---|---|---|---|
| 0.00 to 0.25 | 4 | 0.0001 | 1.0000 |
| 0.25 to 0.50 | 11 | 0.3939 | 0.0000 |
| 0.50 to 0.75 | 1 | 0.5136 | 0.0000 |
| 0.75 to 1.00 | 2 | 0.8721 | 0.0000 |

| target | seed | selected | noisy-OR risk | fold threshold | abstain | reversed |
|---|---|---|---|---|---|---|
| algebra2005 | 1 | src:junyi | 0.7736 | 1.0000 | 0 | 0 |
| algebra2005 | 2 | src:junyi | 0.9705 | 1.0000 | 0 | 0 |
| algebra2005 | 42 | src:ednet | 0.0002 | 1.0000 | 0 | 1 |
| algebra2006 | 1 | src:algebra2006 | 0.2855 | 1.0000 | 0 | 0 (ambiguous) |
| algebra2006 | 2 | src:algebra2006 | 0.3339 | 1.0000 | 0 | 0 (ambiguous) |
| algebra2006 | 42 | src:algebra2006 | 0.3232 | 1.0000 | 0 | 0 (ambiguous) |
| assist2009 | 1 | src:assist2009 | 0.4512 | 1.0000 | 0 | 0 |
| assist2009 | 2 | src:assist2009 | 0.4167 | 1.0000 | 0 | 0 |
| assist2009 | 42 | src:assist2009 | 0.3910 | 1.0000 | 0 | 0 |
| assist2017 | 1 | src:assist2017 | 0.0000 | 1.0000 | 0 | 1 |
| assist2017 | 2 | src:assist2017 | 0.0000 | 1.0000 | 0 | 1 |
| assist2017 | 42 | src:assist2017 | 0.0000 | 1.0000 | 0 | 1 |
| bridge2006 | 1 | src:bridge2006 | 0.3127 | 1.0000 | 0 | 0 |
| bridge2006 | 2 | src:bridge2006 | 0.3205 | 1.0000 | 0 | 0 |
| bridge2006 | 42 | src:bridge2006 | 0.3138 | 1.0000 | 0 | 0 |
| ednet | 1 | src:ednet | 0.4220 | 1.0000 | 0 | 0 |
| ednet | 2 | src:ednet | 0.4053 | 1.0000 | 0 | 0 |
| ednet | 42 | src:ednet | 0.4212 | 1.0000 | 0 | 0 |
| junyi | 1 | src:ednet | 0.4310 | 1.0000 | 0 | 0 |
| junyi | 2 | src:ednet | 0.4473 | 1.0000 | 0 | 0 |
| junyi | 42 | src:ednet | 0.5136 | 1.0000 | 0 | 0 |

With 7 targets and 21 recommendations every estimate here is coarse.

Files: reversal_model_v2_recs.tsv 1f8d84f8a598452c4ba74404526b2438, reversal_model_v2_pairs.tsv 34fff18c059bab71fc1c6ce29ab3bd34

_Read: aligning the target with the recommendation did not improve the decision. The primary rule
follows 9 of 21 recommendations, catches 0 of 7 reversals and raises 12 false alarms; the
recommendations it follows have mean regret 0.0027, against 0.0012 for always following H-score, and
its AURC (0.0027) is above the 0.0012 of a random order. Its held-out risks run against the outcome:
as a detector of reversed recommendations their AUC is 0.12 (7 reversed, 14 not). The penalty sits
at the top of the grid in 6 of 7 folds, and the folds that hold out ASSISTments 2017 and Algebra
2006 choose a threshold of 1.0 (follow everything), so those reversals are missed by construction.
On the robustness label the primary rule follows all 18 recommendations, which is always following
H-score. The reversed recommendations come from three events (ASSISTments 2017 on three seeds,
Algebra 2006 on three, Algebra 2005 on one), so holding out a target removes its event entirely, and
the remaining events do not carry a signal that transfers across targets. With 7 targets this is a
sample-size limit as much as a modelling result. Nothing was tuned after the run._
### 12.15 Option 1: the recommendation-level test on the NLP benchmark (analysis/nlp_option1_eval.py, job 11261879; design docs/option1_nlp_design.md)

Task: Prof. Hazra approved 210 early fine-tunes (7 encoders x 5 tasks x 2 poolings x 3 estimator
seeds, 3 epochs each on the estimators' own 10,000-example samples, scripts/task4_early_ft.py),
starting with a 5-run timing and protocol check, and asked for the fixed epoch-3 rule to be kept
fixed for a test on new data. Labels are the head pairs of step A (published tuned gold, Task 4 tie
rule): 30 recommendations, 20 reversed, from 4 of 5 tasks. Evaluation is leave-one-task-out, both
poolings of a task held out together.

Timeline of the design. The rule was fixed on 2026-10-13 (analysis/fixed_rule_eval.py), before any
NLP early fine-tune existed. The design file was delivered before the 5-run check and committed in
359b78d after the check and after the full set had been submitted, before any output of the full set
was read; its first 4,266 bytes are the delivered version and its last section records this. The
check ran one encoder per task, so it could not show whether H-score's pick led at epoch 3.

Files (md5): option1_nlp_design.md 198ce6a6ecede9a26db35adf0cce6059, nlp_option1_eval.py
76f268952cc363be25271e4df738b5d7, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579,
nlp_head_recs.tsv e533ea40073f9ff4926af3194570008c, nlp_option1_report.md
011c052c9166199daa417efe0a6cf173, nlp_option1_recs.tsv 8a146de30d1cc103d8df324f983d99cb.

Report as written by analysis/nlp_option1_eval.py (headings lowered one level):


Early fine-tunes: 210 runs, all present, 3 epochs, V100-SXM2, identical training and validation rows across encoders; 7.6 GPU-hours in total. Recommendations: 30 (5 tasks x 2 poolings x 3 seeds), 20 reversed.

#### Primary comparison (epoch 3)

| method | followed | caught | false alarms | selective regret (points) |
|---|---|---|---|---|
| always follow H-score | 30/30 | 0/20 | 0 | 2.6967 |
| fixed epoch-3 rule | 8/30 | 18/20 | 4 | 0.5375 |
| learned head-pair, fold-chosen threshold | 24/30 | 3/20 | 3 | 2.5083 |
| learned head-pair, threshold 0.5 | 6/30 | 14/20 | 10 | 1.3850 |

Best-average rule (never abstains): mean regret 1.3670 points over the 10 settings (reproduces RESULTS.md 13.1). AURC: learned 2.5323, frozen margin 3.7104, random 2.6967. Learned model Brier 0.4830.

| learned risk (epoch 3) | recommendations | mean predicted | observed reversal rate |
|---|---|---|---|
| 0.00 to 0.25 | 5 | 0.0410 | 1.0000 |
| 0.25 to 0.50 | 1 | 0.4552 | 1.0000 |
| 0.50 to 0.75 | 0 | nan | nan |
| 0.75 to 1.00 | 24 | 0.9560 | 0.5833 |

#### Epochs 1 to 3: the minimum useful budget

| epochs | GPU-minutes per recommendation | rule followed | rule caught | rule false alarms | rule selective regret | learned followed | learned caught | learned false alarms | learned selective regret | learned AURC |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 5.1 | 7/30 | 19/20 | 4 | 0.3071 | 24/30 | 3/20 | 3 | 2.5083 | 2.8069 |
| 2 | 10.2 | 5/30 | 18/20 | 7 | 2.7600 | 24/30 | 3/20 | 3 | 2.5083 | 2.6976 |
| 3 | 15.2 | 8/30 | 18/20 | 4 | 0.5375 | 24/30 | 3/20 | 3 | 2.5083 | 2.5323 |

#### Per held-out task (epoch 3)

| task | recommendations | reversed | rule abstains | rule caught | learned abstains | learned caught |
|---|---|---|---|---|---|---|
| agnews | 6 | 6 | 4 | 4 | 0 | 0 |
| mnli | 6 | 5 | 5 | 5 | 0 | 0 |
| qnli | 6 | 6 | 6 | 6 | 0 | 0 |
| rte | 6 | 3 | 6 | 3 | 6 | 3 |
| airline | 6 | 0 | 1 | 0 | 0 | 0 |

Without Airline (24 recommendations): the epoch-3 rule follows 3, catches 18 of 20 with 3 false alarms, selective regret 1.4333, against 3.3708 for always following H-score.

With 5 tasks and 30 recommendations every estimate here is coarse.

Files: nlp_option1_recs.tsv 8a146de30d1cc103d8df324f983d99cb

_Read: the fixed epoch-3 rule, set before these data existed, flags 18 of the 20 reversed
recommendations and 4 of the 10 that hold (Airline once, RTE on all three first-token rankings); it
follows 8 of 30, and those have mean regret 0.5375 points against 2.6967 for always following
H-score. The two reversals it follows are AG News with mean pooling (seeds 1 and 42, regret 2.15
points each). Its coverage is low: 22 of 30 recommendations fall back to full fine-tuning. The
learned head-pair model does not beat the rule: at its fold-chosen thresholds it abstains only on
RTE, so it catches 3 of 20, and the same decisions come out at every budget; its calibration is poor
(5 recommendations given a risk near 0.04 were all reversed). On budget, the rule at epoch 1 flags
19 of 20 with 4 false alarms at 5.1 GPU-minutes per recommendation, against 15.2 at epoch 3; epoch 2
is worse (18 of 20, 7 false alarms), so these counts do not order the budgets reliably. The cost of
fine-tuning all 7 encoders in full was not measured here, so the saving is not quantified. With 5
tasks and 30 recommendations every estimate is coarse._
### 12.16 Option 1 supplement: intervals, calibration, budget agreement and compute (analysis/nlp_option1_supplement.py, job 11263574; added after the 12.15 results, describing the same decisions)

Files (md5): nlp_option1_supplement.py b6de6a5e5859dfe02fb9b5df9cdc182c, nlp_option1_recs.tsv
8a146de30d1cc103d8df324f983d99cb, nlp_option1_supplement_report.md d404e124397cd141a82c431874bb0df7,
nlp_option1_supplement.tsv 58b7229abe69d88bb0dea920e77e7c93.

Report as written by analysis/nlp_option1_supplement.py:


Added after the 12.15 results were seen; it describes the same decisions and changes no rule, threshold or model. Intervals: Wilson 95% for counts, task-cluster bootstrap for selective regret (5 tasks, so the intervals are wide).

| method | epochs | caught [95% CI] | false alarms [95% CI] | followed | selective regret [95% CI] | GPU-minutes per recommendation |
|---|---|---|---|---|---|---|
| fixed rule | 1 | 19/20 [76%, 99%] | 4/10 [17%, 69%] | 7/30 | 0.31 [0.00, 2.15] | 5.1 |
| fixed rule | 2 | 18/20 [70%, 97%] | 7/10 [40%, 89%] | 5/30 | 2.76 [0.00, 6.90] | 10.2 |
| fixed rule | 3 | 18/20 [70%, 97%] | 4/10 [17%, 69%] | 8/30 | 0.54 [0.00, 2.15] | 15.2 |
| learned head-pair | 1 | 3/20 [5%, 36%] | 3/10 [11%, 60%] | 24/30 | 2.51 [0.46, 4.49] | 5.1 |
| learned head-pair | 2 | 3/20 [5%, 36%] | 3/10 [11%, 60%] | 24/30 | 2.51 [0.46, 4.49] | 10.2 |
| learned head-pair | 3 | 3/20 [5%, 36%] | 3/10 [11%, 60%] | 24/30 | 2.51 [0.46, 4.49] | 15.2 |

Always following H-score: regret 2.70 points [1.11, 4.15] over all 30 recommendations.

Rule calibration (observed reversal rate):

| epochs | among flagged | among followed |
|---|---|---|
| 1 | 19/23 (83%) | 1/7 (14%) |
| 2 | 18/25 (72%) | 2/5 (40%) |
| 3 | 18/22 (82%) | 2/8 (25%) |

Rule decisions agree between epoch 1 and epoch 3 on 29 of 30 recommendations, between epoch 2 and epoch 3 on 23 of 30.

Compute per recommendation (GPU-minutes, 7 encoders):

| budget | GPU-minutes | share of one full-data epoch |
|---|---|---|
| early, 1 epoch on the 10,000-example sample | 5.1 | 7% |
| early, 2 epochs on the 10,000-example sample | 10.2 | 14% |
| early, 3 epochs on the 10,000-example sample | 15.2 | 21% |
| full fine-tuning, one epoch over the full training split (lower bound) | 72.5 | 100% |

Training-split sizes: agnews 120,000, mnli 392,702, qnli 104,743, rte 2,490, airline 10,248. The full-data figure scales the measured training time per example; the published fine-tunes ran several epochs with early stopping, so it understates their cost.

Files: nlp_option1_supplement.tsv 58b7229abe69d88bb0dea920e77e7c93

_Read: as a detector the fixed rule is strong on these data. At epoch 3 it flags 18 of 20 wrong
recommendations (95% interval 70% to 97%); 82% of the recommendations it flags are wrong, against
25% of those it follows; and those it follows have regret 0.54 points (task-cluster interval 0.00 to
2.15) against 2.70 (1.11 to 4.15) for always following H-score. Its weaknesses are the false-alarm
rate, 4 of 10 correct recommendations (17% to 69%), and coverage, 8 of 30. Epoch 1 makes the same
decision as epoch 3 on 29 of 30 recommendations at a third of the cost (5.1 against 15.2 GPU-minutes
per recommendation, 7% and 21% of one epoch of full fine-tuning over the full training splits, a
lower bound because the authors' tuned setting allows up to 50 epochs with early stopping); epoch 2
agrees on only 23, so the budgets are not ordered by the counts alone. The learned head-pair model
catches 3 of 20 (5% to 36%) at every budget. Five tasks make every interval wide._
### 12.17 Frozen state before phase 2, and the fixed rule on StudentBERT at one and three epochs

Freeze. Sections 12.13 to 12.16 are frozen together with the write-up
docs/pipeline_results_20261020.md and its checksum manifest, and the repository is tagged
pipeline-results-20261020 (commit bcb20aa, 2026-10-20). Later results go into new sections. The rule
carried into phase 2 is the same check after one epoch: flag H-score's recommendation when its pick
is not the validation leader after one epoch of fine-tuning (docs/phase2_complete_rule_design.md and
docs/phase2_amendment1.md).

Files (md5): fixed_rule_eval.py 94fc5f277d758c6b64fc8ebd5e169de2, reversal_pairs.tsv
8f57558d142869b3e34a35ad18d095f7, fixed_rule_report.md 9c9d0608a9c5f75e205b6f9e92aa34d3,
fixed_rule_recs.tsv f2373c453120d3301a724410ccaa3706, fixed_rule_e1_report.md
67e44aacb5ef638cad2a7b19c412c9fb, fixed_rule_e1_recs.tsv bae76c73c9558791b4e67c91d604f19f,
pipeline_results_20261020.md 68f5ec603cd8e523974b621282e3d569, phase2_complete_rule_design.md
254538daf4b91503fe1cfe767f32ce0f, phase2_amendment1.md ce8e827bfe9ffee6a074b498915c29cc.

The fixed rule on StudentBERT at epoch 3 (analysis/fixed_rule_eval.py, as fixed on 2026-10-13):


Rule: abstain when H-score's pick is not the validation leader at epoch 3 of the fine-tune with the estimator's seed; otherwise follow H-score. Nothing is fitted.

#### Main label

| rule | followed | caught | false alarms | selective regret |
|---|---|---|---|---|
| always follow H-score | 21/21 | 0/7 | 0 | 0.0012 |
| fixed epoch-3 rule | 12/21 | 6/7 | 3 | 0.0009 |

| target | seed | selected | epoch-3 leader | abstain | reversed |
|---|---|---|---|---|---|
| algebra2005 | 1 | src:junyi | 1 | 0 | 0 |
| algebra2005 | 2 | src:junyi | 1 | 0 | 0 |
| algebra2005 | 42 | src:ednet | 1 | 0 | 1 |
| algebra2006 | 1 | src:algebra2006 | 0 | 1 | 1 |
| algebra2006 | 2 | src:algebra2006 | 0 | 1 | 1 |
| algebra2006 | 42 | src:algebra2006 | 0 | 1 | 1 |
| assist2009 | 1 | src:assist2009 | 1 | 0 | 0 |
| assist2009 | 2 | src:assist2009 | 1 | 0 | 0 |
| assist2009 | 42 | src:assist2009 | 0 | 1 | 0 |
| assist2017 | 1 | src:assist2017 | 0 | 1 | 1 |
| assist2017 | 2 | src:assist2017 | 0 | 1 | 1 |
| assist2017 | 42 | src:assist2017 | 0 | 1 | 1 |
| bridge2006 | 1 | src:bridge2006 | 0 | 1 | 0 |
| bridge2006 | 2 | src:bridge2006 | 1 | 0 | 0 |
| bridge2006 | 42 | src:bridge2006 | 0 | 1 | 0 |
| ednet | 1 | src:ednet | 1 | 0 | 0 |
| ednet | 2 | src:ednet | 1 | 0 | 0 |
| ednet | 42 | src:ednet | 1 | 0 | 0 |
| junyi | 1 | src:ednet | 1 | 0 | 0 |
| junyi | 2 | src:ednet | 1 | 0 | 0 |
| junyi | 42 | src:ednet | 1 | 0 | 0 |

#### Robustness label (Algebra 2006 pair ambiguous)

| rule | followed | caught | false alarms | selective regret |
|---|---|---|---|---|
| always follow H-score | 18/18 | 0/4 | 0 | 0.0012 |
| fixed epoch-3 rule | 12/18 | 3/4 | 3 | 0.0009 |

| target | seed | selected | epoch-3 leader | abstain | reversed |
|---|---|---|---|---|---|
| algebra2005 | 1 | src:junyi | 1 | 0 | 0 |
| algebra2005 | 2 | src:junyi | 1 | 0 | 0 |
| algebra2005 | 42 | src:ednet | 1 | 0 | 1 |
| algebra2006 | 1 | src:algebra2006 | 0 | 1 | 0 (ambiguous) |
| algebra2006 | 2 | src:algebra2006 | 0 | 1 | 0 (ambiguous) |
| algebra2006 | 42 | src:algebra2006 | 0 | 1 | 0 (ambiguous) |
| assist2009 | 1 | src:assist2009 | 1 | 0 | 0 |
| assist2009 | 2 | src:assist2009 | 1 | 0 | 0 |
| assist2009 | 42 | src:assist2009 | 0 | 1 | 0 |
| assist2017 | 1 | src:assist2017 | 0 | 1 | 1 |
| assist2017 | 2 | src:assist2017 | 0 | 1 | 1 |
| assist2017 | 42 | src:assist2017 | 0 | 1 | 1 |
| bridge2006 | 1 | src:bridge2006 | 0 | 1 | 0 |
| bridge2006 | 2 | src:bridge2006 | 1 | 0 | 0 |
| bridge2006 | 42 | src:bridge2006 | 0 | 1 | 0 |
| ednet | 1 | src:ednet | 1 | 0 | 0 |
| ednet | 2 | src:ednet | 1 | 0 | 0 |
| ednet | 42 | src:ednet | 1 | 0 | 0 |
| junyi | 1 | src:ednet | 1 | 0 | 0 |
| junyi | 2 | src:ednet | 1 | 0 | 0 |
| junyi | 42 | src:ednet | 1 | 0 | 0 |

Retrospective: the rule was suggested by diagnostic D8 (RESULTS.md 12.8) on these same targets, so this is development evidence, not a held-out test.

Files: fixed_rule_recs.tsv f2373c453120d3301a724410ccaa3706

The same rule at epoch 1 (analysis/fixed_rule_eval.py --epoch 1):


Rule: abstain when H-score's pick is not the validation leader at epoch 1 of the fine-tune with the estimator's seed; otherwise follow H-score. Nothing is fitted.

#### Main label

| rule | followed | caught | false alarms | selective regret |
|---|---|---|---|---|
| always follow H-score | 21/21 | 0/7 | 0 | 0.0012 |
| fixed epoch-1 rule | 17/21 | 1/7 | 3 | 0.0009 |

| target | seed | selected | epoch-1 leader | abstain | reversed |
|---|---|---|---|---|---|
| algebra2005 | 1 | src:junyi | 0 | 1 | 0 |
| algebra2005 | 2 | src:junyi | 1 | 0 | 0 |
| algebra2005 | 42 | src:ednet | 0 | 1 | 1 |
| algebra2006 | 1 | src:algebra2006 | 1 | 0 | 1 |
| algebra2006 | 2 | src:algebra2006 | 1 | 0 | 1 |
| algebra2006 | 42 | src:algebra2006 | 1 | 0 | 1 |
| assist2009 | 1 | src:assist2009 | 0 | 1 | 0 |
| assist2009 | 2 | src:assist2009 | 1 | 0 | 0 |
| assist2009 | 42 | src:assist2009 | 1 | 0 | 0 |
| assist2017 | 1 | src:assist2017 | 1 | 0 | 1 |
| assist2017 | 2 | src:assist2017 | 1 | 0 | 1 |
| assist2017 | 42 | src:assist2017 | 1 | 0 | 1 |
| bridge2006 | 1 | src:bridge2006 | 1 | 0 | 0 |
| bridge2006 | 2 | src:bridge2006 | 1 | 0 | 0 |
| bridge2006 | 42 | src:bridge2006 | 1 | 0 | 0 |
| ednet | 1 | src:ednet | 1 | 0 | 0 |
| ednet | 2 | src:ednet | 1 | 0 | 0 |
| ednet | 42 | src:ednet | 1 | 0 | 0 |
| junyi | 1 | src:ednet | 1 | 0 | 0 |
| junyi | 2 | src:ednet | 1 | 0 | 0 |
| junyi | 42 | src:ednet | 0 | 1 | 0 |

#### Robustness label (Algebra 2006 pair ambiguous)

| rule | followed | caught | false alarms | selective regret |
|---|---|---|---|---|
| always follow H-score | 18/18 | 0/4 | 0 | 0.0012 |
| fixed epoch-1 rule | 14/18 | 1/4 | 3 | 0.0007 |

| target | seed | selected | epoch-1 leader | abstain | reversed |
|---|---|---|---|---|---|
| algebra2005 | 1 | src:junyi | 0 | 1 | 0 |
| algebra2005 | 2 | src:junyi | 1 | 0 | 0 |
| algebra2005 | 42 | src:ednet | 0 | 1 | 1 |
| algebra2006 | 1 | src:algebra2006 | 1 | 0 | 0 (ambiguous) |
| algebra2006 | 2 | src:algebra2006 | 1 | 0 | 0 (ambiguous) |
| algebra2006 | 42 | src:algebra2006 | 1 | 0 | 0 (ambiguous) |
| assist2009 | 1 | src:assist2009 | 0 | 1 | 0 |
| assist2009 | 2 | src:assist2009 | 1 | 0 | 0 |
| assist2009 | 42 | src:assist2009 | 1 | 0 | 0 |
| assist2017 | 1 | src:assist2017 | 1 | 0 | 1 |
| assist2017 | 2 | src:assist2017 | 1 | 0 | 1 |
| assist2017 | 42 | src:assist2017 | 1 | 0 | 1 |
| bridge2006 | 1 | src:bridge2006 | 1 | 0 | 0 |
| bridge2006 | 2 | src:bridge2006 | 1 | 0 | 0 |
| bridge2006 | 42 | src:bridge2006 | 1 | 0 | 0 |
| ednet | 1 | src:ednet | 1 | 0 | 0 |
| ednet | 2 | src:ednet | 1 | 0 | 0 |
| ednet | 42 | src:ednet | 1 | 0 | 0 |
| junyi | 1 | src:ednet | 1 | 0 | 0 |
| junyi | 2 | src:ednet | 1 | 0 | 0 |
| junyi | 42 | src:ednet | 0 | 1 | 0 |

Retrospective: the rule was suggested by diagnostic D8 (RESULTS.md 12.8) on these same targets, so this is development evidence, not a held-out test.

Files: fixed_rule_e1_recs.tsv bae76c73c9558791b4e67c91d604f19f

_Read: both rows are retrospective, because the rule was suggested by diagnostic D8 on these
targets. At epoch 3 the rule catches 6 of 7 reversed StudentBERT recommendations with 3 false
alarms; at epoch 1 it catches 1 of 7 (Algebra 2005, seed 42), also with 3 false alarms, because the
in-domain picks of ASSISTments 2017 and Algebra 2006 lead after one epoch on every seed and are
overtaken later. On the NLP benchmark one epoch matches three (12.16: 19 of 20 caught at epoch 1, 18
of 20 at epoch 3). So the one-epoch budget is supported on NLP but not on StudentBERT, and the
budget may depend on the domain._
### 12.18 Phase 2: the full framework on fresh seeds (analysis/phase2_eval.py, job 11271624; design docs/phase2_complete_rule_design.md and docs/phase2_amendment1.md, both committed before the fresh fine-tunes were read)

Task: Prof. Hazra's phase 2 list. Fresh estimator seeds 3, 4 and 5 (new samples on AG News, MNLI and
QNLI; Airline's samples overlap almost entirely with the old ones and RTE's are identical, so only
their fine-tuning randomness is new): new frozen features and scores, 30 fresh H-score
recommendations (18 overtaken after fine-tuning, from 4 of 5 tasks) and 210 early fine-tunes of 3
epochs. The full framework keeps H-score's pick unless the epoch-k leader's validation accuracy
exceeds it by more than 1.96 x sqrt(2 p (1 - p) / n); with a strict check it would equal the early
leader alone, which is reported as the ablation without H-score. Primary, fixed before the run: the
full framework at epoch 1 against H-score alone on mean regret. Four jobs ran twice after scheduler
errors on explorer-02; each of the 210 outputs is one complete run, checked by the evaluation.

Files (md5): phase2_complete_rule_design.md 254538daf4b91503fe1cfe767f32ce0f, phase2_amendment1.md
ce8e827bfe9ffee6a074b498915c29cc, phase2_eval.py d0ecd67479378b4d3dcbf3457253f5dc,
phase2_supplement.py bf1756e7072fd077aad769a4f452b50c, p2_head_report.md
62702fa6156404a02f6d5f34cf856d1d, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1,
p2_head_recs.tsv a776f71b11a673d815dc6f486e4eb668, p2_eval_report.md
205f72d95e20cf2208a51428175a2e86, p2_eval_choices.tsv 21df978b07059d31198046609f88e1d0,
p2_supplement_report.md fb051bca22405d4d505d06b46f2b695d.

Report as written by analysis/phase2_eval.py:


30 fresh recommendations (seeds 3, 4, 5), 18 with H-score's pick overtaken. Early fine-tunes: 210 runs, all present, 3 epochs, V100-SXM2, identical rows across encoders; 7.6 GPU-hours. Regret in published fine-tuned points.

#### All five tasks

| method | top-1 | tied with best | mean regret [95% CI] | reversal recovery | false corrections | harmless switches | wins/ties/losses vs H-score |
|---|---|---|---|---|---|---|---|
| H-score alone | 12/30 | 12/30 | 2.37 [0.97, 3.56] | 0/18 [0%, 18%] | 0/12 [0%, 24%] | 0 | 0/30/0 |
| LogME alone | 15/30 | 18/30 | 2.08 [0.68, 3.47] | 7/18 [20%, 61%] | 1/12 [1%, 35%] | 3 | 7/19/4 |
| early leader, epoch 1 | 12/30 | 19/30 | 1.79 [0.55, 3.27] | 7/18 [20%, 61%] | 0/12 [0%, 24%] | 6 | 9/10/11 |
| early leader, epoch 2 | 12/30 | 18/30 | 1.74 [0.44, 3.90] | 6/18 [16%, 56%] | 0/12 [0%, 24%] | 5 | 12/8/10 |
| early leader, epoch 3 | 12/30 | 19/30 | 1.12 [0.45, 2.07] | 9/18 [29%, 71%] | 2/12 [5%, 45%] | 6 | 14/6/10 |
| full framework, epoch 1 | 12/30 | 16/30 | 1.95 [0.52, 3.45] | 4/18 [9%, 45%] | 0/12 [0%, 24%] | 3 | 5/22/3 |
| full framework, epoch 2 | 12/30 | 15/30 | 1.96 [0.54, 3.65] | 3/18 [6%, 39%] | 0/12 [0%, 24%] | 3 | 5/22/3 |
| full framework, epoch 3 | 15/30 | 18/30 | 1.42 [0.33, 3.02] | 6/18 [16%, 56%] | 0/12 [0%, 24%] | 3 | 9/18/3 |
| best-average rule | 6/30 | 12/30 | 1.37 [0.51, 2.33] | 1/18 [1%, 26%] | 1/12 [1%, 35%] | 5 | 12/12/6 |

| abstention rule | followed (coverage) | reversed among flagged | reversed among followed | selective regret [95% CI] |
|---|---|---|---|---|
| H-score + abstention, epoch 1 | 10/30 | 14/20 | 4/10 | 0.55 [0.00, 1.38] |
| H-score + abstention, epoch 2 | 8/30 | 17/22 | 1/8 | 0.27 [0.00, 1.61] |
| H-score + abstention, epoch 3 | 6/30 | 16/24 | 2/6 | 0.72 [0.00, 2.15] |

#### AG News, MNLI and QNLI (new samples)

| method | top-1 | tied with best | mean regret [95% CI] | reversal recovery | false corrections | harmless switches | wins/ties/losses vs H-score |
|---|---|---|---|---|---|---|---|
| H-score alone | 3/18 | 3/18 | 2.81 [1.38, 3.88] | 0/15 [0%, 20%] | 0/3 [0%, 56%] | 0 | 0/18/0 |
| LogME alone | 6/18 | 6/18 | 2.81 [0.72, 3.88] | 4/15 [11%, 52%] | 1/3 [6%, 79%] | 0 | 4/13/1 |
| early leader, epoch 1 | 6/18 | 9/18 | 1.43 [0.81, 2.55] | 6/15 [20%, 64%] | 0/3 [0%, 56%] | 2 | 7/5/6 |
| early leader, epoch 2 | 6/18 | 8/18 | 0.88 [0.66, 1.03] | 5/15 [15%, 58%] | 0/3 [0%, 56%] | 1 | 11/3/4 |
| early leader, epoch 3 | 7/18 | 10/18 | 0.73 [0.36, 1.22] | 8/15 [30%, 75%] | 1/3 [6%, 79%] | 2 | 11/2/5 |
| full framework, epoch 1 | 4/18 | 6/18 | 1.72 [0.62, 3.16] | 3/15 [7%, 45%] | 0/3 [0%, 56%] | 1 | 4/13/1 |
| full framework, epoch 2 | 5/18 | 6/18 | 1.51 [0.66, 2.49] | 3/15 [7%, 45%] | 0/3 [0%, 56%] | 1 | 5/12/1 |
| full framework, epoch 3 | 8/18 | 9/18 | 0.87 [0.42, 1.38] | 6/15 [20%, 64%] | 0/3 [0%, 56%] | 1 | 8/9/1 |
| best-average rule | 0/18 | 3/18 | 1.24 [1.08, 1.38] | 1/15 [1%, 30%] | 1/3 [6%, 79%] | 2 | 9/6/3 |

| abstention rule | followed (coverage) | reversed among flagged | reversed among followed | selective regret [95% CI] |
|---|---|---|---|---|
| H-score + abstention, epoch 1 | 5/18 | 11/13 | 4/5 | 1.11 [0.00, 1.38] |
| H-score + abstention, epoch 2 | 3/18 | 14/15 | 1/3 | 0.72 [0.00, 2.15] |
| H-score + abstention, epoch 3 | 2/18 | 13/16 | 2/2 | 2.15 [2.15, 2.15] |

#### Stability across the 3 fresh seeds

| method | settings with the same choice on all seeds | mean spread of regret (SD) |
|---|---|---|
| H-score alone | 8/10 | 0.46 |
| LogME alone | 8/10 | 0.37 |
| early leader, epoch 1 | 3/10 | 1.02 |
| early leader, epoch 2 | 2/10 | 0.96 |
| early leader, epoch 3 | 0/10 | 0.91 |
| full framework, epoch 1 | 5/10 | 0.96 |
| full framework, epoch 2 | 6/10 | 0.59 |
| full framework, epoch 3 | 5/10 | 0.77 |
| best-average rule | 10/10 | 0.00 |

#### Compute

| budget | GPU-minutes per recommendation |
|---|---|
| 1 epoch | 5.1 |
| 2 epochs | 10.2 |
| 3 epochs | 15.2 |

#### Failures of the full framework (epoch 1): choice not tied with the best

| task | pooling | seed | H-score's pick | epoch-1 leader | epoch-1 gap | delta | choice | regret |
|---|---|---|---|---|---|---|---|---|
| agnews | cls | 3 | cardiffnlp/twitter-roberta-base | cardiffnlp/twitter-roberta-base | 0.0000 | 0.0176 | cardiffnlp/twitter-roberta-base | 0.62 |
| agnews | cls | 4 | cardiffnlp/twitter-roberta-base | cardiffnlp/twitter-roberta-base | 0.0000 | 0.0171 | cardiffnlp/twitter-roberta-base | 0.62 |
| agnews | cls | 5 | cardiffnlp/twitter-roberta-base | distilbert-base-uncased | 0.0015 | 0.0176 | cardiffnlp/twitter-roberta-base | 0.62 |
| agnews | mean | 3 | roberta-base | distilbert-base-uncased | 0.0150 | 0.0182 | roberta-base | 2.15 |
| agnews | mean | 4 | roberta-base | roberta-base | 0.0000 | 0.0176 | roberta-base | 2.15 |
| agnews | mean | 5 | roberta-base | roberta-base | 0.0000 | 0.0167 | roberta-base | 2.15 |
| mnli | cls | 3 | dmis-lab/biobert-v1.1 | cardiffnlp/twitter-roberta-base | 0.0510 | 0.0281 | cardiffnlp/twitter-roberta-base | 1.39 |
| qnli | cls | 3 | dmis-lab/biobert-v1.1 | bert-base-uncased | 0.0040 | 0.0215 | dmis-lab/biobert-v1.1 | 3.66 |
| qnli | cls | 4 | dmis-lab/biobert-v1.1 | bert-base-uncased | 0.0065 | 0.0218 | dmis-lab/biobert-v1.1 | 3.66 |
| qnli | cls | 5 | dmis-lab/biobert-v1.1 | bert-base-uncased | 0.0095 | 0.0219 | dmis-lab/biobert-v1.1 | 3.66 |
| qnli | mean | 3 | dmis-lab/biobert-v1.1 | roberta-base | 0.0185 | 0.0211 | dmis-lab/biobert-v1.1 | 3.98 |
| qnli | mean | 4 | dmis-lab/biobert-v1.1 | bert-base-uncased | 0.0105 | 0.0222 | dmis-lab/biobert-v1.1 | 3.98 |
| rte | mean | 3 | bert-base-uncased | dmis-lab/biobert-v1.1 | 0.0397 | 0.0812 | bert-base-uncased | 6.90 |
| rte | mean | 4 | bert-base-uncased | cardiffnlp/twitter-roberta-base | 0.0181 | 0.0831 | bert-base-uncased | 6.90 |

Switches of the full framework (epoch 1) between encoders the published results cannot separate: 3.

With 5 tasks and 30 recommendations every estimate here is coarse.

Files: p2_eval_choices.tsv 21df978b07059d31198046609f88e1d0

Supplement, added after the results (analysis/phase2_supplement.py; part B is retrospective):


#### A. NLP fresh seeds: descriptive additions

| method | maximum regret | minus H-score, all tasks [95% CI] | minus H-score, AG News, MNLI, QNLI [95% CI] |
|---|---|---|---|
| H-score alone | 6.90 | | |
| LogME alone | 5.87 | -0.30 [-0.99, +0.27] | -0.00 [-0.67, +0.66] |
| early leader, epoch 1 | 9.01 | -0.58 [-1.94, +0.49] | -1.38 [-3.07, -0.46] |
| early leader, epoch 2 | 9.01 | -0.64 [-2.34, +1.07] | -1.93 [-3.22, -0.44] |
| early leader, epoch 3 | 6.91 | -1.26 [-2.55, +0.01] | -2.08 [-3.26, -0.17] |
| full framework, epoch 1 | 6.91 | -0.42 [-1.96, +0.69] | -1.09 [-3.26, +0.00] |
| full framework, epoch 2 | 6.91 | -0.42 [-1.93, +0.95] | -1.30 [-3.22, +0.00] |
| full framework, epoch 3 | 6.91 | -0.95 [-2.54, +0.42] | -1.93 [-3.46, +0.00] |
| best-average rule | 3.84 | -1.01 [-1.98, -0.07] | -1.56 [-2.61, +0.00] |

| warning signal | reversals caught | false alarms |
|---|---|---|
| epoch 1 | 14/18 [55%, 91%] | 6/12 [25%, 75%] |
| epoch 2 | 17/18 [74%, 99%] | 5/12 [19%, 68%] |
| epoch 3 | 16/18 [67%, 97%] | 8/12 [39%, 86%] |

#### B. StudentBERT, retrospective (21 recommendations, 7 with H-score's pick overtaken)

| method | top-1 | tied with best | mean regret (AUC) [95% CI] | reversal recovery | false corrections | stable across seeds |
|---|---|---|---|---|---|---|
| H-score alone | 11/21 | 14/21 | 0.0012 [0.0003, 0.0023] | 0/7 [0%, 35%] | 0/14 [0%, 22%] | 6/7 |
| LogME alone | 10/21 | 13/21 | 0.0017 [0.0006, 0.0027] | 0/7 [0%, 35%] | 1/14 [1%, 31%] | 5/7 |
| early leader, epoch 1 | 8/21 | 12/21 | 0.0031 [0.0007, 0.0070] | 0/7 [0%, 35%] | 2/14 [4%, 40%] | 4/7 |
| early leader, epoch 2 | 13/21 | 16/21 | 0.0010 [0.0002, 0.0025] | 5/7 [36%, 92%] | 3/14 [8%, 48%] | 5/7 |
| early leader, epoch 3 | 18/21 | 19/21 | 0.0006 [0.0000, 0.0016] | 6/7 [49%, 97%] | 1/14 [1%, 31%] | 4/7 |
| full framework, epoch 1 | 8/21 | 12/21 | 0.0031 [0.0007, 0.0070] | 0/7 [0%, 35%] | 2/14 [4%, 40%] | 4/7 |
| full framework, epoch 2 | 13/21 | 16/21 | 0.0011 [0.0002, 0.0026] | 4/7 [25%, 84%] | 2/14 [4%, 40%] | 5/7 |
| full framework, epoch 3 | 17/21 | 19/21 | 0.0006 [0.0001, 0.0016] | 6/7 [49%, 97%] | 1/14 [1%, 31%] | 4/7 |

| abstention rule | followed | reversed among flagged | reversed among followed |
|---|---|---|---|
| H-score + abstention, epoch 1 | 17/21 | 1/4 | 6/17 |
| H-score + abstention, epoch 2 | 12/21 | 6/9 | 1/12 |
| H-score + abstention, epoch 3 | 12/21 | 6/9 | 1/12 |

Every interval here is coarse: 5 NLP tasks and 7 StudentBERT targets.

_Read: the pre-declared primary comparison is inconclusive. The full framework at epoch 1 lowers
mean regret from 2.37 to 1.95 points (5 wins, 22 ties, 3 losses against H-score), but the paired
difference, -0.42, has a task-cluster interval from -1.96 to +0.69. It recovers 4 of 18 overtaken
recommendations and makes no false correction; the early leader alone recovers 7 of 18, also without
false corrections, with regret 1.79, so at one epoch H-score adds stability (5 of 10 settings choose
the same encoder on every seed, against 3) but not lower regret. More early fine-tuning helps
correction: at epoch 3 the early leader reaches 1.12 (difference -1.26, interval -2.55 to +0.01) and
the full framework 1.42. The best-average rule, which uses the published fine-tuned results of the
other tasks, has 1.37 and is the only method whose difference from H-score excludes zero (-1.01,
-1.98 to -0.07). The warning signal replicates less cleanly on fresh seeds: 14 of 18 overtaken
recommendations caught at epoch 1 with 6 of 12 false alarms (originally 19 of 20 and 4 of 10), 17 of
18 with 5 at epoch 2. The full framework's remaining failures at epoch 1 are AG News (6), where
H-score's pick leads after one epoch in 4 cases and is overtaken later; QNLI (5) and RTE (2), where
the leader's advantage is inside the validation noise (RTE has 277 validation rows); and one wrong
switch on MNLI. On StudentBERT (retrospective) one epoch makes things worse (regret 0.0031 against
0.0012, no reversal recovered), while three epochs recover 6 of 7 at regret 0.0006. In both domains,
then, one epoch is not enough to correct H-score, and the evidence does not yet support a complete
selection framework at that budget. Five tasks and seven targets make every interval wide._
### 12.19 Phase 3: the final fresh-seed test of the three-epoch framework (analysis/phase3_eval.py, job 11395653; design docs/phase3_final_test_design.md)

Task: Prof. Hazra's decision after 12.18 (the diagnosis and the warning signal are the main
contribution; correction stays secondary unless the three-epoch version holds on further fresh
seeds). Rule: the full framework at epoch 3 of 12.18. Fresh seeds 6, 7 and 8 (new samples on AG
News, MNLI and QNLI; Airline's overlap almost entirely with earlier ones and RTE's are identical).
Criterion, fixed in advance: the three-epoch version holds if the 95% task-cluster interval of its
regret minus H-score's lies entirely below zero.

Timeline, from git and sacct. The design, the generator and the evaluation were delivered before any
phase 3 job, but their commit step did not run. The 210 fine-tunes were submitted at 17:29 on
2026-10-26; the first job ended at 17:40:13; the design was committed at 17:45:25 (687613d), five
minutes later, and the evaluation read the fine-tunes afterwards (job 11395653). The design file's
commit note says no fine-tune had finished by then; that is wrong, as one job (6 runs) had. No
output was read before the commit, and the first 3,567 bytes of the design are the delivered
version.

H-score's picks on seeds 6 to 8 equal those on seeds 42, 1 and 2 in all 10 settings, although the
scores differ (new samples), so the 30 fresh labels match the original ones: 20 reversed, from 4 of
5 tasks.

Files (md5): phase3_final_test_design.md c10e130c866e721ef96d7d0d66fda637, gen_phase3_jobs.sh
c4d16748aca88164f70219dace81b3d1, phase3_eval.py a143007d38fe0a72bbd6c80e833bf37b, p3_head_report.md
84b62b7cbdc4bb91b17cbd4b008367a7, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c,
p3_head_recs.tsv 1aaaca3159db41dc1ad1deffcc6d3245, p3_eval_report.md
0532591f84e64d2b2634b07faa7b0aee, p3_eval_choices.tsv e92570b7749f3fe4deab19f4250a7670.

Report as written by analysis/phase3_eval.py (headings lowered one level):


30 recommendations, 20 with H-score's pick overtaken; head-pair report md5 84b62b7cbdc4bb91b17cbd4b008367a7. Early fine-tunes: 210 runs, all present, 3 epochs, V100-SXM2, identical rows across encoders; 7.6 GPU-hours. Regret in published points.

#### Primary test (fixed before the run)

Full framework at epoch 3 minus H-score: -1.09 points, 95% task-cluster interval [-3.02, +0.00]. The three-epoch version DOES NOT HOLD (criterion: the interval lies entirely below zero).

#### Secondary: other methods minus H-score

| method | all five tasks [95% CI] | AG News, MNLI, QNLI [95% CI] |
|---|---|---|
| full framework, epoch 3 | -1.09 [-3.02, +0.00] | -1.81 [-4.83, +0.00] |
| early leader, epoch 3 | -1.95 [-3.67, -0.41] | -2.90 [-4.83, -0.57] |
| full framework, epoch 1 | -0.55 [-2.50, +1.00] | -1.53 [-4.17, +0.00] |
| early leader, epoch 1 | -1.05 [-2.76, +0.40] | -2.22 [-4.17, -0.80] |
| full framework, epoch 2 | -0.79 [-2.78, +0.39] | -1.54 [-4.63, +0.00] |
| early leader, epoch 2 | -1.59 [-3.25, -0.15] | -2.64 [-4.44, -0.68] |
| LogME alone | -0.53 [-1.08, -0.04] | -0.38 [-0.95, +0.00] |
| best-average rule | -1.33 [-2.68, -0.07] | -2.10 [-3.55, +0.00] |

Phase 2 and phase 3 pooled (60 recommendations, seeds 3 to 8; secondary): full framework at epoch 3 minus H-score -1.02 [-2.68, +0.21].

#### Outcomes, all five tasks

| method | top-1 | tied with best | mean regret [95% CI] | reversal recovery | false corrections | harmless switches | wins/ties/losses vs H-score |
|---|---|---|---|---|---|---|---|
| H-score alone | 10/30 | 10/30 | 2.70 [1.04, 4.15] | 0/20 [0%, 16%] | 0/10 [0%, 28%] | 0 | 0/30/0 |
| LogME alone | 13/30 | 16/30 | 2.17 [0.86, 3.47] | 6/20 [15%, 52%] | 0/10 [0%, 28%] | 3 | 6/21/3 |
| early leader, epoch 1 | 12/30 | 19/30 | 1.65 [0.52, 3.18] | 10/20 [30%, 70%] | 1/10 [2%, 40%] | 4 | 15/8/7 |
| early leader, epoch 2 | 16/30 | 23/30 | 1.10 [0.34, 2.21] | 13/20 [43%, 82%] | 0/10 [0%, 28%] | 4 | 16/7/7 |
| early leader, epoch 3 | 18/30 | 22/30 | 0.75 [0.14, 1.57] | 12/20 [39%, 78%] | 0/10 [0%, 28%] | 3 | 17/9/4 |
| full framework, epoch 1 | 10/30 | 14/30 | 2.14 [0.54, 3.84] | 4/20 [8%, 42%] | 0/10 [0%, 28%] | 3 | 7/20/3 |
| full framework, epoch 2 | 13/30 | 16/30 | 1.90 [0.35, 3.45] | 6/20 [15%, 52%] | 0/10 [0%, 28%] | 2 | 6/21/3 |
| full framework, epoch 3 | 16/30 | 17/30 | 1.61 [0.28, 2.94] | 7/20 [18%, 57%] | 0/10 [0%, 28%] | 1 | 7/22/1 |
| best-average rule | 6/30 | 12/30 | 1.37 [0.51, 2.33] | 2/20 [3%, 30%] | 0/10 [0%, 28%] | 4 | 14/12/4 |

| abstention rule | followed (coverage) | reversed among flagged | reversed among followed | selective regret [95% CI] |
|---|---|---|---|---|
| H-score + abstention, epoch 1 | 8/30 | 17/22 | 3/8 | 1.22 [0.00, 3.27] |
| H-score + abstention, epoch 2 | 7/30 | 19/23 | 1/7 | 0.31 [0.00, 2.15] |
| H-score + abstention, epoch 3 | 9/30 | 18/21 | 2/9 | 0.31 [0.00, 1.19] |

#### Outcomes, AG News, MNLI and QNLI

| method | top-1 | tied with best | mean regret [95% CI] | reversal recovery | false corrections | harmless switches | wins/ties/losses vs H-score |
|---|---|---|---|---|---|---|---|
| H-score alone | 1/18 | 1/18 | 3.34 [1.38, 4.83] | 0/17 [0%, 18%] | 0/1 [0%, 79%] | 0 | 0/18/0 |
| LogME alone | 4/18 | 4/18 | 2.96 [1.18, 3.88] | 3/17 [6%, 41%] | 0/1 [0%, 79%] | 0 | 3/15/0 |
| early leader, epoch 1 | 6/18 | 9/18 | 1.13 [0.59, 2.14] | 8/17 [26%, 69%] | 0/1 [0%, 79%] | 0 | 13/4/1 |
| early leader, epoch 2 | 8/18 | 12/18 | 0.70 [0.39, 1.03] | 11/17 [41%, 83%] | 0/1 [0%, 79%] | 1 | 14/1/3 |
| early leader, epoch 3 | 9/18 | 10/18 | 0.44 [0.00, 0.82] | 9/17 [31%, 74%] | 0/1 [0%, 79%] | 0 | 14/3/1 |
| full framework, epoch 1 | 3/18 | 4/18 | 1.82 [0.66, 3.41] | 3/17 [6%, 41%] | 0/1 [0%, 79%] | 0 | 6/12/0 |
| full framework, epoch 2 | 5/18 | 6/18 | 1.80 [0.19, 3.82] | 5/17 [13%, 53%] | 0/1 [0%, 79%] | 0 | 5/12/1 |
| full framework, epoch 3 | 7/18 | 7/18 | 1.53 [0.00, 3.21] | 6/17 [17%, 59%] | 0/1 [0%, 79%] | 0 | 6/12/0 |
| best-average rule | 0/18 | 3/18 | 1.24 [1.08, 1.38] | 2/17 [3%, 34%] | 0/1 [0%, 79%] | 1 | 11/6/1 |

| abstention rule | followed (coverage) | reversed among flagged | reversed among followed | selective regret [95% CI] |
|---|---|---|---|---|
| H-score + abstention, epoch 1 | 4/18 | 14/14 | 3/4 | 2.45 [0.00, 3.82] |
| H-score + abstention, epoch 2 | 1/18 | 16/17 | 1/1 | 2.15 [2.15, 2.15] |
| H-score + abstention, epoch 3 | 3/18 | 15/15 | 2/3 | 0.92 [0.00, 1.38] |

| warning signal | reversals caught | false alarms |
|---|---|---|
| epoch 1 | 17/20 [64%, 95%] | 5/10 [24%, 76%] |
| epoch 2 | 19/20 [76%, 99%] | 4/10 [17%, 69%] |
| epoch 3 | 18/20 [70%, 97%] | 3/10 [11%, 60%] |

#### Stability across the 3 seeds

| method | same choice on all seeds | mean spread of regret (SD) |
|---|---|---|
| H-score alone | 9/10 | 0.27 |
| LogME alone | 8/10 | 0.30 |
| early leader, epoch 1 | 0/10 | 1.23 |
| early leader, epoch 2 | 2/10 | 1.16 |
| early leader, epoch 3 | 4/10 | 0.58 |
| full framework, epoch 1 | 5/10 | 0.70 |
| full framework, epoch 2 | 6/10 | 0.66 |
| full framework, epoch 3 | 7/10 | 0.82 |
| best-average rule | 10/10 | 0.00 |

| budget | GPU-minutes per recommendation |
|---|---|
| 1 epoch | 5.1 |
| 2 epochs | 10.1 |
| 3 epochs | 15.2 |

#### Failures of the full framework at epoch 3: choice not tied with the best

| task | pooling | seed | H-score's pick | epoch-3 leader | epoch-3 gap | delta | choice | regret |
|---|---|---|---|---|---|---|---|---|
| agnews | cls | 6 | cardiffnlp/twitter-roberta-base | roberta-base | 0.0150 | 0.0162 | cardiffnlp/twitter-roberta-base | 0.62 |
| agnews | cls | 7 | cardiffnlp/twitter-roberta-base | cardiffnlp/twitter-roberta-base | 0.0000 | 0.0163 | cardiffnlp/twitter-roberta-base | 0.62 |
| agnews | cls | 8 | cardiffnlp/twitter-roberta-base | bert-base-uncased | 0.0025 | 0.0165 | cardiffnlp/twitter-roberta-base | 0.62 |
| agnews | mean | 6 | roberta-base | roberta-base | 0.0000 | 0.0162 | roberta-base | 2.15 |
| agnews | mean | 7 | roberta-base | bert-base-uncased | 0.0060 | 0.0173 | roberta-base | 2.15 |
| agnews | mean | 8 | roberta-base | bert-base-uncased | 0.0040 | 0.0170 | roberta-base | 2.15 |
| qnli | cls | 7 | dmis-lab/biobert-v1.1 | roberta-base | 0.0085 | 0.0213 | dmis-lab/biobert-v1.1 | 3.66 |
| qnli | cls | 8 | dmis-lab/biobert-v1.1 | cardiffnlp/twitter-roberta-base | 0.0160 | 0.0209 | dmis-lab/biobert-v1.1 | 3.66 |
| qnli | mean | 6 | dmis-lab/biobert-v1.1 | roberta-base | 0.0130 | 0.0221 | dmis-lab/biobert-v1.1 | 3.98 |
| qnli | mean | 7 | dmis-lab/biobert-v1.1 | cardiffnlp/twitter-roberta-base | 0.0070 | 0.0215 | dmis-lab/biobert-v1.1 | 3.98 |
| qnli | mean | 8 | dmis-lab/biobert-v1.1 | cardiffnlp/twitter-roberta-base | 0.0160 | 0.0211 | dmis-lab/biobert-v1.1 | 3.98 |
| rte | mean | 7 | bert-base-uncased | roberta-base | 0.0578 | 0.0775 | bert-base-uncased | 6.90 |
| rte | mean | 8 | bert-base-uncased | roberta-base | 0.0108 | 0.0802 | bert-base-uncased | 6.90 |

With 5 tasks and 30 recommendations every estimate here is coarse.

Files: p3_eval_choices.tsv e92570b7749f3fe4deab19f4250a7670

_Read: by the criterion fixed in advance, the three-epoch framework does not hold: its regret minus
H-score's is -1.09 points with an interval from -3.02 to +0.00, which does not lie below zero, so
correction stays secondary. The noise margin is what holds it back: the framework never makes a
false correction, but of its 13 failures, 11 keep H-score's pick because the early leader's
advantage is inside the margin (AG News, QNLI, RTE) and in 2 (AG News) H-score's pick is itself the
epoch-3 leader. The early leader alone at epoch 3, a secondary analysis fixed in the design, reduces
regret by 1.95 points (-3.67 to -0.41) with no false correction, but its choice changes across seeds
in 6 of 10 settings; in phase 2 the same comparison gave -1.26 (-2.55 to +0.01). The best-average
rule (-1.33) and LogME (-0.53) also improve on H-score here. The warning signal replicates: 17 of 20
overtaken recommendations flagged at epoch 1, 19 at epoch 2 and 18 at epoch 3, with 5, 4 and 3 false
alarms out of 10. Pooled with phase 2, the framework at epoch 3 gives -1.02 (-2.68 to +0.21). Five
tasks make every interval wide._
### 12.20 The warning signal as a detector, and at matched coverage (analysis/warning_metrics.py, commit 632d8df, job 11421958)

Task: Prof. Hazra (2026-10-27) asked for a more formal evaluation of the warning signal, with
precision and recall and AUROC and AUPRC across epochs. The analysis was defined and run after every
warning result in 12.15 to 12.19 had been seen; it changes no rule and no decision. Graded score:
the best alternative's validation score after k epochs minus that of H-score's pick, so the fixed
rule flags exactly when it is above zero. Comparison without fine-tuning: H-score's standardized
margin over its runner-up, negated. The matched-coverage comparison follows the rule's own number of
recommendations and takes the same number with the largest frozen margins.

Ties: the original NLP evaluation (analysis/nlp_option1_eval.py) ranked by validation accuracy and
then by encoder name; the replications (analysis/phase2_eval.py) and StudentBERT break a tie in
H-score's favour. The script checks each set against its own implementation, and its counts
reproduce 12.15 to 12.19. Only one tie changes a reported count: AG News, first-token pooling, seed
1, epoch 3, where the original rule's 18 of 20 becomes 17 of 20 under the replications' tie
handling.

Files (md5): warning_metrics.py fb52474862374e4eadc13f2890ac21cb, test_warning_metrics.py
f715ef05c0d5651fed07363034cb3560, warning_metrics_report.md bd6d07d9a0ea2c604bed8a0030167f8c,
warning_metrics.tsv e0f40b73114194830b854e155a47c4b7, warning_metrics_coverage.tsv
4865675cb63b56d50ed18ccb719bb505, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7.

Report as written by analysis/warning_metrics.py (headings lowered two levels):


Added after the warning results were seen; no rule or decision changes. Score: the best alternative's validation score after k epochs minus that of H-score's pick; the rule flags when it is above zero. Precision and recall at that threshold reproduce RESULTS.md 12.15 to 12.19. AUROC and AUPRC: threshold-free, with a cluster bootstrap over tasks (NLP) or targets (StudentBERT). Frozen margin: H-score's standardized margin over its runner-up, negated, which needs no fine-tuning.

| data | signal | precision (flagged) | recall (overtaken) | AUROC [95% CI] | AUPRC [95% CI] |
|---|---|---|---|---|---|
| StudentBERT (retrospective) | epoch 1 | 1/4 (0.25) | 1/7 (0.14) | 0.53 [0.22, 1.00] | 0.45 [0.16, 1.00] |
| StudentBERT (retrospective) | epoch 2 | 6/9 (0.67) | 6/7 (0.86) | 0.84 [0.46, 1.00] | 0.60 [0.33, 1.00] |
| StudentBERT (retrospective) | epoch 3 | 6/9 (0.67) | 6/7 (0.86) | 0.83 [0.00, 1.00] | 0.85 [0.05, 1.00] |
| StudentBERT (retrospective) | frozen margin | -- | -- | 0.56 [0.05, 0.91] | 0.47 [0.05, 0.90] |
| NLP, seeds 42, 1, 2 (prospective) | epoch 1 | 19/23 (0.83) | 19/20 (0.95) | 0.69 [0.00, 1.00] | 0.71 [0.45, 1.00] |
| NLP, seeds 42, 1, 2 (prospective) | epoch 2 | 18/25 (0.72) | 18/20 (0.90) | 0.54 [0.00, 1.00] | 0.66 [0.33, 1.00] |
| NLP, seeds 42, 1, 2 (prospective) | epoch 3 | 17/21 (0.81) | 17/20 (0.85) | 0.66 [0.00, 1.00] | 0.70 [0.44, 1.00] |
| NLP, seeds 42, 1, 2 (prospective) | frozen margin | -- | -- | 0.66 [0.23, 0.90] | 0.84 [0.37, 0.99] |
| NLP, seeds 3, 4, 5 | epoch 1 | 14/20 (0.70) | 14/18 (0.78) | 0.62 [0.17, 0.95] | 0.64 [0.47, 0.97] |
| NLP, seeds 3, 4, 5 | epoch 2 | 17/22 (0.77) | 17/18 (0.94) | 0.66 [0.19, 0.95] | 0.65 [0.47, 0.96] |
| NLP, seeds 3, 4, 5 | epoch 3 | 16/24 (0.67) | 16/18 (0.89) | 0.60 [0.33, 0.88] | 0.63 [0.44, 0.89] |
| NLP, seeds 3, 4, 5 | frozen margin | -- | -- | 0.56 [0.15, 0.82] | 0.67 [0.30, 0.95] |
| NLP, seeds 6, 7, 8 | epoch 1 | 17/22 (0.77) | 17/20 (0.85) | 0.60 [0.03, 1.00] | 0.69 [0.45, 1.00] |
| NLP, seeds 6, 7, 8 | epoch 2 | 19/23 (0.83) | 19/20 (0.95) | 0.77 [0.36, 1.00] | 0.78 [0.57, 1.00] |
| NLP, seeds 6, 7, 8 | epoch 3 | 18/21 (0.86) | 18/20 (0.90) | 0.81 [0.39, 1.00] | 0.82 [0.62, 1.00] |
| NLP, seeds 6, 7, 8 | frozen margin | -- | -- | 0.71 [0.29, 0.93] | 0.88 [0.44, 0.99] |
| NLP, all three seed sets | epoch 1 | 50/65 (0.77) | 50/58 (0.86) | 0.64 [0.11, 0.94] | 0.67 [0.43, 0.95] |
| NLP, all three seed sets | epoch 2 | 54/70 (0.77) | 54/58 (0.93) | 0.65 [0.17, 0.94] | 0.67 [0.41, 0.95] |
| NLP, all three seed sets | epoch 3 | 51/66 (0.77) | 51/58 (0.88) | 0.68 [0.26, 0.93] | 0.69 [0.45, 0.94] |
| NLP, all three seed sets | frozen margin | -- | -- | 0.65 [0.20, 0.88] | 0.78 [0.34, 0.97] |

AUPRC of a random score: the share overtaken, StudentBERT (retrospective) 0.33, NLP, seeds 42, 1, 2 (prospective) 0.67, NLP, seeds 3, 4, 5 0.60, NLP, seeds 6, 7, 8 0.67, NLP, all three seed sets 0.64.

With 7 targets and 5 tasks the intervals are wide; the pooled NLP row reuses the same 5 tasks three times, so its interval resamples tasks, not seed sets.

Precision and recall above break ties in H-score's favour (s_k > 0) for every set. Exact ties at the top, where an alternative's validation score equals that of H-score's pick:
- StudentBERT (retrospective), epoch 3: assist2009 seed 2 (not overtaken; flagged by neither rule)
- NLP, seeds 42, 1, 2 (prospective), epoch 2: airline mean seed 2 (not overtaken; flagged by neither rule)
- NLP, seeds 42, 1, 2 (prospective), epoch 3: agnews cls seed 1 (overtaken; flagged by the original rule only)
- NLP, seeds 3, 4, 5, epoch 1: airline cls seed 3 (not overtaken; flagged by neither rule)
- NLP, seeds 6, 7, 8, epoch 1: airline cls seed 6 (not overtaken; flagged by neither rule)
- NLP, seeds 6, 7, 8, epoch 1: qnli cls seed 8 (overtaken; flagged by the original rule only)

Files: warning_metrics.tsv e0f40b73114194830b854e155a47c4b7

#### The same signals at matched coverage

Mean regret of the recommendations followed (overtaken among them in brackets): those the rule lets through, and the same number with the largest frozen margins. Regret in AUC on StudentBERT and in points on NLP; the original NLP test uses its own tie handling, as above.

| data | epoch | followed | always follow | rule follows | frozen margin, same number |
|---|---|---|---|---|---|
| StudentBERT (retrospective) | epoch 1 | 17/21 | 0.0012 | 0.0009 (6) | 0.0014 (6) |
| StudentBERT (retrospective) | epoch 2 | 12/21 | 0.0012 | 0.0003 (1) | 0.0014 (3) |
| StudentBERT (retrospective) | epoch 3 | 12/21 | 0.0012 | 0.0009 (1) | 0.0014 (3) |
| NLP, seeds 42, 1, 2 (prospective) | epoch 1 | 7/30 | 2.70 | 0.31 (1) | 3.80 (4) |
| NLP, seeds 42, 1, 2 (prospective) | epoch 2 | 5/30 | 2.70 | 2.76 (2) | 5.31 (4) |
| NLP, seeds 42, 1, 2 (prospective) | epoch 3 | 8/30 | 2.70 | 0.54 (2) | 3.32 (4) |
| NLP, seeds 3, 4, 5 | epoch 1 | 10/30 | 2.37 | 0.55 (4) | 3.24 (5) |
| NLP, seeds 3, 4, 5 | epoch 2 | 8/30 | 2.37 | 0.27 (1) | 4.05 (5) |
| NLP, seeds 3, 4, 5 | epoch 3 | 6/30 | 2.37 | 0.72 (2) | 3.45 (3) |
| NLP, seeds 6, 7, 8 | epoch 1 | 8/30 | 2.70 | 1.22 (3) | 3.08 (4) |
| NLP, seeds 6, 7, 8 | epoch 2 | 7/30 | 2.70 | 0.31 (1) | 2.96 (3) |
| NLP, seeds 6, 7, 8 | epoch 3 | 9/30 | 2.70 | 0.31 (2) | 3.39 (5) |

Files: warning_metrics_coverage.tsv 4865675cb63b56d50ed18ccb719bb505

_Read: as a threshold-free detector of overtaken recommendations, the early signal is moderate on
NLP (pooled AUROC 0.64 to 0.68, every interval including 0.5) and no better than the frozen margin
(0.65; AUPRC 0.78 against 0.67 to 0.69). Its precision at the rule's threshold, 0.67 to 0.86, sits
only modestly above the share overtaken, 0.60 to 0.67. On StudentBERT it separates well after two
and three epochs (AUROC 0.84 and 0.83 against 0.56), but only three targets have an overtaken
recommendation, so the intervals are uninformative, and this evidence is retrospective. At matched
coverage the two signals differ sharply: after three epochs the recommendations the rule follows
have mean regret 0.31 to 0.72 points on the three NLP seed sets, against 3.32 to 3.45 for the same
number with the largest frozen margins, more than following every recommendation (2.37 to 2.70); on
StudentBERT 0.0009 AUC against 0.0014. The exception is the prospective set after two epochs (2.76
points, two overtaken among five followed). The early signal is therefore not a sharper detector
than the frozen margin on NLP, but the recommendations it lets through are the ones whose errors are
cheap._
### 12.21 PARC as an additional transferability baseline (analysis/parc_report.py; design docs/parc_design.md, commit 6d841b9)

Task: Prof. Hazra (2026-10-27) asked to include PARC (Bolya, Mittapalli and Hoffman, NeurIPS 2021)
as an additional baseline. Settings, fixed in the design file and committed with the code before any
PARC job ran: a probe of 500 examples with at least two per class, PCA to 32 dimensions fitted on
the probe, distances one minus the Pearson correlation of the features and of the one-hot labels,
and the Spearman correlation of the two upper triangles; no depth heuristic. Features: the same
frozen causal features as the other StudentBERT estimators (7 GPU jobs, 168 scores), and the saved
NLP features of 13.1 (210 scores). Evaluation: the existing evaluators, unchanged, whose other rows
reproduce 12.7 and 13.1 exactly.

Files (md5): parc_design.md 359effa3f201685de2cfcd48dbcb5bc8, parc.py
7a0cc68bd4b9392c70070b31190badc5, score_parc.py 4bcfccd6a14b6add6b9a4af26d6c0293,
task4_score_parc.py ff529ab75b1e1bb0a19ce2bbbe23f33d, parc_report.py
2aeaf5ec71a244dccb7418d04cd0e331, parc_report.md 9168d99796667a3cb8f05c512604027c,
parc_estimators_summary.tsv d2a05f591c19c208778469ba542179ff, task4_parc_summary.tsv
9f83da2b69115ea0d0d6d6d406ba102b, task4_parc_scores.jsonl 5ebda1c51835cba7eca0b45a4b33e6a6,
tg1_parc_kt_algebra2005.jsonl 79d7a17779247908f5f60aca72bcae6f, tg1_parc_kt_algebra2006.jsonl
042568523fa3b24cd7826d8399c9eb8c, tg1_parc_kt_assist2009.jsonl e7b98c82b1ee1af19fcce299be4d5869,
tg1_parc_kt_assist2017.jsonl 50338441f0699dacd1f61279e957844e, tg1_parc_kt_bridge2006.jsonl
ba9a9deea80a50e2fe2a17a687b731c8, tg1_parc_kt_ednet.jsonl 10fef3f7fcb6ee9e6dbe0930c5d42eb5,
tg1_parc_kt_junyi.jsonl b08e7ac34a877e28e760b2c77b083c17.

Report as written by analysis/parc_report.py (headings lowered two levels):


Settings fixed in docs/parc_design.md before any score: probe of 500 with at least two per class, PCA to 32, no depth heuristic. Evaluated with the existing evaluators.

#### StudentBERT (7 targets x 3 estimator seeds)

| view | rankings | rho | tau | decisive pairs | top-1 | tied with best | mean regret | max regret | negative picks | seed stability |
|---|---|---|---|---|---|---|---|---|---|---|
| pretrained | 21 | -0.2347 | -0.1973 | 0.3801 | 1/21 | 1/21 | 0.0067 | 0.0103 | 5 | 0.3651 |
| practical | 21 | -0.2596 | -0.2075 | 0.3520 | 1/21 | 1/21 | 0.0092 | 0.0369 | 3 | 0.3878 |

Own-encoder picks: 2/21. PARC's top pretrained candidate per target at seeds 42, 1 and 2: algebra2005 ednet, bridge2006, assist2017; algebra2006 algebra2005, ednet, ednet; assist2009 ednet, assist2017, assist2017; assist2017 own, own, ednet; bridge2006 ednet, algebra2005, ednet; ednet bridge2006, bridge2006, algebra2005; junyi algebra2005, algebra2005, assist2017.

Check: the other 28 rows of the same evaluation equal benchmark_final/estimators_summary.tsv (RESULTS.md 12.7) exactly.

#### NLP benchmark (10 settings x 3 seeds)

| gold | rankings | rho | tau | pairwise | top-1 | tied with best | mean regret | max regret | seed stability |
|---|---|---|---|---|---|---|---|---|---|
| frozen | 30 | +0.2821 | +0.1968 | 0.6360 | 10/30 | 14/30 | 1.65 | 5.00 | 0.6317 |
| tuned | 30 | -0.0131 | -0.0063 | 0.5107 | 8/30 | 10/30 | 3.87 | 10.00 | 0.6317 |

Check: the same evaluator on the 13.1 score file reproduces all 6 estimator rows of RESULTS.md 13.1.

_Read: PARC, in the version fixed before scoring, is weak on both benchmarks. On StudentBERT its
rankings run against the fine-tuned gold (rho -0.23; top choice the best in 1 of 21 rankings; 5
negatively transferring picks; mean regret 0.0067 AUC, against H-score's +0.52, 11 of 21 and
0.0012), and it picks the target's own encoder in only 2 of 21 rankings, so it does not share the
own-encoder preference of H-score and LogME. On the NLP benchmark it agrees only weakly with frozen
performance (+0.28) and not with fine-tuned performance (-0.01; the fine-tuned best in 8 of 30
rankings; mean regret 3.87 points against H-score's 2.70). Its rankings also change more across
seeds (stability 0.37 on StudentBERT and 0.63 on NLP). Bolya et al. report PARC at its best with a
depth ensemble on a benchmark of diverse architectures; these numbers characterize the core method
without that ensemble, as fixed in the design._
### 12.32 Correction to 12.20: what the label "(prospective)" covers (audit of 2026-11-25)

Task: the audit of 12.31 also found that the tables of 12.20 label the seed set 42, 1, 2
"(prospective)" in all of its rows, while only part of what they report was fixed before those
seeds' fine-tunes existed. Descriptive; no number changes. The rule fixed in advance is the epoch-3
rule: "follow H-score unless its pick is not the validation leader among the 7 encoders at epoch 3
of the fine-tune with the estimator's seed; otherwise abstain", fixed on 2026-10-13 before any NLP
early fine-tune existed (docs/option1_nlp_design.md, Methods compared, item 2; committed in 359b78d
before any output of the full set was read, 12.15). The label holds for the epoch-3 flags on seeds
42, 1, 2, which 12.20 counts with the replications' tie handling (17 of 20 overtaken recommendations
recalled, against 18 of 20 under the original rule; 12.20, Ties). The same flag at epochs 1 and 2
and the AUROC, AUPRC and matched-coverage read-outs, including those of the frozen margin (a
reference row of the design, Methods compared, item 4), were not fixed in advance: 12.20 defined
them after every warning result in 12.15 to 12.19 had been seen. For these the seed set 42, 1, 2 is
post hoc like the other two, and so is the row that the _Read_ of 12.20 singles out ("The exception
is the prospective set after two epochs").

Files (md5): docs/option1_nlp_design.md 198ce6a6ecede9a26db35adf0cce6059.

_Read: in 12.20, "(prospective)" names the seed set on which the epoch-3 rule was first tested; it
describes that rule's flags at epoch 3, not the other budgets or the detector metrics. The 12.20
task paragraph already states that the analysis was defined and run after the results._

## 13. Cross-domain check: NLP encoder selection (Bassignana et al., EMNLP 2022; analysis/task4_evaluate.py, analysis/task4_ceiling.py; /projects/algl/dai.hany/task4/)

Seven Hugging Face encoders (bert-base-uncased, roberta-base, distilbert-base-uncased,
emilyalsentzer/Bio_ClinicalBERT, dmis-lab/biobert-v1.1, cardiffnlp/twitter-roberta-base,
allenai/scibert_scivocab_uncased) on four of the paper's classification tasks (AGNews, MNLI, QNLI,
RTE), with [CLS] and mean pooling. Features from scripts/task4_extract.py at its defaults: the last
hidden layer, maximum length 256, a seeded sample of 10,000 training examples that does not depend
on the encoder (RTE's whole training split of 2,490, so its three seeds see the same examples); 3
sample seeds; 504 scores. Code 6dd0f0c; extraction Slurm 10673386 to 10673392 (one gpu-partition job
per encoder), scoring 10673657 (short partition). Gold: the paper's Table 2
(configs/task4/bassignana2022_table2.tsv, checked against the paper's own correlations by
analysis/task4_gold_check.py), frozen and fully fine-tuned means over 5 seeds. A choice ties with
the best within 0.1 points or inside a two-sided 95% interval from the published SDs, a rule fixed
before any score. The paper's Airline and SciERC tasks were not run in this pass; on 2026-09-30
Airline was added and SciERC excluded (13.1). Published-table issues: the RTE mean-pooled rows
reproduce the paper's Pearson only to 0.605
and 0.581 against the printed 0.616 and 0.597, and the MNLI mean-pooled tuned SDs of the last four
models repeat SciERC's.

Files (md5): task4_eval_summary.tsv 17d4dfd7116bd9d2a0a4642719210c8d, task4_eval_cells.tsv
d1f2c4fe25d7d51d0a253dc50f3a3260, task4_eval_repro.tsv dab14daf29eb1ba817ab824f7b3e75f3,
task4_scores.jsonl 52ed7805e369eb479f5ca45afcc1cb34, task4_ceiling_report.md
dc37d1cc158b39359a646340948a52ba.

LogME reproduction (Spearman between our LogME, mean over seeds, and the published LogME over the 7
encoders):

| task | pooling | Spearman |
|---|---|---|
| agnews | cls | +0.9286 |
| agnews | mean | +0.8214 |
| mnli | cls | +0.4144 |
| mnli | mean | +0.5000 |
| qnli | cls | +0.6786 |
| qnli | mean | +0.5714 |
| rte | cls | +0.5714 |
| rte | mean | +0.6487 |

Estimators against the published gold (4 tasks x 2 poolings x 3 seeds; regret in points):

| estimator | gold | rho | tau-b | pairwise accuracy | top-1 | tied with best | regret mean / max | seed stability |
|---|---|---|---|---|---|---|---|---|
| hscore | frozen | +0.7649 | +0.6111 | 0.8548 | 16/24 | 19/24 | 1.05 / 4.06 | 0.9444 |
| hscore | tuned | +0.2098 | +0.1825 | 0.5931 | 4/24 | 4/24 | 3.37 / 6.90 | 0.9444 |
| hscore_shrunk | frozen | +0.7619 | +0.6310 | 0.8437 | 15/24 | 21/24 | 0.86 / 4.06 | 0.9286 |
| hscore_shrunk | tuned | +0.2143 | +0.1944 | 0.6194 | 2/24 | 5/24 | 3.84 / 6.90 | 0.9286 |
| logme | frozen | +0.7440 | +0.6071 | 0.8317 | 14/24 | 17/24 | 0.94 / 4.06 | 0.9524 |
| logme | tuned | +0.2068 | +0.1865 | 0.6070 | 7/24 | 10/24 | 3.07 / 5.87 | 0.9524 |

Reference rankings from the published table alone (analysis/task4_ceiling.py, commit af372a3; one
ranking per task and pooling): the frozen oracle ranks by the published frozen means; best average
ranks by mean tuned rank on the other published tasks, same pooling.

| ranking | gold | rho | tau-b | pairwise accuracy | top-1 | tied with best | regret mean / max |
|---|---|---|---|---|---|---|---|
| published_logme | frozen | +0.7829 | +0.6824 | 0.8920 | 3/8 | 5/8 | 1.38 / 4.61 |
| loto_best_average | frozen | +0.3770 | +0.2717 | 0.6447 | 2/8 | 3/8 | 2.43 / 5.54 |
| frozen_oracle | tuned | +0.3884 | +0.2857 | 0.6821 | 2/8 | 3/8 | 2.31 / 5.87 |
| published_logme | tuned | +0.5659 | +0.4428 | 0.7626 | 2/8 | 3/8 | 2.84 / 6.16 |
| loto_best_average | tuned | +0.5363 | +0.4598 | 0.7275 | 0/8 | 2/8 | 1.71 / 3.84 |

Tuned winners: RoBERTa on all six NLI settings, DistilBERT on both AGNews settings. BioBERT, never a
tuned winner, is H-score's pick in 11 of 24 rankings and LogME's in 15.

_Read: against frozen performance H-score ranks the encoders best (rho +0.7649, top-1 16/24),
narrowly ahead of LogME (+0.7440), as on StudentBERT. Against full fine-tuning both fall (+0.2098
and +0.2068) and pick the tuned winner in 4 and 7 of 24 rankings, with seed stability 0.9444 and
0.9524, so seed spread does not flag the failure. Exact knowledge of frozen performance picks the
tuned winner in 2 of 8 settings (rho +0.3884), so frozen performance is itself a weak guide to
fine-tuned performance here. The best-average rule has the lowest mean regret against tuned gold
(1.71 points) but never picks the winner. Our LogME reproduces the published ranking strongly on
AGNews and partly on the NLI tasks, and ranks tuned performance worse than the published LogME
(+0.5659 on the same settings)._
### 13.1 Airline added, SciERC excluded (2026-09-30; scripts/task4_extract.py at 7b1cfb7; /projects/algl/dai.hany/task4/)

Data: Kaggle's Tweets.csv (crowdflower/twitter-airline-sentiment, md5
2fa808ea99b32814ccd64d7097d935f2, 14,640 tweets), split by the authors' own converter
(mainlp/logme-nlp, commit 0046c725, project/src/tasks/sentiment/convert.py -rs 4012, run in a
separate clone because it is GPL-3.0; Slurm 10709670) into train 10,248 (md5
b0fa4865e8d442b5e2146715e7a84c10), dev 1,464 (3d396e482e100a1274ccaecbc0d14d07) and test 2,928
(88c93304b94179117fbadfc72fa5d3a9). The paper scores LogME on the train split and reports frozen and
tuned performance on dev; its gold rows are already in the table above.

Setting: the same seven hub encoders, none pretrained on the target data; budget 10,000 of the
10,248 training tweets, a seeded sample that does not depend on the encoder; sample seeds 42, 1 and
2; no training (frozen features; the tuned gold is the paper's fine-tuning); input the tweet text as
the converter leaves it, last hidden layer, [CLS] and the mean over non-padding subwords including
[CLS] and [SEP] (the authors average word vectors and skip special tokens), maximum length 256.
Extraction: 7 gpu-partition jobs (logs t4x_*.log in the folder above), every feature file recording
the split's md5; scoring Slurm 10716202 (126 new scores, all converged); evaluation 10716582.

Reproduction of the results above: the scores file grew from 504 to 630 lines and its first 504
lines hash to 52ed7805e369eb479f5ca45afcc1cb34, the 4-task file; rerun with --tasks agnews mnli qnli
rte the evaluation reproduces all four of its outputs byte for byte (summary
17d4dfd7116bd9d2a0a4642719210c8d), and the ceiling's default report reproduces too
(dc37d1cc158b39359a646340948a52ba).

Files (md5): task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_eval_airline_summary.tsv
753d37b09376ed5b573a0ccfaa34d8e2, task4_eval_airline_repro.tsv c525a004ba2d7777c3f9480feeb523f7,
task4_eval_10_summary.tsv b5544568e4b1db985c0932156f8647fd, task4_ceiling_10_cells.tsv
04675b03fdfb32317e3502589c06f1fe, task4_ceiling_10_report.md 74e28a41113bddbbca88b0376824124f.

Airline, 2 poolings x 3 seeds (LogME reproduction: Spearman +1.0000 for [CLS] and +1.0000 for mean
pooling):

| estimator | gold | rho | tau-b | pairwise accuracy | top-1 | tied with best | regret mean / max | seed stability |
|---|---|---|---|---|---|---|---|---|
| hscore | frozen | +0.9464 | +0.8571 | 0.9472 | 6/6 | 6/6 | 0.00 / 0.00 | 1.0000 |
| hscore | tuned | +0.8750 | +0.7619 | 0.9349 | 6/6 | 6/6 | 0.00 / 0.00 | 1.0000 |
| hscore_shrunk | frozen | +0.9464 | +0.8571 | 0.9472 | 6/6 | 6/6 | 0.00 / 0.00 | 1.0000 |
| hscore_shrunk | tuned | +0.8750 | +0.7619 | 0.9349 | 6/6 | 6/6 | 0.00 / 0.00 | 1.0000 |
| logme | frozen | +0.9464 | +0.8571 | 0.9472 | 6/6 | 6/6 | 0.00 / 0.00 | 1.0000 |
| logme | tuned | +0.8750 | +0.7619 | 0.9349 | 6/6 | 6/6 | 0.00 / 0.00 | 1.0000 |

All five tasks run, 10 settings x 3 seeds (the 8-setting rows are the table above):

| estimator | gold | rho | tau-b | pairwise accuracy | top-1 | tied with best | regret mean / max | seed stability |
|---|---|---|---|---|---|---|---|---|
| hscore | frozen | +0.8012 | +0.6603 | 0.8733 | 22/30 | 25/30 | 0.84 / 4.06 | 0.9556 |
| hscore | tuned | +0.3429 | +0.2984 | 0.6615 | 10/30 | 10/30 | 2.70 / 6.90 | 0.9556 |
| hscore_shrunk | frozen | +0.7988 | +0.6762 | 0.8644 | 21/30 | 27/30 | 0.69 / 4.06 | 0.9429 |
| hscore_shrunk | tuned | +0.3464 | +0.3079 | 0.6825 | 8/30 | 11/30 | 3.07 / 6.90 | 0.9429 |
| logme | frozen | +0.7845 | +0.6571 | 0.8548 | 20/30 | 23/30 | 0.75 / 4.06 | 0.9619 |
| logme | tuned | +0.3405 | +0.3016 | 0.6725 | 13/30 | 16/30 | 2.46 / 5.87 | 0.9619 |

Reference rankings from the published table on the same 10 settings (analysis/task4_ceiling.py
--also_run airline):

| ranking | gold | rho | tau-b | pairwise accuracy | top-1 | tied with best | regret mean / max |
|---|---|---|---|---|---|---|---|
| published_logme | frozen | +0.8156 | +0.7173 | 0.9031 | 5/10 | 7/10 | 1.11 / 4.61 |
| loto_best_average | frozen | +0.3863 | +0.2954 | 0.6580 | 4/10 | 5/10 | 1.94 / 5.54 |
| frozen_oracle | tuned | +0.5036 | +0.4095 | 0.7457 | 4/10 | 5/10 | 1.85 / 5.87 |
| published_logme | tuned | +0.6277 | +0.5066 | 0.7971 | 4/10 | 5/10 | 2.27 / 6.16 |
| loto_best_average | tuned | +0.5137 | +0.4459 | 0.7253 | 2/10 | 4/10 | 1.37 / 3.84 |

SciERC is excluded. The authors' repository has no SciERC converter (project/src/tasks/relclass
holds only run scripts), so its entity-marked splits are not available, and the paper's LogME reads
the markers as plain text while its classifiers add them as special tokens. Under the tie rule
above, SciBERT, the domain-matched encoder, is also top-equivalent to the tuned best (BioBERT) in
both poolings, so SciERC could not show a domain-matched failure.

_Read: on Airline the domain-matched encoder is the right pick in both regimes and every estimator
makes it: Twitter-RoBERTa is the sole frozen best and the tuned best, tied with RoBERTa, and
H-score, its shrunk form and LogME pick it in all 6 rankings with zero regret and seed stability 1.
Frozen and tuned rankings agree there (frozen oracle rho +0.9643 against tuned gold in both
poolings), so adding Airline raises every estimator's rank correlation and lowers its mean regret:
H-score against tuned gold reaches rho +0.3429 and top-1 10/30 (LogME +0.3405, 13/30), and the
frozen oracle picks the tuned winner in 4/10 settings (2/8 above). The best-average rule keeps the
lowest mean tuned regret (1.37 points) and picks the winner only on the two Airline settings. The
failure review's fixed targets are defined on the 8 settings above._

_End of consolidated results._

## 14. Paper B tasks (Prof. Hazra and Dr. Dinesh, 2026-11-30)

Task: Prof. Hazra with Dr. Dinesh (task list of 2026-11-30, Paper B): experiments C1 to C7,
statistics D1 to D6 on the existing results, written as reusable scripts and rerun on new results as
they arrive, checks E1 to E3 and a summary figure F1, recorded under the task identifiers. 14.1 to
14.7 record D1 to D5, E3 and F1 from one run of analysis/paperB_stats.py; C1 to C7, D6, E1 and E2
follow as further subsections, and reruns on new results as new subsections that name the task
again. Design: docs/paperB_stats_design.md (commit 5c09bde) fixed every quantity, interval and
wording rule before analysis/paperB_stats.py existed (commit 0542df5); the inputs exist only on the
cluster, so the script was not run on real data before job 12270247 (its tests, 14 passed and 0
failed, ran in the same job). Evidence class: descriptive. Every number derives from results
recorded in 12.3, 12.7, 12.10 to 12.12, 12.15 to 12.20, 13 and 13.1, of which the script reproduced
35 (it stops otherwise), so the new intervals add uncertainty to retrospective and post hoc results
and do not make them confirmatory. Deviation from the design, stated in the report: on KT, agreement
with frozen performance is rank correlation only. Limitation of the script for reruns: its E3 quotes
must occur once in RESULTS.md, and this section repeats them, so the rerun version must count them
before section 14. Placed after the end marker of the consolidated results so that no earlier
section's text, and no md5 that pins one, changes.

Files (md5): paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9, paperB_stats.py
ac3eefdebfc1b37130fc8a3374f6fe49, test_paperB_stats.py 555e5fde216fc62f5a449b690091688d,
warning_metrics.py fb52474862374e4eadc13f2890ac21cb, task4_evaluate.py
bcb74e0ded1b80212dba8e2a3b9d71b5, task4_ceiling.py b6c823404ae81070a38f398e326753ca,
evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, paperB_stats_report.md
babdaed8397279d59af785c86fc0bcd5, paperB_stats.tsv a83e299473e9e669297debd62cca2885,
paperB_stats_f1.pdf 4df048f75337b2ad89d350393ce11c3f, paperB_stats_f1.png
61e2451c507d29aa644d15b252d81eab, executions.tsv 92a3e5250b50727f911fe6f09d4b225b,
estimators_cells.tsv 3a69311ffa9b0d90befdb7287f4ce632, frozen_gold_cells.tsv
46008bbac2b0e3fba6b62b7f52359d73, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7,
trajectories.tsv e93329cbc69ae8a3af843c544d43793b, warning_metrics.tsv
e0f40b73114194830b854e155a47c4b7, warning_metrics_coverage.tsv 4865675cb63b56d50ed18ccb719bb505,
task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, bassignana2022_table2.tsv
62dee49cdd471e280430885e28d6dd9d.

Two lines of the report, in 14.3 and 14.4, are kept outside the repository; every other line
is verbatim.

Report as written by analysis/paperB_stats.py, split at its parts into 14.1 to 14.7, each part's
heading becoming the subsection title; its closing file list and reproduction checks end 14.7. Its
header:

Design docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9 (committed before this script). Descriptive: every number derives from results already recorded. Intervals: cluster bootstrap over targets (KT) or tasks (NLP), 20,000 resamples, random.Random(0), percentile 95%, then the leave-one-cluster-out range; cells read value [interval]; range.

Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, estimators_cells.tsv 3a69311ffa9b0d90befdb7287f4ce632, frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, trajectories.tsv e93329cbc69ae8a3af843c544d43793b, warning_metrics.tsv e0f40b73114194830b854e155a47c4b7, warning_metrics_coverage.tsv 4865675cb63b56d50ed18ccb719bb505, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d.

Reproduction checks: all passed (listed at the end).

### 14.1 D1. Practical significance of each failure

Ratio: regret over the pooled seed SD of the pick and the best (KT: sample SD of 6 fine-tuning seeds; NLP: published SD of 5 seeds). KT also gives the SD of the per-seed paired differences and the seeds on which the best beats the pick.

| domain | estimator | target or setting | seed | pick | best | regret | seed SD | ratio | paired SD | ratio | best ahead | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KT | hscore | algebra2005 | 42 | src:ednet | src:junyi | 0.0103 | 0.0025 | 4.12 | 0.0040 | 2.59 | 6/6 |  |
| KT | hscore | algebra2006 | 42 | src:algebra2006 | src:junyi | 0.0017 | 0.0011 | 1.51 | 0.0014 | 1.23 | 6/6 |  |
| KT | hscore | algebra2006 | 1 | src:algebra2006 | src:junyi | 0.0017 | 0.0011 | 1.51 | 0.0014 | 1.23 | 6/6 |  |
| KT | hscore | algebra2006 | 2 | src:algebra2006 | src:junyi | 0.0017 | 0.0011 | 1.51 | 0.0014 | 1.23 | 6/6 |  |
| KT | hscore | assist2017 | 42 | src:assist2017 | src:ednet | 0.0030 | 0.0021 | 1.39 | 0.0014 | 2.06 | 6/6 |  |
| KT | hscore | assist2017 | 1 | src:assist2017 | src:ednet | 0.0030 | 0.0021 | 1.39 | 0.0014 | 2.06 | 6/6 |  |
| KT | hscore | assist2017 | 2 | src:assist2017 | src:ednet | 0.0030 | 0.0021 | 1.39 | 0.0014 | 2.06 | 6/6 |  |
| KT | hscore | bridge2006 | 42 | src:bridge2006 | src:junyi | 0.0005 | 0.0014 | 0.38 | 0.0026 | 0.20 | 4/6 | tied |
| KT | hscore | bridge2006 | 1 | src:bridge2006 | src:junyi | 0.0005 | 0.0014 | 0.38 | 0.0026 | 0.20 | 4/6 | tied |
| KT | hscore | bridge2006 | 2 | src:bridge2006 | src:junyi | 0.0005 | 0.0014 | 0.38 | 0.0026 | 0.20 | 4/6 | tied |
| KT | logme | algebra2005 | 42 | src:ednet | src:junyi | 0.0103 | 0.0025 | 4.12 | 0.0040 | 2.59 | 6/6 |  |
| KT | logme | algebra2006 | 42 | src:algebra2006 | src:junyi | 0.0017 | 0.0011 | 1.51 | 0.0014 | 1.23 | 6/6 |  |
| KT | logme | algebra2006 | 1 | src:algebra2006 | src:junyi | 0.0017 | 0.0011 | 1.51 | 0.0014 | 1.23 | 6/6 |  |
| KT | logme | algebra2006 | 2 | src:algebra2006 | src:junyi | 0.0017 | 0.0011 | 1.51 | 0.0014 | 1.23 | 6/6 |  |
| KT | logme | assist2017 | 42 | src:assist2017 | src:ednet | 0.0030 | 0.0021 | 1.39 | 0.0014 | 2.06 | 6/6 |  |
| KT | logme | assist2017 | 1 | src:assist2017 | src:ednet | 0.0030 | 0.0021 | 1.39 | 0.0014 | 2.06 | 6/6 |  |
| KT | logme | assist2017 | 2 | src:assist2017 | src:ednet | 0.0030 | 0.0021 | 1.39 | 0.0014 | 2.06 | 6/6 |  |
| KT | logme | bridge2006 | 42 | src:bridge2006 | src:junyi | 0.0005 | 0.0014 | 0.38 | 0.0026 | 0.20 | 4/6 | tied |
| KT | logme | bridge2006 | 1 | src:bridge2006 | src:junyi | 0.0005 | 0.0014 | 0.38 | 0.0026 | 0.20 | 4/6 | tied |
| KT | logme | bridge2006 | 2 | src:bridge2006 | src:junyi | 0.0005 | 0.0014 | 0.38 | 0.0026 | 0.20 | 4/6 | tied |
| KT | logme | ednet | 42 | src:bridge2006 | src:ednet | 0.0092 | 0.0014 | 6.44 | 0.0019 | 4.76 | 6/6 |  |
| NLP | hscore | agnews cls | 1 | cardiffnlp/twitter-roberta-base | distilbert-base-uncased | 0.62 | 0.44 | 1.40 | | | |  |
| NLP | hscore | agnews cls | 2 | cardiffnlp/twitter-roberta-base | distilbert-base-uncased | 0.62 | 0.44 | 1.40 | | | |  |
| NLP | hscore | agnews cls | 42 | cardiffnlp/twitter-roberta-base | distilbert-base-uncased | 0.62 | 0.44 | 1.40 | | | |  |
| NLP | hscore | agnews mean | 1 | roberta-base | distilbert-base-uncased | 2.15 | 1.28 | 1.68 | | | |  |
| NLP | hscore | agnews mean | 2 | roberta-base | distilbert-base-uncased | 2.15 | 1.28 | 1.68 | | | |  |
| NLP | hscore | agnews mean | 42 | roberta-base | distilbert-base-uncased | 2.15 | 1.28 | 1.68 | | | |  |
| NLP | hscore | mnli cls | 1 | dmis-lab/biobert-v1.1 | roberta-base | 5.87 | 0.32 | 18.37 | | | |  |
| NLP | hscore | mnli cls | 2 | dmis-lab/biobert-v1.1 | roberta-base | 5.87 | 0.32 | 18.37 | | | |  |
| NLP | hscore | mnli cls | 42 | dmis-lab/biobert-v1.1 | roberta-base | 5.87 | 0.32 | 18.37 | | | |  |
| NLP | hscore | mnli mean | 1 | dmis-lab/biobert-v1.1 | roberta-base | 5.68 | 2.93 | 1.94 | | | | copied SD |
| NLP | hscore | mnli mean | 42 | dmis-lab/biobert-v1.1 | roberta-base | 5.68 | 2.93 | 1.94 | | | | copied SD |
| NLP | hscore | qnli cls | 1 | dmis-lab/biobert-v1.1 | roberta-base | 3.66 | 0.16 | 22.42 | | | |  |
| NLP | hscore | qnli cls | 2 | dmis-lab/biobert-v1.1 | roberta-base | 3.66 | 0.16 | 22.42 | | | |  |
| NLP | hscore | qnli cls | 42 | dmis-lab/biobert-v1.1 | roberta-base | 3.66 | 0.16 | 22.42 | | | |  |
| NLP | hscore | qnli mean | 1 | dmis-lab/biobert-v1.1 | roberta-base | 3.98 | 0.35 | 11.39 | | | |  |
| NLP | hscore | qnli mean | 2 | dmis-lab/biobert-v1.1 | roberta-base | 3.98 | 0.35 | 11.39 | | | |  |
| NLP | hscore | qnli mean | 42 | dmis-lab/biobert-v1.1 | roberta-base | 3.98 | 0.35 | 11.39 | | | |  |
| NLP | hscore | rte mean | 1 | bert-base-uncased | roberta-base | 6.90 | 1.41 | 4.90 | | | |  |
| NLP | hscore | rte mean | 2 | bert-base-uncased | roberta-base | 6.90 | 1.41 | 4.90 | | | |  |
| NLP | hscore | rte mean | 42 | bert-base-uncased | roberta-base | 6.90 | 1.41 | 4.90 | | | |  |
| NLP | logme | agnews mean | 1 | roberta-base | distilbert-base-uncased | 2.15 | 1.28 | 1.68 | | | |  |
| NLP | logme | agnews mean | 42 | roberta-base | distilbert-base-uncased | 2.15 | 1.28 | 1.68 | | | |  |
| NLP | logme | mnli cls | 1 | dmis-lab/biobert-v1.1 | roberta-base | 5.87 | 0.32 | 18.37 | | | |  |
| NLP | logme | mnli cls | 2 | dmis-lab/biobert-v1.1 | roberta-base | 5.87 | 0.32 | 18.37 | | | |  |
| NLP | logme | mnli cls | 42 | dmis-lab/biobert-v1.1 | roberta-base | 5.87 | 0.32 | 18.37 | | | |  |
| NLP | logme | mnli mean | 1 | dmis-lab/biobert-v1.1 | roberta-base | 5.68 | 2.93 | 1.94 | | | | copied SD |
| NLP | logme | mnli mean | 2 | dmis-lab/biobert-v1.1 | roberta-base | 5.68 | 2.93 | 1.94 | | | | copied SD |
| NLP | logme | mnli mean | 42 | dmis-lab/biobert-v1.1 | roberta-base | 5.68 | 2.93 | 1.94 | | | | copied SD |
| NLP | logme | qnli cls | 1 | dmis-lab/biobert-v1.1 | roberta-base | 3.66 | 0.16 | 22.42 | | | |  |
| NLP | logme | qnli cls | 2 | dmis-lab/biobert-v1.1 | roberta-base | 3.66 | 0.16 | 22.42 | | | |  |
| NLP | logme | qnli cls | 42 | dmis-lab/biobert-v1.1 | roberta-base | 3.66 | 0.16 | 22.42 | | | |  |
| NLP | logme | qnli mean | 1 | dmis-lab/biobert-v1.1 | roberta-base | 3.98 | 0.35 | 11.39 | | | |  |
| NLP | logme | qnli mean | 2 | dmis-lab/biobert-v1.1 | roberta-base | 3.98 | 0.35 | 11.39 | | | |  |
| NLP | logme | qnli mean | 42 | dmis-lab/biobert-v1.1 | roberta-base | 3.98 | 0.35 | 11.39 | | | |  |
| NLP | logme | rte cls | 1 | dmis-lab/biobert-v1.1 | roberta-base | 3.93 | 5.70 | 0.69 | | | | tied |
| NLP | logme | rte cls | 2 | dmis-lab/biobert-v1.1 | roberta-base | 3.93 | 5.70 | 0.69 | | | | tied |
| NLP | logme | rte cls | 42 | dmis-lab/biobert-v1.1 | roberta-base | 3.93 | 5.70 | 0.69 | | | | tied |

| domain | estimator | rankings | failures | below 1 SD | below 2 SD | mean regret | mean regret, ties as zero | tie margin |
|---|---|---|---|---|---|---|---|---|
| KT | hscore | 21 | 10 | 3 | 9 | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.0012 [0.0002, 0.0023]; 0.0008 to 0.0014 | 0.001 |
| KT | logme | 21 | 11 | 3 | 9 | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.0016 [0.0005, 0.0027]; 0.0013 to 0.0019 | 0.001 |
| NLP | hscore | 30 | 20 | 0 | 8 | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 0.1 |
| NLP | hscore, without copied-SD rows | | 18 | 0 | 6 | | | |
| NLP | logme | 30 | 17 | 3 | 8 | 2.46 [0.68, 4.37]; 1.63 to 3.07 | 2.06 [0.14, 4.23]; 1.13 to 2.58 | 0.1 |
| NLP | logme, without copied-SD rows | | 14 | 3 | 5 | | | |

KT median seed SD over the 49 target and source cells: 0.0011 AUC. MNLI mean-pooled models whose published tuned SD repeats SciERC's: allenai/scibert_scivocab_uncased, cardiffnlp/twitter-roberta-base, dmis-lab/biobert-v1.1, emilyalsentzer/Bio_ClinicalBERT. The 12.30 noise floor (0.0003 AUC, optimistic per 12.31) is quoted, not recomputed.

_Read: on KT, 10 of H-score's 21 rankings carry regret. 3 are within one seed SD (Bridge 2006, where
the pick is tied with the best) and 9 within two; the one failure above two SDs is Algebra 2005 at
seed 42 (4.12 seed SDs, 2.59 on the paired differences). The two failure targets sit between one and
two seed SDs: Algebra 2006 1.51 (1.23 paired) and ASSISTments 2017 1.39 (2.06 paired), the best
ahead on 6/6 seeds in both. H-score's mean regret, 0.0012 [0.0003, 0.0023], exceeds the 0.001 tie
margin in point estimate only, and the median seed SD of a candidate is 0.0011 AUC. LogME adds one
larger failure, EdNet at seed 42 (6.44). On NLP every H-score failure exceeds one published seed SD
(20 failures, 8 within two; without the two MNLI mean-pooled rows whose published SDs repeat
SciERC's, 18 and 6); LogME has 3 failures within one SD, all RTE with [CLS] pooling, where the pick
is tied with the best. The NLP SDs are the published ones over 5 seeds, not ours._

### 14.2 D2. Effective sample size and intervals for the headline numbers

Units: 7 KT targets (21 rankings), 5 NLP tasks (10 settings, 30 rankings); NLP8 drops Airline (4 tasks, 8 settings, 24 rankings). KT against frozen performance is available as rank correlation only (12.10 keeps per-target correlations, not per-seed frozen picks).

| domain | selector | quantity | count | value [95% CI]; leave-one-out range | units | rankings |
|---|---|---|---|---|---|---|
| KT | hscore | rho_tuned |  | +0.5221 [+0.3605, +0.6735]; +0.4762 to +0.5853 | 7 | 21 |
| KT | hscore | top1 | 11/21 | 0.5238 [0.1429, 0.8571]; 0.4444 to 0.6111 | 7 | 21 |
| KT | hscore | tied | 14/21 | 0.6667 [0.3333, 0.9524]; 0.6111 to 0.7778 | 7 | 21 |
| KT | hscore | regret |  | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 7 | 21 |
| KT | hscore | rho_frozen |  | +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274 | 7 | 7 |
| KT | hscore | gap_frozen_minus_tuned |  | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | 7 | 7 |
| KT | logme | rho_tuned |  | +0.4507 [+0.3044, +0.6071]; +0.3929 to +0.5020 | 7 | 21 |
| KT | logme | top1 | 10/21 | 0.4762 [0.1429, 0.8095]; 0.3889 to 0.5556 | 7 | 21 |
| KT | logme | tied | 13/21 | 0.6190 [0.2857, 0.9048]; 0.5556 to 0.7222 | 7 | 21 |
| KT | logme | regret |  | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 7 | 21 |
| KT | logme | rho_frozen |  | +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718 | 7 | 7 |
| KT | logme | gap_frozen_minus_tuned |  | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | 7 | 7 |
| KT | fewshot_ft_fit200_e5 | rho_tuned |  | +0.3027 [+0.0476, +0.5306]; +0.2282 to +0.4087 | 7 | 21 |
| KT | fewshot_ft_fit50_e5 | rho_tuned |  | +0.2211 [-0.0731, +0.4830]; +0.1528 to +0.3333 | 7 | 21 |
| KT | oracle | rho_tuned |  | +0.5510 [+0.3520, +0.7296]; +0.4881 to +0.6310 | 7 | 7 |
| KT | oracle | top1 | 5/7 | 0.7143 [0.4286, 1.0000]; 0.6667 to 0.8333 | 7 | 7 |
| KT | oracle | regret |  | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 7 | 7 |
| NLP | hscore | rho_tuned |  | +0.3429 [+0.1655, +0.6286]; +0.2098 to +0.3973 | 5 | 30 |
| NLP | hscore | top1 | 10/30 | 0.3333 [0.0333, 0.7000]; 0.1667 to 0.4167 | 5 | 30 |
| NLP | hscore | tied | 10/30 | 0.3333 [0.0333, 0.7000]; 0.1667 to 0.4167 | 5 | 30 |
| NLP | hscore | regret |  | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 5 | 30 |
| NLP | hscore | rho_frozen |  | +0.8012 [+0.6845, +0.9155]; +0.7649 to +0.8542 | 5 | 30 |
| NLP | hscore | top1_frozen | 22/30 | 0.7333 [0.3333, 1.0000]; 0.6667 to 0.9167 | 5 | 30 |
| NLP | hscore | regret_frozen |  | 0.84 [0.00, 1.98]; 0.34 to 1.05 | 5 | 30 |
| NLP | hscore | gap_frozen_minus_tuned |  | +0.4583 [+0.2429, +0.6655]; +0.3720 to +0.5551 | 5 | 30 |
| NLP | logme | rho_tuned |  | +0.3405 [+0.1643, +0.6083]; +0.2068 to +0.3988 | 5 | 30 |
| NLP | logme | top1 | 13/30 | 0.4333 [0.1000, 0.7667]; 0.2917 to 0.5417 | 5 | 30 |
| NLP | logme | tied | 16/30 | 0.5333 [0.1333, 0.9333]; 0.4167 to 0.6667 | 5 | 30 |
| NLP | logme | regret |  | 2.46 [0.68, 4.37]; 1.63 to 3.07 | 5 | 30 |
| NLP | logme | rho_frozen |  | +0.7845 [+0.6964, +0.8786]; +0.7440 to +0.8110 | 5 | 30 |
| NLP | logme | top1_frozen | 20/30 | 0.6667 [0.4333, 0.9000]; 0.5833 to 0.7500 | 5 | 30 |
| NLP | logme | regret_frozen |  | 0.75 [0.16, 1.40]; 0.43 to 0.94 | 5 | 30 |
| NLP | logme | gap_frozen_minus_tuned |  | +0.4440 [+0.2524, +0.5643]; +0.4092 to +0.5372 | 5 | 30 |
| NLP | oracle | rho_tuned |  | +0.5036 [+0.2286, +0.7643]; +0.3884 to +0.6116 | 5 | 10 |
| NLP | oracle | top1 | 4/10 | 0.4000 [0.1000, 0.7000]; 0.2500 to 0.5000 | 5 | 10 |
| NLP | oracle | regret |  | 1.85 [0.72, 3.10]; 1.36 to 2.31 | 5 | 10 |
| NLP8 | hscore | rho_tuned |  | +0.2098 [+0.1429, +0.2932]; +0.1706 to +0.2381 | 4 | 24 |
| NLP8 | hscore | top1 | 4/24 | 0.1667 [0.0000, 0.3750]; 0.0556 to 0.2222 | 4 | 24 |
| NLP8 | hscore | tied | 4/24 | 0.1667 [0.0000, 0.3750]; 0.0556 to 0.2222 | 4 | 24 |
| NLP8 | hscore | regret |  | 3.37 [1.99, 4.48]; 2.88 to 4.03 | 4 | 24 |
| NLP8 | hscore | rho_frozen |  | +0.7649 [+0.6488, +0.8780]; +0.7103 to +0.8234 | 4 | 24 |
| NLP8 | hscore | top1_frozen | 16/24 | 0.6667 [0.2500, 1.0000]; 0.5556 to 0.8889 | 4 | 24 |
| NLP8 | hscore | regret_frozen |  | 1.05 [0.00, 2.13]; 0.45 to 1.40 | 4 | 24 |
| NLP8 | hscore | gap_frozen_minus_tuned |  | +0.5551 [+0.4256, +0.7277]; +0.4722 to +0.6091 | 4 | 24 |
| NLP8 | logme | rho_tuned |  | +0.2068 [+0.1339, +0.2813]; +0.1726 to +0.2401 | 4 | 24 |
| NLP8 | logme | top1 | 7/24 | 0.2917 [0.0000, 0.5833]; 0.1667 to 0.3889 | 4 | 24 |
| NLP8 | logme | tied | 10/24 | 0.4167 [0.0000, 0.8333]; 0.2222 to 0.5556 | 4 | 24 |
| NLP8 | logme | regret |  | 3.07 [1.34, 4.82]; 2.17 to 3.85 | 4 | 24 |
| NLP8 | logme | rho_frozen |  | +0.7440 [+0.6845, +0.8199]; +0.7044 to +0.7659 | 4 | 24 |
| NLP8 | logme | top1_frozen | 14/24 | 0.5833 [0.3750, 0.8750]; 0.4444 to 0.6667 | 4 | 24 |
| NLP8 | logme | regret_frozen |  | 0.94 [0.23, 1.72]; 0.57 to 1.25 | 4 | 24 |
| NLP8 | logme | gap_frozen_minus_tuned |  | +0.5372 [+0.4866, +0.5744]; +0.5218 to +0.5615 | 4 | 24 |
| NLP8 | oracle | rho_tuned |  | +0.3884 [+0.1786, +0.5982]; +0.3036 to +0.4940 | 4 | 8 |
| NLP8 | oracle | top1 | 2/8 | 0.2500 [0.0000, 0.5000]; 0.1667 to 0.3333 | 4 | 8 |
| NLP8 | oracle | regret |  | 2.31 [1.25, 3.38]; 1.81 to 2.71 | 4 | 8 |

Warning rule at epoch 3, Wilson 95% beside the task-cluster interval:

| seed set | caught | Wilson | cluster [95% CI]; range | false alarms | Wilson | cluster [95% CI]; range |
|---|---|---|---|---|---|---|
| 42,1,2 | 18/20 | 0.70 to 0.97 | 0.90 [0.73, 1.00]; 0.86 to 1.00 | 4/10 | 0.17 to 0.69 | 0.40 [0.00, 1.00]; 0.14 to 0.75 |
| 3,4,5 | 16/18 | 0.67 to 0.97 | 0.89 [0.73, 1.00]; 0.85 to 1.00 | 8/12 | 0.39 to 0.86 | 0.67 [0.53, 1.00]; 0.60 to 0.83 |
| 6,7,8 | 18/20 | 0.70 to 0.97 | 0.90 [0.73, 1.00]; 0.86 to 1.00 | 3/10 | 0.11 to 0.60 | 0.30 [0.00, 0.67]; 0.14 to 0.50 |

_Read: the effective sample is 7 KT targets and 5 NLP tasks (4 in the 8-setting set), so the
intervals are wide (H-score's KT top-1 share 0.5238 [0.1429, 0.8571]), and counts over 21 or 30
rankings are not independent, since the three estimator seeds of a target share one gold. The
paper's central gap holds with these intervals: H-score's rank correlation with frozen performance
exceeds that with the fine-tuned gold by +0.2806 [+0.1412, +0.4388] on KT and +0.4583 [+0.2429,
+0.6655] on NLP (LogME +0.2806 on KT and +0.4440 [+0.2524, +0.5643] on NLP; the equal KT values come
from different per-target gaps with the same sum, checked against the per-target table of 12.10).
The frozen reference selector's regret is 0.0007 [0.0000, 0.0015] on KT and 1.85 [0.72, 3.10] on
NLP. The warning rule's epoch-3 catch rate on seeds 42, 1, 2 is 0.90 [0.73, 1.00] by task cluster
(Wilson 0.70 to 0.97), while its false-alarm rate on the same set spans 0.00 to 1.00._

### 14.3 D3. Which failure target is robust

| target | H-score picks (seeds 1, 2, 42) | mean regret | ratio to seed SD | best ahead | frozen reference pick | its regret | learner bootstrap, test (RESULTS.md) | reading |
|---|---|---|---|---|---|---|---|---|
| assist2017 | src:assist2017, src:assist2017, src:assist2017 | 0.0030 | 1.39, 1.39, 1.39 | 6/6 | src:assist2017 | 0.0030 | EdNet +0.0030 [+0.0003, +0.0057] | robust failure (interval excludes zero, best ahead on 6/6 seeds) |
| algebra2006 | src:algebra2006, src:algebra2006, src:algebra2006 | 0.0017 | 1.51, 1.51, 1.51 | 6/6 | src:algebra2006 | 0.0017 | Junyi +0.0017 [-0.0001, +0.0035] | near-tie (interval includes zero) |

_Read: by the design's rule, ASSISTments 2017 is the robust failure and Algebra 2006 a near-tie, as
D3 asks. Two qualifiers apply: on Algebra
2006 Junyi beats the own encoder on 6 of 6 fine-tuning seeds and the regret (0.0017) exceeds the
0.001 tie margin, so it is a near-tie across resampled test learners, not across seeds; and
ASSISTments 2017's lower bound (+0.0003) lies below that margin. The frozen reference selector picks
the own encoder on both targets, so its second miss is the same near-tie. The skill-table control
(C1) may change this reading._

### 14.4 D4. The warning signal as a detector, toned down

Post hoc and exploratory (12.20, 12.32). Recomputed with analysis/warning_metrics.py; with the pinned inputs every detector and coverage row equals the 12.20 files.

| data | signal | base rate | precision | AUROC [95% CI] |
|---|---|---|---|---|
| StudentBERT | epoch 1 | 0.33 | 0.25 | 0.53 [0.22, 1.00] |
| StudentBERT | epoch 2 | 0.33 | 0.67 | 0.84 [0.46, 1.00] |
| StudentBERT | epoch 3 | 0.33 | 0.67 | 0.83 [0.00, 1.00] |
| StudentBERT | frozen margin | 0.33 | -- | 0.56 [0.05, 0.91] |
| 42,1,2 | epoch 1 | 0.67 | 0.83 | 0.69 [0.00, 1.00] |
| 42,1,2 | epoch 2 | 0.67 | 0.72 | 0.54 [0.00, 1.00] |
| 42,1,2 | epoch 3 | 0.67 | 0.81 | 0.66 [0.00, 1.00] |
| 42,1,2 | frozen margin | 0.67 | -- | 0.66 [0.23, 0.90] |
| 3,4,5 | epoch 1 | 0.60 | 0.70 | 0.62 [0.17, 0.95] |
| 3,4,5 | epoch 2 | 0.60 | 0.77 | 0.66 [0.19, 0.95] |
| 3,4,5 | epoch 3 | 0.60 | 0.67 | 0.60 [0.33, 0.88] |
| 3,4,5 | frozen margin | 0.60 | -- | 0.56 [0.15, 0.82] |
| 6,7,8 | epoch 1 | 0.67 | 0.77 | 0.60 [0.03, 1.00] |
| 6,7,8 | epoch 2 | 0.67 | 0.83 | 0.77 [0.36, 1.00] |
| 6,7,8 | epoch 3 | 0.67 | 0.86 | 0.82 [0.39, 1.00] |
| 6,7,8 | frozen margin | 0.67 | -- | 0.72 [0.29, 0.93] |
| NLP, all three seed sets | epoch 1 | 0.64 | 0.77 | 0.64 [0.11, 0.94] |
| NLP, all three seed sets | epoch 2 | 0.64 | 0.77 | 0.65 [0.17, 0.94] |
| NLP, all three seed sets | epoch 3 | 0.64 | 0.77 | 0.68 [0.26, 0.93] |
| NLP, all three seed sets | frozen margin | 0.64 | -- | 0.65 [0.20, 0.88] |

Matched coverage: paired differences in mean regret, recomputed in every resample (following every recommendation is the chance comparison).

| data | epoch | followed | always | rule | margin, same number | rule minus always [95% CI]; range | rule minus margin [95% CI]; range |
|---|---|---|---|---|---|---|---|
| StudentBERT | 1 | 17/21 | 0.0012 | 0.0009 | 0.0014 | -0.0003 [-0.0013, +0.0002]; -0.0005 to +0.0001 | -0.0004 [-0.0021, +0.0003]; -0.0007 to +0.0001 |
| StudentBERT | 2 | 12/21 | 0.0012 | 0.0003 | 0.0014 | -0.0010 [-0.0019, -0.0001]; -0.0012 to -0.0006 | -0.0011 [-0.0046, +0.0000]; -0.0015 to -0.0005 |
| StudentBERT | 3 | 12/21 | 0.0012 | 0.0009 | 0.0014 | -0.0003 [-0.0014, +0.0004]; -0.0008 to +0.0000 | -0.0005 [-0.0014, +0.0000]; -0.0007 to -0.0002 |
| 42,1,2 | 1 | 7/30 | 2.70 | 0.31 | 3.80 | -2.39 [-4.15, -0.33]; -3.02 to -1.81 | -3.49 [-6.90, -0.92]; -5.82 to -3.02 |
| 42,1,2 | 2 | 5/30 | 2.70 | 2.76 | 5.31 | +0.06 [-3.74, +4.13]; -2.51 to +1.29 | -2.55 [-5.87, +0.00]; -2.55 to -1.72 |
| 42,1,2 | 3 | 8/30 | 2.70 | 0.54 | 3.32 | -2.16 [-4.15, -0.21]; -3.02 to -1.55 | -2.78 [-6.90, -0.58]; -5.47 to -2.34 |
| 3,4,5 | 1 | 10/30 | 2.37 | 0.55 | 3.24 | -1.82 [-3.51, -0.54]; -2.62 to -1.44 | -2.69 [-6.90, -0.49]; -3.45 to -1.88 |
| 3,4,5 | 2 | 8/30 | 2.37 | 0.27 | 4.05 | -2.11 [-3.56, -0.54]; -2.62 to -1.69 | -3.79 [-6.90, -0.84]; -6.18 to -2.65 |
| 3,4,5 | 3 | 6/30 | 2.37 | 0.72 | 3.45 | -1.66 [-3.56, -0.09]; -2.62 to -1.25 | -2.73 [-6.90, -0.26]; -5.47 to -1.49 |
| 6,7,8 | 1 | 8/30 | 2.70 | 1.22 | 3.08 | -1.47 [-3.33, +0.32]; -2.06 to -0.77 | -1.86 [-6.90, +0.36]; -3.09 to -1.56 |
| 6,7,8 | 2 | 7/30 | 2.70 | 0.31 | 2.96 | -2.39 [-4.08, -0.61]; -3.02 to -1.86 | -2.65 [-6.90, -0.28]; -5.82 to -1.89 |
| 6,7,8 | 3 | 9/30 | 2.70 | 0.31 | 3.39 | -2.39 [-4.15, -0.83]; -3.02 to -1.82 | -3.09 [-6.90, -0.29]; -4.48 to -2.64 |
| NLP, all three seed sets | 1 | 25/90 | 2.59 | 0.70 | 3.35 | -1.89 [-3.27, -0.49]; -2.49 to -1.35 | -2.65 [-6.90, -0.41]; -4.59 to -2.11 |
| NLP, all three seed sets | 2 | 20/90 | 2.59 | 0.90 | 3.69 | -1.68 [-3.24, +0.64]; -2.12 to -0.97 | -2.79 [-5.39, -0.89]; -4.64 to -2.27 |
| NLP, all three seed sets | 3 | 23/90 | 2.59 | 0.49 | 3.47 | -2.09 [-3.93, -0.49]; -2.89 to -1.57 | -2.97 [-6.90, -0.50]; -5.66 to -2.41 |

_Read: post hoc and exploratory (12.20, 12.32). As a detector the early signal is not shown to be
better than chance: every NLP AUROC interval includes 0.5 (pooled after three epochs 0.68 [0.26,
0.93]), and its precision after three epochs (0.67 to 0.86) sits close to the share overtaken (0.60
to 0.67). The decision it supports holds with paired intervals: after three epochs the
recommendations the rule follows have lower regret than following every recommendation on all three
NLP seed sets (-2.16 [-4.15, -0.21], -1.66 [-3.56, -0.09], -2.39 [-4.15, -0.83]; pooled -2.09
[-3.93, -0.49]) and lower than the same number with the largest frozen margins (pooled -2.97 [-6.90,
-0.50]). Following every recommendation is the chance comparison; the frozen-margin set does worse
than it (3.47 against 2.59 points, pooled), so it is a weak comparator. After two epochs seeds 42,
1, 2 show no difference (+0.06 [-3.74, +4.13]), and on StudentBERT only the two-epoch difference
excludes zero (-0.0010 [-0.0019, -0.0001]). Every interval rests on 5 task clusters (7 targets on
StudentBERT), and the seed sets are not independent replications: seeds 6, 7, 8 repeat the H-score
picks and labels of seeds 42, 1, 2 in all 10 settings (12.19). This narrows the 12.16 reading of the
fixed rule as a strong detector._

### 14.5 D5. Why the short proxy ranks poorly while the warning rule works

Budgets: the proxy (scripts/fewshot_proxy.py) fine-tunes on 50 or 200 learners of the training split for 5 epochs under its own warm-up and decay schedule and is scored by its best epoch on 100 other training learners; the rule reads validation AUC after epochs 1 to 3 of the full fine-tune (N=3000, or the whole training split on the five smaller targets) under the 20-epoch schedule. Data size, epochs and schedule differ together, so this comparison cannot say which of them matters; and the rule answers a narrower question (keep one pick or not) than ranking all candidates.

| ranking from | rho [95% CI]; range | top-1 | regret [95% CI]; range |
|---|---|---|---|
| fewshot_ft_fit200_e5 | +0.3027 [+0.0476, +0.5306]; +0.2282 to +0.4087 | 5/21 | 0.0036 [0.0016, 0.0059]; 0.0027 to 0.0041 |
| fewshot_ft_fit50_e5 | +0.2211 [-0.0731, +0.4830]; +0.1528 to +0.3333 | 3/21 | 0.0038 [0.0019, 0.0059]; 0.0032 to 0.0043 |
| validation, epoch 1 | +0.4610 [+0.2382, +0.6362]; +0.3990 to +0.5577 | 8/21 | 0.0018 [0.0007, 0.0029]; 0.0013 to 0.0020 |
| validation, epoch 2 | +0.5153 [+0.2840, +0.7262]; +0.4603 to +0.5873 | 13/21 | 0.0010 [0.0002, 0.0025]; 0.0003 to 0.0012 |
| validation, epoch 3 | +0.6885 [+0.5318, +0.8113]; +0.6565 to +0.7557 | 18/21 | 0.0006 [0.0000, 0.0016]; 0.0001 to 0.0007 |

The rule's own question on StudentBERT (does H-score's pick still lead at epoch k): epoch 1: caught 1 of 7 overtaken, false alarms 3 of 14; epoch 2: caught 6 of 7 overtaken, false alarms 3 of 14; epoch 3: caught 6 of 7 overtaken, false alarms 3 of 14.

_Read: descriptive, StudentBERT only. The early validation ranking agrees with the fine-tuned gold
far better than the short proxy: rho +0.4610 after one epoch, +0.5153 after two and +0.6885 after
three (18/21 top-1, regret 0.0006), against +0.3027 and +0.2211 for the proxy on 200 and 50 learners
(5/21 and 3/21 top-1) and +0.5221 for H-score (D2). A short fine-tune is therefore informative when
it is the start of the real run on the full training data; how the proxy is run (fewer learners, its
own short schedule, scoring on 100 training learners by its best epoch) is what differs, and this
comparison cannot say which of these matters. The early-ranking agreement is optimistic: each
decision's validation scores come from the fine-tune whose seed is one of the six averaged into the
gold, so the two share a run (as for the StudentBERT floor, 12.31); this was not stated in the
design or the report. The rule asks a narrower question, whether H-score's pick still leads: it
catches 1 of 7 overtaken picks after one epoch and 6 of 7 after two and three, with 3 of 14 false
alarms throughout._

### 14.6 E3. Pre-specified against exploratory analyses (Paper B sections)

Classes as fixed in the design; each row's evidence occurs exactly once in RESULTS.md.

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 12.3 | estimator evaluation | descriptive | no | "includes zero or the gap is within 0.001 AUC (above the largest measured rerun" |
| 12.4 | own-encoder failure | post hoc | no | "### 12.4 The repeated failure: preference for the target's own encoder" |
| 12.5 | budget hypothesis | post hoc | no | "### 12.5 Budget hypothesis for that failure (not supported)" |
| 12.6 | exposure test | designed before the run (rule in committed code, no docs/ file) | no | "analysis/exposure_report.py before any validation score existed; walltimes 6f8c756." |
| 12.7 | confidence signals and simple rules | descriptive | no | "Signals from analysis/estimator_signals.py over the 3 estimator seeds of each target" |
| 12.8 | fine-tuning trajectories | post hoc | no | "### 12.8 Fine-tuning trajectories and the validation check" |
| 12.9 | layer and skill-table diagnostic | post hoc | no | "### 12.9 Layer and skill-table diagnostic on Algebra 2006" |
| 12.10 | frozen gold | post hoc | no | "### 12.10 Frozen gold: logistic readouts on the estimators' features" |
| 12.11 | learner bootstrap, Algebra 2006 | post hoc | no | "### 12.11 Learner-level bootstrap of the Algebra 2006 validation and test splits" |
| 12.12 | learner bootstrap, other pairs | post hoc | no | "### 12.12 Learner-level bootstrap of the other two regret-bearing pairs" |
| 12.13 | signal pipeline v1 | designed before the run (no docs/ file) | no | "risk over the pairs it heads, abstain above 0.5 (fixed before any result)." |
| 12.14 | signal pipeline v2 | designed before the run (code commit, no docs/ file) | no | "Primary (fixed before results): head: frozen + early + history, noisy-OR risk" |
| 12.15 | Option 1 NLP test | pre-specified | yes | "The rule was fixed on 2026-10-13 (analysis/fixed_rule_eval.py), before any" |
| 12.16 | Option 1 supplement | post hoc | no | "Added after the 12.15 results were seen; it describes the same decisions" |
| 12.17 | fixed rule on StudentBERT | retrospective | no | "_Read: both rows are retrospective, because the rule was suggested by diagnostic D8" |
| 12.18 | phase 2 primary test | pre-specified | yes | "docs/phase2_amendment1.md, both committed before the fresh" |
| 12.18 | phase 2 supplement | post hoc (part B retrospective) | no | "Supplement, added after the results (analysis/phase2_supplement.py; part B is" |
| 12.19 | phase 3 primary test | pre-specified | yes | "The design, the generator and the evaluation were delivered before any" |
| 12.20 | epoch-3 flags, NLP seeds 42, 1, 2 | pre-specified (through 12.15) | yes | "otherwise abstain", fixed on 2026-10-13 before any NLP" |
| 12.20 | detector metrics and matched coverage | post hoc | no | "Added after the warning results were seen; no rule or decision changes." |
| 12.21 | PARC baseline | pre-specified | yes | "Settings fixed in docs/parc_design.md before any score:" |
| 12.32 | correction to 12.20 | descriptive | no | "seeds' fine-tunes existed. Descriptive; no number changes." |
| 13 | NLP encoder selection | designed before the run (tie rule, no docs/ file) | no | "the best within 0.1 points or inside a two-sided 95% interval from the published SDs" |
| 13.1 | Airline added | descriptive | no | "### 13.1 Airline added, SciERC excluded" |

_Read: of the 24 rows, 5 are pre-specified by a design or rule committed before their results:
12.15, the primary tests of 12.18 and 12.19, the epoch-3 flags of 12.20 on seeds 42, 1, 2 (through
12.15) and 12.21. Four rest on rules fixed before the run without a design file in docs/ (12.6,
12.13, 12.14 and section 13). The failure review (12.4, 12.5, 12.8 to 12.12) and the analyses added
after results (12.16, the 12.18 supplement, the 12.20 detector and coverage analysis) are post hoc,
12.17 is retrospective, and 12.3, 12.7, 12.32 and 13.1 are descriptive. The classes follow what
RESULTS.md states; where it states nothing about timing (12.3, 12.7, 13.1) the row says
descriptive._

### 14.7 F1. Shift and estimation parts of each estimator's regret (provisional)

Shift: the frozen reference selector's regret (KT logistic readout of 12.10; NLP published frozen means). Estimation: total minus shift. Normalized: divided by the regret of a random pick over the same candidates. Parts rounded separately need not add to the rounded total. Sections A1 and A2 of the task list were not received.

| domain | estimator | part | raw [95% CI]; range | normalized [95% CI]; range |
|---|---|---|---|---|
| KT | hscore | total | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.19 [0.06, 0.34]; 0.13 to 0.22 |
| KT | hscore | shift | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 0.10 [0.00, 0.19]; 0.05 to 0.12 |
| KT | hscore | est | +0.0006 [+0.0000, +0.0016]; +0.0001 to +0.0007 | +0.09 [+0.00, +0.28]; +0.01 to +0.13 |
| KT | hscore | per target (shift, estimation) | algebra2005 0.000000, +0.003445; algebra2006 0.001727, +0.000000; assist2009 0.000000, +0.000000; assist2017 0.002971, +0.000000; bridge2006 0.000000, +0.000527; ednet 0.000000, +0.000000; junyi 0.000000, +0.000000 | |
| KT | logme | total | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.25 [0.12, 0.40]; 0.21 to 0.30 |
| KT | logme | shift | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 0.10 [0.00, 0.19]; 0.05 to 0.12 |
| KT | logme | est | +0.0010 [+0.0001, +0.0022]; +0.0006 to +0.0012 | +0.15 [+0.01, +0.36]; +0.09 to +0.22 |
| KT | logme | per target (shift, estimation) | algebra2005 0.000000, +0.003445; algebra2006 0.001727, +0.000000; assist2009 0.000000, +0.000000; assist2017 0.002971, +0.000000; bridge2006 0.000000, +0.000527; ednet 0.000000, +0.003068; junyi 0.000000, +0.000000 | |
| NLP | hscore | total | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 0.80 [0.48, 1.11]; 0.70 to 0.91 |
| NLP | hscore | shift | 1.85 [0.72, 3.10]; 1.36 to 2.31 | 0.55 [0.23, 0.95]; 0.42 to 0.72 |
| NLP | hscore | est | +0.85 [+0.00, +1.78]; +0.47 to +1.06 | +0.25 [+0.00, +0.41]; +0.17 to +0.33 |
| NLP | logme | total | 2.46 [0.68, 4.37]; 1.63 to 3.07 | 0.73 [0.29, 1.15]; 0.53 to 0.91 |
| NLP | logme | shift | 1.85 [0.72, 3.10]; 1.36 to 2.31 | 0.55 [0.23, 0.95]; 0.42 to 0.72 |
| NLP | logme | est | +0.61 [-0.27, +1.74]; +0.05 to +0.92 | +0.18 [-0.14, +0.44]; +0.02 to +0.24 |
| NLP8 | hscore | total | 3.37 [1.99, 4.48]; 2.88 to 4.03 | 0.91 [0.69, 1.25]; 0.84 to 1.08 |
| NLP8 | hscore | shift | 2.31 [1.25, 3.38]; 1.81 to 2.71 | 0.62 [0.30, 1.09]; 0.50 to 0.88 |
| NLP8 | hscore | est | +1.06 [+0.00, +2.12]; +0.63 to +1.41 | +0.29 [+0.00, +0.42]; +0.20 to +0.39 |
| NLP8 | logme | total | 3.07 [1.34, 4.82]; 2.17 to 3.85 | 0.83 [0.42, 1.22]; 0.63 to 1.11 |
| NLP8 | logme | shift | 2.31 [1.25, 3.38]; 1.81 to 2.71 | 0.62 [0.30, 1.09]; 0.50 to 0.88 |
| NLP8 | logme | est | +0.76 [-0.33, +2.13]; +0.06 to +1.23 | +0.20 [-0.15, +0.49]; +0.02 to +0.28 |
| KT | hscore, ties as zero | total | 0.0012 [0.0002, 0.0023]; 0.0008 to 0.0014 | 0.17 [0.04, 0.32]; 0.12 to 0.21 |
| KT | hscore, ties as zero | shift | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 0.10 [0.00, 0.19]; 0.05 to 0.12 |
| KT | hscore, ties as zero | est | +0.0005 [+0.0000, +0.0015]; +0.0000 to +0.0006 | +0.07 [+0.00, +0.27]; +0.00 to +0.11 |
| KT | logme, ties as zero | total | 0.0016 [0.0005, 0.0027]; 0.0013 to 0.0019 | 0.24 [0.10, 0.39]; 0.19 to 0.28 |
| KT | logme, ties as zero | shift | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 0.10 [0.00, 0.19]; 0.05 to 0.12 |
| KT | logme, ties as zero | est | +0.0009 [+0.0000, +0.0022]; +0.0005 to +0.0011 | +0.14 [+0.00, +0.35]; +0.08 to +0.21 |
| NLP | hscore, ties as zero | total | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 0.80 [0.48, 1.11]; 0.70 to 0.91 |
| NLP | hscore, ties as zero | shift | 1.63 [0.28, 2.98]; 1.08 to 2.03 | 0.48 [0.09, 0.95]; 0.34 to 0.72 |
| NLP | hscore, ties as zero | est | +1.07 [+0.00, +2.45]; +0.47 to +1.34 | +0.32 [+0.00, +0.53]; +0.17 to +0.42 |
| NLP | logme, ties as zero | total | 2.06 [0.14, 4.23]; 1.13 to 2.58 | 0.61 [0.05, 1.15]; 0.37 to 0.91 |
| NLP | logme, ties as zero | shift | 1.63 [0.28, 2.98]; 1.08 to 2.03 | 0.48 [0.09, 0.95]; 0.34 to 0.72 |
| NLP | logme, ties as zero | est | +0.43 [-0.40, +1.70]; -0.17 to +0.71 | +0.13 [-0.19, +0.44]; -0.05 to +0.19 |

Random-pick regret: KT 0.0067 AUC, NLP 3.36 points (10 settings). The frozen references differ between domains (logistic readout on KT, published frozen results on NLP; E2).

Files: paperB_stats.tsv a83e299473e9e669297debd62cca2885, paperB_stats_f1.pdf 4df048f75337b2ad89d350393ce11c3f, paperB_stats_f1.png 61e2451c507d29aa644d15b252d81eab.

Reproduction checks passed: 12.20 warning_metrics.tsv and warning_metrics_coverage.tsv, every row; KT hscore rho_tuned +0.5221; KT hscore top1 11/21; KT hscore tied 14/21; KT hscore regret 0.0012; KT hscore rho_frozen +0.8027; KT logme rho_tuned +0.4507; KT logme top1 10/21; KT logme tied 13/21; KT logme regret 0.0017; KT logme rho_frozen +0.7313; KT fewshot_ft_fit200_e5 rho_tuned +0.3027; KT fewshot_ft_fit50_e5 rho_tuned +0.2211; KT oracle rho_tuned +0.5510; KT oracle top1 5/7; KT oracle regret 0.0007; NLP hscore rho_tuned +0.3429; NLP hscore top1 10/30; NLP hscore regret 2.70; NLP hscore rho_frozen +0.8012; NLP logme rho_tuned +0.3405; NLP logme top1 13/30; NLP logme regret 2.46; NLP logme rho_frozen +0.7845; NLP oracle rho_tuned +0.5036; NLP oracle top1 4/10; NLP oracle regret 1.85; NLP8 hscore rho_tuned +0.2098; NLP8 hscore top1 4/24; NLP8 hscore regret 3.37; NLP8 hscore rho_frozen +0.7649; NLP8 oracle rho_tuned +0.3884; NLP8 oracle top1 2/8; NLP8 oracle regret 2.31; 12.16 Wilson, epoch 3: 18/20 [70%, 97%] | 4/10 [17%, 69%].

_Read: provisional, since sections A1 and A2 of the task list were not received. On KT, H-score's
regret of 0.0012 AUC splits into 0.0007 from the frozen-to-fine-tuned shift and +0.0006 from
estimation (normalized by the random-pick regret of 0.0067 AUC, 0.19 = 0.10 + 0.09; parts are
rounded separately). The estimation part comes from two targets, Algebra 2005 (one estimator seed)
and Bridge 2006 (a tied pick), and the shift part from ASSISTments 2017 and Algebra 2006, the
near-tie of D3. For LogME on KT the shift is the smaller part (0.0007 against +0.0010; 0.10 against
+0.15 normalized), so most of the error comes from the shift for H-score, narrowly on KT, but not
for LogME on KT. On NLP, H-score's 2.70 points split into 1.85 shift and +0.85 estimation (0.80 =
0.55 + 0.25 of the random-pick regret of 3.36 points), and LogME's 2.46 into 1.85 and +0.61, whose
interval spans zero (-0.27 to +1.74). The KT shift interval reaches zero (0.0000 to 0.0015), and
every interval rests on 7 targets or 5 tasks. The frozen references differ between domains (logistic
readout on KT, published frozen results on NLP; E2)._

### 14.8 C1. Own-encoder skill-table control

Task: Prof. Hazra with Dr. Dinesh (task list of 2026-11-30, C1): the own encoder keeps its trained
skill embeddings while every foreign encoder starts its skill table at random, which alone could
explain why the own encoder leads at epoch 1 and then loses; reset the own encoder's table too and
report whether the failure mode survives. Design: docs/paperB_c1_skill_table_design.md (commit
5c09bde) fixed the treatment, the pilot gate, the three outcomes and both survival rules before any
C1 code or run existed. The table was removed from a copy of each own checkpoint by
tools/strip_skill_table.py (commit 0a68255; 3 tensors removed, 79 of 82 kept, per encoder); after
the pilot gate passed, the 42 fine-tunes (7 targets x 6 seeds, N=3000, 20 epochs, the grid recipe of
12.1) ran on 2026-12-01 with scripts/finetune_edubert.py as it was before commit bc69195.
analysis/paperB_c1_skill_table.py (commit 6c7cdd3) was written after the runs and was not run on
real data before job 12450238 (its 5 tests passed in job 12450225). Evidence class: pre-specified,
except that the estimator-side reset scores come from scripts/diagnose_logme.py runs of 2026-10-08
that predate the design; they were reused rather than rerun, had entered 12.13 as a feature, and had
been reported only for Algebra 2006 (12.9). Two readings the design left open were fixed in the
script before the run and are stated in the report: the failure rule uses an estimator's mean regret
over its three rankings, as in 12.12, and an encoder leads when it is ahead of every foreign encoder
at that epoch on that seed. Own-reset AUCs are the 4 dp values of the logs.

Files (md5): paperB_c1_skill_table_design.md 0e124aa5496c3d03376a0d0dbe36e21e,
paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, test_paperB_c1_skill_table.py
542dae18af8b83b576453b152a6f1f05, strip_skill_table.py f0fb305ec90ec66ae0407ff0b2925d6d,
gen_c1_ownreset_jobs.sh ec0b044ccbbd73a01f6aa492cea69968, c1_skill_table_report.md
32a0bf30092d1962d01e26b731e2cf5e, c1_skill_table_seeds.tsv cc8c2cde3678ec0c81f5cc89f6dfb81b,
c1_skill_table_rankings.tsv d37a929dfeab9e7f6a07e808fa020593, executions.tsv
92a3e5250b50727f911fe6f09d4b225b, early_ft_epochs.tsv 602d8f8e997384835453edcc45e8e6da,
tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f,
tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94,
tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c,
tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668,
tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl
20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd.

Report as written by analysis/paperB_c1_skill_table.py, its title replaced by this heading and its
headings lowered two levels:

Pre-specified in docs/paperB_c1_skill_table_design.md (0e124aa5496c3d03376a0d0dbe36e21e, committed before any C1 code or run). Gold: six-seed mean Track B N=3000 test AUC, pretrained view (7 sources), with own-reset in place of own where stated. Own-reset test and validation AUC are the 4 dp values of its logs (no W&B export read); the other sources' test AUC is the benchmark value. The 42 C1 runs used scripts/finetune_edubert.py as it was before bc69195. Estimator scores: final layer of tg1_layerdiag7_kt_<target>.jsonl (scripts/diagnose_logme.py, 2026-10-08, before the design), reused rather than rerun; the reset scores of all 7 targets existed then and entered 12.13 as a feature, while only Algebra 2006 was reported (12.9); the outcome 3 metrics are new.

Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, early_ft_epochs.tsv 602d8f8e997384835453edcc45e8e6da, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd. Code: paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, warning_metrics.py fb52474862374e4eadc13f2890ac21cb, reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314.

Checks passed: the layer files' trained-table final layer reproduces 12.3 (H-score rho +0.5221, top-1 11/21, regret 0.0012; LogME +0.4507, 10/21, 0.0017); the reset and trained L6 rows of 12.9 reproduce; the early epoch file reproduces the 12.8 epoch 1, 2, 3 and 20 rows; 42 C1 logs, one per target and seed, each with 20 epochs, a test AUC and the expected run name; early epoch test AUC equals executions for every run.

#### Outcome 1: fine-tuned test AUC

| target | own-reset minus own | seed range | seeds own-reset higher | own-reset rank (own's rank) among 7 |
|---|---|---|---|---|
| assist2017 | -0.0027 | -0.0055 to +0.0001 | 1/6 | 3 (2) |
| ednet | -0.0028 | -0.0038 to -0.0009 | 0/6 | 1 (1) |
| junyi | -0.0010 | -0.0034 to +0.0003 | 2/6 | 2 (2) |
| algebra2005 | -0.0065 | -0.0173 to +0.0000 | 1/6 | 7 (3) |
| bridge2006 | -0.0008 | -0.0012 to -0.0003 | 0/6 | 2 (2) |
| assist2009 | -0.0021 | -0.0048 to +0.0005 | 1/6 | 5 (1) |
| algebra2006 | -0.0029 | -0.0058 to -0.0004 | 0/6 | 2 (2) |

| target | best foreign (fine-tuned) | best foreign minus own-reset | seed range | seeds foreign higher |
|---|---|---|---|---|
| assist2017 | ednet | +0.0057 | +0.0037 to +0.0079 | 6/6 |
| algebra2006 | junyi | +0.0046 | +0.0023 to +0.0067 | 6/6 |

#### Outcome 2: validation trajectory (same seed, 6 seeds)

| target | epoch | own-reset minus own | own-reset minus best foreign | seeds own-reset ahead of every foreign |
|---|---|---|---|---|
| assist2017 | 1 | +0.0038 | +0.0033 | 5/6 |
| assist2017 | 2 | -0.0057 | -0.0098 | 0/6 |
| assist2017 | 3 | -0.0091 | -0.0227 | 0/6 |
| assist2017 | 20 | -0.0006 | -0.0028 | 0/6 |
| ednet | 1 | +0.0055 | +0.0097 | 6/6 |
| ednet | 2 | -0.0024 | +0.0039 | 6/6 |
| ednet | 3 | -0.0028 | +0.0023 | 6/6 |
| ednet | 20 | -0.0010 | +0.0060 | 6/6 |
| junyi | 1 | +0.0004 | -0.0149 | 0/6 |
| junyi | 2 | -0.0000 | -0.0045 | 0/6 |
| junyi | 3 | -0.0011 | -0.0043 | 0/6 |
| junyi | 20 | -0.0005 | -0.0100 | 0/6 |
| algebra2005 | 1 | -0.0031 | -0.0063 | 2/6 |
| algebra2005 | 2 | -0.0192 | -0.0108 | 1/6 |
| algebra2005 | 3 | -0.0198 | -0.0262 | 0/6 |
| algebra2005 | 20 | -0.0062 | -0.0133 | 0/6 |
| bridge2006 | 1 | -0.0153 | -0.0073 | 1/6 |
| bridge2006 | 2 | -0.0121 | -0.0068 | 1/6 |
| bridge2006 | 3 | -0.0083 | -0.0122 | 0/6 |
| bridge2006 | 20 | -0.0020 | -0.0009 | 1/6 |
| assist2009 | 1 | -0.0038 | -0.0027 | 1/6 |
| assist2009 | 2 | -0.0023 | -0.0009 | 1/6 |
| assist2009 | 3 | -0.0014 | -0.0017 | 2/6 |
| assist2009 | 20 | -0.0007 | -0.0044 | 1/6 |
| algebra2006 | 1 | -0.0208 | -0.0095 | 1/6 |
| algebra2006 | 2 | -0.0122 | -0.0120 | 0/6 |
| algebra2006 | 3 | -0.0102 | -0.0126 | 0/6 |
| algebra2006 | 20 | -0.0029 | -0.0011 | 2/6 |

| target | seeds: leads at epoch 1 and behind by epoch 3, own-reset | same, own |
|---|---|---|
| assist2017 | 5/6 | 4/6 |
| ednet | 0/6 | 0/6 |
| junyi | 0/6 | 0/6 |
| algebra2005 | 2/6 | 1/6 |
| bridge2006 | 1/6 | 4/6 |
| assist2009 | 1/6 | 3/6 |
| algebra2006 | 1/6 | 6/6 |

#### Outcome 3: estimator side (21 rankings per estimator)

| estimator | metric | original | own reset on both sides | change | change 95% CI (cluster bootstrap over targets) |
|---|---|---|---|---|---|
| hscore | rho | +0.5221 | +0.4320 | -0.0901 | [-0.2245, +0.0255] |
| hscore | top1 | 11/21 | 12/21 | +1 | [-7, +8] of 21 |
| hscore | regret | 0.0012 | 0.0018 | +0.0006 | [-0.0001, +0.0015] |
| logme | rho | +0.4507 | +0.3469 | -0.1037 | [-0.2415, +0.0051] |
| logme | top1 | 10/21 | 11/21 | +1 | [-7, +8] of 21 |
| logme | regret | 0.0017 | 0.0022 | +0.0005 | [-0.0009, +0.0017] |

| target | estimator | picks with own reset (seeds 42 1 2) | regret per seed | mean regret |
|---|---|---|---|---|
| assist2017 | hscore | assist2017, assist2017, assist2017 | 0.0057 0.0057 0.0057 | 0.0057 |
| assist2017 | logme | assist2017, assist2017, assist2017 | 0.0057 0.0057 0.0057 | 0.0057 |
| algebra2006 | hscore | algebra2006, junyi, junyi | 0.0046 0.0000 0.0000 | 0.0015 |
| algebra2006 | logme | algebra2006, junyi, assist2017 | 0.0046 0.0000 0.0072 | 0.0039 |

#### Survival (rules of the design)

- assist2017: failure mode survives (mean regret above 0.001 for hscore, logme); early-lead pattern survives (5/6 seeds, needs 5).
- algebra2006 (near tie (12.11: Junyi minus own +0.0017 [-0.0001, +0.0035])): failure mode survives (mean regret above 0.001 for hscore, logme); early-lead pattern does not survive (1/6 seeds, needs 5).

Reading of the failure rule, fixed before the run: an estimator's three rankings on the target are summarized by their mean regret against the gold with own-reset in place of own, as in 12.12; per-seed regrets are listed above.

Files: c1_skill_table_seeds.tsv cc8c2cde3678ec0c81f5cc89f6dfb81b, c1_skill_table_rankings.tsv d37a929dfeab9e7f6a07e808fa020593

_Read: resetting the own encoder's skill table lowers its fine-tuned test AUC on all 7 targets
(-0.0008 to -0.0065, higher on at most 2/6 seeds), so the trained table helps the own encoder rather
than explaining why foreign encoders win; on both failure targets the best foreign encoder's lead
grows (EdNet +0.0057 on ASSISTments 2017, Junyi +0.0046 on Algebra 2006, 6/6 seeds each). With the
table reset on both sides, the ASSISTments 2017 failure survives: H-score and LogME pick the reset
own encoder on all three seeds (regret 0.0057), and the early-lead pattern survives on 5/6 seeds,
the design's minimum. On Algebra 2006 the failure rule is met on the mean only (H-score 0.0015, from
one seed of three at 0.0046; LogME 0.0039), the target is a near tie, and the early-lead pattern
does not survive (1/6 seeds, against 6/6 for the own encoder). Over the 21 rankings of each
estimator the reset lowers rho (H-score -0.0901 [-0.2245, +0.0255], LogME -0.1037 [-0.2415,
+0.0051]) and moves top-1 by +1 and regret by +0.0006 and +0.0005; every change interval includes
zero, so these changes are inconclusive. The reset keeps every other trained layer, so the remaining
preference for the own encoder can still come from in-domain pretraining of those layers (the
design's limitation). For D3, ASSISTments 2017 stays the robust failure after the control._

#### Corrections to earlier sections

Recorded here because earlier sections are never edited. Section 14 (Files) cites
test_paperB_stats.py 555e5fde216fc62f5a449b690091688d, the version job 12270247 ran (commit
0542df5). The test was changed afterwards with approval (commit eeacb0e): its smoke test reads a
quote fixture instead of the live RESULTS.md, and its md5 is now ff60fb0f3b761de5c0c6428a4e7d8c2b.
analysis/paperB_stats.py is unchanged (ac3eefdebfc1b37130fc8a3374f6fe49), so no number in section 14
changes.

12.20 prints its values with Python's format, which rounds the stored binary value, so a value
exactly halfway rounds down where this record's rule (ties half away from zero) rounds up. A scan of
every printed value in warning_metrics.tsv (e0f40b73114194830b854e155a47c4b7) and
warning_metrics_coverage.tsv (4865675cb63b56d50ed18ccb719bb505) at the precision 12.20 prints finds
2 such values:
- NLP, seeds 6, 7, 8, epoch 3, AUROC: 0.815, printed 0.81, by the rule 0.82
- NLP, seeds 6, 7, 8, frozen margin, AUROC: 0.715, printed 0.71, by the rule 0.72

No count, rule or decision changes; 14.4 already prints the values by the rule, and text quoting the
12.20 display should use the values above.

### 14.9 A1/A2. Frozen reference selector on the estimators' rankings, with F1

Task: Prof. Hazra (feedback of 2026-12-01, Paper B, items A1, A2 and F1): the oracle bound claim is
neither new nor logically required, since a score computed from frozen features is not limited by
frozen readout accuracy; check it on our own data by scoring the frozen reference on the same
rankings as H-score and LogME, and recompute the F1 split on those rankings. A2 renames the frozen
oracle to the frozen reference selector: it ranks candidates by frozen readout performance on
held-out test labels, so it is not a usable method. Design: docs/paperB_a1a2_reference_design.md
(commit a17952f) fixed the reference, the judging, the four outcomes, the comparison rule and the
reproductions before any code for it existed. analysis/paperB_a1a2_reference.py and its tests
(commit 86c598b) were not run on real data before job 12452453, which ran the 5 tests (passed) and
then the analysis. Evidence class: descriptive (no new data, compute or tuned threshold), with the
comparison rule fixed before any per-seed reference number existed. The 7 frozen_gold_kt jsonl files
were not pinned before (12.10 pins only its cells and report); their md5s are recorded here, and the
reproduction of 12.10 on every target is the content check.

Files (md5): paperB_a1a2_reference_design.md ed0c8d3f34ae06f2c55262bf9a0ff367,
paperB_a1a2_reference.py 6dbc8f4225ad98685531fc5c2704a20f, test_paperB_a1a2_reference.py
0cf5a3038b16b408d6306b5055553482, a1a2_reference_report.md f7daa55575f7a2d0697e887952d64673,
a1a2_reference_rankings.tsv aec4c96bede137e2bf825ae811176782, a1a2_reference_summary.tsv
4bbf777ed393c6e17522dbecbd556bc6, executions.tsv 92a3e5250b50727f911fe6f09d4b225b,
estimators_cells.tsv 3a69311ffa9b0d90befdb7287f4ce632, frozen_gold_cells.tsv
46008bbac2b0e3fba6b62b7f52359d73, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e,
bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d, frozen_gold_kt_algebra2005.jsonl
d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9,
frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6, frozen_gold_kt_assist2017.jsonl
5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da,
frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5, frozen_gold_kt_junyi.jsonl
90b0fcd329daad8938041bc272c10fc3.

Report as written by analysis/paperB_a1a2_reference.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_a1a2_reference_design.md (ed0c8d3f34ae06f2c55262bf9a0ff367, committed before this script). Descriptive, with the comparison rule fixed in the design before any per-seed reference number existed. The frozen reference selector ranks candidates by frozen readout performance on held-out test labels, so it is not a usable method. KT reference: logistic readout frozen_linear, L2 penalty 1e-4 (12.10), one ranking per target and estimator seed; NLP reference: the published frozen result, one ranking per setting. Intervals: cluster bootstrap over targets (KT) or tasks (NLP), 20,000 resamples, random.Random(0), percentile 95%, then the leave-one-cluster-out range; cells read value [interval]; range.

Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, estimators_cells.tsv 3a69311ffa9b0d90befdb7287f4ce632, frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d; frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6, frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5, frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3. Code: paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, warning_metrics.py fb52474862374e4eadc13f2890ac21cb, frozen_gold_report.py 4c699da2ebdd7d315c0c0f6e23b31016, task4_ceiling.py b6c823404ae81070a38f398e326753ca, task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5.

#### Outcome 1: KT, the reference on the same 21 rankings

| selector | rankings | rho | top-1 | tied | regret |
|---|---|---|---|---|---|
| frozen reference, per seed | 21 | +0.5289 [+0.3231, +0.7228]; +0.4683 to +0.6052 | 15/21 | 15/21 | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 |
| hscore | 21 | +0.5221 [+0.3605, +0.6735]; +0.4762 to +0.5853 | 11/21 | 14/21 | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 |
| logme | 21 | +0.4507 [+0.3044, +0.6071]; +0.3929 to +0.5020 | 10/21 | 13/21 | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 |
| frozen reference, seed mean (12.10) | 7 | +0.5510 [+0.3520, +0.7296]; +0.4881 to +0.6310 | 5/7 | 5/7 | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 |

| target | reference picks (seeds 42 1 2) | regret per seed | mean regret | seed-mean pick (12.10) |
|---|---|---|---|---|
| algebra2005 | ednet, junyi, junyi | 0.0103 0.0000 0.0000 | 0.0034 | junyi |
| algebra2006 | junyi, algebra2006, algebra2006 | 0.0000 0.0017 0.0017 | 0.0012 | algebra2006 |
| assist2009 | assist2009, assist2009, assist2009 | 0.0000 0.0000 0.0000 | 0.0000 | assist2009 |
| assist2017 | assist2017, assist2017, assist2017 | 0.0030 0.0030 0.0030 | 0.0030 | assist2017 |
| bridge2006 | junyi, junyi, junyi | 0.0000 0.0000 0.0000 | 0.0000 | junyi |
| ednet | ednet, ednet, ednet | 0.0000 0.0000 0.0000 | 0.0000 | ednet |
| junyi | ednet, ednet, ednet | 0.0000 0.0000 0.0000 | 0.0000 | ednet |

#### Outcome 2 and 3: estimator minus reference on the same rankings

KT: 21 rankings (target by estimator seed), paired by seed. NLP: 10 settings, the estimator's value is the mean over its 3 seeds (top-1 and tied as settings out of 10), the reference's is its one ranking. Differences in top-1 and tied are in rankings (KT) or settings (NLP). Favors: the side with the better value at full precision (rho, top-1, tied higher; regret lower).

| domain | estimator | metric | estimator | reference | estimator minus reference [95% CI]; range | favors |
|---|---|---|---|---|---|---|
| KT | hscore | rho | +0.5221 | +0.5289 | -0.0068 [-0.1412, +0.1327]; -0.0595 to +0.0337 | reference |
| KT | hscore | top1 | 11/21 | 15/21 | -4 [-10, +0]; -5 to -1 | reference |
| KT | hscore | tied | 14/21 | 15/21 | -1 [-3, +0]; -1 to +0 | reference |
| KT | hscore | regret | 0.0012 | 0.0011 | +0.0002 [+0.0000, +0.0003]; +0.0001 to +0.0002 | reference |
| KT | logme | rho | +0.4507 | +0.5289 | -0.0782 [-0.2925, +0.1156]; -0.1389 to +0.0119 | reference |
| KT | logme | top1 | 10/21 | 15/21 | -5 [-11, -1]; -6 to -2 | reference |
| KT | logme | tied | 13/21 | 15/21 | -2 [-4, +0]; -2 to -1 | reference |
| KT | logme | regret | 0.0017 | 0.0011 | +0.0006 [+0.0001, +0.0015]; +0.0002 to +0.0007 | reference |
| NLP | hscore | rho | +0.3429 | +0.5036 | -0.1607 [-0.3167, -0.0310]; -0.2143 to -0.0878 | reference |
| NLP | hscore | top1 | 3.33/10 | 4.00/10 | -0.67 [-2.00, +0.00]; -0.83 to +0.00 | reference |
| NLP | hscore | tied | 3.33/10 | 5.00/10 | -1.67 [-3.67, +0.00]; -2.08 to -0.83 | reference |
| NLP | hscore | regret | 2.70 | 1.85 | +0.85 [+0.00, +1.78]; +0.47 to +1.06 | reference |
| NLP | logme | rho | +0.3405 | +0.5036 | -0.1631 [-0.3929, +0.0571]; -0.2634 to -0.0699 | reference |
| NLP | logme | top1 | 4.33/10 | 4.00/10 | +0.33 [-3.00, +4.00]; -1.25 to +1.67 | estimator |
| NLP | logme | tied | 5.33/10 | 5.00/10 | +0.33 [-3.00, +4.00]; -1.25 to +1.67 | estimator |
| NLP | logme | regret | 2.46 | 1.85 | +0.61 [-0.27, +1.74]; +0.05 to +0.92 | reference |

#### Comparison rule (design)

- KT, hscore: no metric favors the estimator; the bound claim is not contradicted on these four metrics.
- KT, logme: no metric favors the estimator; the bound claim is not contradicted on these four metrics.
- NLP, hscore: no metric favors the estimator; the bound claim is not contradicted on these four metrics.
- NLP, logme: favors the estimator on top1 (inconclusive, interval spans zero), tied (inconclusive, interval spans zero); the bound claim is contradicted by our data.

#### Outcome 4: F1 on the same rankings

Shift: the reference's regret on the same ranking. Estimation: total minus shift. Normalized: divided by the regret of a random pick over the same candidates (gold best minus gold mean). Parts rounded separately need not add to the rounded total. KT seed mean and NLP repeat 14.7 as checks.

| domain | estimator | variant | part | raw [95% CI]; range | normalized [95% CI]; range |
|---|---|---|---|---|---|
| KT per ranking | hscore | regret | total | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.19 [0.06, 0.34]; 0.13 to 0.22 |
| KT per ranking | hscore | regret | shift | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 | 0.16 [0.03, 0.31]; 0.10 to 0.19 |
| KT per ranking | hscore | regret | est | +0.0002 [+0.0000, +0.0003]; +0.0001 to +0.0002 | +0.02 [+0.00, +0.07]; +0.01 to +0.04 |
| KT seed mean | hscore | regret | total | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.19 [0.06, 0.34]; 0.13 to 0.22 |
| KT seed mean | hscore | regret | shift | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 0.10 [0.00, 0.19]; 0.05 to 0.12 |
| KT seed mean | hscore | regret | est | +0.0006 [+0.0000, +0.0016]; +0.0001 to +0.0007 | +0.09 [+0.00, +0.28]; +0.01 to +0.13 |
| NLP | hscore | regret | total | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 0.80 [0.48, 1.11]; 0.70 to 0.91 |
| NLP | hscore | regret | shift | 1.85 [0.72, 3.10]; 1.36 to 2.31 | 0.55 [0.23, 0.95]; 0.42 to 0.72 |
| NLP | hscore | regret | est | +0.85 [+0.00, +1.78]; +0.47 to +1.06 | +0.25 [+0.00, +0.41]; +0.17 to +0.33 |
| KT per ranking | logme | regret | total | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.25 [0.12, 0.40]; 0.21 to 0.30 |
| KT per ranking | logme | regret | shift | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 | 0.16 [0.03, 0.31]; 0.10 to 0.19 |
| KT per ranking | logme | regret | est | +0.0006 [+0.0001, +0.0015]; +0.0002 to +0.0007 | +0.09 [+0.01, +0.24]; +0.03 to +0.13 |
| KT seed mean | logme | regret | total | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.25 [0.12, 0.40]; 0.21 to 0.30 |
| KT seed mean | logme | regret | shift | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 0.10 [0.00, 0.19]; 0.05 to 0.12 |
| KT seed mean | logme | regret | est | +0.0010 [+0.0001, +0.0022]; +0.0006 to +0.0012 | +0.15 [+0.01, +0.36]; +0.09 to +0.22 |
| NLP | logme | regret | total | 2.46 [0.68, 4.37]; 1.63 to 3.07 | 0.73 [0.29, 1.15]; 0.53 to 0.91 |
| NLP | logme | regret | shift | 1.85 [0.72, 3.10]; 1.36 to 2.31 | 0.55 [0.23, 0.95]; 0.42 to 0.72 |
| NLP | logme | regret | est | +0.61 [-0.27, +1.74]; +0.05 to +0.92 | +0.18 [-0.14, +0.44]; +0.02 to +0.24 |
| KT per ranking | hscore | ties as zero | total | 0.0012 [0.0002, 0.0023]; 0.0008 to 0.0014 | 0.17 [0.04, 0.32]; 0.12 to 0.21 |
| KT per ranking | hscore | ties as zero | shift | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 | 0.16 [0.03, 0.31]; 0.10 to 0.19 |
| KT per ranking | hscore | ties as zero | est | +0.0001 [+0.0000, +0.0002]; +0.0000 to +0.0001 | +0.01 [+0.00, +0.05]; +0.00 to +0.02 |
| KT seed mean | hscore | ties as zero | total | 0.0012 [0.0002, 0.0023]; 0.0008 to 0.0014 | 0.17 [0.04, 0.32]; 0.12 to 0.21 |
| KT seed mean | hscore | ties as zero | shift | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 0.10 [0.00, 0.19]; 0.05 to 0.12 |
| KT seed mean | hscore | ties as zero | est | +0.0005 [+0.0000, +0.0015]; +0.0000 to +0.0006 | +0.07 [+0.00, +0.27]; +0.00 to +0.11 |
| NLP | hscore | ties as zero | total | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 0.80 [0.48, 1.11]; 0.70 to 0.91 |
| NLP | hscore | ties as zero | shift | 1.63 [0.28, 2.98]; 1.08 to 2.03 | 0.48 [0.09, 0.95]; 0.34 to 0.72 |
| NLP | hscore | ties as zero | est | +1.07 [+0.00, +2.45]; +0.47 to +1.34 | +0.32 [+0.00, +0.53]; +0.17 to +0.42 |
| KT per ranking | logme | ties as zero | total | 0.0016 [0.0005, 0.0027]; 0.0013 to 0.0019 | 0.24 [0.10, 0.39]; 0.19 to 0.28 |
| KT per ranking | logme | ties as zero | shift | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 | 0.16 [0.03, 0.31]; 0.10 to 0.19 |
| KT per ranking | logme | ties as zero | est | +0.0005 [+0.0000, +0.0014]; +0.0001 to +0.0006 | +0.08 [+0.00, +0.23]; +0.01 to +0.12 |
| KT seed mean | logme | ties as zero | total | 0.0016 [0.0005, 0.0027]; 0.0013 to 0.0019 | 0.24 [0.10, 0.39]; 0.19 to 0.28 |
| KT seed mean | logme | ties as zero | shift | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 | 0.10 [0.00, 0.19]; 0.05 to 0.12 |
| KT seed mean | logme | ties as zero | est | +0.0009 [+0.0000, +0.0022]; +0.0005 to +0.0011 | +0.14 [+0.00, +0.35]; +0.08 to +0.21 |
| NLP | logme | ties as zero | total | 2.06 [0.14, 4.23]; 1.13 to 2.58 | 0.61 [0.05, 1.15]; 0.37 to 0.91 |
| NLP | logme | ties as zero | shift | 1.63 [0.28, 2.98]; 1.08 to 2.03 | 0.48 [0.09, 0.95]; 0.34 to 0.72 |
| NLP | logme | ties as zero | est | +0.43 [-0.40, +1.70]; -0.17 to +0.71 | +0.13 [-0.19, +0.44]; -0.05 to +0.19 |

Random-pick regret: KT 0.0067 AUC, NLP 3.36 points (10 settings).

| target | seed | shift (reference regret) | hscore estimation | logme estimation |
|---|---|---|---|---|
| algebra2005 | 1 | 0.000000 | +0.000000 | +0.000000 |
| algebra2005 | 2 | 0.000000 | +0.000000 | +0.000000 |
| algebra2005 | 42 | 0.010335 | +0.000000 | +0.000000 |
| algebra2006 | 1 | 0.001727 | +0.000000 | +0.000000 |
| algebra2006 | 2 | 0.001727 | +0.000000 | +0.000000 |
| algebra2006 | 42 | 0.000000 | +0.001727 | +0.001727 |
| assist2009 | 1 | 0.000000 | +0.000000 | +0.000000 |
| assist2009 | 2 | 0.000000 | +0.000000 | +0.000000 |
| assist2009 | 42 | 0.000000 | +0.000000 | +0.000000 |
| assist2017 | 1 | 0.002971 | +0.000000 | +0.000000 |
| assist2017 | 2 | 0.002971 | +0.000000 | +0.000000 |
| assist2017 | 42 | 0.002971 | +0.000000 | +0.000000 |
| bridge2006 | 1 | 0.000000 | +0.000527 | +0.000527 |
| bridge2006 | 2 | 0.000000 | +0.000527 | +0.000527 |
| bridge2006 | 42 | 0.000000 | +0.000527 | +0.000527 |
| ednet | 1 | 0.000000 | +0.000000 | +0.000000 |
| ednet | 2 | 0.000000 | +0.000000 | +0.000000 |
| ednet | 42 | 0.000000 | +0.000000 | +0.009205 |
| junyi | 1 | 0.000000 | +0.000000 | +0.000000 |
| junyi | 2 | 0.000000 | +0.000000 | +0.000000 |
| junyi | 42 | 0.000000 | +0.000000 | +0.000000 |

Reproduction checks passed: the seed-mean reference reproduces 12.10 on every target (pick, rho, top-1, tied, regret); KT hscore rho_tuned +0.5221; KT hscore top1 11/21; KT hscore tied 14/21; KT hscore regret 0.0012; NLP hscore rho_tuned +0.3429; NLP hscore top1 10/30; NLP hscore regret 2.70; KT logme rho_tuned +0.4507; KT logme top1 10/21; KT logme tied 13/21; KT logme regret 0.0017; NLP logme rho_tuned +0.3405; NLP logme top1 13/30; NLP logme regret 2.46; KT oracle rho_tuned +0.5510; KT oracle top1 5/7; KT oracle regret 0.0007; NLP oracle rho_tuned +0.5036; NLP oracle top1 4/10; NLP oracle regret 1.85; KT random 0.0067; KT seed mean hscore regret total 0.0012; KT seed mean hscore regret shift 0.0007; KT seed mean hscore regret est +0.0006; NLP hscore regret total 2.70; NLP hscore regret shift 1.85; NLP hscore regret est +0.85; KT seed mean logme regret total 0.0017; KT seed mean logme regret shift 0.0007; KT seed mean logme regret est +0.0010; NLP logme regret total 2.46; NLP logme regret shift 1.85; NLP logme regret est +0.61; NLP hscore regret_tie0 shift 1.63; NLP hscore regret_tie0 est +1.07; NLP logme regret_tie0 total 2.06; NLP logme regret_tie0 est +0.43.
Every target has 7 sources with the primary readout on seeds 42, 1 and 2.

_Read: on the same 21 KT rankings, the frozen reference selector judged per seed (rho +0.5289, top-1
15/21, tied 15/21, regret 0.0011) is ahead of H-score (+0.5221, 11/21, 14/21, 0.0012) and LogME
(+0.4507, 10/21, 13/21, 0.0017) on all four metrics, and no KT ranking has a negative estimation
part (the per-ranking table). Only LogME's top-1 difference (-5 [-11, -1]) and regret difference
(+0.0006 [+0.0001, +0.0015]) have intervals that exclude zero; H-score's rho difference (-0.0068) is
negligible. On NLP, H-score is behind the reference on all four metrics; LogME is ahead on top-1
(4.33 against 4.00 of 10 settings) and tied (5.33 against 5.00), each by +0.33 with an interval of
[-3.00, +4.00], so both are inconclusive. By the comparison rule fixed in the design, the bound
claim is contradicted by our data for LogME on NLP, where the reference is one published ranking per
setting set against a three-seed mean. With each ranking's own shift, the normalized estimation part
falls from +0.09 to +0.02 for H-score and from +0.15 to +0.09 for LogME: the per-seed reference is
noisier than the seed mean of 12.10 (shift 0.0011 against 0.0007; on algebra2005, seed 42, it picks
ednet with regret 0.0103). The NLP reference's tied count (5.00 of 10) is not in section 14; the
reproduced ties-as-zero shift (1.63, below 1.85) agrees with it._

### 14.10 C2. The warning rule against racing at matched compute

Task: Prof. Hazra (task list of 2026-11-30, Paper B, C2; feedback of 2026-12-01, A4 iii): the rule
already fine-tunes all candidates for 3 epochs, so compare it with racing (successive halving,
Hyperband-style budgets, the early leader) simulated offline on the logged fine-tuning trajectories,
plot regret against GPU-minutes, and say plainly if racing dominates; the warning rule stays a
contribution only if it matches or beats successive halving at equal compute. Design:
docs/paperB_c2_racing_design.md (commit 66236ad) fixed the methods, the matched-compute comparison,
the verdict rule, the agreement diagnostic and the reproductions before any code for it existed;
docs/paperB_c2_racing_amendment1.md (commit c51253b) dropped the NLP reproduction from 12.30, which
is built on the 10-epoch reruns of 12.28, before the script ran on real data.
analysis/paperB_c2_racing.py and its tests (commit c51253b) were not run on real data before job
12454802, which ran the 8 tests (passed) and then the analysis. Evidence class: descriptive and
retrospective (no new runs), with the verdict rule fixed before the Hyperband and paired-difference
numbers existed; the static, early-leader, override, abstention and successive-halving rows,
including the point values of the rule and the early leader at epoch 3, were known from 12.27 when
the design was written. The three NLP early_ft folders are read but not pinned by md5, as in 12.27;
the reproduction of every 12.27 NLP row is their content check.

Files (md5): paperB_c2_racing_design.md 77d97f3fd131f5fe672a4343d8f21731,
paperB_c2_racing_amendment1.md d715fde81afef3e926a3c0bf735d05f1, paperB_c2_racing.py
996d64eb9904784b4bcb3e29c18a8199, test_paperB_c2_racing.py f81ff1071df522a8926ae76c3362b300,
regret_compute.py fd4288700ffd9af74fe92911371935ae, selective_trust.py
561f9d471f9df4686c35bf6f5c7129a0, c2_racing_report.md 70daf50d13c55a9a2bc0bf048127cf75,
c2_racing.tsv f6996334f162a3cd2e4b5ca046150ebc, c2_racing_figure.pdf
452438f274210f6f553d8f4c8156f2e4, trajectories.tsv e93329cbc69ae8a3af843c544d43793b,
reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl
268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49,
tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl
f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0,
tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl
bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579,
p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv
9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e,
task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl
34ef47d06f1e7d155c585547a51f9220, regret_compute.tsv d77242c6243450571be358a5661c5ca6.

Report as written by analysis/paperB_c2_racing.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_c2_racing_design.md (77d97f3fd131f5fe672a4343d8f21731) and docs/paperB_c2_racing_amendment1.md (d715fde81afef3e926a3c0bf735d05f1, which drops the NLP reproduction from 12.30, built on the 10-epoch reruns of 12.28), both committed before this script was run on real data. Descriptive and retrospective (no new runs), with the verdict rule fixed in the design before the Hyperband and paired-difference numbers existed; the static, early-leader, override, abstention and successive-halving rows were known from 12.27. Hyperband: factor 3, uniform draws from the candidate pool, exact expectation over every draw (regret, compute and zero-regret count are expectations). Regret at full precision, rounded once (ties half away from zero). Intervals: cluster bootstrap over targets (StudentBERT) or tasks (NLP), 10,000 resamples, random.Random(0), percentile 95%.

Inputs: trajectories.tsv e93329cbc69ae8a3af843c544d43793b, reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7, tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa, tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49, tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924, tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff, tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0, tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2, tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0, nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579, p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1, p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e, task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220, regret_compute.tsv d77242c6243450571be358a5661c5ca6. Code: regret_compute.py fd4288700ffd9af74fe92911371935ae, selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0.

#### studentbert (test AUC)

21 decisions, 8 candidates (7 encoders and scratch), epochs 1 to 20.

| method | setting | GPU-minutes per decision | chosen | mean regret [95% cluster CI] | zero regret | on the frontier |
|---|---|---|---|---|---|---|
| static H-score |  | 0.46 | 21/21 | 0.0012 [0.0002, 0.0023] | 11 | yes |
| early leader | epoch 1 | 2.35 | 21/21 | 0.0031 [0.0007, 0.0070] | 8 |  |
| override rule | epoch 1 | 2.81 | 21/21 | 0.0031 [0.0007, 0.0070] | 8 |  |
| warning, abstain | epoch 1 | 2.81 | 17/21 | 0.0009 [0.0001, 0.0018] | 8 |  |
| early leader | epoch 2 | 4.71 | 21/21 | 0.0010 [0.0002, 0.0025] | 13 |  |
| override rule | epoch 2 | 5.17 | 21/21 | 0.0011 [0.0002, 0.0025] | 13 |  |
| warning, abstain | epoch 2 | 5.17 | 12/21 | 0.0003 [0.0000, 0.0008] | 8 |  |
| early leader | epoch 3 | 7.06 | 21/21 | 0.0006 [0.0000, 0.0016] | 18 | yes |
| override rule | epoch 3 | 7.52 | 21/21 | 0.0006 [0.0001, 0.0016] | 17 |  |
| warning, abstain | epoch 3 | 7.52 | 12/21 | 0.0009 [0.0000, 0.0024] | 10 |  |
| early leader | epoch 5 | 11.77 | 21/21 | 0.0006 [0.0000, 0.0016] | 18 | yes |
| override rule | epoch 5 | 12.23 | 21/21 | 0.0005 [0.0000, 0.0015] | 19 | yes |
| warning, abstain | epoch 5 | 12.23 | 10/21 | 0.0010 [0.0000, 0.0026] | 9 |  |
| early leader | epoch 10 | 23.53 | 21/21 | 0.0021 [0.0004, 0.0041] | 11 |  |
| override rule | epoch 10 | 23.99 | 21/21 | 0.0017 [0.0003, 0.0034] | 13 |  |
| warning, abstain | epoch 10 | 23.99 | 5/21 | 0.0007 [0.0000, 0.0017] | 3 |  |
| early leader | epoch 20 | 47.07 | 21/21 | 0.0017 [0.0005, 0.0034] | 8 |  |
| override rule | epoch 20 | 47.52 | 21/21 | 0.0017 [0.0004, 0.0034] | 7 |  |
| warning, abstain | epoch 20 | 47.52 | 10/21 | 0.0009 [0.0000, 0.0019] | 5 |  |
| successive halving | start 1 | 4.67 | 21/21 | 0.0007 [0.0002, 0.0013] | 13 | yes |
| successive halving | start 2 | 9.41 | 21/21 | 0.0007 [0.0001, 0.0015] | 15 |  |
| successive halving | start 5 | 23.66 | 21/21 | 0.0013 [0.0004, 0.0024] | 9 |  |
| successive halving (factor 3) | start 1 | 4.08 | 21/21 | 0.0008 [0.0000, 0.0018] | 15 | yes |
| successive halving (factor 3) | start 2 | 8.27 | 21/21 | 0.0014 [0.0002, 0.0034] | 11 |  |
| successive halving (factor 3) | start 5 | 20.61 | 21/21 | 0.0009 [0.0004, 0.0014] | 11 |  |
| full fine-tuning | best validation | 47.07 | 21/21 | 0.0003 [0.0000, 0.0006] | 15 | yes |
| Hyperband (factor 3) | R 3 | 3.23 | 21/21 | 0.0030 [0.0016, 0.0044] | 8.9 |  |
| Hyperband (factor 3) | R 5 | 5.59 | 21/21 | 0.0026 [0.0017, 0.0035] | 9.1 |  |
| Hyperband (factor 3) | R 10 | 20.80 | 21/21 | 0.0014 [0.0007, 0.0022] | 13.5 |  |
| Hyperband (factor 3) | R 20 | 43.01 | 21/21 | 0.0016 [0.0007, 0.0029] | 9.4 |  |

##### Matched compute: override rule at epoch 3 against racing

Rule: 7.52 GPU-minutes, mean regret 0.0006 [0.0001, 0.0016]. Comparators: every racing configuration at no more compute. Difference: rule minus comparator (positive: the comparator has lower regret).

| comparator | setting | GPU-minutes | comparator regret | rule minus comparator [95% CI] |
|---|---|---|---|---|
| early leader | epoch 1 | 2.35 | 0.0031 | -0.0025 [-0.0054, -0.0004] |
| early leader | epoch 2 | 4.71 | 0.0010 | -0.0004 [-0.0009, -0.0000] |
| early leader | epoch 3 | 7.06 | 0.0006 | +0.0000 [+0.0000, +0.0001] |
| successive halving | start 1 | 4.67 | 0.0007 | -0.0001 [-0.0008, +0.0007] |
| successive halving (factor 3) | start 1 | 4.08 | 0.0008 | -0.0002 [-0.0008, +0.0002] |
| Hyperband (factor 3) | R 3 | 3.23 | 0.0030 | -0.0023 [-0.0039, -0.0010] |
| Hyperband (factor 3) | R 5 | 5.59 | 0.0026 | -0.0019 [-0.0026, -0.0012] |

- Verdict, all racing: racing dominates: lower mean regret than the rule for early leader epoch 3 (inconclusive, interval spans zero).
- Verdict, successive halving and Hyperband (A4 iii): the rule matches or beats racing (no comparator has lower mean regret).

##### The rule at its other budgets (secondary)

| rule budget | rule regret | comparators at no more compute | with lower mean regret | largest difference [95% CI] |
|---|---|---|---|---|
| epoch 1 | 0.0031 | 1 | 0 | early leader epoch 1: +0.0000 [+0.0000, +0.0000] |
| epoch 2 | 0.0011 | 5 | 3 | successive halving start 1: +0.0004 [-0.0004, +0.0016] |
| epoch 3 | 0.0006 | 7 | 1 | early leader epoch 3: +0.0000 [+0.0000, +0.0001] |
| epoch 5 | 0.0005 | 10 | 0 | early leader epoch 5: -0.0001 [-0.0003, +0.0000] |
| epoch 10 | 0.0017 | 14 | 10 | early leader epoch 5: +0.0011 [-0.0009, +0.0032] |
| epoch 20 | 0.0017 | 16 | 11 | early leader epoch 5: +0.0011 [-0.0009, +0.0032] |

##### Agreement diagnostic

Agree: no other candidate's validation score after k epochs is above H-score's choice (the rule raises no warning). On agreeing decisions the early leader is H-score's choice.

| epoch | agree | H-score regret, agree | H-score regret, disagree | early leader regret, disagree | H-score minus early leader, disagree |
|---|---|---|---|---|---|
| 1 | 17/21 | 0.0009 [0.0001, 0.0018] | 0.0026 [0.0000, 0.0052] | 0.0126 [0.0004, 0.0211] | -0.0100 [-0.0159, -0.0004] |
| 2 | 12/21 | 0.0003 [0.0000, 0.0008] | 0.0025 [0.0012, 0.0032] | 0.0020 [0.0000, 0.0045] | +0.0005 [-0.0019, +0.0025] |
| 3 | 12/21 | 0.0009 [0.0000, 0.0024] | 0.0017 [0.0004, 0.0027] | 0.0002 [0.0000, 0.0010] | +0.0015 [-0.0003, +0.0025] |
| 5 | 10/21 | 0.0010 [0.0000, 0.0026] | 0.0014 [0.0003, 0.0024] | 0.0002 [0.0000, 0.0007] | +0.0012 [-0.0002, +0.0024] |
| 10 | 5/21 | 0.0007 [0.0000, 0.0017] | 0.0014 [0.0002, 0.0034] | 0.0026 [0.0003, 0.0053] | -0.0012 [-0.0046, +0.0025] |
| 20 | 10/21 | 0.0009 [0.0000, 0.0019] | 0.0016 [0.0001, 0.0046] | 0.0025 [0.0003, 0.0049] | -0.0009 [-0.0043, +0.0042] |

#### nlp (points)

90 decisions, 7 encoders; the 12.27 curves stop at epoch 3 (the 10-epoch extension of 12.28 is not an input of this design), so every method stops there.

| method | setting | GPU-minutes per decision | chosen | mean regret [95% cluster CI] | zero regret | on the frontier |
|---|---|---|---|---|---|---|
| static H-score |  | 1.76 | 90/90 | 2.59 [1.00, 3.93] | 32 | yes |
| early leader | epoch 1 | 5.11 | 90/90 | 1.64 [0.46, 3.33] | 40 | yes |
| override rule | epoch 1 | 6.88 | 90/90 | 2.16 [0.60, 4.05] | 34 |  |
| warning, abstain | epoch 1 | 6.88 | 25/90 | 0.70 [0.00, 2.08] | 17 |  |
| early leader | epoch 2 | 10.16 | 90/90 | 1.50 [0.43, 3.28] | 38 |  |
| override rule | epoch 2 | 11.92 | 90/90 | 2.06 [0.47, 3.95] | 35 |  |
| warning, abstain | epoch 2 | 11.92 | 20/90 | 0.90 [0.00, 3.45] | 16 |  |
| early leader | epoch 3 | 15.20 | 90/90 | 0.97 [0.27, 2.03] | 48 | yes |
| override rule | epoch 3 | 16.96 | 90/90 | 1.61 [0.39, 3.09] | 45 |  |
| warning, abstain | epoch 3 | 16.96 | 24/90 | 0.50 [0.00, 1.56] | 17 |  |
| successive halving | rungs 1,2,3 | 9.45 | 90/90 | 1.26 [0.43, 2.69] | 41 | yes |
| successive halving (factor 3) | rungs 1,2,3 | 7.28 | 90/90 | 1.62 [0.42, 3.64] | 36 | yes |
| Hyperband (factor 3) | R 3 | 7.99 | 90/90 | 1.76 [0.78, 3.12] | 31.2 |  |

##### Matched compute: override rule at epoch 3 against racing

Rule: 16.96 GPU-minutes, mean regret 1.61 [0.39, 3.09]. Comparators: every racing configuration at no more compute. Difference: rule minus comparator (positive: the comparator has lower regret).

| comparator | setting | GPU-minutes | comparator regret | rule minus comparator [95% CI] |
|---|---|---|---|---|
| early leader | epoch 1 | 5.11 | 1.64 | -0.03 [-0.38, +0.39] |
| early leader | epoch 2 | 10.16 | 1.50 | +0.11 [-0.38, +0.63] |
| early leader | epoch 3 | 15.20 | 0.97 | +0.64 [-0.04, +1.31] |
| successive halving | rungs 1,2,3 | 9.45 | 1.26 | +0.35 [-0.11, +0.84] |
| successive halving (factor 3) | rungs 1,2,3 | 7.28 | 1.62 | -0.01 [-0.63, +0.61] |
| Hyperband (factor 3) | R 3 | 7.99 | 1.76 | -0.15 [-0.77, +0.41] |

- Verdict, all racing: racing dominates: lower mean regret than the rule for early leader epoch 2 (inconclusive, interval spans zero); early leader epoch 3 (inconclusive, interval spans zero); successive halving rungs 1,2,3 (inconclusive, interval spans zero).
- Verdict, successive halving and Hyperband (A4 iii): racing dominates: lower mean regret than the rule for successive halving rungs 1,2,3 (inconclusive, interval spans zero).

##### The rule at its other budgets (secondary)

| rule budget | rule regret | comparators at no more compute | with lower mean regret | largest difference [95% CI] |
|---|---|---|---|---|
| epoch 1 | 2.16 | 1 | 1 | early leader epoch 1: +0.53 [+0.07, +0.92] |
| epoch 2 | 2.06 | 5 | 5 | successive halving rungs 1,2,3: +0.80 [+0.04, +1.63] |
| epoch 3 | 1.61 | 6 | 3 | early leader epoch 3: +0.64 [-0.04, +1.31] |

##### Agreement diagnostic

Agree: no other candidate's validation score after k epochs is above H-score's choice (the rule raises no warning). On agreeing decisions the early leader is H-score's choice.

| epoch | agree | H-score regret, agree | H-score regret, disagree | early leader regret, disagree | H-score minus early leader, disagree |
|---|---|---|---|---|---|
| 1 | 25/90 | 0.70 [0.00, 2.08] | 3.32 [1.85, 4.38] | 2.00 [0.48, 3.78] | +1.32 [-0.83, +3.40] |
| 2 | 20/90 | 0.90 [0.00, 3.45] | 3.07 [1.52, 4.34] | 1.66 [0.53, 3.58] | +1.41 [-0.86, +3.36] |
| 3 | 24/90 | 0.50 [0.00, 1.56] | 3.35 [1.79, 4.43] | 1.14 [0.36, 2.47] | +2.21 [+0.29, +3.78] |

Reproduction checks passed: every StudentBERT and NLP row of regret_compute.tsv (12.27) at full precision; studentbert successive halving start 1 minus static -0.0006 [-0.0011, -0.0001] (12.30, StudentBERT).

_Read: at the rule's operating point (the override rule at epoch 3), on StudentBERT the rule (0.0006
at 7.52 GPU-minutes) has no higher mean regret than any successive-halving or Hyperband
configuration at no more compute, so the A4 (iii) verdict is that the rule matches or beats
successive halving. The all-racing verdict is racing dominates only through the early leader at
epoch 3 (0.0006 at 7.06 GPU-minutes; 18 zero-regret decisions against the rule's 17), a difference
that prints +0.0000 with interval [+0.0000, +0.0001]: the report calls it inconclusive, and the
interval's lower bound is exactly zero rather than below it. On NLP the rule (1.61 at 16.96
GPU-minutes) has higher mean regret than the early leader at epoch 3 (0.97 at 15.20; +0.64 [-0.04,
+1.31]), the early leader at epoch 2 (1.50; +0.11 [-0.38, +0.63]) and successive halving over rungs
1,2,3 (1.26 at 9.45; +0.35 [-0.11, +0.84]), so by the verdict rule racing dominates on NLP,
including for A4 (iii); every one of these intervals spans zero, so none is a clear loss. Hyperband
is on no frontier: on StudentBERT it is behind successive halving with factor 3 at similar compute
(0.0030 at 3.23 and 0.0026 at 5.59 against 0.0008 at 4.08), and on NLP it has 1.76 at 7.99.
Agreement diagnostic at epoch 3: on NLP, H-score and the race agree on 24/90 decisions, where
H-score's regret is 0.50 [0.00, 1.56]; on the disagreeing decisions H-score's regret is 3.35 against
the early leader's 1.14, a difference of +2.21 [+0.29, +3.78], the only epoch-3 diagnostic interval
that excludes zero. On StudentBERT the split points the same way but is inconclusive (12/21 agree;
+0.0015 [-0.0003, +0.0025])._

### 14.11 C4. Learning-rate sweep for the StudentBERT fine-tuned gold

Task: Prof. Hazra (task list of 2026-11-30, Paper B, C4): run a learning-rate sweep for all
source-target pairs, not only the failure targets, with 3 learning rates, and report whether the
fine-tuned gold ranking changes, since a single fixed recipe is a standard reviewer objection.
Design: docs/paperB_c4_lr_sweep_design.md (commit 7c12550, 2026-12-06) fixed the runs (49 pairs at
3e-4 and 3e-3, seeds 42, 1, 2, beside the recorded 1e-3 runs), the four outcomes and the reading
rule before any C4 code or run existed; docs/paperB_c4_lr_sweep_amendment1.md (commit a77d781, with
the job generator and the pilot gate) added a 14-run pilot on assist2017 at seed 42;
docs/paperB_c4_lr_sweep_amendment2.md (commit 32d73f4, 2026-12-07, after the 294 runs finished)
fixed the value sources and their precision, the tuned-rate tie rule, the intervals and the
three-seed D3 rule for outcome 4. Amendment 2 states that only job states and per-log completeness
had been seen; one exception it does not name: the pilot gate (job 12455976) printed the range of
the 14 pilot runs' test AUC (0.6637 to 0.7018) with no run or rate attached, before amendment 2 was
written, so the report's statement that no C4 test or validation AUC was read before amendment 2
holds except for that range. analysis/paperB_c4_lr_sweep.py and scripts/paperB_c4_pair_bootstrap.py
with their tests (commit 43f8ab3, 2026-12-14) were not run on real data before job 12664870 (6 and 4
tests passed); job 12664886 ran the analysis and job 12664894 the learner bootstrap. Evidence class:
pre-specified (design and both amendments committed before any C4 analysis code). Definitions in
analysis/paperB_c4_lr_sweep.py: a ranking changes when the top-1 set differs or Kendall tau-b falls
below the target's seed-noise reference (changes(), line 163); the tuned rate per source is the one
with the highest three-seed mean best-epoch validation AUC, ties to 1e-3 then 3e-4 (pick_rate(),
line 204); an interval excludes zero when its lower bound is above zero or its upper bound below it
(excludes_zero(), line 311). In scripts/paperB_c4_pair_bootstrap.py, a robust failure needs the
learner-bootstrap interval to exclude zero and the best ahead on 3 of 3 seeds, otherwise near-tie
(label(), line 98). The 294 C4 run logs at the code root are not in this file list;
c4_lr_sweep_values.tsv records each one's md5, and the report's log checks (one log per run of the
grid, 20 epochs and a test AUC each) and the bootstrap's re-scoring of 6 checkpoints are their
content check.

Files (md5): paperB_c4_lr_sweep_design.md a1e029c25bdf3a4a241a3759dadced25,
paperB_c4_lr_sweep_amendment1.md 249b04821ec3b829be1256075290d721, paperB_c4_lr_sweep_amendment2.md
dde0aba96e6f57db0742528f4150f8b6, gen_c4_lr_jobs.sh e2ea2a1cb9f747abd2939eb4ef72087d,
c4_pilot_gate.py 3713dc4472906d4ad900e5a0325a2d9d, test_c4_pilot_gate.py
c75791a6466b46af235560b424ff1e0d, paperB_c4_lr_sweep.py 9ad747fb86114845430d3eaa5eac25e7,
test_paperB_c4_lr_sweep.py eb0d58b36b09845a7f6a8523c742c257, paperB_c4_pair_bootstrap.py
896fe8a1627a8695a799bad7a583f6a6, test_paperB_c4_pair_bootstrap.py 9e09cef06fbcd75861eb1db9fee0471e,
finetune_edubert.py 6e2f70315b430e873c2e94f032309aed, split_bootstrap_kt.py
6186d3ae72fdc997407762d1d4f35fad, executions.tsv 92a3e5250b50727f911fe6f09d4b225b,
early_ft_epochs.tsv 602d8f8e997384835453edcc45e8e6da, frozen_gold_cells.tsv
46008bbac2b0e3fba6b62b7f52359d73, tg1_layerdiag7_kt_algebra2005.jsonl
ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl
d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl
0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl
3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl
8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf,
tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd, c4_lr_sweep_report.md
9b0b8d7cbc969e55b32d028134ba0938, c4_lr_sweep_values.tsv 65b306fe583090d1ee44b51dddacf2db,
c4_lr_sweep_rankings.tsv d6063f00aa8b2e056a9a70e396158a79, c4_lr_sweep_pairs.tsv
f6e4a212aeeea1f37433cc7f694a5481, c4_pair_bootstrap_report.md c14b7c86db75bce093c7863bd424f062,
c4_pair_bootstrap_summary.tsv 9c43394773d7c09e53d0e886c86069a7, c4_pair_bootstrap_checks.json
4dce2aed477c03066abfa631e6b4ab13.

Report as written by analysis/paperB_c4_lr_sweep.py, its title replaced by this heading and its
headings lowered two levels, then the report of scripts/paperB_c4_pair_bootstrap.py under its own
title as a level-4 heading:

Pre-specified in docs/paperB_c4_lr_sweep_design.md (a1e029c25bdf3a4a241a3759dadced25), docs/paperB_c4_lr_sweep_amendment1.md (249b04821ec3b829be1256075290d721), docs/paperB_c4_lr_sweep_amendment2.md (dde0aba96e6f57db0742528f4150f8b6), committed before any C4 analysis code; no C4 test or validation AUC was read before amendment 2. Gold: Track B N=3000 test AUC, pretrained view (7 sources). New runs: 3e-4 and 3e-3 at seeds 42, 1, 2 (294 runs, slurm/generators/gen_c4_lr_jobs.sh, v100-sxm2 requested), scripts/finetune_edubert.py after bc69195; their test AUC is the 4 dp log value and the best-epoch validation AUC the largest of the 20 epoch values (4 dp). 1e-3: the recorded runs, test AUC from executions.tsv at full precision and validation AUC from early_ft_epochs.tsv, so a mean mixes 4 dp and full precision values (at most 0.00005 per value). Means in Decimal, rounded once for display. Top-1 counts as the same only when the sets of sources tied at the top are equal; tied tops are listed. GPU type of the reused 1e-3 runs (executions.tsv gpu_type): v100-sxm2 147.

Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, early_ft_epochs.tsv 602d8f8e997384835453edcc45e8e6da, frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd. Code: paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, warning_metrics.py fb52474862374e4eadc13f2890ac21cb, reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314.

Checks passed: the layer files reproduce 12.3 (H-score +0.5221, 11/21, 0.0012; LogME +0.4507, 10/21, 0.0017); each target's fine-tuned rank correlation equals frozen_gold_cells.tsv for both estimators; the recorded gold reproduces the 14.2 KT cells (rho_tuned, top1, regret, rho_frozen and the gap +0.2806 [+0.1412, +0.4388], both estimators); 294 C4 logs, one per run of the grid, none outside it, each naming its run; early epoch test AUC equals executions for every run. No C4 run failed (every log has 20 epochs and a test AUC).

#### Outcome 1: rankings at each rate against 1e-3 (three-seed means, seeds 42, 1, 2)

| target | rate | top-1 at the rate | top-1 at 1e-3 | Kendall tau-b | Spearman | same top-1 | seed-noise tau-b (42 1 2 vs 3 4 5) | ranking changes |
|---|---|---|---|---|---|---|---|---|
| assist2017 | 3e-4 | assist2017 | ednet | +0.9048 | +0.9643 | no | +0.8095 | yes |
| assist2017 | 3e-3 | ednet | ednet | +0.8095 | +0.9286 | yes | +0.8095 | no |
| ednet | 3e-4 | ednet | ednet | +0.5238 | +0.6786 | yes | +0.2381 | no |
| ednet | 3e-3 | ednet | ednet | +0.5238 | +0.6786 | yes | +0.2381 | no |
| junyi | 3e-4 | ednet | ednet | +0.7143 | +0.8214 | yes | +0.5238 | no |
| junyi | 3e-3 | ednet | ednet | +0.7143 | +0.8214 | yes | +0.5238 | no |
| algebra2005 | 3e-4 | junyi | junyi | +0.5238 | +0.6071 | yes | +0.8095 | yes |
| algebra2005 | 3e-3 | algebra2005 | junyi | -0.0476 | -0.0714 | no | +0.8095 | yes |
| bridge2006 | 3e-4 | junyi | junyi | +1.0000 | +1.0000 | yes | +0.9048 | no |
| bridge2006 | 3e-3 | junyi | junyi | +0.4286 | +0.5000 | yes | +0.9048 | yes |
| assist2009 | 3e-4 | assist2009 | junyi | +0.9048 | +0.9643 | no | +0.5238 | yes |
| assist2009 | 3e-3 | junyi | junyi | +0.4286 | +0.5714 | yes | +0.5238 | yes |
| algebra2006 | 3e-4 | junyi | junyi | +0.8095 | +0.8929 | yes | +0.8095 | no |
| algebra2006 | 3e-3 | junyi | junyi | +0.6190 | +0.7500 | yes | +0.8095 | yes |

Seed-noise reference per target (recorded 1e-3 gold, seeds 42, 1, 2 against 3, 4, 5):

| target | Kendall tau-b | Spearman | same top-1 |
|---|---|---|---|
| assist2017 | +0.8095 | +0.9286 | yes |
| ednet | +0.2381 | +0.3929 | yes |
| junyi | +0.5238 | +0.6786 | yes |
| algebra2005 | +0.8095 | +0.8929 | yes |
| bridge2006 | +0.9048 | +0.9643 | no |
| assist2009 | +0.5238 | +0.7143 | no |
| algebra2006 | +0.8095 | +0.8929 | yes |

- Ranking changes at 3e-4: 3 of 7 targets (assist2017, algebra2005, assist2009).
- Ranking changes at 3e-3: 4 of 7 targets (algebra2005, bridge2006, assist2009, algebra2006).

#### Outcome 2: tuned gold (rate chosen per source on three-seed mean best-epoch validation AUC) against the recorded six-seed gold

| target | rates chosen (3e-4 / 1e-3 / 3e-3) | top-1 tuned | top-1 recorded | Kendall tau-b | Spearman | same top-1 | seed-noise tau-b | ranking changes |
|---|---|---|---|---|---|---|---|---|
| assist2017 | 7 / 0 / 0 | assist2017 | ednet | +0.9048 | +0.9643 | no | +0.8095 | yes |
| ednet | 7 / 0 / 0 | ednet | ednet | +0.5238 | +0.6786 | yes | +0.2381 | no |
| junyi | 7 / 0 / 0 | ednet | ednet | +0.8095 | +0.8929 | yes | +0.5238 | no |
| algebra2005 | 0 / 7 / 0 | junyi | junyi | +0.9048 | +0.9643 | yes | +0.8095 | no |
| bridge2006 | 0 / 7 / 0 | junyi | junyi | +1.0000 | +1.0000 | yes | +0.9048 | no |
| assist2009 | 7 / 0 / 0 | assist2009 | assist2009 | +0.8095 | +0.9286 | yes | +0.5238 | no |
| algebra2006 | 2 / 5 / 0 | junyi | junyi | +1.0000 | +1.0000 | yes | +0.8095 | no |

- Sources per rate chosen, all 49: 3e-4 30, 1e-3 19, 3e-3 0.
- Tuned ranking changes: 1 of 7 targets (assist2017).
- Validation ties: none.

#### Outcome 3: Paper B headline numbers on the tuned gold (21 rankings per estimator; rank-correlation gap per target, 7)

Each cell: value [95% cluster-bootstrap interval over targets, 20,000 resamples]; leave-one-target-out range (the 14.2 path).

| estimator | quantity | recorded gold | tuned gold | tuned interval |
|---|---|---|---|---|
| hscore | rho_tuned | +0.5221 [+0.3605, +0.6735]; +0.4762 to +0.5853 | +0.4864 [+0.2738, +0.6837]; +0.4345 to +0.5615 | excludes zero |
| hscore | top1 | 11/21: 0.5238 [0.1429, 0.8571]; 0.4444 to 0.6111 | 14/21: 0.6667 [0.3333, 0.9524]; 0.6111 to 0.7778 |  |
| hscore | regret | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 |  |
| hscore | gap | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.3163 [+0.1259, +0.5272]; +0.2361 to +0.3730 | excludes zero |
| logme | rho_tuned | +0.4507 [+0.3044, +0.6071]; +0.3929 to +0.5020 | +0.4252 [+0.2432, +0.6088]; +0.3631 to +0.4881 | excludes zero |
| logme | top1 | 10/21: 0.4762 [0.1429, 0.8095]; 0.3889 to 0.5556 | 13/21: 0.6190 [0.2857, 0.9048]; 0.5556 to 0.7222 |  |
| logme | regret | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.0012 [0.0004, 0.0021]; 0.0010 to 0.0014 |  |
| logme | gap | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.3061 [+0.1276, +0.5034]; +0.2302 to +0.3611 | excludes zero |

- Frozen side (unchanged under any fine-tuned gold): H-score +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274, LogME +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718.
- Reading rule: the H-score gap on the tuned gold keeps an interval that excludes zero, so the fixed recipe is not driving the Paper B result.

#### Outcome 4: the two failure targets under the tuned gold (D3 rule, three seeds)

| target | H-score picks (seeds 42, 1, 2) | tuned best (rate) | status |
|---|---|---|---|
| assist2017 | assist2017, assist2017, assist2017 | assist2017 (3e-4) | not a failure under the tuned gold |
| algebra2006 | algebra2006, algebra2006, algebra2006 | junyi (3e-4) | pick differs; learner bootstrap pending |

| target | best (rate) | pick (rate) | best minus pick, three-seed mean | per seed (42, 1, 2) | best ahead | label |
|---|---|---|---|---|---|---|
| algebra2006 | junyi (3e-4) | algebra2006 (3e-4) | +0.0019 | +0.0039 +0.0012 +0.0007 | 3/3 | open: robust failure needs the learner-bootstrap interval to exclude zero and 3/3 seeds |

Files: c4_lr_sweep_values.tsv 65b306fe583090d1ee44b51dddacf2db, c4_lr_sweep_rankings.tsv d6063f00aa8b2e056a9a70e396158a79, c4_lr_sweep_pairs.tsv f6e4a212aeeea1f37433cc7f694a5481

#### C4 outcome 4: learner-level bootstrap of the failure pairs (D3 rule, three seeds)

Amendment 2 of docs/paperB_c4_lr_sweep_design.md (dde0aba96e6f57db0742528f4150f8b6): the saved best checkpoints re-scored on the test learners as scripts/split_bootstrap_kt.py does (the same learner resample for every checkpoint, the statistic the mean over seeds 42, 1, 2 of best minus pick), 2000 resamples, boot seed 0 for each pair. Robust failure: the interval excludes zero and the best is ahead on 3/3 seeds (seed counts from the analysis pairs file); otherwise near-tie.

Inputs: c4_lr_sweep_pairs.tsv f6e4a212aeeea1f37433cc7f694a5481, c4_lr_sweep_values.tsv 65b306fe583090d1ee44b51dddacf2db, executions.tsv 92a3e5250b50727f911fe6f09d4b225b. Code: split_bootstrap_kt.py 6186d3ae72fdc997407762d1d4f35fad, finetune_edubert.py 6e2f70315b430e873c2e94f032309aed.

Checks: 6 checkpoints, each reproducing its recorded test AUC (C4: the 4 dp log value; 1e-3: executions.tsv) within 4.67e-05 (limit 5e-05).

| target | best (rate) | pick (rate) | learners | best minus pick | 95% interval | P(>0) | best ahead (recorded / recomputed) | label |
|---|---|---|---|---|---|---|---|---|
| algebra2006 | junyi (3e-4) | algebra2006 (3e-4) | 131 | +0.0019 | [-0.0001, +0.0040] | 0.9715 | 3/3 / 3/3 | near-tie (interval includes zero) |

_Read: on the tuned gold (rate chosen per source on validation, pick_rate()), the H-score gap
between frozen and fine-tuned rank correlation is +0.3163 [+0.1259, +0.5272] against +0.2806
[+0.1412, +0.4388] on the recorded gold, and the LogME gap is +0.3061 [+0.1276, +0.5034]; both
intervals exclude zero, so by the design's reading rule the fixed 1e-3 recipe is not driving the
knowledge-tracing Paper B gap. On the tuned gold top-1 agreement is higher (H-score 14/21 against
11/21, regret 0.0009 against 0.0012; LogME 13/21 against 10/21), all of it on assist2017 (0 of 3 to
3 of 3 seeds for each estimator in c4_lr_sweep_rankings.tsv), and the fine-tuned rank correlation is
close to the recorded one (H-score +0.4864 against +0.5221), with wider intervals for the rank
correlation and the gap (H-score rho_tuned [+0.2738, +0.6837] against [+0.3605, +0.6735]). The gold
is sensitive to the rate when the rate is fixed: against 1e-3, the ranking changes (changes()) on 3
of 7 targets at 3e-4 and 4 of 7 at 3e-3. Tuning chose 3e-4 for 30 of 49 sources, 1e-3 for 19 and
3e-3 for none, and the tuned ranking changes on only assist2017, where the fine-tuned best becomes
assist2017 itself (at 3e-4) instead of ednet. H-score picks assist2017 on all three seeds, so
ASSISTments 2017, one of the two Paper B failure targets, is not a failure under the tuned gold;
this rests on three-seed means, and the report gives no margin or interval for it (the per-source
values are in c4_lr_sweep_values.tsv). On algebra2006 the tuned best is junyi (3e-4) and H-score
picks algebra2006 on all three seeds; the best is ahead by +0.0019 on 3/3 seeds, but the learner
bootstrap interval [-0.0001, +0.0040] includes zero, so it is a near-tie, not a robust failure
(label()). Limits: knowledge tracing only (NLP is out of the design's scope); the tuned gold is a
three-seed mean compared with the six-seed recorded gold, so the differences in rank correlation,
top-1, regret and interval width mix the rate with the seed count (algebra2005, all 7 sources at
1e-3, has Kendall tau-b +0.9048 against the recorded gold); 3e-4, the lower edge of the grid, was
chosen for 30 of 49 sources, so the best rate may lie below the grid; the rate is chosen on the
validation split that also picks the epoch (test AUC is not used to choose it); new-run test AUCs
are 4 dp log values mixed with full-precision 1e-3 values (at most 0.00005 per value); the sweep
varies only the learning rate of one recipe._

### 14.12 C3. Layer-mean features for H-score and LogME

Task: Prof. Hazra (task list of 2026-11-30, Paper B, C3): a published comparison reports that
averaging representations over layers raised the correlation of LogME and H-score with fine-tuned
ranks; if this closes much of the frozen-to-fine-tuned gap, the story changes, so it must be known
before writing. Design: docs/paperB_c3_layer_mean_design.md (commit 318cda0, 2026-12-14) fixed the
features, the reproductions, the five outcomes and the reading rule and was committed before any C3
code was committed or run; it also records how the cited paper's quantity differs from this one
(Pearson over 20 language models per dataset there, Spearman over 7 candidates per ranking here).
The scorers, the NLP extractor, the analysis and their tests (commit 5cf1bd6, 2026-12-14) were
tested only on synthetic fixtures before the cluster jobs: 7 KT scoring jobs (12664944 to 12664950),
7 NLP extraction jobs, one per encoder (12665055 to 12665061), one NLP scoring job (12665062), the
tests (job 12666767: 4 analysis tests passed) and the analysis (job 12666824, code at b432840).
Evidence class: pre-specified. Features: knowledge tracing scores the 6 encoder layers of each
candidate, last = layer 6, lmean = the mean of layers 1 to 6, lmean0 = the mean of layers 0 to 6
including the embedding output (scripts/c3_layer_mean_kt.py, line 52); NLP pools each hidden state
with the cls and mean poolings of task4_extract, then averages them in float64 the same way
(scripts/c3_layer_mean_nlp_extract.py, lines 42 to 47). The paired difference is layer mean minus
last layer per ranking (paired(), analysis/paperB_c3_layer_mean.py line 227); the share of the
recorded gap closed is that difference divided by the gap on the new last-layer scores (gap_rows(),
lines 317 to 320), which equals the recorded 14.2 gap to 4 decimals for the primary rows; the
reading rule is verdict() (lines 238 to 247): an interval above zero and at least half the gap
closes much of the gap, an interval above zero but below half improves, an interval below zero is
worse, an interval including zero is no clear change. The rankings, gold and frozen references are
those of 14.2.

Files (md5): paperB_c3_layer_mean_design.md 40bdded33e5dc3668e06eec02248294a, c3_layer_mean_kt.py
cc951c881c80bf12b5659d5d98d9c29c, c3_layer_mean_nlp_extract.py d589b9358d2594afc69f4d62c74fe824,
c3_layer_mean_nlp_score.py a8e29c239790e4068d5f02b6068f45b1, paperB_c3_layer_mean.py
57d9c6ff99f8941d0fd286dde38c7085, test_c3_layer_mean_kt.py 5013d11a47bafb3bee3492058f86de76,
test_c3_layer_mean_nlp.py a5031f1b366038e329956df81b6f0ed4, test_paperB_c3_layer_mean.py
6e09471990d2ffb8b6b3d5d987e2d4f7, executions.tsv 92a3e5250b50727f911fe6f09d4b225b,
frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, bassignana2022_table2.tsv
62dee49cdd471e280430885e28d6dd9d, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e,
frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl
c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6,
frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl
01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5,
frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3, tg1_layerdiag7_kt_algebra2005.jsonl
ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl
d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl
0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl
3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl
8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf,
tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd, c3_kt_algebra2005.jsonl
23f10860e38ce8e654b42841dc86e20a, c3_kt_algebra2006.jsonl ea1f12ec607bb5d85e4ff53154790b2d,
c3_kt_assist2009.jsonl 4680103ee44dac58934155e11c0ff905, c3_kt_assist2017.jsonl
1ed7e04213f4c4bf71c666cea7ce2739, c3_kt_bridge2006.jsonl f6e0cfe9c7e3b97d15d09ccebe64e524,
c3_kt_ednet.jsonl bd36c694eca45af08f0c4de83bf0d8e3, c3_kt_junyi.jsonl
e3458ee48152eb0729e53b3392dc4497, c3_nlp_scores.jsonl 88f90e80dedc755b72d4c52db989fb43,
paperB_c3_layer_mean_report.md fb7a740ea06e9c3185b44653895bd068, paperB_c3_layer_mean_rankings.tsv
fc901dd3c2a5196c8b34611c1e5453c6, paperB_c3_layer_mean_summary.tsv ce5e65d9e0ff7675477c80b83f330882.

Report as written by analysis/paperB_c3_layer_mean.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_c3_layer_mean_design.md (40bdded33e5dc3668e06eec02248294a, committed before any C3 code). Evidence class: pre-specified. Inputs pinned; recorded numbers reproduced from the new last-layer scores.
Settings: KT 7 sources x 7 targets x seeds (42, 1, 2), gold six-seed Track B N=3000 test AUC, frozen gold frozen_linear lambda 1e-4 (seed mean); NLP 5 tasks x 2 poolings x 3 seeds against the published results with the section 13 tie rule. Features: last (L6 or the last hidden state), lmean (layers 1 to last), lmean0 (layers 0 to last). Intervals: cluster bootstrap over targets (KT) or tasks (NLP), 20,000 resamples, random.Random(0), then the leave-one-out range.
Last layer against the recorded scores, largest relative difference: KT hscore 4.72e-08, KT logme 3.41e-09, NLP hscore 1.49e-06, NLP logme 2.53e-06, NLP hscore_shrunk 4.36e-07 (tolerance 0.0001).
Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6, frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5, frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd, c3_kt_algebra2005.jsonl 23f10860e38ce8e654b42841dc86e20a, c3_kt_algebra2006.jsonl ea1f12ec607bb5d85e4ff53154790b2d, c3_kt_assist2009.jsonl 4680103ee44dac58934155e11c0ff905, c3_kt_assist2017.jsonl 1ed7e04213f4c4bf71c666cea7ce2739, c3_kt_bridge2006.jsonl f6e0cfe9c7e3b97d15d09ccebe64e524, c3_kt_ednet.jsonl bd36c694eca45af08f0c4de83bf0d8e3, c3_kt_junyi.jsonl e3458ee48152eb0729e53b3392dc4497, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d, c3_nlp_scores.jsonl 88f90e80dedc755b72d4c52db989fb43.
Code: paperB_c3_layer_mean_design.md 40bdded33e5dc3668e06eec02248294a, paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, warning_metrics.py fb52474862374e4eadc13f2890ac21cb, task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5, task4_ceiling.py b6c823404ae81070a38f398e326753ca, reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314, c3_layer_mean_kt.py cc951c881c80bf12b5659d5d98d9c29c, c3_layer_mean_nlp_extract.py d589b9358d2594afc69f4d62c74fe824, c3_layer_mean_nlp_score.py a8e29c239790e4068d5f02b6068f45b1.

#### Outcome 1: fine-tuned rank correlation, last layer and layer mean

| domain | estimator | feature | rho_tuned [95% CI]; range | top-1 | regret | layer mean minus last, paired [95% CI]; range |
|---|---|---|---|---|---|---|
| KT | hscore | last | +0.5221 [+0.3605, +0.6735]; +0.4762 to +0.5853 | 11/21 | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 |  |
| KT | hscore | lmean | +0.5255 [+0.3401, +0.6888]; +0.4881 to +0.5992 | 12/21 | 0.0017 [0.0007, 0.0026]; 0.0014 to 0.0019 | +0.0034 [-0.0935, +0.1105]; -0.0397 to +0.0337 |
| KT | logme | last | +0.4507 [+0.3044, +0.6071]; +0.3929 to +0.5020 | 10/21 | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 |  |
| KT | logme | lmean | +0.4609 [+0.1429, +0.7007]; +0.4067 to +0.6071 | 9/21 | 0.0042 [0.0011, 0.0095]; 0.0017 to 0.0049 | +0.0102 [-0.2177, +0.2092]; -0.0536 to +0.1052 |
| NLP | hscore | last | +0.3429 [+0.1655, +0.6286]; +0.2098 to +0.3973 | 10/30 | 2.70 [1.04, 4.15]; 2.16 to 3.37 |  |
| NLP | hscore | lmean | +0.5298 [+0.3512, +0.7262]; +0.4435 to +0.5997 | 18/30 | 1.82 [0.70, 2.89]; 1.41 to 2.27 | +0.1869 [+0.0536, +0.3286]; +0.1295 to +0.2336 |
| NLP | logme | last | +0.3405 [+0.1643, +0.6083]; +0.2068 to +0.3988 | 13/30 | 2.46 [0.68, 4.37]; 1.63 to 3.07 |  |
| NLP | logme | lmean | +0.4214 [+0.2750, +0.6500]; +0.3080 to +0.4643 | 18/30 | 1.52 [0.59, 2.33]; 1.22 to 1.90 | +0.0810 [-0.0131, +0.1821]; +0.0387 to +0.1161 |

#### Outcome 2: the gap on layer-mean scores

| domain | estimator | feature | rho_frozen | gap (rho_frozen minus rho_tuned) | recorded gap (last layer) | share of the recorded gap closed |
|---|---|---|---|---|---|---|
| KT | hscore | last | +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.2806 |  |
| KT | hscore | lmean | +0.7908 [+0.7041, +0.8707]; +0.7679 to +0.8194 | +0.2653 [+0.0714, +0.4711]; +0.1845 to +0.3254 | +0.2806 | 0.01 |
| KT | logme | last | +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.2806 |  |
| KT | logme | lmean | +0.7228 [+0.6276, +0.8248]; +0.6865 to +0.7520 | +0.2619 [+0.0238, +0.5357]; +0.1448 to +0.3373 | +0.2806 | 0.04 |
| NLP | hscore | last | +0.8012 [+0.6845, +0.9155]; +0.7649 to +0.8542 | +0.4583 [+0.2429, +0.6655]; +0.3720 to +0.5551 | +0.4583 |  |
| NLP | hscore | lmean | +0.8310 [+0.7571, +0.9024]; +0.8021 to +0.8646 | +0.3012 [+0.1381, +0.4988]; +0.2202 to +0.3586 | +0.4583 | 0.41 |
| NLP | logme | last | +0.7845 [+0.6964, +0.8786]; +0.7440 to +0.8110 | +0.4440 [+0.2524, +0.5643]; +0.4092 to +0.5372 | +0.4440 |  |
| NLP | logme | lmean | +0.8226 [+0.7595, +0.8905]; +0.7917 to +0.8438 | +0.4012 [+0.2226, +0.5548]; +0.3452 to +0.4836 | +0.4440 | 0.18 |

#### Reading (rule fixed in the design)

- KT, hscore: no clear change (inconclusive) (increase +0.0034, recorded gap +0.2806).
- KT, logme: no clear change (inconclusive) (increase +0.0102, recorded gap +0.2806).
- NLP, hscore: improves, but closes less than half of the gap (increase +0.1869, recorded gap +0.4583).
- NLP, logme: no clear change (inconclusive) (increase +0.0810, recorded gap +0.4440).

#### Outcome 3: shrunk H-score (secondary, no verdict)

| domain | estimator | feature | rho_tuned [95% CI]; range | top-1 | regret | layer mean minus last, paired [95% CI]; range |
|---|---|---|---|---|---|---|
| KT | hscore_shrunk | last | +0.5238 [+0.3656, +0.6735]; +0.4782 to +0.5873 | 11/21 | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 |  |
| KT | hscore_shrunk | lmean | +0.5272 [+0.3401, +0.6905]; +0.4901 to +0.6012 | 12/21 | 0.0017 [0.0007, 0.0026]; 0.0014 to 0.0019 | +0.0034 [-0.0935, +0.1122]; -0.0417 to +0.0337 |
| NLP | hscore_shrunk | last | +0.3464 [+0.1917, +0.6143]; +0.2143 to +0.3884 | 8/30 | 3.07 [1.22, 4.86]; 2.48 to 3.84 |  |
| NLP | hscore_shrunk | lmean | +0.5500 [+0.3560, +0.7274]; +0.4688 to +0.6235 | 18/30 | 1.52 [0.59, 2.33]; 1.22 to 1.90 | +0.2036 [+0.0679, +0.3393]; +0.1503 to +0.2545 |

| domain | estimator | feature | rho_frozen | gap (rho_frozen minus rho_tuned) | recorded gap (last layer) | share of the recorded gap closed |
|---|---|---|---|---|---|---|
| KT | hscore_shrunk | last | +0.8044 [+0.7432, +0.8673]; +0.7798 to +0.8294 | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 | +0.2806 |  |
| KT | hscore_shrunk | lmean | +0.7857 [+0.6922, +0.8707]; +0.7619 to +0.8194 | +0.2585 [+0.0561, +0.4694]; +0.1766 to +0.3254 | +0.2806 | 0.01 |
| NLP | hscore_shrunk | last | +0.7988 [+0.6976, +0.9000]; +0.7619 to +0.8378 | +0.4524 [+0.2524, +0.6286]; +0.3810 to +0.5476 | +0.4524 |  |
| NLP | hscore_shrunk | lmean | +0.8155 [+0.7095, +0.9036]; +0.7827 to +0.8676 | +0.2655 [+0.0667, +0.4774]; +0.1756 to +0.3318 | +0.4524 | 0.45 |

Mean rho_tuned, plain or shrunk by last layer or layer mean:

| domain | estimator | last layer | layer mean |
|---|---|---|---|
| KT | plain H-score | +0.5221 | +0.5255 |
| KT | shrunk H-score | +0.5238 | +0.5272 |
| NLP | plain H-score | +0.3429 | +0.5298 |
| NLP | shrunk H-score | +0.3464 | +0.5500 |

#### Outcome 4: layer mean with the embedding output (secondary, no verdict)

| domain | estimator | feature | rho_tuned [95% CI]; range | top-1 | regret | layer mean minus last, paired [95% CI]; range |
|---|---|---|---|---|---|---|
| KT | hscore | lmean0 | +0.4643 [+0.1565, +0.6973]; +0.4127 to +0.6052 | 11/21 | 0.0038 [0.0008, 0.0087]; 0.0015 to 0.0045 | -0.0578 [-0.2364, +0.1105]; -0.1210 to +0.0198 |
| KT | logme | lmean0 | +0.4337 [+0.0306, +0.7007]; +0.3750 to +0.6230 | 11/21 | 0.0043 [0.0002, 0.0117]; 0.0006 to 0.0050 | -0.0170 [-0.3146, +0.1922]; -0.0714 to +0.1210 |
| KT | hscore_shrunk | lmean0 | +0.4575 [+0.1361, +0.6973]; +0.4048 to +0.6052 | 11/21 | 0.0038 [0.0008, 0.0087]; 0.0015 to 0.0045 | -0.0663 [-0.2585, +0.1088]; -0.1310 to +0.0179 |
| NLP | hscore | lmean0 | +0.5333 [+0.3548, +0.7298]; +0.4479 to +0.6042 | 18/30 | 1.82 [0.70, 2.89]; 1.41 to 2.27 | +0.1905 [+0.0607, +0.3321]; +0.1339 to +0.2381 |
| NLP | logme | lmean0 | +0.4250 [+0.2714, +0.6536]; +0.3125 to +0.4717 | 18/30 | 1.52 [0.59, 2.33]; 1.22 to 1.90 | +0.0845 [-0.0179, +0.1929]; +0.0402 to +0.1235 |
| NLP | hscore_shrunk | lmean0 | +0.5524 [+0.3583, +0.7298]; +0.4717 to +0.6265 | 18/30 | 1.52 [0.59, 2.33]; 1.22 to 1.90 | +0.2060 [+0.0667, +0.3452]; +0.1533 to +0.2574 |

#### Outcome 5: Pearson correlation with the fine-tuned values (descriptive, the paper's metric)

| domain | estimator | last | lmean | lmean0 |
|---|---|---|---|---|
| KT | hscore | +0.6522 | +0.6093 | +0.5730 |
| KT | logme | +0.4963 | +0.5707 | +0.5228 |
| KT | hscore_shrunk | +0.6483 | +0.6083 | +0.5700 |
| NLP | hscore | +0.3406 | +0.5057 | +0.5056 |
| NLP | logme | +0.3045 | +0.4230 | +0.4211 |
| NLP | hscore_shrunk | +0.3251 | +0.5252 | +0.5244 |

Files: paperB_c3_layer_mean_rankings.tsv fc901dd3c2a5196c8b34611c1e5453c6, paperB_c3_layer_mean_summary.tsv ce5e65d9e0ff7675477c80b83f330882

_Read: by the design's reading rule, no domain and estimator reaches closes much of the gap; three
of the four verdicts are inconclusive. On knowledge tracing the change in fine-tuned Spearman is
+0.0034 [-0.0935, +0.1105] for H-score and +0.0102 [-0.2177, +0.2092] for LogME, both no clear
change, and for LogME top-1 falls from 10/21 to 9/21 and regret rises from 0.0017 to 0.0042 (point
values, not tested). On NLP, H-score improves by +0.1869 [+0.0536, +0.3286], which is 0.41 of the
recorded +0.4583 gap, so it closes less than half of it; LogME changes by +0.0810 [-0.0131,
+0.1821], no clear change. On lmean scores every gap (6 of 6, shrunk H-score included) still has an
interval above zero: knowledge tracing +0.2653 [+0.0714, +0.4711] for H-score and +0.2619 [+0.0238,
+0.5357] for LogME, NLP +0.3012 [+0.1381, +0.4988] and +0.4012 [+0.2226, +0.5548]. The secondary
rows carry no verdict: shrunk H-score on NLP closes 0.45 of its last-layer gap (+0.4524, not a
recorded gap), and adding the embedding output on knowledge tracing gives an H-score difference of
-0.0578 [-0.2364, +0.1105], inconclusive. On the Pearson correlation (descriptive, the cited paper's
metric) H-score moves from +0.6522 to +0.6093 on knowledge tracing and from +0.3406 to +0.5057 on
NLP, and LogME from +0.4963 to +0.5707 and from +0.3045 to +0.4230, so on this metric LogME rises on
knowledge tracing while H-score falls. The last-layer scores recomputed by the new code reproduce
the recorded ones (largest relative difference 2.53e-06), so the last-layer side reproduces the
recorded pipeline. Limits: the frozen-side correlation also changes with the feature (NLP H-score
+0.8012 to +0.8310, Outcome 2), so the share counts only the fine-tuned side; the NLP encoders have
6 or 12 layers, so the layer mean averages different depths; the NLP intervals rest on 5 task
clusters and the knowledge-tracing ones on 7 targets; NLP is scored against the published fine-tuned
results, as recorded; only plain averaging over layers is tested, not a best layer or an average of
per-layer scores._

### 14.13 D6 and E2. Tuned logistic and MLP frozen readouts on knowledge tracing

Task: Prof. Hazra (task list of 2026-11-30, Paper B): D6, tune the regularization of the frozen
readout and report both logistic and MLP versions, so the reference selector is not a weak probe;
E2, the two domains measure frozen performance differently (knowledge tracing: a logistic readout,
12.10; NLP: the published results of Bassignana et al. (2022), from an MLP head), so report the MLP
version on knowledge tracing next to the NLP reference. Design: docs/paperB_d6_readout_design.md
(commit 318cda0, 2026-12-14) fixed the readouts, the tuning, the reproductions, the five outcomes
and the reading rule and was committed before the D6 code (commit 69f8e2e). The readout script, the
analysis and their tests (2026-12-14) were tested only on synthetic fixtures before the cluster
jobs: 7 readout jobs, one per target (12664937 to 12664943, 21 records each, 147 in all). The first
analysis job (12666864, code at b432840) stopped at the design's R0 reproduction check (test AUC
within 1e-6 of 12.10; largest difference 8.76e-06) before any outcome was computed (the amendment
says the H-score difference was never computed; that code computed it in the same loop but did not
print it). Amendment 1 (docs/paperB_d6_readout_amendment1.md, commit 618fe08, 2026-12-16) set that
tolerance to 5e-5 and the H-score one to relative 1e-4, kept the 14.9 and 14.2 reproductions at the
printed precision, and made the report print how many records exceed the old 1e-6 limit; the
analysis change followed (commit 1b6e051), then one job ran the analysis tests (6 passed) and the
analysis (12667552). Evidence class: pre-specified, with one amendment to a reproduction tolerance
written after the first run stopped and before any outcome was computed; the readout job logs, which
existed then, print the R0, R1 and R2 test AUC of each record (scripts/d6_readout_kt.py, line 261).
Readouts (scripts/d6_readout_kt.py): R0 recomputes the recorded frozen_linear at L2 1e-4 (12.10); R1
chooses the penalty per (target, candidate, seed) from the grid on line 20 by validation AUC on 20%
of the train learners (choose_lam(), line 63), then refits on all train positions; R2 is a
two-hidden-layer MLP of width 256 (train_mlp(), line 77) whose weight decay (line 21) and epoch
count are chosen the same way (choose_mlp(), line 69), then refit (fit_readouts(), line 112). In
analysis/paperB_d6_readout.py: a reference ranking ranks the 7 candidates by a readout's frozen test
AUC and is judged against the fine-tuned gold with the 0.001 AUC tie margin (ref_rec(), line 172);
rho_frozen is the mean over estimator seeds of the Spearman correlation with the readout's seed-mean
frozen test AUC, and the gap is rho_frozen minus rho_tuned (side(), lines 197 to 209); in F1 the
shift part is the reference's regret on the same ranking and the estimation part is the total minus
the shift (f1(), lines 212 to 219); the reading rule is reading() (lines 234 to 243): gap, both
estimators' gap intervals above zero; shift share, the normalized shift at least half of the
normalized total for both estimators; robust failure, the reference misses the fine-tuned winner on
ASSISTments 2017 for all 3 seeds, as R0 does. Gold, rankings, estimator scores and margins are those
of 12.3, 14.2 and 14.9; the ASSISTments 2017 winner of the robust-failure check is that of the
recorded gold, and 14.11 records that under the tuned-rate gold it becomes assist2017 (not a failure
there).

Files (md5): paperB_d6_readout_design.md aebc2b98912cb4abf7509712bae62dc4,
paperB_d6_readout_amendment1.md 728b70aa7c22b00cc25c3905c3b247ff, d6_readout_kt.py
48baee5469db96196138f76618b6e1e1, paperB_d6_readout.py fc40995baa056d3a88c04c90acde3dcd,
test_d6_readout_kt.py 403a12cc43920d654027d0877b112d92, test_paperB_d6_readout.py
ccb587e66044412687bef49b0cedcf97, executions.tsv 92a3e5250b50727f911fe6f09d4b225b,
frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl
c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6,
frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl
01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5,
frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3, tg1_layerdiag7_kt_algebra2005.jsonl
ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl
d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl
0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl
3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl
8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf,
tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd, d6_readout_kt_algebra2005.jsonl
6a2bdca8cfd4748d1fa05c769782bf9b, d6_readout_kt_algebra2006.jsonl cc78ed88b9fa3f02739e641ced22a3dc,
d6_readout_kt_assist2009.jsonl b3bf40f964492927f31886cb088988e0, d6_readout_kt_assist2017.jsonl
b84ef60f922217e954857f3e46553702, d6_readout_kt_bridge2006.jsonl e9e5ff377fc7c5d6252edc110036eec9,
d6_readout_kt_ednet.jsonl 304ac74dba50dc5322ea920e7edab9df, d6_readout_kt_junyi.jsonl
6d2ecda488a486496fdfb55e6eee334c, paperB_d6_readout_report.md 41ad715479ebb1a0c4150d8f48960bcf,
paperB_d6_readout_rankings.tsv 687c7ef05eec2736519dff12479ee79f, paperB_d6_readout_summary.tsv
a9bf678400a49f25a9d71c603e9ffae7.

Report as written by analysis/paperB_d6_readout.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_d6_readout_design.md (aebc2b98912cb4abf7509712bae62dc4, committed before any D6 code) and its amendment 1 docs/paperB_d6_readout_amendment1.md (728b70aa7c22b00cc25c3905c3b247ff, R0 check tolerances, written after the first run stopped at that check, before any outcome was computed). Evidence class: pre-specified. Inputs pinned; recorded numbers reproduced from R0.
Settings: 7 sources x 7 targets x estimator seeds (42, 1, 2); gold six-seed Track B N=3000 test AUC, tie margin 0.001 AUC; R1 penalty grid 1e-6 to 1, R2 two hidden layers of 256, Adam 1e-3, batch 1,024, up to 30 epochs, weight decay 0 to 1e-3, both tuned on 20% of the train learners then refit; scored on the 12.10 test learners. Intervals: cluster bootstrap over targets, 20,000 resamples, random.Random(0), then the leave-one-target-out range.
R0 against 12.10: largest test AUC difference 8.76e-06 (tolerance 5e-05), 46 of 147 records above 1e-06; largest relative H-score difference 6.53e-08 (tolerance 0.0001), 0 of 147 records above 1e-06.
Reproduced: 12.3 estimator rho, top-1 and regret; 14.9 per seed reference +0.5289 15/21 0.0011; 14.9 seed mean reference +0.5510 5/7 0.0007; 14.2 hscore rho_frozen +0.8027 gap +0.2806; 14.2 logme rho_frozen +0.7313 gap +0.2806.
Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6, frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5, frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd, d6_readout_kt_algebra2005.jsonl 6a2bdca8cfd4748d1fa05c769782bf9b, d6_readout_kt_algebra2006.jsonl cc78ed88b9fa3f02739e641ced22a3dc, d6_readout_kt_assist2009.jsonl b3bf40f964492927f31886cb088988e0, d6_readout_kt_assist2017.jsonl b84ef60f922217e954857f3e46553702, d6_readout_kt_bridge2006.jsonl e9e5ff377fc7c5d6252edc110036eec9, d6_readout_kt_ednet.jsonl 304ac74dba50dc5322ea920e7edab9df, d6_readout_kt_junyi.jsonl 6d2ecda488a486496fdfb55e6eee334c.
Code: paperB_d6_readout_design.md aebc2b98912cb4abf7509712bae62dc4, paperB_d6_readout_amendment1.md 728b70aa7c22b00cc25c3905c3b247ff, paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, warning_metrics.py fb52474862374e4eadc13f2890ac21cb, task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5, task4_ceiling.py b6c823404ae81070a38f398e326753ca, reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314, d6_readout_kt.py 48baee5469db96196138f76618b6e1e1.

#### Outcome 1: readout strength

Mean frozen test AUC over the 7 candidates and 3 seeds per target, then over targets; the difference from R0 per target; Spearman of each readout's seed-mean ranking with R0's.

| readout | mean frozen test AUC | minus R0 | Spearman with R0 (mean over targets) |
|---|---|---|---|
| R0 logistic, L2 1e-4 (12.10) | 0.6824 [0.6494, 0.7264]; 0.6625 to 0.6915 |  | +1.0000 |
| R1 tuned logistic | 0.6832 [0.6504, 0.7270]; 0.6634 to 0.6923 | +0.0008 [+0.0005, +0.0010]; +0.0007 to +0.0009 | +0.9541 |
| R2 MLP | 0.6918 [0.6545, 0.7443]; 0.6676 to 0.7017 | +0.0093 [+0.0033, +0.0185]; +0.0051 to +0.0110 | +0.7449 |

R1 penalties chosen (of 147): 0.001 x25, 0.01 x95, 0.1 x23, 1e-05 x1, 1e-06 x3. R2 weight decays chosen: 0 x26, 0.0001 x24, 0.001 x78, 1e-05 x19; epochs chosen: median 5, range 1 to 23.

| target | R1 Spearman with R0 | R2 Spearman with R0 |
|---|---|---|
| assist2017 | +1.0000 | +0.6429 |
| ednet | +0.9643 | +0.9286 |
| junyi | +0.9643 | +0.7857 |
| algebra2005 | +0.8929 | +0.7857 |
| bridge2006 | +0.8929 | +0.7857 |
| assist2009 | +1.0000 | +0.4286 |
| algebra2006 | +0.9643 | +0.8571 |

#### Outcome 2: the frozen reference selector against the fine-tuned gold

| readout | rankings | rho | top-1 | tied | regret |
|---|---|---|---|---|---|
| R0 logistic, L2 1e-4 (12.10), per seed | 21 | +0.5289 [+0.3231, +0.7228]; +0.4683 to +0.6052 | 15/21 | 15/21 | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 |
| R0 logistic, L2 1e-4 (12.10), seed mean | 7 | +0.5510 [+0.3520, +0.7296]; +0.4881 to +0.6310 | 5/7 | 5/7 | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 |
| R1 tuned logistic, per seed | 21 | +0.4966 [+0.2959, +0.6854]; +0.4464 to +0.5714 | 15/21 | 15/21 | 0.0010 [0.0002, 0.0020]; 0.0006 to 0.0012 |
| R1 tuned logistic, seed mean | 7 | +0.5459 [+0.2908, +0.7602]; +0.4881 to +0.6548 | 5/7 | 5/7 | 0.0007 [0.0000, 0.0015]; 0.0003 to 0.0008 |
| R2 MLP, per seed | 21 | +0.5765 [+0.3554, +0.7687]; +0.5278 to +0.6548 | 12/21 | 15/21 | 0.0014 [0.0006, 0.0024]; 0.0011 to 0.0016 |
| R2 MLP, seed mean | 7 | +0.6071 [+0.3316, +0.8265]; +0.5536 to +0.7202 | 4/7 | 6/7 | 0.0004 [0.0001, 0.0009]; 0.0002 to 0.0004 |

| target | R0 logistic, L2 1e-4 (12.10) picks (seeds 42 1 2) | R1 tuned logistic picks (seeds 42 1 2) | R2 MLP picks (seeds 42 1 2) |
|---|---|---|---|
| assist2017 | assist2017, assist2017, assist2017 | assist2017, ednet, assist2017 | assist2017, ednet, ednet |
| ednet | ednet, ednet, ednet | ednet, ednet, ednet | bridge2006, ednet, ednet |
| junyi | ednet, ednet, ednet | ednet, ednet, ednet | ednet, ednet, ednet |
| algebra2005 | ednet, junyi, junyi | ednet, junyi, junyi | ednet, junyi, junyi |
| bridge2006 | junyi, junyi, junyi | junyi, junyi, junyi | junyi, bridge2006, bridge2006 |
| assist2009 | assist2009, assist2009, assist2009 | assist2009, assist2009, assist2009 | ednet, junyi, assist2009 |
| algebra2006 | junyi, algebra2006, algebra2006 | algebra2006, algebra2006, algebra2006 | junyi, algebra2006, algebra2006 |

#### Outcome 3: estimator side (rho_frozen and gap)

Per target: rho_frozen is the mean over estimator seeds of the Spearman correlation with the readout's seed-mean frozen test AUC; gap is rho_frozen minus rho_tuned.

| readout | estimator | rho_tuned | rho_frozen | gap |
|---|---|---|---|---|
| R0 logistic, L2 1e-4 (12.10) | hscore | +0.5221 | +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 |
| R0 logistic, L2 1e-4 (12.10) | logme | +0.4507 | +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 |
| R1 tuned logistic | hscore | +0.5221 | +0.7636 [+0.6344, +0.8588]; +0.7321 to +0.8214 | +0.2415 [+0.1037, +0.4133]; +0.1687 to +0.2778 |
| R1 tuned logistic | logme | +0.4507 | +0.7024 [+0.5391, +0.8299]; +0.6667 to +0.7738 | +0.2517 [+0.0901, +0.4167]; +0.1806 to +0.3075 |
| R2 MLP | hscore | +0.5221 | +0.6327 [+0.4541, +0.8061]; +0.5794 to +0.6885 | +0.1105 [-0.0187, +0.2296]; +0.0694 to +0.1587 |
| R2 MLP | logme | +0.4507 | +0.6122 [+0.3929, +0.8146]; +0.5556 to +0.6845 | +0.1616 [-0.0289, +0.3435]; +0.0972 to +0.2222 |

#### Outcome 4: F1 per ranking (21)

Shift: the readout's reference regret on the same ranking. Estimation: total minus shift. Normalized: divided by the random-pick regret (gold best minus gold mean). Parts rounded separately need not add to the rounded total.

| readout | estimator | part | raw | normalized |
|---|---|---|---|---|
| R0 logistic, L2 1e-4 (12.10) | hscore | total | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.19 [0.06, 0.34]; 0.13 to 0.22 |
| R0 logistic, L2 1e-4 (12.10) | hscore | shift | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 | 0.16 [0.03, 0.31]; 0.10 to 0.19 |
| R0 logistic, L2 1e-4 (12.10) | hscore | est | +0.0002 [+0.0000, +0.0003]; +0.0001 to +0.0002 | +0.02 [+0.00, +0.07]; +0.01 to +0.04 |
| R0 logistic, L2 1e-4 (12.10) | logme | total | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.25 [0.12, 0.40]; 0.21 to 0.30 |
| R0 logistic, L2 1e-4 (12.10) | logme | shift | 0.0011 [0.0002, 0.0022]; 0.0007 to 0.0013 | 0.16 [0.03, 0.31]; 0.10 to 0.19 |
| R0 logistic, L2 1e-4 (12.10) | logme | est | +0.0006 [+0.0001, +0.0015]; +0.0002 to +0.0007 | +0.09 [+0.01, +0.24]; +0.03 to +0.13 |
| R1 tuned logistic | hscore | total | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.19 [0.06, 0.34]; 0.13 to 0.22 |
| R1 tuned logistic | hscore | shift | 0.0010 [0.0002, 0.0020]; 0.0006 to 0.0012 | 0.15 [0.04, 0.32]; 0.09 to 0.18 |
| R1 tuned logistic | hscore | est | +0.0002 [+0.0000, +0.0005]; +0.0001 to +0.0003 | +0.03 [+0.00, +0.06]; +0.02 to +0.04 |
| R1 tuned logistic | logme | total | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.25 [0.12, 0.40]; 0.21 to 0.30 |
| R1 tuned logistic | logme | shift | 0.0010 [0.0002, 0.0020]; 0.0006 to 0.0012 | 0.15 [0.04, 0.32]; 0.09 to 0.18 |
| R1 tuned logistic | logme | est | +0.0007 [+0.0001, +0.0015]; +0.0003 to +0.0008 | +0.10 [+0.01, +0.24]; +0.04 to +0.12 |
| R2 MLP | hscore | total | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.19 [0.06, 0.34]; 0.13 to 0.22 |
| R2 MLP | hscore | shift | 0.0014 [0.0006, 0.0024]; 0.0011 to 0.0016 | 0.21 [0.08, 0.40]; 0.16 to 0.28 |
| R2 MLP | hscore | est | -0.0002 [-0.0013, +0.0008]; -0.0005 to +0.0003 | -0.02 [-0.23, +0.09]; -0.10 to +0.05 |
| R2 MLP | logme | total | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.25 [0.12, 0.40]; 0.21 to 0.30 |
| R2 MLP | logme | shift | 0.0014 [0.0006, 0.0024]; 0.0011 to 0.0016 | 0.21 [0.08, 0.40]; 0.16 to 0.28 |
| R2 MLP | logme | est | +0.0003 [-0.0002, +0.0009]; +0.0000 to +0.0005 | +0.04 [-0.06, +0.10]; +0.00 to +0.06 |

#### Outcome 5: E2, the MLP reference next to the NLP reference

| domain | reference | rho | top-1 | regret |
|---|---|---|---|---|
| KT | R2 MLP, seed mean | +0.6071 | 4/7 | 0.0004 AUC |
| NLP | published frozen result (14.2, 14.9; not recomputed) | +0.5036 | 4/10 | 1.85 points |

#### Reading rule (design)

- R1 tuned logistic: fails robust failure.
- R2 MLP: fails gap, robust failure.
- Algebra 2006 picks (reported, no rule; a near tie): R0 logistic, L2 1e-4 (12.10) junyi, algebra2006, algebra2006; R1 tuned logistic algebra2006, algebra2006, algebra2006; R2 MLP junyi, algebra2006, algebra2006.

Files: paperB_d6_readout_rankings.tsv 687c7ef05eec2736519dff12479ee79f, paperB_d6_readout_summary.tsv a9bf678400a49f25a9d71c603e9ffae7

_Read: by the design's reading rule, neither stronger readout passes all three checks, so the report
does not state that the reference-dependent results are independent of the weak-probe choice. R1,
the tuned logistic readout, passes the gap check (H-score +0.2415 [+0.1037, +0.4133], LogME +0.2517
[+0.0901, +0.4167]) and the shift-share check, and fails the robust-failure check on 1 of 3 seeds:
on ASSISTments 2017 its seed-1 pick is ednet, which the rankings file marks as the fine-tuned
winner, while R0 picks assist2017 for all 3 seeds; R1's seed-mean pick is still assist2017. R2, the
MLP readout, fails the gap check, with both intervals including zero (H-score +0.1105 [-0.0187,
+0.2296], LogME +0.1616 [-0.0289, +0.3435], inconclusive; the leave-one-target-out ranges stay above
zero, +0.0694 to +0.1587 and +0.0972 to +0.2222), fails the robust-failure check (seeds 1 and 2 pick
ednet, and so does its seed mean) and passes the shift-share check. On F1 the shift part stays at
least half of the total under both readouts (point values, as the rule compares them; normalized
shift 0.15 for R1 and 0.21 for R2, against totals of 0.19 for H-score and 0.25 for LogME, which do
not depend on the readout); under R2 the H-score estimation part is -0.0002 [-0.0013, +0.0008],
inconclusive. The readouts differ in strength: R1 adds +0.0008 [+0.0005, +0.0010] mean frozen test
AUC over R0 and keeps nearly the same order (Spearman with R0 +0.9541 on average; penalty 0.01
chosen for 95 of 147 records), while R2 adds +0.0093 [+0.0033, +0.0185] and reorders more (+0.7449
on average, +0.4286 on assist2009). As a selector, R1 has per-seed rho +0.4966 and top-1 15/21, and
R2 +0.5765, top-1 12/21 (tied 15/21) and regret 0.0014, against R0's +0.5289, 15/21 and 0.0011;
these differences from R0 are point values, not tested. E2: with the MLP readout the
knowledge-tracing seed-mean reference has rho +0.6071, top-1 4/7 and regret 0.0004 AUC, next to the
NLP reference of +0.5036, 4/10 and 1.85 points (the published result, not recomputed); the two
references are shown side by side and not compared (different candidates, targets, gold and regret
units). Limits: the R0 records are recomputed features, not the 12.10 files (46 of 147 test AUCs
differ from 12.10 by more than 1e-06, largest 8.76e-06), and the 14.9 and 14.2 reproductions hold at
the printed precision; the robust-failure check uses the recorded gold, whose ASSISTments 2017
winner depends on the fine-tuning learning rate (see the task paragraph); R2 chose the largest
weight decay, 0.001, for 78 of 147 records, so its best setting may lie beyond the grid; R2 matches
the NLP head only in depth (its width, optimizer and schedule are fixed in the design), and it was
trained on knowledge-tracing features; each readout is tuned per candidate on part of the train
learners; the intervals rest on 7 targets; the Algebra 2006 picks carry no rule (a near tie)._

### 14.14 C6. Vision benchmark with two zoos and domain-shifted targets

Task: Prof. Hazra (task list of 2026-11-30, Paper B): C6, on a homogeneous supervised zoo frozen and
fine-tuned rankings may largely agree, so the standard 11-model zoo alone could show a small gap;
she asked for the hypothesis written down before running, two zoos, one or two domain-shifted 2D
targets and a reduced grid of 3 learning rates and 3 seeds, reusing published per-model results for
the standard zoo where possible. Design: docs/paperB_c6_vision_design.md (commit 318cda0,
2026-12-14), committed before any C6 code or run, fixed the hypotheses (H1: on the same targets the
frozen-to-fine-tuned shift is larger in the heterogeneous zoo; H2: within each zoo it is larger on
the domain-shifted targets), the candidates (standard: 11 torchvision ImageNet models;
heterogeneous: 12 timm ViT-B and ConvNeXt-B models, supervised, self-supervised and CLIP-style), the
targets (natural: CIFAR-100, Pets; shifted: EuroSAT, BloodMNIST), the recipe, outcomes 1 to 5 and
the reading rule. The protocol docs/paperB_c6_finetune_protocol.md (commit b5947cd, 2026-12-17)
fixed implementation details before any fine-tuning run. After the 12-run pilot and before the main
runs, the amendment docs/paperB_c6_amendment_bn_momentum.md (commit b5d51b1, 2026-12-17) set
BatchNorm momentum to 0.1 in every network: only mnasnet1_0 changes, its 3 pilot runs were rerun and
the other 9 pilot runs count as main runs. Superseded pilot finding (from the amendment): mnasnet1_0
on CIFAR-100, seed 42, reached a fine-tuned validation accuracy of 49.20, 52.10 and 22.00 at rates
1e-4, 3e-4 and 1e-3 against 65.90 for its frozen logistic reference, with BatchNorm momentum 1 -
0.9997 in torchvision's MNASNet. Runs: frozen features and scores from scripts/c6_extract.py and
scripts/c6_score.py (92 rows); 828 fine-tuning runs of scripts/c6_finetune.py: 816 from 276 jobs of
slurm/generators/gen_c6_gold.sh (all COMPLETED, no error files; the 12 pilot cells skip seed 42),
the 3 mnasnet1_0 pilot reruns and the 9 kept pilot runs. The analysis (analysis/paperB_c6_vision.py
and its test, commit fc1ae79) was tested on synthetic fixtures and on the md5 pins of the real
inputs only, then run once on the cluster (test job 12709309, analysis job 12709327). Evidence
class: pre-specified for outcomes 1 to 5 and the reading. Definitions in
analysis/paperB_c6_vision.py: the gold of a model and target is the rate with the highest mean
validation accuracy over seeds 42, 1, 2 (smaller rate on a tie), scored by the mean test accuracy at
that rate, and single-seed golds take seed s at the same rate (gold_cell(), line 150); rho_ref is
the Spearman correlation between the frozen logistic reference test accuracy and the gold, the gap
is rho_frozen minus rho_tuned per estimator, regrets are in accuracy points against the best gold,
and the F1 parts are divided by the mean regret of a random pick (outcomes(), line 173); a rank-1
tie in any selector stops the script (pick(), line 158; none occurred); a comparison holds when the
predicted direction holds on the mean gold and in at least 2 of the 3 single-seed golds (holds(),
line 196), a larger shift being a lower rho_ref (comparisons(), line 203); Supported needs 4 of 4
shift and at least 6 of 8 gap comparisons, Contradicted the opposite direction in 4 of 4 shift
comparisons, and Mixed is anything else (reading(), line 222). Outcome 5 uses
configs/c6/logme2021_table5.tsv, the fine-tuned accuracies of You et al. (2021, LogME, arXiv
2102.11005 v3, Table 5), which cover 9 of the 11 standard models (their zoo lacks resnet34 and
mnasnet1_0) and only CIFAR-100 and Pets; the design's descriptive standard-zoo table on the
published natural targets (frozen side only) is not produced here. The post-hoc diagnostics
(analysis/paperB_c6_posthoc.py and its test) were written after the C6 report was read; they change
no rule and no result and are descriptive: the heterogeneous zoo without convnextv2_base.fcmae
(results(), line 34), the seed spread (sample SD over the 3 seeds) against the spread of the mean
gold across models (population SD; spread(), line 41), the golds below their frozen reference, and
the estimation part on single-seed golds.

Files (md5): docs/paperB_c6_vision_design.md 1dfd7a9a1e64637f21b9ac53f50b0c19,
docs/paperB_c6_finetune_protocol.md 85992c3e3c7bc74ba9cf0392f0cb5455,
docs/paperB_c6_amendment_bn_momentum.md f6142a4bf7299375d033ce56158830a7, scripts/c6_setup_data.py
7e4104542242c9b427d720d00029560c, scripts/c6_extract.py f7f34fdfe323a4ad196ef53c1873a63a,
scripts/c6_score.py 4da39bbcda099dbc8bf311ba2658363c, scripts/c6_finetune.py
fb6e5c78eaef09be8754e08b8274d887, scripts/c6_pilot_report.py 02434e14223488920b8277d52cf786d9,
slurm/generators/gen_c6_gold.sh 2585978beb4baccbac2bd4030e22209b, analysis/paperB_c6_vision.py
78e40705383c134c0124ff3aef0dcf02, tests/test_paperB_c6_vision.py bdff15dcc3d0d495485a1ebca29c1ff5,
analysis/paperB_c6_posthoc.py d258ffae6ac0d66e91ee71e32465dc2e, tests/test_paperB_c6_posthoc.py
7bc2fa1d3715a456acdad742afa0087f, configs/c6/logme2021_table5.tsv 9ed0efc5cc9c381bb906638eb4d26618,
benchmark_final/c6_frozen_standard_cifar100.tsv 063858014bc8df2df6a09d70fba9f771,
benchmark_final/c6_frozen_standard_pets.tsv 92c15817d886738b49dfe55dd0bf493a,
benchmark_final/c6_frozen_standard_eurosat.tsv 2591fd9eaacf8c762120c4e4124941fb,
benchmark_final/c6_frozen_standard_bloodmnist.tsv 8d48b66eb30503d6d5efd8a1276cb654,
benchmark_final/c6_frozen_hetero_cifar100.tsv f7d4074df8557e8a090776718d64b23b,
benchmark_final/c6_frozen_hetero_pets.tsv 2a4f91876ccbd5cb7b42aa1c259852c3,
benchmark_final/c6_frozen_hetero_eurosat.tsv 2034d18e144a23cd6bcae116e5b4922d,
benchmark_final/c6_frozen_hetero_bloodmnist.tsv 75afefa37463cabd26800046b3b62fb6,
benchmark_final/paperB_c6_vision_report.md 2d7515b799b4b4e83690275a2e8f8cd1,
benchmark_final/paperB_c6_vision.tsv 3428cf54656de1aa72feeb2f663dfbcf,
benchmark_final/paperB_c6_vision_gold.tsv b5bdd82cc27c71dd81628bf9d213e63d,
benchmark_final/paperB_c6_posthoc_report.md b6c8aec11f284ba00d302a341a9e0fe3.

Report as written by analysis/paperB_c6_vision.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_c6_vision_design.md (pre-specified, committed before any C6 code or run), protocol docs/paperB_c6_finetune_protocol.md, BatchNorm amendment docs/paperB_c6_amendment_bn_momentum.md. Gold: the rate with the highest mean validation accuracy over seeds 42, 1, 2 (smaller rate on a tie), scored by the mean test accuracy at that rate, in accuracy points; single-seed golds are seed s at that rate. Frozen reference: logistic readout test accuracy. Spearman with average ranks; a rank-1 tie in any selector stops the script.

#### Settings and inputs

- Rates: standard 0.0001, 0.0003, 0.001; heterogeneous 1e-05, 3e-05, 0.0001. Seeds 42, 1, 2. Targets cifar100, pets, eurosat, bloodmnist (natural cifar100, pets; shifted eurosat, bloodmnist).
- Run records: 828; accuracy recomputed from the saved predictions and equal in all; prediction md5s equal the records; script md5 fb6e5c78eaef09be8754e08b8274d887 in 819, none in the 9 kept pilot runs (amendment); runs with a non-finite loss: 0.
- Frozen reference rule (validation argmax C, smaller on a tie) rechecked in 92 rows; LogME not converged in 0, reference fit not converged in 0.
- Command: analysis/paperB_c6_vision.py --runs /projects/algl/dai.hany/c6_runs --frozen benchmark_final --published configs/c6/logme2021_table5.tsv --out benchmark_final/paperB_c6_vision
- Input md5s:
  - analysis/build_transfer_benchmark.py: ca042b4d9df9b9c5ea73bb787ec95314
  - analysis/evaluate_estimators.py: 932d47edb25ee618c9af0b241e77eb22
  - c6_frozen_hetero_bloodmnist.tsv: 75afefa37463cabd26800046b3b62fb6
  - c6_frozen_hetero_cifar100.tsv: f7d4074df8557e8a090776718d64b23b
  - c6_frozen_hetero_eurosat.tsv: 2034d18e144a23cd6bcae116e5b4922d
  - c6_frozen_hetero_pets.tsv: 2a4f91876ccbd5cb7b42aa1c259852c3
  - c6_frozen_standard_bloodmnist.tsv: 8d48b66eb30503d6d5efd8a1276cb654
  - c6_frozen_standard_cifar100.tsv: 063858014bc8df2df6a09d70fba9f771
  - c6_frozen_standard_eurosat.tsv: 2591fd9eaacf8c762120c4e4124941fb
  - c6_frozen_standard_pets.tsv: 92c15817d886738b49dfe55dd0bf493a
  - docs/paperB_c6_amendment_bn_momentum.md: f6142a4bf7299375d033ce56158830a7
  - docs/paperB_c6_finetune_protocol.md: 85992c3e3c7bc74ba9cf0392f0cb5455
  - docs/paperB_c6_vision_design.md: 1dfd7a9a1e64637f21b9ac53f50b0c19
  - published: 9ed0efc5cc9c381bb906638eb4d26618
  - scripts/c6_extract.py: f7f34fdfe323a4ad196ef53c1873a63a
  - scripts/c6_finetune.py: fb6e5c78eaef09be8754e08b8274d887
  - scripts/c6_score.py: 4da39bbcda099dbc8bf311ba2658363c
  - src/rounding.py: e1e87995288c37c6fe896e7fc2b28085

#### Gold rates

| zoo | target | rate counts | at a grid edge |
|---|---|---|---|
| standard | cifar100 | 0.0001 x4, 0.0003 x6, 0.001 x1 | 5 of 11 |
| standard | pets | 0.0001 x8, 0.0003 x2, 0.001 x1 | 9 of 11 |
| standard | eurosat | 0.0001 x6, 0.0003 x4, 0.001 x1 | 7 of 11 |
| standard | bloodmnist | 0.0001 x3, 0.0003 x6, 0.001 x2 | 5 of 11 |
| hetero | cifar100 | 1e-05 x3, 3e-05 x5, 0.0001 x4 | 7 of 12 |
| hetero | pets | 1e-05 x1, 3e-05 x6, 0.0001 x5 | 6 of 12 |
| hetero | eurosat | 1e-05 x3, 3e-05 x4, 0.0001 x5 | 8 of 12 |
| hetero | bloodmnist | 1e-05 x3, 3e-05 x7, 0.0001 x2 | 5 of 12 |

#### Outcome 1. Frozen-to-fine-tuned shift (oracle rho; lower is a larger shift)

| zoo | target | rho_ref, mean gold | single-seed range | reference pick | top-1 | regret (points) | random-pick regret |
|---|---|---|---|---|---|---|---|
| standard | cifar100 | 0.7455 | 0.7091 to 0.7727 | densenet201 | no | 1.58 | 3.24 |
| standard | pets | 0.8364 | 0.7517 to 0.8383 | inception_v3 | yes | 0.00 | 1.23 |
| standard | eurosat | 0.4749 | 0.4406 to 0.6849 | densenet201 | no | 0.18 | 0.19 |
| standard | bloodmnist | 0.2273 | -0.0961 to 0.1007 | densenet201 | no | 0.06 | 0.06 |
| hetero | cifar100 | 0.8741 | 0.8531 to 0.9021 | vit_base_patch14_dinov2.lvd142m | no | 0.16 | 9.49 |
| hetero | pets | 0.7692 | 0.6970 to 0.7762 | vit_base_patch14_dinov2.lvd142m | no | 0.10 | 1.57 |
| hetero | eurosat | 0.7123 | 0.5385 to 0.7671 | vit_base_patch16_224.dino | no | 0.12 | 0.37 |
| hetero | bloodmnist | -0.1333 | -0.6277 to 0.2772 | vit_base_patch16_224.dino | no | 0.19 | 0.15 |

#### Outcome 2. Estimators against the frozen reference and the gold (mean gold)

| zoo | target | estimator | rho_frozen | rho_tuned | gap (single-seed range) | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|
| standard | cifar100 | hscore | +0.4273 | +0.7727 | -0.3455 (-0.3727 to -0.3091) | resnet152 | yes | 0.00 |
| standard | cifar100 | logme | +0.5091 | +0.7545 | -0.2455 (-0.2909 to -0.2091) | resnet101 | no | 0.72 |
| standard | pets | hscore | +0.7727 | +0.7000 | +0.0727 (+0.0757 to +0.2032) | inception_v3 | yes | 0.00 |
| standard | pets | logme | +0.6727 | +0.7455 | -0.0727 (-0.0835 to +0.0349) | inception_v3 | yes | 0.00 |
| standard | eurosat | hscore | +0.5604 | +0.7517 | -0.1913 (-0.1503 to -0.0743) | resnet101 | no | 0.02 |
| standard | eurosat | logme | +0.2688 | +0.4100 | -0.1412 (-0.1367 to -0.0137) | resnet101 | no | 0.02 |
| standard | bloodmnist | hscore | +0.5182 | +0.0182 | +0.5000 (+0.0570 to +0.7745) | resnet101 | no | 0.03 |
| standard | bloodmnist | logme | +0.0818 | -0.1000 | +0.1818 (-0.0734 to +0.4434) | resnet101 | no | 0.03 |
| hetero | cifar100 | hscore | +0.8601 | +0.8252 | +0.0350 (+0.0280 to +0.0490) | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | cifar100 | logme | +0.8951 | +0.9091 | -0.0140 (-0.0280 to -0.0070) | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | pets | hscore | +0.9161 | +0.8531 | +0.0629 (+0.0350 to +0.1735) | convnext_base.fb_in1k | yes | 0.00 |
| hetero | pets | logme | +0.9301 | +0.8601 | +0.0699 (+0.0559 to +0.2015) | convnext_base.fb_in1k | yes | 0.00 |
| hetero | eurosat | hscore | +0.8531 | +0.4421 | +0.4110 (+0.3278 to +0.5734) | convnext_base.clip_laion2b | no | 0.10 |
| hetero | eurosat | logme | +0.8042 | +0.4526 | +0.3516 (+0.3173 to +0.4965) | convnext_base.clip_laion2b | no | 0.10 |
| hetero | bloodmnist | hscore | +0.9371 | -0.1509 | +1.0879 (+0.7336 to +1.4407) | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | logme | +0.9371 | -0.1684 | +1.1055 (+0.7160 to +1.4832) | vit_base_patch16_224.dino | no | 0.19 |

#### Outcome 3. Hypothesis comparisons

A comparison holds if the predicted direction holds on the mean gold and in at least 2 of the 3 single-seed golds. Supported: 4 of 4 shift and at least 6 of 8 gap comparisons hold. Contradicted: the opposite direction holds in 4 of 4 shift comparisons. Mixed: anything else. A direction count, not a significance claim.

##### H1: Mixed (shift 1/4, gap 7/8, opposite shift 2/4)

| kind | larger expected | than | mean gold | seeds (k of 3) | holds | opposite |
|---|---|---|---|---|---|---|
| shift | hetero cifar100 | standard cifar100 | no | 0 | no | yes |
| gap hscore | hetero cifar100 | standard cifar100 | yes | 3 | yes | no |
| gap logme | hetero cifar100 | standard cifar100 | yes | 3 | yes | no |
| shift | hetero pets | standard pets | yes | 2 | yes | no |
| gap hscore | hetero pets | standard pets | no | 1 | no | yes |
| gap logme | hetero pets | standard pets | yes | 3 | yes | no |
| shift | hetero eurosat | standard eurosat | no | 1 | no | yes |
| gap hscore | hetero eurosat | standard eurosat | yes | 3 | yes | no |
| gap logme | hetero eurosat | standard eurosat | yes | 3 | yes | no |
| shift | hetero bloodmnist | standard bloodmnist | yes | 1 | no | no |
| gap hscore | hetero bloodmnist | standard bloodmnist | yes | 3 | yes | no |
| gap logme | hetero bloodmnist | standard bloodmnist | yes | 3 | yes | no |

##### H2 standard: Supported (shift 4/4, gap 6/8, opposite shift 0/4)

| kind | larger expected | than | mean gold | seeds (k of 3) | holds | opposite |
|---|---|---|---|---|---|---|
| shift | standard eurosat | standard cifar100 | yes | 3 | yes | no |
| gap hscore | standard eurosat | standard cifar100 | yes | 3 | yes | no |
| gap logme | standard eurosat | standard cifar100 | yes | 3 | yes | no |
| shift | standard bloodmnist | standard cifar100 | yes | 3 | yes | no |
| gap hscore | standard bloodmnist | standard cifar100 | yes | 3 | yes | no |
| gap logme | standard bloodmnist | standard cifar100 | yes | 3 | yes | no |
| shift | standard eurosat | standard pets | yes | 3 | yes | no |
| gap hscore | standard eurosat | standard pets | no | 0 | no | yes |
| gap logme | standard eurosat | standard pets | no | 1 | no | yes |
| shift | standard bloodmnist | standard pets | yes | 3 | yes | no |
| gap hscore | standard bloodmnist | standard pets | yes | 2 | yes | no |
| gap logme | standard bloodmnist | standard pets | yes | 3 | yes | no |

##### H2 hetero: Supported (shift 4/4, gap 8/8, opposite shift 0/4)

| kind | larger expected | than | mean gold | seeds (k of 3) | holds | opposite |
|---|---|---|---|---|---|---|
| shift | hetero eurosat | hetero cifar100 | yes | 3 | yes | no |
| gap hscore | hetero eurosat | hetero cifar100 | yes | 3 | yes | no |
| gap logme | hetero eurosat | hetero cifar100 | yes | 3 | yes | no |
| shift | hetero bloodmnist | hetero cifar100 | yes | 3 | yes | no |
| gap hscore | hetero bloodmnist | hetero cifar100 | yes | 3 | yes | no |
| gap logme | hetero bloodmnist | hetero cifar100 | yes | 3 | yes | no |
| shift | hetero eurosat | hetero pets | yes | 3 | yes | no |
| gap hscore | hetero eurosat | hetero pets | yes | 3 | yes | no |
| gap logme | hetero eurosat | hetero pets | yes | 3 | yes | no |
| shift | hetero bloodmnist | hetero pets | yes | 3 | yes | no |
| gap hscore | hetero bloodmnist | hetero pets | yes | 3 | yes | no |
| gap logme | hetero bloodmnist | hetero pets | yes | 3 | yes | no |

#### Outcome 4. F1 vision bars (mean gold; definition of RESULTS.md 14.7)

Shift part: regret of the frozen reference pick. Estimation part: estimator regret minus the shift part. Normalized: divided by the mean regret of a uniformly random pick on the same target. Parts rounded separately need not add to the rounded total.

| zoo | target | estimator | shift | estimation | shift normalized | estimation normalized |
|---|---|---|---|---|---|---|
| standard | cifar100 | hscore | 1.58 | -1.58 | 0.4884 | -0.4884 |
| standard | cifar100 | logme | 1.58 | -0.86 | 0.4884 | -0.2653 |
| standard | pets | hscore | 0.00 | +0.00 | 0.0000 | +0.0000 |
| standard | pets | logme | 0.00 | +0.00 | 0.0000 | +0.0000 |
| standard | eurosat | hscore | 0.18 | -0.16 | 0.9327 | -0.8363 |
| standard | eurosat | logme | 0.18 | -0.16 | 0.9327 | -0.8363 |
| standard | bloodmnist | hscore | 0.06 | -0.03 | 0.9565 | -0.4783 |
| standard | bloodmnist | logme | 0.06 | -0.03 | 0.9565 | -0.4783 |
| hetero | cifar100 | hscore | 0.16 | -0.12 | 0.0172 | -0.0127 |
| hetero | cifar100 | logme | 0.16 | -0.12 | 0.0172 | -0.0127 |
| hetero | pets | hscore | 0.10 | -0.10 | 0.0635 | -0.0635 |
| hetero | pets | logme | 0.10 | -0.10 | 0.0635 | -0.0635 |
| hetero | eurosat | hscore | 0.12 | -0.02 | 0.3297 | -0.0659 |
| hetero | eurosat | logme | 0.12 | -0.02 | 0.3297 | -0.0659 |
| hetero | bloodmnist | hscore | 0.19 | +0.00 | 1.3115 | +0.0000 |
| hetero | bloodmnist | logme | 0.19 | +0.00 | 1.3115 | +0.0000 |

#### Outcome 5. Standard-zoo gold against published accuracies (descriptive)

Kendall tau-b over the models both cover; recipes differ, so this is not a gate.

| target | models | tau_b | sources |
|---|---|---|---|
| cifar100 | 9 | +0.8333 | You et al. 2021 (LogME, arXiv 2102.11005 v3) Table 5 p. 13 |
| pets | 9 | +0.3889 | You et al. 2021 (LogME, arXiv 2102.11005 v3) Table 5 p. 13 |

#### C6 post-hoc diagnostics (not pre-specified)

Post-hoc report as written by analysis/paperB_c6_posthoc.py, its title replaced by this heading and
its headings lowered three levels:

Post hoc: written after the C6 analysis (analysis/paperB_c6_vision.py) was run and read. It changes no rule and no result of docs/paperB_c6_vision_design.md; every number here is descriptive. Definitions of rho_ref, gap, top-1, regret and the reading rule are those of analysis/paperB_c6_vision.py (outcomes(), holds(), comparisons(), reading()).

##### Inputs

- analysis/paperB_c6_posthoc.py: d258ffae6ac0d66e91ee71e32465dc2e
- analysis/paperB_c6_vision.py: 78e40705383c134c0124ff3aef0dcf02
- c6_frozen_hetero_bloodmnist.tsv: 75afefa37463cabd26800046b3b62fb6
- c6_frozen_hetero_cifar100.tsv: f7d4074df8557e8a090776718d64b23b
- c6_frozen_hetero_eurosat.tsv: 2034d18e144a23cd6bcae116e5b4922d
- c6_frozen_hetero_pets.tsv: 2a4f91876ccbd5cb7b42aa1c259852c3
- c6_frozen_standard_bloodmnist.tsv: 8d48b66eb30503d6d5efd8a1276cb654
- c6_frozen_standard_cifar100.tsv: 063858014bc8df2df6a09d70fba9f771
- c6_frozen_standard_eurosat.tsv: 2591fd9eaacf8c762120c4e4124941fb
- c6_frozen_standard_pets.tsv: 92c15817d886738b49dfe55dd0bf493a
- paperB_c6_vision_gold.tsv: b5bdd82cc27c71dd81628bf9d213e63d

##### 1. Heterogeneous zoo without convnextv2_base.fcmae (11 models)

convnextv2_base.fcmae is the one model whose CIFAR-100 gold is far below its frozen reference (section 3). Mean gold, with the single-seed range in parentheses. The standard zoo is unchanged.

| target | rho_ref, 12 models | rho_ref, 11 models | hscore gap, 12 | hscore gap, 11 | logme gap, 12 | logme gap, 11 |
|---|---|---|---|---|---|---|
| cifar100 | 0.8741 (0.8531 to 0.9021) | 0.8364 (0.8091 to 0.8727) | +0.0350 (+0.0280 to +0.0490) | +0.0455 (+0.0364 to +0.0636) | -0.0140 (-0.0280 to -0.0070) | -0.0182 (-0.0364 to -0.0182) |
| pets | 0.7692 (0.6970 to 0.7762) | 0.7000 (0.6059 to 0.7091) | +0.0629 (+0.0350 to +0.1735) | +0.0818 (+0.0455 to +0.2258) | +0.0699 (+0.0559 to +0.2015) | +0.0909 (+0.0727 to +0.2622) |
| eurosat | 0.7123 (0.5385 to 0.7671) | 0.6256 (0.4000 to 0.6970) | +0.4110 (+0.3278 to +0.5734) | +0.5351 (+0.4264 to +0.7455) | +0.3516 (+0.3173 to +0.4965) | +0.4578 (+0.4129 to +0.6455) |
| bloodmnist | -0.1333 (-0.6277 to 0.2772) | -0.3196 (-0.6745 to 0.1507) | +1.0879 (+0.7336 to +1.4407) | +1.2515 (+0.8634 to +1.4587) | +1.1055 (+0.7160 to +1.4832) | +1.2743 (+0.8406 to +1.5049) |

- H1, 12 models: Mixed (shift 1/4, gap 7/8, opposite shift 2/4).
- H2 hetero, 12 models: Supported (shift 4/4, gap 8/8, opposite shift 0/4).
- H1, 11 models: Mixed (shift 2/4, gap 7/8, opposite shift 2/4).
- H2 hetero, 11 models: Supported (shift 4/4, gap 8/8, opposite shift 0/4).

##### 2. Seed spread against the spread of the gold across models

Lowest, highest, range and SD across models use the mean gold of each model (SD across models is the population SD); best minus second is the lead of the best model; mean seed SD is the sample SD of the 3 single-seed golds of a model, averaged over the zoo's models; ratio is mean seed SD divided by the SD across models. Accuracy points.

| zoo | target | lowest | highest | range | SD across models | best minus second | mean seed SD | ratio |
|---|---|---|---|---|---|---|---|---|
| standard | cifar100 | 72.32 | 79.07 | 6.75 | 2.19 | 0.72 | 0.30 | 0.14 |
| standard | pets | 89.25 | 92.77 | 3.52 | 1.20 | 0.02 | 0.28 | 0.24 |
| standard | eurosat | 98.09 | 98.55 | 0.46 | 0.17 | 0.02 | 0.10 | 0.58 |
| standard | bloodmnist | 99.01 | 99.15 | 0.15 | 0.05 | 0.01 | 0.09 | 1.85 |
| hetero | cifar100 | 31.65 | 91.08 | 59.43 | 15.52 | 0.04 | 3.48 | 0.22 |
| hetero | pets | 90.02 | 94.86 | 4.83 | 1.42 | 0.10 | 0.26 | 0.18 |
| hetero | eurosat | 95.93 | 98.68 | 2.75 | 0.73 | 0.05 | 0.31 | 0.43 |
| hetero | bloodmnist | 98.97 | 99.21 | 0.24 | 0.08 | 0.02 | 0.09 | 1.19 |

##### 3. Fine-tuned gold below the frozen reference

| zoo | target | models (mean gold against frozen reference test accuracy) |
|---|---|---|
| standard | cifar100 | none |
| standard | pets | resnet152 92.15 against 92.83; densenet121 90.94 against 91.50; mnasnet1_0 89.25 against 90.90; mobilenet_v2 89.83 against 90.92; inception_v3 92.77 against 93.16 |
| standard | eurosat | none |
| standard | bloodmnist | none |
| hetero | cifar100 | convnextv2_base.fcmae 31.65 against 44.21 |
| hetero | pets | vit_base_patch16_224.augreg_in21k_ft_in1k 93.66 against 94.49; vit_base_patch16_224.dino 92.34 against 93.65; vit_base_patch14_dinov2.lvd142m 94.76 against 95.91; convnext_base.fb_in22k_ft_in1k 94.59 against 94.77 |
| hetero | eurosat | none |
| hetero | bloodmnist | none |

Models below their frozen reference: 10 of 92.

##### 4. Estimation part on single-seed golds

Estimation part as in outcome 4 (estimator regret minus the regret of the frozen reference pick), computed on each single-seed gold.

Single-seed rows with a positive estimation part: 8 of 48: hetero cifar100 seed 1 hscore; hetero cifar100 seed 1 logme; hetero cifar100 seed 2 hscore; hetero cifar100 seed 2 logme; hetero pets seed 2 hscore; hetero pets seed 2 logme; hetero eurosat seed 42 hscore; hetero eurosat seed 42 logme.

_Read: by the design's reading rule, H2 is Supported in both zoos (standard: shift 4/4, gap 6/8;
heterogeneous: shift 4/4, gap 8/8), so within each zoo the frozen-to-fine-tuned shift is larger on
the domain-shifted targets than on the natural ones. H1 is Mixed (shift 1/4, gap 7/8, opposite shift
2/4): the estimators' gap is larger in the heterogeneous zoo in 7 of 8 comparisons, but the
estimator-free shift is larger there only on Pets (on the mean gold and in 2 of 3 seeds), smaller on
CIFAR-100 (rho_ref 0.8741 against 0.7455) and EuroSAT (0.7123 against 0.4749), and on BloodMNIST
larger on the mean gold (-0.1333 against 0.2273) but in only 1 of 3 seeds. The reading is a
direction count over 4 targets, not a significance claim. On the expected baseline, the standard zoo
on natural targets, rho_ref is 0.7455 (CIFAR-100) and 0.8364 (Pets). The shifted targets are near
the accuracy ceiling, which limits what the H2 result shows. Post hoc: the mean golds on EuroSAT and
BloodMNIST lie between 95.93 and 99.21 points; on BloodMNIST they span 0.15 points (standard) and
0.24 (heterogeneous) across models, and the mean seed SD is larger than the SD across models (ratio
1.85 and 1.19; EuroSAT 0.58 and 0.43; natural targets 0.14 to 0.24), so seed noise is comparable to
the spread of the golds being ranked and the larger shift on BloodMNIST is in part a reordering of
models whose golds are nearly equal (single-seed rho_ref -0.6277 to 0.2772 in the heterogeneous
zoo). On the shifted targets a random pick loses 0.06 to 0.37 points and the frozen reference pick
0.06 to 0.19 (more than a random pick on heterogeneous BloodMNIST, 0.19 against 0.15). Post hoc,
removing convnextv2_base.fcmae (chosen after its result was seen; its CIFAR-100 gold is 31.65
against a frozen reference of 44.21) leaves H1 Mixed (shift 2/4, gap 7/8, opposite shift 2/4) and H2
Supported in the heterogeneous zoo (shift 4/4, gap 8/8). After the BatchNorm amendment no
standard-zoo CIFAR-100 gold is below its frozen reference, mnasnet1_0 included (its Pets gold is,
89.25 against 90.90). On the mean gold the estimation part of the F1 table is at or below zero in
every row, so there the estimators' picks lose no more than the frozen reference pick; post hoc, it
is positive in 8 of 48 single-seed rows, all in the heterogeneous zoo. Outcome 5 (descriptive;
recipes differ): Kendall tau-b between the standard-zoo gold and the published accuracies is +0.8333
on CIFAR-100 and +0.3889 on Pets over 9 models. Limits: 10 of 92 golds are below their frozen
reference, 9 of them on Pets; the gold rate is at a grid edge for 5 to 9 of the 11 or 12 models in
each cell (standard Pets 9 of 11), and the design does not extend the grid; zoo type is not a single
controlled variable (the heterogeneous zoo also differs in era, size and pretraining data); domain
shift rests on two datasets; one recipe per zoo, with training caps and 10 epochs below published
recipes; the 9 kept pilot runs predate the record's script md5._

### 14.15 C7. SFDA, PED, TransRate, GBC and LEAD on the vision benchmark

Task: Prof. Hazra (task list of 2026-11-30, Paper B): C7, run SFDA, PED, LEAD, TransRate and GBC on
the vision benchmark with the official code, and not on knowledge tracing. Design:
docs/paperB_c7_estimators_design.md (commit 318cda0, 2026-12-14), committed before any C7 code or
run, fixed the source rule (official repository; else the authors' printed listing; else a later
paper's public code; else our own from the paper), the inputs (the C6 training features and labels
of both zoos on the 4 targets, the C6 golds and frozen reference), outcomes 1 to 5 and the reading
rule. Amendment 1 (commit 4864636, 2026-12-18) fixed PED's rescaling input (run A: ImageNet
validation features; run B: the candidate's own training features, as sensitivity). Amendment 2
(commit a9afefb, with the scorer, before any C7 score) fixed the sources found at setup and made run
B PED's main run, because ImageNet validation images were not available (Harry, 2026-12-18); run A
was not run. Amendment 3 (commit 4698374, 2026-12-18) fixed the LEAD settings the paper leaves open
and the analysis details; it was written after the SFDA, PED, TransRate and GBC scores existed
(checked then only for md5s, row counts, status and agreement between two compute nodes) and before
any LEAD score or C7 correlation with a gold. Sources: SFDA and PED official repositories
(TencentARC/SFDA 3b7edf76, lixiaotong97/PED e5af6e79, called unchanged); TransRate the authors'
printed listing (src/estimators/transrate.py); GBC the authors' code in google-research
stable_transfer, transcribed from TensorFlow to numpy (src/estimators/gbc.py); LEAD our
implementation from the paper (src/estimators/lead.py; no authors' code found). Runs:
scripts/c7_score.py at commit b3c55f3 (md5 d4618cef67529a9f55669eccabfabffa; jobs 12712660 to
12712667, the c7r2 files) and at commit 9321cd0 for LEAD (md5 286144b7ae4f1598732945955a1615e4,
pinned below, which only adds LEAD; jobs 12713268 and 12713269, tests job 12713241); every row
scored with status ok. The analysis (analysis/paperB_c7_estimators.py and its test, commit 4f4e5db)
was tested on synthetic fixtures; before its commit it was run on the Mac on real inputs only for
the md5 pins, the C6 reproduction and the LEAD log parsing, with no C7 correlation with a gold
computed; it then ran once on the cluster (job 12715032). Evidence class: pre-specified for outcomes
1 to 5 and the reading; the LEAD diagnostics are descriptive. Definitions in
analysis/paperB_c7_estimators.py: rho_frozen, rho_tuned, gap = rho_frozen minus rho_tuned, pick,
top-1 and regret against the best gold in the zoo, and weighted tau = scipy.stats.weightedtau(score,
gold) with its defaults (judge(), line 135, and tau_w(), line 127; Spearman, pick and the rank-1 tie
stop from analysis/paperB_c6_vision.py pick(), line 158); the script reproduces every C6 value of
benchmark_final/paperB_c6_vision.tsv and checks its own H-score and LogME values against them
(reproduce_c6(), line 84, and all_outcomes(), line 146); the reading counts the 8 (zoo, target)
cells with gap > 0 on the mean gold: at least 6, the gap holds; at most 2, no gap; otherwise mixed
(reading(), line 169); Outcome 3 applies the C6 rule (a comparison holds on the mean gold and in at
least 2 of the 3 single-seed golds; holds() of analysis/paperB_c6_vision.py, line 196) to the gaps
(comparisons(), line 177); Outcome 4 is weighted tau of each score against the fine-tuned accuracies
of configs/c6/logme2021_table5.tsv over the 9 standard models they cover, next to the values in
configs/c7/published_tauw.tsv, checked against the rendered PDF pages (published(), line 204); the
LEAD diagnostics map each c_k line and liblinear warning of the pinned LEAD logs to the model scored
next and check each score against the score file (lead_log(), line 220).

Files (md5): docs/paperB_c7_estimators_design.md 8866ba38d76ad7bd8fde9d265a5a09e5,
docs/paperB_c7_amendment1_ped_rescaling.md eca3f5a88997c6fdfbd92ace6146fcc7,
docs/paperB_c7_amendment2_sources.md 2bf65324f24f2a77e97ac69abf722b96,
docs/paperB_c7_amendment3_lead_and_analysis.md 6d9d2a4d0adcb48a50db5ddd652e897a, scripts/c7_score.py
286144b7ae4f1598732945955a1615e4, src/estimators/transrate.py fbed49fcdf0e567b72e8d17bbfa96fc9,
src/estimators/gbc.py 08045d654dda3382f29b0d3ccf32dbf8, src/estimators/lead.py
48f0416851a7d96dccd4f81333621c61, tests/test_c7_score.py 4d621146e5101715f793e91f61f921d2,
tests/test_lead.py 3ebdcd1d0b8dd2fe15d6f543efe4a7c7, analysis/paperB_c7_estimators.py
929c4aebe7ba7121c994350821a6ae82, tests/test_paperB_c7_estimators.py
2442cdd0bf50ea09e336abd0a66dafe7, analysis/paperB_c6_vision.py 78e40705383c134c0124ff3aef0dcf02,
configs/c6/logme2021_table5.tsv 9ed0efc5cc9c381bb906638eb4d26618, configs/c7/published_tauw.tsv
4c0dfac215263eadb8b0355446004257, benchmark_final/c7r2_standard_sfda.tsv
f81e3580b1755c082e308ebd94e80a5e, benchmark_final/c7r2_standard_ped.tsv
f45db3245313a31d774477885e853c8b, benchmark_final/c7r2_standard_transrate.tsv
1c29dc8633aa0845a2088c450f4b43c7, benchmark_final/c7r2_standard_gbc.tsv
5d7202b6a177da7a2e3058aa5a412403, benchmark_final/c7r2_hetero_sfda.tsv
b79220cd64db77dfe13d3c9a06b5ad88, benchmark_final/c7r2_hetero_ped.tsv
4bd9d5675109f394cb7021616cc023a6, benchmark_final/c7r2_hetero_transrate.tsv
b2a051a81cf3db93b0fdb96ca4a05526, benchmark_final/c7r2_hetero_gbc.tsv
196f4f653f87dcd6b3b0f8e8b35128ba, benchmark_final/c7lead_standard.tsv
a5dfc01cd4f2758c01455a730a814dd4, benchmark_final/c7lead_hetero.tsv
dde3fcd0db81488b1988f38c863496ab, c7lead_standard_12713268.log 3b15c9de67c14d32ffda74c11e83c9d0,
c7lead_hetero_12713269.log 6cf8f42a22a341bc91248d131b32c3c6, benchmark_final/paperB_c6_vision.tsv
3428cf54656de1aa72feeb2f663dfbcf, benchmark_final/paperB_c6_vision_gold.tsv
b5bdd82cc27c71dd81628bf9d213e63d, benchmark_final/paperB_c7_estimators_report.md
557e2a1055ac6257160bbe8e6212bf09, benchmark_final/paperB_c7_estimators.tsv
132385ca3301550900b08613eb0556b6.

Report as written by analysis/paperB_c7_estimators.py, its title replaced by this heading and its
headings lowered two levels:

PED main run is run B (general_X = the candidate's own training features), not the authors' rescaling (amendment 2: ImageNet validation images unavailable).

Design docs/paperB_c7_estimators_design.md with amendments 1 to 3 (pre-specified; amendment 3 was written after the c7r2 scores existed and before any C7 correlation with a gold). Golds, frozen reference, H-score and LogME from C6 (benchmark_final/paperB_c6_vision*.tsv, reproduced exactly). Spearman with average ranks; weighted tau is scipy.stats.weightedtau(score, gold) with its defaults; a rank-1 tie stops the script. Top-1 and regret are against the best gold in the whole zoo.

#### Settings and inputs

- Sources: sfda official; ped official, run B (not the authors' rescaling); transrate authors' listing; gbc authors' code transcribed; lead ours.
- Seeds 42, 1, 2; targets cifar100, pets, eurosat, bloodmnist.
- Not scorable (dropped, never imputed): standard sfda 0; standard ped 0; standard transrate 0; standard gbc 0; hetero sfda 0; hetero ped 0; hetero transrate 0; hetero gbc 0; standard lead 0; hetero lead 0.
- Command: analysis/paperB_c7_estimators.py --frozen benchmark_final --c6-table benchmark_final/paperB_c6_vision.tsv --gold benchmark_final/paperB_c6_vision_gold.tsv --scores benchmark_final --lead-logs . --out benchmark_final/paperB_c7_estimators
- Input md5s:
  - analysis/paperB_c6_vision.py: 78e40705383c134c0124ff3aef0dcf02
  - c6 gold: b5bdd82cc27c71dd81628bf9d213e63d
  - c6 table: 3428cf54656de1aa72feeb2f663dfbcf
  - c6_frozen_hetero_bloodmnist.tsv: 75afefa37463cabd26800046b3b62fb6
  - c6_frozen_hetero_cifar100.tsv: f7d4074df8557e8a090776718d64b23b
  - c6_frozen_hetero_eurosat.tsv: 2034d18e144a23cd6bcae116e5b4922d
  - c6_frozen_hetero_pets.tsv: 2a4f91876ccbd5cb7b42aa1c259852c3
  - c6_frozen_standard_bloodmnist.tsv: 8d48b66eb30503d6d5efd8a1276cb654
  - c6_frozen_standard_cifar100.tsv: 063858014bc8df2df6a09d70fba9f771
  - c6_frozen_standard_eurosat.tsv: 2591fd9eaacf8c762120c4e4124941fb
  - c6_frozen_standard_pets.tsv: 92c15817d886738b49dfe55dd0bf493a
  - c7lead_hetero.tsv: dde3fcd0db81488b1988f38c863496ab
  - c7lead_hetero_12713269.log: 6cf8f42a22a341bc91248d131b32c3c6
  - c7lead_standard.tsv: a5dfc01cd4f2758c01455a730a814dd4
  - c7lead_standard_12713268.log: 3b15c9de67c14d32ffda74c11e83c9d0
  - c7r2_hetero_gbc.tsv: 196f4f653f87dcd6b3b0f8e8b35128ba
  - c7r2_hetero_ped.tsv: 4bd9d5675109f394cb7021616cc023a6
  - c7r2_hetero_sfda.tsv: b79220cd64db77dfe13d3c9a06b5ad88
  - c7r2_hetero_transrate.tsv: b2a051a81cf3db93b0fdb96ca4a05526
  - c7r2_standard_gbc.tsv: 5d7202b6a177da7a2e3058aa5a412403
  - c7r2_standard_ped.tsv: f45db3245313a31d774477885e853c8b
  - c7r2_standard_sfda.tsv: f81e3580b1755c082e308ebd94e80a5e
  - c7r2_standard_transrate.tsv: 1c29dc8633aa0845a2088c450f4b43c7
  - configs/c6/logme2021_table5.tsv: 9ed0efc5cc9c381bb906638eb4d26618
  - configs/c7/published_tauw.tsv: 4c0dfac215263eadb8b0355446004257
  - docs/paperB_c7_amendment1_ped_rescaling.md: eca3f5a88997c6fdfbd92ace6146fcc7
  - docs/paperB_c7_amendment2_sources.md: 2bf65324f24f2a77e97ac69abf722b96
  - docs/paperB_c7_amendment3_lead_and_analysis.md: 6d9d2a4d0adcb48a50db5ddd652e897a
  - docs/paperB_c7_estimators_design.md: 8866ba38d76ad7bd8fde9d265a5a09e5
  - scripts/c7_score.py: 286144b7ae4f1598732945955a1615e4

#### Reading (design rule: gap > 0 on at least 6 of 8 cells, the gap holds; at most 2, no gap; otherwise mixed; mean gold)

| estimator | cells with gap > 0 | reading | single-seed counts (seeds 42, 1, 2) |
|---|---|---|---|
| hscore | 6 of 8 | the gap holds | 6, 6, 6 |
| logme | 4 of 8 | mixed | 3, 5, 4 |
| sfda | 7 of 8 | the gap holds | 6, 7, 7 |
| ped | 7 of 8 | the gap holds | 5, 6, 6 |
| transrate | 6 of 8 | the gap holds | 3, 5, 5 |
| gbc | 6 of 8 | the gap holds | 7, 8, 6 |
| lead | 6 of 8 | the gap holds | 7, 8, 6 |

H-score and LogME rows apply the same rule to the C6 values, for comparison.

#### Outcomes 1 and 2. Against the frozen reference and the gold (mean gold)

| zoo | target | estimator | n | rho_frozen | rho_tuned | gap (single-seed range) | tau_w | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | cifar100 | hscore | 11 | +0.4273 | +0.7727 | -0.3455 (-0.3727 to -0.3091) | +0.7379 | resnet152 | yes | 0.00 |
| standard | cifar100 | logme | 11 | +0.5091 | +0.7545 | -0.2455 (-0.2909 to -0.2091) | +0.6634 | resnet101 | no | 0.72 |
| standard | cifar100 | sfda | 11 | +0.5091 | +0.7909 | -0.2818 (-0.3091 to -0.2364) | +0.7721 | resnet152 | yes | 0.00 |
| standard | cifar100 | ped | 11 | +0.2364 | +0.5182 | -0.2818 (-0.3091 to -0.2455) | +0.2756 | inception_v3 | no | 2.29 |
| standard | cifar100 | transrate | 11 | -0.0455 | +0.4273 | -0.4727 (-0.5000 to -0.4636) | +0.3604 | inception_v3 | no | 2.29 |
| standard | cifar100 | gbc | 11 | +0.8273 | +0.7091 | +0.1182 (+0.1000 to +0.1364) | +0.6872 | resnet101 | no | 0.72 |
| standard | cifar100 | lead | 11 | +0.6182 | +0.3273 | +0.2909 (+0.2364 to +0.3000) | +0.1517 | resnet34 | no | 3.52 |
| standard | pets | hscore | 11 | +0.7727 | +0.7000 | +0.0727 (+0.0757 to +0.2032) | +0.6018 | inception_v3 | yes | 0.00 |
| standard | pets | logme | 11 | +0.6727 | +0.7455 | -0.0727 (-0.0835 to +0.0349) | +0.6529 | inception_v3 | yes | 0.00 |
| standard | pets | sfda | 11 | +0.7364 | +0.6182 | +0.1182 (-0.0199 to +0.2990) | +0.2924 | resnet152 | no | 0.62 |
| standard | pets | ped | 11 | +0.7182 | +0.6091 | +0.1091 (-0.0609 to +0.2899) | +0.2278 | resnet152 | no | 0.62 |
| standard | pets | transrate | 11 | +0.4273 | +0.3818 | +0.0455 (-0.1240 to +0.2587) | +0.3016 | resnet101 | no | 0.24 |
| standard | pets | gbc | 11 | +0.5909 | +0.7636 | -0.1727 (-0.2929 to +0.0123) | +0.5390 | resnet101 | no | 0.24 |
| standard | pets | lead | 11 | -0.3182 | -0.2545 | -0.0636 (-0.3501 to +0.0281) | -0.3051 | resnet34 | no | 0.88 |
| standard | eurosat | hscore | 11 | +0.5604 | +0.7517 | -0.1913 (-0.1503 to -0.0743) | +0.6343 | resnet101 | no | 0.02 |
| standard | eurosat | logme | 11 | +0.2688 | +0.4100 | -0.1412 (-0.1367 to -0.0137) | +0.4649 | resnet101 | no | 0.02 |
| standard | eurosat | sfda | 11 | +0.7608 | +0.6651 | +0.0957 (+0.0137 to +0.2460) | +0.4367 | densenet201 | no | 0.18 |
| standard | eurosat | ped | 11 | +0.7380 | +0.5011 | +0.2369 (+0.1093 to +0.3098) | +0.3126 | densenet201 | no | 0.18 |
| standard | eurosat | transrate | 11 | -0.2916 | +0.1686 | -0.4601 (-0.3462 to -0.2413) | +0.1524 | inception_v3 | no | 0.35 |
| standard | eurosat | gbc | 11 | +0.6424 | +0.0501 | +0.5923 (+0.3690 to +0.4963) | -0.0440 | densenet169 | no | 0.05 |
| standard | eurosat | lead | 11 | +0.6879 | +0.3052 | +0.3827 (+0.2050 to +0.2870) | +0.0843 | densenet121 | no | 0.04 |
| standard | bloodmnist | hscore | 11 | +0.5182 | +0.0182 | +0.5000 (+0.0570 to +0.7745) | -0.0815 | resnet101 | no | 0.03 |
| standard | bloodmnist | logme | 11 | +0.0818 | -0.1000 | +0.1818 (-0.0734 to +0.4434) | -0.0205 | resnet101 | no | 0.03 |
| standard | bloodmnist | sfda | 11 | +0.7727 | +0.1455 | +0.6273 (+0.3526 to +0.9055) | -0.1231 | densenet201 | no | 0.06 |
| standard | bloodmnist | ped | 11 | +0.6364 | +0.0636 | +0.5727 (+0.1021 to +0.9842) | -0.1611 | densenet201 | no | 0.06 |
| standard | bloodmnist | transrate | 11 | -0.2000 | -0.4091 | +0.2091 (-0.5973 to +0.3904) | -0.4089 | inception_v3 | no | 0.15 |
| standard | bloodmnist | gbc | 11 | +0.1091 | +0.1818 | -0.0727 (-0.0602 to +0.4607) | +0.3780 | googlenet | yes | 0.00 |
| standard | bloodmnist | lead | 11 | +0.7273 | +0.0455 | +0.6818 (+0.3703 to +1.1885) | -0.0425 | densenet201 | no | 0.06 |
| hetero | cifar100 | hscore | 12 | +0.8601 | +0.8252 | +0.0350 (+0.0280 to +0.0490) | +0.6886 | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | cifar100 | logme | 12 | +0.8951 | +0.9091 | -0.0140 (-0.0280 to -0.0070) | +0.7567 | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | cifar100 | sfda | 12 | +0.9790 | +0.8322 | +0.1469 (+0.1259 to +0.1608) | +0.6428 | vit_base_patch14_dinov2.lvd142m | no | 0.16 |
| hetero | cifar100 | ped | 12 | +0.3147 | +0.1189 | +0.1958 (+0.1259 to +0.2308) | +0.0999 | convnextv2_base.fcmae | no | 59.43 |
| hetero | cifar100 | transrate | 12 | +0.8881 | +0.8322 | +0.0559 (+0.0629 to +0.0769) | +0.7625 | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | cifar100 | gbc | 12 | +0.9510 | +0.8042 | +0.1469 (+0.1189 to +0.1678) | +0.6161 | vit_base_patch14_dinov2.lvd142m | no | 0.16 |
| hetero | cifar100 | lead | 12 | +0.5944 | +0.4545 | +0.1399 (+0.0839 to +0.1608) | +0.5296 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes | 0.00 |
| hetero | pets | hscore | 12 | +0.9161 | +0.8531 | +0.0629 (+0.0350 to +0.1735) | +0.8240 | convnext_base.fb_in1k | yes | 0.00 |
| hetero | pets | logme | 12 | +0.9301 | +0.8601 | +0.0699 (+0.0559 to +0.2015) | +0.8091 | convnext_base.fb_in1k | yes | 0.00 |
| hetero | pets | sfda | 12 | +0.5664 | +0.3497 | +0.2168 (+0.1538 to +0.2022) | +0.1376 | convnext_base.fb_in22k_ft_in1k | no | 0.27 |
| hetero | pets | ped | 12 | -0.4196 | -0.4266 | +0.0070 (-0.0490 to +0.0070) | -0.4894 | convnextv2_base.fcmae | no | 4.83 |
| hetero | pets | transrate | 12 | +0.5664 | +0.1818 | +0.3846 (+0.2722 to +0.4266) | +0.0127 | vit_base_patch16_224.augreg_in21k_ft_in1k | no | 1.20 |
| hetero | pets | gbc | 12 | +0.9580 | +0.7133 | +0.2448 (+0.2085 to +0.2517) | +0.5045 | convnext_base.fb_in22k_ft_in1k | no | 0.27 |
| hetero | pets | lead | 12 | +0.0210 | -0.1678 | +0.1888 (+0.1331 to +0.2657) | -0.2581 | vit_base_patch16_224.augreg_in21k_ft_in1k | no | 1.20 |
| hetero | eurosat | hscore | 12 | +0.8531 | +0.4421 | +0.4110 (+0.3278 to +0.5734) | +0.3318 | convnext_base.clip_laion2b | no | 0.10 |
| hetero | eurosat | logme | 12 | +0.8042 | +0.4526 | +0.3516 (+0.3173 to +0.4965) | +0.3345 | convnext_base.clip_laion2b | no | 0.10 |
| hetero | eurosat | sfda | 12 | +0.8811 | +0.5088 | +0.3723 (+0.2717 to +0.5804) | +0.4091 | convnext_base.clip_laion2b | no | 0.10 |
| hetero | eurosat | ped | 12 | +0.6224 | +0.4351 | +0.1873 (-0.1861 to +0.3776) | +0.3374 | vit_base_patch16_224.dino | no | 0.12 |
| hetero | eurosat | transrate | 12 | -0.0839 | -0.1263 | +0.0424 (-0.3475 to +0.1888) | -0.1102 | convnext_base.fb_in22k_ft_in1k | no | 0.15 |
| hetero | eurosat | gbc | 12 | +0.7762 | +0.5193 | +0.2569 (+0.2718 to +0.4212) | +0.2781 | convnext_base.clip_laion2b | no | 0.10 |
| hetero | eurosat | lead | 12 | +0.7203 | +0.7509 | -0.0306 (-0.0350 to +0.1809) | +0.5459 | vit_base_patch16_clip_224.laion2b | no | 0.12 |
| hetero | bloodmnist | hscore | 12 | +0.9371 | -0.1509 | +1.0879 (+0.7336 to +1.4407) | -0.0466 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | logme | 12 | +0.9371 | -0.1684 | +1.1055 (+0.7160 to +1.4832) | -0.0624 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | sfda | 12 | +0.9510 | -0.2667 | +1.2177 (+0.8598 to +1.5646) | -0.1491 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | ped | 12 | +0.8392 | -0.3719 | +1.2111 (+0.8041 to +1.6123) | -0.1858 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | transrate | 12 | +0.4196 | +0.3895 | +0.0301 (-0.1891 to +0.2423) | +0.4710 | convnext_base.fb_in22k_ft_in1k | yes | 0.00 |
| hetero | bloodmnist | gbc | 12 | +0.6993 | +0.2000 | +0.4993 (+0.3505 to +0.9440) | +0.1494 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | lead | 12 | +0.6993 | -0.0737 | +0.7730 (+0.5818 to +1.3377) | -0.2308 | vit_base_patch16_224.augreg_in21k_ft_in1k | no | 0.24 |

Frozen reference against the gold (C6 Outcome 1, oracle rho on the mean gold): standard cifar100 0.7455; standard pets 0.8364; standard eurosat 0.4749; standard bloodmnist 0.2273; hetero cifar100 0.8741; hetero pets 0.7692; hetero eurosat 0.7123; hetero bloodmnist -0.1333.

#### Outcome 3. C6 hypothesis comparisons on the gap, per added estimator

A comparison holds if the larger gap is where predicted on the mean gold and in at least 2 of 3 single-seed golds (C6 rule); opposite, the reverse. Counts, not a significance claim.

| estimator | H1 holds | H1 opposite | H2 standard holds | H2 standard opposite | H2 hetero holds | H2 hetero opposite |
|---|---|---|---|---|---|---|
| sfda | 4/4 | 0/4 | 3/4 | 1/4 | 4/4 | 0/4 |
| ped | 2/4 | 2/4 | 4/4 | 0/4 | 3/4 | 1/4 |
| transrate | 3/4 | 1/4 | 3/4 | 1/4 | 0/4 | 3/4 |
| gbc | 3/4 | 1/4 | 3/4 | 1/4 | 4/4 | 0/4 |
| lead | 1/4 | 2/4 | 3/4 | 0/4 | 2/4 | 2/4 |

#### Outcome 4. Weighted tau against the LogME Table 5 golds (standard zoo; descriptive, not a gate)

Our scores against the published fine-tuned accuracies over the models those golds cover, next to the published weighted tau. Their zoos and fine-tuning differ from ours. PED values here are not the authors' rescaling.

| target | estimator | models | ours | published |
|---|---|---|---|---|
| cifar100 | hscore | 9 of 9 | +0.7953 | none |
| cifar100 | logme | 9 of 9 | +0.6171 | 0.692 (Shao et al. 2022 (SFDA, arXiv 2207.03036 v2), Table 1, p. 10); 0.603 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| cifar100 | sfda | 9 of 9 | +0.7497 | 0.866 (Shao et al. 2022 (SFDA, arXiv 2207.03036 v2), Table 1, p. 10); 0.749 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| cifar100 | ped | 9 of 9 | +0.3054 | 0.749 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| cifar100 | transrate | 9 of 9 | +0.4429 | none |
| cifar100 | gbc | 9 of 9 | +0.5624 | 0.830 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| cifar100 | lead | 9 of 9 | +0.2491 | 0.835 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| pets | hscore | 9 of 9 | +0.5420 | none |
| pets | logme | 9 of 9 | +0.5298 | 0.411 (Shao et al. 2022 (SFDA, arXiv 2207.03036 v2), Table 1, p. 10); 0.372 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| pets | sfda | 9 of 9 | +0.6340 | 0.734 (Shao et al. 2022 (SFDA, arXiv 2207.03036 v2), Table 1, p. 10); 0.625 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| pets | ped | 9 of 9 | +0.5876 | 0.625 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| pets | transrate | 9 of 9 | +0.5144 | none |
| pets | gbc | 9 of 9 | +0.4786 | 0.358 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |
| pets | lead | 9 of 9 | -0.1466 | 0.841 (Hu et al. 2024 (LEAD, arXiv 2507.14559 v1), Table 1, p. 6) |

#### Outcome 5. Seconds per score (CPU, scoring only)

| zoo | estimator | scores | median seconds |
|---|---|---|---|
| hetero | gbc | 48 | 0.6 |
| hetero | lead | 48 | 10.4 |
| hetero | ped | 48 | 5.1 |
| hetero | sfda | 48 | 4.9 |
| hetero | transrate | 48 | 0.3 |
| standard | gbc | 44 | 1.3 |
| standard | lead | 44 | 24.1 |
| standard | ped | 44 | 11.6 |
| standard | sfda | 44 | 6.5 |
| standard | transrate | 44 | 1.8 |

#### LEAD diagnostics (from the pinned LEAD logs)

c_k near 1 leaves the SVM cross-entropy alone; near 0 pulls every sample to its label, so the score is near 0 whatever the SVM fit.

| zoo | target | lowest c_k median (model) | median of c_k medians | highest |
|---|---|---|---|---|
| standard | cifar100 | 0.4939 (resnet34) | 0.8116 | 0.9054 |
| standard | pets | 0.8021 (resnet34) | 0.9332 | 0.9790 |
| standard | eurosat | 0.9716 (resnet34) | 0.9892 | 0.9961 |
| standard | bloodmnist | 0.9560 (resnet34) | 0.9873 | 0.9946 |
| hetero | cifar100 | 0.0134 (vit_base_patch16_224.augreg_in21k_ft_in1k) | 0.6975 | 0.9789 |
| hetero | pets | 0.2569 (vit_base_patch16_224.augreg_in21k_ft_in1k) | 0.8852 | 0.9955 |
| hetero | eurosat | 0.6956 (vit_base_patch16_224.augreg_in21k_ft_in1k) | 0.9647 | 0.9985 |
| hetero | bloodmnist | 0.7392 (vit_base_patch16_224.augreg_in21k_ft_in1k) | 0.9779 | 0.9987 |

liblinear ConvergenceWarnings (LinearSVC default iteration limit, as amendment 3 fixes it): 3, in hetero cifar100 vit_base_patch14_dinov2.lvd142m (1); hetero pets vit_base_patch14_dinov2.lvd142m (1); hetero pets convnext_base.fb_in22k_ft_in1k (1).

_Read: by the design's reading rule (gap > 0 on at least 6 of 8 cells on the mean gold), the gap
holds for all five added estimators: SFDA 7 of 8, PED 7 of 8, TransRate 6 of 8, GBC 6 of 8 and LEAD
6 of 8, as for H-score (6 of 8); LogME, from C6, is mixed (4 of 8). The margins are thin: TransRate,
GBC and LEAD are at the threshold, and on the single-seed golds TransRate has 3, 5 and 5 cells, PED
5, 6 and 6, SFDA 6, 7 and 7, and GBC and LEAD 7, 8 and 6 (the same cells on seeds 42 and 1,
different cells on seed 2). The reading is a count over 8 cells, not a significance claim. On
heterogeneous BloodMNIST, where the frozen reference itself has rho_ref -0.1333 against the gold,
the gap is largest for SFDA (+1.2177), PED (+1.2111) and LEAD (+0.7730), as for H-score (+1.0879)
and LogME (+1.1055); TransRate's gap there is +0.0301 (its largest is heterogeneous Pets, +0.3846),
and GBC's largest is standard EuroSAT (+0.5923). Outcome 3 (counts out of 4): H1 holds for SFDA 4,
GBC 3, TransRate 3, PED 2 and LEAD 1; H2 holds in the standard zoo for 3 or 4 of the added
estimators each, and in the heterogeneous zoo for SFDA 4, GBC 4, PED 3, LEAD 2 and TransRate 0
(opposite 3). Caveats: PED is run B, not the authors' rescaling. LEAD is our implementation from the
paper; its weighted tau against the LogME Table 5 golds (+0.2491 on CIFAR-100, -0.1466 on Pets) is
far from the published 0.835 and 0.841. Our values differ from the published ones for other
estimators too, since zoos, golds and features differ (SFDA, official code, +0.7497 and +0.6340
against 0.866 and 0.734 in the SFDA paper or 0.749 and 0.625 in the LEAD paper; PED run B +0.3054
against 0.749 on CIFAR-100; GBC +0.5624 against 0.830 on CIFAR-100 and +0.4786 against 0.358 on
Pets), but LEAD's differences are the largest and on Pets the sign is reversed; the LEAD row
therefore describes LEAD as implemented here. Seen after the run (descriptive): LEAD picks the model
with the lowest c_k median in 5 of 8 cells (resnet34 on standard CIFAR-100 and Pets;
vit_base_patch16_224.augreg_in21k_ft_in1k on heterogeneous CIFAR-100, Pets and BloodMNIST); on
heterogeneous CIFAR-100 that median is 0.0134, where the score is near 0 whatever the SVM fit. There
were 3 liblinear convergence warnings, all in heterogeneous cells. PED's regret of 59.43 on
heterogeneous CIFAR-100 comes from its pick convnextv2_base.fcmae, the model whose CIFAR-100 gold is
far below its frozen reference in C6. As in C6, a gap on the mean gold can fall outside its
single-seed range (H-score, standard Pets: +0.0727, seeds +0.0757 to +0.2032), since rho against the
mean gold is not the mean of the single-seed rhos. The median time per score on CPU is 0.3 to 24.1
seconds. Limits: the design's limits apply (4 targets per zoo; our features differ from the
published settings; defaults not tuned on our golds); Outcome 4 compares different zoos and golds
and is not a gate._

### 14.16 C5. Adaptation regimes on knowledge tracing: probe, last block, LP-FT, full

Task: Prof. Hazra (task list of 2026-11-30, Paper B): C5, measure the frozen-to-fine-tuned gap as
adaptation deepens (linear probe, LoRA or last-block tuning, full fine-tuning, LP-FT), on knowledge
tracing and a small vision subset. This section is the knowledge-tracing part; the vision subset is
a later section. Design: docs/paperB_c5_adaptation_regimes_design.md (commit 318cda0, 2026-12-14),
committed before any C5 code or run, fixed the hypothesis (the shift grows with depth: probe < last
block < full fine-tuning), the regimes (P: the tensors loaded from the source are frozen and the
tensors the loader does not transfer train; B: P plus the last of the 6 encoder layers; F: the
recorded Track B gold; LP-FT: P for 5 epochs, then the full recipe), the gold recipe, outcomes 1 to
4 and the reading rule (B minus P and F minus B; LP-FT reported against P and F without a rule).
Fixed in the analysis script before the analysis was first run (after the C5 training runs ended;
only the pilot AUCs of assist2017 had been seen), as its reading of the design: the predicted
direction is negative for the shift difference and positive for the gap differences; a point
estimate of exactly zero counts as not in the predicted direction (the design has no branch for it);
LP-FT against P is reported as LP-FT minus P, next to the design's F minus LP-FT. Evidence class:
pre-specified. Runs: scripts/c5_adapt.py at commit c5d4a08 (md5 eb8961d14c2b84683261fce3f80e1622,
checked here from git); the file pinned below is the later version of commit 76ae079, which only
adds an abort when the encoder lacks a shared tensor; the cluster clone stayed at c5d4a08 until all
441 runs ended. A pilot of 21 runs (assist2017, seed 42, the 7 sources x 3 regimes) passed the gate
of tools/c5_pilot_gate.py (job 12716166); the pilot runs count as main runs, as the design fixes
when nothing changes (the clone stayed at c5d4a08); the other 420 runs came from
slurm/generators/gen_c5_kt_jobs_v2.sh; all 441 jobs COMPLETED. Analysis:
analysis/paperB_c5_regimes.py, tested on synthetic fixtures, then run once on the cluster at commit
2e7ef5c (md5 68e0098133071de35fc861bd2b547280, job 12748744). That run labelled gap_logme Partly
supported: its F minus B point estimate was a floating-point residue just above zero of a difference
that is exactly zero, while the script's rule text already counted an exact zero as not in the
predicted direction. The comparison was then fixed to count a value within 1e-12 of zero as zero
(commit 382fc96, post hoc: made after the first run's verdicts were seen) and the analysis rerun
(job 12748851): every number and every other verdict is unchanged, the gap_logme verdict becomes Not
supported. The report below is the rerun's. Definitions in analysis/paperB_c5_regimes.py: the gold
of a regime is the mean test AUC over seeds 42, 1, 2 per target and source, and F is that mean over
the recorded runs of executions.tsv (full_gold(), line 136); shift = Spearman correlation between
the 12.10 R0 frozen reference and a regime's gold, per target (outcomes(), line 194); gap =
rho_frozen as 14.2 minus the target's mean rho_tuned (line 202); paired differences, intervals and
the leave-one-target-out range per summarize(), line 179; the reading rule per verdict(), line 185.

Files (md5): docs/paperB_c5_adaptation_regimes_design.md eb8f232fc096b22c42421839869e5788,
scripts/c5_adapt.py 16655a36f65be9a916330554ff8cb69a, tools/c5_pilot_gate.py
00b737064aea2152c50c74121d40b2ff, slurm/generators/gen_c5_kt_jobs_v2.sh
921b541233b49d4ebde94a9c3f26671d, analysis/paperB_c5_regimes.py 23a4463c07ad2978609a5e1a6d4cc49b,
tests/test_paperB_c5_regimes.py 6e2fd99cae9f501d7c8a80e3a211dbc5,
/projects/algl/dai.hany/c5kt_v2_20261220/paperB_c5_regimes_report.md
9193ea6367ba5606abc954554ee3ed98,
/projects/algl/dai.hany/c5kt_v2_20261220/paperB_c5_regimes_runs.tsv
e55d2043b94e98bc3f867908a12ee7c9,
/projects/algl/dai.hany/c5kt_v2_20261220/paperB_c5_regimes_targets.tsv
52fb5e5c7cbc1143381e7d0b97a2ac63,
/projects/algl/dai.hany/c5kt_v2_20261220/paperB_c5_regimes_summary.tsv
d5f196f25d5dc17e7ef8e78bdd310545, /projects/algl/dai.hany/c5kt_v2_20261220/c5kt2_12748851.log
97c25a549487dede39db5989e33aa871.

Report as written by analysis/paperB_c5_regimes.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_c5_adaptation_regimes_design.md (eb8f232fc096b22c42421839869e5788, committed before any C5 code or run). Evidence class: pre-specified. Code and inputs pinned; recorded numbers reproduced.
Runs: 441 C5 logs (probe, block, lpft x 7 targets x 7 sources x seeds 42, 1, 2), one per run and none outside the grid; each has one c5 settings line with the recipe (epochs 20, lp_epochs 5, batch_size 64, lr 0.001, warmup_frac 0.1, dropout 0.1, max_seq_len 512, d_model 256, n_layers 6, n_students 3000), its regime, target and source encoder, one c5 result line naming the run, 20 epoch lines (5 lp_epoch lines first for LP-FT) with finite values, frozen tensors checked unchanged, no traceback, and a full-precision test AUC within 5e-05 of its 4-decimal log line.
Gold of a regime: per target and source, the mean test AUC over seeds 42, 1, 2. F: the recorded Track B N=3000 runs of executions.tsv at those seeds; the six-seed gold of 12.3 is shown next to it and does not enter the reading rule.
Frozen reference: 12.10 R0 (frozen_linear, L2 1e-4), the mean frozen test AUC over seeds 42, 1, 2; against the six-seed gold it reproduces the 12.10 oracle rho of frozen_gold_cells.tsv on every target within 1e-12.
Intervals: cluster bootstrap over the 7 targets, 20,000 resamples, random.Random(0), equal-tail 95% (analysis/intervals.py; RESULTS.md 15.9), then the leave-one-target-out range (paperB_stats.summarize). Means and correlations at full float precision, rounded once for display (half up).
Reproduced: 12.3 hscore +0.5221, 11/21, 0.0012; logme +0.4507, 10/21, 0.0017; each target's fine-tuned rank correlation equals frozen_gold_cells.tsv; 14.2 KT cells rho_tuned, top1, regret, rho_frozen and gap for both estimators, with the interval code that recorded them (hscore rho_frozen +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274, gap +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313; logme rho_frozen +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718, gap +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313); 12.10 and 14.9 seed-mean reference rho +0.5510.
Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6, frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5, frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd.
Code: paperB_c5_adaptation_regimes_design.md eb8f232fc096b22c42421839869e5788, paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, paperB_c4_lr_sweep.py 9ad747fb86114845430d3eaa5eac25e7, paperB_d6_readout.py fc40995baa056d3a88c04c90acde3dcd, evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, warning_metrics.py fb52474862374e4eadc13f2890ac21cb, intervals.py 967f98569941d0c66223244dd6698543, reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314, c5_pilot_gate.py 00b737064aea2152c50c74121d40b2ff.

#### Outcome 1: shift, estimator-free

Spearman correlation between the 12.10 R0 reference and the gold of each regime, per target, then the mean over targets. Lower means a larger shift.

| regime | mean over targets | assist2017 | ednet | junyi | algebra2005 | bridge2006 | assist2009 | algebra2006 |
|---|---|---|---|---|---|---|---|---|
| P (probe) | +0.3265 | +0.8214 | +0.3929 | +0.3214 | -0.4286 | +0.8214 | -0.0357 | +0.3929 |
| B (last block) | +0.5561 | +0.5357 | +0.2143 | +0.8929 | +0.0714 | +0.8571 | +0.9286 | +0.3929 |
| LP-FT | +0.6327 | +0.5357 | +0.2500 | +0.8214 | +0.3214 | +0.7857 | +0.7857 | +0.9286 |
| F (seeds 42, 1, 2) | +0.5153 | +0.4286 | +0.3214 | +0.6786 | +0.0000 | +0.7500 | +0.7857 | +0.6429 |
| F, six seeds (12.3) | +0.5510 | +0.4286 | +0.4286 | +0.9286 | +0.0714 | +0.7500 | +0.6071 | +0.6429 |

#### Outcome 2: estimators against the gold of each regime

rho_tuned: mean of the 21 rankings' Spearman correlations with the gold (estimator seeds 42, 1, 2); rho_frozen per target from frozen_gold_cells.tsv as 14.2; gap: rho_frozen minus the target's mean rho_tuned, mean over targets; top-1 and regret over the 21 rankings.

| regime | estimator | rho_tuned | rho_frozen | gap | top-1 | regret |
|---|---|---|---|---|---|---|
| P (probe) | hscore | +0.4014 | +0.8027 | +0.4014 | 9/21 | 0.0026 |
| P (probe) | logme | +0.4575 | +0.7313 | +0.2738 | 9/21 | 0.0023 |
| B (last block) | hscore | +0.4881 | +0.8027 | +0.3146 | 8/21 | 0.0013 |
| B (last block) | logme | +0.4388 | +0.7313 | +0.2925 | 7/21 | 0.0018 |
| LP-FT | hscore | +0.5782 | +0.8027 | +0.2245 | 11/21 | 0.0014 |
| LP-FT | logme | +0.4864 | +0.7313 | +0.2449 | 10/21 | 0.0018 |
| F (seeds 42, 1, 2) | hscore | +0.4966 | +0.8027 | +0.3061 | 8/21 | 0.0013 |
| F (seeds 42, 1, 2) | logme | +0.4388 | +0.7313 | +0.2925 | 7/21 | 0.0017 |
| F, six seeds (12.3) | hscore | +0.5221 | +0.8027 | +0.2806 | 11/21 | 0.0012 |
| F, six seeds (12.3) | logme | +0.4507 | +0.7313 | +0.2806 | 10/21 | 0.0017 |

#### Outcome 3: paired differences over targets

Per target, the regime difference of the shift correlation and of each estimator's gap; value [equal-tail 95% cluster-bootstrap interval over the 7 targets]; leave-one-target-out range. Predicted direction: shift correlation lower (negative), gap larger (positive).

| comparison | quantity | predicted | value [95% CI]; range | resamples dropped |
|---|---|---|---|---|
| B minus P | shift | negative | +0.2296 [-0.0714, +0.5561]; +0.1071 to +0.3155 | 0 |
| B minus P | gap_hscore | positive | -0.0867 [-0.3639, +0.1888]; -0.1964 to +0.0159 | 0 |
| B minus P | gap_logme | positive | +0.0187 [-0.3095, +0.3367]; -0.0734 to +0.1488 | 0 |
| F minus B | shift | negative | -0.0408 [-0.1429, +0.0765]; -0.0893 to -0.0119 | 0 |
| F minus B | gap_hscore | positive | -0.0085 [-0.1190, +0.0799]; -0.0298 to +0.0397 | 0 |
| F minus B | gap_logme | positive | +0.0000 [-0.0969, +0.0782]; -0.0198 to +0.0417 | 0 |
| F minus LP-FT | shift | negative | -0.1173 [-0.2194, -0.0204]; -0.1488 to -0.0833 | 0 |
| F minus LP-FT | gap_hscore | positive | +0.0816 [-0.0102, +0.1718]; +0.0496 to +0.1190 | 0 |
| F minus LP-FT | gap_logme | positive | +0.0476 [-0.0527, +0.1429]; +0.0218 to +0.0873 | 0 |
| LP-FT minus P | shift | negative | +0.3061 [-0.0051, +0.6071]; +0.2202 to +0.4048 | 0 |
| LP-FT minus P | gap_hscore | positive | -0.1769 [-0.5017, +0.1582]; -0.3016 to -0.0853 | 0 |
| LP-FT minus P | gap_logme | positive | -0.0289 [-0.3997, +0.3282]; -0.1389 to +0.0873 | 0 |

#### Reading rule (design; B minus P and F minus B, F at seeds 42, 1, 2)

Supported: both differences in the predicted direction with intervals wholly on that side of zero. Partly supported: both point estimates in the predicted direction, at least one interval includes zero (inconclusive). Not supported: either point estimate in the opposite direction; a point estimate of exactly zero counts as not in the predicted direction, and so does one within 1e-12 of zero (floating-point residue of an exact zero); interval ends are compared the same way.

- shift: Not supported (B minus P +0.2296 [-0.0714, +0.5561]; +0.1071 to +0.3155; F minus B -0.0408 [-0.1429, +0.0765]; -0.0893 to -0.0119).
- gap_hscore: Not supported (B minus P -0.0867 [-0.3639, +0.1888]; -0.1964 to +0.0159; F minus B -0.0085 [-0.1190, +0.0799]; -0.0298 to +0.0397).
- gap_logme: Not supported (B minus P +0.0187 [-0.3095, +0.3367]; -0.0734 to +0.1488; F minus B +0.0000 [-0.0969, +0.0782]; -0.0198 to +0.0417).
- LP-FT: F minus LP-FT and LP-FT minus P are reported in Outcome 3 without a rule.

#### Outcome 4: descriptive

Mean test AUC over the 7 sources per target (the regime's gold), then over targets; targets whose best source differs from F's (seeds 42, 1, 2; tied tops compared as sets).

| regime | mean test AUC | assist2017 | ednet | junyi | algebra2005 | bridge2006 | assist2009 | algebra2006 | best differs from F |
|---|---|---|---|---|---|---|---|---|---|
| P (probe) | 0.7378 | 0.6502 | 0.6535 | 0.7098 | 0.7652 | 0.7601 | 0.8531 | 0.7729 | 4/7 (assist2017, ednet, algebra2005, bridge2006) |
| B (last block) | 0.7569 | 0.6767 | 0.6659 | 0.7312 | 0.7886 | 0.7755 | 0.8704 | 0.7902 | 0/7 |
| LP-FT | 0.7567 | 0.6802 | 0.6638 | 0.7232 | 0.7930 | 0.7761 | 0.8703 | 0.7905 | 1/7 (assist2009) |
| F (seeds 42, 1, 2) | 0.7591 | 0.6810 | 0.6665 | 0.7348 | 0.7923 | 0.7782 | 0.8696 | 0.7914 | 0/7 |
| F, six seeds (12.3) | 0.7590 | 0.6806 | 0.6660 | 0.7348 | 0.7919 | 0.7783 | 0.8698 | 0.7916 | 1/7 (assist2009) |

| target | P (probe) best | B (last block) best | LP-FT best | F (seeds 42, 1, 2) best | F, six seeds (12.3) best |
|---|---|---|---|---|---|
| assist2017 | assist2017 | ednet | ednet | ednet | ednet |
| ednet | algebra2005 | ednet | ednet | ednet | ednet |
| junyi | ednet | ednet | ednet | ednet | ednet |
| algebra2005 | algebra2006 | junyi | junyi | junyi | junyi |
| bridge2006 | bridge2006 | junyi | junyi | junyi | junyi |
| assist2009 | junyi | junyi | assist2009 | junyi | assist2009 |
| algebra2006 | junyi | junyi | junyi | junyi | junyi |

Vision subset: not covered here (after C6, a later section per the design).

Files: paperB_c5_regimes_runs.tsv e55d2043b94e98bc3f867908a12ee7c9, paperB_c5_regimes_targets.tsv 52fb5e5c7cbc1143381e7d0b97a2ac63, paperB_c5_regimes_summary.tsv d5f196f25d5dc17e7ef8e78bdd310545.

_Read: by the design's reading rule (B minus P and F minus B, F at seeds 42, 1, 2), none of the
three quantities is supported: shift, gap_hscore and gap_logme are each Not supported. The predicted
order does not appear: the probe gold is the furthest from the frozen reference (mean shift
correlation +0.3265, against +0.5561 for the last block, +0.5153 for F and +0.6327 for LP-FT), so B
minus P is +0.2296 [-0.0714, +0.5561], opposite to the prediction (its interval includes zero), and
F minus B is -0.0408 [-0.1429, +0.0765], in the predicted direction but inconclusive. For H-score
both differences are opposite to the prediction and inconclusive (B minus P -0.0867 [-0.3639,
+0.1888], F minus B -0.0085 [-0.1190, +0.0799]). For LogME, B minus P is +0.0187 [-0.3095, +0.3367]
(predicted direction, inconclusive) and F minus B is +0.0000: B and F have the same mean rho_tuned
(+0.4388) and gap (+0.2925), although their per-target values differ (checked here: the per-target
gaps of B and F differ on at least one target and sum to the same rational value over the 7
targets). The design defines Partly supported by both point estimates in the predicted direction and
Not supported by either in the opposite direction, and does not say how an exact zero counts; the
script's rule counts a zero, or a value within 1e-12 of zero, as not in the predicted direction, so
LogME is Not supported. Counting the zero the other way would make LogME Partly supported; in
neither case is any quantity Supported. The mean gap over targets is positive in every regime for
both estimators (point estimates, no interval; H-score +0.4014 probe, +0.3146 last block, +0.2245
LP-FT, +0.3061 F; LogME +0.2738, +0.2925, +0.2449, +0.2925; checked here on the summary file); per
target it is positive under the probe on 5 of 7 targets for H-score and 4 of 7 for LogME (checked
here on the targets file, a value within 1e-12 of zero counted as not positive), so on average the
gap is already present under the probe. LP-FT (reported without a rule, as the design fixes): F
minus LP-FT shift is -0.1173 [-0.2194, -0.0204], the only interval in Outcome 3 that excludes zero
(F's gold is further from the frozen reference than LP-FT's); LP-FT minus P shift is +0.3061
[-0.0051, +0.6071]. Descriptive (Outcome 4): mean test AUC is lowest for the probe (0.7378), then
LP-FT (0.7567), the last block (0.7569) and F (0.7591); the probe's best source differs from F's on
4/7 targets, the last block's on 0/7 and LP-FT's on 1/7. Limits: each interval rests on 7 targets; F
comes from the recorded 12.3 runs and the other regimes from the C5 runs, so differences involving F
mix two campaigns (as the design fixes); F uses seeds 42, 1, 2 of the recorded six-seed gold (12.3,
shown next to it, does not enter the rule); the probe trains the tensors the loader does not
transfer (skill table and heads), so it is not the logistic readout of the frozen reference (12.10
R0); the reproduction line prints the 14.2 intervals as 14.2 recorded them (upper end +0.4388),
which 15.9 later corrected; the reading is a direction rule over 7 targets, not a significance
claim._

### 14.17 E3. Pre-specified against exploratory analyses (Paper B task sections 14.8 to 14.16)

Task: Prof. Hazra and Dr. Dinesh (task list of 2026-11-30, Paper B): E3, a short table separating
pre-specified from exploratory analyses. RESULTS.md 14.6 holds that table for the Paper B sections
of the time (12.3 to 12.21, 12.32, 13, 13.1); this section extends it to the Paper B task sections
recorded since (14.8 to 14.16) and the corrections that re-read them (15.1, 15.6, 15.9). Design: the
E3 part of docs/paperB_stats_design.md (commit 5c09bde) fixed the classes and the quote rule;
docs/paperB_stats_amendment_e3_sections14.md (commit 508dd2a, 2026-12-20) extends the table to these
sections and discloses that the mapping script had already been run on RESULTS.md versions with
sections up to 14.15; it was also run, before that commit, on a local copy of RESULTS.md with 14.16
applied (disclosed here). After an independent review the script gained rows for 15.1 and for the
14.16 script choices, and its 14.16 Outcome 4 row was folded into the pre-specified row, as for the
descriptive outcomes of 14.12, 14.14 and 14.15. Evidence class: descriptive (labels read from the
text of each section; no number, rule or decision changes). Method: analysis/paperB_e3_labels.py
holds one row per section part whose class differs from its neighbors, with a quote from that
section; check() stops unless each quote occurs exactly once in RESULTS.md and lies inside its own
section, and unless every Paper B section from 14.8 onward (and 15.1, 15.6, 15.9) has a row; the E3
tables 14.6 and 14.17 are left out of both checks (blocks()), so a quote may also appear in an E3
table. This patcher runs the script on RESULTS.md and checks the md5 of its report and table before
inserting the report.

Files (md5): docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9,
docs/paperB_stats_amendment_e3_sections14.md d471fdb78b6856ef050003ba1c9b6d6f,
analysis/paperB_e3_labels.py 67fc83e198cd619a4f280190c2dc7492, tests/test_paperB_e3_labels.py
0e98f590818c32e0d8df4ecc656fe7c8, analysis/paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49; report
6da150554329bb60467d1795e27fd4ee, table paperB_e3_labels.tsv 438b9b31967ba9196379d362cd82c47a
(written to a temporary folder by this patcher).

Report as written by analysis/paperB_e3_labels.py, its title replaced by this heading:

Classes of the E3 part of docs/paperB_stats_design.md, as used in RESULTS.md 14.6 and extended to these sections by docs/paperB_stats_amendment_e3_sections14.md; each row's evidence occurs exactly once in RESULTS.md outside the E3 tables (14.6, 14.17) and lies inside its section. Input: RESULTS.md 5f4345980de3525dc3725239c45f1b63.

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.8 | own-reset fine-tunes, outcomes 1 to 3 and survival rules | pre-specified | yes | "5c09bde) fixed the treatment, the pilot gate, the three outcomes and both survival rules before any" |
| 14.8 | estimator-side reset scores (runs of 2026-10-08) | retrospective | no | "that predate the design; they were reused rather than rerun, had entered 12.13 as a feature, and had" |
| 14.8 | failure-rule and lead readings left open by the design | designed before the run (fixed in the script, no docs/ file) | no | "script before the run and are stated in the report: the failure rule uses an estimator's mean regret" |
| 14.8 | corrections to the section 14 test md5 and the 12.20 rounding | descriptive | no | "No count, rule or decision changes; 14.4 already prints the values by the rule, and text quoting the" |
| 14.9 | frozen reference and F1 on the estimators' rankings (outcomes 1 to 4) | descriptive | no | "then the analysis. Evidence class: descriptive (no new data, compute or tuned threshold), with the" |
| 14.9 | comparison rule verdict on the bound claim | retrospective (rule fixed in the docs/ design before any per-seed reference number) | no | "comparison rule fixed before any per-seed reference number existed. The 7 frozen_gold_kt jsonl files" |
| 14.10 | rule, early-leader, successive-halving, override and abstention rows (from 12.27) | descriptive | no | "including the point values of the rule and the early leader at epoch 3, were known from 12.27 when" |
| 14.10 | Hyperband rows, paired differences, agreement diagnostic and verdict | retrospective (verdict rule fixed in the docs/ design before these numbers) | no | "retrospective (no new runs), with the verdict rule fixed before the Hyperband and paired-difference" |
| 14.11 | runs with the amendment 1 pilot, outcomes 1 to 4 and reading rule | pre-specified | yes | "rule before any C4 code or run existed; docs/paperB_c4_lr_sweep_amendment1.md (commit a77d781, with" |
| 14.11 | amendment 2: value sources, tie rule, intervals, outcome 4 rule and bootstrap | pre-specified (amendment after the runs finished, before any C4 AUC was read except the pilot range) | yes | "docs/paperB_c4_lr_sweep_amendment2.md (commit 32d73f4, 2026-12-07, after the 294 runs finished)" |
| 14.12 | layer-mean features, outcomes 1 to 5 and reading rule | pre-specified | yes | "Evidence class: pre-specified. Features: knowledge tracing scores the 6 encoder layers of each" |
| 14.13 | D6 readouts and E2 MLP reference, outcomes 1 to 5 and reading rule | pre-specified | yes | "and the reading rule and was committed before the D6 code (commit 69f8e2e). The readout script, the" |
| 14.13 | amendment 1: reproduction tolerances | pre-specified (amendment after the first run stopped, before any outcome was computed; per-record test AUCs were in the existing job logs) | yes | "written after the first run stopped and before any outcome was computed; the readout job logs, which" |
| 14.14 | hypotheses H1 and H2, outcomes 1 to 5 and reading | pre-specified | yes | "class: pre-specified for outcomes 1 to 5 and the reading. Definitions in" |
| 14.14 | BatchNorm momentum amendment | pre-specified (amendment after the 12-run pilot, before the main runs) | yes | "fixed implementation details before any fine-tuning run. After the 12-run pilot and before the main" |
| 14.14 | post-hoc diagnostics (11-model zoo, seed spread, golds below the frozen reference, single-seed estimation part) | post hoc | no | "#### C6 post-hoc diagnostics (not pre-specified)" |
| 14.15 | five added estimators (amendments 1 and 2 before any score), outcomes 1 to 5 and reading | pre-specified | yes | "computed; it then ran once on the cluster (job 12715032). Evidence class: pre-specified for outcomes" |
| 14.15 | amendment 3: LEAD settings and analysis details | pre-specified (amendment after four estimators' scores existed, before any LEAD score or correlation with a gold) | yes | "and the analysis details; it was written after the SFDA, PED, TransRate and GBC scores existed" |
| 14.15 | LEAD diagnostics | descriptive | no | "1 to 5 and the reading; the LEAD diagnostics are descriptive. Definitions in" |
| 14.16 | knowledge-tracing regimes, outcomes 1 to 3 and reading rule | pre-specified | yes | "committed before any C5 code or run, fixed the hypothesis (the shift grows with depth: probe < last" |
| 14.16 | tolerance fix of the reading rule after the first analysis run | post hoc (correction; changes only the gap_logme verdict) | no | "post hoc: made after the first run's verdicts were seen" |
| 14.16 | the analysis script's reading of the design (directions, zero, LP-FT minus P) | designed before the run (fixed in the script after the training runs, pilot AUCs seen; no docs/ file) | no | "Fixed in the analysis script before the analysis was first run (after the C5 training runs ended;" |
| 15.1 | cross-check corrections of 12.3 to 14.10 (signs, ties, intervals) | post hoc (correction) | no | "Task: the Paper B items of the cross-check (sections 12.3 to 12.21, 13, 14). Evidence class: post" |
| 15.6 | multiple-comparison note on PB-12 (14.10) | post hoc | no | "Task: the PB-12 question of 15.5. Evidence class: post hoc, read from RESULTS.md 14.10," |
| 15.9 | equal-tail interval recompute (14.2, 14.5, 14.11 to 14.13) | post hoc (correction, descriptive) | no | "line 65) does the same. The lower end is unaffected. Evidence class: post hoc correction," |

_Read: 25 rows over 12 sections: pre-specified 11 (amendments 4, each with its timing in the class), designed before the run 2, descriptive 4, retrospective 3, post hoc 5._

Files: paperB_e3_labels.tsv 438b9b31967ba9196379d362cd82c47a.

_Read: of the 25 rows, 11 are pre-specified (4 of them amendments, each with its timing in the
class), 2 designed before the run, 4 descriptive, 3 retrospective and 5 post hoc. Rows that needed a
judgment, because a section mixes timings: the 14.8 reset scores are retrospective because the runs
predate the design and were reused; the 14.9 bound-claim verdict and the 14.10 Hyperband rows are
retrospective because the rule was fixed in docs/ before these numbers were computed, from runs that
already existed (14.9 calls itself descriptive; the verdict row is labelled retrospective since it
applies a rule to existing files); the four amendments (14.11 amendment 2, 14.13 amendment 1, the
14.14 BatchNorm amendment after the 12-run pilot, 14.15 amendment 3) stay pre-specified with their
timing in the class, since each was committed before the outcome it governs was computed, although
14.11 amendment 2 came after the pilot range was seen, 14.13 amendment 1 when the per-record test
AUCs were already in the job logs, and 14.15 amendment 3 after four estimators' scores existed; the
14.16 script choices are designed before the run (fixed after the training runs, with the pilot AUCs
seen, and before the analysis ran); the 14.15 LEAD diagnostics are descriptive; the 14.16 tolerance
fix and the 15.1 corrections are post hoc. Descriptive outcomes that a design lists next to
pre-specified ones stay inside the pre-specified row. The table checks quotes, not commit order:
each class rests on the commit order its section states._

### 14.18 C5. Adaptation regimes on the vision subset: last block and LP-FT

Task: Prof. Hazra (task list of 2026-11-30, Paper B): C5, the frozen-to-fine-tuned gap as adaptation
deepens; this section is the vision subset (the knowledge-tracing part is 14.16). Design:
docs/paperB_c5_adaptation_regimes_design.md (commit 318cda0, 2026-12-14, before any C5 code or run)
fixed the vision subset (the 12-model heterogeneous zoo of 14.14 on CIFAR-100 and EuroSAT; P the C6
frozen logistic reference, F the C6 gold, B the last ViT block or ConvNeXt stage plus a new head,
LP-FT a head started from the C6 logistic readout followed by full fine-tuning; B and LP-FT at the
rate C6 chose for F; seeds 42, 1, 2) and its reading (whether the predicted order holds on k of 2
targets, descriptive). docs/paperB_c5_vision_amendment1.md (commit edda36d, 2026-12-20) fixed the
implementation choices after 14.14 and 14.16 were recorded and before any B or LP-FT run (the C6
golds, rates and frozen side were known; the B and LP-FT golds were new) and split the reading into
per-pair counts on the mean gold and k of 3 single-seed golds; the F reproduction gate was checked
on the Mac from the recorded C6 tables before that commit (no B or LP-FT data existed); the code and
tests followed in commit 2a16d29. Evidence class: the regimes and the reading are pre-specified;
with 2 targets and no interval the result is descriptive. Readouts: the LP-FT head is the C6
reference refit (StandardScaler and LogisticRegression at the recorded C) folded into the linear
layer, accepted only if it reproduces the recorded reference accuracies exactly. The refit is node
and thread dependent: a 4-CPU job on c0614 (12749834) missed deit_base_patch16_224.fb_in1k on
CIFAR-100 by one validation image, and an 8-CPU job on c0689 (12749917) missed
vit_base_patch16_224.mae on EuroSAT by one test image; the readouts used come from d0147 for
CIFAR-100 (job 12750083, the node that scored C6's CIFAR-100 frozen side; log md5
76bb03d4cebc7dfad855d78c95958964) and d0038 for EuroSAT (job 12750547, a cascadelake node like
d0031, which scored C6's EuroSAT side; log md5 ac7771119ae90cd222fe5a79299cc9c9), 24 of 24 equal to
the frozen table; merged log md5 04061e6b933b4db0fcf0570b0685e1f2. The features were read from
/projects/algl/dai.hany/c6_features/hetero (the amendment writes c6_features/<target>). Pilot: seed
42, both regimes, vit_base_patch16_224.augreg_in21k_ft_in1k and convnext_base.fb_in1k on CIFAR-100
(jobs 12750462 and 12750463); its slowest run, 429 s, projected about 17 GPU-hours for 144 runs,
under the amendment's 40, so the seeds stayed 42, 1, 2 and the 4 pilot runs count as main runs. The
other 140 runs came from slurm/generators/gen_c5_vision.sh (48 jobs, all COMPLETED 0:0). Analysis:
analysis/paperB_c5_vision.py (job 12755223), which stops unless the F rows reproduce 14.14.
Definitions: golds per golds(), line 83 (P the frozen reference accuracy, F the C6 gold of
analysis/paperB_c6_vision.py gold_cell(), line 150, B and LP-FT the mean test accuracy over seeds
42, 1, 2); shift = Spearman correlation between the frozen reference and a regime's gold (rho_ref),
gap = rho_frozen minus rho_tuned per estimator and regret in accuracy points, per
paperB_c6_vision.outcomes(), line 173; a difference within 1e-12 of zero counts as equal
(direction(), line 111); the direction rows per directions(), line 115; the B trainable set per
scripts/c5_vision.py set_trainable(), line 148.

Files (md5): docs/paperB_c5_adaptation_regimes_design.md eb8f232fc096b22c42421839869e5788,
docs/paperB_c5_vision_amendment1.md ff689d52efd9864e0a9dca4d2d96abcd, scripts/c5_vision.py
ac64e41ecab1e4ee8db98ed67ffdf608, slurm/generators/gen_c5_vision.sh
8f6b66e4e125ff964185b0c9baa0b694, analysis/paperB_c5_vision.py ee6c71a2d4e48d1d9ce9b75c58d01a3a,
analysis/paperB_c6_vision.py 78e40705383c134c0124ff3aef0dcf02, tests/test_c5_vision.py
2f7b32c30105a1f41b88ab97efbee97e, tests/test_paperB_c5_vision.py be20bf14de26111f830939c3f46c0d72,
tests/test_c5_vision_generator.py c3b09af7c0233f4345b519e0a3f42a06,
benchmark_final/paperB_c5_vision_report.md b20308549791fe233798794ebb5e2eeb,
benchmark_final/paperB_c5_vision.tsv fce72b34a21d94d983a19a297bf84d47,
/projects/algl/dai.hany/c5v_readouts/readout_log.jsonl 04061e6b933b4db0fcf0570b0685e1f2,
c5v_analysis_12755223.log 10b868598b95f886bd9a928a44d04bf2.

Report as written by analysis/paperB_c5_vision.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_c5_adaptation_regimes_design.md (pre-specified) and its amendment docs/paperB_c5_vision_amendment1.md (fixed after RESULTS.md 14.14 and 14.16, before any vision run). Golds: P the C6 frozen logistic reference test accuracy; F the C6 gold (rate by mean validation accuracy, mean test accuracy over seeds 42, 1, 2); B and LP-FT the mean test accuracy over seeds 42, 1, 2 at F's rate. Outcomes from analysis/paperB_c6_vision.py outcomes(); Spearman with average ranks; a rank-1 tie in any selector stops the script. Two targets: descriptive.

#### Settings and inputs

- Targets cifar100, eurosat; 12 heterogeneous models; regimes P (frozen reference), B (last block), LP-FT, F (C6 gold); seeds 42, 1, 2.
- C6 records: 828 (checked by paperB_c6_vision.load_runs); C5 vision records: 144, accuracy recomputed from the saved predictions and equal in all, rate equal to the C6 gold's in all, LP-FT readout md5 equal to the log in all.
- F rows reproduce RESULTS.md 14.14: cifar100 rho_ref 0.8741, eurosat rho_ref 0.7123, cifar100 hscore_gap +0.0350, eurosat hscore_gap +0.4110, cifar100 logme_gap -0.0140, eurosat logme_gap +0.3516.
- Command: analysis/paperB_c5_vision.py --c6-runs /projects/algl/dai.hany/c6_runs --frozen benchmark_final --runs /projects/algl/dai.hany/c5v_runs --readouts /projects/algl/dai.hany/c5v_readouts --out benchmark_final/paperB_c5_vision
- Input md5s:
  - analysis/paperB_c6_vision.py: 78e40705383c134c0124ff3aef0dcf02
  - docs/paperB_c5_adaptation_regimes_design.md: eb8f232fc096b22c42421839869e5788
  - docs/paperB_c5_vision_amendment1.md: ff689d52efd9864e0a9dca4d2d96abcd
  - readout_log.jsonl: 04061e6b933b4db0fcf0570b0685e1f2
  - scripts/c5_vision.py: ac64e41ecab1e4ee8db98ed67ffdf608

#### Outcome 1 and 2. Shift and estimator gaps per regime (mean gold)

| target | regime | rho_ref | gap hscore | gap logme | reference regret | hscore regret | logme regret |
|---|---|---|---|---|---|---|---|
| cifar100 | P (frozen reference) | 1.0000 | +0.0000 | +0.0000 | 0.00 | 3.35 | 3.35 |
| cifar100 | B (last block) | 0.9580 | -0.0839 | -0.0629 | 0.00 | 0.62 | 0.62 |
| cifar100 | LP-FT | 0.9650 | +0.0629 | +0.0420 | 0.00 | 1.44 | 1.44 |
| cifar100 | F (C6 gold) | 0.8741 | +0.0350 | -0.0140 | 0.16 | 0.04 | 0.04 |
| eurosat | P (frozen reference) | 1.0000 | +0.0000 | +0.0000 | 0.00 | 0.33 | 0.33 |
| eurosat | B (last block) | 0.8322 | +0.2238 | +0.2098 | 0.40 | 0.00 | 0.00 |
| eurosat | LP-FT | 0.6084 | +0.4126 | +0.2937 | 0.12 | 0.12 | 0.12 |
| eurosat | F (C6 gold) | 0.7123 | +0.4110 | +0.3516 | 0.12 | 0.10 | 0.10 |

#### Directions (descriptive; the C5 design's vision rule)

Predicted: the shift correlation is lower and each gap higher for the deeper regime. A difference within 1e-12 of zero counts as equal. B minus P and F minus B carry the prediction; F minus LP-FT and LP-FT minus P are reported without one. Seeds: the same difference on the single-seed golds (P is the same in every seed).

| pair | quantity | target | difference, mean gold | predicted direction | seeds in the predicted direction (k of 3) | single-seed differences |
|---|---|---|---|---|---|---|
| B minus P | shift | cifar100 | -0.0420 | yes | 3 | -0.0280, -0.0280, -0.0420 |
| B minus P | shift | eurosat | -0.1678 | yes | 3 | -0.2098, -0.1329, -0.1678 |
| B minus P | gap hscore | cifar100 | -0.0839 | opposite | 0 | -0.0559, -0.0559, -0.0839 |
| B minus P | gap hscore | eurosat | +0.2238 | yes | 3 | +0.2308, +0.1119, +0.2238 |
| B minus P | gap logme | cifar100 | -0.0629 | opposite | 0 | -0.0350, -0.0350, -0.0629 |
| B minus P | gap logme | eurosat | +0.2098 | yes | 3 | +0.2168, +0.1259, +0.2098 |
| F minus B | shift | cifar100 | -0.0839 | yes | 3 | -0.1189, -0.0699, -0.0699 |
| F minus B | shift | eurosat | -0.1199 | yes | 3 | -0.1927, -0.1001, -0.2937 |
| F minus B | gap hscore | cifar100 | +0.1189 | yes | 3 | +0.1049, +0.0839, +0.1259 |
| F minus B | gap hscore | eurosat | +0.1873 | yes | 3 | +0.2322, +0.2159, +0.3497 |
| F minus B | gap logme | cifar100 | +0.0490 | yes | 3 | +0.0140, +0.0070, +0.0559 |
| F minus B | gap logme | eurosat | +0.1418 | yes | 3 | +0.2781, +0.1915, +0.2867 |
| F minus LP-FT | shift | cifar100 | -0.0909 | no prediction |  | -0.1049, -0.0629, -0.0769 |
| F minus LP-FT | shift | eurosat | +0.1039 | no prediction |  | -0.1157, +0.0443, +0.1729 |
| F minus LP-FT | gap hscore | cifar100 | -0.0280 | no prediction |  | -0.0490, -0.0350, -0.0210 |
| F minus LP-FT | gap hscore | eurosat | -0.0015 | no prediction |  | +0.0854, +0.0816, +0.0577 |
| F minus LP-FT | gap logme | cifar100 | -0.0559 | no prediction |  | -0.1049, -0.0699, -0.0490 |
| F minus LP-FT | gap logme | eurosat | +0.0579 | no prediction |  | +0.2012, +0.1833, +0.0790 |
| LP-FT minus P | shift | cifar100 | -0.0350 | no prediction |  | -0.0420, -0.0350, -0.0350 |
| LP-FT minus P | shift | eurosat | -0.3916 | no prediction |  | -0.2867, -0.2772, -0.6344 |
| LP-FT minus P | gap hscore | cifar100 | +0.0629 | no prediction |  | +0.0979, +0.0629, +0.0629 |
| LP-FT minus P | gap hscore | eurosat | +0.4126 | no prediction |  | +0.3776, +0.2461, +0.5157 |
| LP-FT minus P | gap logme | cifar100 | +0.0420 | no prediction |  | +0.0839, +0.0420, +0.0420 |
| LP-FT minus P | gap logme | eurosat | +0.2937 | no prediction |  | +0.2937, +0.1340, +0.4175 |

Counts over the 2 targets (mean gold):

- B minus P, shift: predicted direction on 2 of 2 targets.
- B minus P, gap hscore: predicted direction on 1 of 2 targets.
- B minus P, gap logme: predicted direction on 1 of 2 targets.
- F minus B, shift: predicted direction on 2 of 2 targets.
- F minus B, gap hscore: predicted direction on 2 of 2 targets.
- F minus B, gap logme: predicted direction on 2 of 2 targets.

#### Accuracy by regime and best candidate

| target | regime | mean test accuracy over models | best candidate | same as F's |
|---|---|---|---|---|
| cifar100 | P (frozen reference) | 76.81 | vit_base_patch14_dinov2.lvd142m | no |
| cifar100 | B (last block) | 76.83 | vit_base_patch14_dinov2.lvd142m | no |
| cifar100 | LP-FT | 84.07 | vit_base_patch14_dinov2.lvd142m | no |
| cifar100 | F (C6 gold) | 81.59 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes |
| eurosat | P (frozen reference) | 96.15 | vit_base_patch16_224.dino | no |
| eurosat | B (last block) | 96.79 | convnext_base.clip_laion2b | no |
| eurosat | LP-FT | 97.86 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes |
| eurosat | F (C6 gold) | 98.30 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes |

#### Run checks

- C5 vision runs: 144; with a non-finite loss: 0; LP-FT start accuracy within 0.10 points of the frozen reference validation accuracy (largest of 72); last-block runs with frozen tensors checked unchanged: 72.

Table: paperB_c5_vision.tsv md5 fce72b34a21d94d983a19a297bf84d47.

_Read: descriptive (2 targets, no interval). The design's predicted order (P, B, F) holds on 2 of 2
targets for the shift and on 1 of 2 for each gap. Per pair (amendment 1), for the shift, B minus P
and F minus B are in the predicted direction (a lower correlation with the frozen reference for the
deeper regime) on 2 of 2 targets on the mean gold and on 3 of 3 single-seed golds per target (B
minus P -0.0420 on cifar100 and -0.1678 on eurosat; F minus B -0.0839 and -0.1199); since P's
correlation is 1 by construction, B minus P could only fail if B's ranking equalled the reference's.
Gaps: F minus B is in the predicted direction (a larger gap for the deeper regime) for both
estimators on 2 of 2 targets, 3 of 3 seeds each (H-score +0.1189 and +0.1873, LogME +0.0490 and
+0.1418; the smallest single-seed difference, +0.0070 for LogME on cifar100, equals the change one
adjacent rank swap makes among 12 models). B minus P is in the predicted direction on eurosat
(H-score +0.2238, LogME +0.2098, 3 of 3 seeds) and opposite on cifar100 (H-score -0.0839, LogME
-0.0629, 0 of 3 seeds), so 1 of 2 targets per estimator; P's gap is 0 by construction, so B minus P
is B's own gap, and on cifar100 both estimators correlate more with B's gold than with the frozen
reference. Knowledge tracing (14.16) supported none of the three quantities under a different rule
(intervals over targets there, a 2-target direction count here); the two are not pooled. LP-FT (no
reading rule; the design's hypothesis placed it between P and F, which holds for the shift on
cifar100, 0.9650, and not on eurosat): on eurosat its mean gold has the lowest correlation with the
frozen reference of the four regimes (0.6084, against 0.8322 for B and 0.7123 for F; lowest in 2 of
3 single-seed golds) and gaps of +0.4126 (H-score) and +0.2937 (LogME). F minus LP-FT changes sign
across single seeds for the eurosat shift (-0.1157, +0.0443, +0.1729), and for the eurosat H-score
gap the mean-gold difference (-0.0015) has the opposite sign to all 3 single-seed differences (the
mean gold is ranked after averaging over seeds). Accuracy (descriptive): the mean test accuracy over
the 12 models is 76.81 (P), 76.83 (B), 84.07 (LP-FT) and 81.59 (F) on cifar100, and 96.15, 96.79,
97.86 and 98.30 on eurosat; B uses F's rate and a new head, and no other rate was run. H-score and
LogME have equal regrets in every row of Outcome 1 and 2; their largest regret is against P on both
targets (3.35 and 0.33 points; checked here on the table). Run checks: 144 runs, 0 with a non-finite
loss, every LP-FT start within 0.10 points of the frozen reference validation accuracy, 72
last-block runs with their frozen tensors unchanged. Limits: 2 targets; P is degenerate by
construction; F comes from the C6 runs and B and LP-FT from these runs (two campaigns, as the design
fixes); one rate per model, F's, so the B and LP-FT comparisons hold for that rate only;
convnextv2_base.fcmae stays in although unstable under F on cifar100 (14.14); the readout refit
reproduces C6 only on some nodes and thread settings._

### 14.19 E1. NLEEP and PARC sanity check, Part B: published values on the C6 standard zoo

Task: Prof. Hazra (task list of 2026-11-30, Paper B): E1, a sanity check that our NLEEP and PARC
rank models as the published ones do. Design: docs/paperB_e1_nleep_parc_check_design.md (commit
318cda0, 2026-12-14, before any E1 code or run) has Part A (the reference code, which needs a
download) and Part B (published values on our features). docs/paperB_e1_amendment1_partB.md (commit
ef9a2c8, 2026-12-20) fixed Part B before any NLEEP or PARC score on vision features existed: seven
variants per (target, model) on the C6 standard-zoo training features of cifar100 and pets (the two
C6 targets with published values), three outcomes and a reading rule.
docs/paperB_e1_amendment2_parc_source.md (commit ab9c8fd) took the repository PARC from the PED
clone after a smoke test on random data (no project data) found that SFDA/metrics.py PARC_Score
raises NameError. Code and tests: commit 2287c0e, before the run. Evidence class: pre-specified;
with 2 targets, one mixture seed (42) and no interval, the result is descriptive. Part A is not run,
so, as the design fixes, this section does not establish that our code computes the published
estimators. Published values: configs/e1/e1_published_tauw.tsv (Shao et al. 2022, SFDA, arXiv
2207.03036 v2, Table 1; Hu et al. 2024, LEAD, arXiv 2507.14559 v1, Table 1; checked against the PDF
pages); their golds are their own fine-tuning results. Runs: 26 CPU jobs (12755990 to 12756015, all
COMPLETED 0:0), then the analysis job 12758929. Scores: 140 of 154 finished. All 14 others are
nleep_repo (SFDA/metrics.py NLEEP unchanged: sklearn GaussianMixture with full covariance and the
default reg_covar, on the PCA components that keep 80% of the variance), which raised sklearn's
ValueError that some components have ill-defined empirical covariance, on 10 of 11 cifar100 models
(all but googlenet) and 4 of 11 pets models (resnet101, densenet121, densenet169, densenet201). As
amendment 1 fixes, nleep_repo is then not scorable and left out of both targets, so Outcome 3 has no
NLEEP row and the NLEEP part of the reading rule cannot be applied. Context from the score files
(columns n_train and info, descriptive): the training sets hold 10,000 (cifar100) and 2,944 (pets)
images and K is 500 and 37 components, on average 20 and about 80 images per component; the 80% PCA
keeps 97 to 230 dimensions on cifar100 and 58 to 170 on pets (dimensions from the nleep_ours_pub
rows, which use the same sklearn PCA count as nleep_repo). Failure does not follow the dimension
alone (on pets resnet101 failed at 61 dimensions and mnasnet1_0 finished at 149); these sizes are
context, not tested as a cause. Our mixture is diagonal (amendment 1), and nleep_ours_pub finished
on all 22 (target, model) pairs. Definitions: weighted tau is paperB_c7_estimators.tau_w
(scipy.stats.weightedtau, defaults); a variant is within 0.1 of a paper if both target differences
are at most 0.1 in absolute value (analysis/paperB_e1_partb.py verdicts(), line 91); the PARC pair
reading per pair_reading(), line 111; a variant with an unscorable model is dropped per
load_scores(), line 40. Outcome 2 uses all 11 models, Outcome 1 the 9 in the LogME Table 5 golds.

Files (md5): docs/paperB_e1_nleep_parc_check_design.md ecfa8b8a21127b9c2bb1f6fcb828e081,
docs/paperB_e1_amendment1_partB.md 45f7a3bcffd33efc822863d0d3a2d82c,
docs/paperB_e1_amendment2_parc_source.md 8839179576cf3b1cc552d1ad614ed102, scripts/e1_score.py
1db52561687780762dbf133c0fd6a3ec, analysis/paperB_e1_partb.py 788c03100557dc9ec884af8eda51eccf,
configs/e1/e1_published_tauw.tsv fd92e491e0f143fdfa7877dd000ae83f, configs/c6/logme2021_table5.tsv
9ed0efc5cc9c381bb906638eb4d26618, tests/test_e1_score.py a8370ea9073af59b409f0cc9912d82e0,
tests/test_paperB_e1_partb.py 16ff14d9d8ff5669d58f5b6029cd385d,
benchmark_final/paperB_e1_partb_report.md 708a9e644c47d7c57c6d5c7d430abcf2,
benchmark_final/paperB_e1_partb_report.tsv 853d78a0dc72772e29caabca00316e58, e1pban_12758929.log
94e6263ce2db4129c597373cdd2de667; the 26 score files in benchmark_final/e1_partb, with their md5s in
the report's Inputs.

Report as written by analysis/paperB_e1_partb.py, its title replaced by this heading and its
headings lowered two levels:

Pre-specified: docs/paperB_e1_nleep_parc_check_design.md, amendments 1 (Part B) and 2 (repo PARC from the PED clone), committed before any vision NLEEP or PARC score. Weighted tau is scipy.stats.weightedtau with defaults (paperB_c7_estimators.tau_w). Part B alone does not establish that our code computes the published estimator; that needs Part A, which is not run.

#### Inputs

- e1_cifar100_fast.tsv md5 fe9a61c9c235a09c5f451534bf6eb831
- e1_cifar100_nleep_ours_pub_densenet121.tsv md5 b9609db50e50903c3c477950e60eb61a
- e1_cifar100_nleep_ours_pub_densenet169.tsv md5 e440699e4bd5084f007d7c3a6c984a51
- e1_cifar100_nleep_ours_pub_densenet201.tsv md5 ffcb8a54f3d909ffd48bfbcb1f3d8b8c
- e1_cifar100_nleep_ours_pub_googlenet.tsv md5 c1b8b1f9db68ee84f6d69253722f7ca9
- e1_cifar100_nleep_ours_pub_inception_v3.tsv md5 02a9ac73b9f421464e546d6247d5da2c
- e1_cifar100_nleep_ours_pub_mnasnet1_0.tsv md5 24a49a6579a6b830451e6a6ac835eb76
- e1_cifar100_nleep_ours_pub_mobilenet_v2.tsv md5 c9279fb0c1676b238a20445c8f62d456
- e1_cifar100_nleep_ours_pub_resnet101.tsv md5 db53d54d78314cdc7b08743cf170f031
- e1_cifar100_nleep_ours_pub_resnet152.tsv md5 e0981647be1ebe355b7c04dbb587ce10
- e1_cifar100_nleep_ours_pub_resnet34.tsv md5 61911397d68231d8a8b198623da4314e
- e1_cifar100_nleep_ours_pub_resnet50.tsv md5 07a694bde353444470b309181347c893
- e1_cifar100_nleep_repo_densenet121.tsv md5 32bbb2539ecd59c383e44c0dfa406b2d
- e1_cifar100_nleep_repo_densenet169.tsv md5 c3a2650fb7487125dd6c7376a9c0188d
- e1_cifar100_nleep_repo_densenet201.tsv md5 0fd73ee918e3c0c6d1edc6de8cca0031
- e1_cifar100_nleep_repo_googlenet.tsv md5 7504d763aabc5f10e74e2e8233233352
- e1_cifar100_nleep_repo_inception_v3.tsv md5 e2d0c0e253d3361cc0665512baa748a7
- e1_cifar100_nleep_repo_mnasnet1_0.tsv md5 46ed76479876d67b21e2def9ce6f06eb
- e1_cifar100_nleep_repo_mobilenet_v2.tsv md5 6550689c48dfd057d7fe6070d625da1c
- e1_cifar100_nleep_repo_resnet101.tsv md5 1fa8b4c9ca04b3bfb86c0a91bd704527
- e1_cifar100_nleep_repo_resnet152.tsv md5 39c203a509808331641eb9ac4db035ef
- e1_cifar100_nleep_repo_resnet34.tsv md5 44b24b0fbcde9b8d04463d86781fc253
- e1_cifar100_nleep_repo_resnet50.tsv md5 756e328ef4e848af62f5268e23c14f34
- e1_pets_fast.tsv md5 b7d7bbf013963ef1006583d2895cd3ff
- e1_pets_nleep_ours_pub.tsv md5 b2fd60346fd0ddebac05c6323a22b1a3
- e1_pets_nleep_repo.tsv md5 e0c2947756d2f04d5c42a6afd7ea0b29
- C6 gold md5 b5bdd82cc27c71dd81628bf9d213e63d

#### Not scorable

- cifar100 nleep_repo: resnet34 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), resnet50 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), resnet101 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), resnet152 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), densenet121 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), densenet169 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), densenet201 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), mnasnet1_0 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), mobilenet_v2 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), inception_v3 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of) (left out of cifar100)
- pets nleep_repo: resnet101 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), densenet121 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), densenet169 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of), densenet201 (error: ValueError: Fitting the mixture model failed because some components have ill-defined empirical covariance (for instance caused by singleton or collapsed samples). Try to decrease the number of) (left out of pets)

#### Outcome 1: weighted tau vs the LogME Table 5 golds

| target | variant | n | tau_w | Hu et al. 2024 (LEAD, arXiv 2507.14559 v1) | Shao et al. 2022 (SFDA, arXiv 2207.03036 v2) |
|---|---|---|---|---|---|
| cifar100 | nleep_ours_k16 | 9 | +0.6019 | 0.686 (diff -0.0841) | 0.823 (diff -0.2211) |
| cifar100 | nleep_ours_k4 | 9 | +0.6691 | 0.686 (diff -0.0169) | 0.823 (diff -0.1539) |
| cifar100 | nleep_ours_k8 | 9 | +0.5848 | 0.686 (diff -0.1012) | 0.823 (diff -0.2382) |
| cifar100 | nleep_ours_pub | 9 | +0.5891 | 0.686 (diff -0.0969) | 0.823 (diff -0.2339) |
| cifar100 | parc_ours | 9 | +0.6043 | -0.092 (diff +0.6963) |  |
| cifar100 | parc_repo | 9 | +0.5582 | -0.092 (diff +0.6502) |  |
| pets | nleep_ours_k16 | 9 | +0.3058 | 0.686 (diff -0.3802) | 0.599 (diff -0.2932) |
| pets | nleep_ours_k4 | 9 | -0.1762 | 0.686 (diff -0.8622) | 0.599 (diff -0.7752) |
| pets | nleep_ours_k8 | 9 | -0.2845 | 0.686 (diff -0.9705) | 0.599 (diff -0.8835) |
| pets | nleep_ours_pub | 9 | +0.4960 | 0.686 (diff -0.1900) | 0.599 (diff -0.1030) |
| pets | parc_ours | 9 | +0.1086 | 0.114 (diff -0.0054) |  |
| pets | parc_repo | 9 | +0.0084 | 0.114 (diff -0.1056) |  |

#### Outcome 2: weighted tau vs the C6 gold (mean of seeds 42, 1, 2), descriptive

| target | variant | n | tau_w |
|---|---|---|---|
| cifar100 | nleep_ours_k16 | 11 | +0.7086 |
| cifar100 | nleep_ours_k4 | 11 | +0.6531 |
| cifar100 | nleep_ours_k8 | 11 | +0.7288 |
| cifar100 | nleep_ours_pub | 11 | +0.5739 |
| cifar100 | parc_ours | 11 | +0.6216 |
| cifar100 | parc_repo | 11 | +0.6797 |
| pets | nleep_ours_k16 | 11 | -0.1501 |
| pets | nleep_ours_k4 | 11 | +0.4348 |
| pets | nleep_ours_k8 | 11 | -0.0362 |
| pets | nleep_ours_pub | 11 | -0.0424 |
| pets | parc_ours | 11 | +0.2608 |
| pets | parc_repo | 11 | +0.1210 |

#### Outcome 3: ours vs the repository code on identical inputs, descriptive

- cifar100 largest abs(parc_ours - parc_repo / 100): 0.0116
- cifar100 Spearman parc_ours vs parc_repo: +0.8273
- pets largest abs(parc_ours - parc_repo / 100): 0.0163
- pets Spearman parc_ours vs parc_repo: +0.3455

#### Reading (within 0.1 on both targets)

- nleep_ours_k16 vs Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not within 0.1 (diff cifar100 -0.0841, pets -0.3802)
- nleep_ours_k16 vs Shao et al. 2022 (SFDA, arXiv 2207.03036 v2): not within 0.1 (diff cifar100 -0.2211, pets -0.2932)
- nleep_ours_k4 vs Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not within 0.1 (diff cifar100 -0.0169, pets -0.8622)
- nleep_ours_k4 vs Shao et al. 2022 (SFDA, arXiv 2207.03036 v2): not within 0.1 (diff cifar100 -0.1539, pets -0.7752)
- nleep_ours_k8 vs Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not within 0.1 (diff cifar100 -0.1012, pets -0.9705)
- nleep_ours_k8 vs Shao et al. 2022 (SFDA, arXiv 2207.03036 v2): not within 0.1 (diff cifar100 -0.2382, pets -0.8835)
- nleep_ours_pub vs Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not within 0.1 (diff cifar100 -0.0969, pets -0.1900)
- nleep_ours_pub vs Shao et al. 2022 (SFDA, arXiv 2207.03036 v2): not within 0.1 (diff cifar100 -0.2339, pets -0.1030)
- nleep_repo vs Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not scorable on a target
- nleep_repo vs Shao et al. 2022 (SFDA, arXiv 2207.03036 v2): not scorable on a target
- parc_ours vs Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not within 0.1 (diff cifar100 +0.6963, pets -0.0054)
- parc_repo vs Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not within 0.1 (diff cifar100 +0.6502, pets -0.1056)

- nleep_ours_pub or nleep_repo not scorable on a target; no reading against Hu et al. 2024 (LEAD, arXiv 2507.14559 v1)
- nleep_ours_pub or nleep_repo not scorable on a target; no reading against Shao et al. 2022 (SFDA, arXiv 2207.03036 v2)
- neither parc_ours nor parc_repo within 0.1 of Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): the difference lies in inputs or golds; Part B cannot judge our implementation

_Read: pre-specified, descriptive (2 targets, mixture seed 42, no interval), Part B only. No variant
is within 0.1 of either paper on both targets. Against Hu et al. 2024 (LEAD), the smallest
differences are nleep_ours_k4 on cifar100 (-0.0169) and parc_ours on pets (-0.0054), each with a
large difference on the other target (-0.8622 and +0.6963); nleep_ours_pub (the published K and PCA)
is within 0.1 on cifar100 only (-0.0969; pets -0.1900). Against Shao et al. 2022 (SFDA), no variant
is within 0.1 on either target (smallest differences -0.1539 on cifar100, nleep_ours_k4, and -0.1030
on pets, nleep_ours_pub). PARC: neither parc_ours nor parc_repo is within 0.1 of LEAD, so by the
reading rule the difference lies in inputs or golds and Part B cannot judge our PARC; on cifar100
both rank far above LEAD's -0.092 (+0.6043 and +0.5582). NLEEP: nleep_repo is not scorable on either
target, so Part B gives no verdict on our NLEEP implementation. On pets our NLEEP ranking moves with
the settings: against the LogME Table 5 golds, at 32 PCA dimensions its weighted tau is -0.2845 (K =
8 components), -0.1762 (K = 4) and +0.3058 (K = 16), and at the published K and PCA (see above) it
is +0.4960; on cifar100 the four lie between +0.5848 and +0.6691. Outcome 2 (the C6 gold, 11
models): the six scorable variants lie between +0.5739 and +0.7288 on cifar100 and between -0.1501
and +0.4348 on pets. Outcome 3: on identical inputs, parc_ours and parc_repo (which differ by design
in probe size and standardization) have Spearman +0.8273 on cifar100 and +0.3455 on pets, with
largest absolute differences (repo divided by 100) of 0.0116 and 0.0163. Limits: different golds and
fine-tuning from both papers, and one more model in LEAD's zoo; one mixture seed; our NLEEP is the
mean log probability of the true label and the repository's the mean probability (amendment 2), and
our mixture is diagonal, so nleep_ours_pub is not the repository's computation at our settings; the
two papers' NLEEP values on cifar100 differ by more than the 0.1 bar; Part A not run._

### 14.20 D1 and D2. Practical significance and intervals on the C4 tuned gold, C5 (KT) and C6

Task: Prof. Hazra (task list of 2026-11-30, Paper B): D1 (practical significance of each failure)
and D2 (intervals for the headline numbers), applied here to the results recorded after 14.1 and
14.2: the C4 tuned gold (14.11), the C6 vision benchmark (14.14) and C5 on knowledge tracing
(14.16). Design: docs/paperB_stats_design.md (the D1 to D5 design of 14.1 to 14.5) and
docs/paperB_stats_amendment_b5.md (commit a2bd430, 2026-12-20), written after those three sections
were recorded and committed before analysis/paperB_stats_new.py (commit a4527d3). D3 to D5 are not
rerun (the amendment gives the reasons); C5 vision (14.18) and C7 are outside its scope. The first
run (job 12758940) stopped at an input check before any number was computed: the C4 column
tuned_rate is a 0/1 flag, not a rate as the amendment describes it.
docs/paperB_stats_amendment_b5_note1.md and the corrected script (commit 4f6ab8b) select the rows
flagged 1 and change no definition; the corrected script was run on the Mac on md5-verified copies
of the inputs before that commit, and the cluster job 12759397 wrote byte-identical outputs.
Evidence class: a pre-specified procedure on results already recorded, so descriptive. Every
recorded regret is reproduced from the inputs before any summary (C6 within 1e-9 accuracy points, C4
and C5 within 1e-12 AUC; the script stops otherwise). Definitions (analysis/paperB_stats_new.py):
regret is against the mean gold over seeds 42, 1, 2 (kt_d1(), line 130; c6_d1(), line 88), so it is
never negative; a failure is a ranking whose pick has regret above 0 (d1_summary(), line 216); its
ratio is the regret over the pooled seed SD of the pick and the best, with the paired SD and the
seeds on which the best beats the pick, and it is tied when the regret is at most the margin, 0.001
AUC on knowledge tracing and 0.1 accuracy points on vision (d1_row(), line 72). Per result, zoo or
regime, and estimator: the failures, how many have a ratio below 1 and below 2, the mean regret over
all rankings with a cluster bootstrap over targets (analysis/intervals.py cluster_ci) and the
leave-one-target-out range, and the same with tied failures counted as 0 (d1_summary(), line 210).
Knowledge-tracing rankings are one per target and estimator seed (7 targets, seeds 42, 1, 2, 21 per
estimator), so the bootstrap resamples 7 targets; C6 has one ranking per target on the mean gold (4
per zoo). D2 on C6 per c6_d2(), line 228: rho_tuned, top-1, regret, rho_frozen and gap (rho_frozen
minus rho_tuned) per zoo, the reference being the frozen logistic selector of 14.14. Counts over the
114 knowledge-tracing failure rows of the D1 table (C4 and C5; checked by this patcher): 87 have a
ratio of at least 1 and 33 of at least 2, 65 a paired ratio of at least 1, and 19 are tied; a row
repeats at each estimator seed with the same pick, so the rows are not independent.

Files (md5): docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9,
docs/paperB_stats_amendment_b5.md 2922c7778dbafd46abbd4652ceafbd1b,
docs/paperB_stats_amendment_b5_note1.md f2196a5ffe8567f0e35cc47b2ca8e961,
analysis/paperB_stats_new.py 996127d97961d2065f16060c79bf3772, analysis/intervals.py
967f98569941d0c66223244dd6698543, tests/test_paperB_stats_new.py 52dc5f2c72f1723345ccdcd5717fa14e,
benchmark_final/paperB_stats_new_report.md 2cf6a2582c28a5d96961d2a1c9fa22c2,
benchmark_final/paperB_stats_new.tsv 2ebb7bacdd07229c636c7a7109f07b9c, b5stats_12759397.log
7659816b8cfb1cf61241b2a4d7c5a868; inputs with their md5s in the report's header.

Report as written by analysis/paperB_stats_new.py, its title replaced by this heading and its
headings lowered two levels:

Design: docs/paperB_stats_design.md and docs/paperB_stats_amendment_b5.md (committed before this script). Descriptive: every number derives from recorded results (RESULTS.md 14.11, 14.14, 14.16). Inputs and code pinned; recorded regrets reproduced (C6 within 1e-9 points, C4 and C5 within 1e-12 AUC).
Inputs: paperB_c6_vision_gold.tsv b5bdd82cc27c71dd81628bf9d213e63d, paperB_c6_vision.tsv 3428cf54656de1aa72feeb2f663dfbcf, c4_lr_sweep_values.tsv 65b306fe583090d1ee44b51dddacf2db, c4_lr_sweep_rankings.tsv d6063f00aa8b2e056a9a70e396158a79, paperB_c5_regimes_runs.tsv e55d2043b94e98bc3f867908a12ee7c9, paperB_c5_regimes_targets.tsv 52fb5e5c7cbc1143381e7d0b97a2ac63.
Code: paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9, paperB_stats_amendment_b5.md 2922c7778dbafd46abbd4652ceafbd1b, intervals.py 967f98569941d0c66223244dd6698543, paperB_stats_new.py 996127d97961d2065f16060c79bf3772.

#### D1. Practical significance of each failure (new results)

Ratio: regret over the pooled seed SD of the pick and the best (3 seeds); also the SD of the per-seed paired differences and the seeds on which the best beats the pick. Tied: regret at most the margin (0.001 AUC on KT, 0.1 points on vision). With 3 seeds the best can beat the pick on at most 3.

| result | zoo or regime | estimator | target | seed | pick | best | regret | seed SD | ratio | paired SD | ratio | best ahead | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C6 | standard | logme | cifar100 |  | resnet101 | resnet152 | 0.72 | 0.33 | 2.20 | 0.33 | 2.20 | 3/3 |  |
| C6 | standard | reference | cifar100 |  | densenet201 | resnet152 | 1.58 | 0.26 | 6.15 | 0.37 | 4.23 | 3/3 |  |
| C6 | standard | hscore | eurosat |  | resnet101 | resnet50 | 0.02 | 0.09 | 0.21 | 0.18 | 0.10 | 1/3 | tied |
| C6 | standard | logme | eurosat |  | resnet101 | resnet50 | 0.02 | 0.09 | 0.21 | 0.18 | 0.10 | 1/3 | tied |
| C6 | standard | reference | eurosat |  | densenet201 | resnet50 | 0.18 | 0.08 | 2.24 | 0.11 | 1.67 | 3/3 |  |
| C6 | standard | hscore | bloodmnist |  | resnet101 | googlenet | 0.03 | 0.03 | 1.00 | 0.05 | 0.58 | 2/3 | tied |
| C6 | standard | logme | bloodmnist |  | resnet101 | googlenet | 0.03 | 0.03 | 1.00 | 0.05 | 0.58 | 2/3 | tied |
| C6 | standard | reference | bloodmnist |  | densenet201 | googlenet | 0.06 | 0.03 | 2.00 | 0.03 | 2.00 | 3/3 | tied |
| C6 | hetero | hscore | cifar100 |  | convnext_base.fb_in22k_ft_in1k | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.04 | 0.22 | 0.20 | 0.33 | 0.13 | 2/3 | tied |
| C6 | hetero | logme | cifar100 |  | convnext_base.fb_in22k_ft_in1k | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.04 | 0.22 | 0.20 | 0.33 | 0.13 | 2/3 | tied |
| C6 | hetero | reference | cifar100 |  | vit_base_patch14_dinov2.lvd142m | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.16 | 0.19 | 0.85 | 0.33 | 0.50 | 2/3 |  |
| C6 | hetero | reference | pets |  | vit_base_patch14_dinov2.lvd142m | convnext_base.fb_in1k | 0.10 | 0.20 | 0.50 | 0.38 | 0.27 | 2/3 | tied |
| C6 | hetero | hscore | eurosat |  | convnext_base.clip_laion2b | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.10 | 0.13 | 0.78 | 0.17 | 0.60 | 2/3 | tied |
| C6 | hetero | logme | eurosat |  | convnext_base.clip_laion2b | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.10 | 0.13 | 0.78 | 0.17 | 0.60 | 2/3 | tied |
| C6 | hetero | reference | eurosat |  | vit_base_patch16_224.dino | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.12 | 0.11 | 1.12 | 0.08 | 1.48 | 3/3 |  |
| C6 | hetero | hscore | bloodmnist |  | vit_base_patch16_224.dino | convnext_base.fb_in22k_ft_in1k | 0.19 | 0.12 | 1.63 | 0.04 | 4.36 | 3/3 |  |
| C6 | hetero | logme | bloodmnist |  | vit_base_patch16_224.dino | convnext_base.fb_in22k_ft_in1k | 0.19 | 0.12 | 1.63 | 0.04 | 4.36 | 3/3 |  |
| C6 | hetero | reference | bloodmnist |  | vit_base_patch16_224.dino | convnext_base.fb_in22k_ft_in1k | 0.19 | 0.12 | 1.63 | 0.04 | 4.36 | 3/3 |  |
| C4 | tuned gold | logme | ednet | 42 | bridge2006 | ednet | 0.0075 | 0.0007 | 10.84 | 0.0005 | 16.37 | 3/3 |  |
| C4 | tuned gold | hscore | algebra2005 | 42 | ednet | junyi | 0.0088 | 0.0033 | 2.70 | 0.0056 | 1.55 | 3/3 |  |
| C4 | tuned gold | logme | algebra2005 | 42 | ednet | junyi | 0.0088 | 0.0033 | 2.70 | 0.0056 | 1.55 | 3/3 |  |
| C4 | tuned gold | hscore | bridge2006 | 42 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | tuned gold | hscore | bridge2006 | 1 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | tuned gold | hscore | bridge2006 | 2 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | tuned gold | logme | bridge2006 | 42 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | tuned gold | logme | bridge2006 | 1 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | tuned gold | logme | bridge2006 | 2 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | tuned gold | hscore | algebra2006 | 42 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | tuned gold | hscore | algebra2006 | 1 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | tuned gold | hscore | algebra2006 | 2 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | tuned gold | logme | algebra2006 | 42 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | tuned gold | logme | algebra2006 | 1 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | tuned gold | logme | algebra2006 | 2 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C5 | probe | hscore | ednet | 42 | ednet | algebra2005 | 0.0056 | 0.0011 | 4.99 | 0.0022 | 2.59 | 3/3 |  |
| C5 | probe | hscore | ednet | 1 | ednet | algebra2005 | 0.0056 | 0.0011 | 4.99 | 0.0022 | 2.59 | 3/3 |  |
| C5 | probe | hscore | ednet | 2 | ednet | algebra2005 | 0.0056 | 0.0011 | 4.99 | 0.0022 | 2.59 | 3/3 |  |
| C5 | probe | logme | ednet | 42 | bridge2006 | algebra2005 | 0.0003 | 0.0011 | 0.24 | 0.0021 | 0.13 | 2/3 | tied |
| C5 | probe | logme | ednet | 1 | ednet | algebra2005 | 0.0056 | 0.0011 | 4.99 | 0.0022 | 2.59 | 3/3 |  |
| C5 | probe | logme | ednet | 2 | ednet | algebra2005 | 0.0056 | 0.0011 | 4.99 | 0.0022 | 2.59 | 3/3 |  |
| C5 | probe | hscore | algebra2005 | 42 | ednet | algebra2006 | 0.0099 | 0.0041 | 2.42 | 0.0053 | 1.88 | 3/3 |  |
| C5 | probe | hscore | algebra2005 | 1 | junyi | algebra2006 | 0.0036 | 0.0026 | 1.34 | 0.0040 | 0.89 | 2/3 |  |
| C5 | probe | hscore | algebra2005 | 2 | junyi | algebra2006 | 0.0036 | 0.0026 | 1.34 | 0.0040 | 0.89 | 2/3 |  |
| C5 | probe | logme | algebra2005 | 42 | ednet | algebra2006 | 0.0099 | 0.0041 | 2.42 | 0.0053 | 1.88 | 3/3 |  |
| C5 | probe | logme | algebra2005 | 1 | junyi | algebra2006 | 0.0036 | 0.0026 | 1.34 | 0.0040 | 0.89 | 2/3 |  |
| C5 | probe | logme | algebra2005 | 2 | junyi | algebra2006 | 0.0036 | 0.0026 | 1.34 | 0.0040 | 0.89 | 2/3 |  |
| C5 | probe | hscore | assist2009 | 42 | assist2009 | junyi | 0.0067 | 0.0010 | 6.62 | 0.0017 | 4.01 | 3/3 |  |
| C5 | probe | hscore | assist2009 | 1 | assist2009 | junyi | 0.0067 | 0.0010 | 6.62 | 0.0017 | 4.01 | 3/3 |  |
| C5 | probe | hscore | assist2009 | 2 | assist2009 | junyi | 0.0067 | 0.0010 | 6.62 | 0.0017 | 4.01 | 3/3 |  |
| C5 | probe | logme | assist2009 | 42 | assist2009 | junyi | 0.0067 | 0.0010 | 6.62 | 0.0017 | 4.01 | 3/3 |  |
| C5 | probe | logme | assist2009 | 1 | assist2009 | junyi | 0.0067 | 0.0010 | 6.62 | 0.0017 | 4.01 | 3/3 |  |
| C5 | probe | logme | assist2009 | 2 | assist2009 | junyi | 0.0067 | 0.0010 | 6.62 | 0.0017 | 4.01 | 3/3 |  |
| C5 | probe | hscore | algebra2006 | 42 | algebra2006 | junyi | 0.0000 | 0.0007 | 0.03 | 0.0012 | 0.02 | 1/3 | tied |
| C5 | probe | hscore | algebra2006 | 1 | algebra2006 | junyi | 0.0000 | 0.0007 | 0.03 | 0.0012 | 0.02 | 1/3 | tied |
| C5 | probe | hscore | algebra2006 | 2 | algebra2006 | junyi | 0.0000 | 0.0007 | 0.03 | 0.0012 | 0.02 | 1/3 | tied |
| C5 | probe | logme | algebra2006 | 42 | algebra2006 | junyi | 0.0000 | 0.0007 | 0.03 | 0.0012 | 0.02 | 1/3 | tied |
| C5 | probe | logme | algebra2006 | 1 | algebra2006 | junyi | 0.0000 | 0.0007 | 0.03 | 0.0012 | 0.02 | 1/3 | tied |
| C5 | probe | logme | algebra2006 | 2 | algebra2006 | junyi | 0.0000 | 0.0007 | 0.03 | 0.0012 | 0.02 | 1/3 | tied |
| C5 | block | hscore | assist2017 | 42 | assist2017 | ednet | 0.0014 | 0.0039 | 0.36 | 0.0051 | 0.28 | 2/3 |  |
| C5 | block | hscore | assist2017 | 1 | assist2017 | ednet | 0.0014 | 0.0039 | 0.36 | 0.0051 | 0.28 | 2/3 |  |
| C5 | block | hscore | assist2017 | 2 | assist2017 | ednet | 0.0014 | 0.0039 | 0.36 | 0.0051 | 0.28 | 2/3 |  |
| C5 | block | logme | assist2017 | 42 | assist2017 | ednet | 0.0014 | 0.0039 | 0.36 | 0.0051 | 0.28 | 2/3 |  |
| C5 | block | logme | assist2017 | 1 | assist2017 | ednet | 0.0014 | 0.0039 | 0.36 | 0.0051 | 0.28 | 2/3 |  |
| C5 | block | logme | assist2017 | 2 | assist2017 | ednet | 0.0014 | 0.0039 | 0.36 | 0.0051 | 0.28 | 2/3 |  |
| C5 | block | logme | ednet | 42 | bridge2006 | ednet | 0.0103 | 0.0006 | 15.93 | 0.0013 | 8.21 | 3/3 |  |
| C5 | block | hscore | algebra2005 | 42 | ednet | junyi | 0.0090 | 0.0066 | 1.35 | 0.0083 | 1.08 | 2/3 |  |
| C5 | block | logme | algebra2005 | 42 | ednet | junyi | 0.0090 | 0.0066 | 1.35 | 0.0083 | 1.08 | 2/3 |  |
| C5 | block | hscore | bridge2006 | 42 | bridge2006 | junyi | 0.0017 | 0.0016 | 1.12 | 0.0020 | 0.87 | 3/3 |  |
| C5 | block | hscore | bridge2006 | 1 | bridge2006 | junyi | 0.0017 | 0.0016 | 1.12 | 0.0020 | 0.87 | 3/3 |  |
| C5 | block | hscore | bridge2006 | 2 | bridge2006 | junyi | 0.0017 | 0.0016 | 1.12 | 0.0020 | 0.87 | 3/3 |  |
| C5 | block | logme | bridge2006 | 42 | bridge2006 | junyi | 0.0017 | 0.0016 | 1.12 | 0.0020 | 0.87 | 3/3 |  |
| C5 | block | logme | bridge2006 | 1 | bridge2006 | junyi | 0.0017 | 0.0016 | 1.12 | 0.0020 | 0.87 | 3/3 |  |
| C5 | block | logme | bridge2006 | 2 | bridge2006 | junyi | 0.0017 | 0.0016 | 1.12 | 0.0020 | 0.87 | 3/3 |  |
| C5 | block | hscore | assist2009 | 42 | assist2009 | junyi | 0.0010 | 0.0004 | 2.42 | 0.0004 | 2.59 | 3/3 | tied |
| C5 | block | hscore | assist2009 | 1 | assist2009 | junyi | 0.0010 | 0.0004 | 2.42 | 0.0004 | 2.59 | 3/3 | tied |
| C5 | block | hscore | assist2009 | 2 | assist2009 | junyi | 0.0010 | 0.0004 | 2.42 | 0.0004 | 2.59 | 3/3 | tied |
| C5 | block | logme | assist2009 | 42 | assist2009 | junyi | 0.0010 | 0.0004 | 2.42 | 0.0004 | 2.59 | 3/3 | tied |
| C5 | block | logme | assist2009 | 1 | assist2009 | junyi | 0.0010 | 0.0004 | 2.42 | 0.0004 | 2.59 | 3/3 | tied |
| C5 | block | logme | assist2009 | 2 | assist2009 | junyi | 0.0010 | 0.0004 | 2.42 | 0.0004 | 2.59 | 3/3 | tied |
| C5 | block | hscore | algebra2006 | 42 | algebra2006 | junyi | 0.0022 | 0.0012 | 1.89 | 0.0010 | 2.16 | 3/3 |  |
| C5 | block | hscore | algebra2006 | 1 | algebra2006 | junyi | 0.0022 | 0.0012 | 1.89 | 0.0010 | 2.16 | 3/3 |  |
| C5 | block | hscore | algebra2006 | 2 | algebra2006 | junyi | 0.0022 | 0.0012 | 1.89 | 0.0010 | 2.16 | 3/3 |  |
| C5 | block | logme | algebra2006 | 42 | algebra2006 | junyi | 0.0022 | 0.0012 | 1.89 | 0.0010 | 2.16 | 3/3 |  |
| C5 | block | logme | algebra2006 | 1 | algebra2006 | junyi | 0.0022 | 0.0012 | 1.89 | 0.0010 | 2.16 | 3/3 |  |
| C5 | block | logme | algebra2006 | 2 | algebra2006 | junyi | 0.0022 | 0.0012 | 1.89 | 0.0010 | 2.16 | 3/3 |  |
| C5 | lpft | hscore | assist2017 | 42 | assist2017 | ednet | 0.0028 | 0.0028 | 1.01 | 0.0022 | 1.27 | 3/3 |  |
| C5 | lpft | hscore | assist2017 | 1 | assist2017 | ednet | 0.0028 | 0.0028 | 1.01 | 0.0022 | 1.27 | 3/3 |  |
| C5 | lpft | hscore | assist2017 | 2 | assist2017 | ednet | 0.0028 | 0.0028 | 1.01 | 0.0022 | 1.27 | 3/3 |  |
| C5 | lpft | logme | assist2017 | 42 | assist2017 | ednet | 0.0028 | 0.0028 | 1.01 | 0.0022 | 1.27 | 3/3 |  |
| C5 | lpft | logme | assist2017 | 1 | assist2017 | ednet | 0.0028 | 0.0028 | 1.01 | 0.0022 | 1.27 | 3/3 |  |
| C5 | lpft | logme | assist2017 | 2 | assist2017 | ednet | 0.0028 | 0.0028 | 1.01 | 0.0022 | 1.27 | 3/3 |  |
| C5 | lpft | logme | ednet | 42 | bridge2006 | ednet | 0.0088 | 0.0005 | 18.04 | 0.0006 | 13.55 | 3/3 |  |
| C5 | lpft | hscore | algebra2005 | 42 | ednet | junyi | 0.0047 | 0.0052 | 0.91 | 0.0082 | 0.58 | 2/3 |  |
| C5 | lpft | logme | algebra2005 | 42 | ednet | junyi | 0.0047 | 0.0052 | 0.91 | 0.0082 | 0.58 | 2/3 |  |
| C5 | lpft | hscore | bridge2006 | 42 | bridge2006 | junyi | 0.0023 | 0.0023 | 0.99 | 0.0047 | 0.50 | 2/3 |  |
| C5 | lpft | hscore | bridge2006 | 1 | bridge2006 | junyi | 0.0023 | 0.0023 | 0.99 | 0.0047 | 0.50 | 2/3 |  |
| C5 | lpft | hscore | bridge2006 | 2 | bridge2006 | junyi | 0.0023 | 0.0023 | 0.99 | 0.0047 | 0.50 | 2/3 |  |
| C5 | lpft | logme | bridge2006 | 42 | bridge2006 | junyi | 0.0023 | 0.0023 | 0.99 | 0.0047 | 0.50 | 2/3 |  |
| C5 | lpft | logme | bridge2006 | 1 | bridge2006 | junyi | 0.0023 | 0.0023 | 0.99 | 0.0047 | 0.50 | 2/3 |  |
| C5 | lpft | logme | bridge2006 | 2 | bridge2006 | junyi | 0.0023 | 0.0023 | 0.99 | 0.0047 | 0.50 | 2/3 |  |
| C5 | lpft | hscore | algebra2006 | 42 | algebra2006 | junyi | 0.0028 | 0.0011 | 2.63 | 0.0019 | 1.50 | 3/3 |  |
| C5 | lpft | hscore | algebra2006 | 1 | algebra2006 | junyi | 0.0028 | 0.0011 | 2.63 | 0.0019 | 1.50 | 3/3 |  |
| C5 | lpft | hscore | algebra2006 | 2 | algebra2006 | junyi | 0.0028 | 0.0011 | 2.63 | 0.0019 | 1.50 | 3/3 |  |
| C5 | lpft | logme | algebra2006 | 42 | algebra2006 | junyi | 0.0028 | 0.0011 | 2.63 | 0.0019 | 1.50 | 3/3 |  |
| C5 | lpft | logme | algebra2006 | 1 | algebra2006 | junyi | 0.0028 | 0.0011 | 2.63 | 0.0019 | 1.50 | 3/3 |  |
| C5 | lpft | logme | algebra2006 | 2 | algebra2006 | junyi | 0.0028 | 0.0011 | 2.63 | 0.0019 | 1.50 | 3/3 |  |
| C5 | full3 | hscore | assist2017 | 42 | assist2017 | ednet | 0.0030 | 0.0020 | 1.48 | 0.0018 | 1.68 | 3/3 |  |
| C5 | full3 | hscore | assist2017 | 1 | assist2017 | ednet | 0.0030 | 0.0020 | 1.48 | 0.0018 | 1.68 | 3/3 |  |
| C5 | full3 | hscore | assist2017 | 2 | assist2017 | ednet | 0.0030 | 0.0020 | 1.48 | 0.0018 | 1.68 | 3/3 |  |
| C5 | full3 | logme | assist2017 | 42 | assist2017 | ednet | 0.0030 | 0.0020 | 1.48 | 0.0018 | 1.68 | 3/3 |  |
| C5 | full3 | logme | assist2017 | 1 | assist2017 | ednet | 0.0030 | 0.0020 | 1.48 | 0.0018 | 1.68 | 3/3 |  |
| C5 | full3 | logme | assist2017 | 2 | assist2017 | ednet | 0.0030 | 0.0020 | 1.48 | 0.0018 | 1.68 | 3/3 |  |
| C5 | full3 | logme | ednet | 42 | bridge2006 | ednet | 0.0081 | 0.0010 | 7.99 | 0.0004 | 21.43 | 3/3 |  |
| C5 | full3 | hscore | algebra2005 | 42 | ednet | junyi | 0.0088 | 0.0033 | 2.70 | 0.0056 | 1.55 | 3/3 |  |
| C5 | full3 | logme | algebra2005 | 42 | ednet | junyi | 0.0088 | 0.0033 | 2.70 | 0.0056 | 1.55 | 3/3 |  |
| C5 | full3 | hscore | bridge2006 | 42 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C5 | full3 | hscore | bridge2006 | 1 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C5 | full3 | hscore | bridge2006 | 2 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C5 | full3 | logme | bridge2006 | 42 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C5 | full3 | logme | bridge2006 | 1 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C5 | full3 | logme | bridge2006 | 2 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C5 | full3 | hscore | assist2009 | 42 | assist2009 | junyi | 0.0004 | 0.0008 | 0.43 | 0.0012 | 0.29 | 1/3 | tied |
| C5 | full3 | hscore | assist2009 | 1 | assist2009 | junyi | 0.0004 | 0.0008 | 0.43 | 0.0012 | 0.29 | 1/3 | tied |
| C5 | full3 | hscore | assist2009 | 2 | assist2009 | junyi | 0.0004 | 0.0008 | 0.43 | 0.0012 | 0.29 | 1/3 | tied |
| C5 | full3 | logme | assist2009 | 42 | assist2009 | junyi | 0.0004 | 0.0008 | 0.43 | 0.0012 | 0.29 | 1/3 | tied |
| C5 | full3 | logme | assist2009 | 1 | assist2009 | junyi | 0.0004 | 0.0008 | 0.43 | 0.0012 | 0.29 | 1/3 | tied |
| C5 | full3 | logme | assist2009 | 2 | assist2009 | junyi | 0.0004 | 0.0008 | 0.43 | 0.0012 | 0.29 | 1/3 | tied |
| C5 | full3 | hscore | algebra2006 | 42 | algebra2006 | junyi | 0.0014 | 0.0013 | 1.07 | 0.0013 | 1.04 | 3/3 |  |
| C5 | full3 | hscore | algebra2006 | 1 | algebra2006 | junyi | 0.0014 | 0.0013 | 1.07 | 0.0013 | 1.04 | 3/3 |  |
| C5 | full3 | hscore | algebra2006 | 2 | algebra2006 | junyi | 0.0014 | 0.0013 | 1.07 | 0.0013 | 1.04 | 3/3 |  |
| C5 | full3 | logme | algebra2006 | 42 | algebra2006 | junyi | 0.0014 | 0.0013 | 1.07 | 0.0013 | 1.04 | 3/3 |  |
| C5 | full3 | logme | algebra2006 | 1 | algebra2006 | junyi | 0.0014 | 0.0013 | 1.07 | 0.0013 | 1.04 | 3/3 |  |
| C5 | full3 | logme | algebra2006 | 2 | algebra2006 | junyi | 0.0014 | 0.0013 | 1.07 | 0.0013 | 1.04 | 3/3 |  |

| result | zoo or regime | estimator | rankings | failures | below 1 SD | below 2 SD | mean regret [interval]; leave-one-target-out range | the same, ties as zero | median seed SD (cells) |
|---|---|---|---|---|---|---|---|---|---|
| C4 | tuned gold | hscore | 21 | 7 | 0 | 6 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | 0.0009 (49) |
| C4 | tuned gold | logme | 21 | 8 | 0 | 6 | 0.0012 [0.0004, 0.0021]; 0.0010 to 0.0014 | 0.0012 [0.0004, 0.0021]; 0.0010 to 0.0014 | 0.0009 (49) |
| C5 | block | hscore | 21 | 13 | 3 | 10 | 0.0013 [0.0006, 0.0021]; 0.0011 to 0.0016 | 0.0012 [0.0004, 0.0021]; 0.0009 to 0.0014 | 0.0011 (49) |
| C5 | block | logme | 21 | 14 | 3 | 10 | 0.0018 [0.0010, 0.0026]; 0.0016 to 0.0021 | 0.0017 [0.0007, 0.0026]; 0.0014 to 0.0020 | 0.0011 (49) |
| C5 | full3 | hscore | 21 | 13 | 3 | 12 | 0.0013 [0.0004, 0.0021]; 0.0010 to 0.0015 | 0.0012 [0.0004, 0.0021]; 0.0009 to 0.0014 | 0.0010 (49) |
| C5 | full3 | logme | 21 | 14 | 3 | 12 | 0.0017 [0.0008, 0.0025]; 0.0014 to 0.0019 | 0.0016 [0.0008, 0.0025]; 0.0014 to 0.0019 | 0.0010 (49) |
| C5 | lpft | hscore | 21 | 10 | 4 | 7 | 0.0014 [0.0004, 0.0023]; 0.0011 to 0.0016 | 0.0014 [0.0004, 0.0023]; 0.0011 to 0.0016 | 0.0014 (49) |
| C5 | lpft | logme | 21 | 11 | 4 | 7 | 0.0018 [0.0008, 0.0026]; 0.0016 to 0.0021 | 0.0018 [0.0008, 0.0026]; 0.0016 to 0.0021 | 0.0014 (49) |
| C5 | probe | hscore | 21 | 12 | 3 | 5 | 0.0026 [0.0008, 0.0050]; 0.0019 to 0.0030 | 0.0026 [0.0008, 0.0050]; 0.0019 to 0.0030 | 0.0011 (49) |
| C5 | probe | logme | 21 | 12 | 4 | 6 | 0.0023 [0.0005, 0.0045]; 0.0016 to 0.0027 | 0.0023 [0.0005, 0.0045]; 0.0016 to 0.0027 | 0.0011 (49) |
| C6 | hetero | hscore | 4 | 3 | 2 | 3 | 0.08 [0.02, 0.16]; 0.05 to 0.11 | 0.05 [0.00, 0.15]; 0.00 to 0.06 | 0.15 (48) |
| C6 | hetero | logme | 4 | 3 | 2 | 3 | 0.08 [0.02, 0.16]; 0.05 to 0.11 | 0.05 [0.00, 0.15]; 0.00 to 0.06 | 0.15 (48) |
| C6 | hetero | reference | 4 | 4 | 2 | 4 | 0.15 [0.11, 0.18]; 0.13 to 0.16 | 0.12 [0.04, 0.18]; 0.10 to 0.16 | 0.15 (48) |
| C6 | standard | hscore | 4 | 2 | 1 | 2 | 0.01 [0.00, 0.02]; 0.01 to 0.02 | 0.00 [0.00, 0.00]; 0.00 to 0.00 | 0.15 (44) |
| C6 | standard | logme | 4 | 3 | 1 | 2 | 0.19 [0.01, 0.55]; 0.02 to 0.26 | 0.18 [0.00, 0.54]; 0.00 to 0.24 | 0.15 (44) |
| C6 | standard | reference | 4 | 3 | 0 | 0 | 0.46 [0.03, 1.20]; 0.08 to 0.61 | 0.44 [0.00, 1.19]; 0.06 to 0.59 | 0.15 (44) |

##### D3 context: the two KT failure targets under the C4 tuned gold

D1 rows of the C4 tuned gold (the D3 labels are in RESULTS.md 14.11 Outcome 4):

- assist2017 hscore: no failure on 3 rankings (regret 0)
- assist2017 logme: no failure on 3 rankings (regret 0)
- algebra2006 hscore: seed 42 pick algebra2006, regret 0.0019, ratio 1.27, best ahead 3/3; seed 1 pick algebra2006, regret 0.0019, ratio 1.27, best ahead 3/3; seed 2 pick algebra2006, regret 0.0019, ratio 1.27, best ahead 3/3
- algebra2006 logme: seed 42 pick algebra2006, regret 0.0019, ratio 1.27, best ahead 3/3; seed 1 pick algebra2006, regret 0.0019, ratio 1.27, best ahead 3/3; seed 2 pick algebra2006, regret 0.0019, ratio 1.27, best ahead 3/3

#### D2 on C6: target-level intervals for the headline numbers (mean gold)

Cluster bootstrap over the 4 targets of a zoo (analysis/intervals.py cluster_ci, 20,000 resamples, random.Random(0), equal-tail 95%), then the leave-one-target-out range. With 4 targets there are 35 distinct resamples, so the intervals are coarse; an interval that spans zero is inconclusive. Regret in accuracy points.

| zoo | estimator | quantity | value [interval]; leave-one-target-out range | targets | dropped resamples |
|---|---|---|---|---|---|
| standard | hscore | rho_tuned | +0.5607 [+0.2016, +0.7622]; +0.4900 to +0.7415 | 4 | 0 |
| standard | hscore | top1 | 0.5000 [0.0000, 1.0000]; 0.3333 to 0.6667 | 4 | 0 |
| standard | hscore | regret | 0.01 [0.00, 0.02]; 0.01 to 0.02 | 4 | 0 |
| standard | hscore | rho_frozen | +0.5696 [+0.4605, +0.7091]; +0.5019 to +0.6171 | 4 | 0 |
| standard | hscore | gap | +0.0090 [-0.2684, +0.3272]; -0.1547 to +0.1271 | 4 | 0 |
| standard | logme | rho_tuned | +0.4525 [+0.1114, +0.7500]; +0.3518 to +0.6367 | 4 | 0 |
| standard | logme | top1 | 0.2500 [0.0000, 0.7500]; 0.0000 to 0.3333 | 4 | 0 |
| standard | logme | regret | 0.19 [0.01, 0.55]; 0.02 to 0.26 | 4 | 0 |
| standard | logme | rho_frozen | +0.3831 [+0.1753, +0.5909]; +0.2866 to +0.4835 | 4 | 0 |
| standard | logme | gap | -0.0694 [-0.2023, +0.1011]; -0.1531 to -0.0107 | 4 | 0 |
| standard | reference | rho_tuned | +0.5710 [+0.3511, +0.7909]; +0.4825 to +0.6856 | 4 | 0 |
| standard | reference | top1 | 0.2500 [0.0000, 0.7500]; 0.0000 to 0.3333 | 4 | 0 |
| standard | reference | regret | 0.46 [0.03, 1.20]; 0.08 to 0.61 | 4 | 0 |
| hetero | hscore | rho_tuned | +0.4924 [+0.0931, +0.8392]; +0.3721 to +0.7068 | 4 | 0 |
| hetero | hscore | top1 | 0.2500 [0.0000, 0.7500]; 0.0000 to 0.3333 | 4 | 0 |
| hetero | hscore | regret | 0.08 [0.02, 0.16]; 0.05 to 0.11 | 4 | 0 |
| hetero | hscore | rho_frozen | +0.8916 [+0.8566, +0.9266]; +0.8765 to +0.9044 | 4 | 0 |
| hetero | hscore | gap | +0.3992 [+0.0490, +0.8317]; +0.1696 to +0.5206 | 4 | 0 |
| hetero | logme | rho_tuned | +0.5134 [+0.0887, +0.8846]; +0.3815 to +0.7406 | 4 | 0 |
| hetero | logme | top1 | 0.2500 [0.0000, 0.7500]; 0.0000 to 0.3333 | 4 | 0 |
| hetero | logme | regret | 0.08 [0.02, 0.16]; 0.05 to 0.11 | 4 | 0 |
| hetero | logme | rho_frozen | +0.8916 [+0.8357, +0.9336]; +0.8765 to +0.9207 | 4 | 0 |
| hetero | logme | gap | +0.3782 [+0.0280, +0.8466]; +0.1358 to +0.5090 | 4 | 0 |
| hetero | reference | rho_tuned | +0.5556 [+0.0923, +0.8337]; +0.4494 to +0.7852 | 4 | 0 |
| hetero | reference | top1 | 0.0000 [0.0000, 0.0000]; 0.0000 to 0.0000 | 4 | 0 |
| hetero | reference | regret | 0.15 [0.11, 0.18]; 0.13 to 0.16 | 4 | 0 |

_Read: descriptive. Knowledge tracing: the failures are small in AUC, and their ratios to the pooled
seed SD range from 0.03 to 18.04 (counts above). Under the C4 tuned gold, H-score fails on 7 of 21
rankings and LogME on 8; 6 of each have a ratio below 2 and none below 1; mean regret 0.0009
[0.0002, 0.0018] (H-score) and 0.0012 [0.0004, 0.0021] (LogME), against a median seed SD of 0.0009.
In the four C5 regimes the estimators fail on 10 to 14 of 21 rankings, with mean regrets from 0.0013
to 0.0026; all 10 knowledge-tracing intervals (C4 and C5) lie above 0 (checked here on the table),
which, since regret cannot be negative, says only that almost every resample of targets contains a
failure. The failure with the largest ratio is LogME's pick of bridge2006 for ednet at seed 42:
ratio 10.84 under the C4 tuned gold, 15.93 (last block), 18.04 (LP-FT) and 7.99 (full fine-tuning),
best ahead 3/3 each, while under the probe the same pick is tied (regret 0.0003). H-score on
assist2009 under the probe has ratio 6.62 at each of the 3 seeds. D3 context: under the C4 tuned
gold neither estimator fails on assist2017 (3 of 3 rankings at regret 0), and both fail on
algebra2006 at every seed (regret 0.0019, ratio 1.27, best ahead 3/3). Vision (C6, 4 targets per
zoo, median seed SD 0.15 points): on the standard zoo both H-score failures are within the 0.1-point
margin (mean regret 0.01 [0.00, 0.02], 0.00 with ties as 0); LogME fails on 3, one beyond the margin
(cifar100, resnet101 for resnet152, 0.72 points, ratio 2.20, best ahead 3/3), mean regret 0.19
[0.01, 0.55]; the frozen reference selector fails on 3 with mean regret 0.46 [0.03, 1.20], its
largest 1.58 points on cifar100 (ratio 6.15). On the heterogeneous zoo, H-score and LogME have
identical D1 rows: 3 of 4 targets fail, mean regret 0.08 [0.02, 0.16] (0.05 [0.00, 0.15] with ties
as 0), and the one failure beyond the margin is bloodmnist (0.19 points, ratio 1.63, paired ratio
4.36, best ahead 3/3); the reference fails on 4 of 4, mean regret 0.15 [0.11, 0.18]. D2: on the
standard zoo the gap is +0.0090 [-0.2684, +0.3272] for H-score and -0.0694 [-0.2023, +0.1011] for
LogME, both inconclusive. On the heterogeneous zoo it is +0.3992 [+0.0490, +0.8317] and +0.3782
[+0.0280, +0.8466], both above 0 with leave-one-target-out ranges that stay above 0 (+0.1696 to
+0.5206 and +0.1358 to +0.5090): rho_frozen +0.8916 for both against rho_tuned +0.4924 and +0.5134;
the reference picks the best model on 0 of 4 targets there. With 4 targets there are 35 distinct
resamples, so the vision intervals are coarse. Limits: 3 seeds, so the best can be ahead on at most
3; knowledge-tracing rankings at different estimator seeds share their targets, and the bootstrap
resamples targets for that reason; C4, C5 and C6 are separate campaigns and are not pooled; D3 to
D5, C5 vision and C7 are not covered._

### 14.21 E3. Pre-specified against exploratory analyses, addendum (sections 14.18 to 14.20)

Task: Prof. Hazra and Dr. Dinesh (task list of 2026-11-30, Paper B): E3, the table separating
pre-specified from exploratory analyses. RESULTS.md 14.6 and 14.17 hold it for the Paper B sections
12.3 to 12.21, 12.32, 13, 13.1 and 14.8 to 14.16 (and 15.1, 15.6, 15.9); this addendum extends it to
the three Paper B sections recorded since (14.18, 14.19, 14.20) and leaves 14.17 and its script
unchanged. Design: the E3 part of docs/paperB_stats_design.md (commit 5c09bde) and
docs/paperB_stats_amendment_e3_sections14.md (commit 508dd2a) fixed the classes, the row rule and
the quote rule; docs/paperB_stats_amendment_e3_addendum.md (commit 0995f80, 2026-12-20) extends them
to 14.18 onward and discloses that its candidate quotes were checked with grep on RESULTS.md while
it was written. The script analysis/paperB_e3_labels_addendum.py and its tests (commit 5259fb5) were
written before the amendment was committed and first run on RESULTS.md after it (disclosed here).
Evidence class: descriptive (labels read from the text of each section; no number, rule or decision
changes). Method: the script imports the class list of analysis/paperB_e3_labels.py and the quote
check of analysis/paperB_stats.py; check() stops unless each quote occurs exactly once in RESULTS.md
outside the E3 tables (14.6, 14.17, 14.21; blocks()) and lies inside its own section, and unless
every Paper B section from 14.18 onward has a row. The 14.17 test (tests/test_paperB_e3_labels.py)
reads the live RESULTS.md and stops on 14.18 onward by its coverage rule, so it is not run on the
live file. This patcher runs the addendum script on RESULTS.md and checks the md5 of its report and
table before inserting the report.

Files (md5): docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9,
docs/paperB_stats_amendment_e3_sections14.md d471fdb78b6856ef050003ba1c9b6d6f,
docs/paperB_stats_amendment_e3_addendum.md cccbf8be1fa418ce800b56810d32fce7,
analysis/paperB_e3_labels.py 67fc83e198cd619a4f280190c2dc7492, analysis/paperB_e3_labels_addendum.py
a666aafbb911f7a3d61dd1001b4f44a4, tests/test_paperB_e3_labels_addendum.py
ececaeca7b4701f79985ac6720fc5093, analysis/paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49; report
f1ece0044d7fc0e0e8781bdb3fc2e173, table paperB_e3_labels_addendum.tsv
9e57ff438fa594ad5ea6595e12411121 (written to a temporary folder by this patcher).

Report as written by analysis/paperB_e3_labels_addendum.py, its title replaced by this heading:

Classes of the E3 part of docs/paperB_stats_design.md, as in RESULTS.md 14.6 and 14.17, extended to these sections by docs/paperB_stats_amendment_e3_addendum.md; each row's evidence occurs exactly once in RESULTS.md outside the E3 tables (14.6, 14.17 and this addendum) and lies inside its section. Input: RESULTS.md d91c325142f746390f4aaa7672e4a3ce.

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.18 | vision regimes, outcomes and reading (amendment 1 before any B or LP-FT run) | pre-specified (amendment after 14.14 and 14.16 were recorded, before any B or LP-FT run) | yes | "tests followed in commit 2a16d29. Evidence class: the regimes and the reading are pre-specified;" |
| 14.18 | LP-FT comparisons and mean accuracies (no reading rule) | descriptive | no | "reading rule; the design's hypothesis placed it between P and F, which holds for the shift on" |
| 14.19 | Part B scores, outcomes 1 to 3 and reading (amendments 1 and 2) | pre-specified (amendments before any NLEEP or PARC score on vision features) | yes | "raises NameError. Code and tests: commit 2287c0e, before the run. Evidence class: pre-specified;" |
| 14.19 | context of the repository NLEEP failures (training size, PCA dimension) | descriptive | no | "(columns n_train and info, descriptive): the training sets hold 10,000 (cifar100) and 2,944 (pets)" |
| 14.20 | D1 and D2 on the C4 tuned gold, C5 on knowledge tracing and C6 | descriptive (procedure fixed in docs/ before the script, on recorded results) | no | "Evidence class: a pre-specified procedure on results already recorded, so descriptive. Every" |

_Read: 5 rows over 3 sections: pre-specified 2 (amendments 2, each with its timing in the class), designed before the run 0, descriptive 3, retrospective 0, post hoc 0._

Files: paperB_e3_labels_addendum.tsv 9e57ff438fa594ad5ea6595e12411121.

_Read: of the 5 rows, 2 are pre-specified, both with an amendment timing in the class, and 3 are
descriptive. Judgments: 14.18 amendment 1 came after 14.14 and 14.16 were recorded and before any B
or LP-FT run, and the LP-FT comparisons and mean accuracies get a descriptive row because the design
gave LP-FT no reading rule; 14.19 amendment 2 replaced the repository PARC source after a smoke test
on random data and before any NLEEP or PARC score on vision features, and the context of the
repository NLEEP failures is descriptive; 14.20 is descriptive as a whole, since its procedure was
fixed in docs/ before the script but its inputs were recorded results, and its note 1 (an input fix
after the first run stopped, before any number) does not change that class. The table checks quotes,
not commit order: each class rests on the commit order its section states._

### 14.22 E1. NLEEP and PARC sanity check, Part A1: our code against reference code

Task: Prof. Hazra (task list of 2026-11-30, Paper B): E1, a check that our NLEEP and PARC
implementations are correct, since their negative correlations may look like bugs. Design:
docs/paperB_e1_nleep_parc_check_design.md (commit 318cda0, 2026-12-14) has Part A (our code against
reference code on identical inputs) and Part B (published values, RESULTS.md 14.19).
docs/paperB_e1_partA_amendment3.md (commit 5b92745, 2026-12-20) fixed Part A before any Part A code
or run. It records that the google-research folder rank_ckpt the design named holds a README and no
code, so no NLEEP code by its authors was found; the NLEEP reference is assembled from scikit-learn
PCA (32 components) and GaussianMixture (diagonal, the case seed; other arguments at scikit-learn's
defaults, so its initialization and stopping rule differ from our EM's) and the PARC authors' LEEP
(github.com/dbolya/parc at commit ddfca43, methods.py and constants.py pinned by md5), which is also
the PARC reference. It fixes the checks: P1, our PARC after the PCA (parc_scaled on the probe rows
reduced by our PCA) against the official distances and rank correlation, within 1e-6; P2, our
recorded PARC against the official end to end, within 1e-6, reported with its standardization and
PCA-solver parts; P3, the Spearman correlation over cases between ours and the official, at least
0.95; L1, our LEEP step against the PARC authors' LEEP on the same mixture responsibilities, within
1e-9; L2, the Spearman correlation over cases between our NLEEP and the assembled reference, at
least 0.95 for each K. The amendment states, before the run, that our recorded PARC omits the
official per-column standardization and uses an exact PCA, so P2 was not expected to hold, and that
the P3 bar was set after the Part B result was known. Part A1 (this section) is 50 synthetic cases
(the amendment's generator: 400 rows, 64 dimensions, 2 to 5 classes) and the 210 NLP records (105
feature files, two poolings) that task4_parc_scores.jsonl scored in RESULTS.md 12.21, PARC checks
only on NLP; Part A2 (knowledge tracing and the sign question) is not run. Code and tests: commit
89b00be. Before that commit the synthetic group was test-run on the Mac (no project data) with
methods.py and constants.py fetched from the same commit (same md5s); no definition changed
afterwards. Run: the reference cloned at /projects/algl/dai.hany/e1_refs/parc (ddfca43, md5s as
pinned), then one CPU job, 12762346, COMPLETED 0:0, in the qt environment, which imports the
reference directly (the sb environment lacks torchvision); tests 7 passed. Evidence class:
pre-specified; the synthetic cases test code paths only. Definitions: analysis/paperB_e1_parta.py
parc_case() (line 110), official_parc() (line 97), nleep_case() (line 122), official_leep() (line
102), the NLP recorded-score stop in run() (line 170), the counts and correlations in summarize()
(line 199), the verdicts in verdicts() (line 228).

Files (md5): docs/paperB_e1_nleep_parc_check_design.md ecfa8b8a21127b9c2bb1f6fcb828e081,
docs/paperB_e1_partA_amendment3.md 0ad88e172043f03e94ed1f459ae908ff, analysis/paperB_e1_parta.py
5528b5cd4dcb5e18b152db15b61e9f8b, tests/test_paperB_e1_parta.py 11b6933aa90c27fe6ea6c9f41e457a6d,
src/estimators/parc.py 7a0cc68bd4b9392c70070b31190badc5, src/estimators/parc_scaled.py
bc44ab07fab6d4ea9589f5e8e31db218, src/estimators/nleep.py dd97910f0fc28f03ac70eacbfc339c99,
benchmark_final/e1_parta/e1_parta_a1.md 5e8794998618dff021732f3ec374aa07,
benchmark_final/e1_parta/e1_parta_a1.tsv 927c254a101268cfaefb690a20a30109, e1pa1_12762346.log
3f47e25bbc7be4f49fe1ab5b0fe0d939, reference methods.py fe287d95103c7b47476b2b3816724dad, reference
constants.py 1c37820cf9cc0433ce93d0052f2f4163.

Report as written by analysis/paperB_e1_parta.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_e1_nleep_parc_check_design.md with docs/paperB_e1_partA_amendment3.md. Settings: groups ['synthetic', 'nlp'], synthetic 50 (n 400, d 64), probe 500, PCA 32, K [4, 8, 16], tolerances P 1e-06 L 1e-09 recorded 1e-06, Spearman bar 0.95; reference methods.py fe287d95103c7b47476b2b3816724dad, constants.py 1c37820cf9cc0433ce93d0052f2f4163; import direct; numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.0; NLP scores 5ebda1c51835cba7eca0b45a4b33e6a6. P1 reduces the probe rows with our PCA at parc_scaled's dimension. Recomputed NLP parc equals the recorded score within 1e-6 on 210 records (largest difference 2.5e-16).

#### PARC

| group | cases | probe rows | P1 within 1e-6 | P1 largest | P2 within 1e-6 | P2 largest | standardization part largest | PCA part largest | P3 parc | P3 parc_scaled |
|---|---|---|---|---|---|---|---|---|---|---|
| synthetic | 50 | 400 | 50 of 50 | 5.6e-17 | 0 of 50 | 7.0e-01 | 7.0e-01 | 1.3e-02 | +0.1905 | +0.9976 |
| nlp | 210 | 500 | 210 of 210 | 5.6e-17 | 0 of 210 | 3.2e-01 | 3.2e-01 | 2.0e-02 | +0.9465 | +0.9921 |

#### NLEEP (synthetic)

| K | L1 within 1e-9 | L1 largest | L2 Spearman |
|---|---|---|---|
| 4 | 50 of 50 | 3.5e-16 | +0.6178 |
| 8 | 50 of 50 | 6.9e-16 | +0.7885 |
| 16 | 50 of 50 | 3.9e-16 | +0.8548 |

#### Verdicts

- PARC P1 holds on every case of every group: our PARC code computes the official distances and rank correlation after the PCA.
- PARC P2 fails; its two parts are the standardization our recorded PARC omits and the PCA solver (largest differences in the table).
- PARC P3 (parc against the official) fails at the 0.95 bar.
- PARC does not pass Part A1.
- NLEEP L1 holds on every case for K = 4, 8 and 16: our LEEP step equals the PARC authors' LEEP.
- NLEEP L2 fails at the 0.95 bar (a reference sharing our settings, not the NLEEP authors' code).
- NLEEP does not pass Part A1.

_Read: pre-specified, Part A1 only (synthetic and NLP; knowledge tracing is Part A2). PARC: P1 holds
on 50 of 50 synthetic and 210 of 210 NLP cases (largest difference 5.6e-17), so parc_scaled, whose
PCA, distance and rank code our recorded PARC shares, computes the official distances and rank
correlation after the PCA. P2 holds on 0 of 50 and 0 of 210; its standardization part (the
standardization our recorded PARC omits) reaches 7.0e-01 on synthetic and 3.2e-01 on NLP, its
PCA-solver part 1.3e-02 and 2.0e-02. P3: our recorded PARC ranks the NLP cases like the official at
Spearman +0.9465, under the 0.95 bar, and the synthetic cases at +0.1905; the standardized variant
parc_scaled (in no recorded result) reaches +0.9921 and +0.9976. PARC therefore does not pass Part
A1; by the reading rule the failed P2 is attributed to its two parts, the omitted standardization
and the PCA solver, not to an error in the distance or rank-correlation code. NLEEP: L1 holds on 50
of 50 cases for K = 4, 8 and 16 (largest difference 6.9e-16), so our LEEP step equals the PARC
authors' LEEP. L2 does not reach the 0.95 bar (+0.6178, +0.7885 and +0.8548 for K = 4, 8 and 16): on
synthetic data a reference sharing our model choices (diagonal mixture, K, PCA 32) but not our
fitting procedure agrees with our NLEEP only partly, so NLEEP does not pass Part A1 although its
LEEP step is exact. This check does not say which mixture fit is better or why they differ, and Part
A1 does not test the knowledge-tracing setting or the sign of the knowledge-tracing correlations
(Part A2). Limits: the NLEEP reference is not the NLEEP authors' code (none was found); the P3 bar
was set after Part B was known; 50 synthetic cases; P3 on NLP lies near the bar._

### 14.23 E1. NLEEP and PARC sanity check, Part A2: knowledge tracing and the sign question

Task: Prof. Hazra (task list of 2026-11-30, Paper B): E1, a check that our NLEEP and PARC
implementations are correct, since their negative correlations may look like bugs. Design:
docs/paperB_e1_nleep_parc_check_design.md (commit 318cda0, 2026-12-14) with
docs/paperB_e1_partA_amendment3.md (commit 5b92745, 2026-12-20); the references, checks and reading
rule are those of 14.22 (Part A1, synthetic and NLP): the PARC authors' code (github.com/dbolya/parc
at commit ddfca43, methods.py and constants.py pinned by md5) and, since no NLEEP code by its
authors was found, an NLEEP reference assembled from scikit-learn PCA (32 components) and
GaussianMixture (diagonal, the case seed, other arguments at scikit-learn's defaults, so its
initialization and stopping rule differ from our EM's) with the PARC authors' LEEP. Part A2 (this
section) is knowledge tracing: the features of scratch and the 7 encoders on the 7 targets at seeds
42, 1 and 2 (168 cases), recomputed with scripts/score_task2.py features_like_logme at the recorded
arguments (n_students 3000, max_positions 50000) on the gpu partition. Before any comparison the
recomputed parc and nleep (K = 4, 8 and 16) had to equal the recorded scores within 1e-6, or the
script stops; the recorded scores are the tg1_parc_kt files of 12.21 and the tg1_task2_kt files that
12.3 judges (md5s as pinned in 12.21 and 12.28 and in the script). Checks: P1, P2 with its
standardization and PCA-solver parts, P3 at 0.95 (the bar set after 14.19 Outcome 3 was known), L1
within 1e-9, L2 at 0.95 for each K, and the sign question: the reference's scores judged on the 21
rankings of 12.3 exactly as 12.3 judges our NLEEP (analysis/evaluate_estimators.py, pretrained
view), next to ours, which must reproduce 12.3 or the script stops. The design's rule for it: if the
reference also ranks negatively, the negative correlation is a property of the estimator on these
features. Code and tests: commit c2953fe (2026-12-20), before any Part A2 run; before that commit
the script was run on the Mac only on synthetic features and a stubbed reference (no project data).
Run: test job 12762561 (4 passed, 0 failed); 7 GPU extract jobs, 12762578 to 12762584 (50000 rows of
256 dimensions per case); 7 CPU score jobs, 12762637 to 12762643; one CPU report job, 12768036; all
COMPLETED 0:0 in the qt environment, which imports the reference directly. Evidence class:
pre-specified. Definitions: analysis/paperB_e1_parta2.py score() (line 154; the recorded-score stop
at line 207), sign_question() (line 253; the 12.3 stop at line 281), report() (line 291); the
per-case checks are analysis/paperB_e1_parta.py parc_case() (line 110) and nleep_case() (line 122),
counted by summarize() (line 199) and judged by verdicts() (line 228). Post-hoc diagnostics
(evidence class: post hoc): analysis/paperB_e1_parta2_posthoc.py and its test were written after the
Part A2 report and its independent review were read. They read only e1_parta_a2.tsv and
e1_parta_a2_eval_cells.tsv (md5-pinned), change no check, bar or verdict, and report (a) the
Spearman between our NLEEP and the reference within each of the 21 rankings, over the 7 encoders
with scratch left out (within(), line 34), and (b) for each target the mean over its 3 seeds of the
Spearman the 12.3 judging gives (per_target(), line 65; it stops unless our mean Spearman over the
21 rankings equals 12.3's at four decimals). The post-hoc report was first written on the Mac from
md5-verified copies of those two files, before the script's commit; this patcher pins the report's
md5, which equals the Mac run's.

Files (md5): docs/paperB_e1_nleep_parc_check_design.md ecfa8b8a21127b9c2bb1f6fcb828e081,
docs/paperB_e1_partA_amendment3.md 0ad88e172043f03e94ed1f459ae908ff, analysis/paperB_e1_parta2.py
5417d9ad609d2d079e7bb09506c0e0a1, tests/test_paperB_e1_parta2.py 5f145f969b88a6681fccb171e1a41789,
analysis/paperB_e1_parta.py 5528b5cd4dcb5e18b152db15b61e9f8b, analysis/evaluate_estimators.py
932d47edb25ee618c9af0b241e77eb22, scripts/score_task2.py 9fc21193f246aaff2c40178cef75251b,
src/estimators/features.py a3f9c3d09388dee858712e5b93605484, src/estimators/parc.py
7a0cc68bd4b9392c70070b31190badc5, src/estimators/parc_scaled.py bc44ab07fab6d4ea9589f5e8e31db218,
src/estimators/nleep.py dd97910f0fc28f03ac70eacbfc339c99, analysis/paperB_e1_parta2_posthoc.py
14682bbb4906c6a40745b318d25cc5cc, tests/test_paperB_e1_parta2_posthoc.py
0a0d5fe57baf4ed3c419b9b50c7bddd4, benchmark_final/e1_parta/e1_parta_a2.md
e5a1bd49bf1ae658f21e2e9050ce9588, benchmark_final/e1_parta/e1_parta_a2.tsv
ae426bc12d84bdc144b4f908ffc1a808, benchmark_final/e1_parta/e1_parta_a2_eval_summary.tsv
77f73c6a476ceba5e32d4dc60ab70ffe, benchmark_final/e1_parta/e1_parta_a2_eval_cells.tsv
d6509aba1bf4683bea7ec029d579756f, benchmark_final/e1_parta/e1_parta_a2_posthoc.md
4625186ba1c07d26c9e3c2b18a7249bc, e1pa2r_12768036.log 3e01d7c4fa62a26d52d4dbc6260f3ba2, reference
methods.py fe287d95103c7b47476b2b3816724dad, reference constants.py
1c37820cf9cc0433ce93d0052f2f4163. The score parts and the evaluator outputs are listed with their
md5s in the report's first paragraph.

Report as written by analysis/paperB_e1_parta2.py, its title replaced by this heading and its
headings lowered two levels:

Design docs/paperB_e1_nleep_parc_check_design.md with docs/paperB_e1_partA_amendment3.md. Settings: targets 7, seeds [42, 1, 2], n_students 3000, max_positions 50000, probe 500, PCA 32, K [4, 8, 16], tolerances P 1e-06 L 1e-09 recorded 1e-06, Spearman bar 0.95; reference imported directly in every score job; numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.0; executions 92a3e5250b50727f911fe6f09d4b225b; parts a2_assist2017.tsv 796c4822353e7310ad1b464cf13ab17f, a2_assist2017_ref.jsonl e24bf30a2acb77adb2bb1581cad0eed4, a2_ednet.tsv 4c2563631dea71fcdc760bbcd336637d, a2_ednet_ref.jsonl 51de32c440a4fb94b4cd79f01704756d, a2_junyi.tsv 34f3ba633cbbbd9742b36472570b2576, a2_junyi_ref.jsonl fce9db66c6e92b7ec729554da384a542, a2_algebra2005.tsv df0e2abab8a50769f4d7d2bdf25d2c29, a2_algebra2005_ref.jsonl 4746d1f4d40f7838bd262e0bb34dd4b5, a2_bridge2006.tsv dd0dc30cb456b0b243df1aed54db2c7b, a2_bridge2006_ref.jsonl 79173770519ef6fd074eed89ad3b4132, a2_assist2009.tsv 80ac6f8d6b934d435d4ad82e5021936c, a2_assist2009_ref.jsonl 2f668c72ee0cf1379215b846df180757, a2_algebra2006.tsv bb38c719543b12d66da23424f67e4fce, a2_algebra2006_ref.jsonl 67294bbdf3b5a6ff82af20f289c11c75; evaluator outputs e1_parta_a2_eval_summary.tsv 77f73c6a476ceba5e32d4dc60ab70ffe, e1_parta_a2_eval_cells.tsv d6509aba1bf4683bea7ec029d579756f. Recomputed parc and nleep (K = 4, 8, 16) equal the recorded scores within 1e-6 on 672 records (largest difference 8.9e-09). P1 reduces the probe rows with our PCA at parc_scaled's dimension.

#### PARC

| group | cases | probe rows | P1 within 1e-6 | P1 largest | P2 within 1e-6 | P2 largest | standardization part largest | PCA part largest | P3 parc | P3 parc_scaled |
|---|---|---|---|---|---|---|---|---|---|---|
| kt | 168 | 500 | 168 of 168 | 1.4e-17 | 0 of 168 | 1.1e-01 | 1.1e-01 | 7.3e-03 | +0.8130 | +0.9164 |

#### NLEEP

| K | L1 within 1e-9 | L1 largest | L2 Spearman |
|---|---|---|---|
| 4 | 168 of 168 | 1.8e-14 | +0.9800 |
| 8 | 168 of 168 | 1.5e-14 | +0.9780 |
| 16 | 168 of 168 | 1.8e-14 | +0.9900 |

#### Sign question (12.3 judging, pretrained view)

| estimator | rankings | rho | rankings with rho below 0 | top-1 | tied with best | regret mean / max | negative picks |
|---|---|---|---|---|---|---|---|
| nleep_k4_kt_causal | 21 | -0.1837 | 14 of 21 | 1/21 | 2/21 | 0.0090 / 0.0278 | 6 |
| nleep_ref_k4_kt_causal | 21 | -0.1224 | 15 of 21 | 1/21 | 1/21 | 0.0069 / 0.0278 | 2 |
| nleep_k8_kt_causal | 21 | -0.1531 | 12 of 21 | 2/21 | 2/21 | 0.0078 / 0.0278 | 4 |
| nleep_ref_k8_kt_causal | 21 | -0.2806 | 18 of 21 | 0/21 | 1/21 | 0.0086 / 0.0278 | 5 |
| nleep_k16_kt_causal | 21 | -0.3197 | 18 of 21 | 2/21 | 2/21 | 0.0080 / 0.0278 | 2 |
| nleep_ref_k16_kt_causal | 21 | -0.3367 | 18 of 21 | 0/21 | 0/21 | 0.0097 / 0.0278 | 4 |

#### Verdicts

- PARC P1 holds on every case of every group: our PARC code computes the official distances and rank correlation after the PCA.
- PARC P2 fails; its two parts are the standardization our recorded PARC omits and the PCA solver (largest differences in the table).
- PARC P3 (parc against the official) fails at the 0.95 bar.
- PARC does not pass Part A2.
- NLEEP L1 holds on every case for K = 4, 8 and 16: our LEEP step equals the PARC authors' LEEP.
- NLEEP L2 holds at the 0.95 bar (a reference sharing our settings, not the NLEEP authors' code).
- NLEEP passes Part A2.
- Sign question, K = 4: mean Spearman over 21 rankings, ours -0.1837 (12.3 reproduced), reference -0.1224; the reference mean is below zero.
- Sign question, K = 8: mean Spearman over 21 rankings, ours -0.1531 (12.3 reproduced), reference -0.2806; the reference mean is below zero.
- Sign question, K = 16: mean Spearman over 21 rankings, ours -0.3197 (12.3 reproduced), reference -0.3367; the reference mean is below zero.

#### E1 Part A2 post-hoc diagnostics (not pre-specified)

Post-hoc report as written by analysis/paperB_e1_parta2_posthoc.py, its title replaced by this
heading and its headings lowered three levels:

Post hoc: written after the Part A2 report (analysis/paperB_e1_parta2.py) and its independent review were read; it changes no check, bar or verdict of Part A2. Inputs: e1_parta_a2.tsv ae426bc12d84bdc144b4f908ffc1a808 and e1_parta_a2_eval_cells.tsv d6509aba1bf4683bea7ec029d579756f. Spearman as analysis/paperB_e1_parta.py rho() computes it; means over full-precision values, rounded once.

##### Within-ranking agreement of our NLEEP and the reference (L2 rows)

A ranking is one target at one seed (7 targets at seeds 42, 1 and 2) over the 7 encoders, scratch left out, as in the 12.3 rankings.

| K | rankings | mean Spearman | lowest | highest | below 0.95 |
|---|---|---|---|---|---|
| 4 | 21 | +0.4405 | -0.6786 | +0.7857 | 21 of 21 |
| 8 | 21 | +0.5068 | -0.3929 | +0.8929 | 21 of 21 |
| 16 | 21 | +0.7687 | -0.4286 | +0.9643 | 18 of 21 |

##### Mean Spearman per target (12.3 judging, pretrained view, 3 seeds each)

| target | nleep_k4_kt_causal | nleep_ref_k4_kt_causal | nleep_k8_kt_causal | nleep_ref_k8_kt_causal | nleep_k16_kt_causal | nleep_ref_k16_kt_causal |
|---|---|---|---|---|---|---|
| assist2017 | -0.3214 | +0.0595 | -0.2381 | -0.3095 | -0.3333 | -0.2500 |
| ednet | -0.5238 | -0.3214 | -0.2381 | -0.3095 | -0.3929 | -0.2976 |
| junyi | +0.0476 | +0.0119 | +0.5595 | -0.2619 | -0.1310 | -0.1667 |
| algebra2005 | +0.4405 | +0.3690 | -0.1429 | -0.0357 | -0.0714 | -0.2619 |
| bridge2006 | +0.2262 | -0.2262 | +0.2976 | -0.0714 | +0.0714 | -0.1190 |
| assist2009 | -0.6190 | -0.5357 | -0.6190 | -0.4048 | -0.6786 | -0.7262 |
| algebra2006 | -0.5357 | -0.2143 | -0.6905 | -0.5714 | -0.7024 | -0.5357 |
| targets with a mean below 0 | 4 of 7 | 4 of 7 | 5 of 7 | 7 of 7 | 6 of 7 | 7 of 7 |

_Read: pre-specified, Part A2 (knowledge tracing, 168 cases), except where marked post hoc. Every
recomputed parc and nleep score equals the recorded one within 1e-6 (672 records, largest difference
8.9e-09), so the checks run on scores equal to the recorded ones within 1e-6 (the recorded parc and
the NLEEP that 12.3 judges). PARC: P1 holds on 168 of 168 cases (largest difference 1.4e-17), so the
distance and rank-correlation code our recorded PARC shares computes the official values after the
PCA. P2 holds on 0 of 168; its standardization part (the standardization our recorded PARC omits)
reaches 1.1e-01, its PCA-solver part 7.3e-03. P3: our recorded PARC ranks the cases like the
official at Spearman +0.8130, under the 0.95 bar; the standardized variant parc_scaled (in no
recorded result and not part of the rule; its difference from the official is the PCA-solver part)
reaches +0.9164. P2 and P3 fail, so PARC does not pass Part A2. By the reading rule the failed P2 is
attributed to its two parts, the omitted standardization and the PCA solver, not to the distance or
rank-correlation code. NLEEP: L1 holds on 168 of 168 cases for K = 4, 8 and 16 (largest difference
1.8e-14), so our LEEP step equals the PARC authors' LEEP, and L2 reaches +0.9800, +0.9780 and
+0.9900, above the 0.95 bar, so NLEEP passes Part A2: at these settings (PCA 32, diagonal mixture, K
= 4, 8 and 16) our NLEEP and a reference sharing those model choices but not our fitting procedure
rank the 168 cases, pooled across the 7 targets, nearly alike. Post hoc, within each of the 21
rankings (7 encoders, scratch left out) the two agree less: their Spearman averages +0.4405, +0.5068
and +0.7687 for K = 4, 8 and 16 and is below 0.95 in 21, 21 and 18 of 21 rankings. Since L2 stayed
under the bar on the synthetic group of Part A1, NLEEP does not pass Part A as a whole under the
design's rule, and no part of this check shows that our NLEEP equals the NLEEP authors' code. Sign
question: judged on the 21 rankings of 12.3 (ours reproduced at -0.1837, -0.1531 and -0.3197), the
reference's mean Spearman is -0.1224, -0.2806 and -0.3367 for K = 4, 8 and 16, below zero on 15, 18
and 18 of 21 rankings (ours 14, 12 and 18 of 21). The reference's mean over the 21 rankings (7
targets at seeds 42, 1 and 2; no interval) is also below zero at every K, so by the design's rule
the negative knowledge-tracing correlation of NLEEP is a property of the estimator at these settings
(PCA 32, diagonal mixture, K = 4, 8 and 16) on these features. Post hoc, the reference's mean per
target (3 seeds each) is below zero on 4, 7 and 7 of 7 targets for K = 4, 8 and 16 (ours 4, 5 and 6
of 7). This check does not say why NLEEP ranks negatively here, and it does not test the features,
the model choices or the 12.3 judging, which both sides share. Limits: the NLEEP reference is not
the NLEEP authors' code (none was found), and the knowledge-tracing cases test our settings, which
may differ from the papers' defaults; the P3 bar was set after Part B was known; P3 and L2 are
Spearman correlations over all 168 cases, pooled across the 7 targets, so they include differences
between targets as well as rankings within them, and for L2 the post-hoc agreement within a ranking
is lower, so L2 mostly reflects differences between the 21 rankings (targets and seeds) and does not
show agreement within a ranking; why L2 is high here and under the bar on the synthetic group is not
tested._

### 14.24 E3. Pre-specified against exploratory analyses, addendum 2 (sections 14.22 and 14.23)

Task: Prof. Hazra and Dr. Dinesh (task list of 2026-11-30, Paper B): E3, the table separating
pre-specified from exploratory analyses. RESULTS.md 14.6, 14.17 and 14.21 hold it for the Paper B
sections 12.3 to 12.21, 12.32, 13, 13.1, 14.8 to 14.16 and 14.18 to 14.20 (and 15.1, 15.6, 15.9);
this addendum extends it to the two Paper B sections recorded since (14.22, 14.23) and leaves 14.17,
14.21 and their scripts unchanged. Design: the E3 part of docs/paperB_stats_design.md (commit
5c09bde) and docs/paperB_stats_amendment_e3_sections14.md (commit 508dd2a) fixed the classes, the
row rule and the quote rule; docs/paperB_stats_amendment_e3_addendum.md (commit 0995f80) extended
them to 14.18 onward, and docs/paperB_stats_amendment_e3_addendum2.md (commit 978ccad, 2026-12-21)
extends them to 14.22 onward and fixes the judgments for the new rows. The script
analysis/paperB_e3_labels_addendum2.py and its tests (commit 6ac9e73) were written before the
amendment was committed and tested only on fixtures before it; while they were written, their
candidate quotes were checked with grep on a local copy of RESULTS.md with 14.23 applied; the script
was first run on RESULTS.md after the amendment commit. Evidence class: descriptive (labels read
from the text of each section and, for the count row, from the E1 design
(docs/paperB_e1_nleep_parc_check_design.md) and amendment 3; no number, rule or decision changes).
Method: the script imports the class list of analysis/paperB_e3_labels.py and the quote check of
analysis/paperB_stats.py; check() stops unless each quote occurs exactly once in RESULTS.md outside
the E3 tables (14.6, 14.17, 14.21, 14.24; blocks()) and lies inside its own section, and unless
every Paper B section from 14.22 onward outside the E3 tables has a row. Run on the live RESULTS.md,
the 14.17 and 14.21 scripts (and the 14.17 test, which reads it) stop on the later sections by their
coverage rules, so they are not run on it. This patcher runs the addendum 2 script on RESULTS.md and
checks the md5 of its report and table before inserting the report.

Files (md5): docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9,
docs/paperB_stats_amendment_e3_sections14.md d471fdb78b6856ef050003ba1c9b6d6f,
docs/paperB_stats_amendment_e3_addendum.md cccbf8be1fa418ce800b56810d32fce7,
docs/paperB_stats_amendment_e3_addendum2.md b5994c8d363aa516fbb412f59134e59d,
docs/paperB_e1_nleep_parc_check_design.md ecfa8b8a21127b9c2bb1f6fcb828e081,
docs/paperB_e1_partA_amendment3.md 0ad88e172043f03e94ed1f459ae908ff, analysis/paperB_e3_labels.py
67fc83e198cd619a4f280190c2dc7492, analysis/paperB_e3_labels_addendum2.py
51e69c10a30fdeae2f266bd9e6782b48, tests/test_paperB_e3_labels_addendum2.py
314e5d8c330f370f202c720891527045, analysis/paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49; report
6b583076214b1dbf163dfe01c69038e9, table paperB_e3_labels_addendum2.tsv
2fb43159a5b8c2faa18ba8dfd1371cb3 (written to a temporary folder by this patcher).

Report as written by analysis/paperB_e3_labels_addendum2.py, its title replaced by this heading:

Classes of the E3 part of docs/paperB_stats_design.md, as in RESULTS.md 14.6 and 14.17, extended to these sections by docs/paperB_stats_amendment_e3_addendum2.md; each row's evidence occurs exactly once in RESULTS.md outside the E3 tables (14.6, 14.17, 14.21 and this addendum) and lies inside its section. Input: RESULTS.md f5b374a1d53d5bc8c289e6d3fc61eb18.

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.22 | Part A1 checks, verdicts and reading | pre-specified (amendment 3 before any Part A code; synthetic group test-run on the Mac without project data before the code commit) | yes | "_Read: pre-specified, Part A1 only (synthetic and NLP; knowledge tracing is Part A2). PARC: P1 holds" |
| 14.23 | Part A2 checks, verdicts and sign question | pre-specified (amendment 3 and the script before any Part A2 run) | yes | "_Read: pre-specified, Part A2 (knowledge tracing, 168 cases), except where marked post hoc. Every" |
| 14.23 | count of rankings with a Spearman correlation below 0 (named by neither the design nor amendment 3) | descriptive | no | "and 18 of 21 rankings (ours 14, 12 and 18 of 21)" |
| 14.23 | within-ranking agreement and per-target mean Spearman (written after the Part A2 report and its review were read) | post hoc | no | "#### E1 Part A2 post-hoc diagnostics (not pre-specified)" |

_Read: 4 rows over 2 sections: pre-specified 2 (amendments 2, each with its timing in the class), designed before the run 0, descriptive 1, retrospective 0, post hoc 1._

Files: paperB_e3_labels_addendum2.tsv 2fb43159a5b8c2faa18ba8dfd1371cb3.

_Read: of the 4 rows, 2 are pre-specified, both with an amendment 3 timing in the class, 1 is
descriptive and 1 is post hoc. Judgments: 14.22 is pre-specified (amendment 3 before any Part A
code; its synthetic group was test-run on the Mac without project data before the code commit, as
14.22 states); 14.23's checks, verdicts and sign question are pre-specified (amendment 3 and the
script before any Part A2 run; before the code commit the script was run on the Mac only on
synthetic features and a stubbed reference, as 14.23 states). Amendment 3 set the P3 bar after the
Part B result was known, as both sections state. 14.23's count of rankings with a Spearman
correlation below 0 is descriptive: the script committed before the run reports it, but neither the
E1 design nor amendment 3 names it, and 14.23 does not label it. Its diagnostics written after the
Part A2 report and its review were read are post hoc. The table checks quotes, not commit order:
each pre-specified and post hoc class rests on the commit order its section states, and the
descriptive row rests on the E1 design and amendment 3, which do not name the count._

### 14.25 C4. Learning-rate sweep on the NLP benchmark (run-based fine-tuned gold)

Task: Prof. Hazra (task list of 2026-11-30, Paper B, C4): a learning-rate sweep for all
source-target pairs with 3 learning rates, and whether the fine-tuned gold ranking changes. 14.11
covers knowledge tracing only; this section covers the NLP benchmark. Harry decided on 2026-12-23 to
run it. Design: docs/paperB_b9_c4_nlp_design.md (commit da06606, 2026-12-23), committed before the
pilot gate, the generator, the analysis and their tests (commit e943b3e, 2026-12-23). Evidence
class: pre-specified; the references built from the 12.29 runs are descriptive. The published NLP
gold cannot be rerun, so the golds here are our own deterministic fine-tunes at 1.5e-5, 5e-5 and
1.5e-4: 7 encoders, 5 tasks, 2 inputs, seeds 42, 1, 2, and seeds 3, 4, 5 at 5e-5 as the seed-noise
reference (840 runs). The 21 pilot runs passed the gate (pilot_gate.md); the gate prints no accuracy
and no ranking. Amendment 1 (docs/paperB_b9_c4_nlp_amendment1.md, commit 0d3c157, 2026-12-25),
committed after the campaign had started and before any of its results was read, lets a run that
stopped on a storage error before training be resubmitted once. Runs: 840 GPU runs in 303 jobs (301
planned and 2 resubmitted), 2026-12-23 to 2026-12-25, one v100-sxm2 per job, every job COMPLETED in
sacct; no run is a listed failure. 2 runs stopped once in load_dataset() with OSError: [Errno 116]
Stale file handle, before the first epoch, and were resubmitted once under Amendment 1, before the
report was written; both finished. They are twitter-roberta-base on rte mean at 1.5e-5, seed 42 (job
12900972, then 12919316), found before the amendment, and biobert-v1.1 on rte cls at 5e-5, seed 2
(job 12921274, then 12922070), found after it. Report: job 12923053.

Files (md5): docs/paperB_b9_c4_nlp_design.md 35ca007b1b544d3b98ec78fb042f857d,
docs/paperB_b9_c4_nlp_amendment1.md 7a6ee0ff17ec81f325da75fcd0402f2f,
analysis/paperB_b9_pilot_gate.py 75177c820d9771bd72544721280d6895,
tests/test_paperB_b9_pilot_gate.py 1376930c36d51c5540d2b4b1f9d1d2da,
analysis/paperB_b9_nlp_lr_sweep.py d121f2228f6481774051c6a1d8ab4819,
tests/test_paperB_b9_nlp_lr_sweep.py f8798b477d928912f5e5010c3822f01d,
slurm/generators/gen_b9_nlp_lr_jobs.sh 9475e745965abe4546eb10ab0c2c7ec7, tools/run_finish_all.sh
6acc6567cba53a2b9599fdd2684d1ca7, scripts/task4_early_ft.py 9c87a401c955fc90aca772e5c17cbf08,
scripts/task4_early_ft_det.py 9a6487a5ec294ea2b50b77b6d471fa73, analysis/task4_evaluate.py
bcb74e0ded1b80212dba8e2a3b9d71b5, analysis/paperB_c4_lr_sweep.py 9ad747fb86114845430d3eaa5eac25e7,
analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/paperB_stats.py
ac3eefdebfc1b37130fc8a3374f6fe49, pilot_gate.md 52b3b627878cba47f3f0af17d4e453ed,
nlp_lr_sweep_values.tsv 5378abdb25a8c498b45492f9e25b5e51, report nlp_lr_sweep.md
94cf8aa4151b62a0ab2e3b68c755cc4b.

Recorded lines this concerns, quoted (section in brackets):

- (14.2) "| NLP | hscore | gap_frozen_minus_tuned |  | +0.4583 [+0.2429, +0.6655]; +0.3720 to +0.5551 | 5 | 30 |"
- (14.2) "| NLP | logme | gap_frozen_minus_tuned |  | +0.4440 [+0.2524, +0.5643]; +0.4092 to +0.5372 | 5 | 30 |"
- (14.11) "(label()). Limits: knowledge tracing only (NLP is out of the design's scope); the tuned gold is a"

Report by analysis/paperB_b9_nlp_lr_sweep.py, headings lowered, the title to ####:

#### Paper B B9: C4 learning-rate sweep on the NLP benchmark (docs/paperB_b9_c4_nlp_design.md)

840 runs, value: validation accuracy after epoch 10 in points. Intervals: 20000 resamples of the 5 tasks, random.Random(0), equal-tail 95%.

Inputs and code (md5): task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d, 12.29 manifest b9301dfc082b1e045459546c26521f56, docs/paperB_b9_c4_nlp_design.md 35ca007b1b544d3b98ec78fb042f857d, scripts/task4_early_ft.py 9c87a401c955fc90aca772e5c17cbf08, scripts/task4_early_ft_det.py 9a6487a5ec294ea2b50b77b6d471fa73, scripts/task4_extract.py ba2d74375ac4e58924838e11bb457b4e, src/rounding.py e1e87995288c37c6fe896e7fc2b28085, tools/compare_ft_epochs.py 16fbc8a6b27de3bec529729e1dec032e, tools/ft_rerun_gap.py efcf95e7f1350328ae1edbc62eeb0f94, tools/ft_rerun_gap_s2.py a4ab591f3c8549dfcf6e22d87967adaf, analysis/build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314, analysis/evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, analysis/finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/inventory_runs.py f8db80af74487c9aafe8890bdf2149fc, analysis/lodo_regime.py 0ad19e0fe300e5abf29e205df9d529bf, analysis/nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840, analysis/paired_bootstrap_objective.py c5949e51867c7a6f0450bc52f46a1338, analysis/paperB_b9_pilot_gate.py 75177c820d9771bd72544721280d6895, analysis/paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, analysis/paperB_c4_lr_sweep.py 9ad747fb86114845430d3eaa5eac25e7, analysis/paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, analysis/regret_compute.py fd4288700ffd9af74fe92911371935ae, analysis/reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, analysis/selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, analysis/task4_ceiling.py b6c823404ae81070a38f398e326753ca, analysis/task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5, analysis/warning_metrics.py fb52474862374e4eadc13f2890ac21cb.

Checks passed: the published gold reproduces the 16 NLP H-score and LogME rows of RESULTS.md 14.2; the 12.29 runs have the pinned manifest; every finished run has its rate, the determinism settings, the GPU type, library versions, 10 epochs and the data md5s of its 12.29 run.

#### Outcome 1: rankings at each rate against 5e-5 (three-seed means, seeds 42, 1, 2)

| setting | gold | top-1 | top-1 at 5e-5 | Kendall tau-b | Spearman | same top-1 | seed-noise tau-b | ranking changes |
|---|---|---|---|---|---|---|---|---|
| agnews cls | 1.5e-5 | roberta-base | roberta-base | +0.9048 | +0.9643 | yes | +0.7143 | no |
| agnews mean | 1.5e-5 | twitter-roberta-base | twitter-roberta-base | +0.9048 | +0.9643 | yes | +0.6190 | no |
| mnli cls | 1.5e-5 | roberta-base | roberta-base | +1.0000 | +1.0000 | yes | -0.0476 | no |
| mnli mean | 1.5e-5 | roberta-base | roberta-base | +0.9048 | +0.9643 | yes | +0.8095 | no |
| qnli cls | 1.5e-5 | roberta-base | twitter-roberta-base | +0.8095 | +0.8929 | no | +0.7143 | yes |
| qnli mean | 1.5e-5 | roberta-base | roberta-base | +0.8095 | +0.8929 | yes | +0.8095 | no |
| rte cls | 1.5e-5 | roberta-base | bert-base-uncased | -0.0476 | -0.1429 | no | +0.4286 | yes |
| rte mean | 1.5e-5 | roberta-base | roberta-base | +0.4286 | +0.5357 | yes | +0.2381 | no |
| airline cls | 1.5e-5 | twitter-roberta-base | twitter-roberta-base | +0.9048 | +0.9643 | yes | +0.7143 | no |
| airline mean | 1.5e-5 | twitter-roberta-base | twitter-roberta-base | +0.8095 | +0.9286 | yes | +0.8095 | no |
| agnews cls | 1.5e-4 | distilbert-base-uncased | roberta-base | +0.3904 | +0.5766 | no | +0.7143 | yes |
| agnews mean | 1.5e-4 | distilbert-base-uncased | twitter-roberta-base | -0.1502 | -0.2182 | no | +0.6190 | yes |
| mnli cls | 1.5e-4 | bert-base-uncased | roberta-base | -0.2928 | -0.4144 | no | -0.0476 | yes |
| mnli mean | 1.5e-4 | bert-base-uncased | roberta-base | -0.2381 | -0.3214 | no | +0.8095 | yes |
| qnli cls | 1.5e-4 | distilbert-base-uncased | twitter-roberta-base | -0.6831 | -0.7568 | no | +0.7143 | yes |
| qnli mean | 1.5e-4 | distilbert-base-uncased | roberta-base | -0.5143 | -0.5930 | no | +0.8095 | yes |
| rte cls | 1.5e-4 | biobert-v1.1 | bert-base-uncased | +0.6172 | +0.7783 | no | +0.4286 | yes |
| rte mean | 1.5e-4 | biobert-v1.1 | roberta-base | -0.0976 | -0.1802 | no | +0.2381 | yes |
| airline cls | 1.5e-4 | distilbert-base-uncased | twitter-roberta-base | +0.3944 | +0.5714 | no | +0.7143 | yes |
| airline mean | 1.5e-4 | distilbert-base-uncased | twitter-roberta-base | -0.0563 | -0.0197 | no | +0.8095 | yes |

- Ranking changes at 1.5e-5: 2 of 10 settings (qnli cls, rte cls); undetermined: none; not computed: none. By task: agnews 0 of 2, mnli 0 of 2, qnli 1 of 2, rte 1 of 2, airline 0 of 2. The two halves of the seed-noise reference have a different top-1 in 4 of 10 settings.
- Ranking changes at 1.5e-4: 10 of 10 settings (agnews cls, agnews mean, mnli cls, mnli mean, qnli cls, qnli mean, rte cls, rte mean, airline cls, airline mean); undetermined: none; not computed: none. By task: agnews 2 of 2, mnli 2 of 2, qnli 2 of 2, rte 2 of 2, airline 2 of 2. The two halves of the seed-noise reference have a different top-1 in 4 of 10 settings.

References at 5e-5. Seed noise: seeds 42, 1, 2 against 3, 4, 5. The two 12.29 columns are descriptive; the last compares seeds 42, 1, 2 of 12.29 with those of this campaign.

| setting | seed noise: tau-b | Spearman | same top-1 | 12.29 seed noise: tau-b | Spearman | same top-1 | 12.29 against this campaign: tau-b | Spearman | same top-1 |
|---|---|---|---|---|---|---|---|---|---|
| agnews cls | +0.7143 | +0.8571 | yes | +0.8783 | +0.9550 | no | +0.8095 | +0.8929 | yes |
| agnews mean | +0.6190 | +0.7500 | no | +0.6190 | +0.7857 | no | +0.9048 | +0.9643 | yes |
| mnli cls | -0.0476 | -0.2857 | no | +0.3333 | +0.2143 | no | +1.0000 | +1.0000 | yes |
| mnli mean | +0.8095 | +0.9286 | yes | +0.4286 | +0.2500 | no | +1.0000 | +1.0000 | yes |
| qnli cls | +0.7143 | +0.8571 | no | +0.6190 | +0.8214 | yes | +0.5238 | +0.6786 | no |
| qnli mean | +0.8095 | +0.9286 | yes | +0.6190 | +0.8214 | yes | +0.9048 | +0.9643 | yes |
| rte cls | +0.4286 | +0.4286 | yes | +0.3333 | +0.4286 | yes | +0.9048 | +0.9643 | yes |
| rte mean | +0.2381 | +0.3929 | no | +0.6190 | +0.7857 | yes | +0.8095 | +0.8929 | yes |
| airline cls | +0.7143 | +0.8571 | yes | +0.8095 | +0.8929 | yes | +0.9048 | +0.9643 | yes |
| airline mean | +0.8095 | +0.9286 | yes | +0.4286 | +0.4286 | yes | +0.6190 | +0.6429 | yes |

#### Outcome 2: tuned gold (rate chosen leave-one-seed-out) against 5e-5, seeds 42, 1, 2

| setting | gold | top-1 | top-1 at 5e-5 | Kendall tau-b | Spearman | same top-1 | seed-noise tau-b | ranking changes |
|---|---|---|---|---|---|---|---|---|
| agnews cls | tuned | roberta-base | roberta-base | +0.8095 | +0.9286 | yes | +0.7143 | no |
| agnews mean | tuned | twitter-roberta-base | twitter-roberta-base | +0.8095 | +0.8929 | yes | +0.6190 | no |
| mnli cls | tuned | roberta-base | roberta-base | +1.0000 | +1.0000 | yes | -0.0476 | no |
| mnli mean | tuned | roberta-base | roberta-base | +0.9048 | +0.9643 | yes | +0.8095 | no |
| qnli cls | tuned | roberta-base | twitter-roberta-base | +0.8095 | +0.8929 | no | +0.7143 | yes |
| qnli mean | tuned | roberta-base | roberta-base | +0.9048 | +0.9643 | yes | +0.8095 | no |
| rte cls | tuned | roberta-base | bert-base-uncased | +0.1429 | +0.0357 | no | +0.4286 | yes |
| rte mean | tuned | roberta-base | roberta-base | +0.5238 | +0.6786 | yes | +0.2381 | no |
| airline cls | tuned | twitter-roberta-base | twitter-roberta-base | +0.9048 | +0.9643 | yes | +0.7143 | no |
| airline mean | tuned | twitter-roberta-base | twitter-roberta-base | +0.8095 | +0.9286 | yes | +0.8095 | no |

- Ranking changes for the tuned gold: 2 of 10 settings (qnli cls, rte cls); undetermined: none; not computed: none. By task: agnews 0 of 2, mnli 0 of 2, qnli 1 of 2, rte 1 of 2, airline 0 of 2. The two halves of the seed-noise reference have a different top-1 in 4 of 10 settings.
- Leave-one-seed-out choices: 1.5e-5 178, 5e-5 32, 1.5e-4 0 (of 210).
- In-sample choices (highest three-seed mean): 1.5e-5 61, 5e-5 9, 1.5e-4 0 (of 70).

Means in points. The choices are for held-out seeds 42, 1, 2. On rte and airline every seed scores the same validation rows, so there the choice is in-sample with respect to rows.

| setting | encoder | 1.5e-5 | 5e-5 | 1.5e-4 | 5e-5, seeds 3, 4, 5 | tuned | choices | in-sample choice | choice rows |
|---|---|---|---|---|---|---|---|---|---|
| agnews cls | bert-base-uncased | 91.7500 | 91.6833 | 25.1500 | 91.7833 | 91.4167 | 5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | roberta-base | 92.4167 | 91.8667 | 32.3667 | 91.8000 | 92.4167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | distilbert-base-uncased | 91.8500 | 91.7500 | 88.2333 | 91.0000 | 91.6833 | 1.5e-5, 5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | Bio_ClinicalBERT | 89.9833 | 89.5500 | 25.2000 | 89.2333 | 88.9667 | 1.5e-5, 5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | biobert-v1.1 | 91.1167 | 91.0833 | 25.2000 | 90.0667 | 90.7833 | 5e-5, 5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | twitter-roberta-base | 92.1500 | 91.7333 | 25.5833 | 91.5167 | 92.1500 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | scibert_scivocab_uncased | 91.0667 | 90.0333 | 29.6333 | 89.8833 | 91.0667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | bert-base-uncased | 92.2833 | 91.5333 | 25.5833 | 91.7500 | 92.2833 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | roberta-base | 92.2333 | 91.3667 | 25.2500 | 92.2667 | 92.2333 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | distilbert-base-uncased | 91.5333 | 91.1667 | 89.1333 | 91.3167 | 91.0000 | 1.5e-5, 5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | Bio_ClinicalBERT | 89.5000 | 89.7000 | 25.5833 | 88.9333 | 89.3500 | 5e-5, 1.5e-5, 5e-5 | 5e-5 | drawn per seed |
| agnews mean | biobert-v1.1 | 90.6167 | 90.3333 | 25.2000 | 90.5500 | 90.6167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | twitter-roberta-base | 92.3667 | 92.0333 | 25.1500 | 91.2667 | 92.3667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | scibert_scivocab_uncased | 91.4167 | 89.8000 | 25.2000 | 89.3500 | 91.4167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | bert-base-uncased | 73.2667 | 71.9500 | 62.8167 | 71.3833 | 73.2667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | roberta-base | 80.8667 | 78.8167 | 34.1000 | 62.6000 | 80.8667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | distilbert-base-uncased | 66.1833 | 66.3500 | 56.4500 | 65.1833 | 65.7833 | 1.5e-5, 5e-5, 1.5e-5 | 5e-5 | drawn per seed |
| mnli cls | Bio_ClinicalBERT | 68.3667 | 67.4667 | 50.5167 | 68.3500 | 68.3667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | biobert-v1.1 | 72.5667 | 71.2500 | 61.9000 | 70.2667 | 72.5667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | twitter-roberta-base | 78.3500 | 77.2833 | 34.1000 | 61.7000 | 78.3500 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | scibert_scivocab_uncased | 69.8667 | 68.8667 | 41.6167 | 67.4000 | 69.8667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | bert-base-uncased | 71.1167 | 70.5167 | 61.6833 | 70.8500 | 71.1167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | roberta-base | 80.8167 | 77.6167 | 34.9833 | 77.4500 | 80.8167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | distilbert-base-uncased | 66.2167 | 65.7333 | 60.1333 | 66.4000 | 66.2167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | Bio_ClinicalBERT | 67.7000 | 67.4167 | 43.5000 | 68.2167 | 67.2667 | 1.5e-5, 5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | biobert-v1.1 | 72.7333 | 70.1667 | 41.7667 | 71.1000 | 72.7333 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | twitter-roberta-base | 78.5500 | 77.5167 | 34.1167 | 76.8167 | 78.5500 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | scibert_scivocab_uncased | 70.2167 | 68.2333 | 32.8333 | 68.0833 | 70.2167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | bert-base-uncased | 85.8167 | 84.8667 | 66.0333 | 85.9833 | 85.8167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | roberta-base | 88.2667 | 84.0333 | 49.4000 | 86.6000 | 88.2667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | distilbert-base-uncased | 80.8833 | 80.2333 | 73.8000 | 81.1667 | 79.9000 | 1.5e-5, 1.5e-5, 5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | Bio_ClinicalBERT | 82.3167 | 81.5500 | 66.1500 | 82.2333 | 82.3167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | biobert-v1.1 | 85.7333 | 83.5333 | 49.4333 | 84.5833 | 85.7333 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | twitter-roberta-base | 86.2000 | 85.4833 | 49.4000 | 85.5000 | 86.2000 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | scibert_scivocab_uncased | 83.5833 | 82.3833 | 50.1000 | 82.9333 | 83.5833 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | bert-base-uncased | 85.6833 | 83.7000 | 58.5667 | 85.2333 | 85.6833 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | roberta-base | 88.0667 | 85.7833 | 49.4000 | 87.2833 | 88.0667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | distilbert-base-uncased | 81.3667 | 79.8000 | 64.0667 | 80.8167 | 81.3667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | Bio_ClinicalBERT | 81.1000 | 81.5833 | 58.6667 | 81.5000 | 81.5833 | 5e-5, 5e-5, 5e-5 | 5e-5 | drawn per seed |
| qnli mean | biobert-v1.1 | 85.4000 | 82.6333 | 50.1000 | 83.4667 | 85.4000 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | twitter-roberta-base | 87.5000 | 85.4833 | 49.4000 | 84.9333 | 87.5000 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | scibert_scivocab_uncased | 82.1167 | 81.0500 | 49.4000 | 82.3667 | 80.8500 | 1.5e-5, 1.5e-5, 5e-5 | 1.5e-5 | drawn per seed |
| rte cls | bert-base-uncased | 64.5006 | 69.4344 | 57.2804 | 67.1480 | 69.4344 | 5e-5, 5e-5, 5e-5 | 5e-5 | in-sample |
| rte cls | roberta-base | 76.7750 | 56.3177 | 52.7076 | 66.9073 | 76.7750 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte cls | distilbert-base-uncased | 61.2515 | 58.6041 | 52.5872 | 60.2888 | 61.2515 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte cls | Bio_ClinicalBERT | 62.3345 | 62.8159 | 54.2720 | 61.8532 | 61.7329 | 5e-5, 1.5e-5, 5e-5 | 5e-5 | in-sample |
| rte cls | biobert-v1.1 | 64.3803 | 64.7413 | 58.9651 | 65.8243 | 64.0193 | 5e-5, 1.5e-5, 5e-5 | 5e-5 | in-sample |
| rte cls | twitter-roberta-base | 67.1480 | 60.7702 | 52.7076 | 59.5668 | 67.1480 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte cls | scibert_scivocab_uncased | 61.4922 | 63.2972 | 52.7076 | 64.1396 | 63.2972 | 5e-5, 5e-5, 5e-5 | 5e-5 | in-sample |
| rte mean | bert-base-uncased | 61.3718 | 63.0566 | 53.7906 | 62.5752 | 63.0566 | 5e-5, 5e-5, 5e-5 | 5e-5 | in-sample |
| rte mean | roberta-base | 75.4513 | 68.7124 | 52.7076 | 62.4549 | 75.4513 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte mean | distilbert-base-uncased | 60.8905 | 60.7702 | 52.3466 | 58.8448 | 59.8075 | 5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte mean | Bio_ClinicalBERT | 61.7329 | 60.4091 | 54.1516 | 59.8075 | 61.7329 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte mean | biobert-v1.1 | 63.4176 | 62.2142 | 57.6414 | 62.9362 | 61.6125 | 1.5e-5, 1.5e-5, 5e-5 | 1.5e-5 | in-sample |
| rte mean | twitter-roberta-base | 68.2310 | 62.3345 | 52.7076 | 58.7244 | 68.2310 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte mean | scibert_scivocab_uncased | 64.8616 | 61.4922 | 55.3550 | 61.4922 | 64.8616 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | bert-base-uncased | 85.0182 | 84.4490 | 68.6931 | 83.5383 | 85.0182 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | roberta-base | 84.8588 | 84.3124 | 62.5000 | 83.6521 | 84.8588 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | distilbert-base-uncased | 84.5628 | 83.7659 | 80.0091 | 82.5820 | 84.5628 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | Bio_ClinicalBERT | 82.8324 | 81.8761 | 62.5000 | 80.9426 | 82.8324 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | biobert-v1.1 | 81.3980 | 81.4435 | 62.5000 | 81.9444 | 80.9426 | 5e-5, 1.5e-5, 1.5e-5 | 5e-5 | in-sample |
| airline cls | twitter-roberta-base | 86.0428 | 84.6767 | 68.0100 | 84.9044 | 86.0428 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | scibert_scivocab_uncased | 81.9444 | 81.2842 | 62.5000 | 81.5801 | 81.9444 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | bert-base-uncased | 84.1985 | 84.0164 | 66.5756 | 83.8115 | 84.1985 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | roberta-base | 85.4736 | 83.7659 | 62.5000 | 84.5856 | 85.4736 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | distilbert-base-uncased | 83.9936 | 83.3333 | 80.3962 | 83.2423 | 83.9936 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | Bio_ClinicalBERT | 83.1967 | 82.8097 | 62.5000 | 82.1949 | 82.5820 | 5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | biobert-v1.1 | 81.7851 | 81.1931 | 62.5000 | 80.7377 | 81.7851 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | twitter-roberta-base | 85.8379 | 84.4035 | 62.5000 | 84.6767 | 85.8379 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | scibert_scivocab_uncased | 81.8534 | 80.9654 | 63.4335 | 81.4663 | 81.8534 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |

#### Outcome 3: Paper B NLP headline numbers with the gold replaced

Each cell: value [95% equal-tail cluster-bootstrap interval over tasks]; leave-one-task-out range. Regret in points. (c) against (b) isolates the rate; (b) against (a) is the protocol difference (sample size, epochs, schedule, validation rows, seeds), not the rate.

| gold | estimator | quantity | count | value | interval | settings | rankings |
|---|---|---|---|---|---|---|---|
| (a) published | hscore | rho_tuned |  | +0.3429 [+0.1655, +0.6286]; +0.2098 to +0.3973 | excludes zero | 10 of 10 | 30 of 30 |
| (a) published | hscore | top1 | 10/30 | 0.3333 [0.0333, 0.7000]; 0.1667 to 0.4167 |  | 10 of 10 | 30 of 30 |
| (a) published | hscore | regret |  | 2.70 [1.04, 4.15]; 2.16 to 3.37 |  | 10 of 10 | 30 of 30 |
| (a) published | hscore | gap_frozen_minus_tuned |  | +0.4583 [+0.2429, +0.6655]; +0.3720 to +0.5551 | excludes zero | 10 of 10 | 30 of 30 |
| (a) published | logme | rho_tuned |  | +0.3405 [+0.1643, +0.6083]; +0.2068 to +0.3988 | excludes zero | 10 of 10 | 30 of 30 |
| (a) published | logme | top1 | 13/30 | 0.4333 [0.1000, 0.7667]; 0.2917 to 0.5417 |  | 10 of 10 | 30 of 30 |
| (a) published | logme | regret |  | 2.46 [0.68, 4.37]; 1.63 to 3.07 |  | 10 of 10 | 30 of 30 |
| (a) published | logme | gap_frozen_minus_tuned |  | +0.4440 [+0.2524, +0.5643]; +0.4092 to +0.5372 | excludes zero | 10 of 10 | 30 of 30 |
| (b) 5e-5 | hscore | rho_tuned |  | +0.5024 [+0.2774, +0.7274]; +0.4271 to +0.5848 | excludes zero | 10 of 10 | 30 of 30 |
| (b) 5e-5 | hscore | top1 | 7/30 | 0.2333 [0.0000, 0.6333]; 0.0417 to 0.2917 |  | 10 of 10 | 30 of 30 |
| (b) 5e-5 | hscore | regret |  | 3.72 [0.67, 6.89]; 2.30 to 4.65 |  | 10 of 10 | 30 of 30 |
| (b) 5e-5 | hscore | gap_frozen_minus_tuned |  | +0.2988 [+0.1774, +0.4262]; +0.2381 to +0.3378 | excludes zero | 10 of 10 | 30 of 30 |
| (b) 5e-5 | logme | rho_tuned |  | +0.5345 [+0.2690, +0.7595]; +0.4673 to +0.6488 | excludes zero | 10 of 10 | 30 of 30 |
| (b) 5e-5 | logme | top1 | 9/30 | 0.3000 [0.0000, 0.7000]; 0.1250 to 0.3750 |  | 10 of 10 | 30 of 30 |
| (b) 5e-5 | logme | regret |  | 2.57 [0.60, 5.10]; 1.33 to 3.21 |  | 10 of 10 | 30 of 30 |
| (b) 5e-5 | logme | gap_frozen_minus_tuned |  | +0.2500 [+0.0714, +0.4667]; +0.1592 to +0.3125 | excludes zero | 10 of 10 | 30 of 30 |
| (c) tuned | hscore | rho_tuned |  | +0.5012 [+0.2321, +0.7702]; +0.4077 to +0.6071 | excludes zero | 10 of 10 | 30 of 30 |
| (c) tuned | hscore | top1 | 10/30 | 0.3333 [0.0333, 0.7000]; 0.1667 to 0.4167 |  | 10 of 10 | 30 of 30 |
| (c) tuned | hscore | regret |  | 3.17 [0.60, 5.74]; 2.25 to 3.96 |  | 10 of 10 | 30 of 30 |
| (c) tuned | hscore | gap_frozen_minus_tuned |  | +0.3000 [+0.1369, +0.4726]; +0.2158 to +0.3571 | excludes zero | 10 of 10 | 30 of 30 |
| (c) tuned | logme | rho_tuned |  | +0.4774 [+0.2143, +0.7321]; +0.3780 to +0.6027 | excludes zero | 10 of 10 | 30 of 30 |
| (c) tuned | logme | top1 | 9/30 | 0.3000 [0.0000, 0.7000]; 0.1250 to 0.3750 |  | 10 of 10 | 30 of 30 |
| (c) tuned | logme | regret |  | 3.56 [0.78, 6.35]; 2.40 to 4.45 |  | 10 of 10 | 30 of 30 |
| (c) tuned | logme | gap_frozen_minus_tuned |  | +0.3071 [+0.1417, +0.5131]; +0.2054 to +0.3661 | excludes zero | 10 of 10 | 30 of 30 |

Gap rule, over the settings complete under both (b) and (c). Difference: (c) minus (b) per ranking.

| estimator | settings | gap (b) | interval | gap (c) | interval | (c) minus (b) | interval |
|---|---|---|---|---|---|---|---|
| hscore | 10 of 10 | +0.2988 [+0.1774, +0.4262]; +0.2381 to +0.3378 | excludes zero | +0.3000 [+0.1369, +0.4726]; +0.2158 to +0.3571 | excludes zero | +0.0012 [-0.0464, +0.0500]; -0.0223 to +0.0193 | spans zero: inconclusive |
| logme | 10 of 10 | +0.2500 [+0.0714, +0.4667]; +0.1592 to +0.3125 | excludes zero | +0.3071 [+0.1417, +0.5131]; +0.2054 to +0.3661 | excludes zero | +0.0571 [-0.0310, +0.1524]; +0.0134 to +0.0893 | spans zero: inconclusive |

- Gap rule (H-score): the gap holds on our fine-tunes at the fixed and at the tuned rate. The published gold's own recipe stays untested.

- Exact ties at the top of (b) (judge() breaks them by model name): none.
- Exact ties at the top of (c) (judge() breaks them by model name): none.

Bridge: run-based rankings against the published fine-tuned ranking.

| setting | (b): tau-b | Spearman | same top-1 | (c): tau-b | Spearman | same top-1 |
|---|---|---|---|---|---|---|
| agnews cls | +0.2381 | +0.2857 | no | +0.0476 | +0.0357 | no |
| agnews mean | +0.2381 | +0.3929 | no | +0.0476 | +0.1429 | no |
| mnli cls | +0.8095 | +0.8929 | yes | +0.8095 | +0.8929 | yes |
| mnli mean | +0.9048 | +0.9643 | yes | +0.8095 | +0.9286 | yes |
| qnli cls | +0.6190 | +0.7857 | no | +0.8095 | +0.9286 | yes |
| qnli mean | +0.7143 | +0.8571 | yes | +0.6190 | +0.8214 | yes |
| rte cls | -0.2381 | -0.2500 | no | +0.4286 | +0.6429 | yes |
| rte mean | +0.6190 | +0.7857 | yes | +0.9048 | +0.9643 | yes |
| airline cls | +0.8095 | +0.9286 | yes | +0.9048 | +0.9643 | yes |
| airline mean | +0.9048 | +0.9643 | yes | +0.9048 | +0.9643 | yes |

#### Outcome 4: run health

Collapsed runs (validation accuracy after epoch 10 at or below val_majority) of the finished runs. They stay in every outcome.

| setting | 1.5e-5, seeds 42, 1, 2 | 5e-5, seeds 42, 1, 2 | 1.5e-4, seeds 42, 1, 2 | 5e-5, seeds 3, 4, 5 |
|---|---|---|---|---|
| agnews cls | 0 of 21 | 0 of 21 | 16 of 21 | 0 of 21 |
| agnews mean | 0 of 21 | 0 of 21 | 18 of 21 | 0 of 21 |
| mnli cls | 0 of 21 | 0 of 21 | 9 of 21 | 2 of 21 |
| mnli mean | 0 of 21 | 0 of 21 | 13 of 21 | 0 of 21 |
| qnli cls | 0 of 21 | 0 of 21 | 14 of 21 | 0 of 21 |
| qnli mean | 0 of 21 | 0 of 21 | 17 of 21 | 0 of 21 |
| rte cls | 0 of 21 | 2 of 21 | 13 of 21 | 2 of 21 |
| rte mean | 0 of 21 | 0 of 21 | 12 of 21 | 2 of 21 |
| airline cls | 0 of 21 | 0 of 21 | 16 of 21 | 0 of 21 |
| airline mean | 0 of 21 | 0 of 21 | 16 of 21 | 0 of 21 |
| all | 0 of 210 | 2 of 210 | 144 of 210 | 6 of 210 |

- Failed runs at 1.5e-5: 0.
- Failed runs at 5e-5: 0.
- Failed runs at 1.5e-4: 0.
- Finished runs with an earlier script error: b9_lr1.5e-5/rte/cardiffnlp__twitter-roberta-base_mean_s42.json (b9_lr1.5e-5_rte_cardiffnlp__twitter-roberta-base_mean_s42-1-2.sbatch_12900972.log: OSError: [Errno 116] Stale file handle); b9_lr5e-5/rte/dmis-lab__biobert-v1.1_cls_s2.json (b9_lr5e-5_rte_dmis-lab__biobert-v1.1_cls_s42-1-2.sbatch_12921274.log: OSError: [Errno 116] Stale file handle).
- GPU time of the finished runs: 103.65 hours.

Files: nlp_lr_sweep_values.tsv 5378abdb25a8c498b45492f9e25b5e51

Definitions in analysis/paperB_b9_nlp_lr_sweep.py: the value of a run is its validation accuracy
after epoch 10 in points, an exact fraction of its validation rows (value(), line 78); a ranking
changes when the top-1 set differs from the 5e-5 one or Kendall tau-b falls below the setting's
seed-noise tau-b (change(), line 152; changes(), analysis/paperB_c4_lr_sweep.py line 163); the tuned
rate of a seed is the best on the other two seeds, ties to 5e-5, then 1.5e-5 (tune(), line 167;
choose(), line 162); the gap rule is gap_reading(), line 331; a run is collapsed at or below its
majority-class accuracy (collapsed(), line 85) and stays in every outcome. Limits: a run-based gold
(10,000-example sample, all 2,490 examples on rte, 10 epochs, a constant rate, no warmup, 3 seeds),
not the published one, whose own recipe stays untested; validation rows only, and on rte and airline
every seed scores the same rows, so there the rate choice is in-sample with respect to rows, while
on the other tasks the validation draws of the seeds overlap in part; the seed-noise reference
changes samples and validation rows that the rate comparison shares (rte keeps its sample, rte and
airline their rows), which makes 'no change' easier, and the top-1 part of the rule has no noise
allowance, which makes 'change' easier; the fine-tunes and the estimator scores share training
samples at seeds 42, 1, 2; one grid and one optimizer; 5 task clusters. How the result enters Paper
B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24: each quote is one line, once in RESULTS.md outside the E3
tables and inside its section) for this section and for the two Paper B follow-ups recorded since
14.24:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.25 | outcomes 1 to 4 on the new runs | pre-specified (amendment 1 after the campaign started, before any of its results was read) | yes | "class: pre-specified; the references built from the 12.29 runs are descriptive." |
| 14.25 | references built from the 12.29 runs | descriptive | no | "class: pre-specified; the references built from the 12.29 runs are descriptive." |
| 15.18 | O1 and O2 | pre-specified | yes | "Evidence class: pre-specified (O3 to O5 descriptive)." |
| 15.18 | O3 to O5 | descriptive | no | "#### O3 (descriptive): paired difference on the other view and gold" |
| 15.19 | recomputed numbers and the reading per table | pre-specified (read-outs descriptive) | yes | "##### Against 12.3 (pretrained and practical views)" |
| 15.19 | order change per ranking | descriptive | no | "The top candidate is the same in 21" |

_Read: by the design's rule the fine-tuned ranking changes on 2 of 10 settings at 1.5e-5 (qnli cls,
rte cls), on 10 of 10 at 1.5e-4, and on the same 2 of 10 when each encoder's rate is tuned. In both
of those settings the top-1 encoder changes. On qnli cls only the top-1 part of the rule fires
(tau-b +0.8095 at 1.5e-5 and tuned, against +0.7143 for the seed reference), and the two halves of
the 5e-5 runs differ in top-1 there too, as they do in 4 of 10 settings; so by top-1 and tau-b this
change is no larger than the one between the two halves, which also differ in training sample and
validation rows. On rte cls both parts fire (tau-b -0.0476 at 1.5e-5 and +0.1429 tuned, against
+0.4286). roberta-base is last there at 5e-5 (56.3177 points; its seeds 42 and 1 are the 2 collapsed
runs of the 5e-5 column, by the collapsed column of the values file) and first at 1.5e-5 (76.7750);
this describes one encoder, not the whole change. The seed reference makes 'no change' easy to
reach: seeds 3, 4, 5 hold 6 more collapsed runs, 2 each on mnli cls, rte cls and rte mean, the three
settings with the lowest references (-0.0476, +0.4286, +0.2381). On mnli cls the ranking is
identical at 1.5e-5 and tuned (+1.0000), so nothing rests on the reference there; on rte mean
(+0.4286 at 1.5e-5, +0.5238 tuned) no change is weak evidence. At 1.5e-4, 144 of 210 runs end at or
below their majority-class accuracy, against 0 of 210 at 1.5e-5 and 2 of 210 at 5e-5 on the same
seeds, so the rankings at 1.5e-4 reflect in large part which encoders still train at that rate. The
leave-one-seed-out choice is 1.5e-5 in 178 of 210 cases, 5e-5 in 32 and 1.5e-4 in 0; the lower edge
of the grid is chosen most, so the best rate may lie below it. On rte and airline, rte cls included,
that choice is in-sample with respect to rows. The H-score gap (frozen minus fine-tuned rank
correlation) is +0.2988 [+0.1774, +0.4262] on our 5e-5 runs and +0.3000 [+0.1369, +0.4726] at the
tuned rate. Both intervals exclude zero, so by the gap rule the gap holds on our fine-tunes at the
fixed and at the tuned rate. Tuned minus fixed is +0.0012 [-0.0464, +0.0500]: the interval spans
zero, inconclusive, which is not evidence that the rate has no effect. For LogME, which the gap rule
does not cover, the gaps are +0.2500 [+0.0714, +0.4667] and +0.3071 [+0.1417, +0.5131], and the
difference is +0.0571 [-0.0310, +0.1524], also inconclusive. The best encoder is picked in 7/30
rankings at 5e-5 and 10/30 tuned by H-score and in 9/30 and 9/30 by LogME; regret is 3.72 [0.67,
6.89] and 3.17 [0.60, 5.74] points for H-score and 2.57 [0.60, 5.10] and 3.56 [0.78, 6.35] for
LogME; no interval was computed for these differences. Both H-score gaps are below the +0.4583
[+0.2429, +0.6655] on the published gold in value. The 5e-5 runs differ from that gold in protocol
(sample size, epochs, schedule, validation rows, seeds) and the tuned gold in protocol and rate; no
interval was computed for either difference. Descriptively, the top-1 encoder is the published one
in 6 of 10 settings at 5e-5 and in all but 2 of 10 (agnews cls, agnews mean) when tuned. The
published gold's own recipe stays untested._

### 14.26 D1. Practical significance on the run-based NLP golds of 14.25

Task: Prof. Hazra (task list of 2026-11-30, Paper B, section D): the D scripts rerun on new results
as they arrive. This section applies D1 (the size of each failure against seed noise) to the two
run-based NLP golds of 14.25: (b), the three-seed means at 5e-5, and (c), the tuned gold, whose rate
is chosen leave-one-seed-out. 14.1 did it on knowledge tracing and, for NLP, on the published gold,
and 14.20 on the results of 14.11, 14.14 and 14.16. D2 for these golds is in 14.25; D3 to D5 are not
rerun (the amendment gives the reasons). Design: docs/paperB_stats_design.md with
docs/paperB_stats_amendment_b9.md (commit 7566963, 2026-12-25), written after 14.25 was recorded and
committed before analysis/paperB_stats_b9.py and its tests (commit 94e43f2, 2026-12-25). Before that
commit the script ran on synthetic fixtures only, apart from a test that reads the recorded rows of
14.1 and 14.25 in RESULTS.md; it was then run on the Mac, once, on md5-verified copies of the
inputs. Evidence class: descriptive, a fixed procedure on recorded results, except the counts marked
post hoc.

Files (md5): docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9,
docs/paperB_stats_amendment_b5.md 2922c7778dbafd46abbd4652ceafbd1b,
docs/paperB_stats_amendment_b9.md dd8652729f7474a0eedfda0563bf4206, analysis/paperB_stats_b9.py
97d489dc473349c5d55e04ed43124160, tests/test_paperB_stats_b9.py e85b8aea4e86fb7160474a7a4c90e8c5,
analysis/paperB_stats_new.py 996127d97961d2065f16060c79bf3772, analysis/paperB_b9_nlp_lr_sweep.py
d121f2228f6481774051c6a1d8ab4819, analysis/task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5,
analysis/intervals.py 967f98569941d0c66223244dd6698543, nlp_lr_sweep_values.tsv
5378abdb25a8c498b45492f9e25b5e51, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e,
nlp_lr_sweep_d1_failures.tsv 485ae6a57b4d84ad6844169923d0b343, report nlp_lr_sweep_d1.md
ab9aec26342eb6fa6d75a1e99d4581d7.

Recorded line this concerns, quoted (section in brackets):

- (14.25) "- Leave-one-seed-out choices: 1.5e-5 178, 5e-5 32, 1.5e-4 0 (of 210)."

Report by analysis/paperB_stats_b9.py, headings lowered, the title to ####:

#### Paper B D1 on the NLP learning-rate sweep (docs/paperB_stats_amendment_b9.md)

120 rankings: 2 golds x 2 estimators x 10 settings x estimator seeds 42, 1, 2. Values: validation accuracy after epoch 10 in points. Intervals: 20000 resamples of the 5 tasks, random.Random(0), equal-tail 95%. Descriptive: every number derives from recorded results.

Inputs and code (md5): nlp_lr_sweep_values.tsv 5378abdb25a8c498b45492f9e25b5e51, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, docs/paperB_b9_c4_nlp_design.md 35ca007b1b544d3b98ec78fb042f857d, scripts/task4_early_ft.py 9c87a401c955fc90aca772e5c17cbf08, scripts/task4_early_ft_det.py 9a6487a5ec294ea2b50b77b6d471fa73, scripts/task4_extract.py ba2d74375ac4e58924838e11bb457b4e, src/rounding.py e1e87995288c37c6fe896e7fc2b28085, tools/compare_ft_epochs.py 16fbc8a6b27de3bec529729e1dec032e, tools/ft_rerun_gap.py efcf95e7f1350328ae1edbc62eeb0f94, tools/ft_rerun_gap_s2.py a4ab591f3c8549dfcf6e22d87967adaf, analysis/build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314, analysis/evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, analysis/finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/inventory_runs.py f8db80af74487c9aafe8890bdf2149fc, analysis/lodo_regime.py 0ad19e0fe300e5abf29e205df9d529bf, analysis/nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840, analysis/paired_bootstrap_objective.py c5949e51867c7a6f0450bc52f46a1338, analysis/paperB_b9_pilot_gate.py 75177c820d9771bd72544721280d6895, analysis/paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, analysis/paperB_c4_lr_sweep.py 9ad747fb86114845430d3eaa5eac25e7, analysis/paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, analysis/regret_compute.py fd4288700ffd9af74fe92911371935ae, analysis/reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, analysis/selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, analysis/task4_ceiling.py b6c823404ae81070a38f398e326753ca, analysis/task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5, analysis/warning_metrics.py fb52474862374e4eadc13f2890ac21cb, docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9, docs/paperB_stats_amendment_b5.md 2922c7778dbafd46abbd4652ceafbd1b, docs/paperB_stats_amendment_b9.md dd8652729f7474a0eedfda0563bf4206, analysis/paperB_b9_nlp_lr_sweep.py d121f2228f6481774051c6a1d8ab4819, analysis/paperB_stats_new.py 996127d97961d2065f16060c79bf3772.

Checks passed: 840 finished runs, one per run of the grid; the leave-one-seed-out choices are those of 14.25 (1.5e-5 178, 5e-5 32, 1.5e-4 0 (of 210)); the four mean regrets with interval and range equal 14.25.

#### D1. Practical significance of each failure (NLP, run-based golds)

Ratio: regret over the pooled seed SD of the pick and the best (3 seeds, accuracy points); also the SD of the per-seed paired differences and the seeds on which the best beats the pick. tied: regret at most 0.1 points. collapsed: a run behind the pick or the best ends at or below its majority class.

| gold | estimator | setting | seed | pick | best | regret | seed SD | ratio | paired SD | ratio | best ahead | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (b) 5e-5 | hscore | agnews cls | 42 | twitter-roberta-base | roberta-base | 0.13 | 0.66 | 0.20 | 0.85 | 0.16 | 2/3 |  |
| (b) 5e-5 | hscore | agnews cls | 1 | twitter-roberta-base | roberta-base | 0.13 | 0.66 | 0.20 | 0.85 | 0.16 | 2/3 |  |
| (b) 5e-5 | hscore | agnews cls | 2 | twitter-roberta-base | roberta-base | 0.13 | 0.66 | 0.20 | 0.85 | 0.16 | 2/3 |  |
| (b) 5e-5 | hscore | agnews mean | 42 | roberta-base | twitter-roberta-base | 0.67 | 0.44 | 1.53 | 0.68 | 0.98 | 3/3 |  |
| (b) 5e-5 | hscore | agnews mean | 1 | roberta-base | twitter-roberta-base | 0.67 | 0.44 | 1.53 | 0.68 | 0.98 | 3/3 |  |
| (b) 5e-5 | hscore | agnews mean | 2 | roberta-base | twitter-roberta-base | 0.67 | 0.44 | 1.53 | 0.68 | 0.98 | 3/3 |  |
| (b) 5e-5 | hscore | mnli cls | 42 | biobert-v1.1 | roberta-base | 7.57 | 1.01 | 7.46 | 0.93 | 8.18 | 3/3 |  |
| (b) 5e-5 | hscore | mnli cls | 1 | biobert-v1.1 | roberta-base | 7.57 | 1.01 | 7.46 | 0.93 | 8.18 | 3/3 |  |
| (b) 5e-5 | hscore | mnli cls | 2 | biobert-v1.1 | roberta-base | 7.57 | 1.01 | 7.46 | 0.93 | 8.18 | 3/3 |  |
| (b) 5e-5 | hscore | mnli mean | 42 | biobert-v1.1 | roberta-base | 7.45 | 0.68 | 11.00 | 0.98 | 7.56 | 3/3 |  |
| (b) 5e-5 | hscore | mnli mean | 1 | biobert-v1.1 | roberta-base | 7.45 | 0.68 | 11.00 | 0.98 | 7.56 | 3/3 |  |
| (b) 5e-5 | hscore | qnli cls | 42 | biobert-v1.1 | twitter-roberta-base | 1.95 | 1.21 | 1.62 | 1.96 | 1.00 | 2/3 |  |
| (b) 5e-5 | hscore | qnli cls | 1 | biobert-v1.1 | twitter-roberta-base | 1.95 | 1.21 | 1.62 | 1.96 | 1.00 | 2/3 |  |
| (b) 5e-5 | hscore | qnli cls | 2 | biobert-v1.1 | twitter-roberta-base | 1.95 | 1.21 | 1.62 | 1.96 | 1.00 | 2/3 |  |
| (b) 5e-5 | hscore | qnli mean | 42 | biobert-v1.1 | roberta-base | 3.15 | 1.15 | 2.75 | 1.04 | 3.03 | 3/3 |  |
| (b) 5e-5 | hscore | qnli mean | 1 | biobert-v1.1 | roberta-base | 3.15 | 1.15 | 2.75 | 1.04 | 3.03 | 3/3 |  |
| (b) 5e-5 | hscore | qnli mean | 2 | biobert-v1.1 | roberta-base | 3.15 | 1.15 | 2.75 | 1.04 | 3.03 | 3/3 |  |
| (b) 5e-5 | hscore | rte cls | 42 | roberta-base | bert-base-uncased | 13.12 | 4.82 | 2.72 | 7.96 | 1.65 | 3/3 | collapsed |
| (b) 5e-5 | hscore | rte cls | 1 | roberta-base | bert-base-uncased | 13.12 | 4.82 | 2.72 | 7.96 | 1.65 | 3/3 | collapsed |
| (b) 5e-5 | hscore | rte cls | 2 | roberta-base | bert-base-uncased | 13.12 | 4.82 | 2.72 | 7.96 | 1.65 | 3/3 | collapsed |
| (b) 5e-5 | hscore | rte mean | 42 | bert-base-uncased | roberta-base | 5.66 | 2.65 | 2.14 | 4.98 | 1.14 | 2/3 |  |
| (b) 5e-5 | hscore | rte mean | 1 | bert-base-uncased | roberta-base | 5.66 | 2.65 | 2.14 | 4.98 | 1.14 | 2/3 |  |
| (b) 5e-5 | hscore | rte mean | 2 | bert-base-uncased | roberta-base | 5.66 | 2.65 | 2.14 | 4.98 | 1.14 | 2/3 |  |
| (b) 5e-5 | logme | agnews cls | 42 | distilbert-base-uncased | roberta-base | 0.12 | 0.57 | 0.20 | 0.74 | 0.16 | 2/3 |  |
| (b) 5e-5 | logme | agnews cls | 1 | distilbert-base-uncased | roberta-base | 0.12 | 0.57 | 0.20 | 0.74 | 0.16 | 2/3 |  |
| (b) 5e-5 | logme | agnews cls | 2 | distilbert-base-uncased | roberta-base | 0.12 | 0.57 | 0.20 | 0.74 | 0.16 | 2/3 |  |
| (b) 5e-5 | logme | agnews mean | 42 | roberta-base | twitter-roberta-base | 0.67 | 0.44 | 1.53 | 0.68 | 0.98 | 3/3 |  |
| (b) 5e-5 | logme | agnews mean | 1 | roberta-base | twitter-roberta-base | 0.67 | 0.44 | 1.53 | 0.68 | 0.98 | 3/3 |  |
| (b) 5e-5 | logme | agnews mean | 2 | distilbert-base-uncased | twitter-roberta-base | 0.87 | 0.75 | 1.15 | 0.55 | 1.57 | 3/3 |  |
| (b) 5e-5 | logme | mnli cls | 42 | biobert-v1.1 | roberta-base | 7.57 | 1.01 | 7.46 | 0.93 | 8.18 | 3/3 |  |
| (b) 5e-5 | logme | mnli cls | 1 | biobert-v1.1 | roberta-base | 7.57 | 1.01 | 7.46 | 0.93 | 8.18 | 3/3 |  |
| (b) 5e-5 | logme | mnli cls | 2 | biobert-v1.1 | roberta-base | 7.57 | 1.01 | 7.46 | 0.93 | 8.18 | 3/3 |  |
| (b) 5e-5 | logme | mnli mean | 42 | biobert-v1.1 | roberta-base | 7.45 | 0.68 | 11.00 | 0.98 | 7.56 | 3/3 |  |
| (b) 5e-5 | logme | mnli mean | 1 | biobert-v1.1 | roberta-base | 7.45 | 0.68 | 11.00 | 0.98 | 7.56 | 3/3 |  |
| (b) 5e-5 | logme | mnli mean | 2 | biobert-v1.1 | roberta-base | 7.45 | 0.68 | 11.00 | 0.98 | 7.56 | 3/3 |  |
| (b) 5e-5 | logme | qnli cls | 42 | biobert-v1.1 | twitter-roberta-base | 1.95 | 1.21 | 1.62 | 1.96 | 1.00 | 2/3 |  |
| (b) 5e-5 | logme | qnli cls | 1 | biobert-v1.1 | twitter-roberta-base | 1.95 | 1.21 | 1.62 | 1.96 | 1.00 | 2/3 |  |
| (b) 5e-5 | logme | qnli cls | 2 | biobert-v1.1 | twitter-roberta-base | 1.95 | 1.21 | 1.62 | 1.96 | 1.00 | 2/3 |  |
| (b) 5e-5 | logme | qnli mean | 42 | biobert-v1.1 | roberta-base | 3.15 | 1.15 | 2.75 | 1.04 | 3.03 | 3/3 |  |
| (b) 5e-5 | logme | qnli mean | 1 | biobert-v1.1 | roberta-base | 3.15 | 1.15 | 2.75 | 1.04 | 3.03 | 3/3 |  |
| (b) 5e-5 | logme | qnli mean | 2 | biobert-v1.1 | roberta-base | 3.15 | 1.15 | 2.75 | 1.04 | 3.03 | 3/3 |  |
| (b) 5e-5 | logme | rte cls | 42 | biobert-v1.1 | bert-base-uncased | 4.69 | 1.94 | 2.42 | 2.53 | 1.86 | 3/3 |  |
| (b) 5e-5 | logme | rte cls | 1 | biobert-v1.1 | bert-base-uncased | 4.69 | 1.94 | 2.42 | 2.53 | 1.86 | 3/3 |  |
| (b) 5e-5 | logme | rte cls | 2 | biobert-v1.1 | bert-base-uncased | 4.69 | 1.94 | 2.42 | 2.53 | 1.86 | 3/3 |  |
| (c) tuned | hscore | agnews cls | 42 | twitter-roberta-base | roberta-base | 0.27 | 1.12 | 0.24 | 0.80 | 0.33 | 2/3 |  |
| (c) tuned | hscore | agnews cls | 1 | twitter-roberta-base | roberta-base | 0.27 | 1.12 | 0.24 | 0.80 | 0.33 | 2/3 |  |
| (c) tuned | hscore | agnews cls | 2 | twitter-roberta-base | roberta-base | 0.27 | 1.12 | 0.24 | 0.80 | 0.33 | 2/3 |  |
| (c) tuned | hscore | agnews mean | 42 | roberta-base | twitter-roberta-base | 0.13 | 0.69 | 0.19 | 0.71 | 0.19 | 1/3 |  |
| (c) tuned | hscore | agnews mean | 1 | roberta-base | twitter-roberta-base | 0.13 | 0.69 | 0.19 | 0.71 | 0.19 | 1/3 |  |
| (c) tuned | hscore | agnews mean | 2 | roberta-base | twitter-roberta-base | 0.13 | 0.69 | 0.19 | 0.71 | 0.19 | 1/3 |  |
| (c) tuned | hscore | mnli cls | 42 | biobert-v1.1 | roberta-base | 8.30 | 0.65 | 12.78 | 1.26 | 6.61 | 3/3 |  |
| (c) tuned | hscore | mnli cls | 1 | biobert-v1.1 | roberta-base | 8.30 | 0.65 | 12.78 | 1.26 | 6.61 | 3/3 |  |
| (c) tuned | hscore | mnli cls | 2 | biobert-v1.1 | roberta-base | 8.30 | 0.65 | 12.78 | 1.26 | 6.61 | 3/3 |  |
| (c) tuned | hscore | mnli mean | 42 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | hscore | mnli mean | 1 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | hscore | qnli cls | 42 | biobert-v1.1 | roberta-base | 2.53 | 0.78 | 3.24 | 0.90 | 2.81 | 3/3 |  |
| (c) tuned | hscore | qnli cls | 1 | biobert-v1.1 | roberta-base | 2.53 | 0.78 | 3.24 | 0.90 | 2.81 | 3/3 |  |
| (c) tuned | hscore | qnli cls | 2 | biobert-v1.1 | roberta-base | 2.53 | 0.78 | 3.24 | 0.90 | 2.81 | 3/3 |  |
| (c) tuned | hscore | qnli mean | 42 | biobert-v1.1 | roberta-base | 2.67 | 0.41 | 6.44 | 0.67 | 4.01 | 3/3 |  |
| (c) tuned | hscore | qnli mean | 1 | biobert-v1.1 | roberta-base | 2.67 | 0.41 | 6.44 | 0.67 | 4.01 | 3/3 |  |
| (c) tuned | hscore | qnli mean | 2 | biobert-v1.1 | roberta-base | 2.67 | 0.41 | 6.44 | 0.67 | 4.01 | 3/3 |  |
| (c) tuned | hscore | rte mean | 42 | bert-base-uncased | roberta-base | 12.39 | 1.62 | 7.65 | 2.71 | 4.57 | 3/3 |  |
| (c) tuned | hscore | rte mean | 1 | bert-base-uncased | roberta-base | 12.39 | 1.62 | 7.65 | 2.71 | 4.57 | 3/3 |  |
| (c) tuned | hscore | rte mean | 2 | bert-base-uncased | roberta-base | 12.39 | 1.62 | 7.65 | 2.71 | 4.57 | 3/3 |  |
| (c) tuned | logme | agnews cls | 42 | distilbert-base-uncased | roberta-base | 0.73 | 0.76 | 0.96 | 0.45 | 1.63 | 3/3 |  |
| (c) tuned | logme | agnews cls | 1 | distilbert-base-uncased | roberta-base | 0.73 | 0.76 | 0.96 | 0.45 | 1.63 | 3/3 |  |
| (c) tuned | logme | agnews cls | 2 | distilbert-base-uncased | roberta-base | 0.73 | 0.76 | 0.96 | 0.45 | 1.63 | 3/3 |  |
| (c) tuned | logme | agnews mean | 42 | roberta-base | twitter-roberta-base | 0.13 | 0.69 | 0.19 | 0.71 | 0.19 | 1/3 |  |
| (c) tuned | logme | agnews mean | 1 | roberta-base | twitter-roberta-base | 0.13 | 0.69 | 0.19 | 0.71 | 0.19 | 1/3 |  |
| (c) tuned | logme | agnews mean | 2 | distilbert-base-uncased | twitter-roberta-base | 1.37 | 0.64 | 2.12 | 0.78 | 1.76 | 3/3 |  |
| (c) tuned | logme | mnli cls | 42 | biobert-v1.1 | roberta-base | 8.30 | 0.65 | 12.78 | 1.26 | 6.61 | 3/3 |  |
| (c) tuned | logme | mnli cls | 1 | biobert-v1.1 | roberta-base | 8.30 | 0.65 | 12.78 | 1.26 | 6.61 | 3/3 |  |
| (c) tuned | logme | mnli cls | 2 | biobert-v1.1 | roberta-base | 8.30 | 0.65 | 12.78 | 1.26 | 6.61 | 3/3 |  |
| (c) tuned | logme | mnli mean | 42 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | logme | mnli mean | 1 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | logme | mnli mean | 2 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | logme | qnli cls | 42 | biobert-v1.1 | roberta-base | 2.53 | 0.78 | 3.24 | 0.90 | 2.81 | 3/3 |  |
| (c) tuned | logme | qnli cls | 1 | biobert-v1.1 | roberta-base | 2.53 | 0.78 | 3.24 | 0.90 | 2.81 | 3/3 |  |
| (c) tuned | logme | qnli cls | 2 | biobert-v1.1 | roberta-base | 2.53 | 0.78 | 3.24 | 0.90 | 2.81 | 3/3 |  |
| (c) tuned | logme | qnli mean | 42 | biobert-v1.1 | roberta-base | 2.67 | 0.41 | 6.44 | 0.67 | 4.01 | 3/3 |  |
| (c) tuned | logme | qnli mean | 1 | biobert-v1.1 | roberta-base | 2.67 | 0.41 | 6.44 | 0.67 | 4.01 | 3/3 |  |
| (c) tuned | logme | qnli mean | 2 | biobert-v1.1 | roberta-base | 2.67 | 0.41 | 6.44 | 0.67 | 4.01 | 3/3 |  |
| (c) tuned | logme | rte cls | 42 | biobert-v1.1 | roberta-base | 12.76 | 1.32 | 9.68 | 1.82 | 7.02 | 3/3 |  |
| (c) tuned | logme | rte cls | 1 | biobert-v1.1 | roberta-base | 12.76 | 1.32 | 9.68 | 1.82 | 7.02 | 3/3 |  |
| (c) tuned | logme | rte cls | 2 | biobert-v1.1 | roberta-base | 12.76 | 1.32 | 9.68 | 1.82 | 7.02 | 3/3 |  |

| gold | estimator | rankings | failures | below 1 SD | below 2 SD | ratio undefined | failures, below 1 SD, below 2 SD without collapsed rows | mean regret [interval]; leave-one-task-out range | the same, ties as zero | median seed SD (cells) |
|---|---|---|---|---|---|---|---|---|---|---|
| (b) 5e-5 | hscore | 30 | 23 | 3 | 9 | 0 | 20, 3, 9 | 3.72 [0.67, 6.89]; 2.30 to 4.65 | 3.72 [0.67, 6.89]; 2.30 to 4.65 | 0.95 (70) |
| (b) 5e-5 | logme | 30 | 21 | 3 | 9 | 0 | 21, 3, 9 | 2.57 [0.60, 5.10]; 1.33 to 3.21 | 2.57 [0.60, 5.10]; 1.33 to 3.21 | 0.95 (70) |
| (c) tuned | hscore | 30 | 20 | 6 | 6 | 0 | 20, 6, 6 | 3.17 [0.60, 5.74]; 2.25 to 3.96 | 3.17 [0.60, 5.74]; 2.25 to 3.96 | 0.88 (70) |
| (c) tuned | logme | 30 | 21 | 5 | 5 | 0 | 21, 5, 5 | 3.56 [0.78, 6.35]; 2.40 to 4.45 | 3.56 [0.78, 6.35]; 2.40 to 4.45 | 0.88 (70) |

Copied from RESULTS.md 14.1, not recomputed (published gold, published SD of 5 seeds; its ties also use the published intervals):

| domain | estimator | rankings | failures | below 1 SD | below 2 SD | mean regret | mean regret, ties as zero | tie margin |
|---|---|---|---|---|---|---|---|---|
| NLP | hscore | 30 | 20 | 0 | 8 | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 0.1 |
| NLP | hscore, without copied-SD rows | | 18 | 0 | 6 | | | |
| NLP | logme | 30 | 17 | 3 | 8 | 2.46 [0.68, 4.37]; 1.63 to 3.07 | 2.06 [0.14, 4.23]; 1.13 to 2.58 | 0.1 |
| NLP | logme, without copied-SD rows | | 14 | 3 | 5 | | | |

Files: nlp_lr_sweep_d1_failures.tsv 485ae6a57b4d84ad6844169923d0b343

Post hoc, named by neither the design nor the amendment: the reading's counts of failures by the
paired SD, and the count with a repeated pick counted once, were chosen after the report and its
text review were read. The patcher computes them from the failures table.

Definitions: the per-seed values are validation accuracies after epoch 10 in points at seeds 42, 1,
2, at 5e-5 for (b) and at the rate chosen on the other two seeds for (c) (golds(),
analysis/paperB_stats_b9.py line 59; tune(), analysis/paperB_b9_nlp_lr_sweep.py line 167); pick,
best and regret come from judge(), analysis/task4_evaluate.py line 62; a failure is a ranking with a
regret above 0; its ratio is the regret over the pooled sample SD of the pick's and the best's
per-seed values, with the SD of the paired differences and the number of seeds on which the best is
ahead (d1_row(), analysis/paperB_stats_new.py line 72); a row is flagged when a run behind its pick
or best is collapsed as in 14.25 (d1_rows(), analysis/paperB_stats_b9.py line 76); counts, means and
intervals are d1_summary(), analysis/paperB_stats_new.py line 210, and the counts without collapsed
rows and of undefined ratios are summaries(), analysis/paperB_stats_b9.py line 96. Limits: 3 seeds,
so the SDs are coarse and the best can be ahead on at most 3; the best is the highest of 7
three-seed means from the same runs that give the SDs, so a regret is never negative and tends to
overstate the gap; the ratio divides by the SD of single runs, not of a three-seed mean, and is not
a test; a setting's row mostly repeats across the estimator seeds with the same pick, both golds
score the same picks, H-score and LogME often pick the same encoder and the two inputs of a task
share its data, so neither the counts nor the four cases are independent, and the independent units
are the 5 tasks; on agnews, mnli, qnli and airline each seed also draws its own training sample, and
on the first three its validation rows, while rte keeps both, so a seed SD does not mean the same on
every task; for (c) the three values of an encoder can come from different rates; the picks and the
golds share training samples (14.25). How the result enters Paper B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.26 | counts, ratios and intervals of the report | descriptive (procedure fixed in docs/ before the script, on recorded results) | no | "Descriptive: every number derives from recorded results." |
| 14.26 | counts by the paired SD and with a repeated pick counted once | post hoc | no | "Post hoc, named by neither the design nor the amendment" |

_Read: descriptive, except where marked post hoc. On the 5e-5 gold H-score fails on 23 of 30
rankings, 3 of them with a regret below 1 seed SD and 9 below 2; LogME fails on 21, also 3 and 9. On
the tuned gold H-score fails on 20 (6 below 1, 6 below 2) and LogME on 21 (5 and 5). So in all four
cases more than half of the failure rows have a regret of at least 2 pooled seed SDs. Post hoc, by
the secondary measure, the SD of the paired differences, this holds on the tuned gold (14 of 20
H-score and 15 of 21 LogME rows) but not on the 5e-5 gold (8 of 23 and 9 of 21); and with a pick
repeated across the estimator seeds counted once, LogME on the 5e-5 gold is at half by the pooled SD
(4 of 8). The size differs from task to task (not tested); no failure is on airline. By the pooled
SD, every failure below 1 is on agnews, with a regret of at most 0.73 points, and the failures
between 1 and 2 are all on the 5e-5 gold, on agnews mean (0.67 and 0.87 points) and qnli cls (1.95
points, ratio 1.62). On mnli every failure is biobert-v1.1 picked for roberta-base: 7.45 to 8.30
points, 7.46 to 12.78 seed SDs, best ahead on 3/3 seeds. The largest regrets are on rte: 13.12
points (H-score, rte cls, 5e-5; ratio 2.72), 12.76 (LogME, rte cls, tuned; 9.68) and 12.39 (H-score,
rte mean, tuned; 7.65). The first of these is the only flagged case: roberta-base has collapsed runs
there at 5e-5; without its rows H-score has 20 failures, 3 below 1 and 9 below 2. By the paired SD
some ratios of at least 2 fall below 2: on the 5e-5 gold rte mean, 1.14 instead of 2.14 (best ahead
on 2/3 seeds), and rte cls, 1.65 instead of 2.72 (H-score) and 1.86 instead of 2.42 (LogME); on the
tuned gold one LogME row, agnews mean at seed 2, 1.76 instead of 2.12. On the 5e-5 gold two settings
also fall below 1 by it, agnews mean with roberta-base picked (0.98 instead of 1.53) and qnli cls
(just under 1, printed 1.00, instead of 1.62), so 9 H-score and 8 LogME failures are below 1 there
by it, not 3 and 3; on the tuned gold LogME on agnews cls goes the other way (1.63 instead of 0.96),
so 2 are below 1, not 5 (these counts by the paired SD are post hoc). No failure is within the
0.1-point margin, so counting ties as zero changes nothing; that is the margin alone, without the
published intervals 14.1 also uses, so the two tie columns are not comparable. No ratio is
undefined. The median seed SD over the 70 encoder-settings is 0.95 points at 5e-5 and 0.88 tuned.
The rows copied from 14.1 (published gold: 0 of 20 H-score and 3 of 17 LogME failures below 1, 8 and
8 below 2, or 6 of 18 and 5 of 14 without the copied-SD rows) use published SDs over 5 seeds of
another protocol, so their ratios are not on the same scale, and no difference between the golds is
tested._

### 14.27 C4. One lower learning rate on knowledge tracing and NLP

Task: Prof. Hazra (task list of 2026-11-30, Paper B, C4): a learning-rate sweep over all
source-target pairs, and whether the fine-tuned gold ranking changes. 14.11 (knowledge tracing) and
14.25 (NLP) answer it on three rates each; in both, the lowest rate was chosen most, so the best
rate could lie below the grid. This section adds the next lower rate to each: 1e-4 on knowledge
tracing (49 pairs, seeds 42, 1, 2: 147 runs) and 5e-6 on NLP (7 encoders, 5 tasks, 2 inputs, seeds
42, 1, 2: 210 runs). Harry approved more GPU runs on 2026-12-25, and these were chosen under that.
14.11 and 14.25 stay as recorded. Design: docs/paperB_c4_lower_edge_design.md (commit 7566963,
2026-12-25), committed before the pilot gate, the generators and their tests (commit 94e43f2,
2026-12-25) and before the analysis and its tests (commit 373e3a9, 2026-12-25). The first 7 pilot
jobs were submitted before the analysis was committed and the other 21 after it; the pilot gate
prints no accuracy and no AUC of a run at a new rate. The other 343 runs were submitted after that
commit, and the analysis first ran on real data in job 12974557. Evidence class: pre-specified
(outcomes, rules and wording fixed in the design); the decision to extend the grid, downward only,
was taken after the results of 14.11 and 14.25 were read.

Runs: a pilot of 28 (the first 14 new runs and 14 reruns of recorded ones), then 343 more; 371 runs
in 147 jobs, 2026-12-25 to 2026-12-26, one v100-sxm2 per job, every job COMPLETED in sacct. No run
failed and none was resubmitted, so the design's rule for a run stopped by an OSError was not
needed. Both pilot gates pass: on NLP, 7 of 7 reruns repeat the recorded accuracy in all 10 epochs;
on knowledge tracing, which sets no determinism flags, the mean rerun differences are within the
0.001 margin. Two details differ from the design's text. The design (Runs) gives finetune_edubert.py
6e2f70315b430e873c2e94f032309aed as the version of the 294 runs of 14.11, and the file list of 14.11
names the same md5; those runs had finished by 2026-12-07, when the file was
a4730c5aa87af6a8ada6bbb186d49f71 (commit 406d383, 2026-12-08, then changed punctuation in the
docstring and in one comment, no code). The knowledge-tracing jobs exclude node c0615 besides d1020,
although the design keeps the recorded #SBATCH settings, which exclude d1020 only.

Files (md5): docs/paperB_c4_lower_edge_design.md 38ebe04ca534a85ce39c36bd130ea239,
analysis/paperB_c4x_pilot_gate.py c0191ed83f5c9796035b5937e314d0ed,
tests/test_paperB_c4x_pilot_gate.py b80214914e9caf5db16e21786c996ac6,
slurm/generators/gen_c4x_kt_jobs.sh ceb73c8086c8d4d0af7e5faee817503b,
slurm/generators/gen_c4x_nlp_jobs.sh d958c0104976e177c4047f1fb798d597,
analysis/paperB_c4_lower_edge.py caf931177cbb5b9a94d800a5ae2a5911,
tests/test_paperB_c4_lower_edge.py 92df52ca62e0a059b5c47f585e584273, scripts/finetune_edubert.py
6e2f70315b430e873c2e94f032309aed, scripts/task4_early_ft.py 9c87a401c955fc90aca772e5c17cbf08,
scripts/task4_early_ft_det.py 9a6487a5ec294ea2b50b77b6d471fa73, analysis/paperB_c4_lr_sweep.py
9ad747fb86114845430d3eaa5eac25e7, analysis/paperB_b9_nlp_lr_sweep.py
d121f2228f6481774051c6a1d8ab4819, analysis/paperB_stats_b9.py 97d489dc473349c5d55e04ed43124160,
analysis/paperB_stats_new.py 996127d97961d2065f16060c79bf3772, analysis/intervals.py
967f98569941d0c66223244dd6698543, c4_lr_sweep_values.tsv 65b306fe583090d1ee44b51dddacf2db,
nlp_lr_sweep_values.tsv 5378abdb25a8c498b45492f9e25b5e51, task4_scores.jsonl
9dfe5d930681ec04d79cb52c149bbc4e, pilot_gate_kt.md 735eabe9d9dfb3cc042f6a04d4fbe703,
pilot_gate_nlp.md 84937b077092de3832a76ddfc4574342, lower_edge_kt_values.tsv
ecbbd013a7cfff0a9f72cb0bca6dcf5c, lower_edge_nlp_values.tsv 28c8d312896ecf3838ab0b83b9d7f0b4,
lower_edge_kt.md b28161261b3b4f6138d1c04610d8ef24, lower_edge_nlp.md
b3adb7b5fdcedba7b15980f7975aecff.

Recorded lines this concerns, quoted (section in brackets):

- (14.11) "chosen for 30 of 49 sources, so the best rate may lie below the grid; the rate is chosen on the"
- (14.25) "leave-one-seed-out choice is 1.5e-5 in 178 of 210 cases, 5e-5 in 32 and 1.5e-4 in 0; the lower edge"

Reports by analysis/paperB_c4_lower_edge.py, titles lowered to #### and headings to #####. The NLP
report's 62 rows for the golds (a) published and (b) 5e-5 repeat rows of 14.25 and 14.26 word for
word (checked by this patcher) and are left out here; everything else is verbatim.

#### Paper B C4 lower edge: knowledge tracing (docs/paperB_c4_lower_edge_design.md)

Inputs and code (md5): c4_lr_sweep_values.tsv 65b306fe583090d1ee44b51dddacf2db, executions.tsv 92a3e5250b50727f911fe6f09d4b225b, frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, RESULTS.md 14.11 4cfe3495d34fa06ac6576fc927da1657, RESULTS.md 14.20 9efeae0c4d4339381e52226cd4246809, RESULTS.md 14.25 f404168c33784577fa355e4e0dda78eb, RESULTS.md 14.26 264af03fc4b81eb7a78768bf30bfb52b, RESULTS.md 15.9 423a647e68b29b72dd9e05ea3ad10a50, docs/paperB_b9_c4_nlp_design.md 35ca007b1b544d3b98ec78fb042f857d, scripts/task4_early_ft.py 9c87a401c955fc90aca772e5c17cbf08, scripts/task4_early_ft_det.py 9a6487a5ec294ea2b50b77b6d471fa73, scripts/task4_extract.py ba2d74375ac4e58924838e11bb457b4e, src/rounding.py e1e87995288c37c6fe896e7fc2b28085, tools/compare_ft_epochs.py 16fbc8a6b27de3bec529729e1dec032e, tools/ft_rerun_gap.py efcf95e7f1350328ae1edbc62eeb0f94, tools/ft_rerun_gap_s2.py a4ab591f3c8549dfcf6e22d87967adaf, analysis/build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314, analysis/evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, analysis/finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/inventory_runs.py f8db80af74487c9aafe8890bdf2149fc, analysis/lodo_regime.py 0ad19e0fe300e5abf29e205df9d529bf, analysis/nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840, analysis/paired_bootstrap_objective.py c5949e51867c7a6f0450bc52f46a1338, analysis/paperB_b9_pilot_gate.py 75177c820d9771bd72544721280d6895, analysis/paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, analysis/paperB_c4_lr_sweep.py 9ad747fb86114845430d3eaa5eac25e7, analysis/paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, analysis/regret_compute.py fd4288700ffd9af74fe92911371935ae, analysis/reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, analysis/selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, analysis/task4_ceiling.py b6c823404ae81070a38f398e326753ca, analysis/task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5, analysis/warning_metrics.py fb52474862374e4eadc13f2890ac21cb, docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9, docs/paperB_stats_amendment_b5.md 2922c7778dbafd46abbd4652ceafbd1b, docs/paperB_stats_amendment_b9.md dd8652729f7474a0eedfda0563bf4206, analysis/paperB_b9_nlp_lr_sweep.py d121f2228f6481774051c6a1d8ab4819, analysis/paperB_stats_new.py 996127d97961d2065f16060c79bf3772, docs/paperB_c4_lr_sweep_design.md a1e029c25bdf3a4a241a3759dadced25, docs/paperB_c4_lr_sweep_amendment1.md 249b04821ec3b829be1256075290d721, docs/paperB_c4_lr_sweep_amendment2.md dde0aba96e6f57db0742528f4150f8b6, docs/paperB_c4_lower_edge_design.md 38ebe04ca534a85ce39c36bd130ea239, scripts/finetune_edubert.py 6e2f70315b430e873c2e94f032309aed, tools/c4_pilot_gate.py 3713dc4472906d4ad900e5a0325a2d9d, analysis/paperB_c4x_pilot_gate.py c0191ed83f5c9796035b5937e314d0ed, analysis/paperB_stats_b9.py 97d489dc473349c5d55e04ed43124160.

Checks passed: 22 three-rate lines equal RESULTS.md 14.11 with the 15.9 intervals; 19 three-rate lines equal RESULTS.md 14.20; every finished new run has its rate, settings and GPU type.

Pilot gate (pilot_gate_kt.md 735eabe9d9dfb3cc042f6a04d4fbe703):

- Rerun minus recorded, test AUC: mean +0.00000 over 7 sources, within 0.001.
- Rerun minus recorded, best validation AUC: mean +0.00003 over 7 sources, within 0.001.
- GATE: pass (both mean rerun differences printed)

7 targets x 7 sources x seeds 42, 1, 2 at 1e-4, beside the recorded rates. Test AUC and best-epoch validation AUC of the new runs are the 4 dp log values. Intervals: 20000 resamples of the targets, random.Random(0), equal-tail 95%.

##### Outcome 1: rankings at 1e-4 against 1e-3 (three-seed means, seeds 42, 1, 2)

| target | top-1 at 1e-4 | top-1 at 1e-3 | Kendall tau-b | Spearman | same top-1 | seed-noise tau-b (42 1 2 vs 3 4 5) | ranking changes |
|---|---|---|---|---|---|---|---|
| assist2017 | assist2017 | ednet | +0.9048 | +0.9643 | no | +0.8095 | yes |
| ednet | ednet | ednet | +0.1429 | +0.3214 | yes | +0.2381 | yes |
| junyi | ednet | ednet | +0.7143 | +0.8214 | yes | +0.5238 | no |
| algebra2005 | junyi | junyi | +0.7807 | +0.8829 | yes | +0.8095 | yes |
| bridge2006 | junyi | junyi | +1.0000 | +1.0000 | yes | +0.9048 | no |
| assist2009 | assist2009 | junyi | +0.4880 | +0.6307 | no | +0.5238 | yes |
| algebra2006 | junyi | junyi | +0.7143 | +0.7857 | yes | +0.8095 | yes |

- Ranking changes at 1e-4: 5 of 7 targets (assist2017, ednet, algebra2005, assist2009, algebra2006).

##### Outcome 2: four-rate tuned gold (rate chosen per source on three-seed mean best-epoch validation AUC) against the recorded six-seed gold

| target | rates chosen (1e-4 / 3e-4 / 1e-3 / 3e-3) | top-1 tuned | top-1 recorded | Kendall tau-b | Spearman | same top-1 | seed-noise tau-b | ranking changes |
|---|---|---|---|---|---|---|---|---|
| assist2017 | 0 / 7 / 0 / 0 | assist2017 | ednet | +0.9048 | +0.9643 | no | +0.8095 | yes |
| ednet | 6 / 1 / 0 / 0 | ednet | ednet | +0.3333 | +0.4286 | yes | +0.2381 | no |
| junyi | 0 / 7 / 0 / 0 | ednet | ednet | +0.8095 | +0.8929 | yes | +0.5238 | no |
| algebra2005 | 0 / 0 / 7 / 0 | junyi | junyi | +0.9048 | +0.9643 | yes | +0.8095 | no |
| bridge2006 | 0 / 0 / 7 / 0 | junyi | junyi | +1.0000 | +1.0000 | yes | +0.9048 | no |
| assist2009 | 0 / 7 / 0 / 0 | assist2009 | assist2009 | +0.8095 | +0.9286 | yes | +0.5238 | no |
| algebra2006 | 0 / 2 / 5 / 0 | junyi | junyi | +1.0000 | +1.0000 | yes | +0.8095 | no |

- Choices, all 49: 1e-4 6, 3e-4 24, 1e-3 19, 3e-3 0.
- Ranking changes for the four-rate tuned gold: 1 of 7 targets (assist2017).
- Validation ties: none.
- Edge rule: 6 of 49 choices are at 1e-4, the new lowest rate, below one half: most choices lie inside the grid; the best rate may lie below it only for the 6 at the edge.

Four-rate against three-rate tuned ranking (the change rule is not applied):

| target | top-1 four-rate | top-1 three-rate | Kendall tau-b | Spearman | same top-1 |
|---|---|---|---|---|---|
| assist2017 | assist2017 | assist2017 | +1.0000 | +1.0000 | yes |
| ednet | ednet | ednet | +0.6190 | +0.7500 | yes |
| junyi | ednet | ednet | +1.0000 | +1.0000 | yes |
| algebra2005 | junyi | junyi | +1.0000 | +1.0000 | yes |
| bridge2006 | junyi | junyi | +1.0000 | +1.0000 | yes |
| assist2009 | assist2009 | assist2009 | +1.0000 | +1.0000 | yes |
| algebra2006 | junyi | junyi | +1.0000 | +1.0000 | yes |

##### Outcome 3: headline numbers (21 rankings per estimator; rank-correlation gap per target, 7)

Each cell: value [95% equal-tail cluster-bootstrap interval over targets]; leave-one-target-out range. The last column reads the four-rate interval.

| estimator | quantity | recorded gold | three-rate tuned | four-rate tuned | interval |
|---|---|---|---|---|---|
| hscore | rho_tuned | +0.5221 [+0.3605, +0.6735]; +0.4762 to +0.5853 | +0.4864 [+0.2738, +0.6837]; +0.4345 to +0.5615 | +0.5085 [+0.3197, +0.6837]; +0.4603 to +0.5615 | excludes zero |
| hscore | top1 | 11/21: 0.5238 [0.1429, 0.8571]; 0.4444 to 0.6111 | 14/21: 0.6667 [0.3333, 0.9524]; 0.6111 to 0.7778 | 14/21: 0.6667 [0.3333, 0.9524]; 0.6111 to 0.7778 |  |
| hscore | regret | 0.0012 [0.0003, 0.0023]; 0.0009 to 0.0014 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 |  |
| hscore | gap | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.3163 [+0.1259, +0.5272]; +0.2361 to +0.3730 | +0.2942 [+0.1241, +0.4745]; +0.2361 to +0.3472 | excludes zero |
| logme | rho_tuned | +0.4507 [+0.3044, +0.6071]; +0.3929 to +0.5020 | +0.4252 [+0.2432, +0.6088]; +0.3631 to +0.4881 | +0.4388 [+0.2772, +0.6105]; +0.3790 to +0.4881 | excludes zero |
| logme | top1 | 10/21: 0.4762 [0.1429, 0.8095]; 0.3889 to 0.5556 | 13/21: 0.6190 [0.2857, 0.9048]; 0.5556 to 0.7222 | 13/21: 0.6190 [0.2857, 0.9048]; 0.5556 to 0.7222 |  |
| logme | regret | 0.0017 [0.0006, 0.0027]; 0.0014 to 0.0020 | 0.0012 [0.0004, 0.0021]; 0.0010 to 0.0014 | 0.0012 [0.0004, 0.0020]; 0.0009 to 0.0014 |  |
| logme | gap | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 | +0.3061 [+0.1276, +0.5034]; +0.2302 to +0.3611 | +0.2925 [+0.1276, +0.4711]; +0.2302 to +0.3452 | excludes zero |

Change caused by the new rate: gap on the four-rate minus gap on the three-rate tuned gold.

| estimator | four-rate minus three-rate gap | interval |
|---|---|---|
| hscore | -0.0221 [-0.0663, +0.0000]; -0.0258 to +0.0000 | spans zero: inconclusive |
| logme | -0.0136 [-0.0408, +0.0000]; -0.0159 to +0.0000 | spans zero: inconclusive |

- Reversed gaps on the four-rate gold (interval wholly below zero): none.
- Gap rule (H-score): the fixed recipe does not drive the gap on the longer grid either.
- What the C4 design's rule gives: the H-score gap on the tuned gold keeps an interval that excludes zero, so the fixed recipe is not driving the Paper B result.

##### Outcome 4: failure size on the four-rate tuned gold

##### D1. Practical significance of each failure (new results)

Ratio: regret over the pooled seed SD of the pick and the best (3 seeds); also the SD of the per-seed paired differences and the seeds on which the best beats the pick. Tied: regret at most the margin (0.001 AUC on KT, 0.1 points on vision). With 3 seeds the best can beat the pick on at most 3.

| result | zoo or regime | estimator | target | seed | pick | best | regret | seed SD | ratio | paired SD | ratio | best ahead | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C4 | four-rate tuned gold | logme | ednet | 42 | bridge2006 | ednet | 0.0061 | 0.0006 | 9.72 | 0.0009 | 6.60 | 3/3 |  |
| C4 | four-rate tuned gold | hscore | algebra2005 | 42 | ednet | junyi | 0.0088 | 0.0033 | 2.70 | 0.0056 | 1.55 | 3/3 |  |
| C4 | four-rate tuned gold | logme | algebra2005 | 42 | ednet | junyi | 0.0088 | 0.0033 | 2.70 | 0.0056 | 1.55 | 3/3 |  |
| C4 | four-rate tuned gold | hscore | bridge2006 | 42 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | four-rate tuned gold | hscore | bridge2006 | 1 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | four-rate tuned gold | hscore | bridge2006 | 2 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | four-rate tuned gold | logme | bridge2006 | 42 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | four-rate tuned gold | logme | bridge2006 | 1 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | four-rate tuned gold | logme | bridge2006 | 2 | bridge2006 | junyi | 0.0013 | 0.0008 | 1.61 | 0.0016 | 0.81 | 2/3 |  |
| C4 | four-rate tuned gold | hscore | algebra2006 | 42 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | four-rate tuned gold | hscore | algebra2006 | 1 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | four-rate tuned gold | hscore | algebra2006 | 2 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | four-rate tuned gold | logme | algebra2006 | 42 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | four-rate tuned gold | logme | algebra2006 | 1 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |
| C4 | four-rate tuned gold | logme | algebra2006 | 2 | algebra2006 | junyi | 0.0019 | 0.0015 | 1.27 | 0.0017 | 1.12 | 3/3 |  |

| result | zoo or regime | estimator | rankings | failures | below 1 SD | below 2 SD | mean regret [interval]; leave-one-target-out range | the same, ties as zero | median seed SD (cells) |
|---|---|---|---|---|---|---|---|---|---|
| C4 | four-rate tuned gold | hscore | 21 | 7 | 0 | 6 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | 0.0009 (49) |
| C4 | four-rate tuned gold | logme | 21 | 8 | 0 | 6 | 0.0012 [0.0004, 0.0020]; 0.0009 to 0.0014 | 0.0012 [0.0004, 0.0020]; 0.0009 to 0.0014 | 0.0009 (49) |

The three-rate rows of the summary table, recomputed:

| C4 | three-rate | hscore | 21 | 7 | 0 | 6 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | 0.0009 [0.0002, 0.0018]; 0.0005 to 0.0010 | 0.0009 (49) |
| C4 | three-rate | logme | 21 | 8 | 0 | 6 | 0.0012 [0.0004, 0.0021]; 0.0010 to 0.0014 | 0.0012 [0.0004, 0.0021]; 0.0010 to 0.0014 | 0.0009 (49) |

##### Outcome 5: the two failure targets on the four-rate tuned gold

| target | H-score picks (seeds 42, 1, 2) | tuned best (rate) | pick (rate) | best minus pick | per seed (42, 1, 2) | best ahead | label |
|---|---|---|---|---|---|---|---|
| assist2017 | assist2017, assist2017, assist2017 | assist2017 (3e-4) | | | | | not a failure: every pick equals the tuned best |
| algebra2006 | algebra2006, algebra2006, algebra2006 | junyi (3e-4) | algebra2006 (3e-4) | +0.0019 | +0.0039 +0.0012 +0.0007 | 3/3 | near-tie, the label of 14.11 (learner bootstrap [-0.0001, +0.0040]) |

##### Outcome 6: run health

- Failed runs at 1e-4: 0.
- Runs finished on a resubmission after an OSError before training: none.
- GPU time of the finished runs at 1e-4: 13.45 hours.

Files: lower_edge_kt_values.tsv ecbbd013a7cfff0a9f72cb0bca6dcf5c

#### Paper B C4 lower edge: NLP (docs/paperB_c4_lower_edge_design.md)

Inputs and code (md5): nlp_lr_sweep_values.tsv 5378abdb25a8c498b45492f9e25b5e51, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d, RESULTS.md 14.11 4cfe3495d34fa06ac6576fc927da1657, RESULTS.md 14.20 9efeae0c4d4339381e52226cd4246809, RESULTS.md 14.25 f404168c33784577fa355e4e0dda78eb, RESULTS.md 14.26 264af03fc4b81eb7a78768bf30bfb52b, RESULTS.md 15.9 423a647e68b29b72dd9e05ea3ad10a50, docs/paperB_b9_c4_nlp_design.md 35ca007b1b544d3b98ec78fb042f857d, scripts/task4_early_ft.py 9c87a401c955fc90aca772e5c17cbf08, scripts/task4_early_ft_det.py 9a6487a5ec294ea2b50b77b6d471fa73, scripts/task4_extract.py ba2d74375ac4e58924838e11bb457b4e, src/rounding.py e1e87995288c37c6fe896e7fc2b28085, tools/compare_ft_epochs.py 16fbc8a6b27de3bec529729e1dec032e, tools/ft_rerun_gap.py efcf95e7f1350328ae1edbc62eeb0f94, tools/ft_rerun_gap_s2.py a4ab591f3c8549dfcf6e22d87967adaf, analysis/build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314, analysis/evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, analysis/finetune_trajectories.py 07ecf82208ecfe8296952b8fd186b8e2, analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/inventory_runs.py f8db80af74487c9aafe8890bdf2149fc, analysis/lodo_regime.py 0ad19e0fe300e5abf29e205df9d529bf, analysis/nlp_budget_extension.py 39d08a0959e4f99f5c01510912b2b840, analysis/paired_bootstrap_objective.py c5949e51867c7a6f0450bc52f46a1338, analysis/paperB_b9_pilot_gate.py 75177c820d9771bd72544721280d6895, analysis/paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, analysis/paperB_c4_lr_sweep.py 9ad747fb86114845430d3eaa5eac25e7, analysis/paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, analysis/regret_compute.py fd4288700ffd9af74fe92911371935ae, analysis/reversal_table.py 6f56ff64bd2bc6b86637c4a8eb464b51, analysis/selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, analysis/task4_ceiling.py b6c823404ae81070a38f398e326753ca, analysis/task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5, analysis/warning_metrics.py fb52474862374e4eadc13f2890ac21cb, docs/paperB_stats_design.md 276931c150d5bd18d560a5a5dbaa6cc9, docs/paperB_stats_amendment_b5.md 2922c7778dbafd46abbd4652ceafbd1b, docs/paperB_stats_amendment_b9.md dd8652729f7474a0eedfda0563bf4206, analysis/paperB_b9_nlp_lr_sweep.py d121f2228f6481774051c6a1d8ab4819, analysis/paperB_stats_new.py 996127d97961d2065f16060c79bf3772, docs/paperB_c4_lr_sweep_design.md a1e029c25bdf3a4a241a3759dadced25, docs/paperB_c4_lr_sweep_amendment1.md 249b04821ec3b829be1256075290d721, docs/paperB_c4_lr_sweep_amendment2.md dde0aba96e6f57db0742528f4150f8b6, docs/paperB_c4_lower_edge_design.md 38ebe04ca534a85ce39c36bd130ea239, scripts/finetune_edubert.py 6e2f70315b430e873c2e94f032309aed, tools/c4_pilot_gate.py 3713dc4472906d4ad900e5a0325a2d9d, analysis/paperB_c4x_pilot_gate.py c0191ed83f5c9796035b5937e314d0ed, analysis/paperB_stats_b9.py 97d489dc473349c5d55e04ed43124160.

Checks passed: 127 three-rate lines equal RESULTS.md 14.25; 96 three-rate lines equal RESULTS.md 14.26; every finished new run has its rate, settings and GPU type.

Pilot gate (pilot_gate_nlp.md 84937b077092de3832a76ddfc4574342):

- GATE: pass (7 of 7 reruns repeat the recorded run)

7 encoders x 10 settings x seeds 42, 1, 2 at 5e-6, beside the recorded rates. Value: validation accuracy after epoch 10 in points. Intervals: 20000 resamples of the tasks, random.Random(0), equal-tail 95%. "tuned" and "(c)" below are the four-rate gold unless a row says three-rate.

##### Outcome 1: rankings at 5e-6 against 5e-5 (three-seed means, seeds 42, 1, 2)

| setting | gold | top-1 | top-1 at 5e-5 | Kendall tau-b | Spearman | same top-1 | seed-noise tau-b | ranking changes |
|---|---|---|---|---|---|---|---|---|
| agnews cls | 5e-6 | roberta-base | roberta-base | +0.6190 | +0.8214 | yes | +0.7143 | yes |
| agnews mean | 5e-6 | roberta-base | twitter-roberta-base | +0.7143 | +0.8571 | no | +0.6190 | yes |
| mnli cls | 5e-6 | roberta-base | roberta-base | +0.9048 | +0.9643 | yes | -0.0476 | no |
| mnli mean | 5e-6 | roberta-base | roberta-base | +0.9048 | +0.9643 | yes | +0.8095 | no |
| qnli cls | 5e-6 | roberta-base | twitter-roberta-base | +0.7143 | +0.8571 | no | +0.7143 | yes |
| qnli mean | 5e-6 | roberta-base | roberta-base | +0.8095 | +0.8929 | yes | +0.8095 | no |
| rte cls | 5e-6 | roberta-base | bert-base-uncased | -0.1429 | -0.1786 | no | +0.4286 | yes |
| rte mean | 5e-6 | roberta-base | roberta-base | +0.6190 | +0.7500 | yes | +0.2381 | no |
| airline cls | 5e-6 | twitter-roberta-base | twitter-roberta-base | +0.8095 | +0.9286 | yes | +0.7143 | no |
| airline mean | 5e-6 | twitter-roberta-base | twitter-roberta-base | +0.8095 | +0.9286 | yes | +0.8095 | no |

- Ranking changes at 5e-6: 4 of 10 settings (agnews cls, agnews mean, qnli cls, rte cls); undetermined: none; not computed: none. By task: agnews 2 of 2, mnli 0 of 2, qnli 1 of 2, rte 1 of 2, airline 0 of 2. The two halves of the seed-noise reference have a different top-1 in 4 of 10 settings.

##### Outcome 2: tuned gold (rate chosen leave-one-seed-out) against 5e-5, seeds 42, 1, 2

| setting | gold | top-1 | top-1 at 5e-5 | Kendall tau-b | Spearman | same top-1 | seed-noise tau-b | ranking changes |
|---|---|---|---|---|---|---|---|---|
| agnews cls | tuned | roberta-base | roberta-base | +0.7143 | +0.8571 | yes | +0.7143 | no |
| agnews mean | tuned | roberta-base | twitter-roberta-base | +0.5238 | +0.7500 | no | +0.6190 | yes |
| mnli cls | tuned | roberta-base | roberta-base | +1.0000 | +1.0000 | yes | -0.0476 | no |
| mnli mean | tuned | roberta-base | roberta-base | +0.9048 | +0.9643 | yes | +0.8095 | no |
| qnli cls | tuned | roberta-base | twitter-roberta-base | +0.6190 | +0.7143 | no | +0.7143 | yes |
| qnli mean | tuned | roberta-base | roberta-base | +0.9048 | +0.9643 | yes | +0.8095 | no |
| rte cls | tuned | roberta-base | bert-base-uncased | +0.0476 | -0.0357 | no | +0.4286 | yes |
| rte mean | tuned | roberta-base | roberta-base | +0.5238 | +0.6786 | yes | +0.2381 | no |
| airline cls | tuned | twitter-roberta-base | twitter-roberta-base | +0.8095 | +0.9286 | yes | +0.7143 | no |
| airline mean | tuned | roberta-base | twitter-roberta-base | +0.7143 | +0.8571 | no | +0.8095 | yes |

- Ranking changes for the tuned gold: 4 of 10 settings (agnews mean, qnli cls, rte cls, airline mean); undetermined: none; not computed: none. By task: agnews 1 of 2, mnli 0 of 2, qnli 1 of 2, rte 1 of 2, airline 1 of 2. The two halves of the seed-noise reference have a different top-1 in 4 of 10 settings.
- Leave-one-seed-out choices: 5e-6 47, 1.5e-5 134, 5e-5 29, 1.5e-4 0 (of 210).
- In-sample choices (highest three-seed mean): 5e-6 16, 1.5e-5 45, 5e-5 9, 1.5e-4 0 (of 70).

Means in points. The choices are for held-out seeds 42, 1, 2. On rte and airline every seed scores the same validation rows, so there the choice is in-sample with respect to rows.

| setting | encoder | 5e-6 | 1.5e-5 | 5e-5 | 1.5e-4 | 5e-5, seeds 3, 4, 5 | tuned | choices | in-sample choice | choice rows |
|---|---|---|---|---|---|---|---|---|---|---|
| agnews cls | bert-base-uncased | 92.1167 | 91.7500 | 91.6833 | 25.1500 | 91.7833 | 91.1000 | 5e-5, 5e-6, 1.5e-5 | 5e-6 | drawn per seed |
| agnews cls | roberta-base | 93.1167 | 92.4167 | 91.8667 | 32.3667 | 91.8000 | 93.1167 | 5e-6, 5e-6, 5e-6 | 5e-6 | drawn per seed |
| agnews cls | distilbert-base-uncased | 91.3167 | 91.8500 | 91.7500 | 88.2333 | 91.0000 | 91.6833 | 1.5e-5, 5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | Bio_ClinicalBERT | 89.0333 | 89.9833 | 89.5500 | 25.2000 | 89.2333 | 88.9667 | 1.5e-5, 5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | biobert-v1.1 | 90.7500 | 91.1167 | 91.0833 | 25.2000 | 90.0667 | 90.3000 | 5e-5, 5e-5, 5e-6 | 1.5e-5 | drawn per seed |
| agnews cls | twitter-roberta-base | 91.9833 | 92.1500 | 91.7333 | 25.5833 | 91.5167 | 91.9167 | 5e-6, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews cls | scibert_scivocab_uncased | 91.1500 | 91.0667 | 90.0333 | 29.6333 | 89.8833 | 91.1500 | 5e-6, 5e-6, 5e-6 | 5e-6 | drawn per seed |
| agnews mean | bert-base-uncased | 91.7833 | 92.2833 | 91.5333 | 25.5833 | 91.7500 | 92.2833 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | roberta-base | 92.9167 | 92.2333 | 91.3667 | 25.2500 | 92.2667 | 92.9167 | 5e-6, 5e-6, 5e-6 | 5e-6 | drawn per seed |
| agnews mean | distilbert-base-uncased | 91.4000 | 91.5333 | 91.1667 | 89.1333 | 91.3167 | 91.1667 | 1.5e-5, 5e-6, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | Bio_ClinicalBERT | 89.3000 | 89.5000 | 89.7000 | 25.5833 | 88.9333 | 89.3500 | 5e-5, 1.5e-5, 5e-5 | 5e-5 | drawn per seed |
| agnews mean | biobert-v1.1 | 90.3333 | 90.6167 | 90.3333 | 25.2000 | 90.5500 | 90.6167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| agnews mean | twitter-roberta-base | 92.2833 | 92.3667 | 92.0333 | 25.1500 | 91.2667 | 92.2667 | 1.5e-5, 1.5e-5, 5e-6 | 1.5e-5 | drawn per seed |
| agnews mean | scibert_scivocab_uncased | 90.9333 | 91.4167 | 89.8000 | 25.2000 | 89.3500 | 91.4167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | bert-base-uncased | 71.8167 | 73.2667 | 71.9500 | 62.8167 | 71.3833 | 73.2667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | roberta-base | 80.5667 | 80.8667 | 78.8167 | 34.1000 | 62.6000 | 80.8667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | distilbert-base-uncased | 66.0333 | 66.1833 | 66.3500 | 56.4500 | 65.1833 | 65.2667 | 5e-6, 5e-5, 5e-6 | 5e-5 | drawn per seed |
| mnli cls | Bio_ClinicalBERT | 66.7500 | 68.3667 | 67.4667 | 50.5167 | 68.3500 | 68.3667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | biobert-v1.1 | 72.9333 | 72.5667 | 71.2500 | 61.9000 | 70.2667 | 72.5000 | 5e-6, 1.5e-5, 5e-6 | 5e-6 | drawn per seed |
| mnli cls | twitter-roberta-base | 78.0000 | 78.3500 | 77.2833 | 34.1000 | 61.7000 | 78.3500 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli cls | scibert_scivocab_uncased | 69.7000 | 69.8667 | 68.8667 | 41.6167 | 67.4000 | 69.6667 | 1.5e-5, 5e-6, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | bert-base-uncased | 70.3000 | 71.1167 | 70.5167 | 61.6833 | 70.8500 | 71.1167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | roberta-base | 80.0833 | 80.8167 | 77.6167 | 34.9833 | 77.4500 | 80.8167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | distilbert-base-uncased | 65.4833 | 66.2167 | 65.7333 | 60.1333 | 66.4000 | 66.2167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | Bio_ClinicalBERT | 65.7167 | 67.7000 | 67.4167 | 43.5000 | 68.2167 | 67.2667 | 1.5e-5, 5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | biobert-v1.1 | 71.7333 | 72.7333 | 70.1667 | 41.7667 | 71.1000 | 72.7333 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | twitter-roberta-base | 77.5167 | 78.5500 | 77.5167 | 34.1167 | 76.8167 | 78.5500 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| mnli mean | scibert_scivocab_uncased | 69.1833 | 70.2167 | 68.2333 | 32.8333 | 68.0833 | 70.2167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | bert-base-uncased | 85.4333 | 85.8167 | 84.8667 | 66.0333 | 85.9833 | 85.2167 | 1.5e-5, 5e-6, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | roberta-base | 89.2667 | 88.2667 | 84.0333 | 49.4000 | 86.6000 | 89.2667 | 5e-6, 5e-6, 5e-6 | 5e-6 | drawn per seed |
| qnli cls | distilbert-base-uncased | 81.7833 | 80.8833 | 80.2333 | 73.8000 | 81.1667 | 81.7833 | 5e-6, 5e-6, 5e-6 | 5e-6 | drawn per seed |
| qnli cls | Bio_ClinicalBERT | 81.5333 | 82.3167 | 81.5500 | 66.1500 | 82.2333 | 82.3167 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | biobert-v1.1 | 84.5833 | 85.7333 | 83.5333 | 49.4333 | 84.5833 | 85.7333 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli cls | twitter-roberta-base | 86.2500 | 86.2000 | 85.4833 | 49.4000 | 85.5000 | 85.6833 | 1.5e-5, 5e-6, 1.5e-5 | 5e-6 | drawn per seed |
| qnli cls | scibert_scivocab_uncased | 84.0500 | 83.5833 | 82.3833 | 50.1000 | 82.9333 | 83.5000 | 1.5e-5, 5e-6, 5e-6 | 5e-6 | drawn per seed |
| qnli mean | bert-base-uncased | 84.8000 | 85.6833 | 83.7000 | 58.5667 | 85.2333 | 85.6833 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | roberta-base | 88.5667 | 88.0667 | 85.7833 | 49.4000 | 87.2833 | 88.5667 | 5e-6, 5e-6, 5e-6 | 5e-6 | drawn per seed |
| qnli mean | distilbert-base-uncased | 80.6500 | 81.3667 | 79.8000 | 64.0667 | 80.8167 | 81.3667 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | Bio_ClinicalBERT | 80.2667 | 81.1000 | 81.5833 | 58.6667 | 81.5000 | 81.5833 | 5e-5, 5e-5, 5e-5 | 5e-5 | drawn per seed |
| qnli mean | biobert-v1.1 | 83.9167 | 85.4000 | 82.6333 | 50.1000 | 83.4667 | 85.4000 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | twitter-roberta-base | 85.7500 | 87.5000 | 85.4833 | 49.4000 | 84.9333 | 87.5000 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | drawn per seed |
| qnli mean | scibert_scivocab_uncased | 81.6000 | 82.1167 | 81.0500 | 49.4000 | 82.3667 | 80.8500 | 1.5e-5, 1.5e-5, 5e-5 | 1.5e-5 | drawn per seed |
| rte cls | bert-base-uncased | 62.9362 | 64.5006 | 69.4344 | 57.2804 | 67.1480 | 69.4344 | 5e-5, 5e-5, 5e-5 | 5e-5 | in-sample |
| rte cls | roberta-base | 73.6462 | 76.7750 | 56.3177 | 52.7076 | 66.9073 | 76.7750 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte cls | distilbert-base-uncased | 58.8448 | 61.2515 | 58.6041 | 52.5872 | 60.2888 | 61.2515 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte cls | Bio_ClinicalBERT | 62.3345 | 62.3345 | 62.8159 | 54.2720 | 61.8532 | 60.8905 | 5e-5, 5e-6, 5e-6 | 5e-5 | in-sample |
| rte cls | biobert-v1.1 | 63.6582 | 64.3803 | 64.7413 | 58.9651 | 65.8243 | 64.0193 | 5e-5, 1.5e-5, 5e-5 | 5e-5 | in-sample |
| rte cls | twitter-roberta-base | 67.6294 | 67.1480 | 60.7702 | 52.7076 | 59.5668 | 66.9073 | 1.5e-5, 5e-6, 5e-6 | 5e-6 | in-sample |
| rte cls | scibert_scivocab_uncased | 59.2058 | 61.4922 | 63.2972 | 52.7076 | 64.1396 | 63.2972 | 5e-5, 5e-5, 5e-5 | 5e-5 | in-sample |
| rte mean | bert-base-uncased | 60.4091 | 61.3718 | 63.0566 | 53.7906 | 62.5752 | 63.0566 | 5e-5, 5e-5, 5e-5 | 5e-5 | in-sample |
| rte mean | roberta-base | 72.3225 | 75.4513 | 68.7124 | 52.7076 | 62.4549 | 75.4513 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte mean | distilbert-base-uncased | 56.5584 | 60.8905 | 60.7702 | 52.3466 | 58.8448 | 59.8075 | 5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte mean | Bio_ClinicalBERT | 60.0481 | 61.7329 | 60.4091 | 54.1516 | 59.8075 | 61.7329 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte mean | biobert-v1.1 | 64.1396 | 63.4176 | 62.2142 | 57.6414 | 62.9362 | 60.8905 | 5e-6, 5e-6, 5e-5 | 5e-6 | in-sample |
| rte mean | twitter-roberta-base | 67.6294 | 68.2310 | 62.3345 | 52.7076 | 58.7244 | 68.2310 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| rte mean | scibert_scivocab_uncased | 63.4176 | 64.8616 | 61.4922 | 55.3550 | 61.4922 | 64.8616 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | bert-base-uncased | 84.2441 | 85.0182 | 84.4490 | 68.6931 | 83.5383 | 85.0182 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | roberta-base | 85.4508 | 84.8588 | 84.3124 | 62.5000 | 83.6521 | 85.4508 | 5e-6, 5e-6, 5e-6 | 5e-6 | in-sample |
| airline cls | distilbert-base-uncased | 83.9481 | 84.5628 | 83.7659 | 80.0091 | 82.5820 | 84.5628 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | Bio_ClinicalBERT | 82.6047 | 82.8324 | 81.8761 | 62.5000 | 80.9426 | 82.8324 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | biobert-v1.1 | 81.1248 | 81.3980 | 81.4435 | 62.5000 | 81.9444 | 80.9426 | 5e-5, 1.5e-5, 1.5e-5 | 5e-5 | in-sample |
| airline cls | twitter-roberta-base | 85.7923 | 86.0428 | 84.6767 | 68.0100 | 84.9044 | 86.0428 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline cls | scibert_scivocab_uncased | 81.1475 | 81.9444 | 81.2842 | 62.5000 | 81.5801 | 81.9444 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | bert-base-uncased | 84.2213 | 84.1985 | 84.0164 | 66.5756 | 83.8115 | 84.0619 | 5e-6, 1.5e-5, 1.5e-5 | 5e-6 | in-sample |
| airline mean | roberta-base | 85.7923 | 85.4736 | 83.7659 | 62.5000 | 84.5856 | 85.7923 | 5e-6, 5e-6, 5e-6 | 5e-6 | in-sample |
| airline mean | distilbert-base-uncased | 83.0146 | 83.9936 | 83.3333 | 80.3962 | 83.2423 | 83.9936 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | Bio_ClinicalBERT | 81.9672 | 83.1967 | 82.8097 | 62.5000 | 82.1949 | 82.5820 | 5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | biobert-v1.1 | 80.8971 | 81.7851 | 81.1931 | 62.5000 | 80.7377 | 81.7851 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |
| airline mean | twitter-roberta-base | 85.8834 | 85.8379 | 84.4035 | 62.5000 | 84.6767 | 85.7696 | 1.5e-5, 5e-6, 5e-6 | 5e-6 | in-sample |
| airline mean | scibert_scivocab_uncased | 81.3525 | 81.8534 | 80.9654 | 63.4335 | 81.4663 | 81.8534 | 1.5e-5, 1.5e-5, 1.5e-5 | 1.5e-5 | in-sample |

| task | leave-one-seed-out choices | in-sample choices |
|---|---|---|
| agnews | 5e-6 14, 1.5e-5 21, 5e-5 7, 1.5e-4 0 (of 42) | 5e-6 4, 1.5e-5 9, 5e-5 1, 1.5e-4 0 (of 14) |
| mnli | 5e-6 5, 1.5e-5 35, 5e-5 2, 1.5e-4 0 (of 42) | 5e-6 1, 1.5e-5 12, 5e-5 1, 1.5e-4 0 (of 14) |
| qnli | 5e-6 13, 1.5e-5 25, 5e-5 4, 1.5e-4 0 (of 42) | 5e-6 5, 1.5e-5 8, 5e-5 1, 1.5e-4 0 (of 14) |
| rte | 5e-6 6, 1.5e-5 22, 5e-5 14, 1.5e-4 0 (of 42) | 5e-6 2, 1.5e-5 7, 5e-5 5, 1.5e-4 0 (of 14) |
| airline | 5e-6 9, 1.5e-5 31, 5e-5 2, 1.5e-4 0 (of 42) | 5e-6 4, 1.5e-5 9, 5e-5 1, 1.5e-4 0 (of 14) |

- Edge rule: 47 of 210 choices are at 5e-6, the new lowest rate, below one half: most choices lie inside the grid; the best rate may lie below it only for the 47 at the edge.

Four-rate against three-rate tuned ranking (the change rule is not applied):

| setting | top-1 four-rate | top-1 three-rate | Kendall tau-b | Spearman | same top-1 |
|---|---|---|---|---|---|
| agnews cls | roberta-base | roberta-base | +0.9048 | +0.9643 | yes |
| agnews mean | roberta-base | twitter-roberta-base | +0.7143 | +0.8571 | no |
| mnli cls | roberta-base | roberta-base | +1.0000 | +1.0000 | yes |
| mnli mean | roberta-base | roberta-base | +1.0000 | +1.0000 | yes |
| qnli cls | roberta-base | roberta-base | +0.8095 | +0.8929 | yes |
| qnli mean | roberta-base | roberta-base | +1.0000 | +1.0000 | yes |
| rte cls | roberta-base | roberta-base | +0.9048 | +0.9643 | yes |
| rte mean | roberta-base | roberta-base | +1.0000 | +1.0000 | yes |
| airline cls | twitter-roberta-base | twitter-roberta-base | +0.9048 | +0.9643 | yes |
| airline mean | roberta-base | twitter-roberta-base | +0.9048 | +0.9643 | no |

##### Outcome 3: Paper B NLP headline numbers with the gold replaced

Each cell: value [95% equal-tail cluster-bootstrap interval over tasks]; leave-one-task-out range. Regret in points. (c) against (b) isolates the rate; (b) against (a) is the protocol difference (sample size, epochs, schedule, validation rows, seeds), not the rate.

| gold | estimator | quantity | count | value | interval | settings | rankings |
|---|---|---|---|---|---|---|---|
| (c) tuned | hscore | rho_tuned |  | +0.5310 [+0.2679, +0.7940]; +0.4405 to +0.6131 | excludes zero | 10 of 10 | 30 of 30 |
| (c) tuned | hscore | top1 | 10/30 | 0.3333 [0.1333, 0.5000]; 0.2917 to 0.4167 |  | 10 of 10 | 30 of 30 |
| (c) tuned | hscore | regret |  | 3.41 [0.91, 5.90]; 2.54 to 4.26 |  | 10 of 10 | 30 of 30 |
| (c) tuned | hscore | gap_frozen_minus_tuned |  | +0.2702 [+0.1214, +0.4190]; +0.2098 to +0.3244 | excludes zero | 10 of 10 | 30 of 30 |
| (c) tuned | logme | rho_tuned |  | +0.5060 [+0.2714, +0.7631]; +0.4092 to +0.6057 | excludes zero | 10 of 10 | 30 of 30 |
| (c) tuned | logme | top1 | 8/30 | 0.2667 [0.0667, 0.4667]; 0.2083 to 0.3333 |  | 10 of 10 | 30 of 30 |
| (c) tuned | logme | regret |  | 3.79 [1.08, 6.51]; 2.69 to 4.74 |  | 10 of 10 | 30 of 30 |
| (c) tuned | logme | gap_frozen_minus_tuned |  | +0.2786 [+0.1226, +0.4405]; +0.2024 to +0.3348 | excludes zero | 10 of 10 | 30 of 30 |

Gap rule, over the settings complete under both (b) and (c). Difference: (c) minus (b) per ranking.

| estimator | settings | gap (b) | interval | gap (c) | interval | (c) minus (b) | interval |
|---|---|---|---|---|---|---|---|
| hscore | 10 of 10 | +0.2988 [+0.1774, +0.4262]; +0.2381 to +0.3378 | excludes zero | +0.2702 [+0.1214, +0.4190]; +0.2098 to +0.3244 | excludes zero | -0.0286 [-0.0679, +0.0238]; -0.0536 to -0.0134 | spans zero: inconclusive |
| logme | 10 of 10 | +0.2500 [+0.0714, +0.4667]; +0.1592 to +0.3125 | excludes zero | +0.2786 [+0.1226, +0.4405]; +0.2024 to +0.3348 | excludes zero | +0.0286 [-0.0619, +0.1702]; -0.0402 to +0.0580 | spans zero: inconclusive |

- Gap rule (H-score): the gap holds on our fine-tunes at the fixed and at the tuned rate. The published gold's own recipe stays untested.

- Exact ties at the top of (b) (judge() breaks them by model name): none.
- Exact ties at the top of (c) (judge() breaks them by model name): none.

Bridge: run-based rankings against the published fine-tuned ranking.

| setting | (b): tau-b | Spearman | same top-1 | (c): tau-b | Spearman | same top-1 |
|---|---|---|---|---|---|---|
| agnews cls | +0.2381 | +0.2857 | no | -0.0476 | -0.1429 | no |
| agnews mean | +0.2381 | +0.3929 | no | -0.0476 | -0.1429 | no |
| mnli cls | +0.8095 | +0.8929 | yes | +0.8095 | +0.8929 | yes |
| mnli mean | +0.9048 | +0.9643 | yes | +0.8095 | +0.9286 | yes |
| qnli cls | +0.6190 | +0.7857 | no | +0.8095 | +0.9286 | yes |
| qnli mean | +0.7143 | +0.8571 | yes | +0.6190 | +0.8214 | yes |
| rte cls | -0.2381 | -0.2500 | no | +0.5238 | +0.6786 | yes |
| rte mean | +0.6190 | +0.7857 | yes | +0.9048 | +0.9643 | yes |
| airline cls | +0.8095 | +0.9286 | yes | +1.0000 | +1.0000 | yes |
| airline mean | +0.9048 | +0.9643 | yes | +0.8095 | +0.9286 | no |

The three-rate rows of the headline table, recomputed:

| three-rate | hscore | rho_tuned |  | +0.5012 [+0.2321, +0.7702]; +0.4077 to +0.6071 | excludes zero | 10 of 10 | 30 of 30 |
| three-rate | hscore | top1 | 10/30 | 0.3333 [0.0333, 0.7000]; 0.1667 to 0.4167 |  | 10 of 10 | 30 of 30 |
| three-rate | hscore | regret |  | 3.17 [0.60, 5.74]; 2.25 to 3.96 |  | 10 of 10 | 30 of 30 |
| three-rate | hscore | gap_frozen_minus_tuned |  | +0.3000 [+0.1369, +0.4726]; +0.2158 to +0.3571 | excludes zero | 10 of 10 | 30 of 30 |
| three-rate | logme | rho_tuned |  | +0.4774 [+0.2143, +0.7321]; +0.3780 to +0.6027 | excludes zero | 10 of 10 | 30 of 30 |
| three-rate | logme | top1 | 9/30 | 0.3000 [0.0000, 0.7000]; 0.1250 to 0.3750 |  | 10 of 10 | 30 of 30 |
| three-rate | logme | regret |  | 3.56 [0.78, 6.35]; 2.40 to 4.45 |  | 10 of 10 | 30 of 30 |
| three-rate | logme | gap_frozen_minus_tuned |  | +0.3071 [+0.1417, +0.5131]; +0.2054 to +0.3661 | excludes zero | 10 of 10 | 30 of 30 |

Change caused by the new rate: gap on the four-rate minus gap on the three-rate tuned gold.

| estimator | four-rate minus three-rate gap | interval |
|---|---|---|
| hscore | -0.0298 [-0.0821, +0.0131]; -0.0461 to -0.0060 | spans zero: inconclusive |
| logme | -0.0286 [-0.0905, +0.0286]; -0.0536 to -0.0030 | spans zero: inconclusive |

- Reversed gaps on the four-rate gold (interval wholly below zero): none.

##### Outcome 4: failure size on the four-rate tuned gold

##### D1. Practical significance of each failure (NLP, run-based golds)

Ratio: regret over the pooled seed SD of the pick and the best (3 seeds, accuracy points); also the SD of the per-seed paired differences and the seeds on which the best beats the pick. tied: regret at most 0.1 points. collapsed: a run behind the pick or the best ends at or below its majority class.

| gold | estimator | setting | seed | pick | best | regret | seed SD | ratio | paired SD | ratio | best ahead | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (c) tuned | hscore | agnews cls | 42 | twitter-roberta-base | roberta-base | 1.20 | 0.88 | 1.37 | 1.02 | 1.18 | 3/3 |  |
| (c) tuned | hscore | agnews cls | 1 | twitter-roberta-base | roberta-base | 1.20 | 0.88 | 1.37 | 1.02 | 1.18 | 3/3 |  |
| (c) tuned | hscore | agnews cls | 2 | twitter-roberta-base | roberta-base | 1.20 | 0.88 | 1.37 | 1.02 | 1.18 | 3/3 |  |
| (c) tuned | hscore | mnli cls | 42 | biobert-v1.1 | roberta-base | 8.37 | 0.62 | 13.59 | 1.20 | 6.97 | 3/3 |  |
| (c) tuned | hscore | mnli cls | 1 | biobert-v1.1 | roberta-base | 8.37 | 0.62 | 13.59 | 1.20 | 6.97 | 3/3 |  |
| (c) tuned | hscore | mnli cls | 2 | biobert-v1.1 | roberta-base | 8.37 | 0.62 | 13.59 | 1.20 | 6.97 | 3/3 |  |
| (c) tuned | hscore | mnli mean | 42 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | hscore | mnli mean | 1 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | hscore | qnli cls | 42 | biobert-v1.1 | roberta-base | 3.53 | 0.79 | 4.45 | 1.03 | 3.44 | 3/3 |  |
| (c) tuned | hscore | qnli cls | 1 | biobert-v1.1 | roberta-base | 3.53 | 0.79 | 4.45 | 1.03 | 3.44 | 3/3 |  |
| (c) tuned | hscore | qnli cls | 2 | biobert-v1.1 | roberta-base | 3.53 | 0.79 | 4.45 | 1.03 | 3.44 | 3/3 |  |
| (c) tuned | hscore | qnli mean | 42 | biobert-v1.1 | roberta-base | 3.17 | 0.67 | 4.75 | 1.15 | 2.75 | 3/3 |  |
| (c) tuned | hscore | qnli mean | 1 | biobert-v1.1 | roberta-base | 3.17 | 0.67 | 4.75 | 1.15 | 2.75 | 3/3 |  |
| (c) tuned | hscore | qnli mean | 2 | biobert-v1.1 | roberta-base | 3.17 | 0.67 | 4.75 | 1.15 | 2.75 | 3/3 |  |
| (c) tuned | hscore | rte mean | 42 | bert-base-uncased | roberta-base | 12.39 | 1.62 | 7.65 | 2.71 | 4.57 | 3/3 |  |
| (c) tuned | hscore | rte mean | 1 | bert-base-uncased | roberta-base | 12.39 | 1.62 | 7.65 | 2.71 | 4.57 | 3/3 |  |
| (c) tuned | hscore | rte mean | 2 | bert-base-uncased | roberta-base | 12.39 | 1.62 | 7.65 | 2.71 | 4.57 | 3/3 |  |
| (c) tuned | hscore | airline mean | 42 | twitter-roberta-base | roberta-base | 0.02 | 0.35 | 0.07 | 0.69 | 0.03 | 1/3 | tied |
| (c) tuned | hscore | airline mean | 1 | twitter-roberta-base | roberta-base | 0.02 | 0.35 | 0.07 | 0.69 | 0.03 | 1/3 | tied |
| (c) tuned | hscore | airline mean | 2 | twitter-roberta-base | roberta-base | 0.02 | 0.35 | 0.07 | 0.69 | 0.03 | 1/3 | tied |
| (c) tuned | logme | agnews cls | 42 | distilbert-base-uncased | roberta-base | 1.43 | 0.48 | 3.00 | 0.06 | 24.83 | 3/3 |  |
| (c) tuned | logme | agnews cls | 1 | distilbert-base-uncased | roberta-base | 1.43 | 0.48 | 3.00 | 0.06 | 24.83 | 3/3 |  |
| (c) tuned | logme | agnews cls | 2 | distilbert-base-uncased | roberta-base | 1.43 | 0.48 | 3.00 | 0.06 | 24.83 | 3/3 |  |
| (c) tuned | logme | agnews mean | 2 | distilbert-base-uncased | roberta-base | 1.75 | 0.68 | 2.58 | 0.58 | 3.03 | 3/3 |  |
| (c) tuned | logme | mnli cls | 42 | biobert-v1.1 | roberta-base | 8.37 | 0.62 | 13.59 | 1.20 | 6.97 | 3/3 |  |
| (c) tuned | logme | mnli cls | 1 | biobert-v1.1 | roberta-base | 8.37 | 0.62 | 13.59 | 1.20 | 6.97 | 3/3 |  |
| (c) tuned | logme | mnli cls | 2 | biobert-v1.1 | roberta-base | 8.37 | 0.62 | 13.59 | 1.20 | 6.97 | 3/3 |  |
| (c) tuned | logme | mnli mean | 42 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | logme | mnli mean | 1 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | logme | mnli mean | 2 | biobert-v1.1 | roberta-base | 8.08 | 0.75 | 10.71 | 0.42 | 19.28 | 3/3 |  |
| (c) tuned | logme | qnli cls | 42 | biobert-v1.1 | roberta-base | 3.53 | 0.79 | 4.45 | 1.03 | 3.44 | 3/3 |  |
| (c) tuned | logme | qnli cls | 1 | biobert-v1.1 | roberta-base | 3.53 | 0.79 | 4.45 | 1.03 | 3.44 | 3/3 |  |
| (c) tuned | logme | qnli cls | 2 | biobert-v1.1 | roberta-base | 3.53 | 0.79 | 4.45 | 1.03 | 3.44 | 3/3 |  |
| (c) tuned | logme | qnli mean | 42 | biobert-v1.1 | roberta-base | 3.17 | 0.67 | 4.75 | 1.15 | 2.75 | 3/3 |  |
| (c) tuned | logme | qnli mean | 1 | biobert-v1.1 | roberta-base | 3.17 | 0.67 | 4.75 | 1.15 | 2.75 | 3/3 |  |
| (c) tuned | logme | qnli mean | 2 | biobert-v1.1 | roberta-base | 3.17 | 0.67 | 4.75 | 1.15 | 2.75 | 3/3 |  |
| (c) tuned | logme | rte cls | 42 | biobert-v1.1 | roberta-base | 12.76 | 1.32 | 9.68 | 1.82 | 7.02 | 3/3 |  |
| (c) tuned | logme | rte cls | 1 | biobert-v1.1 | roberta-base | 12.76 | 1.32 | 9.68 | 1.82 | 7.02 | 3/3 |  |
| (c) tuned | logme | rte cls | 2 | biobert-v1.1 | roberta-base | 12.76 | 1.32 | 9.68 | 1.82 | 7.02 | 3/3 |  |
| (c) tuned | logme | airline mean | 42 | twitter-roberta-base | roberta-base | 0.02 | 0.35 | 0.07 | 0.69 | 0.03 | 1/3 | tied |
| (c) tuned | logme | airline mean | 1 | twitter-roberta-base | roberta-base | 0.02 | 0.35 | 0.07 | 0.69 | 0.03 | 1/3 | tied |
| (c) tuned | logme | airline mean | 2 | twitter-roberta-base | roberta-base | 0.02 | 0.35 | 0.07 | 0.69 | 0.03 | 1/3 | tied |

| gold | estimator | rankings | failures | below 1 SD | below 2 SD | ratio undefined | failures, below 1 SD, below 2 SD without collapsed rows | mean regret [interval]; leave-one-task-out range | the same, ties as zero | median seed SD (cells) |
|---|---|---|---|---|---|---|---|---|---|---|
| (c) tuned | hscore | 30 | 20 | 3 | 6 | 0 | 20, 3, 6 | 3.41 [0.91, 5.90]; 2.54 to 4.26 | 3.41 [0.91, 5.90]; 2.54 to 4.26 | 0.74 (70) |
| (c) tuned | logme | 30 | 22 | 3 | 3 | 0 | 22, 3, 3 | 3.79 [1.08, 6.51]; 2.69 to 4.74 | 3.79 [1.07, 6.51]; 2.68 to 4.74 | 0.74 (70) |

Copied from RESULTS.md 14.1, not recomputed (published gold, published SD of 5 seeds; its ties also use the published intervals):

| domain | estimator | rankings | failures | below 1 SD | below 2 SD | mean regret | mean regret, ties as zero | tie margin |
|---|---|---|---|---|---|---|---|---|
| NLP | hscore | 30 | 20 | 0 | 8 | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 2.70 [1.04, 4.15]; 2.16 to 3.37 | 0.1 |
| NLP | hscore, without copied-SD rows | | 18 | 0 | 6 | | | |
| NLP | logme | 30 | 17 | 3 | 8 | 2.46 [0.68, 4.37]; 1.63 to 3.07 | 2.06 [0.14, 4.23]; 1.13 to 2.58 | 0.1 |
| NLP | logme, without copied-SD rows | | 14 | 3 | 5 | | | |


The three-rate rows of the summary table, recomputed:

| three-rate | hscore | 30 | 20 | 6 | 6 | 0 | 20, 6, 6 | 3.17 [0.60, 5.74]; 2.25 to 3.96 | 3.17 [0.60, 5.74]; 2.25 to 3.96 | 0.88 (70) |
| three-rate | logme | 30 | 21 | 5 | 5 | 0 | 21, 5, 5 | 3.56 [0.78, 6.35]; 2.40 to 4.45 | 3.56 [0.78, 6.35]; 2.40 to 4.45 | 0.88 (70) |

##### Outcome 6: run health

Runs at 5e-6 with a validation accuracy after epoch 10 at or below val_majority. At a low rate such a run may be undertrained rather than collapsed. They stay in every outcome.

| setting | at or below the majority class |
|---|---|
| agnews cls | 0 of 21 |
| agnews mean | 0 of 21 |
| mnli cls | 0 of 21 |
| mnli mean | 0 of 21 |
| qnli cls | 0 of 21 |
| qnli mean | 0 of 21 |
| rte cls | 0 of 21 |
| rte mean | 0 of 21 |
| airline cls | 0 of 21 |
| airline mean | 0 of 21 |
| all | 0 of 210 |

- Failed runs at 5e-6: 0.
- Runs finished on a resubmission after an OSError before training: none.
- GPU time of the finished runs at 5e-6: 25.85 hours.

Files: lower_edge_nlp_values.tsv 28c8d312896ecf3838ab0b83b9d7f0b4

Definitions: a ranking changes when its top-1 set differs from the reference one or Kendall tau-b
falls below the seed-noise tau-b (changes(), analysis/paperB_c4_lr_sweep.py line 163, on both
benchmarks). Tuned rate, knowledge tracing: the highest three-seed mean best-epoch validation AUC,
with the three-seed mean test AUC as the value (kt_choose() and kt_tune(),
analysis/paperB_c4_lower_edge.py lines 171 and 176); NLP: the best rate on the other two seeds
(choose() and tune(), analysis/paperB_b9_nlp_lr_sweep.py lines 162 and 167); a tie goes to the
reference rate if it is in it, otherwise to the lowest tied rate. The edge rule is edge_reading(),
line 77, and the four-rate minus three-rate gap is gap_change(), line 85, of
analysis/paperB_c4_lower_edge.py. The gap rules are kt_gap_reading(), line 241 there, and
gap_reading(), analysis/paperB_b9_nlp_lr_sweep.py line 331. Failure sizes are d1_row(),
analysis/paperB_stats_new.py line 72, as in 14.20 and 14.26: regret over the pooled sample SD of the
pick's and the best's three per-seed values. Limits: one step down only, and no further rate is run
under this design; epochs stay fixed, so a tuned rate is the best one for that number of epochs, and
a lower rate can lose by undertraining; one grid and one optimizer per benchmark, three seeds per
rate, 7 target and 5 task clusters. Knowledge tracing chooses the rate on the validation split that
also picks the epoch and scores on test data; its comparison with the six-seed gold mixes the rate
with the seed count. NLP chooses and scores on validation rows, on rte and airline the same rows for
every seed, so there the choice is in-sample with respect to rows. The grids join runs of different
weeks, and the rerun check covers one target, or one setting, at one seed and one rate. The failure
rows repeat across estimator seeds and between the two estimators, so their counts are not
independent, and the best is the highest of 7 means from the runs that give the SDs, so a regret
tends to overstate the gap. How the result enters Paper B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.27 | outcomes 1 to 6, the edge rule and the gap rules at the new rates | pre-specified (the grid extended after the results of 14.11 and 14.25 were read) | yes | "(outcomes, rules and wording fixed in the design)" |
| 14.27 | three-rate numbers, recomputed | descriptive | no | "The three-rate rows of the headline table, recomputed:" |
| 14.27 | the remark on the rate chosen for roberta-base | post hoc | no | "(post hoc, read from the tables)" |

_Read: on both benchmarks the gap readings of 14.11 and 14.25 hold on the longer grid, and most
choices now lie inside it. Knowledge tracing. At 1e-4 the ranking changes against 1e-3 on 5 of 7
targets. Validation chooses 1e-4 for 6 of 49 sources, 3e-4 for 24, 1e-3 for 19 and 3e-3 for none.
The 6 are all on ednet (6 of its 7 sources), so the limit of 14.11, a best rate that may lie below
the grid, stays for ednet only. Against the three-rate tuned gold only the ednet ranking moves
(tau-b +0.6190, same top-1); against the recorded gold the tuned ranking changes on assist2017 only,
as in 14.11 (ednet, at +0.3333, stays just above its low reference of +0.2381, so no change there is
weak evidence). The H-score gap (frozen minus fine-tuned rank correlation) is +0.2942 [+0.1241,
+0.4745], beside +0.3163 [+0.1259, +0.5272] on three rates and +0.2806 [+0.1412, +0.4388] on the
recorded gold. Its interval lies above zero, so the fixed recipe does not drive the gap on the
longer grid either, and the C4 design's rule gives the same. The LogME gap is +0.2925 [+0.1276,
+0.4711]. Four-rate minus three-rate is -0.0221 [-0.0663, +0.0000] for H-score and -0.0136 [-0.0408,
+0.0000] for LogME: both intervals reach zero, inconclusive, which is not evidence of no effect. The
difference comes from ednet alone (+0.0000 without it). Top-1 is 14/21 and 13/21, as on three rates.
H-score fails on 7 of 21 rankings and LogME on 8, none below 1 pooled seed SD and 6 of each below 2,
also as on three rates. assist2017 is not a failure (every pick is the tuned best), and algebra2006
keeps the near-tie label of 14.11 (+0.0019). NLP. At 5e-6 the ranking changes against 5e-5 on 4 of
10 settings (agnews cls, agnews mean, qnli cls, rte cls). With each encoder's rate tuned over four
rates it also changes on 4 (agnews mean, qnli cls, rte cls, airline mean); on three rates it did on
2 (qnli cls, rte cls). The top-1 changes in all 4, on airline mean by 0.02 points, a tie by the
0.1-point margin of D1. The two halves of the seed reference also differ in top-1 in 4 of 10
settings, not the same ones, so a new top-1 alone is weak evidence. In the 4 changed tuned rankings
tau-b is below its reference too, by the smallest possible step in 3 of them (all but rte cls). The
leave-one-seed-out choice is 5e-6 in 47 of 210 cases, 1.5e-5 in 134, 5e-5 in 29 and 1.5e-4 in 0
(in-sample with respect to rows on rte and airline). The 47 fall on all 5 tasks (agnews 14, qnli 13,
airline 9, rte 6, mnli 5), and for them the best rate may still lie below the grid. roberta-base,
the tuned top-1 in every setting but airline cls, is chosen at 5e-6 for all seeds on agnews, qnli
and airline (post hoc, read from the tables). The H-score gap is +0.2702 [+0.1214, +0.4190] on the
four-rate tuned gold, beside +0.3000 [+0.1369, +0.4726] on three rates and +0.2988 [+0.1774,
+0.4262] at 5e-5. By the gap rule the gap holds on our fine-tunes at the fixed and at the tuned
rate. The LogME gap, which the rule does not cover, is +0.2786 [+0.1226, +0.4405]. Four-rate minus
three-rate is -0.0298 [-0.0821, +0.0131] and -0.0286 [-0.0905, +0.0286], and four-rate minus 5e-5 is
-0.0286 [-0.0679, +0.0238] and +0.0286 [-0.0619, +0.1702], H-score first: all four are inconclusive,
which is not evidence of no effect. Top-1 is 10/30 by H-score and 8/30 by LogME, on three rates
10/30 and 9/30; regret is 3.41 [0.91, 5.90] and 3.79 [1.08, 6.51] points, on three rates 3.17 [0.60,
5.74] and 3.56 [0.78, 6.35]; no interval was computed for these differences. H-score fails on 20
rankings, 3 below 1 pooled seed SD and 6 below 2, and LogME on 22, 3 and 3; the 3 below 1 are the
airline mean tie in both. The largest regrets are on rte, 12.39 points (H-score, rte mean, ratio
7.65) and 12.76 (LogME, rte cls, ratio 9.68), the same values as on the tuned gold of 14.26. No run
at 5e-6 ends at or below its majority class (0 of 210). The published gold's own recipe stays
untested._

### 14.28 Seed noise. Is the gap larger than seed noise alone would give? Knowledge tracing and NLP

Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 5): the fine-tuned
ranking changes with the seed, and this alone can create a gap, so test whether the gap between
frozen and fine-tuned rankings is larger than seed noise alone would give. This section holds the
reliability of each fine-tuned ranking (5a), the test (5b) and the corrected gap for an appendix
(5c) on knowledge tracing and NLP, and the check of the test on simulated data (5d). They are 4 of
the 8 main tests; the 4 on the two vision zoos wait for the final vision gold of Experiments 1 and
2, and so does the resampling of the vision test images (5e). Design:
docs/paperB_seed_noise_and_checks_design.md (commit 5cfe1e3, 2026-12-27), committed before the
script and its tests (commit fd0b54a, 2026-12-27). Evidence class: pre-specified (data, formulas,
the reliability rule and the readings fixed in the design), on golds whose gaps were already
recorded, except the six-seed gap of our own NLP runs, which is new. The steps were tried on
synthetic data before the design with other code, and 5d was tried with the script's own functions
before its commit and gave the same rates, so the result of 5d was known. Before the commit the
script's gap functions were also run on recorded data, only to reproduce recorded gaps; no R was
read and no p-value was computed on these two benchmarks before the run below.

Run: one CPU job on the cluster (13029066, 2026-12-27, code fd0b54a, COMPLETED with exit code 0:0):
the 11 tests of the script, then 5d, whose report was saved first, then 5a to 5c, which stop unless
they find that report. The script stops unless it reproduces the recorded mean gaps of 14.2, 14.25
and 14.27 and the per-target gaps of 12.10; it did.

Files (md5): docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af,
analysis/paperB_seed_noise.py a9f254f845608d488ff4c9b55748032f, tests/test_paperB_seed_noise.py
b55903bfe1a499fd457d44f501c4ac7e, analysis/paperB_c3_layer_mean.py 57d9c6ff99f8941d0fd286dde38c7085,
analysis/paperB_c1_skill_table.py 8d97cfa3f70ff8be48a2cb68b0410224, analysis/paperB_stats.py
ac3eefdebfc1b37130fc8a3374f6fe49, analysis/task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5,
analysis/evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, simulation.md
a39f5562d7e9decba51c78f072266e95, kt_nlp.md 1f153d00a611a1ae7a7952841c7320b0, simulation.tsv
cadfc4c7c268504a16619eaf39dab47a, kt_nlp_reliability.tsv b86ae3c10a48f99a383fb51c5d4c66e7,
kt_nlp_tests.tsv 4222f0a63b06efe2783ce3178eced817, kt_nlp_corrected.tsv
336429e2282c28869d38d66d03e5dfac. The data files are listed in the second report.

Recorded lines this concerns, quoted (section in brackets):

- (14.25) "tuned rate. Both intervals exclude zero, so by the gap rule the gap holds on our fine-tunes at the"
- (14.25) "reach: seeds 3, 4, 5 hold 6 more collapsed runs, 2 each on mnli cls, rte cls and rte mean, the three"
- (14.25) "+0.4286). roberta-base is last there at 5e-5 (56.3177 points; its seeds 42 and 1 are the 2 collapsed"
- (14.27) "+0.4262] at 5e-5. By the gap rule the gap holds on our fine-tunes at the fixed and at the tuned"

Reports by analysis/paperB_seed_noise.py, verbatim, titles lowered to #### and headings to #####.

#### Paper B experiment 5d: the seed-noise test on simulated data

Script md5 a9f254f845608d488ff4c9b55748032f. Settings: 500 repeats, 2000 fake draws, p below 0.05.

Simulated data only. The last two columns use the reliable targets of each repeat; repeats without one are left out of the share.

| size | models | seeds | targets | correlation of true and frozen quality | R | p below 0.05 | repeats with a reliable target | p below 0.05, reliable targets only |
|---|---|---|---|---|---|---|---|---|
| knowledge tracing | 7 | 6 | 7 | 1.0 | 0.3 | 2.0% | 247 | 22.7% |
| knowledge tracing | 7 | 6 | 7 | 1.0 | 0.6 | 0.2% | 485 | 6.2% |
| knowledge tracing | 7 | 6 | 7 | 1.0 | 0.9 | 2.0% | 500 | 2.2% |
| knowledge tracing | 7 | 6 | 7 | 0.8 | 0.3 | 5.2% | 264 | 29.2% |
| knowledge tracing | 7 | 6 | 7 | 0.8 | 0.6 | 12.8% | 481 | 27.9% |
| knowledge tracing | 7 | 6 | 7 | 0.8 | 0.9 | 50.0% | 500 | 53.6% |
| knowledge tracing | 7 | 6 | 7 | 0.5 | 0.3 | 19.0% | 264 | 46.2% |
| knowledge tracing | 7 | 6 | 7 | 0.5 | 0.6 | 44.6% | 477 | 58.1% |
| knowledge tracing | 7 | 6 | 7 | 0.5 | 0.9 | 92.2% | 500 | 91.6% |
| NLP | 7 | 5 | 5 | 1.0 | 0.3 | 2.0% | 197 | 23.9% |
| NLP | 7 | 5 | 5 | 1.0 | 0.6 | 0.6% | 450 | 6.9% |
| NLP | 7 | 5 | 5 | 1.0 | 0.9 | 1.6% | 500 | 2.4% |
| NLP | 7 | 5 | 5 | 0.8 | 0.3 | 6.6% | 182 | 29.7% |
| NLP | 7 | 5 | 5 | 0.8 | 0.6 | 11.0% | 431 | 22.0% |
| NLP | 7 | 5 | 5 | 0.8 | 0.9 | 48.6% | 500 | 49.6% |
| NLP | 7 | 5 | 5 | 0.5 | 0.3 | 19.2% | 196 | 44.9% |
| NLP | 7 | 5 | 5 | 0.5 | 0.6 | 39.6% | 445 | 51.5% |
| NLP | 7 | 5 | 5 | 0.5 | 0.9 | 87.6% | 500 | 88.4% |
| standard zoo | 11 | 3 | 7 | 1.0 | 0.3 | 1.6% | 276 | 27.9% |
| standard zoo | 11 | 3 | 7 | 1.0 | 0.6 | 1.0% | 491 | 9.8% |
| standard zoo | 11 | 3 | 7 | 1.0 | 0.9 | 2.6% | 500 | 2.2% |
| standard zoo | 11 | 3 | 7 | 0.8 | 0.3 | 8.6% | 265 | 44.9% |
| standard zoo | 11 | 3 | 7 | 0.8 | 0.6 | 24.2% | 487 | 40.5% |
| standard zoo | 11 | 3 | 7 | 0.8 | 0.9 | 79.2% | 500 | 79.6% |
| standard zoo | 11 | 3 | 7 | 0.5 | 0.3 | 35.0% | 275 | 68.0% |
| standard zoo | 11 | 3 | 7 | 0.5 | 0.6 | 75.4% | 489 | 79.1% |
| standard zoo | 11 | 3 | 7 | 0.5 | 0.9 | 99.8% | 500 | 99.8% |
| heterogeneous zoo | 12 | 3 | 7 | 1.0 | 0.3 | 1.0% | 281 | 25.6% |
| heterogeneous zoo | 12 | 3 | 7 | 1.0 | 0.6 | 2.8% | 487 | 10.3% |
| heterogeneous zoo | 12 | 3 | 7 | 1.0 | 0.9 | 2.8% | 500 | 2.4% |
| heterogeneous zoo | 12 | 3 | 7 | 0.8 | 0.3 | 7.2% | 278 | 46.4% |
| heterogeneous zoo | 12 | 3 | 7 | 0.8 | 0.6 | 26.6% | 491 | 46.8% |
| heterogeneous zoo | 12 | 3 | 7 | 0.8 | 0.9 | 80.2% | 500 | 80.4% |
| heterogeneous zoo | 12 | 3 | 7 | 0.5 | 0.3 | 37.0% | 270 | 67.0% |
| heterogeneous zoo | 12 | 3 | 7 | 0.5 | 0.6 | 79.8% | 492 | 83.5% |
| heterogeneous zoo | 12 | 3 | 7 | 0.5 | 0.9 | 99.8% | 500 | 100.0% |

One model at 10 times the seed SD on some targets, R 0.9 for the rest (12 models, 3 seeds, 7 targets; for information, no pass rule):

| targets with the noisy model | correlation | p below 0.05 | repeats with a reliable target | p below 0.05, reliable targets only |
|---|---|---|---|---|
| 0 | 1.0 | 3.4% | 500 | 3.4% |
| 1 | 1.0 | 1.2% | 500 | 3.4% |
| 2 | 1.0 | 0.8% | 500 | 3.0% |
| 0 | 0.5 | 99.8% | 500 | 99.8% |
| 1 | 0.5 | 97.8% | 500 | 99.4% |
| 2 | 0.5 | 94.4% | 500 | 98.8% |

Part 1 (without a shift, at most 7% in each of 12 cases): pass.
Part 2 (correlation 0.5, R 0.9, at least 80% in each of 4 sizes): pass.

Table md5 cadfc4c7c268504a16619eaf39dab47a.

SIMULATION PASS

#### Paper B experiments 5a to 5c: knowledge tracing and NLP

Design docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af. Script md5 a9f254f845608d488ff4c9b55748032f. 5d: SIMULATION PASS (benchmark_final/paperB_seed_noise/simulation.md, saved before this run).

Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d, lower_edge_kt_values.tsv ecbbd013a7cfff0a9f72cb0bca6dcf5c, nlp_lr_sweep_values.tsv 5378abdb25a8c498b45492f9e25b5e51, frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6, frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5, frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd.

Reproduced before the test: 14.2 KT hscore +0.2806; 14.2 NLP hscore +0.4583; 14.27 KT four-rate hscore +0.2942; 14.25 NLP 5e-5, seeds 42, 1, 2 hscore +0.2988; 14.2 KT logme +0.2806; 14.2 NLP logme +0.4440; 14.27 KT four-rate logme +0.2925; 14.25 NLP 5e-5, seeds 42, 1, 2 logme +0.2500.

##### 5a. Reliability of the fine-tuned ranking

Reliable: R at least 0.5 and the lower limit above 0. nan: the score is not defined on that target, which then enters 5a only.

| setting | target | models | seeds | R [95% limits] | reliable | gap, H-score | gap, LogME |
|---|---|---|---|---|---|---|---|
| knowledge tracing | assist2017 | 7 | 6 | 0.9977 [0.9933, 0.9995] | yes | +0.6786 | +0.6786 |
| knowledge tracing | ednet | 7 | 6 | 0.9867 [0.9619, 0.9974] | yes | +0.3810 | +0.3333 |
| knowledge tracing | junyi | 7 | 6 | 0.9925 [0.9786, 0.9985] | yes | +0.1310 | +0.2381 |
| knowledge tracing | algebra2005 | 7 | 6 | 0.9391 [0.8254, 0.9880] | yes | +0.2738 | +0.1310 |
| knowledge tracing | bridge2006 | 7 | 6 | 0.9781 [0.9374, 0.9957] | yes | -0.0238 | -0.0238 |
| knowledge tracing | assist2009 | 7 | 6 | 0.8251 [0.4985, 0.9655] | yes | +0.2976 | +0.3214 |
| knowledge tracing | algebra2006 | 7 | 6 | 0.9858 [0.9593, 0.9972] | yes | +0.2262 | +0.2857 |
| NLP | agnews cls | 7 | 5 | 0.8664 [0.6122, 0.9737] | yes | +0.8214 | +0.5000 |
| NLP | agnews mean | 7 | 5 | 0.7761 [0.3500, 0.9559] | yes | +0.7857 | +0.6071 |
| NLP | airline cls | 7 | 5 | 0.9542 [0.8669, 0.9910] | yes | +0.0714 | +0.0714 |
| NLP | airline mean | 7 | 5 | 0.9231 [0.7769, 0.9849] | yes | +0.0714 | +0.0714 |
| NLP | mnli cls | 7 | 5 | 0.9984 [0.9954, 0.9997] | yes | +0.9643 | +1.0714 |
| NLP | mnli mean | 7 | 5 | 0.8352 [0.5218, 0.9676] | yes | +0.0357 | +0.0238 |
| NLP | qnli cls | 7 | 5 | 0.9925 [0.9782, 0.9985] | yes | +0.6786 | +0.7262 |
| NLP | qnli mean | 7 | 5 | 0.9974 [0.9925, 0.9995] | yes | +0.3690 | +0.4405 |
| NLP | rte cls | 7 | 5 | 0.6198 [-0.1037, 0.9252] | no | +0.0714 | +0.7857 |
| NLP | rte mean | 7 | 5 | 0.9300 [0.7967, 0.9862] | yes | +0.7143 | +0.1429 |
| knowledge tracing, four-rate tuned gold (14.27), 3 seeds | assist2017 | 7 | 3 | 0.9977 [0.9914, 0.9996] | yes | +0.6071 | +0.6071 |
| knowledge tracing, four-rate tuned gold (14.27), 3 seeds | ednet | 7 | 3 | 0.9886 [0.9577, 0.9979] | yes | +0.6429 | +0.6667 |
| knowledge tracing, four-rate tuned gold (14.27), 3 seeds | junyi | 7 | 3 | 0.9947 [0.9802, 0.9990] | yes | +0.0833 | +0.2024 |
| knowledge tracing, four-rate tuned gold (14.27), 3 seeds | algebra2005 | 7 | 3 | 0.8033 [0.2668, 0.9634] | yes | +0.3571 | +0.1429 |
| knowledge tracing, four-rate tuned gold (14.27), 3 seeds | bridge2006 | 7 | 3 | 0.9630 [0.8622, 0.9931] | yes | -0.0238 | -0.0238 |
| knowledge tracing, four-rate tuned gold (14.27), 3 seeds | assist2009 | 7 | 3 | 0.7907 [0.2198, 0.9610] | yes | +0.1667 | +0.1667 |
| knowledge tracing, four-rate tuned gold (14.27), 3 seeds | algebra2006 | 7 | 3 | 0.9819 [0.9326, 0.9966] | yes | +0.2262 | +0.2857 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | agnews cls | 7 | 6 | 0.8923 [0.6913, 0.9787] | yes | +0.2381 | +0.2500 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | agnews mean | 7 | 6 | 0.9557 [0.8729, 0.9912] | yes | -0.0119 | +0.0238 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | airline cls | 7 | 6 | 0.9543 [0.8690, 0.9910] | yes | +0.0714 | +0.0714 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | airline mean | 7 | 6 | 0.9462 [0.8458, 0.9894] | yes | +0.0000 | +0.0000 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | mnli cls | 7 | 6 | -2.8471 [-10.0286, 0.2405] | no | +0.2857 | +0.2857 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | mnli mean | 7 | 6 | 0.9941 [0.9831, 0.9988] | yes | +0.0000 | -0.0119 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | qnli cls | 7 | 6 | 0.9205 [0.7720, 0.9843] | yes | +0.6071 | +0.6667 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | qnli mean | 7 | 6 | 0.9647 [0.8989, 0.9930] | yes | +0.4048 | +0.4762 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | rte cls | 7 | 6 | 0.4980 [-0.4392, 0.9009] | no | +0.0000 | -0.2857 |
| NLP, own runs at 5e-5 (14.25), 6 seeds | rte mean | 7 | 6 | 0.1838 [-1.3397, 0.8389] | no | -0.0357 | +0.0357 |

##### 5b. The gap against seed noise alone

2000 fake draws. p: share of fake mean gaps at least as large as the real one. Only the rows "all targets" are the main result; the others do not replace it.

| setting | version | estimator | targets | gap | mean fake gap | 95th percentile of fake gaps | p |
|---|---|---|---|---|---|---|---|
| knowledge tracing | all targets | hscore | 7 | +0.2806 | +0.0697 | +0.1241 | 0.0005 |
| knowledge tracing | all targets | logme | 7 | +0.2806 | +0.0708 | +0.1293 | 0.0005 |
| knowledge tracing | reliable targets only | hscore | 7 | +0.2806 | +0.0697 | +0.1241 | 0.0005 |
| knowledge tracing | reliable targets only | logme | 7 | +0.2806 | +0.0708 | +0.1293 | 0.0005 |
| NLP | all targets | hscore | 10 | +0.4583 | +0.0469 | +0.1083 | 0.0005 |
| NLP | all targets | logme | 10 | +0.4440 | +0.0649 | +0.1345 | 0.0005 |
| NLP | reliable targets only | hscore | 9 | +0.5013 | +0.0388 | +0.0926 | 0.0005 |
| NLP | reliable targets only | logme | 9 | +0.4061 | +0.0446 | +0.1058 | 0.0005 |
| NLP | without MNLI mean pooling | hscore | 9 | +0.5053 | +0.0328 | +0.0966 | 0.0005 |
| NLP | without MNLI mean pooling | logme | 9 | +0.4907 | +0.0514 | +0.1177 | 0.0005 |
| knowledge tracing | four-rate tuned gold (14.27), 3 seeds | hscore | 7 | +0.2942 | +0.0420 | +0.0986 | 0.0005 |
| knowledge tracing | four-rate tuned gold (14.27), 3 seeds | logme | 7 | +0.2925 | +0.0469 | +0.1054 | 0.0005 |
| NLP | own runs at 5e-5 (14.25), 6 seeds | hscore | 10 | +0.1560 | +0.2064 | +0.3190 | 0.7651 |
| NLP | own runs at 5e-5 (14.25), 6 seeds | logme | 10 | +0.1512 | +0.1999 | +0.3131 | 0.7631 |

Reading of the main tests:

- knowledge tracing, hscore: larger than seed noise alone would give.
- knowledge tracing, logme: larger than seed noise alone would give.
- NLP, hscore: larger than seed noise alone would give.
- NLP, logme: larger than seed noise alone would give.

##### 5c. Corrected gap (appendix only, no test and no reading)

Reliable targets. The rho_tuned of a target (mean over the estimator seeds) is divided by sqrt(R), or by the square root of the upper limit of R, and limited to between -1 and 1.

| setting | estimator | targets | gap | corrected by R | corrected by the upper limit |
|---|---|---|---|---|---|
| knowledge tracing | hscore | 7 | +0.2806 | +0.2692 | +0.2785 |
| knowledge tracing | logme | 7 | +0.2806 | +0.2699 | +0.2787 |
| NLP | hscore | 9 | +0.5013 | +0.4857 | +0.4985 |
| NLP | logme | 9 | +0.4061 | +0.3841 | +0.4021 |

Tables (md5): kt_nlp_reliability.tsv b86ae3c10a48f99a383fb51c5d4c66e7, kt_nlp_tests.tsv 4222f0a63b06efe2783ce3178eced817, kt_nlp_corrected.tsv 336429e2282c28869d38d66d03e5dfac.

Definitions in analysis/paperB_seed_noise.py: the gap of a target is an estimator's Spearman
correlation with the frozen ranking minus that with the fine-tuned ranking, averaged over the 3
estimator seeds (target(), line 74). R = 1 - MSE / MSB, where MSB is S times the variance of the
model means and S the number of seeds, with its limits from the F distribution (reliability(), line
54); MSE is what is left after removing model and seed means (from_seeds(), line 92), or, for the
published NLP gold, the mean of the squared published SDs (from_sds(), line 107). A fake draw gives
the sorted fine-tuned means to the models in frozen order, shrinks them by sqrt(R), with R below 0
set to 0, and adds noise of SD sqrt(MSE / S) (fake_means(), line 113). p is 1 plus the number of
fake mean gaps at least as large as the real one, over the number of draws plus 1 (noise_test(),
line 126), so 0.0005 is the smallest value that 2000 draws can give. The corrected gap is
corrected(), line 148, and the pass rule of 5d is sim_verdict(), line 201. An NLP target is a
setting (task and input). Our own NLP runs are the 5e-5 runs of 14.25 with seeds 42, 1, 2, 3, 4, 5
(own_nlp(), line 339); 14.25 and 14.27 use the first three. Limits: equal seed noise for every model
of a target is assumed; the frozen ranking is treated as free of noise; settings that share a task
are treated as independent in the fake draws, so the NLP p-values can be too small; four published
SDs of MNLI with mean pooling repeat the SciERC values (section 13), hence the row without that
setting. The test covers seed noise only, not the choice of targets (intervals in 14.2) or of test
examples; on our own NLP runs the seeds also change the training sample (except on rte) and the
validation rows (except on rte and airline), so there the seed noise includes these draws. The
collapsed runs are in the values file of 14.25 (nlp_lr_sweep_values.tsv,
5378abdb25a8c498b45492f9e25b5e51). Reliability and correlations rest on 7 models per target. How the
result enters Paper B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.28 | 5a, 5b (main and side rows) and 5c on knowledge tracing and NLP | pre-specified (gaps already recorded, except the six-seed gap of our own NLP runs) | yes | "Evidence class: pre-specified (data, formulas," |
| 14.28 | 5d, the test on simulated data | pre-specified (after trials on simulated data) | yes | "before its commit and gave the same rates, so the result of 5d was known." |
| 14.28 | the remark on collapsed runs in our own NLP runs | post hoc | no | "They are the only 3 with collapsed runs:" |

_Read: on knowledge tracing and on the published NLP gold the mean gap is larger than seed noise
alone would give, for both estimators (four main tests; the four on vision are not run yet). The gap
on our own NLP runs at 5e-5 (6 seeds) does not pass the same test. The test on simulated data (5d).
Without a shift, p is below 0.05 in 0.2% to 2.8% of repeats over the 12 cases (limit 7%); with
correlation 0.5 and R 0.9 it is in 87.6% to 99.8% (at least 80% asked). Both parts pass, so the test
may be used. It often misses moderate shifts: at correlation 0.8 only 11.0% to 26.6% of repeats give
p below 0.05 at R 0.6, and 48.6% to 80.2% at R 0.9. With reliable targets only, false alarms reach
27.9% (R 0.3), so that version stays a side row. Reliability (5a). 7 of 7 knowledge tracing targets
are reliable, R from 0.8251 to 0.9977. 9 of 10 published NLP settings are; rte cls is not (R 0.6198,
lower limit -0.1037). Main tests (5b). The mean knowledge tracing gap is +0.2806 for both
estimators; the fake gaps average +0.0697 (H-score) and +0.0708 (LogME), with 95th percentiles of
+0.1241 and +0.1293. The mean NLP gap is +0.4583 (H-score) and +0.4440 (LogME), against +0.0469 and
+0.0649 on average and +0.1083 and +0.1345 at the 95th percentile. p is 0.0005 in the 4 tests, the
smallest value 2000 draws can give. It is also 0.0005 in the side rows with reliable targets only,
without MNLI mean pooling, and on the four-rate knowledge tracing gold of 14.27 (gaps +0.2942 and
+0.2925). The side row that differs. On our own NLP runs at 5e-5 with 6 seeds the gap is +0.1560
(H-score) and +0.1512 (LogME), below the average fake gap of +0.2064 and +0.1999; p is 0.7651 and
0.7631. That gap could be seed noise, which is not evidence that there is no gap; no case of 5d has
the size of this row (10 settings, 6 seeds). On the first three of these seeds, the gold of 14.25,
the gaps are +0.2988 and +0.2500. 14.25 and 14.27 read the H-score gap as holding on our fine-tunes
at the fixed and at the tuned rate because its interval over tasks excludes zero; that interval does
not test for seed noise. The three-seed gold and the tuned NLP golds of 14.25 and 14.27 were not
tested here. In the six-seed row 3 of the 10 settings are not reliable (mnli cls, R -2.8471; rte
cls, 0.4980; rte mean, 0.1838). They are the only 3 with collapsed runs: seeds 3, 4, 5 hold 6, and
seeds 42 and 1 hold two more on rte cls, from two encoders in each setting (post hoc, from the
values file of 14.25). A few collapsed runs break the equal-noise assumption of the test, and in 5d
(12 models, 3 seeds) one noisy model on 2 of 7 targets lowers the share of p below 0.05 from 99.8%
to 94.4% at correlation 0.5; two such models on 3 of 10 settings were not simulated. The design has
no version of this row with reliable settings only, and none was computed. Corrected gap (5c, for an
appendix, no test). On reliable targets, dividing by sqrt(R) moves the knowledge tracing gap from
+0.2806 to +0.2692 (H-score) and +0.2699 (LogME), and the NLP gap from +0.5013 to +0.4857 and from
+0.4061 to +0.3841; by the upper limit of R the values are +0.2785, +0.2787, +0.4985 and +0.4021._

### 14.29 Wider learning rates and three harder vision targets (additional experiments 1 and 2)

Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiments 1 and 2): one more
learning rate for every vision case whose best rate is at an edge of the grid of 14.14, and three
harder targets, DermaMNIST-C, FGVC-Aircraft and DTD, for both zoos. Design:
docs/paperB_vision_extension_design.md (commit 5cfe1e3, 2026-12-27), committed before the first code
of these experiments (e92ee12, the data setup) and before any run; it fixes the runs, the outcomes
and her rule for vision (end of the report). Evidence class: pre-specified, with two amendments.
Amendment 1 (deabe99, before any run of Experiments 1 and 2) corrects how exact ties in validation
accuracy are found, as in 15.27, so 54 cases, not 52, are at an edge. Amendment 2 (2a7ee9b,
2026-12-28, while Experiment 2 was training) treats an H-score at its largest possible value as not
defined, which takes DTD out of the H-score means of the standard zoo; when it was written the
estimator scores of the new targets had been read, but no fine-tuned accuracy of a new target and no
gap that uses one. The decision to widen the grid and to add targets was made after 14.14 had been
read.

Runs: recipe, seeds (42, 1, 2) and training code (scripts/c6_finetune.py) of 14.14. Experiment 1: 54
cases with one added rate (162 runs), and a second one in the 7 cases where the added rate won (21
runs). Experiment 2: 828 runs at four rates and 81 runs at added rates (DermaMNIST-C 312, Aircraft
312, DTD 285 in all). Together 1,092 new runs, all finished, none with a non-finite loss. Checks
before the campaigns: 8 reruns of recorded C6 runs differ from the record by -0.0626 test and
+0.0107 validation points on average (limits 0.5 and 1.0), and the 16 pilot runs of each new target
passed their gate, which prints no accuracy. Four jobs (12 runs) stopped and were sent again once,
as the design allows: one on DermaMNIST-C (it reached its time limit on a node that then hung) and
three of convnextv2_base.fcmae, two on Aircraft and one on DTD (out of memory on a smaller GPU); all
four then finished. Data: official splits in full, training, validation and test: DermaMNIST-C
8,215, 573 and 1,227 images, with 77.26% of the test images in one class, Aircraft 3,334, 3,333 and
3,333, DTD 1,880 each. DTD has equal images in two official splits (training and validation 2,
training and test 1, validation and test 6); they were kept. The analysis (cluster job 13101253)
recomputes every accuracy from the saved predictions and stops unless it reproduces the gold and the
outcomes of 14.14; it did.

Files (md5): docs/paperB_vision_extension_design.md bec1021f6dab82bc4758ef137861b6a3,
docs/paperB_vision_extension_amendment1.md 41d69a735d3b86f02c1aa14f9e315c2b,
docs/paperB_vision_extension_amendment2.md 4e53398e420c6a846115c07cad39c7d5,
scripts/c6x_setup_data.py 83ec06b755d9b49a86b4c8b6fb999ab0, scripts/c6x_cases.py
4644c03f9ce14225544b25ee5c70be0a, scripts/c6x_finetune.py 7e7957c7f1d72d13a67fb0884c47fa5e,
scripts/c6x_frozen.py cd2f53dbcf3d39ba525a2aa34318a799, scripts/c6x_hscore_ceiling.py
b94bfded505fd996af69241b9cc043a0, scripts/c6_finetune.py fb6e5c78eaef09be8754e08b8274d887,
slurm/generators/gen_c6x.sh eae7b192760b46f0edec15dfa0edc4b3, tools/run_c6x.sh
21d65769f45bb28ee8ae9edf9b567cd2, analysis/paperB_c6x_gates.py 1b00bce897d5d19c2fa4cb88e83fe34e,
analysis/paperB_vision_extension.py e6b141ebfc2bf217226416789b08c83d, analysis/paperB_c6_posthoc.py
d258ffae6ac0d66e91ee71e32465dc2e, analysis/intervals.py 967f98569941d0c66223244dd6698543,
tests/test_c6x_campaign.py aadc7a52c86909d199f46eb140236408, tests/test_c6x_frozen.py
277353cf01981cb129f097e3a34fe49a, tests/test_c6x_hscore_ceiling.py d5581331caa3b5cc04d57a28724211bc,
tests/test_c6x_setup_data.py 114417c8f8b9a1b69882d913afb338df, tests/test_paperB_vision_extension.py
6003cf5941d975ca45a900631faf1b18, vision_extension.md 02c445712670fddbcfb95885a8b2f910,
vision_extension_gold.tsv 07ecaa327e1340033894ead822caf5d1, rerun_gate.md
6f9f774bb0f9aa89190949616f189784, c6x_splits.tsv 2ac593dacfbf82b1e2f1c61d06d05a79. The data files
are listed in the report.

Recorded lines this concerns, quoted (section in brackets):

- (14.14) "each cell (standard Pets 9 of 11), and the design does not extend the grid; zoo type is not a single"
- (14.20) "LogME, both inconclusive. On the heterogeneous zoo it is +0.3992 [+0.0490, +0.8317] and +0.3782"
- (15.27) "mean gaps are smaller, +0.3790 for H-score (was +0.3992) and +0.3344 for LogME (was +0.3782). On"

Report, verbatim, headings lowered three levels:

#### Paper B experiments 1 and 2: wider rates and harder vision targets

Design docs/paperB_vision_extension_design.md bec1021f6dab82bc4758ef137861b6a3, amendment 1 41d69a735d3b86f02c1aa14f9e315c2b. Script md5 e6b141ebfc2bf217226416789b08c83d. Evidence class: pre-specified.

Inputs: paperB_c6_vision_gold.tsv b5bdd82cc27c71dd81628bf9d213e63d, paperB_c6_vision.tsv 3428cf54656de1aa72feeb2f663dfbcf, c6x_frozen_standard_dermamnist_c.tsv 48de9c8af21d171a433294fa482ef7a7, c6x_frozen_standard_aircraft.tsv 82745e9717ff262023835fed5214a720, c6x_frozen_standard_dtd.tsv 9aa280757bcf29dec8edeb325b31cfa1, c6x_frozen_hetero_dermamnist_c.tsv bf99f818f19a7991a06b0b1281759a06, c6x_frozen_hetero_aircraft.tsv d7315f264e81c6f7e680f75aca60577b, c6x_frozen_hetero_dtd.tsv 6b6abf8052a97bf0c7c2f154b492decb. Runs: 828 recorded, 1092 new; every accuracy recomputed from the saved predictions. Reproduced first: the gold and the outcomes of 14.14.

Final gold: vision_extension_gold.tsv 07ecaa327e1340033894ead822caf5d1.

##### Experiment 1: rates beyond the edge

Finished targets: cifar100, pets, eurosat, bloodmnist. Not finished, so with the 3 recorded rates: none. "Before" is the gold of the 3 recorded rates with exact ties at the smaller rate (amendment 1); "recorded" is 14.14, printed where it differs from "before".

###### Cases with an added rate

| zoo | target | model | added rates | best rate, before | after | validation, before | after | test, before | after | still at an edge |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | cifar100 | resnet50 | 3e-05 | 0.0001 | 0.0001 | 76.83 | 76.83 | 76.09 | 76.09 | no |
| standard | cifar100 | resnet101 | 3e-05 | 0.0001 | 0.0001 | 80.00 | 80.00 | 78.34 | 78.34 | no |
| standard | cifar100 | resnet152 | 3e-05 | 0.0001 | 0.0001 | 80.07 | 80.07 | 79.07 | 79.07 | no |
| standard | cifar100 | mnasnet1_0 | 0.003 | 0.001 | 0.001 | 73.80 | 73.80 | 72.59 | 72.59 | no |
| standard | cifar100 | inception_v3 | 3e-05 | 0.0001 | 0.0001 | 77.75 | 77.75 | 76.78 | 76.78 | no |
| standard | pets | resnet34 | 3e-05 | 0.0001 | 0.0001 | 93.70 | 93.70 | 91.89 | 91.89 | no |
| standard | pets | resnet50 | 3e-05 | 0.0001 | 0.0001 | 94.57 | 94.57 | 92.34 | 92.34 | no |
| standard | pets | resnet101 | 3e-05 | 0.0001 | 0.0001 | 93.80 | 93.80 | 92.53 | 92.53 | no |
| standard | pets | resnet152 | 1e-05, 3e-05 | 0.0001 | 3e-05 | 94.16 | 95.15 | 92.15 | 92.56 | no |
| standard | pets | densenet121 | 3e-05 | 0.0001 | 0.0001 | 93.07 | 93.07 | 90.94 | 90.94 | no |
| standard | pets | densenet169 | 3e-05 | 0.0001 | 0.0001 | 93.61 | 93.61 | 92.23 | 92.23 | no |
| standard | pets | densenet201 | 3e-05 | 0.0001 | 0.0001 | 94.11 | 94.11 | 92.75 | 92.75 | no |
| standard | pets | mnasnet1_0 | 0.003 | 0.001 | 0.001 | 91.21 | 91.21 | 89.25 | 89.25 | no |
| standard | pets | inception_v3 | 3e-05 | 0.0001 | 0.0001 | 94.43 | 94.43 | 92.77 | 92.77 | no |
| standard | eurosat | resnet50 | 3e-05 | 0.0001 | 0.0001 | 98.28 | 98.28 | 98.55 | 98.55 | no |
| standard | eurosat | resnet101 | 3e-05 | 0.0001 | 0.0001 | 98.22 | 98.22 | 98.53 | 98.53 | no |
| standard | eurosat | resnet152 | 1e-05, 3e-05 | 0.0001 | 3e-05 | 98.22 | 98.30 | 98.52 | 98.57 | no |
| standard | eurosat | densenet169 | 3e-05 | 0.0001 | 0.0001 | 98.48 | 98.48 | 98.50 | 98.50 | no |
| standard | eurosat | densenet201 | 3e-05 | 0.0001 | 0.0001 | 98.35 | 98.35 | 98.37 | 98.37 | no |
| standard | eurosat | googlenet | 0.003 | 0.001 | 0.001 | 98.05 | 98.05 | 98.10 | 98.10 | no |
| standard | eurosat | inception_v3 | 3e-05 | 0.0001 | 0.0001 | 98.08 | 98.08 | 98.20 | 98.20 | no |
| standard | bloodmnist | resnet101 | 1e-05, 3e-05 | 0.0001 | 3e-05 | 99.32 | 99.34 | 99.12 | 99.16 | no |
| standard | bloodmnist | densenet169 | 3e-05 | 0.0001 | 0.0001 | 99.40 | 99.40 | 99.13 | 99.13 | no |
| standard | bloodmnist | densenet201 | 3e-05 | 0.0001 | 0.0001 | 99.45 | 99.45 | 99.09 | 99.09 | no |
| standard | bloodmnist | googlenet | 0.003 | 0.001 | 0.001 | 99.18 | 99.18 | 99.15 | 99.15 | no |
| standard | bloodmnist | inception_v3 | 0.003 | 0.001 | 0.001 | 99.47 | 99.47 | 99.01 | 99.01 | no |
| hetero | cifar100 | deit_base_patch16_224.fb_in1k | 0.0003 | 0.0001 | 0.0001 | 87.23 | 87.23 | 86.15 | 86.15 | no |
| hetero | cifar100 | vit_base_patch16_224.mae | 0.0003 | 0.0001 | 0.0001 | 77.75 | 77.75 | 76.82 | 76.82 | no |
| hetero | cifar100 | vit_base_patch14_dinov2.lvd142m | 3e-06 | 1e-05 | 1e-05 | 91.60 | 91.60 | 90.92 | 90.92 | no |
| hetero | cifar100 | vit_base_patch16_clip_224.openai | 3e-06 | 1e-05 | 1e-05 | 86.80 | 86.80 | 85.50 | 85.50 | no |
| hetero | cifar100 | vit_base_patch16_clip_224.laion2b | 3e-06 | 1e-05 | 1e-05 | 88.07 | 88.07 | 87.01 | 87.01 | no |
| hetero | cifar100 | convnext_base.fb_in1k | 0.0003, 0.001 | 0.0001 | 0.0003 | 86.22 | 86.53 | 84.68 | 84.80 | no |
| hetero | cifar100 | convnext_base.fb_in22k_ft_in1k | 0.0003 | 0.0001 | 0.0001 | 91.93 | 91.93 | 91.04 | 91.04 | no |
| hetero | pets | deit_base_patch16_224.fb_in1k | 0.0003 | 0.0001 | 0.0001 | 95.61 | 95.61 | 93.89 | 93.89 | no |
| hetero | pets | vit_base_patch16_224.dino | 0.0003 | 0.0001 | 0.0001 | 93.16 | 93.16 | 92.34 | 92.34 | no |
| hetero | pets | vit_base_patch16_224.mae | 0.0003 | 0.0001 | 0.0001 | 92.35 | 92.35 | 90.96 | 90.96 | no |
| hetero | pets | vit_base_patch14_dinov2.lvd142m | 3e-06 | 1e-05 | 1e-05 | 95.43 | 95.43 | 94.76 | 94.76 | no |
| hetero | pets | convnext_base.fb_in1k | 0.0003 | 0.0001 | 0.0001 | 96.42 | 96.42 | 94.86 | 94.86 | no |
| hetero | pets | convnext_base.fb_in22k_ft_in1k | 0.0003 | 0.0001 | 0.0001 | 96.11 | 96.11 | 94.59 | 94.59 | no |
| hetero | eurosat | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.0003 | 0.0001 | 0.0001 | 98.60 | 98.60 | 98.68 | 98.68 | no |
| hetero | eurosat | deit_base_patch16_224.fb_in1k | 0.0003 | 0.0001 | 0.0001 | 98.55 | 98.55 | 98.63 | 98.63 | no |
| hetero | eurosat | vit_base_patch16_224.mae | 0.0003 | 0.0001 | 0.0001 | 98.27 | 98.27 | 98.27 | 98.27 | no |
| hetero | eurosat | vit_base_patch16_clip_224.openai | 3e-06 | 1e-05 | 1e-05 | 98.52 | 98.52 | 98.54 | 98.54 | no |
| hetero | eurosat | convnext_base.fb_in1k | 0.0003, 0.001 | 0.0001 | 0.0003 | 98.35 | 98.45 | 98.40 | 98.59 | no |
| hetero | eurosat | convnext_base.fb_in22k_ft_in1k | 0.0003, 0.001 | 0.0001 | 0.0003 | 98.45 | 98.48 | 98.52 | 98.71 | no |
| hetero | eurosat | convnextv2_base.fcmae | 3e-06 | 1e-05 | 1e-05 | 96.03 | 96.03 | 95.93 | 95.93 | no |
| hetero | eurosat | convnext_base.clip_laiona | 3e-06 | 1e-05 | 1e-05 | 98.37 | 98.37 | 98.41 | 98.41 | no |
| hetero | bloodmnist | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.0003 | 0.0001 | 0.0001 | 99.34 | 99.34 | 98.97 | 98.97 | no |
| hetero | bloodmnist | deit_base_patch16_224.fb_in1k | 3e-06 | 1e-05 | 1e-05 | 99.30 | 99.30 | 99.07 | 99.07 | no |
| hetero | bloodmnist | vit_base_patch16_224.dino | 0.0003 | 0.0001 | 0.0001 | 99.26 | 99.26 | 99.02 | 99.02 | no |
| hetero | bloodmnist | vit_base_patch14_dinov2.lvd142m | 3e-06 | 1e-05 | 1e-05 | 99.32 | 99.32 | 99.09 | 99.09 | no |
| hetero | bloodmnist | vit_base_patch16_clip_224.laion2b | 3e-06 | 1e-05 (recorded 3e-05) | 1e-05 | 99.30 | 99.30 | 99.00 (recorded 99.03) | 99.00 | no |
| hetero | bloodmnist | convnext_base.clip_laion2b | 3e-06 | 1e-05 (recorded 3e-05) | 1e-05 | 99.18 | 99.18 | 98.96 (recorded 99.07) | 98.96 | no |
| hetero | bloodmnist | convnext_base.clip_laiona | 1e-06, 3e-06 | 1e-05 | 3e-06 | 99.12 | 99.14 | 99.10 | 98.95 | no |

###### Cases at an edge and change of the gold

| zoo | target | at an edge, before | after | best rate changed | tau-b, old and new gold | best model, before | after |
|---|---|---|---|---|---|---|---|
| standard | cifar100 | 5 of 11 | 0 | 0 | +1.0000 | resnet152 | resnet152 |
| standard | pets | 9 of 11 | 0 | 1 | +0.8909 | inception_v3 | inception_v3 |
| standard | eurosat | 7 of 11 | 0 | 1 | +0.9259 | resnet50 | resnet152 |
| standard | bloodmnist | 5 of 11 | 0 | 1 | +0.8909 | googlenet | resnet101 |
| hetero | cifar100 | 7 of 12 | 0 | 1 | +0.9697 | vit_base_patch16_224.augreg_in21k_ft_in1k | vit_base_patch16_224.augreg_in21k_ft_in1k |
| hetero | pets | 6 of 12 | 0 | 0 | +1.0000 | convnext_base.fb_in1k | convnext_base.fb_in1k |
| hetero | eurosat | 8 of 12 | 0 | 2 | +0.5938 | vit_base_patch16_224.augreg_in21k_ft_in1k | convnext_base.fb_in22k_ft_in1k |
| hetero | bloodmnist | 7 (recorded 5) of 12 | 0 | 1 (recorded 3) | +0.7231 (recorded +0.4961) | convnext_base.fb_in22k_ft_in1k | convnext_base.fb_in22k_ft_in1k |

###### Correlations and picks, mean gold (single-seed range)

| zoo | target | gold | rho_ref | estimator | rho_tuned | gap | top-1 | regret |
|---|---|---|---|---|---|---|---|---|
| standard | cifar100 | before | +0.7455 (+0.7091 to +0.7727) | hscore | +0.7727 (+0.7364 to +0.8000) | -0.3455 (-0.3727 to -0.3091) | yes (yes to yes) | 0.00 (0.00 to 0.00) |
| standard | cifar100 | before | +0.7455 (+0.7091 to +0.7727) | logme | +0.7545 (+0.7182 to +0.8000) | -0.2455 (-0.2909 to -0.2091) | no (no to no) | 0.72 (0.49 to 1.10) |
| standard | cifar100 | after | +0.7455 (+0.7091 to +0.7727) | hscore | +0.7727 (+0.7364 to +0.8000) | -0.3455 (-0.3727 to -0.3091) | yes (yes to yes) | 0.00 (0.00 to 0.00) |
| standard | cifar100 | after | +0.7455 (+0.7091 to +0.7727) | logme | +0.7545 (+0.7182 to +0.8000) | -0.2455 (-0.2909 to -0.2091) | no (no to no) | 0.72 (0.49 to 1.10) |
| standard | pets | before | +0.8364 (+0.7517 to +0.8383) | hscore | +0.7000 (+0.5695 to +0.6970) | +0.0727 (+0.0757 to +0.2032) | yes (no to yes) | 0.00 (0.00 to 0.30) |
| standard | pets | before | +0.8364 (+0.7517 to +0.8383) | logme | +0.7455 (+0.6378 to +0.7563) | -0.0727 (-0.0835 to +0.0349) | yes (no to yes) | 0.00 (0.00 to 0.30) |
| standard | pets | after | +0.9182 (+0.7909 to +0.9182) | hscore | +0.7636 (+0.6545 to +0.7182) | +0.0091 (+0.0545 to +0.1182) | yes (no to yes) | 0.00 (0.00 to 0.44) |
| standard | pets | after | +0.9182 (+0.7909 to +0.9182) | logme | +0.8182 (+0.7182 to +0.7818) | -0.1455 (-0.1091 to -0.0455) | yes (no to yes) | 0.00 (0.00 to 0.44) |
| standard | eurosat | before | +0.4749 (+0.4406 to +0.6849) | hscore | +0.7517 (+0.6347 to +0.7107) | -0.1913 (-0.1503 to -0.0743) | no (no to yes) | 0.02 (0.00 to 0.20) |
| standard | eurosat | before | +0.4749 (+0.4406 to +0.6849) | logme | +0.4100 (+0.2825 to +0.4055) | -0.1412 (-0.1367 to -0.0137) | no (no to yes) | 0.02 (0.00 to 0.20) |
| standard | eurosat | after | +0.4795 (+0.4406 to +0.6333) | hscore | +0.7517 (+0.6347 to +0.8000) | -0.1913 (-0.2396 to -0.0743) | no (no to yes) | 0.04 (0.00 to 0.20) |
| standard | eurosat | after | +0.4795 (+0.4406 to +0.6333) | logme | +0.4100 (+0.2825 to +0.5455) | -0.1412 (-0.2767 to -0.0137) | no (no to yes) | 0.04 (0.00 to 0.20) |
| standard | bloodmnist | before | +0.2273 (-0.0961 to +0.1007) | hscore | +0.0182 (-0.2563 to +0.4612) | +0.5000 (+0.0570 to +0.7745) | no (no to no) | 0.03 (0.06 to 0.12) |
| standard | bloodmnist | before | +0.2273 (-0.0961 to +0.1007) | logme | -0.1000 (-0.3616 to +0.1553) | +0.1818 (-0.0734 to +0.4434) | no (no to no) | 0.03 (0.06 to 0.12) |
| standard | bloodmnist | after | +0.2909 (+0.0320 to +0.1007) | hscore | +0.2091 (-0.2151 to +0.4668) | +0.3091 (+0.0514 to +0.7333) | yes (no to yes) | 0.00 (0.00 to 0.12) |
| standard | bloodmnist | after | +0.2909 (+0.0320 to +0.1007) | logme | +0.0909 (-0.1968 to +0.1602) | -0.0091 (-0.0784 to +0.2786) | yes (no to yes) | 0.00 (0.00 to 0.12) |
| hetero | cifar100 | before | +0.8741 (+0.8531 to +0.9021) | hscore | +0.8252 (+0.8112 to +0.8322) | +0.0350 (+0.0280 to +0.0490) | no (no to yes) | 0.04 (0.00 to 0.38) |
| hetero | cifar100 | before | +0.8741 (+0.8531 to +0.9021) | logme | +0.9091 (+0.9021 to +0.9231) | -0.0140 (-0.0280 to -0.0070) | no (no to yes) | 0.04 (0.00 to 0.38) |
| hetero | cifar100 | after | +0.8881 (+0.8531 to +0.9021) | hscore | +0.8392 (+0.8112 to +0.8322) | +0.0210 (+0.0280 to +0.0490) | no (no to yes) | 0.04 (0.00 to 0.38) |
| hetero | cifar100 | after | +0.8881 (+0.8531 to +0.9021) | logme | +0.9301 (+0.9021 to +0.9231) | -0.0350 (-0.0280 to -0.0070) | no (no to yes) | 0.04 (0.00 to 0.38) |
| hetero | pets | before | +0.7692 (+0.6970 to +0.7762) | hscore | +0.8531 (+0.7426 to +0.8811) | +0.0629 (+0.0350 to +0.1735) | yes (no to yes) | 0.00 (0.00 to 0.33) |
| hetero | pets | before | +0.7692 (+0.6970 to +0.7762) | logme | +0.8601 (+0.7285 to +0.8741) | +0.0699 (+0.0559 to +0.2015) | yes (no to yes) | 0.00 (0.00 to 0.33) |
| hetero | pets | after | +0.7692 (+0.6970 to +0.7762) | hscore | +0.8531 (+0.7426 to +0.8811) | +0.0629 (+0.0350 to +0.1735) | yes (no to yes) | 0.00 (0.00 to 0.33) |
| hetero | pets | after | +0.7692 (+0.6970 to +0.7762) | logme | +0.8601 (+0.7285 to +0.8741) | +0.0699 (+0.0559 to +0.2015) | yes (no to yes) | 0.00 (0.00 to 0.33) |
| hetero | eurosat | before | +0.7123 (+0.5385 to +0.7671) | hscore | +0.4421 (+0.2797 to +0.5254) | +0.4110 (+0.3278 to +0.5734) | no (no to yes) | 0.10 (0.00 to 0.31) |
| hetero | eurosat | before | +0.7123 (+0.5385 to +0.7671) | logme | +0.4526 (+0.3077 to +0.4869) | +0.3516 (+0.3173 to +0.4965) | no (no to yes) | 0.10 (0.00 to 0.31) |
| hetero | eurosat | after | +0.4386 (+0.3363 to +0.6561) | hscore | +0.1404 (-0.0035 to +0.4000) | +0.7128 (+0.4531 to +0.8566) | no (no to yes) | 0.13 (0.00 to 0.31) |
| hetero | eurosat | after | +0.4386 (+0.3363 to +0.6561) | logme | +0.0386 (-0.0806 to +0.3018) | +0.7656 (+0.5024 to +0.8848) | no (no to yes) | 0.13 (0.00 to 0.31) |
| hetero | bloodmnist | recorded | -0.1333 (-0.6277 to +0.2772) | hscore | -0.1509 (-0.5036 to +0.2035) | +1.0879 (+0.7336 to +1.4407) | no (no to no) | 0.19 (0.20 to 0.29) |
| hetero | bloodmnist | recorded | -0.1333 (-0.6277 to +0.2772) | logme | -0.1684 (-0.5462 to +0.2211) | +1.1055 (+0.7160 to +1.4832) | no (no to no) | 0.19 (0.20 to 0.29) |
| hetero | bloodmnist | before | -0.0595 (-0.4725 to +0.1818) | hscore | -0.0701 (-0.3624 to +0.1329) | +1.0071 (+0.8042 to +1.2995) | no (no to no) | 0.19 (0.20 to 0.29) |
| hetero | bloodmnist | before | -0.0595 (-0.4725 to +0.1818) | logme | +0.0070 (-0.3091 to +0.1748) | +0.9301 (+0.7622 to +1.2462) | no (no to no) | 0.19 (0.20 to 0.29) |
| hetero | bloodmnist | after | +0.1156 (-0.2650 to +0.2382) | hscore | -0.0981 (-0.3640 to +0.1086) | +1.0351 (+0.8285 to +1.3010) | no (no to no) | 0.19 (0.20 to 0.29) |
| hetero | bloodmnist | after | +0.1156 (-0.2650 to +0.2382) | logme | -0.0210 (-0.3110 to +0.1436) | +0.9581 (+0.7935 to +1.2480) | no (no to no) | 0.19 (0.20 to 0.29) |

###### Mean gap per zoo

95% cluster bootstrap over the targets (20,000 resamples, random.Random(0)), then the leave-one-target-out range. An interval that spans zero is inconclusive.

| zoo | estimator | targets | before | after | after minus before | interval, after | interval, difference |
|---|---|---|---|---|---|---|---|
| standard | hscore | 4 | +0.0090 [-0.2684, +0.3272]; -0.1547 to +0.1271 | -0.0547 [-0.2684, +0.1840]; -0.1759 to +0.0423 | -0.0636 [-0.1432, +0.0000]; -0.0848 to -0.0212 | inconclusive | inconclusive |
| standard | hscore | 3, without BloodMNIST | -0.1547 [-0.3455, +0.0727]; -0.2684 to -0.0593 | -0.1759 [-0.3455, +0.0091]; -0.2684 to -0.0911 | -0.0212 [-0.0636, +0.0000]; -0.0318 to +0.0000 | inconclusive | inconclusive |
| standard | logme | 4 | -0.0694 [-0.2023, +0.1011]; -0.1531 to -0.0107 | -0.1353 [-0.2194, -0.0432]; -0.1774 to -0.0986 | -0.0659 [-0.1432, +0.0000]; -0.0879 to -0.0242 | below zero | inconclusive |
| standard | logme | 3, without BloodMNIST | -0.1531 [-0.2455, -0.0727]; -0.1933 to -0.1070 | -0.1774 [-0.2455, -0.1412]; -0.1955 to -0.1433 | -0.0242 [-0.0727, +0.0000]; -0.0364 to +0.0000 | below zero | inconclusive |
| hetero | hscore | 4 | +0.3790 [+0.0490, +0.7711]; +0.1696 to +0.4937 (recorded +0.3992 [+0.0490, +0.8317]; +0.1696 to +0.5206) | +0.4580 [+0.0420, +0.8740]; +0.2656 to +0.6036 | +0.0789 [-0.0070, +0.2263]; +0.0047 to +0.1099 | above zero | inconclusive |
| hetero | hscore | 3, without BloodMNIST | +0.1696 [+0.0350, +0.4110]; +0.0490 to +0.2370 | +0.2656 [+0.0210, +0.7128]; +0.0420 to +0.3879 | +0.0959 [-0.0140, +0.3018]; -0.0070 to +0.1509 | above zero | inconclusive |
| hetero | logme | 4 | +0.3344 [+0.0280, +0.7150]; +0.1358 to +0.4505 (recorded +0.3782 [+0.0280, +0.8466]; +0.1358 to +0.5090) | +0.4397 [+0.0175, +0.8618]; +0.2669 to +0.5979 | +0.1053 [-0.0105, +0.3105]; +0.0023 to +0.1474 | above zero | inconclusive |
| hetero | logme | 3, without BloodMNIST | +0.1358 [-0.0140, +0.3516]; +0.0280 to +0.2107 | +0.2669 [-0.0350, +0.7656]; +0.0175 to +0.4178 | +0.1310 [-0.0210, +0.4140]; -0.0105 to +0.2070 | inconclusive | inconclusive |

##### Experiment 2: harder targets

Finished new targets: dermamnist_c, aircraft, dtd.

###### Rates, steps, edges and cases below the frozen reference

| zoo | target | best rates | steps per run | at an edge | below the reference |
|---|---|---|---|---|---|
| standard | dermamnist_c | 0.0001 x1, 0.0003 x3, 0.001 x7 | 1,280 | 0 of 11 | 0 of 11 |
| standard | aircraft | 0.0003 x3, 0.001 x7, 0.003 x1 | 520 | 0 of 11 | 0 of 11 |
| standard | dtd | 0.0001 x4, 0.0003 x6, 0.001 x1 | 290 | 0 of 11 | 3 of 11 |
| hetero | dermamnist_c | 3e-06 x1, 1e-05 x1, 3e-05 x9, 0.001 x1 | 1,280 | 0 of 12 | 1 of 12 |
| hetero | aircraft | 3e-05 x4, 0.0001 x5, 0.0003 x3 | 520 | 0 of 12 | 0 of 12 |
| hetero | dtd | 1e-05 x1, 3e-05 x5, 0.0001 x5, 0.0003 x1 | 290 | 0 of 12 | 5 of 12 |

###### Outcomes per target, mean gold (single-seed range)

Models tied at rank 1 of a score share its top-1 and regret.

| zoo | target | rho_ref | estimator | rho_frozen | rho_tuned | gap | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|
| standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | hscore | +0.4374 | +0.6059 (+0.1926 to +0.6606) | -0.1686 (-0.2232 to +0.2448) | resnet101 | no (no to yes) | 0.27 (0.00 to 0.81) |
| standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | logme | +0.6469 | +0.5330 (+0.2349 to +0.6287) | +0.1139 (+0.0182 to +0.4121) | resnet101 | no (no to yes) | 0.27 (0.00 to 0.81) |
| standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | sfda | +0.6241 | +0.6424 (+0.2114 to +0.7836) | -0.0182 (-0.1595 to +0.4128) | resnet152 | no (no to no) | 0.76 (0.65 to 1.14) |
| standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | transrate | +0.0228 | +0.3736 (+0.0188 to +0.6210) | -0.3508 (-0.5982 to +0.0040) | inception_v3 | no (no to no) | 0.65 (0.33 to 1.22) |
| standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | gbc | +0.3554 | +0.2597 (+0.0594 to +0.3872) | +0.0957 (-0.0319 to +0.2960) | mobilenet_v2 | no (no to no) | 0.87 (0.90 to 1.14) |
| standard | aircraft | +0.4909 (+0.4182 to +0.7091) | hscore | +0.1000 | +0.4000 (+0.3091 to +0.4364) | -0.3000 (-0.3364 to -0.2091) | resnet50 | no (no to no) | 3.08 (2.79 to 3.78) |
| standard | aircraft | +0.4909 (+0.4182 to +0.7091) | logme | +0.0636 | +0.4182 (+0.3455 to +0.4455) | -0.3545 (-0.3818 to -0.2818) | inception_v3 | no (no to yes) | 0.39 (0.00 to 1.02) |
| standard | aircraft | +0.4909 (+0.4182 to +0.7091) | sfda | +0.0545 | +0.5818 (+0.4909 to +0.6000) | -0.5273 (-0.5455 to -0.4364) | inception_v3 | no (no to yes) | 0.39 (0.00 to 1.02) |
| standard | aircraft | +0.4909 (+0.4182 to +0.7091) | transrate | +0.0273 | +0.1091 (+0.0364 to +0.1818) | -0.0818 (-0.1545 to -0.0091) | resnet101 | no (no to no) | 2.33 (2.25 to 2.64) |
| standard | aircraft | +0.4909 (+0.4182 to +0.7091) | gbc | -0.0364 | -0.0182 (-0.2000 to +0.0818) | -0.0182 (-0.1182 to +0.1636) | inception_v3 | no (no to yes) | 0.39 (0.00 to 1.02) |
| standard | dtd | +0.6970 (+0.4419 to +0.7545) | hscore | not defined | | | | | |
| standard | dtd | +0.6970 (+0.4419 to +0.7545) | logme | not defined | | | | | |
| standard | dtd | +0.6970 (+0.4419 to +0.7545) | sfda | +0.2765 | +0.7358 (+0.5686 to +0.7628) | -0.4593 (-0.4863 to -0.2921) | densenet201 = inception_v3 = resnet101 = resnet152 = resnet50 | 0.20 (0.20 to 0.20) | 0.76 (0.72 to 1.22) |
| standard | dtd | +0.6970 (+0.4419 to +0.7545) | transrate | -0.1636 | +0.2961 (+0.1185 to +0.4055) | -0.4598 (-0.5691 to -0.2821) | inception_v3 | no (no to no) | 1.19 (0.80 to 1.76) |
| standard | dtd | +0.6970 (+0.4419 to +0.7545) | gbc | +0.4727 | +0.7016 (+0.5740 to +0.6091) | -0.2289 (-0.1364 to -0.1013) | resnet152 | no (no to yes) | 0.69 (0.00 to 1.81) |
| hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | hscore | +0.5315 | +0.6200 (+0.4534 to +0.5044) | -0.0885 (+0.0270 to +0.0780) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 0.57 (0.57 to 0.98) |
| hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | logme | +0.6084 | +0.5779 (+0.3774 to +0.5202) | +0.0305 (+0.0882 to +0.2310) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 0.57 (0.57 to 0.98) |
| hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | sfda | +0.4825 | +0.5534 (+0.4233 to +0.5097) | -0.0709 (-0.0272 to +0.0592) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 0.57 (0.57 to 0.98) |
| hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | transrate | +0.3427 | +0.2837 (+0.1404 to +0.2214) | +0.0589 (+0.1212 to +0.2023) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 0.57 (0.57 to 0.98) |
| hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | gbc | +0.5594 | +0.4168 (+0.2742 to +0.3034) | +0.1426 (+0.2561 to +0.2853) | vit_base_patch16_224.dino | no (no to no) | 0.54 (0.57 to 1.06) |
| hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | hscore | +0.8951 | +0.8881 (+0.8811 to +0.8967) | +0.0070 (-0.0016 to +0.0140) | convnext_base.clip_laiona | yes (no to yes) | 0.00 (0.00 to 0.30) |
| hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | logme | +0.9371 | +0.7762 (+0.7622 to +0.7762) | +0.1608 (+0.1608 to +0.1748) | vit_base_patch14_dinov2.lvd142m | no (no to no) | 4.16 (3.27 to 5.07) |
| hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | sfda | +0.7483 | +0.3986 (+0.3916 to +0.4203) | +0.3497 (+0.3279 to +0.3566) | convnext_base.clip_laiona | yes (no to yes) | 0.00 (0.00 to 0.30) |
| hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | transrate | +0.4266 | +0.0559 (+0.0350 to +0.0629) | +0.3706 (+0.3636 to +0.3915) | vit_base_patch16_224.augreg_in21k_ft_in1k | no (no to no) | 13.32 (12.36 to 14.40) |
| hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | gbc | +0.7692 | +0.6643 (+0.6643 to +0.6713) | +0.1049 (+0.0979 to +0.1049) | vit_base_patch16_clip_224.laion2b | no (no to no) | 7.61 (6.69 to 8.43) |
| hetero | dtd | +0.8601 (+0.8601 to +0.9021) | hscore | +0.7133 | +0.7483 (+0.7343 to +0.7706) | -0.0350 (-0.0573 to -0.0210) | convnext_base.clip_laion2b | no (no to no) | 0.37 (0.43 to 0.69) |
| hetero | dtd | +0.8601 (+0.8601 to +0.9021) | logme | +0.8671 | +0.9510 (+0.8951 to +0.9597) | -0.0839 (-0.0926 to -0.0280) | vit_base_patch14_dinov2.lvd142m | yes (no to yes) | 0.00 (0.00 to 0.64) |
| hetero | dtd | +0.8601 (+0.8601 to +0.9021) | sfda | +0.6573 | +0.4336 (+0.4476 to +0.4615) | +0.2238 (+0.1958 to +0.2098) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 1.31 (1.06 to 2.23) |
| hetero | dtd | +0.8601 (+0.8601 to +0.9021) | transrate | +0.3916 | +0.3706 (+0.3357 to +0.3503) | +0.0210 (+0.0413 to +0.0559) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 1.31 (1.06 to 2.23) |
| hetero | dtd | +0.8601 (+0.8601 to +0.9021) | gbc | +0.9371 | +0.9231 (+0.9021 to +0.9282) | +0.0140 (+0.0089 to +0.0350) | vit_base_patch14_dinov2.lvd142m | yes (no to yes) | 0.00 (0.00 to 0.64) |

Secondary, in no mean: the standard zoo on DTD scored on training plus validation images (3,760).

| zoo | target | rho_ref | estimator | rho_frozen | rho_tuned | gap | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|
| standard | dtd | +0.6970 (+0.4419 to +0.7545) | hscore | +0.2182 | +0.6970 (+0.5831 to +0.7107) | -0.4789 (-0.4925 to -0.3650) | resnet152 | no (no to yes) | 0.69 (0.00 to 1.81) |
| standard | dtd | +0.6970 (+0.4419 to +0.7545) | logme | +0.2818 | +0.7244 (+0.5604 to +0.7472) | -0.4426 (-0.4653 to -0.2785) | resnet152 | no (no to yes) | 0.69 (0.00 to 1.81) |

###### Seed spread against model spread (test points)

| zoo | target | lowest | highest | range | SD across models | mean seed SD | ratio |
|---|---|---|---|---|---|---|---|
| standard | dermamnist_c | 92.01 | 93.29 | 1.28 | 0.39 | 0.35 | 0.91 |
| standard | aircraft | 70.68 | 76.73 | 6.05 | 2.02 | 0.52 | 0.26 |
| standard | dtd | 67.48 | 71.47 | 3.99 | 1.46 | 0.56 | 0.38 |
| hetero | dermamnist_c | 82.02 | 93.83 | 11.82 | 3.14 | 0.63 | 0.20 |
| hetero | aircraft | 26.29 | 83.80 | 57.51 | 15.10 | 2.31 | 0.15 |
| hetero | dtd | 62.06 | 81.12 | 19.06 | 5.38 | 0.56 | 0.11 |

###### DermaMNIST-C with balanced accuracy (secondary)

Mean recall over the classes for the reference and the gold, at the rate chosen by accuracy.

| zoo | target | rho_ref | estimator | rho_frozen | rho_tuned | gap | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|
| standard | dermamnist_c | +0.2273 (+0.0364 to +0.2000) | hscore | +0.1545 | +0.1364 (-0.1000 to +0.3455) | +0.0182 (-0.1909 to +0.2545) | resnet101 | no (no to yes) | 1.44 (0.00 to 4.27) |
| standard | dermamnist_c | +0.2273 (+0.0364 to +0.2000) | logme | +0.4182 | +0.0818 (-0.1727 to +0.1909) | +0.3364 (+0.2273 to +0.5909) | resnet101 | no (no to yes) | 1.44 (0.00 to 4.27) |
| standard | dermamnist_c | +0.2273 (+0.0364 to +0.2000) | sfda | +0.2909 | +0.1636 (+0.0545 to +0.3000) | +0.1273 (-0.0091 to +0.2364) | resnet152 | no (no to no) | 3.17 (2.45 to 5.72) |
| standard | dermamnist_c | +0.2273 (+0.0364 to +0.2000) | transrate | -0.0727 | +0.0182 (-0.0182 to +0.2182) | -0.0909 (-0.2909 to -0.0545) | inception_v3 | no (no to no) | 2.75 (1.32 to 5.60) |
| standard | dermamnist_c | +0.2273 (+0.0364 to +0.2000) | gbc | +0.3000 | +0.1636 (-0.1364 to +0.3000) | +0.1364 (+0.0000 to +0.4364) | mobilenet_v2 | no (no to yes) | 2.44 (0.00 to 5.45) |
| hetero | dermamnist_c | +0.5315 (+0.3497 to +0.5245) | hscore | +0.3776 | +0.4266 (+0.3007 to +0.5035) | -0.0490 (-0.1259 to +0.0769) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 3.39 (2.93 to 4.29) |
| hetero | dermamnist_c | +0.5315 (+0.3497 to +0.5245) | logme | +0.4755 | +0.4406 (+0.3427 to +0.5035) | +0.0350 (-0.0280 to +0.1329) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 3.39 (2.93 to 4.29) |
| hetero | dermamnist_c | +0.5315 (+0.3497 to +0.5245) | sfda | +0.1259 | +0.2517 (+0.0909 to +0.3566) | -0.1259 (-0.2308 to +0.0350) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 3.39 (2.93 to 4.29) |
| hetero | dermamnist_c | +0.5315 (+0.3497 to +0.5245) | transrate | +0.4825 | +0.2448 (+0.1748 to +0.4056) | +0.2378 (+0.0769 to +0.3077) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 3.39 (2.93 to 4.29) |
| hetero | dermamnist_c | +0.5315 (+0.3497 to +0.5245) | gbc | +0.5315 | +0.2657 (+0.1049 to +0.3287) | +0.2657 (+0.2028 to +0.4266) | vit_base_patch16_224.dino | no (no to no) | 6.28 (5.68 to 7.55) |

###### Mean gap over the old and the finished new targets

A target on which a score is not defined enters no mean of that score. Intervals as in Experiment 1.

| zoo | estimator | targets | mean gap | interval |
|---|---|---|---|---|
| standard | hscore | 6 | -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | inconclusive |
| standard | hscore | 5, without BloodMNIST | -0.1993 [-0.3010, -0.0928]; -0.2513 to -0.1627 | below zero |
| standard | logme | 6 | -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | below zero |
| standard | logme | 5, without BloodMNIST | -0.1546 [-0.2891, -0.0090]; -0.2217 to -0.1046 | below zero |
| hetero | hscore | 7 | +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | inconclusive |
| hetero | hscore | 6, without BloodMNIST | +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537 | inconclusive |
| hetero | logme | 7 | +0.2666 [+0.0067, +0.5644]; +0.1513 to +0.3250 | above zero |
| hetero | logme | 6, without BloodMNIST | +0.1513 [-0.0229, +0.4089]; +0.0285 to +0.1984 | inconclusive |

###### DermaMNIST-C and Aircraft side by side

Descriptive: the two targets differ in more than domain shift, so this supports no statement on what causes a gap.

| zoo | quantity | dermamnist_c | aircraft |
|---|---|---|---|
| standard | rho_ref | +0.2146 (+0.0160 to +0.4384) | +0.4909 (+0.4182 to +0.7091) |
| standard | H-score gap | -0.1686 (-0.2232 to +0.2448) | -0.3000 (-0.3364 to -0.2091) |
| standard | LogME gap | +0.1139 (+0.0182 to +0.4121) | -0.3545 (-0.3818 to -0.2818) |
| hetero | rho_ref | +0.5429 (+0.3515 to +0.5009) | +0.7133 (+0.7063 to +0.7285) |
| hetero | H-score gap | -0.0885 (+0.0270 to +0.0780) | +0.0070 (-0.0016 to +0.0140) |
| hetero | LogME gap | +0.0305 (+0.0882 to +0.2310) | +0.1608 (+0.1608 to +0.1748) |

##### Reading rule (H-score, heterogeneous zoo, mean gold)

- (a) gap positive on at least 2 of the 3 new targets: not met. Finished 3 of 3, positive on 1: dermamnist_c -0.0885 (3 of 3 seeds), aircraft +0.0070 (2 of 3 seeds), dtd -0.0350 (0 of 3 seeds).
- (b) interval of the mean gap without BloodMNIST above zero: not met. 6 targets, +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537.
- Beside the rule: gap positive on 4 of 6 targets; mean gap positive on 3 of 3 single-seed golds. When every target's gap is positive, a bootstrap over targets cannot reach zero.
- Old targets with their recorded rates only: none.

Definitions in analysis/paperB_vision_extension.py: the gold is the rate with the most correct
validation images over the 3 seeds, the smaller rate on a tie, scored by test accuracy at that rate
(case(), line 63); the added rates follow next_rates() in scripts/c6x_finetune.py (line 45); gap,
top-1 and regret, with models tied at rank 1 sharing the last two, are in judge() (line 117), and
rho_ref is the Spearman correlation of the frozen reference with the gold; a case is below its
reference if its mean gold has fewer correct test images (below(), line 99); balanced accuracy is
balanced() (line 258); her rule is reading() (line 373). Intervals are cluster_ci() of
analysis/intervals.py (line 18). The seed spread is the mean over models of the sample SD over the 3
seeds, the model spread the population SD of the mean golds (spread() of
analysis/paperB_c6_posthoc.py, line 41). H-scores within 1e-6 of the number of classes minus 1 are
marked not defined by mark() in scripts/c6x_hscore_ceiling.py (line 23). Limits: 3 seeds and at most
7 targets, so intervals over targets are coarse (3 targets have only 10 distinct resamples); the
rate is chosen on the same 3 seeds as the gold, on other images; the new targets were chosen to be
hard, not drawn at random, and differ in more than one respect; 10 epochs on small training sets are
few steps (290 on DTD), and 9 of the 69 new cases stay below their frozen reference;
convnextv2_base.fcmae does not train with every seed (on Aircraft its seeds end at 35.70, 2.28 and
40.89 at the chosen rate; CIFAR-100 in 14.14), and such runs stay in the gold; one recipe per zoo.
The follow-up runs for cases below their reference (Experiment 3), the rerun of the analyses that
depend on the gold, and the resampling of the test images (5e) are not part of this section. 14.14,
14.15, 14.18, 14.19 and 14.20 stay as recorded, on the three-rate gold. How the result enters Paper
B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.29 | Experiments 1 and 2, outcomes and her reading rule | pre-specified (old golds already read; amendment 2 after the estimator scores of the new targets, before any fine-tuned accuracy of a new target was read) | yes | "Evidence class: pre-specified, with two amendments." |
| 14.29 | DermaMNIST-C and Aircraft side by side | descriptive (named in the design) | no | "Descriptive: the two targets differ in more than domain shift, so this supports no statement" |

_Read: her rule for vision (H-score, heterogeneous zoo, mean gold) is not met; both of its parts
fail. (a) asks for a positive gap on at least 2 of the 3 new targets; it is positive on 1 (Aircraft
+0.0070, DermaMNIST-C -0.0885, DTD -0.0350). Two of these signs are not settled: Aircraft is
positive on 2 of 3 single seeds, and DermaMNIST-C on 3 of 3 (+0.0270 to +0.0780) although its gap on
the mean gold is negative; DTD is positive on 0 of 3. (b) asks for an interval above zero without
BloodMNIST; over the 6 targets the mean gap is +0.1134 [-0.0384, +0.3622], inconclusive. Beside the
rule: the gap is positive on 4 of 6 targets, the mean gap is positive on 3 of 3 single-seed golds,
and with one more target left out it lies between -0.0065 and +0.1537. Experiment 1. None of the 54
cases is at an edge of the wider grid, and 7 of them change their best rate. In the heterogeneous
zoo the mean gap over the four old targets goes from +0.3790 to +0.4580 [+0.0420, +0.8740] for
H-score and from +0.3344 to +0.4397 [+0.0175, +0.8618] for LogME, both above zero; the changes,
+0.0789 [-0.0070, +0.2263] and +0.1053 [-0.0105, +0.3105], are inconclusive. So the heterogeneous
mean gap did not shrink when the grid was widened. All four H-score gaps are positive there, so that
interval cannot reach zero, and without BloodMNIST the LogME gap is inconclusive (+0.2669 [-0.0350,
+0.7656]). The largest change is on EuroSAT, where the H-score gap goes from +0.4110 to +0.7128
after two ConvNeXt models move to 0.0003. In the standard zoo the H-score gap stays inconclusive
(-0.0547 [-0.2684, +0.1840]) and the LogME gap, inconclusive before, is below zero (-0.1353
[-0.2194, -0.0432]); both changes are inconclusive. The best model changes on standard EuroSAT and
BloodMNIST and on heterogeneous EuroSAT. Experiment 2. On the three new heterogeneous targets the
H-score gap lies between -0.0885 and +0.0070, on CIFAR-100 and Pets it is +0.0210 and +0.0629, and
the two large gaps are on BloodMNIST (+1.0351) and EuroSAT (+0.7128). LogME has +0.1608 on Aircraft,
+0.0305 on DermaMNIST-C and -0.0839 on DTD. Over all 7 heterogeneous targets the mean gap is +0.2451
[-0.0166, +0.5724] for H-score, inconclusive, and +0.2666 [+0.0067, +0.5644] for LogME, above zero;
without BloodMNIST the LogME gap is +0.1513 [-0.0229, +0.4089], inconclusive. The other three
estimators, for which no mean over targets was planned, have larger gaps on several new targets,
mostly positive in the heterogeneous zoo (SFDA +0.3497 on Aircraft and +0.2238 on DTD, TransRate
+0.3706 on Aircraft, GBC +0.1426 on DermaMNIST-C and +0.1049 on Aircraft) and mostly negative in the
standard zoo (SFDA -0.5273 on Aircraft and -0.4593 on DTD, TransRate -0.3508 on DermaMNIST-C and
-0.4598 on DTD, GBC -0.2289 on DTD). On heterogeneous Aircraft H-score picks the best model; the
picks of LogME, GBC and TransRate lose 4.16, 7.61 and 13.32 points. In the standard zoo the mean gap
over 6 targets is -0.1145 [-0.2751, +0.0742] for H-score, inconclusive, and -0.1303 [-0.2486,
-0.0090] for LogME, below zero. Without BloodMNIST both are below zero (-0.1993 [-0.3010, -0.0928]
and -0.1546 [-0.2891, -0.0090]), so there both scores agree more, on average, with the fine-tuned
ranking than with the frozen one; over all 6 targets this is shown for LogME only. DTD is not in
these means, because H-score is not defined for four and LogME for five of its 11 models; scored on
training plus validation images its gaps are -0.4789 and -0.4426. With balanced accuracy on
DermaMNIST-C (secondary) the H-score gap is +0.0182 in the standard and -0.0490 in the heterogeneous
zoo, the LogME gap +0.3364 and +0.0350. Cautions. On DermaMNIST-C the standard models span 1.28 test
points and the seed spread is 0.91 of the model spread (0.11 to 0.38 in the other five new cells),
so that ranking is noisy. 3 of 11 standard and 5 of 12 heterogeneous models on DTD, and 1 of 12
heterogeneous models on DermaMNIST-C, stay below their frozen reference. The gaps are tested against
seed noise in 14.30: none of the four main vision tests passes there, and the BloodMNIST rankings,
which carry the largest gap, are not reliable._

### 14.30 Seed noise. Is the gap larger than seed noise alone would give? Vision

Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 5): the reliability of
each fine-tuned ranking (5a), the test of the gap against seed noise alone (5b) and the corrected
gap for an appendix (5c), here on the two vision zoos with the final gold of 14.29. Knowledge
tracing, NLP and the check of the test on simulated data (5d) are in 14.28; with this section all 8
main tests are recorded. Design: docs/paperB_seed_noise_and_checks_design.md (commit 5cfe1e3,
2026-12-27). Evidence class: pre-specified: the design and the script (commit fd0b54a, 2026-12-27)
were committed before any run of Experiments 1 and 2. The per-seed golds of the four old targets had
been read before the design, convnextv2_base.fcmae had been singled out in 14.14 after its result
was seen, with the heterogeneous gaps without it, and one rough R, about 0.83 for the heterogeneous
zoo on CIFAR-100, was known. Amendment 2 of 14.29, written after the estimator scores and before any
fine-tuned accuracy of a new target had been read, takes DTD out of the standard-zoo H-score here
too. The run (cluster job 13111662, 2026-12-29) followed the outcomes of 14.29 in the same job
runner; the script had not changed.

Files (md5): docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af,
analysis/paperB_seed_noise.py a9f254f845608d488ff4c9b55748032f, tests/test_paperB_seed_noise.py
b55903bfe1a499fd457d44f501c4ac7e, vision.md d5a79f9dfb9605c328bc92772135b541, vision_reliability.tsv
42f3cb1b1b09e8c48a46fbcfbf5d195b, vision_tests.tsv 1430ad456a85c5ea3bbb2ead8ee85314,
vision_corrected.tsv e3aa703dc2cb5df8d6bd0965449d0317. The data files are listed in the report.

Recorded lines this concerns, quoted (section in brackets):

- (14.28) "would give, for both estimators (four main tests; the four on vision are not run yet). The"

Report, verbatim, headings lowered three levels:

#### Paper B experiments 5a to 5c: vision

Design docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af. Script md5 a9f254f845608d488ff4c9b55748032f. 5d: SIMULATION PASS (benchmark_final/paperB_seed_noise/simulation.md, saved before this run).

Inputs: paperB_c6_vision_gold.tsv b5bdd82cc27c71dd81628bf9d213e63d, paperB_c6_vision.tsv 3428cf54656de1aa72feeb2f663dfbcf, vision_extension_gold.tsv 07ecaa327e1340033894ead822caf5d1, kt_nlp_tests.tsv 4222f0a63b06efe2783ce3178eced817, c6x_frozen_standard_dermamnist_c.tsv 48de9c8af21d171a433294fa482ef7a7, c6x_frozen_standard_aircraft.tsv 82745e9717ff262023835fed5214a720, c6x_frozen_standard_dtd.tsv 9aa280757bcf29dec8edeb325b31cfa1, c6x_frozen_hetero_dermamnist_c.tsv bf99f818f19a7991a06b0b1281759a06, c6x_frozen_hetero_aircraft.tsv d7315f264e81c6f7e680f75aca60577b, c6x_frozen_hetero_dtd.tsv 6b6abf8052a97bf0c7c2f154b492decb.

Reproduced before the test: the 16 gaps of 14.14 on the old gold, within 1e-9.

##### 5a. Reliability of the fine-tuned ranking

Reliable: R at least 0.5 and the lower limit above 0. nan: the score is not defined on that target, which then enters 5a only.

| setting | target | models | seeds | R [95% limits] | reliable | gap, H-score | gap, LogME |
|---|---|---|---|---|---|---|---|
| standard zoo | cifar100 | 11 | 3 | 0.9934 [0.9817, 0.9981] | yes | -0.3455 | -0.2455 |
| standard zoo | pets | 11 | 3 | 0.9836 [0.9545, 0.9952] | yes | +0.0091 | -0.1455 |
| standard zoo | eurosat | 11 | 3 | 0.8955 [0.7101, 0.9694] | yes | -0.1913 | -0.1412 |
| standard zoo | bloodmnist | 11 | 3 | -0.1891 [-2.2983, 0.6522] | no | +0.3091 | -0.0091 |
| standard zoo | dermamnist_c | 11 | 3 | 0.6544 [0.0414, 0.8989] | yes | -0.1686 | +0.1139 |
| standard zoo | aircraft | 11 | 3 | 0.9770 [0.9363, 0.9933] | yes | -0.3000 | -0.3545 |
| standard zoo | dtd | 11 | 3 | 0.9431 [0.8422, 0.9834] | yes | nan | nan |
| heterogeneous zoo | cifar100 | 12 | 3 | 0.8314 [0.5538, 0.9473] | yes | +0.0210 | -0.0350 |
| heterogeneous zoo | pets | 12 | 3 | 0.9863 [0.9637, 0.9957] | yes | +0.0629 | +0.0699 |
| heterogeneous zoo | eurosat | 12 | 3 | 0.6512 [0.0769, 0.8909] | yes | +0.7128 | +0.7656 |
| heterogeneous zoo | bloodmnist | 12 | 3 | 0.5353 [-0.2299, 0.8547] | no | +1.0351 | +0.9581 |
| heterogeneous zoo | dermamnist_c | 12 | 3 | 0.9604 [0.8952, 0.9876] | yes | -0.0885 | +0.0305 |
| heterogeneous zoo | aircraft | 12 | 3 | 0.9500 [0.8676, 0.9844] | yes | +0.0070 | +0.1608 |
| heterogeneous zoo | dtd | 12 | 3 | 0.9930 [0.9815, 0.9978] | yes | -0.0350 | -0.0839 |
| heterogeneous zoo without convnextv2_base.fcmae | cifar100 | 11 | 3 | 0.9993 [0.9981, 0.9998] | yes | +0.0273 | -0.0455 |
| heterogeneous zoo without convnextv2_base.fcmae | pets | 11 | 3 | 0.9785 [0.9404, 0.9937] | yes | +0.0818 | +0.0909 |
| heterogeneous zoo without convnextv2_base.fcmae | eurosat | 11 | 3 | 0.8475 [0.5771, 0.9554] | yes | +0.9278 | +0.9966 |
| heterogeneous zoo without convnextv2_base.fcmae | bloodmnist | 11 | 3 | 0.5576 [-0.2271, 0.8706] | no | +1.0822 | +1.0002 |
| heterogeneous zoo without convnextv2_base.fcmae | dermamnist_c | 11 | 3 | 0.6206 [-0.0524, 0.8890] | no | -0.1148 | +0.0399 |
| heterogeneous zoo without convnextv2_base.fcmae | aircraft | 11 | 3 | 0.9964 [0.9901, 0.9990] | yes | -0.0091 | +0.2091 |
| heterogeneous zoo without convnextv2_base.fcmae | dtd | 11 | 3 | 0.9944 [0.9844, 0.9984] | yes | -0.0455 | -0.1091 |

##### 5b. The gap against seed noise alone

2000 fake draws. p: share of fake mean gaps at least as large as the real one. Only the rows "all targets" are the main result; the others do not replace it.

| setting | version | estimator | targets | gap | mean fake gap | 95th percentile of fake gaps | p |
|---|---|---|---|---|---|---|---|
| standard zoo | all targets | hscore | 6 | -0.1145 | +0.1018 | +0.2027 | 1.0000 |
| standard zoo | all targets | logme | 6 | -0.1303 | +0.0357 | +0.1421 | 0.9970 |
| standard zoo | reliable targets only | hscore | 5 | -0.1993 | +0.0152 | +0.0905 | 1.0000 |
| standard zoo | reliable targets only | logme | 5 | -0.1546 | +0.0238 | +0.1013 | 1.0000 |
| standard zoo | without BloodMNIST | hscore | 5 | -0.1993 | +0.0152 | +0.0905 | 1.0000 |
| standard zoo | without BloodMNIST | logme | 5 | -0.1546 | +0.0238 | +0.1013 | 1.0000 |
| heterogeneous zoo | all targets | hscore | 7 | +0.2451 | +0.2108 | +0.3117 | 0.2769 |
| heterogeneous zoo | all targets | logme | 7 | +0.2666 | +0.2128 | +0.3127 | 0.1889 |
| heterogeneous zoo | reliable targets only | hscore | 6 | +0.1134 | +0.1949 | +0.3031 | 0.8931 |
| heterogeneous zoo | reliable targets only | logme | 6 | +0.1513 | +0.1962 | +0.3054 | 0.7491 |
| heterogeneous zoo | without BloodMNIST | hscore | 6 | +0.1134 | +0.1949 | +0.3031 | 0.8931 |
| heterogeneous zoo | without BloodMNIST | logme | 6 | +0.1513 | +0.1962 | +0.3054 | 0.7491 |
| heterogeneous zoo | without convnextv2_base.fcmae | hscore | 7 | +0.2785 | +0.0802 | +0.1533 | 0.0005 |
| heterogeneous zoo | without convnextv2_base.fcmae | logme | 7 | +0.3117 | +0.0794 | +0.1506 | 0.0005 |
| standard zoo | DTD scored on training and validation images | hscore | 7 | -0.1666 | +0.0965 | +0.1867 | 1.0000 |
| standard zoo | DTD scored on training and validation images | logme | 7 | -0.1749 | +0.0391 | +0.1360 | 1.0000 |

Reading of the main tests:

- standard zoo, hscore: could be seed noise, which is not evidence that there is no gap; power in 5d: 8.6% at correlation 0.8 and R 0.3, 24.2% at correlation 0.8 and R 0.6, 79.2% at correlation 0.8 and R 0.9, 35.0% at correlation 0.5 and R 0.3, 75.4% at correlation 0.5 and R 0.6, 99.8% at correlation 0.5 and R 0.9.
- standard zoo, logme: could be seed noise, which is not evidence that there is no gap; power in 5d: 8.6% at correlation 0.8 and R 0.3, 24.2% at correlation 0.8 and R 0.6, 79.2% at correlation 0.8 and R 0.9, 35.0% at correlation 0.5 and R 0.3, 75.4% at correlation 0.5 and R 0.6, 99.8% at correlation 0.5 and R 0.9.
- heterogeneous zoo, hscore: could be seed noise, which is not evidence that there is no gap; power in 5d: 7.2% at correlation 0.8 and R 0.3, 26.6% at correlation 0.8 and R 0.6, 80.2% at correlation 0.8 and R 0.9, 37.0% at correlation 0.5 and R 0.3, 79.8% at correlation 0.5 and R 0.6, 99.8% at correlation 0.5 and R 0.9.
- heterogeneous zoo, logme: could be seed noise, which is not evidence that there is no gap; power in 5d: 7.2% at correlation 0.8 and R 0.3, 26.6% at correlation 0.8 and R 0.6, 80.2% at correlation 0.8 and R 0.9, 37.0% at correlation 0.5 and R 0.3, 79.8% at correlation 0.5 and R 0.6, 99.8% at correlation 0.5 and R 0.9.

##### 5c. Corrected gap (appendix only, no test and no reading)

Reliable targets. The rho_tuned of a target (mean over the estimator seeds) is divided by sqrt(R), or by the square root of the upper limit of R, and limited to between -1 and 1.

| setting | estimator | targets | gap | corrected by R | corrected by the upper limit |
|---|---|---|---|---|---|
| standard zoo | hscore | 5 | -0.1993 | -0.2391 | -0.2090 |
| standard zoo | logme | 5 | -0.1546 | -0.1872 | -0.1625 |
| heterogeneous zoo | hscore | 6 | +0.1134 | +0.0869 | +0.1059 |
| heterogeneous zoo | logme | 6 | +0.1513 | +0.1313 | +0.1446 |

Holm-adjusted p over the 8 main tests (for information, not part of the rule):

| setting | estimator | p | Holm |
|---|---|---|---|
| NLP | hscore | 0.0005 | 0.0040 |
| NLP | logme | 0.0005 | 0.0040 |
| knowledge tracing | hscore | 0.0005 | 0.0040 |
| knowledge tracing | logme | 0.0005 | 0.0040 |
| heterogeneous zoo | logme | 0.1889 | 0.7556 |
| heterogeneous zoo | hscore | 0.2769 | 0.8306 |
| standard zoo | logme | 0.9970 | 1.0000 |
| standard zoo | hscore | 1.0000 | 1.0000 |

Tables (md5): vision_reliability.tsv 42f3cb1b1b09e8c48a46fbcfbf5d195b, vision_tests.tsv 1430ad456a85c5ea3bbb2ead8ee85314, vision_corrected.tsv e3aa703dc2cb5df8d6bd0965449d0317.

Definitions are those of 14.28, in analysis/paperB_seed_noise.py: R and its limits in reliability()
(line 54), the fake draws in fake_means() (line 113), p, the share of fake mean gaps at least as
large as the real one, in noise_test() (line 126), the corrected gap in corrected() (line 148), the
inputs of a vision target in vision_target() (line 384) and the version without one model in
drop_model() (line 371). The estimator scores have one value per target. Limits: the test assumes
the same seed noise for every model of a target, which convnextv2_base.fcmae does not fit (its
CIFAR-100 seeds are 11.06, 6.23 and 77.65, 14.14; its Aircraft seeds at the chosen rate are 35.70,
2.28 and 40.89); in 5d one model at 10 times the seed SD on 1 or 2 of 7 targets lowered the share of
p below 0.05 at correlation 0.5 only from 99.8% to 97.8% and 94.4% (14.28); 3 seeds give a rough
MSE; the noise of the rate choice and of the test images is not in the test. The design names a
version without that model and one without BloodMNIST, not one without both. Two versions outside
the design were computed after these results were read, one without that model and BloodMNIST and
one also without EuroSAT. Their p-values fall on different sides of 0.05, for both estimators; they
are post hoc and are not reported as results.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.30 | 5a to 5c on the two vision zoos | pre-specified (design and script before any run of Experiments 1 and 2; old golds already read; amendment 2 of 14.29 applies) | yes | "were committed before any run of Experiments 1 and 2. The per-seed golds of the four old targets" |

_Read: on vision none of the four main tests passes. In the heterogeneous zoo the mean gap could be
seed noise, which is not evidence that there is no gap. In the standard zoo the gap is negative; the
test only asks whether a gap is larger than seed noise gives, and almost every fake gap is larger
than the real one, so a p near 1 does not say that noise explains it. Main tests (5b). Heterogeneous
zoo, 7 targets: the H-score gap is +0.2451 and seed noise alone gives +0.2108 on average (95th
percentile +0.3117), p 0.2769; the LogME gap is +0.2666 against +0.2128 (+0.3127), p 0.1889.
Standard zoo, 6 targets (DTD not defined): the gaps are -0.1145 and -0.1303, the average fake gaps
+0.1018 and +0.0357, and p is 1.0000 and 0.9970. So of the 8 main tests only the four on knowledge
tracing and NLP pass (14.28; Holm-adjusted p 0.0040 each). The heterogeneous result is sensitive to
one model. Without convnextv2_base.fcmae the average fake gap falls to +0.0802 (H-score) and +0.0794
(LogME), the real gaps are +0.2785 and +0.3117, and p is 0.0005 for both. This row was planned,
because the test assumes equal noise for every model, but the model had been singled out in 14.14
after its result was seen, and by the design the row does not replace the main result. 2 of its 7
rankings are not reliable, BloodMNIST (R 0.5576, lower limit -0.2271) and DermaMNIST-C (0.6206,
-0.0524), and its H-score gap comes from BloodMNIST (+1.0822) and EuroSAT (+0.9278): the other five
targets lie between -0.1148 and +0.0818. The other planned rows do not pass: with reliable targets
only, which here is the same as without BloodMNIST, p is 0.8931 (H-score) and 0.7491 (LogME) in the
heterogeneous zoo and 1.0000 for both in the standard zoo, and it is 1.0000 for both with DTD added
on its secondary scores. Reliability (5a). 12 of 14 rankings are reliable. The two that are not are
BloodMNIST in both zoos (R -0.1891 and 0.5353, lower limits -2.2983 and -0.2299), as Prof. Hazra
expected. She also expected about 0.9 or higher on the other three old targets: the standard zoo
gives 0.9934, 0.9836 and 0.8955 and heterogeneous Pets 0.9863, but heterogeneous CIFAR-100 gives
0.8314 and EuroSAT 0.6512. The new targets lie between 0.6544 and 0.9930. Power. In the simulated
cases with 12 models and 3 seeds (5d), the test finds a gap at correlation 0.8 in 26.6% of repeats
at R 0.6 and in 80.2% at R 0.9, so it can miss a moderate one. Corrected gap (5c, for an appendix,
no test). On reliable targets the heterogeneous gap moves from +0.1134 to +0.0869 (H-score) and from
+0.1513 to +0.1313 (LogME), and the standard one from -0.1993 to -0.2391 and from -0.1546 to
-0.1872._

### 14.31 Checks: one target or model left out, fixed rankings, next-skill readout, corrected PARC

Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 4): four checks on
existing results. 4a: does the mean vision gap keep its sign when one target or one model is left
out. 4b: how do two fixed rankings of the standard zoo, which do not look at the target, compare
with the estimators. 4c: does the knowledge-tracing gap hold with the next-skill readout as the
frozen reference. 4d: PARC with standardized components (15.18) in a table with its gap. Design:
docs/paperB_seed_noise_and_checks_design.md (commit 5cfe1e3, 2026-12-27), committed before the
script (commit 7d6ef9f, 2026-12-27). Evidence classes, fixed in the design: 4a and 4b are
descriptive, on the final vision gold of 14.29; 4c and 4d are retrospective: the values behind 4c
(12.10) and their means had been read before, and so had the correlations behind 4d in 15.18 (with
the fine-tuned gold, and on NLP also with the frozen gold, which fixes the NLP gap). Cluster jobs:
13111663 (4a and 4b), 13040181 (4c), 13040182 (4d). Each step first reproduces recorded numbers
(14.14, 14.2 and 15.18) and stops if one differs; none did.

Files (md5): docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af,
analysis/paperB_vision_checks.py 8a3274b7cbc7dddfcea913d1f1af1fbd,
tests/test_paperB_vision_checks.py d98d27c7bf509f8e84a443af652fff69, 4ab_vision.md
93029b5a3205947467b056258f63ae13, 4c_kt_readout.md 8b79c7ed2b56e6dc3541c6223cd92ef0, 4d_parc.md
50814d83719f0bf53a8517303411dc3b, 4ab_vision_left_out.tsv d31d0ef0792f0f35639f9fcc8f5314e3,
4ab_vision_fixed.tsv 4720bb4800a119e8a348e0c20f91a3e1, 4ab_vision_fixed_means.tsv
644a2a4c8919daa260966d3bf78572dd, 4c_kt_readout_targets.tsv 1bb2cc5fe094f4652f623c6231d086d9,
4c_kt_readout_means.tsv 26ab916b96217e17b6bc87880b458c35, 4d_parc_groups.tsv
4d5cb8fc71e5b665fbaf460fee241232, 4d_parc_means.tsv 22dadc72d5d3aa4a97b84ee4ceb630fe. The data files
are listed in the reports.

Recorded lines this concerns, quoted (section in brackets):

- (12.10) "an L2 penalty of 1e-4; the report also holds a 1e-2 penalty and a next-skill-bias readout. The"

Reports, verbatim, headings lowered three levels:

#### Paper B experiments 4a and 4b: vision checks

Design docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af. Script md5 8a3274b7cbc7dddfcea913d1f1af1fbd. Evidence class: descriptive.

Inputs: paperB_c6_vision_gold.tsv b5bdd82cc27c71dd81628bf9d213e63d, paperB_c6_vision.tsv 3428cf54656de1aa72feeb2f663dfbcf, vision_extension_gold.tsv 07ecaa327e1340033894ead822caf5d1, imagenet_top1.tsv 9e8c13fd40f9de8b06ee62b9cf0fa309, c6x_frozen_standard_dermamnist_c.tsv 48de9c8af21d171a433294fa482ef7a7, c6x_frozen_standard_aircraft.tsv 82745e9717ff262023835fed5214a720, c6x_frozen_standard_dtd.tsv 9aa280757bcf29dec8edeb325b31cfa1, c6x_frozen_hetero_dermamnist_c.tsv bf99f818f19a7991a06b0b1281759a06, c6x_frozen_hetero_aircraft.tsv d7315f264e81c6f7e680f75aca60577b, c6x_frozen_hetero_dtd.tsv 6b6abf8052a97bf0c7c2f154b492decb.

Reproduced first, on the old gold: rho_frozen, rho_tuned, gap, top-1 and regret of 14.14 (2 zoos, 4 targets, 2 estimators), within 1e-9.

##### 4a. Mean gap with one target or one model left out

Gap: rho_frozen minus rho_tuned. With one model left out, every correlation is computed again on the remaining models. A target on which a score is not defined enters no mean of that score. In parentheses: what was left out. Sign changes: the cases in which the mean does not keep the sign of the full mean.

| zoo | estimator | targets | mean gap | left out | smallest | largest | sign changes |
|---|---|---|---|---|---|---|---|
| standard | hscore | 6, all | -0.1145 | one target | -0.1993 (bloodmnist) | -0.0683 (cifar100) | none |
| standard | hscore | 6, all | -0.1145 | one model | -0.2477 (googlenet) | -0.0381 (inception_v3) | none |
| standard | logme | 6, all | -0.1303 | one target | -0.1792 (dermamnist_c) | -0.0855 (aircraft) | none |
| standard | logme | 6, all | -0.1303 | one model | -0.2512 (resnet34) | -0.0423 (resnet101) | none |
| standard | hscore | 5, without BloodMNIST | -0.1993 | one target | -0.2513 (pets) | -0.1627 (cifar100) | none |
| standard | hscore | 5, without BloodMNIST | -0.1993 | one model | -0.2868 (resnet34) | -0.0991 (inception_v3) | none |
| standard | logme | 5, without BloodMNIST | -0.1546 | one target | -0.2217 (dermamnist_c) | -0.1046 (aircraft) | none |
| standard | logme | 5, without BloodMNIST | -0.1546 | one model | -0.2529 (resnet34) | -0.0739 (resnet50) | none |
| hetero | hscore | 7, all | +0.2451 | one target | +0.1134 (bloodmnist) | +0.3006 (dermamnist_c) | none |
| hetero | hscore | 7, all | +0.2451 | one model | +0.1964 (convnext_base.fb_in1k) | +0.2991 (convnext_base.fb_in22k_ft_in1k) | none |
| hetero | logme | 7, all | +0.2666 | one target | +0.1513 (bloodmnist) | +0.3250 (dtd) | none |
| hetero | logme | 7, all | +0.2666 | one model | +0.2062 (convnext_base.fb_in1k) | +0.3117 (convnextv2_base.fcmae) | none |
| hetero | hscore | 6, without BloodMNIST | +0.1134 | one target | -0.0065 (eurosat) | +0.1537 (dermamnist_c) | eurosat |
| hetero | hscore | 6, without BloodMNIST | +0.1134 | one model | +0.0784 (vit_base_patch16_clip_224.openai) | +0.1452 (vit_base_patch16_224.mae) | none |
| hetero | logme | 6, without BloodMNIST | +0.1513 | one target | +0.0285 (eurosat) | +0.1984 (dtd) | none |
| hetero | logme | 6, without BloodMNIST | +0.1513 | one model | +0.1088 (convnext_base.fb_in1k) | +0.1970 (convnextv2_base.fcmae) | none |

##### 4b. Two fixed rankings of the standard zoo

ImageNet-1K top-1: published by torchvision 0.20.1 for the IMAGENET1K_V1 weights. Singh et al.: arXiv 2510.06448, section 5.2, by model size and family. Neither uses the target. Models tied at rank 1 share top-1 and regret. Regret in accuracy points.

| target | ranking | rho_frozen | rho_tuned | gap | top-1 | regret |
|---|---|---|---|---|---|---|
| cifar100 | ImageNet-1K top-1 | +0.5909 | +0.9091 | -0.3182 | yes | 0.00 |
| cifar100 | Singh et al. order | +0.8636 | +0.8909 | -0.0273 | yes | 0.00 |
| cifar100 | hscore | +0.4273 | +0.7727 | -0.3455 | yes | 0.00 |
| cifar100 | logme | +0.5091 | +0.7545 | -0.2455 | no | 0.72 |
| pets | ImageNet-1K top-1 | +0.8545 | +0.8455 | +0.0091 | no | 0.21 |
| pets | Singh et al. order | +0.6000 | +0.6455 | -0.0455 | no | 0.21 |
| pets | hscore | +0.7727 | +0.7636 | +0.0091 | yes | 0.00 |
| pets | logme | +0.6727 | +0.8182 | -0.1455 | yes | 0.00 |
| eurosat | ImageNet-1K top-1 | +0.3872 | +0.6879 | -0.3007 | yes | 0.00 |
| eurosat | Singh et al. order | +0.6834 | +0.8155 | -0.1321 | yes | 0.00 |
| eurosat | hscore | +0.5604 | +0.7517 | -0.1913 | no | 0.04 |
| eurosat | logme | +0.2688 | +0.4100 | -0.1412 | no | 0.04 |
| bloodmnist | ImageNet-1K top-1 | +0.3818 | +0.0636 | +0.3182 | no | 0.06 |
| bloodmnist | Singh et al. order | +0.5273 | +0.5182 | +0.0091 | no | 0.06 |
| bloodmnist | hscore | +0.5182 | +0.2091 | +0.3091 | yes | 0.00 |
| bloodmnist | logme | +0.0818 | +0.0909 | -0.0091 | yes | 0.00 |
| dermamnist_c | ImageNet-1K top-1 | +0.4784 | +0.6014 | -0.1230 | no | 0.76 |
| dermamnist_c | Singh et al. order | +0.7016 | +0.5649 | +0.1367 | no | 0.76 |
| dermamnist_c | hscore | +0.4374 | +0.6059 | -0.1686 | no | 0.27 |
| dermamnist_c | logme | +0.6469 | +0.5330 | +0.1139 | no | 0.27 |
| aircraft | ImageNet-1K top-1 | +0.1455 | +0.6727 | -0.5273 | no | 0.88 |
| aircraft | Singh et al. order | +0.2636 | +0.5273 | -0.2636 | no | 0.88 |
| aircraft | hscore | +0.1000 | +0.4000 | -0.3000 | no | 3.08 |
| aircraft | logme | +0.0636 | +0.4182 | -0.3545 | no | 0.39 |
| dtd | ImageNet-1K top-1 | +0.3091 | +0.7289 | -0.4198 | no | 0.69 |
| dtd | Singh et al. order | +0.5455 | +0.7289 | -0.1835 | no | 0.69 |
| dtd | hscore | score not defined | | | | |
| dtd | logme | score not defined | | | | |

Means over the targets. Intervals: 95% cluster bootstrap over the targets (analysis/intervals.py cluster_ci, 20,000 resamples, random.Random(0)), then the leave-one-out range. An interval that spans zero is inconclusive.

| ranking | targets | rho_frozen | rho_tuned | gap | top-1 share | regret |
|---|---|---|---|---|---|---|
| ImageNet-1K top-1 | 7 | +0.4496 [+0.3047, +0.6099]; +0.3821 to +0.5003 | +0.6442 [+0.4299, +0.7987]; +0.6000 to +0.7409 | -0.1945 [-0.3756, +0.0154]; -0.2800 to -0.1391 | 0.29 [0.00, 0.57]; 0.17 to 0.33 | 0.37 [0.12, 0.64]; 0.29 to 0.43 |
| Singh et al. order | 7 | +0.5979 [+0.4641, +0.7204]; +0.5536 to +0.6536 | +0.6702 [+0.5744, +0.7746]; +0.6334 to +0.6955 | -0.0723 [-0.1633, +0.0182]; -0.1071 to -0.0404 | 0.29 [0.00, 0.57]; 0.17 to 0.33 | 0.37 [0.12, 0.64]; 0.29 to 0.43 |
| hscore | 6 | +0.4693 [+0.2939, +0.6185]; +0.4086 to +0.5432 | +0.5838 [+0.3995, +0.7379]; +0.5461 to +0.6588 | -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | 0.50 [0.17, 0.83]; 0.40 to 0.60 | 0.57 [0.01, 1.59]; 0.06 to 0.68 |
| logme | 6 | +0.3738 [+0.1742, +0.5695]; +0.3141 to +0.4359 | +0.5041 [+0.3092, +0.6835]; +0.4413 to +0.5868 | -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | 0.33 [0.00, 0.67]; 0.20 to 0.40 | 0.24 [0.05, 0.47]; 0.14 to 0.29 |

Paired difference in rho_tuned, fixed ranking minus estimator, over the targets on which the estimator is defined. An interval that spans zero is inconclusive.

| fixed ranking | minus | targets | mean difference | interval |
|---|---|---|---|---|
| ImageNet-1K top-1 | hscore | 6 | +0.0462 [-0.0577, +0.1621]; +0.0009 to +0.0845 | inconclusive |
| ImageNet-1K top-1 | logme | 6 | +0.1259 [+0.0371, +0.2154]; +0.0955 to +0.1565 | above zero |
| Singh et al. order | hscore | 6 | +0.0765 [-0.0250, +0.1871]; +0.0300 to +0.1155 | inconclusive |
| Singh et al. order | logme | 6 | +0.1562 [-0.0060, +0.3185]; +0.1020 to +0.2220 | inconclusive |

Tables (md5): 4ab_vision_left_out.tsv d31d0ef0792f0f35639f9fcc8f5314e3, 4ab_vision_fixed.tsv 4720bb4800a119e8a348e0c20f91a3e1, 4ab_vision_fixed_means.tsv 644a2a4c8919daa260966d3bf78572dd.

#### Paper B experiment 4c: knowledge tracing against the next-skill readout

Design docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af. Script md5 8a3274b7cbc7dddfcea913d1f1af1fbd. Evidence class: retrospective.

Inputs: frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73.

Reproduced first, main readout: 14.2 KT hscore +0.2806; 14.2 KT logme +0.2806.

The frozen reference is the next-skill readout (frozen_linear_skillbias), first with L2 1e-4, then with 1e-2 as sensitivity. The recorded main readout (frozen_linear, 1e-4) is printed beside it. Values of 12.10, mean over the 3 estimator seeds; the fine-tuned side is the same in every row.

| target | estimator | rho_tuned | gap, frozen_linear 0.0001 | gap, frozen_linear_skillbias 0.0001 | gap, frozen_linear_skillbias 0.01 |
|---|---|---|---|---|---|
| assist2017 | hscore | +0.1429 | +0.6786 | +0.7500 | +0.7500 |
| assist2017 | logme | +0.1429 | +0.6786 | +0.7500 | +0.7500 |
| ednet | hscore | +0.4524 | +0.3810 | +0.3690 | +0.2500 |
| ednet | logme | +0.4762 | +0.3333 | +0.2619 | +0.1548 |
| junyi | hscore | +0.6786 | +0.1310 | -0.0714 | +0.1071 |
| junyi | logme | +0.2738 | +0.2381 | +0.6548 | +0.4405 |
| algebra2005 | hscore | +0.3810 | +0.2738 | +0.0714 | +0.0357 |
| algebra2005 | logme | +0.3571 | +0.1310 | +0.0595 | -0.0714 |
| bridge2006 | hscore | +0.7976 | -0.0238 | -0.1667 | -0.0238 |
| bridge2006 | logme | +0.7976 | -0.0238 | -0.1667 | -0.0238 |
| assist2009 | hscore | +0.4762 | +0.2976 | +0.2143 | +0.2976 |
| assist2009 | logme | +0.4524 | +0.3214 | +0.2381 | +0.3214 |
| algebra2006 | hscore | +0.7262 | +0.2262 | +0.1905 | +0.2143 |
| algebra2006 | logme | +0.6548 | +0.2857 | +0.2143 | +0.2262 |

Means over the 7 targets. Intervals: 95% cluster bootstrap over the targets (analysis/intervals.py cluster_ci, 20,000 resamples, random.Random(0)), then the leave-one-out range. An interval that spans zero is inconclusive.

| readout | L2 | estimator | rho_frozen | gap | interval of the gap |
|---|---|---|---|---|---|
| frozen_linear | 0.0001 | hscore | +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | above zero |
| frozen_linear | 0.0001 | logme | +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718 | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 | above zero |
| frozen_linear_skillbias | 0.0001 | hscore | +0.7160 [+0.5969, +0.8299]; +0.6825 to +0.7599 | +0.1939 [+0.0017, +0.4184]; +0.1012 to +0.2540 | above zero |
| frozen_linear_skillbias | 0.0001 | logme | +0.7381 [+0.6054, +0.8520]; +0.7063 to +0.7917 | +0.2874 [+0.0714, +0.5085]; +0.2103 to +0.3631 | above zero |
| frozen_linear_skillbias | 0.01 | hscore | +0.7551 [+0.6241, +0.8571]; +0.7242 to +0.8115 | +0.2330 [+0.0833, +0.4286]; +0.1468 to +0.2758 | above zero |
| frozen_linear_skillbias | 0.01 | logme | +0.7075 [+0.5476, +0.8282]; +0.6766 to +0.7778 | +0.2568 [+0.0731, +0.4575]; +0.1746 to +0.3115 | above zero |

Tables (md5): 4c_kt_readout_targets.tsv 1bb2cc5fe094f4652f623c6231d086d9, 4c_kt_readout_means.tsv 26ab916b96217e17b6bc87880b458c35.

#### Paper B experiment 4d: PARC with standardized components

Design docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af. Script md5 8a3274b7cbc7dddfcea913d1f1af1fbd. Evidence class: retrospective.

Inputs: executions.tsv 92a3e5250b50727f911fe6f09d4b225b, bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d, frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6, frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5, frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3, tg1_parc_scaled_kt_algebra2005.jsonl d662b9733c1c77b2434841aac4f7e70b, tg1_parc_scaled_kt_algebra2006.jsonl ab74aa7693e92225c7fe573391ec94e6, tg1_parc_scaled_kt_assist2009.jsonl c434d8d4cba040902dcdb300dc194484, tg1_parc_scaled_kt_assist2017.jsonl 41486db878b99588546a3d54603c5419, tg1_parc_scaled_kt_bridge2006.jsonl 23623d131d33f355c6d03076d28a0cd9, tg1_parc_scaled_kt_ednet.jsonl e827cf10c154d4d15aa991de25776622, tg1_parc_scaled_kt_junyi.jsonl b879adb427bea181d71d98fe2f06d3c0, task4_parc_scaled_scores.jsonl 9b965b23e40e834572116c1880e36e07.

Reproduced first: 7 values of 15.18, two of them with interval and range.

parc_scaled: PARC with standardized PCA components (15.18), in place of the recorded scores of 12.21, which stay as recorded. Knowledge tracing: 7 pretrained sources, 7 targets, 3 estimator seeds, six-seed gold, frozen reference frozen_linear L2 1e-4. NLP: 7 encoders, 5 tasks, 2 inputs, 3 estimator seeds, published means. Regret in AUC for knowledge tracing and in points for NLP. Intervals: 95% cluster bootstrap over the 7 targets or the 5 tasks (analysis/intervals.py cluster_ci, 20,000 resamples, random.Random(0)), then the leave-one-out range. An interval that spans zero is inconclusive.

| domain | rho_frozen | rho_tuned | gap | top-1 (share) | regret | interval of the gap |
|---|---|---|---|---|---|---|
| KT | +0.1173 [-0.1310, +0.3418]; +0.0556 to +0.2123 | -0.1395 [-0.2942, -0.0187]; -0.1706 to -0.0694 | +0.2568 [+0.1446, +0.3656]; +0.2262 to +0.2937 | 4/21 (0.19 [0.05, 0.38]; 0.11 to 0.22) | 0.0062 [0.0043, 0.0080]; 0.0057 to 0.0070 | above zero |
| NLP | +0.5405 [+0.3226, +0.7607]; +0.4568 to +0.6161 | +0.1274 [-0.1595, +0.4869]; -0.0476 to +0.2217 | +0.4131 [+0.2095, +0.6095]; +0.3393 to +0.5045 | 6/30 (0.20 [0.00, 0.53]; 0.04 to 0.25) | 3.33 [1.25, 5.32]; 2.72 to 4.14 | above zero |

Per target or task, mean over its rankings:

| domain | target or task | rho_frozen | rho_tuned | gap | top-1 share | regret |
|---|---|---|---|---|---|---|
| KT | assist2017 | +0.0952 | -0.1429 | +0.2381 | 0.67 | 0.0093 |
| KT | ednet | +0.3571 | -0.0238 | +0.3810 | 0.33 | 0.0061 |
| KT | junyi | -0.4524 | -0.5595 | +0.1071 | 0.00 | 0.0091 |
| KT | algebra2005 | +0.4286 | +0.0000 | +0.4286 | 0.00 | 0.0078 |
| KT | bridge2006 | -0.2024 | -0.2381 | +0.0357 | 0.00 | 0.0041 |
| KT | assist2009 | +0.1071 | -0.0595 | +0.1667 | 0.33 | 0.0019 |
| KT | algebra2006 | +0.4881 | +0.0476 | +0.4405 | 0.00 | 0.0054 |
| NLP | agnews | +0.8155 | +0.1071 | +0.7083 | 0.00 | 0.84 |
| NLP | airline | +0.8750 | +0.8274 | +0.0476 | 0.83 | 0.10 |
| NLP | mnli | +0.2381 | -0.1667 | +0.4048 | 0.00 | 5.78 |
| NLP | qnli | +0.3631 | -0.2500 | +0.6131 | 0.00 | 5.10 |
| NLP | rte | +0.4107 | +0.1190 | +0.2917 | 0.17 | 4.85 |

Tables (md5): 4d_parc_groups.tsv 4d5cb8fc71e5b665fbaf460fee241232, 4d_parc_means.tsv 22dadc72d5d3aa4a97b84ee4ceb630fe.

Definitions in analysis/paperB_vision_checks.py: 4a is leave_one_out() (line 164) and part_4a()
(line 179); 4b is part_4b() (line 206), with the ImageNet accuracies read from torchvision 0.20.1 by
imagenet() (line 80; imagenet_top1.tsv 9e8c13fd40f9de8b06ee62b9cf0fa309) and the order of Singh et
al. as written in the design; 4c is kt_readout() (line 277); 4d is parc() (line 360). Limits: 4a
gives point estimates without intervals; in 4b the fixed rankings are averaged over 7 targets and
the estimators over 6, so only the paired differences, on the same 6 targets, compare them; both
fixed rankings put resnet152 first, so they have the same picks and regrets; 4b covers the standard
zoo only; DTD is out of the standard-zoo H-score by amendment 2 (14.29). In 4c the lower limit of
the H-score gap at 1e-4 was checked, after the run, over all equally likely resamples of the 7
per-target gaps in the report: it is zero, so another resampling seed can put it at zero. PARC with
standardized components on vision belongs to the rerun of 14.19, not to this section. The recorded
PARC scores of 12.21 stay as recorded.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.31 | 4a and 4b, one target or model left out, fixed rankings | descriptive (procedure fixed in docs/ before the script and before the new runs) | no | "descriptive, on the final vision gold of 14.29;" |
| 14.31 | 4c and 4d, next-skill readout and corrected PARC | retrospective (procedure fixed in docs/ before the script, on recorded results) | no | "4c and 4d are retrospective:" |

_Read: the mean vision gap, negative in the standard zoo and positive in the heterogeneous one,
keeps its sign in 15 of 16 leave-one-out rows; neither estimator is shown to beat a fixed ranking on
the standard zoo in rank correlation with the fine-tuned gold; and the knowledge-tracing gap stays
positive with the next-skill readout, for H-score at the main penalty only marginally. 4a. These are
point estimates: over all targets the H-score mean gap is inconclusive in both zoos (14.29). The one
row that can change sign is the heterogeneous H-score gap without BloodMNIST: +0.1134 becomes
-0.0065 when EuroSAT is left out as well, and the LogME gap falls from +0.1513 to +0.0285. Over all
7 targets the heterogeneous mean gap stays positive whichever target or model is left out (H-score
+0.1134 to +0.3006 by target and +0.1964 to +0.2991 by model, LogME +0.1513 to +0.3250 and +0.2062
to +0.3117). The standard-zoo mean gap stays negative in each case, closest to zero without
inception_v3 (-0.0381, H-score). 4b. The ImageNet-1K top-1 ranking has a mean rank correlation of
+0.6442 [+0.4299, +0.7987] with the fine-tuned gold over 7 targets and the order of Singh et al.
+0.6702 [+0.5744, +0.7746]; H-score has +0.5838 and LogME +0.5041 over the 6 targets on which they
are defined. On the same 6 targets the ImageNet ranking is ahead of LogME by +0.1259 [+0.0371,
+0.2154], above zero. The other three differences have the same sign but are inconclusive: ImageNet
against H-score +0.0462 [-0.0577, +0.1621], Singh et al. against H-score +0.0765 [-0.0250, +0.1871]
and against LogME +0.1562 [-0.0060, +0.3185]. In picks the fixed rankings are not ahead: on these 6
targets H-score picks the best model on 3, LogME and each fixed ranking on 2; the mean regret is
0.57 points for H-score and 0.24 for LogME, and 0.37 for the fixed rankings over their 7 targets.
The fixed rankings' own gaps are inconclusive (-0.1945 [-0.3756, +0.0154] and -0.0723 [-0.1633,
+0.0182]). 4c. With the next-skill readout the mean gap is +0.1939 [+0.0017, +0.4184] for H-score
and +0.2874 [+0.0714, +0.5085] for LogME at L2 1e-4, and +0.2330 [+0.0833, +0.4286] and +0.2568
[+0.0731, +0.4575] at 1e-2, against +0.2806 for both with the main readout. The four recorded
intervals are above zero, the first only just: its lower limit is zero to within resampling error,
and at that penalty the H-score gap is negative on junyi (-0.0714) and bridge2006 (-0.1667). 4d.
PARC with standardized components has a mean gap above zero on knowledge tracing, +0.2568 [+0.1446,
+0.3656], and on NLP, +0.4131 [+0.2095, +0.6095]. On knowledge tracing it does not track frozen
performance well either (+0.1173 [-0.1310, +0.3418], inconclusive), and its correlation with the
fine-tuned gold is negative (-0.1395 [-0.2942, -0.0187]), so there the gap is not that of a good
measure of frozen performance. On NLP the correlation is +0.5405 [+0.3226, +0.7607] with frozen
performance and +0.1274 [-0.1595, +0.4869], inconclusive, with the fine-tuned gold._

### 14.32 Resampling the vision test images (additional experiment 5e)

Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 5e): draw the vision
test images again with replacement, 1,000 times, and recompute both rankings and the gap on the same
images each time. The seed-noise parts of Experiment 5 are in 14.28 and 14.30. Design:
docs/paperB_seed_noise_and_checks_design.md (commit 5cfe1e3, 2026-12-27); script commit f5619b9
(2026-12-27); both were committed before the final gold of 14.29 existed. Evidence class:
pre-specified. The golds of the four old targets had been read before the design, and the gaps
themselves had been read in 14.29 before this run, so only the intervals are new. Amendment 2 of
14.29 (2a7ee9b, 2026-12-28), written before any resampling result existed, takes DTD out of the
standard-zoo H-score here too and fixes where the refits run. Cluster job: 13124995.

Refits: the predictions of the frozen readouts of the four old targets had not been saved, so the
readouts were fitted again with the recorded C, and a refit counts if its numbers of correct
validation and test images are within 2 of the record. The first attempts stopped on that rule
(amendment 2). On c0687 (standard zoo) the differences on CIFAR-100, validation and test, were -1
and -1 for resnet34, -1 and -2 for resnet50, +1 and +2 for resnet101, 0 and +1 for resnet152, and -1
and +3 for densenet121, where it stopped. On c0625 (heterogeneous zoo) 14 refits were exact,
vit_base_patch16_224.augreg_in21k_ft_in1k on Pets had -1 and 0, and vit_base_patch16_224.mae on Pets
+1 and +6, where it stopped. By the order of nodes fixed in amendment 2, every zoo and target was
then accepted on its first node: standard zoo, CIFAR-100 d0097, Pets d0142, EuroSAT d0142,
BloodMNIST d0146; heterogeneous zoo, CIFAR-100 d0142, Pets c3002, EuroSAT d0038, BloodMNIST d0142.
CPU models in the logs of these jobs: AMD EPYC 7702 on d0142 and d0146, Intel Xeon Platinum 8276 on
d0097 and d0038, Intel Xeon E5-2680 v2 on c3002. The two stopped jobs did not log theirs (c0687 and
c0625 have 28 CPUs each). All 92 refits in use have the same numbers of correct images as the
record.

Files (md5): docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af,
docs/paperB_vision_extension_amendment2.md 4e53398e420c6a846115c07cad39c7d5,
analysis/paperB_vision_resample.py fb3a7fb9ad767065d7c91c999f639f4c, tools/c6x_refits.sh
b9c1b06211cd6b0f8d22cd5875f34aaf, tests/test_paperB_vision_resample.py
b91e802ba1b133c0433b565fb12bbeab, tests/test_c6x_refits.py 3dab78bc339ec6ab354ac9ac9b7da78a,
5e_resample.md d5e41cf069df0662955dddea923a6fc5, 5e_resample.tsv d35094e21357083b9ea12ffd1535aecf.
The data files are listed in the report.

Recorded lines this concerns, quoted (section in brackets):

- (14.29) "| hetero | hscore | 7 | +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | inconclusive |"
- (14.30) "_Read: on vision none of the four main tests passes. In the heterogeneous zoo the mean gap could be"

Report, verbatim, headings lowered three levels:

#### Paper B experiment 5e: resampling the vision test images

Design docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af. Script md5 fb3a7fb9ad767065d7c91c999f639f4c. 1000 draws, numpy default_rng(0); the same images for every model of a target. Interval: 2.5 and 97.5 percentiles. It covers noise from the test images, not from seeds or from the choice of targets.

Inputs: paperB_additional/vision_extension_gold.tsv 07ecaa327e1340033894ead822caf5d1, c6x_frozen/c6x_frozen_standard_dermamnist_c.tsv 48de9c8af21d171a433294fa482ef7a7, c6x_frozen/c6x_frozen_standard_aircraft.tsv 82745e9717ff262023835fed5214a720, c6x_frozen/c6x_frozen_standard_dtd.tsv 9aa280757bcf29dec8edeb325b31cfa1, c6x_frozen/c6x_frozen_hetero_dermamnist_c.tsv bf99f818f19a7991a06b0b1281759a06, c6x_frozen/c6x_frozen_hetero_aircraft.tsv d7315f264e81c6f7e680f75aca60577b, c6x_frozen/c6x_frozen_hetero_dtd.tsv 6b6abf8052a97bf0c7c2f154b492decb, c6x_refits/refit_standard.jsonl ae2e36fdb2aadc4d5920b80065586e2d, c6x_refits/refit_hetero.jsonl 7eeac1b71e4f154ca748d9e01b142aef, dermamnist_c/readout_log_standard.jsonl 749088dfb071dbc12d02e0a68458ea6e, dermamnist_c/readout_log_hetero.jsonl 9d3c03d156b526fb62dff7b7cc05c4dc, aircraft/readout_log_standard.jsonl 93ccd401693686004b5abbd1ee1acdc5, aircraft/readout_log_hetero.jsonl 15fef36583e796b0451cec736097cb39, dtd/readout_log_standard.jsonl 7f19cbe63d982610f33ff4abf234063b, dtd/readout_log_hetero.jsonl cb0346fef7edf6f7a4918d11f66aabf7.

| zoo | target | estimator | test images | gap [95% interval] |
|---|---|---|---|---|
| standard | cifar100 | hscore | 10000 | -0.3455 [-0.4455, -0.2634] |
| standard | cifar100 | logme | 10000 | -0.2455 [-0.3545, -0.1636] |
| hetero | cifar100 | hscore | 10000 | +0.0210 [-0.0070, +0.0839] |
| hetero | cifar100 | logme | 10000 | -0.0350 [-0.0559, +0.0210] |
| standard | pets | hscore | 3669 | +0.0091 [-0.1455, +0.2000] |
| standard | pets | logme | 3669 | -0.1455 [-0.2947, +0.0712] |
| hetero | pets | hscore | 3669 | +0.0629 [-0.1051, +0.1259] |
| hetero | pets | logme | 3669 | +0.0699 [-0.0442, +0.1609] |
| standard | eurosat | hscore | 5400 | -0.1913 [-0.3545, +0.1000] |
| standard | eurosat | logme | 5400 | -0.1412 [-0.3636, +0.2051] |
| hetero | eurosat | hscore | 5400 | +0.7128 [+0.2443, +0.9371] |
| hetero | eurosat | logme | 5400 | +0.7656 [+0.2905, +0.9930] |
| standard | bloodmnist | hscore | 3421 | +0.3091 [-0.0890, +0.9612] |
| standard | bloodmnist | logme | 3421 | -0.0091 [-0.4250, +0.6839] |
| hetero | bloodmnist | hscore | 3421 | +1.0351 [+0.5168, +1.3880] |
| hetero | bloodmnist | logme | 3421 | +0.9581 [+0.5098, +1.3687] |
| standard | dermamnist_c | hscore | 1227 | -0.1686 [-0.5002, +0.3726] |
| standard | dermamnist_c | logme | 1227 | +0.1139 [-0.2398, +0.5814] |
| hetero | dermamnist_c | hscore | 1227 | -0.0885 [-0.3854, +0.3736] |
| hetero | dermamnist_c | logme | 1227 | +0.0305 [-0.2702, +0.4624] |
| standard | aircraft | hscore | 3333 | -0.3000 [-0.4545, -0.1909] |
| standard | aircraft | logme | 3333 | -0.3545 [-0.5364, -0.1909] |
| hetero | aircraft | hscore | 3333 | +0.0070 [-0.0350, +0.0140] |
| hetero | aircraft | logme | 3333 | +0.1608 [+0.1399, +0.1748] |
| standard | dtd | hscore | 1880 | score not defined |
| standard | dtd | logme | 1880 | score not defined |
| hetero | dtd | hscore | 1880 | -0.0350 [-0.1469, +0.0559] |
| hetero | dtd | logme | 1880 | -0.0839 [-0.1189, +0.0070] |
| standard | mean over 6 targets | hscore |  | -0.1145 [-0.2024, +0.0525] |
| standard | mean over 6 targets | logme |  | -0.1303 [-0.2435, +0.0376] |
| hetero | mean over 7 targets | hscore |  | +0.2451 [+0.1244, +0.3239] |
| hetero | mean over 7 targets | logme |  | +0.2666 [+0.1601, +0.3620] |

Table md5 d35094e21357083b9ea12ffd1535aecf.

Definitions in analysis/paperB_vision_resample.py: the draws are draw_counts() (line 125), the gap
on each draw gaps() (line 129), the 2.5 and 97.5 percentiles interval() (line 133), the refits and
the 2-image rule refit_one() (line 32). Fine-tuned accuracy is the mean over the 3 seeds at the gold
rate; the estimator scores are fixed, and so is the chosen rate. In a mean, the targets are fixed
and their images are drawn independently. Both zoos use the same draws of a target. The point
estimates were recomputed once without project code and agree; the intervals were not. Limits: these
are plain percentile intervals, and a redraw adds noise to both rankings, so an interval need not be
centered on its gap; noise alone can give a positive gap (14.30 shows this for seeds), and 5e does
not compute how large a gap image noise alone would give; the training and validation images are not
redrawn.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.32 | 5e, resampling of the vision test images | pre-specified (design and script before the final gold; old golds already read before the design, the gaps before the intervals; amendment 2 of 14.29 applies) | yes | "both were committed before the final gold of 14.29 existed. Evidence class:" |

_Read: when the test images are redrawn, the heterogeneous mean gap stays above zero for both
scores. This is an interval around the observed gap, not a test against the gap that image noise
alone would give, and it covers one source of noise only. Heterogeneous zoo, 7 targets: the mean gap
is +0.2451 [+0.1244, +0.3239] for H-score and +0.2666 [+0.1601, +0.3620] for LogME. Standard zoo, 6
targets (DTD not defined): -0.1145 [-0.2024, +0.0525] and -0.1303 [-0.2435, +0.0376], both
inconclusive. The result does not replace two other checks of the same heterogeneous gaps. Over the
choice of targets the H-score mean is inconclusive, +0.2451 [-0.0166, +0.5724] (14.29), and neither
score passes the test against seed noise (14.30). Per target, 5 of the 26 defined gaps have an
interval above zero, all in the heterogeneous zoo: both scores on EuroSAT (H-score +0.7128 [+0.2443,
+0.9371]) and BloodMNIST (+1.0351 [+0.5168, +1.3880]), and LogME on Aircraft (+0.1608 [+0.1399,
+0.1748]). 4 are below zero, all in the standard zoo: both scores on CIFAR-100 (H-score -0.3455
[-0.4455, -0.2634]) and Aircraft (-0.3000 [-0.4545, -0.1909]). The other 17 are inconclusive, among
them every gap on Pets, DermaMNIST-C and DTD. The heterogeneous BloodMNIST gaps are above zero here
although that ranking is not reliable across seeds (14.30)._

### 14.33 The analyses of 14.14, 14.15, 14.19 and 14.20 on the final vision gold (additional experiment 3c)

Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 3c): run the analyses of
14.14, 14.15, 14.19 and 14.20 again, because their numbers depend on the vision ranking. 14.18 is
not here: it belongs to the report of Experiment 3. Design: docs/paperB_vision_extension_design.md
(commit 5cfe1e3, 2026-12-27): the recorded definitions on the final gold of 14.29, for the 4 targets
and 2 zoos of 14.14. Script commits c1b1e78 and 4ec9865 (2026-12-27), before that gold existed.
Evidence class: a pre-specified rerun; each analysis keeps the class of its section, so the
diagnostics marked post hoc stay post hoc. The H-score and LogME gaps had been read in 14.29. The
script first reproduces the recorded values of all four sections from the old gold and stops if one
differs; none did. Cluster job: 13128708, which also scored PARC with standardized components
(15.18) on the standard zoo, as the design asks for 14.19.

Files (md5): docs/paperB_vision_extension_design.md bec1021f6dab82bc4758ef137861b6a3,
docs/paperB_vision_extension_amendment1.md 41d69a735d3b86f02c1aa14f9e315c2b,
analysis/paperB_c6_final_gold.py 5b720595500a1ff99ee0d93d514f6506, analysis/paperB_c6_vision.py
78e40705383c134c0124ff3aef0dcf02, analysis/paperB_c6_posthoc.py d258ffae6ac0d66e91ee71e32465dc2e,
analysis/paperB_c7_estimators.py 929c4aebe7ba7121c994350821a6ae82, analysis/paperB_e1_partb.py
788c03100557dc9ec884af8eda51eccf, analysis/paperB_stats_new.py 996127d97961d2065f16060c79bf3772,
scripts/c6x_parc_scaled.py 8dba45690757d71c844de19cb00d9e06, src/estimators/parc_scaled.py
bc44ab07fab6d4ea9589f5e8e31db218, tests/test_paperB_c6_final_gold.py
f156872beb6fe5647d4bc2550662245d, 3c_final_gold.md 6fa708ca2a11cad6601524eb7742fc1d,
3c_final_gold.tsv 342f44e28404e5fb9878637dc2d3de60, 3c_parc_scaled.tsv
2f8a48cdf5da1f2c9b7953896a8aa90c. The data files are listed in the report.

Recorded lines this concerns, quoted (section in brackets):

- (14.14) "CIFAR-100 (rho_ref 0.8741 against 0.7455) and EuroSAT (0.7123 against 0.4749), and on BloodMNIST"
- (14.15) "holds for all five added estimators: SFDA 7 of 8, PED 7 of 8, TransRate 6 of 8, GBC 6 of 8 and LEAD"
- (14.15) "| standard | pets | transrate | 11 | +0.4273 | +0.3818 | +0.0455 (-0.1240 to +0.2587) | +0.3016 | resnet101 | no | 0.24 |"
- (14.15) "| hetero | eurosat | transrate | 12 | -0.0839 | -0.1263 | +0.0424 (-0.3475 to +0.1888) | -0.1102 | convnext_base.fb_in22k_ft_in1k | no | 0.15 |"
- (14.15) "| hetero | eurosat | ped | 12 | +0.6224 | +0.4351 | +0.1873 (-0.1861 to +0.3776) | +0.3374 | vit_base_patch16_224.dino | no | 0.12 |"
- (14.20) "standard zoo the gap is +0.0090 [-0.2684, +0.3272] for H-score and -0.0694 [-0.2023, +0.1011] for"
- (15.27) "-0.0595 against 0.2273. The rest of the sentence stands, 1 of 3 seeds included."
- (15.27) "mean gaps are smaller, +0.3790 for H-score (was +0.3992) and +0.3344 for LogME (was +0.3782). On"

Report, its title replaced by this heading and its headings lowered two levels, with 'Section' put
before section numbers and 'Final gold:' before the other headings; otherwise verbatim:

Design docs/paperB_vision_extension_design.md bec1021f6dab82bc4758ef137861b6a3. Script md5 5b720595500a1ff99ee0d93d514f6506. Evidence class: pre-specified rerun with the recorded definitions; each analysis keeps the evidence class of its section. 14.18 on the final gold is in the report of paperB_vision_adapt.py.

Inputs: vision_extension_gold.tsv 07ecaa327e1340033894ead822caf5d1, paperB_c6_vision_gold.tsv b5bdd82cc27c71dd81628bf9d213e63d, paperB_c6_vision.tsv 3428cf54656de1aa72feeb2f663dfbcf, paperB_c7_estimators.tsv 132385ca3301550900b08613eb0556b6, paperB_e1_partb_report.tsv 853d78a0dc72772e29caabca00316e58, paperB_stats_new.tsv 2ebb7bacdd07229c636c7a7109f07b9c, 3c_parc_scaled.tsv 2f8a48cdf5da1f2c9b7953896a8aa90c.

Reproduced first from the recorded gold: 14.14 704 values, 14.15 1792 values, 14.19 108 values, 14.20 392 values.

Cases with another rate than in the recorded gold: 9 of 92 (standard pets resnet152 0.0001 to 3e-05; standard eurosat resnet152 0.0001 to 3e-05; standard bloodmnist resnet101 0.0001 to 3e-05; hetero cifar100 convnext_base.fb_in1k 0.0001 to 0.0003; hetero eurosat convnext_base.fb_in1k 0.0001 to 0.0003; hetero eurosat convnext_base.fb_in22k_ft_in1k 0.0001 to 0.0003; hetero bloodmnist vit_base_patch16_clip_224.laion2b 3e-05 to 1e-05; hetero bloodmnist convnext_base.clip_laion2b 3e-05 to 1e-05; hetero bloodmnist convnext_base.clip_laiona 1e-05 to 3e-06).

#### Section 14.14 on the final gold

| comparison | recorded gold | final gold |
|---|---|---|
| H1 | Mixed (shift 1/4, gap 7/8, opposite shift 2/4) | Mixed (shift 1/4, gap 7/8, opposite shift 1/4) |
| H2 standard | Supported (shift 4/4, gap 6/8, opposite shift 0/4) | Supported (shift 4/4, gap 7/8, opposite shift 0/4) |
| H2 hetero | Supported (shift 4/4, gap 8/8, opposite shift 0/4) | Supported (shift 4/4, gap 8/8, opposite shift 0/4) |

##### Final gold: Outcome 1. Frozen-to-fine-tuned shift (oracle rho; lower is a larger shift)

| zoo | target | rho_ref, mean gold | single-seed range | reference pick | top-1 | regret (points) | random-pick regret |
|---|---|---|---|---|---|---|---|
| standard | cifar100 | 0.7455 | 0.7091 to 0.7727 | densenet201 | no | 1.58 | 3.24 |
| standard | pets | 0.9182 | 0.7909 to 0.9182 | inception_v3 | yes | 0.00 | 1.19 |
| standard | eurosat | 0.4795 | 0.4406 to 0.6333 | densenet201 | no | 0.20 | 0.21 |
| standard | bloodmnist | 0.2909 | 0.0320 to 0.1007 | densenet201 | no | 0.07 | 0.07 |
| hetero | cifar100 | 0.8881 | 0.8531 to 0.9021 | vit_base_patch14_dinov2.lvd142m | no | 0.16 | 9.48 |
| hetero | pets | 0.7692 | 0.6970 to 0.7762 | vit_base_patch14_dinov2.lvd142m | no | 0.10 | 1.57 |
| hetero | eurosat | 0.4386 | 0.3363 to 0.6561 | vit_base_patch16_224.dino | no | 0.15 | 0.37 |
| hetero | bloodmnist | 0.1156 | -0.2650 to 0.2382 | vit_base_patch16_224.dino | no | 0.19 | 0.17 |

##### Final gold: Outcome 2. Estimators against the frozen reference and the gold (mean gold)

| zoo | target | estimator | rho_frozen | rho_tuned | gap (single-seed range) | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|
| standard | cifar100 | hscore | +0.4273 | +0.7727 | -0.3455 (-0.3727 to -0.3091) | resnet152 | yes | 0.00 |
| standard | cifar100 | logme | +0.5091 | +0.7545 | -0.2455 (-0.2909 to -0.2091) | resnet101 | no | 0.72 |
| standard | pets | hscore | +0.7727 | +0.7636 | +0.0091 (+0.0545 to +0.1182) | inception_v3 | yes | 0.00 |
| standard | pets | logme | +0.6727 | +0.8182 | -0.1455 (-0.1091 to -0.0455) | inception_v3 | yes | 0.00 |
| standard | eurosat | hscore | +0.5604 | +0.7517 | -0.1913 (-0.2396 to -0.0743) | resnet101 | no | 0.04 |
| standard | eurosat | logme | +0.2688 | +0.4100 | -0.1412 (-0.2767 to -0.0137) | resnet101 | no | 0.04 |
| standard | bloodmnist | hscore | +0.5182 | +0.2091 | +0.3091 (+0.0514 to +0.7333) | resnet101 | yes | 0.00 |
| standard | bloodmnist | logme | +0.0818 | +0.0909 | -0.0091 (-0.0784 to +0.2786) | resnet101 | yes | 0.00 |
| hetero | cifar100 | hscore | +0.8601 | +0.8392 | +0.0210 (+0.0280 to +0.0490) | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | cifar100 | logme | +0.8951 | +0.9301 | -0.0350 (-0.0280 to -0.0070) | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | pets | hscore | +0.9161 | +0.8531 | +0.0629 (+0.0350 to +0.1735) | convnext_base.fb_in1k | yes | 0.00 |
| hetero | pets | logme | +0.9301 | +0.8601 | +0.0699 (+0.0559 to +0.2015) | convnext_base.fb_in1k | yes | 0.00 |
| hetero | eurosat | hscore | +0.8531 | +0.1404 | +0.7128 (+0.4531 to +0.8566) | convnext_base.clip_laion2b | no | 0.13 |
| hetero | eurosat | logme | +0.8042 | +0.0386 | +0.7656 (+0.5024 to +0.8848) | convnext_base.clip_laion2b | no | 0.13 |
| hetero | bloodmnist | hscore | +0.9371 | -0.0981 | +1.0351 (+0.8285 to +1.3010) | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | logme | +0.9371 | -0.0210 | +0.9581 (+0.7935 to +1.2480) | vit_base_patch16_224.dino | no | 0.19 |

##### Final gold: Outcome 3. Hypothesis comparisons

A comparison holds if the predicted direction holds on the mean gold and in at least 2 of the 3 single-seed golds. Supported: 4 of 4 shift and at least 6 of 8 gap comparisons hold. Contradicted: the opposite direction holds in 4 of 4 shift comparisons. Mixed: anything else. A direction count, not a significance claim.

###### Final gold: H1: Mixed (shift 1/4, gap 7/8, opposite shift 1/4)

| kind | larger expected | than | mean gold | seeds (k of 3) | holds | opposite |
|---|---|---|---|---|---|---|
| shift | hetero cifar100 | standard cifar100 | no | 0 | no | yes |
| gap hscore | hetero cifar100 | standard cifar100 | yes | 3 | yes | no |
| gap logme | hetero cifar100 | standard cifar100 | yes | 3 | yes | no |
| shift | hetero pets | standard pets | yes | 3 | yes | no |
| gap hscore | hetero pets | standard pets | yes | 1 | no | no |
| gap logme | hetero pets | standard pets | yes | 3 | yes | no |
| shift | hetero eurosat | standard eurosat | yes | 1 | no | no |
| gap hscore | hetero eurosat | standard eurosat | yes | 3 | yes | no |
| gap logme | hetero eurosat | standard eurosat | yes | 3 | yes | no |
| shift | hetero bloodmnist | standard bloodmnist | yes | 1 | no | no |
| gap hscore | hetero bloodmnist | standard bloodmnist | yes | 3 | yes | no |
| gap logme | hetero bloodmnist | standard bloodmnist | yes | 3 | yes | no |

###### Final gold: H2 standard: Supported (shift 4/4, gap 7/8, opposite shift 0/4)

| kind | larger expected | than | mean gold | seeds (k of 3) | holds | opposite |
|---|---|---|---|---|---|---|
| shift | standard eurosat | standard cifar100 | yes | 3 | yes | no |
| gap hscore | standard eurosat | standard cifar100 | yes | 3 | yes | no |
| gap logme | standard eurosat | standard cifar100 | yes | 2 | yes | no |
| shift | standard bloodmnist | standard cifar100 | yes | 3 | yes | no |
| gap hscore | standard bloodmnist | standard cifar100 | yes | 3 | yes | no |
| gap logme | standard bloodmnist | standard cifar100 | yes | 3 | yes | no |
| shift | standard eurosat | standard pets | yes | 3 | yes | no |
| gap hscore | standard eurosat | standard pets | no | 0 | no | yes |
| gap logme | standard eurosat | standard pets | yes | 2 | yes | no |
| shift | standard bloodmnist | standard pets | yes | 3 | yes | no |
| gap hscore | standard bloodmnist | standard pets | yes | 2 | yes | no |
| gap logme | standard bloodmnist | standard pets | yes | 3 | yes | no |

###### Final gold: H2 hetero: Supported (shift 4/4, gap 8/8, opposite shift 0/4)

| kind | larger expected | than | mean gold | seeds (k of 3) | holds | opposite |
|---|---|---|---|---|---|---|
| shift | hetero eurosat | hetero cifar100 | yes | 3 | yes | no |
| gap hscore | hetero eurosat | hetero cifar100 | yes | 3 | yes | no |
| gap logme | hetero eurosat | hetero cifar100 | yes | 3 | yes | no |
| shift | hetero bloodmnist | hetero cifar100 | yes | 3 | yes | no |
| gap hscore | hetero bloodmnist | hetero cifar100 | yes | 3 | yes | no |
| gap logme | hetero bloodmnist | hetero cifar100 | yes | 3 | yes | no |
| shift | hetero eurosat | hetero pets | yes | 3 | yes | no |
| gap hscore | hetero eurosat | hetero pets | yes | 3 | yes | no |
| gap logme | hetero eurosat | hetero pets | yes | 3 | yes | no |
| shift | hetero bloodmnist | hetero pets | yes | 3 | yes | no |
| gap hscore | hetero bloodmnist | hetero pets | yes | 3 | yes | no |
| gap logme | hetero bloodmnist | hetero pets | yes | 3 | yes | no |

##### Final gold: Outcome 4. F1 vision bars (mean gold; definition of RESULTS.md 14.7)

Shift part: regret of the frozen reference pick. Estimation part: estimator regret minus the shift part. Normalized: divided by the mean regret of a uniformly random pick on the same target. Parts rounded separately need not add to the rounded total.

| zoo | target | estimator | shift | estimation | shift normalized | estimation normalized |
|---|---|---|---|---|---|---|
| standard | cifar100 | hscore | 1.58 | -1.58 | 0.4884 | -0.4884 |
| standard | cifar100 | logme | 1.58 | -0.86 | 0.4884 | -0.2653 |
| standard | pets | hscore | 0.00 | +0.00 | 0.0000 | +0.0000 |
| standard | pets | logme | 0.00 | +0.00 | 0.0000 | +0.0000 |
| standard | eurosat | hscore | 0.20 | -0.16 | 0.9629 | -0.7586 |
| standard | eurosat | logme | 0.20 | -0.16 | 0.9629 | -0.7586 |
| standard | bloodmnist | hscore | 0.07 | -0.07 | 1.0132 | -1.0132 |
| standard | bloodmnist | logme | 0.07 | -0.07 | 1.0132 | -1.0132 |
| hetero | cifar100 | hscore | 0.16 | -0.12 | 0.0172 | -0.0127 |
| hetero | cifar100 | logme | 0.16 | -0.12 | 0.0172 | -0.0127 |
| hetero | pets | hscore | 0.10 | -0.10 | 0.0635 | -0.0635 |
| hetero | pets | logme | 0.10 | -0.10 | 0.0635 | -0.0635 |
| hetero | eurosat | hscore | 0.15 | -0.02 | 0.4127 | -0.0660 |
| hetero | eurosat | logme | 0.15 | -0.02 | 0.4127 | -0.0660 |
| hetero | bloodmnist | hscore | 0.19 | +0.00 | 1.1215 | +0.0000 |
| hetero | bloodmnist | logme | 0.19 | +0.00 | 1.1215 | +0.0000 |

##### Final gold: Outcome 5. Standard-zoo gold against published accuracies (descriptive)

Kendall tau-b over the models both cover; recipes differ, so this is not a gate.

| target | models | tau_b | sources |
|---|---|---|---|
| cifar100 | 9 | +0.8333 | You et al. 2021 (LogME, arXiv 2102.11005 v3) Table 5 p. 13 |
| pets | 9 | +0.5556 | You et al. 2021 (LogME, arXiv 2102.11005 v3) Table 5 p. 13 |

Outcome 5 on the recorded gold: cifar100 +0.8333; pets +0.3889.

##### Final gold: Post-hoc diagnostics of 14.14 (not pre-specified there)

###### Final gold: 1. Heterogeneous zoo without convnextv2_base.fcmae (11 models)

convnextv2_base.fcmae is the one model whose CIFAR-100 gold is far below its frozen reference (section 3). Mean gold, with the single-seed range in parentheses. The standard zoo is unchanged.

| target | rho_ref, 12 models | rho_ref, 11 models | hscore gap, 12 | hscore gap, 11 | logme gap, 12 | logme gap, 11 |
|---|---|---|---|---|---|---|
| cifar100 | 0.8881 (0.8531 to 0.9021) | 0.8545 (0.8091 to 0.8727) | +0.0210 (+0.0280 to +0.0490) | +0.0273 (+0.0364 to +0.0636) | -0.0350 (-0.0280 to -0.0070) | -0.0455 (-0.0364 to -0.0182) |
| pets | 0.7692 (0.6970 to 0.7762) | 0.7000 (0.6059 to 0.7091) | +0.0629 (+0.0350 to +0.1735) | +0.0818 (+0.0455 to +0.2258) | +0.0699 (+0.0559 to +0.2015) | +0.0909 (+0.0727 to +0.2622) |
| eurosat | 0.4386 (0.3363 to 0.6561) | 0.2694 (0.1367 to 0.5525) | +0.7128 (+0.4531 to +0.8566) | +0.9278 (+0.5899 to +1.1143) | +0.7656 (+0.5024 to +0.8848) | +0.9966 (+0.6541 to +1.1509) |
| bloodmnist | 0.1156 (-0.2650 to 0.2382) | 0.0774 (-0.1521 to 0.2096) | +1.0351 (+0.8285 to +1.3010) | +1.0822 (+0.8590 to +1.1993) | +0.9581 (+0.7935 to +1.2480) | +1.0002 (+0.8225 to +1.1302) |

- H1, 12 models: Mixed (shift 1/4, gap 7/8, opposite shift 1/4).
- H2 hetero, 12 models: Supported (shift 4/4, gap 8/8, opposite shift 0/4).
- H1, 11 models: Mixed (shift 3/4, gap 7/8, opposite shift 1/4).
- H2 hetero, 11 models: Supported (shift 4/4, gap 8/8, opposite shift 0/4).

###### Final gold: 2. Seed spread against the spread of the gold across models

Lowest, highest, range and SD across models use the mean gold of each model (SD across models is the population SD); best minus second is the lead of the best model; mean seed SD is the sample SD of the 3 single-seed golds of a model, averaged over the zoo's models; ratio is mean seed SD divided by the SD across models. Accuracy points.

| zoo | target | lowest | highest | range | SD across models | best minus second | mean seed SD | ratio |
|---|---|---|---|---|---|---|---|---|
| standard | cifar100 | 72.32 | 79.07 | 6.75 | 2.19 | 0.72 | 0.30 | 0.14 |
| standard | pets | 89.25 | 92.77 | 3.52 | 1.22 | 0.02 | 0.27 | 0.22 |
| standard | eurosat | 98.09 | 98.57 | 0.48 | 0.18 | 0.02 | 0.10 | 0.54 |
| standard | bloodmnist | 99.01 | 99.16 | 0.16 | 0.05 | 0.01 | 0.09 | 1.76 |
| hetero | cifar100 | 31.65 | 91.08 | 59.43 | 15.52 | 0.04 | 3.48 | 0.22 |
| hetero | pets | 90.02 | 94.86 | 4.83 | 1.42 | 0.10 | 0.26 | 0.18 |
| hetero | eurosat | 95.93 | 98.71 | 2.78 | 0.74 | 0.03 | 0.29 | 0.40 |
| hetero | bloodmnist | 98.95 | 99.21 | 0.26 | 0.09 | 0.02 | 0.10 | 1.22 |

###### Final gold: 3. Fine-tuned gold below the frozen reference

| zoo | target | models (mean gold against frozen reference test accuracy) |
|---|---|---|
| standard | cifar100 | none |
| standard | pets | resnet152 92.56 against 92.83; densenet121 90.94 against 91.50; mnasnet1_0 89.25 against 90.90; mobilenet_v2 89.83 against 90.92; inception_v3 92.77 against 93.16 |
| standard | eurosat | none |
| standard | bloodmnist | none |
| hetero | cifar100 | convnextv2_base.fcmae 31.65 against 44.21 |
| hetero | pets | vit_base_patch16_224.augreg_in21k_ft_in1k 93.66 against 94.49; vit_base_patch16_224.dino 92.34 against 93.65; vit_base_patch14_dinov2.lvd142m 94.76 against 95.91; convnext_base.fb_in22k_ft_in1k 94.59 against 94.77 |
| hetero | eurosat | none |
| hetero | bloodmnist | none |

Models below their frozen reference: 10 of 92.

###### Final gold: 4. Estimation part on single-seed golds

Estimation part as in outcome 4 (estimator regret minus the regret of the frozen reference pick), computed on each single-seed gold.

Single-seed rows with a positive estimation part: 8 of 48: hetero cifar100 seed 1 hscore; hetero cifar100 seed 1 logme; hetero cifar100 seed 2 hscore; hetero cifar100 seed 2 logme; hetero pets seed 2 hscore; hetero pets seed 2 logme; hetero eurosat seed 42 hscore; hetero eurosat seed 42 logme.

#### Section 14.15 on the final gold

Published weighted tau, seconds and the LEAD diagnostics do not use the gold and stay.

| estimator | recorded gold: cells with gap > 0 | final gold: cells with gap > 0 |
|---|---|---|
| hscore | 6 of 8, the gap holds | 6 of 8, the gap holds |
| logme | 4 of 8, mixed | 3 of 8, mixed |
| sfda | 7 of 8, the gap holds | 7 of 8, the gap holds |
| ped | 7 of 8, the gap holds | 6 of 8, the gap holds |
| transrate | 6 of 8, the gap holds | 4 of 8, mixed |
| gbc | 6 of 8, the gap holds | 7 of 8, the gap holds |
| lead | 6 of 8, the gap holds | 7 of 8, the gap holds |

##### Final gold: Reading (design rule: gap > 0 on at least 6 of 8 cells, the gap holds; at most 2, no gap; otherwise mixed; mean gold)

| estimator | cells with gap > 0 | reading | single-seed counts (seeds 42, 1, 2) |
|---|---|---|---|
| hscore | 6 of 8 | the gap holds | 6, 6, 6 |
| logme | 3 of 8 | mixed | 3, 4, 4 |
| sfda | 7 of 8 | the gap holds | 6, 7, 7 |
| ped | 6 of 8 | the gap holds | 5, 5, 6 |
| transrate | 4 of 8 | mixed | 3, 5, 4 |
| gbc | 7 of 8 | the gap holds | 7, 7, 6 |
| lead | 7 of 8 | the gap holds | 7, 8, 7 |

H-score and LogME rows apply the same rule to the C6 values, for comparison.

##### Final gold: Outcomes 1 and 2. Against the frozen reference and the gold (mean gold)

| zoo | target | estimator | n | rho_frozen | rho_tuned | gap (single-seed range) | tau_w | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | cifar100 | hscore | 11 | +0.4273 | +0.7727 | -0.3455 (-0.3727 to -0.3091) | +0.7379 | resnet152 | yes | 0.00 |
| standard | cifar100 | logme | 11 | +0.5091 | +0.7545 | -0.2455 (-0.2909 to -0.2091) | +0.6634 | resnet101 | no | 0.72 |
| standard | cifar100 | sfda | 11 | +0.5091 | +0.7909 | -0.2818 (-0.3091 to -0.2364) | +0.7721 | resnet152 | yes | 0.00 |
| standard | cifar100 | ped | 11 | +0.2364 | +0.5182 | -0.2818 (-0.3091 to -0.2455) | +0.2756 | inception_v3 | no | 2.29 |
| standard | cifar100 | transrate | 11 | -0.0455 | +0.4273 | -0.4727 (-0.5000 to -0.4636) | +0.3604 | inception_v3 | no | 2.29 |
| standard | cifar100 | gbc | 11 | +0.8273 | +0.7091 | +0.1182 (+0.1000 to +0.1364) | +0.6872 | resnet101 | no | 0.72 |
| standard | cifar100 | lead | 11 | +0.6182 | +0.3273 | +0.2909 (+0.2364 to +0.3000) | +0.1517 | resnet34 | no | 3.52 |
| standard | pets | hscore | 11 | +0.7727 | +0.7636 | +0.0091 (+0.0545 to +0.1182) | +0.7177 | inception_v3 | yes | 0.00 |
| standard | pets | logme | 11 | +0.6727 | +0.8182 | -0.1455 (-0.1091 to -0.0455) | +0.7691 | inception_v3 | yes | 0.00 |
| standard | pets | sfda | 11 | +0.7364 | +0.6909 | +0.0455 (-0.0545 to +0.1909) | +0.4695 | resnet152 | no | 0.21 |
| standard | pets | ped | 11 | +0.7182 | +0.6818 | +0.0364 (-0.0909 to +0.1818) | +0.4050 | resnet152 | no | 0.21 |
| standard | pets | transrate | 11 | +0.4273 | +0.4364 | -0.0091 (-0.1364 to +0.1727) | +0.3068 | resnet101 | no | 0.24 |
| standard | pets | gbc | 11 | +0.5909 | +0.7727 | -0.1818 (-0.2818 to -0.0273) | +0.4571 | resnet101 | no | 0.24 |
| standard | pets | lead | 11 | -0.3182 | -0.2636 | -0.0545 (-0.3636 to +0.0273) | -0.3522 | resnet34 | no | 0.88 |
| standard | eurosat | hscore | 11 | +0.5604 | +0.7517 | -0.1913 (-0.2396 to -0.0743) | +0.6343 | resnet101 | no | 0.04 |
| standard | eurosat | logme | 11 | +0.2688 | +0.4100 | -0.1412 (-0.2767 to -0.0137) | +0.4650 | resnet101 | no | 0.04 |
| standard | eurosat | sfda | 11 | +0.7608 | +0.6196 | +0.1412 (+0.0517 to +0.2460) | +0.3008 | densenet201 | no | 0.20 |
| standard | eurosat | ped | 11 | +0.7380 | +0.4647 | +0.2733 (+0.1290 to +0.3098) | +0.1961 | densenet201 | no | 0.20 |
| standard | eurosat | transrate | 11 | -0.2916 | +0.1686 | -0.4601 (-0.4825 to -0.2413) | +0.1663 | inception_v3 | no | 0.37 |
| standard | eurosat | gbc | 11 | +0.6424 | +0.0683 | +0.5740 (+0.3878 to +0.4963) | +0.0084 | densenet169 | no | 0.07 |
| standard | eurosat | lead | 11 | +0.6879 | +0.3599 | +0.3280 (+0.2425 to +0.2870) | +0.2393 | densenet121 | no | 0.06 |
| standard | bloodmnist | hscore | 11 | +0.5182 | +0.2091 | +0.3091 (+0.0514 to +0.7333) | +0.3074 | resnet101 | yes | 0.00 |
| standard | bloodmnist | logme | 11 | +0.0818 | +0.0909 | -0.0091 (-0.0784 to +0.2786) | +0.2988 | resnet101 | yes | 0.00 |
| standard | bloodmnist | sfda | 11 | +0.7727 | +0.2727 | +0.5000 (+0.3425 to +0.9055) | +0.1802 | densenet201 | no | 0.07 |
| standard | bloodmnist | ped | 11 | +0.6364 | +0.1455 | +0.4909 (+0.0963 to +0.9842) | +0.0009 | densenet201 | no | 0.07 |
| standard | bloodmnist | transrate | 11 | -0.2000 | -0.2727 | +0.0727 (-0.5890 to +0.3904) | -0.2153 | inception_v3 | no | 0.16 |
| standard | bloodmnist | gbc | 11 | +0.1091 | +0.0909 | +0.0182 (-0.0051 to +0.4432) | +0.1265 | googlenet | no | 0.01 |
| standard | bloodmnist | lead | 11 | +0.7273 | +0.0182 | +0.7091 (+0.3703 to +1.1804) | -0.0337 | densenet201 | no | 0.07 |
| hetero | cifar100 | hscore | 12 | +0.8601 | +0.8392 | +0.0210 (+0.0280 to +0.0490) | +0.7052 | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | cifar100 | logme | 12 | +0.8951 | +0.9301 | -0.0350 (-0.0280 to -0.0070) | +0.7709 | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | cifar100 | sfda | 12 | +0.9790 | +0.8462 | +0.1329 (+0.1259 to +0.1608) | +0.6567 | vit_base_patch14_dinov2.lvd142m | no | 0.16 |
| hetero | cifar100 | ped | 12 | +0.3147 | +0.1259 | +0.1888 (+0.1259 to +0.2308) | +0.1124 | convnextv2_base.fcmae | no | 59.43 |
| hetero | cifar100 | transrate | 12 | +0.8881 | +0.8252 | +0.0629 (+0.0629 to +0.0769) | +0.7494 | convnext_base.fb_in22k_ft_in1k | no | 0.04 |
| hetero | cifar100 | gbc | 12 | +0.9510 | +0.8112 | +0.1399 (+0.1189 to +0.1678) | +0.6309 | vit_base_patch14_dinov2.lvd142m | no | 0.16 |
| hetero | cifar100 | lead | 12 | +0.5944 | +0.4476 | +0.1469 (+0.0839 to +0.1608) | +0.5171 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes | 0.00 |
| hetero | pets | hscore | 12 | +0.9161 | +0.8531 | +0.0629 (+0.0350 to +0.1735) | +0.8240 | convnext_base.fb_in1k | yes | 0.00 |
| hetero | pets | logme | 12 | +0.9301 | +0.8601 | +0.0699 (+0.0559 to +0.2015) | +0.8091 | convnext_base.fb_in1k | yes | 0.00 |
| hetero | pets | sfda | 12 | +0.5664 | +0.3497 | +0.2168 (+0.1538 to +0.2022) | +0.1376 | convnext_base.fb_in22k_ft_in1k | no | 0.27 |
| hetero | pets | ped | 12 | -0.4196 | -0.4266 | +0.0070 (-0.0490 to +0.0070) | -0.4894 | convnextv2_base.fcmae | no | 4.83 |
| hetero | pets | transrate | 12 | +0.5664 | +0.1818 | +0.3846 (+0.2722 to +0.4266) | +0.0127 | vit_base_patch16_224.augreg_in21k_ft_in1k | no | 1.20 |
| hetero | pets | gbc | 12 | +0.9580 | +0.7133 | +0.2448 (+0.2085 to +0.2517) | +0.5045 | convnext_base.fb_in22k_ft_in1k | no | 0.27 |
| hetero | pets | lead | 12 | +0.0210 | -0.1678 | +0.1888 (+0.1331 to +0.2657) | -0.2581 | vit_base_patch16_224.augreg_in21k_ft_in1k | no | 1.20 |
| hetero | eurosat | hscore | 12 | +0.8531 | +0.1404 | +0.7128 (+0.4531 to +0.8566) | +0.0960 | convnext_base.clip_laion2b | no | 0.13 |
| hetero | eurosat | logme | 12 | +0.8042 | +0.0386 | +0.7656 (+0.5024 to +0.8848) | +0.0123 | convnext_base.clip_laion2b | no | 0.13 |
| hetero | eurosat | sfda | 12 | +0.8811 | +0.2211 | +0.6601 (+0.3899 to +0.8496) | +0.1543 | convnext_base.clip_laion2b | no | 0.13 |
| hetero | eurosat | ped | 12 | +0.6224 | +0.7509 | -0.1285 (-0.2092 to +0.0970) | +0.5709 | vit_base_patch16_224.dino | no | 0.15 |
| hetero | eurosat | transrate | 12 | -0.0839 | +0.4281 | -0.5120 (-0.4032 to -0.2906) | +0.5253 | convnext_base.fb_in22k_ft_in1k | yes | 0.00 |
| hetero | eurosat | gbc | 12 | +0.7762 | +0.1614 | +0.6148 (+0.4148 to +0.6782) | +0.0092 | convnext_base.clip_laion2b | no | 0.13 |
| hetero | eurosat | lead | 12 | +0.7203 | +0.5263 | +0.1940 (+0.0747 to +0.2992) | +0.2929 | vit_base_patch16_clip_224.laion2b | no | 0.15 |
| hetero | bloodmnist | hscore | 12 | +0.9371 | -0.0981 | +1.0351 (+0.8285 to +1.3010) | +0.0504 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | logme | 12 | +0.9371 | -0.0210 | +0.9581 (+0.7935 to +1.2480) | +0.0818 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | sfda | 12 | +0.9510 | +0.0280 | +0.9230 (+0.8460 to +1.1984) | +0.0885 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | ped | 12 | +0.8392 | +0.0736 | +0.7656 (+0.6780 to +1.0689) | +0.0667 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | transrate | 12 | +0.4196 | +0.1506 | +0.2690 (-0.0072 to +0.4443) | +0.3127 | convnext_base.fb_in22k_ft_in1k | yes | 0.00 |
| hetero | bloodmnist | gbc | 12 | +0.6993 | +0.0140 | +0.6853 (+0.4065 to +1.0845) | +0.1207 | vit_base_patch16_224.dino | no | 0.19 |
| hetero | bloodmnist | lead | 12 | +0.6993 | +0.2347 | +0.4646 (+0.4453 to +0.9537) | +0.0296 | vit_base_patch16_224.augreg_in21k_ft_in1k | no | 0.24 |

Frozen reference against the gold (C6 Outcome 1, oracle rho on the mean gold): standard cifar100 0.7455; standard pets 0.9182; standard eurosat 0.4795; standard bloodmnist 0.2909; hetero cifar100 0.8881; hetero pets 0.7692; hetero eurosat 0.4386; hetero bloodmnist 0.1156.

##### Final gold: Outcome 3. C6 hypothesis comparisons on the gap, per added estimator

A comparison holds if the larger gap is where predicted on the mean gold and in at least 2 of 3 single-seed golds (C6 rule); opposite, the reverse. Counts, not a significance claim.

| estimator | H1 holds | H1 opposite | H2 standard holds | H2 standard opposite | H2 hetero holds | H2 hetero opposite |
|---|---|---|---|---|---|---|
| sfda | 4/4 | 0/4 | 3/4 | 0/4 | 4/4 | 0/4 |
| ped | 2/4 | 2/4 | 4/4 | 0/4 | 2/4 | 2/4 |
| transrate | 3/4 | 1/4 | 3/4 | 1/4 | 1/4 | 3/4 |
| gbc | 3/4 | 0/4 | 3/4 | 1/4 | 4/4 | 0/4 |
| lead | 1/4 | 3/4 | 4/4 | 0/4 | 3/4 | 0/4 |


#### Section 14.19 on the final gold

The published golds and scores do not change, so outcomes 1 and 3 and the reading of 14.19 stay. parc_scaled is PARC with standardized PCA components (15.18).

##### Final gold: Outcome 2: weighted tau against the C6 gold

| target | variant | n | recorded gold | final gold |
|---|---|---|---|---|
| cifar100 | nleep_ours_k16 | 11 | +0.7086 | +0.7086 |
| cifar100 | nleep_ours_k4 | 11 | +0.6531 | +0.6531 |
| cifar100 | nleep_ours_k8 | 11 | +0.7288 | +0.7288 |
| cifar100 | nleep_ours_pub | 11 | +0.5739 | +0.5739 |
| cifar100 | parc_ours | 11 | +0.6216 | +0.6216 |
| cifar100 | parc_repo | 11 | +0.6797 | +0.6797 |
| cifar100 | parc_scaled | 11 | +0.6898 | +0.6898 |
| pets | nleep_ours_k16 | 11 | -0.1501 | +0.0282 |
| pets | nleep_ours_k4 | 11 | +0.4348 | +0.4009 |
| pets | nleep_ours_k8 | 11 | -0.0362 | -0.0436 |
| pets | nleep_ours_pub | 11 | -0.0424 | +0.1340 |
| pets | parc_ours | 11 | +0.2608 | +0.3544 |
| pets | parc_repo | 11 | +0.1210 | +0.0669 |
| pets | parc_scaled | 11 | -0.2739 | -0.1530 |

##### Final gold: parc_scaled beside the recorded PARC, by the rules of outcomes 1 and 3

| target | variant | tau_w against the LogME Table 5 golds | published (difference) | Spearman with parc_ours | Spearman with parc_repo |
|---|---|---|---|---|---|
| cifar100 | parc_ours | +0.6043 | Hu et al. 2024 (LEAD, arXiv 2507.14559 v1) -0.092 (+0.6963) | +1.0000 | +0.8273 |
| cifar100 | parc_scaled | +0.7361 | Hu et al. 2024 (LEAD, arXiv 2507.14559 v1) -0.092 (+0.8281) | +0.9000 | +0.8455 |
| cifar100 | parc_repo | +0.5582 | Hu et al. 2024 (LEAD, arXiv 2507.14559 v1) -0.092 (+0.6502) | +0.8273 | +1.0000 |
| pets | parc_ours | +0.1086 | Hu et al. 2024 (LEAD, arXiv 2507.14559 v1) 0.114 (-0.0054) | +1.0000 | +0.3455 |
| pets | parc_scaled | +0.4259 | Hu et al. 2024 (LEAD, arXiv 2507.14559 v1) 0.114 (+0.3119) | +0.2909 | +0.4091 |
| pets | parc_repo | +0.0084 | Hu et al. 2024 (LEAD, arXiv 2507.14559 v1) 0.114 (-0.1056) | +0.3455 | +1.0000 |

- parc_scaled against Hu et al. 2024 (LEAD, arXiv 2507.14559 v1): not within 0.1 on both targets.

#### Section 14.20 on the final gold (the C6 part; knowledge tracing does not change)

##### Final gold: D1. Practical significance of each failure (new results)

Ratio: regret over the pooled seed SD of the pick and the best (3 seeds); also the SD of the per-seed paired differences and the seeds on which the best beats the pick. Tied: regret at most the margin (0.001 AUC on KT, 0.1 points on vision). With 3 seeds the best can beat the pick on at most 3.

| result | zoo or regime | estimator | target | seed | pick | best | regret | seed SD | ratio | paired SD | ratio | best ahead | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C6 | standard | logme | cifar100 |  | resnet101 | resnet152 | 0.72 | 0.33 | 2.20 | 0.33 | 2.20 | 3/3 |  |
| C6 | standard | reference | cifar100 |  | densenet201 | resnet152 | 1.58 | 0.26 | 6.15 | 0.37 | 4.23 | 3/3 |  |
| C6 | standard | hscore | eurosat |  | resnet101 | resnet152 | 0.04 | 0.07 | 0.63 | 0.13 | 0.33 | 2/3 | tied |
| C6 | standard | logme | eurosat |  | resnet101 | resnet152 | 0.04 | 0.07 | 0.63 | 0.13 | 0.33 | 2/3 | tied |
| C6 | standard | reference | eurosat |  | densenet201 | resnet152 | 0.20 | 0.06 | 3.57 | 0.07 | 3.05 | 3/3 |  |
| C6 | standard | reference | bloodmnist |  | densenet201 | resnet101 | 0.07 | 0.04 | 1.81 | 0.02 | 4.04 | 3/3 | tied |
| C6 | hetero | hscore | cifar100 |  | convnext_base.fb_in22k_ft_in1k | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.04 | 0.22 | 0.20 | 0.33 | 0.13 | 2/3 | tied |
| C6 | hetero | logme | cifar100 |  | convnext_base.fb_in22k_ft_in1k | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.04 | 0.22 | 0.20 | 0.33 | 0.13 | 2/3 | tied |
| C6 | hetero | reference | cifar100 |  | vit_base_patch14_dinov2.lvd142m | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.16 | 0.19 | 0.85 | 0.33 | 0.50 | 2/3 |  |
| C6 | hetero | reference | pets |  | vit_base_patch14_dinov2.lvd142m | convnext_base.fb_in1k | 0.10 | 0.20 | 0.50 | 0.38 | 0.27 | 2/3 | tied |
| C6 | hetero | hscore | eurosat |  | convnext_base.clip_laion2b | convnext_base.fb_in22k_ft_in1k | 0.13 | 0.13 | 1.01 | 0.19 | 0.67 | 2/3 |  |
| C6 | hetero | logme | eurosat |  | convnext_base.clip_laion2b | convnext_base.fb_in22k_ft_in1k | 0.13 | 0.13 | 1.01 | 0.19 | 0.67 | 2/3 |  |
| C6 | hetero | reference | eurosat |  | vit_base_patch16_224.dino | convnext_base.fb_in22k_ft_in1k | 0.15 | 0.11 | 1.38 | 0.11 | 1.38 | 3/3 |  |
| C6 | hetero | hscore | bloodmnist |  | vit_base_patch16_224.dino | convnext_base.fb_in22k_ft_in1k | 0.19 | 0.12 | 1.63 | 0.04 | 4.36 | 3/3 |  |
| C6 | hetero | logme | bloodmnist |  | vit_base_patch16_224.dino | convnext_base.fb_in22k_ft_in1k | 0.19 | 0.12 | 1.63 | 0.04 | 4.36 | 3/3 |  |
| C6 | hetero | reference | bloodmnist |  | vit_base_patch16_224.dino | convnext_base.fb_in22k_ft_in1k | 0.19 | 0.12 | 1.63 | 0.04 | 4.36 | 3/3 |  |

| result | zoo or regime | estimator | rankings | failures | below 1 SD | below 2 SD | mean regret [interval]; leave-one-target-out range | the same, ties as zero | median seed SD (cells) |
|---|---|---|---|---|---|---|---|---|---|
| C6 | hetero | hscore | 4 | 3 | 1 | 3 | 0.09 [0.02, 0.16]; 0.06 to 0.12 | 0.08 [0.00, 0.16]; 0.04 to 0.11 | 0.14 (48) |
| C6 | hetero | logme | 4 | 3 | 1 | 3 | 0.09 [0.02, 0.16]; 0.06 to 0.12 | 0.08 [0.00, 0.16]; 0.04 to 0.11 | 0.14 (48) |
| C6 | hetero | reference | 4 | 4 | 2 | 4 | 0.15 [0.12, 0.18]; 0.14 to 0.17 | 0.13 [0.04, 0.18]; 0.11 to 0.17 | 0.14 (48) |
| C6 | standard | hscore | 4 | 1 | 1 | 1 | 0.01 [0.00, 0.03]; 0.00 to 0.01 | 0.00 [0.00, 0.00]; 0.00 to 0.00 | 0.15 (44) |
| C6 | standard | logme | 4 | 2 | 1 | 1 | 0.19 [0.00, 0.54]; 0.01 to 0.26 | 0.18 [0.00, 0.54]; 0.00 to 0.24 | 0.15 (44) |
| C6 | standard | reference | 4 | 3 | 0 | 1 | 0.46 [0.03, 1.20]; 0.09 to 0.62 | 0.45 [0.00, 1.19]; 0.07 to 0.60 | 0.15 (44) |

##### Final gold: D2 on C6: target-level intervals for the headline numbers (mean gold)

Cluster bootstrap over the 4 targets of a zoo (analysis/intervals.py cluster_ci, 20,000 resamples, random.Random(0), equal-tail 95%), then the leave-one-target-out range. With 4 targets there are 35 distinct resamples, so the intervals are coarse; an interval that spans zero is inconclusive. Regret in accuracy points.

| zoo | estimator | quantity | value [interval]; leave-one-target-out range | targets | dropped resamples |
|---|---|---|---|---|---|
| standard | hscore | rho_tuned | +0.6243 [+0.3477, +0.7682]; +0.5748 to +0.7627 | 4 | 0 |
| standard | hscore | top1 | 0.7500 [0.2500, 1.0000]; 0.6667 to 1.0000 | 4 | 0 |
| standard | hscore | regret | 0.01 [0.00, 0.03]; 0.00 to 0.01 | 4 | 0 |
| standard | hscore | rho_frozen | +0.5696 [+0.4605, +0.7091]; +0.5019 to +0.6171 | 4 | 0 |
| standard | hscore | gap | -0.0547 [-0.2684, +0.1840]; -0.1759 to +0.0423 | 4 | 0 |
| standard | logme | rho_tuned | +0.5184 [+0.2505, +0.7864]; +0.4185 to +0.6609 | 4 | 0 |
| standard | logme | top1 | 0.5000 [0.0000, 1.0000]; 0.3333 to 0.6667 | 4 | 0 |
| standard | logme | regret | 0.19 [0.00, 0.54]; 0.01 to 0.26 | 4 | 0 |
| standard | logme | rho_frozen | +0.3831 [+0.1753, +0.5909]; +0.2866 to +0.4835 | 4 | 0 |
| standard | logme | gap | -0.1353 [-0.2194, -0.0432]; -0.1774 to -0.0986 | 4 | 0 |
| standard | reference | rho_tuned | +0.6085 [+0.3852, +0.8318]; +0.5053 to +0.7144 | 4 | 0 |
| standard | reference | top1 | 0.2500 [0.0000, 0.7500]; 0.0000 to 0.3333 | 4 | 0 |
| standard | reference | regret | 0.46 [0.03, 1.20]; 0.09 to 0.62 | 4 | 0 |
| hetero | hscore | rho_tuned | +0.4336 [+0.0211, +0.8462]; +0.2938 to +0.6109 | 4 | 0 |
| hetero | hscore | top1 | 0.2500 [0.0000, 0.7500]; 0.0000 to 0.3333 | 4 | 0 |
| hetero | hscore | regret | 0.09 [0.02, 0.16]; 0.06 to 0.12 | 4 | 0 |
| hetero | hscore | rho_frozen | +0.8916 [+0.8566, +0.9266]; +0.8765 to +0.9044 | 4 | 0 |
| hetero | hscore | gap | +0.4580 [+0.0420, +0.8740]; +0.2656 to +0.6036 | 4 | 0 |
| hetero | logme | rho_tuned | +0.4519 [+0.0088, +0.8951]; +0.2926 to +0.6096 | 4 | 0 |
| hetero | logme | top1 | 0.2500 [0.0000, 0.7500]; 0.0000 to 0.3333 | 4 | 0 |
| hetero | logme | regret | 0.09 [0.02, 0.16]; 0.06 to 0.12 | 4 | 0 |
| hetero | logme | rho_frozen | +0.8916 [+0.8357, +0.9336]; +0.8765 to +0.9207 | 4 | 0 |
| hetero | logme | gap | +0.4397 [+0.0175, +0.8618]; +0.2669 to +0.5979 | 4 | 0 |
| hetero | reference | rho_tuned | +0.5529 [+0.2771, +0.8287]; +0.4411 to +0.6986 | 4 | 0 |
| hetero | reference | top1 | 0.0000 [0.0000, 0.0000]; 0.0000 to 0.0000 | 4 | 0 |
| hetero | reference | regret | 0.15 [0.12, 0.18]; 0.14 to 0.17 | 4 | 0 |

##### Final gold: Recorded and final values

| task | zoo | estimator | quantity | recorded gold | final gold |
|---|---|---|---|---|---|
| D1 | hetero | hscore | mean_regret | 0.08 | 0.09 |
| D1 | hetero | hscore | mean_regret0 | 0.05 | 0.08 |
| D1 | hetero | hscore | failures | 3 | 3 |
| D1 | hetero | hscore | below1 | 2 | 1 |
| D1 | hetero | hscore | below2 | 3 | 3 |
| D1 | hetero | logme | mean_regret | 0.08 | 0.09 |
| D1 | hetero | logme | mean_regret0 | 0.05 | 0.08 |
| D1 | hetero | logme | failures | 3 | 3 |
| D1 | hetero | logme | below1 | 2 | 1 |
| D1 | hetero | logme | below2 | 3 | 3 |
| D1 | hetero | reference | mean_regret | 0.15 | 0.15 |
| D1 | hetero | reference | mean_regret0 | 0.12 | 0.13 |
| D1 | hetero | reference | failures | 4 | 4 |
| D1 | hetero | reference | below1 | 2 | 2 |
| D1 | hetero | reference | below2 | 4 | 4 |
| D1 | standard | hscore | mean_regret | 0.01 | 0.01 |
| D1 | standard | hscore | mean_regret0 | 0.00 | 0.00 |
| D1 | standard | hscore | failures | 2 | 1 |
| D1 | standard | hscore | below1 | 1 | 1 |
| D1 | standard | hscore | below2 | 2 | 1 |
| D1 | standard | logme | mean_regret | 0.19 | 0.19 |
| D1 | standard | logme | mean_regret0 | 0.18 | 0.18 |
| D1 | standard | logme | failures | 3 | 2 |
| D1 | standard | logme | below1 | 1 | 1 |
| D1 | standard | logme | below2 | 2 | 1 |
| D1 | standard | reference | mean_regret | 0.46 | 0.46 |
| D1 | standard | reference | mean_regret0 | 0.44 | 0.45 |
| D1 | standard | reference | failures | 3 | 3 |
| D1 | standard | reference | below1 | 0 | 0 |
| D1 | standard | reference | below2 | 0 | 1 |
| D2 | standard | hscore | rho_tuned | +0.5607 | +0.6243 |
| D2 | standard | hscore | top1 | 0.5000 | 0.7500 |
| D2 | standard | hscore | regret | 0.01 | 0.01 |
| D2 | standard | hscore | rho_frozen | +0.5696 | +0.5696 |
| D2 | standard | hscore | gap | +0.0090 | -0.0547 |
| D2 | standard | logme | rho_tuned | +0.4525 | +0.5184 |
| D2 | standard | logme | top1 | 0.2500 | 0.5000 |
| D2 | standard | logme | regret | 0.19 | 0.19 |
| D2 | standard | logme | rho_frozen | +0.3831 | +0.3831 |
| D2 | standard | logme | gap | -0.0694 | -0.1353 |
| D2 | standard | reference | rho_tuned | +0.5710 | +0.6085 |
| D2 | standard | reference | top1 | 0.2500 | 0.2500 |
| D2 | standard | reference | regret | 0.46 | 0.46 |
| D2 | hetero | hscore | rho_tuned | +0.4924 | +0.4336 |
| D2 | hetero | hscore | top1 | 0.2500 | 0.2500 |
| D2 | hetero | hscore | regret | 0.08 | 0.09 |
| D2 | hetero | hscore | rho_frozen | +0.8916 | +0.8916 |
| D2 | hetero | hscore | gap | +0.3992 | +0.4580 |
| D2 | hetero | logme | rho_tuned | +0.5134 | +0.4519 |
| D2 | hetero | logme | top1 | 0.2500 | 0.2500 |
| D2 | hetero | logme | regret | 0.08 | 0.09 |
| D2 | hetero | logme | rho_frozen | +0.8916 | +0.8916 |
| D2 | hetero | logme | gap | +0.3782 | +0.4397 |
| D2 | hetero | reference | rho_tuned | +0.5556 | +0.5529 |
| D2 | hetero | reference | top1 | 0.0000 | 0.0000 |
| D2 | hetero | reference | regret | 0.15 | 0.15 |

Every value, recorded and final: 3c_final_gold.tsv 342f44e28404e5fb9878637dc2d3de60.

How to read the report: its column 'recorded gold' is the gold as recorded in 14.14, before
correction 15.27. 9 of the 92 cases have another rate than that; two of them are the corrections of
15.27 (vit_base_patch16_clip_224.laion2b and convnext_base.clip_laion2b on BloodMNIST) and 7 come
from Experiment 1. The reading below compares with the corrected values. Definitions: the final gold
is read by final_gold() of analysis/paperB_c6_final_gold.py (line 62), which stops if a gold differs
at an unchanged rate; the hypothesis counts are comparisons() and reading() of
analysis/paperB_c6_vision.py (lines 203 and 222), the 6-of-8 rule reading() of
analysis/paperB_c7_estimators.py (line 169), 14.19 outcomes() of analysis/paperB_e1_partb.py (line
72), 14.20 c6_d1(), d1_summary() and c6_d2() of analysis/paperB_stats_new.py (lines 88, 210 and
228). The H-score and LogME parts were recomputed once without project code and agree; the other
estimators and PARC were not. Limits: 3 seeds and 4 targets per zoo; the counts are not significance
claims; the new targets are not in these analyses (five of the seven estimators on them: 14.29; PED
and LEAD were not run there). The earlier sections stay as recorded;
analysis/make_paperB_f1_vision.py still reads the recorded table of 14.14. How the result enters
Paper B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.33 | 3c, the analyses of 14.14, 14.15, 14.19 and 14.20 on the final gold | pre-specified rerun with the recorded definitions (each keeps the class of its section) | yes | "Evidence class: a pre-specified rerun; each analysis keeps the class of its section," |

_Read: on the final gold the readings of 14.14 stand (H1 Mixed, H2 Supported in both zoos), one
reading of 14.15 changes (TransRate goes from 'the gap holds' to mixed), and so does one of 14.20
(the LogME gap of the standard zoo goes from inconclusive to below zero). 'Was' below is the value
after correction 15.27. 14.14. For H1 the shift comparison still holds on 1/4 targets (Pets), and
the opposite on 1/4 (CIFAR-100; was 2/4). On the mean gold the shift is larger in the heterogeneous
zoo on 3 of 4 targets, but on EuroSAT and BloodMNIST in only 1 of 3 seeds, so neither direction
holds there. On EuroSAT the heterogeneous rho_ref falls from 0.7123 to 0.4386, below the 0.4795 of
the standard zoo. For H2 in the standard zoo 7/8 gap comparisons hold (was 6/8). On heterogeneous
BloodMNIST rho_ref is 0.1156 (was -0.0595). Without convnextv2_base.fcmae (post hoc) H1 stays Mixed,
and the shift comparison holds on 3/4 targets (was 2/4). 14.15. The gap holds for H-score (6 of 8
cells), SFDA (7), PED (6, was 7), GBC (7, was 6) and LEAD (7, was 6). TransRate has 4 (was 6): its
gap turns negative on standard Pets (+0.0455 to -0.0091) and on heterogeneous EuroSAT (+0.0424 to
-0.5120). LogME stays mixed with 3 (was 4). H-score and PED are at the threshold; PED has 5, 5 and 6
cells on the single seeds and loses heterogeneous EuroSAT (+0.1873 to -0.1285). The hypothesis
counts of the added estimators move by one or two targets: H1 holds for TransRate on 3/4 (was 4/4),
and H2 holds in the heterogeneous zoo for PED on 2/4 (was 3/4) and for LEAD on 3/4 (was 2/4), and in
the standard zoo for LEAD on 4/4 (was 3/4). 14.20. In the heterogeneous zoo the mean gap over the 4
targets is above zero for both scores, +0.4580 [+0.0420, +0.8740] for H-score (was +0.3790) and
+0.4397 [+0.0175, +0.8618] for LogME (was +0.3344); all four H-score gaps are positive, so that
interval cannot reach zero. In the standard zoo the H-score gap is inconclusive (-0.0547 [-0.2684,
+0.1840]), as before, and the LogME gap is now below zero (-0.1353 [-0.2194, -0.0432], was -0.0694
[-0.2023, +0.1011]). These are the values of 14.29. Over all 7 heterogeneous targets the H-score gap
is inconclusive and the LogME gap above zero (14.29), and neither passes the test against seed noise
(14.30). H-score now misses the best model on 1 of 4 standard targets (was 2) and LogME on 2 (was
3); in the heterogeneous zoo both still miss it on 3, and their loss on EuroSAT, 0.13 points, is now
beyond the 0.1-point margin, so the mean regret with ties as zero is 0.08 (was 0.05). 14.19. Nothing
changes on CIFAR-100. On Pets the weighted tau against our gold moves for every variant, and for two
of the four NLEEP settings the sign changes (-0.1501 to +0.0282 and -0.0424 to +0.1340). PARC with
standardized components has +0.6898 on CIFAR-100 and -0.1530 on Pets against our gold; against the
LogME Table 5 golds it has +0.7361 and +0.4259, not within 0.1 of the published PARC values. With it
in the place of our PARC in the rule of 14.19, that comparison cannot judge it either._

### 14.34 LP-FT below the frozen reference, and the adaptation regimes on the final gold (additional experiments 3a and 3b)

Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 3): 3a, linear probing
then fine-tuning (LP-FT) for the models whose fine-tuned accuracy is below their frozen reference;
3b, the adaptation regimes of 14.18 on the final gold of 14.29. 3c is in 14.33. Design:
docs/paperB_vision_extension_design.md (commit 5cfe1e3, 2026-12-27); script commits 80d15d8, c1b1e78
and 4ec9865 (2026-12-27), before the final gold existed. Evidence class: 3a is pre-specified, with
amendment 3 for one case; 3b is a pre-specified rerun, read descriptively as in 14.18 (2 targets, no
interval). Known before the design: 10 cases below their reference, 9 of them on Pets, and the runs
of 14.18, which include LP-FT of convnextv2_base.fcmae on CIFAR-100. Known before the report: the
fine-tuned accuracies and the F rows of 3b (14.29). New in 3b are 18 last-block and LP-FT runs.
Cluster jobs: 15 training jobs with 45 runs, 13130066 for the case of amendment 3 (3 runs), and
13130067 for the report.

Amendment 3 (commit b7a4f20, script 02ef02b): LP-FT of densenet121 on Pets stopped at its start
check on both tries (13125060 and 13127073), before any training step, with a start accuracy of 2.72
against a reference of 92.80 on the validation images. 26 of the 37 weights of one feature of the
frozen readout are larger than the largest float16 value, so in 16-bit precision the outputs were
not numbers. For this case only, the start check, the training and the evaluation ran in float32;
readout, rate, seeds and all other settings stayed. The amendment was written after the other 45
runs had finished and, as it states, before any LP-FT or block test accuracy of them was read. The
rerun started at 92.80 and had no non-finite loss. All other runs use 16-bit mixed precision.

Readouts: LP-FT starts from the folded frozen readout, those of 14.18 for the heterogeneous zoo on
CIFAR-100 and EuroSAT, the refits of 14.32 for Pets and the saved weights for DermaMNIST-C. 14.32
says that two stopped refit jobs did not log their CPU model; lookup jobs on both nodes, c0687 and
c0625, give Intel Xeon E5-2680 v4 (2026-12-30).

Files (md5): docs/paperB_vision_extension_design.md bec1021f6dab82bc4758ef137861b6a3,
docs/paperB_vision_extension_amendment1.md 41d69a735d3b86f02c1aa14f9e315c2b,
docs/paperB_vision_extension_amendment3.md cca250e4bc3cc02c6ab59802ea490ab8,
docs/paperB_c5_vision_amendment1.md ff689d52efd9864e0a9dca4d2d96abcd,
analysis/paperB_vision_adapt.py 4487b961033c3143bb9cc76265afb9d4, analysis/paperB_c5_vision.py
ee6c71a2d4e48d1d9ce9b75c58d01a3a, analysis/paperB_vision_extension.py
e6b141ebfc2bf217226416789b08c83d, scripts/c5_vision.py ac64e41ecab1e4ee8db98ed67ffdf608,
scripts/c6x_adapt.py e84eb59d3cf870967cfec7203cdb0837, scripts/c6x_adapt_fp32.py
56038d937e6a5664bbe21ba57ceae6de, tests/test_paperB_vision_adapt.py
b3a00fbe03afb597d8a2fc2435a89b73, tests/test_c6x_adapt.py 37a2045648cc1e9b213213d940de760c,
tests/test_c6x_adapt_fp32.py ea81386e5b5091b4001c4fd730dbd4f3, 3_adaptation.md
947de40c73c25f2a64b4485a12657c71, 3_adaptation_3a.tsv 50815e1a34bb386f9c0a609df4d222d0,
3_adaptation_3b.tsv 83cd613125c6f718701458279236c507. The data files are listed in the report.

Recorded lines this concerns, quoted (section in brackets):

- (14.18) "| cifar100 | F (C6 gold) | 0.8741 | +0.0350 | -0.0140 | 0.16 | 0.04 | 0.04 |"
- (14.18) "| eurosat | LP-FT | 0.6084 | +0.4126 | +0.2937 | 0.12 | 0.12 | 0.12 |"
- (14.18) "| eurosat | F (C6 gold) | 0.7123 | +0.4110 | +0.3516 | 0.12 | 0.10 | 0.10 |"
- (14.18) "| F minus LP-FT | shift | eurosat | +0.1039 | no prediction |  | -0.1157, +0.0443, +0.1729 |"
- (14.18) "| eurosat | F (C6 gold) | 98.30 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes |"
- (14.29) "| hetero | eurosat | convnext_base.fb_in1k | 0.0003, 0.001 | 0.0001 | 0.0003 | 98.35 | 98.45 | 98.40 | 98.59 | no |"
- (14.29) "| hetero | eurosat | convnext_base.fb_in22k_ft_in1k | 0.0003, 0.001 | 0.0001 | 0.0003 | 98.45 | 98.48 | 98.52 | 98.71 | no |"
- (14.32) "| standard | pets | logme | 3669 | -0.1455 [-0.2947, +0.0712] |"

Report, its title replaced by this heading and its headings lowered two levels, with 'Final gold:'
put before the headings that 14.18 also has; otherwise verbatim:

Design docs/paperB_vision_extension_design.md bec1021f6dab82bc4758ef137861b6a3. Script md5 4487b961033c3143bb9cc76265afb9d4. Evidence class: pre-specified.

Inputs: final gold 07ecaa327e1340033894ead822caf5d1, recorded gold b5bdd82cc27c71dd81628bf9d213e63d, table of 14.18 fce72b34a21d94d983a19a297bf84d47. New runs: 48, with a non-finite loss: 0; runs of 14.18 read: 144, kept at an unchanged rate: 126. Every accuracy recomputed from the saved predictions. Reproduced first: every value of the table of 14.18, from the recorded gold.

#### Experiment 3a: LP-FT for models below their frozen reference

Cases with a mean gold below the frozen reference: 19; with LP-FT runs: 11; beyond the cap, not run: 8. LP-FT reaches the reference or more on 5 of 11, compared as numbers of correct images over the 3 seeds. Test accuracy in points; 'runs' says where the LP-FT runs come from.

| zoo | target | model | rate | runs | reference | fine-tuned | LP-FT | reaches the reference |
|---|---|---|---|---|---|---|---|---|
| hetero | cifar100 | convnextv2_base.fcmae | 3e-05 | 14.18 | 44.21 | 31.65 | 53.00 | yes |
| standard | pets | mnasnet1_0 | 0.001 | new | 90.90 | 89.25 | 90.42 | no |
| hetero | pets | vit_base_patch16_224.dino | 0.0001 | new | 93.65 | 92.34 | 92.43 | no |
| hetero | pets | vit_base_patch14_dinov2.lvd142m | 1e-05 | new | 95.91 | 94.76 | 96.02 | yes |
| standard | pets | mobilenet_v2 | 0.0003 | new | 90.92 | 89.83 | 90.70 | no |
| hetero | pets | vit_base_patch16_224.augreg_in21k_ft_in1k | 3e-05 | new | 94.49 | 93.66 | 94.76 | yes |
| standard | pets | densenet121 | 0.0001 | new | 91.50 | 90.94 | 91.93 | yes |
| standard | pets | inception_v3 | 0.0001 | new | 93.16 | 92.77 | 92.23 | no |
| standard | pets | resnet152 | 3e-05 | new | 92.83 | 92.56 | 93.63 | yes |
| hetero | pets | convnext_base.fb_in22k_ft_in1k | 0.0001 | new | 94.77 | 94.59 | 94.63 | no |
| hetero | dermamnist_c | convnextv2_base.fcmae | 3e-05 | new | 84.27 | 82.02 | 77.97 | no |
| hetero | dtd | vit_base_patch16_224.dino | 0.0001 | not run | 75.90 | 73.23 |  |  |
| hetero | dtd | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.0001 | not run | 78.94 | 77.57 |  |  |
| hetero | dtd | vit_base_patch16_clip_224.laion2b | 3e-05 | not run | 81.91 | 80.69 |  |  |
| standard | dtd | densenet121 | 0.0003 | not run | 71.28 | 70.05 |  |  |
| standard | dtd | densenet201 | 0.0003 | not run | 72.13 | 71.47 |  |  |
| hetero | dtd | convnext_base.clip_laiona | 3e-05 | not run | 81.22 | 80.64 |  |  |
| standard | dtd | densenet169 | 0.0003 | not run | 71.44 | 70.92 |  |  |
| hetero | dtd | convnext_base.clip_laion2b | 3e-05 | not run | 81.17 | 80.74 |  |  |

Check only: the gaps with the LP-FT value in place of the gold for the cases that were run. Normal fine-tuning stays the main result.

| zoo | target | estimator | cases replaced | gap | gap with LP-FT |
|---|---|---|---|---|---|
| standard | pets | hscore | 5 | +0.0091 | +0.0575 |
| standard | pets | logme | 5 | -0.1455 | +0.0531 |
| hetero | cifar100 | hscore | 1 | +0.0210 | +0.0210 |
| hetero | cifar100 | logme | 1 | -0.0350 | -0.0350 |
| hetero | pets | hscore | 4 | +0.0629 | +0.0769 |
| hetero | pets | logme | 4 | +0.0699 | +0.0909 |
| hetero | dermamnist_c | hscore | 1 | -0.0885 | -0.0885 |
| hetero | dermamnist_c | logme | 1 | +0.0305 | +0.0305 |

#### Experiment 3b: adaptation regimes on the final gold

Heterogeneous cases on cifar100 and eurosat with a changed rate: 3 (cifar100 convnext_base.fb_in1k 0.0001 to 0.0003, eurosat convnext_base.fb_in1k 0.0001 to 0.0003, eurosat convnext_base.fb_in22k_ft_in1k 0.0001 to 0.0003). F is the final gold here, not the gold of 14.14. Definitions and direction counts as in 14.18.

#### Final gold: Outcome 1 and 2. Shift and estimator gaps per regime (mean gold)

| target | regime | rho_ref | gap hscore | gap logme | reference regret | hscore regret | logme regret |
|---|---|---|---|---|---|---|---|
| cifar100 | P (frozen reference) | 1.0000 | +0.0000 | +0.0000 | 0.00 | 3.35 | 3.35 |
| cifar100 | B (last block) | 0.9510 | -0.1049 | -0.0699 | 0.00 | 0.62 | 0.62 |
| cifar100 | LP-FT | 0.9650 | +0.0629 | +0.0420 | 0.00 | 1.44 | 1.44 |
| cifar100 | F (C6 gold) | 0.8881 | +0.0210 | -0.0350 | 0.16 | 0.04 | 0.04 |
| eurosat | P (frozen reference) | 1.0000 | +0.0000 | +0.0000 | 0.00 | 0.33 | 0.33 |
| eurosat | B (last block) | 0.8112 | +0.2168 | +0.2308 | 0.40 | 0.00 | 0.00 |
| eurosat | LP-FT | 0.6084 | +0.5175 | +0.5315 | 0.12 | 0.12 | 0.12 |
| eurosat | F (C6 gold) | 0.4386 | +0.7128 | +0.7656 | 0.15 | 0.13 | 0.13 |

#### Final gold: Directions (descriptive; the C5 design's vision rule)

Predicted: the shift correlation is lower and each gap higher for the deeper regime. A difference within 1e-12 of zero counts as equal. B minus P and F minus B carry the prediction; F minus LP-FT and LP-FT minus P are reported without one. Seeds: the same difference on the single-seed golds (P is the same in every seed).

| pair | quantity | target | difference, mean gold | predicted direction | seeds in the predicted direction (k of 3) | single-seed differences |
|---|---|---|---|---|---|---|
| B minus P | shift | cifar100 | -0.0490 | yes | 3 | -0.0490, -0.0490, -0.0420 |
| B minus P | shift | eurosat | -0.1888 | yes | 3 | -0.2308, -0.1399, -0.1958 |
| B minus P | gap hscore | cifar100 | -0.1049 | opposite | 0 | -0.1049, -0.1049, -0.0839 |
| B minus P | gap hscore | eurosat | +0.2168 | yes | 3 | +0.2867, +0.1259, +0.2448 |
| B minus P | gap logme | cifar100 | -0.0699 | opposite | 0 | -0.0699, -0.0699, -0.0629 |
| B minus P | gap logme | eurosat | +0.2308 | yes | 3 | +0.2937, +0.1538, +0.2448 |
| F minus B | shift | cifar100 | -0.0629 | yes | 3 | -0.0979, -0.0490, -0.0699 |
| F minus B | shift | eurosat | -0.3726 | yes | 3 | -0.1938, -0.2040, -0.4679 |
| F minus B | gap hscore | cifar100 | +0.1259 | yes | 3 | +0.1538, +0.1329, +0.1259 |
| F minus B | gap hscore | eurosat | +0.4960 | yes | 3 | +0.2015, +0.3273, +0.6119 |
| F minus B | gap logme | cifar100 | +0.0350 | yes | 3 | +0.0490, +0.0420, +0.0559 |
| F minus B | gap logme | eurosat | +0.5348 | yes | 3 | +0.2438, +0.3486, +0.6400 |
| F minus LP-FT | shift | cifar100 | -0.0769 | no prediction |  | -0.1189, -0.0769, -0.0769 |
| F minus LP-FT | shift | eurosat | -0.1698 | no prediction |  | -0.0175, -0.1228, -0.1156 |
| F minus LP-FT | gap hscore | cifar100 | -0.0420 | no prediction |  | -0.0350, -0.0210, -0.0210 |
| F minus LP-FT | gap hscore | eurosat | +0.1953 | no prediction |  | -0.0596, +0.1860, +0.3363 |
| F minus LP-FT | gap logme | cifar100 | -0.0769 | no prediction |  | -0.0839, -0.0490, -0.0490 |
| F minus LP-FT | gap logme | eurosat | +0.2341 | no prediction |  | +0.0035, +0.2491, +0.3257 |
| LP-FT minus P | shift | cifar100 | -0.0350 | no prediction |  | -0.0280, -0.0210, -0.0350 |
| LP-FT minus P | shift | eurosat | -0.3916 | no prediction |  | -0.4070, -0.2210, -0.5482 |
| LP-FT minus P | gap hscore | cifar100 | +0.0629 | no prediction |  | +0.0839, +0.0490, +0.0629 |
| LP-FT minus P | gap hscore | eurosat | +0.5175 | no prediction |  | +0.5479, +0.2672, +0.5204 |
| LP-FT minus P | gap logme | cifar100 | +0.0420 | no prediction |  | +0.0629, +0.0210, +0.0420 |
| LP-FT minus P | gap logme | eurosat | +0.5315 | no prediction |  | +0.5340, +0.2533, +0.5590 |

Counts over the 2 targets (mean gold):

- B minus P, shift: predicted direction on 2 of 2 targets.
- B minus P, gap hscore: predicted direction on 1 of 2 targets.
- B minus P, gap logme: predicted direction on 1 of 2 targets.
- F minus B, shift: predicted direction on 2 of 2 targets.
- F minus B, gap hscore: predicted direction on 2 of 2 targets.
- F minus B, gap logme: predicted direction on 2 of 2 targets.

#### Final gold: Accuracy by regime and best candidate

| target | regime | mean test accuracy over models | best candidate | same as F's |
|---|---|---|---|---|
| cifar100 | P (frozen reference) | 76.81 | vit_base_patch14_dinov2.lvd142m | no |
| cifar100 | B (last block) | 77.01 | vit_base_patch14_dinov2.lvd142m | no |
| cifar100 | LP-FT | 84.09 | vit_base_patch14_dinov2.lvd142m | no |
| cifar100 | F (C6 gold) | 81.60 | vit_base_patch16_224.augreg_in21k_ft_in1k | yes |
| eurosat | P (frozen reference) | 96.15 | vit_base_patch16_224.dino | no |
| eurosat | B (last block) | 96.83 | convnext_base.clip_laion2b | no |
| eurosat | LP-FT | 97.90 | vit_base_patch16_224.augreg_in21k_ft_in1k | no |
| eurosat | F (C6 gold) | 98.34 | convnext_base.fb_in22k_ft_in1k | yes |

#### Final gold: Run checks

- C5 vision runs: 144; with a non-finite loss: 0; LP-FT start accuracy within 0.10 points of the frozen reference validation accuracy (largest of 72); last-block runs with frozen tensors checked unchanged: 72.

Tables: 3_adaptation_3a.tsv 50815e1a34bb386f9c0a609df4d222d0, 3_adaptation_3b.tsv 83cd613125c6f718701458279236c507.

How to read the report: 'F (C6 gold)' is the final gold of 14.29 here. Its run checks at the end
cover the 144 runs of 3b (126 of 14.18 and 18 new); the other 30 new runs also passed the start
check, all within 0.14 points of the frozen reference on the validation images. Definitions: the
case list is adaptation_cases() of scripts/c6x_adapt.py (line 50), the count of 3a lpft_check() and
the gaps with replaced values replaced_gaps() of analysis/paperB_vision_adapt.py (lines 98 and 115),
the regimes golds() and directions() of analysis/paperB_c5_vision.py (lines 83 and 115). Margins of
3a on Pets, in correct test images summed over the 3 seeds (11,007 in all): the cases that reach the
reference are above it by 12 (vit_base_patch14_dinov2.lvd142m, above on 2 of 3 seeds), 29
(vit_base_patch16_224.augreg_in21k_ft_in1k, above on 2 seeds and equal on 1), 48 (densenet121) and
88 (resnet152), the last two above on 3 of 3 seeds; the closest misses are 15
(convnext_base.fb_in22k_ft_in1k) and 25 (mobilenet_v2). Two of the cases that reach it and two that
miss it are thus less than 0.3 points away, and the binomial standard error of one accuracy on the
3,669 test images is about 0.3 to 0.5 points. DermaMNIST-C, computed from the saved predictions for
this section: 948 of the 1,227 test images are in one class; convnextv2_base.fcmae after LP-FT has
949, 971 and 950 correct images (seeds 42, 1, 2) and gives that class to 99.4%, 88.6% and 96.2% of
the images; its validation accuracy falls from 88.31 at the start to 78.18, 80.98 and 80.28, where
naming that class alone gives 78.18. Standard Pets, post hoc: with one of the 5 replaced values left
out, the LogME gap runs from -0.0636 (without inception_v3) to +0.0896 (without resnet152), and it
is +0.0440 without densenet121. Recomputed once without project code from the saved predictions, and
equal: all of 3a but the LP-FT value taken from 14.18, and the F rows of 3b. The B and LP-FT rows of
3b were not recomputed that way; the script first reproduces every value of the table of 14.18. The
per-seed LP-FT values of convnextv2_base.fcmae on CIFAR-100 are not in 14.18 and were not looked at.
Limits: 3 seeds; no intervals, and the noise of the test images is not covered; one rate per case,
the one chosen for normal fine-tuning, so LP-FT at its own best rate could do better; the cases were
selected for a low fine-tuned mean, so part of a gain over that mean is expected from chance alone;
the 8 cases not run are all on DTD, so 3a says nothing about that target; one case ran in another
precision. How the result enters Paper B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.34 | 3a, LP-FT for models below their frozen reference | pre-specified (design and scripts before the final gold; amendment 3 for one case; one case reuses runs of 14.18; most cases on the list known before the design) | yes | "Evidence class: 3a is pre-specified, with" |
| 14.34 | 3b, the regimes of 14.18 on the final gold | pre-specified rerun, descriptive reading | yes | "3b is a pre-specified rerun, read descriptively as in 14.18" |

_Read: 3a. LP-FT brings 5 of the 11 cases that were run to their frozen reference or above. Without
densenet121 on Pets, the case in another precision, it is 4 of 10. One of the 5 is the case taken
from 14.18. Four calls on Pets, two in each direction, rest on small margins (see above), and no
interval was computed, so the count is descriptive. At the rate of normal fine-tuning, the deficit
is thus gone with LP-FT in some cases and not in others. The 8 cases beyond the cap, all on DTD,
were not run. The LP-FT mean is above that of normal fine-tuning in all cases but two, though barely
for two of them on Pets (94.63 against 94.59 and 92.43 against 92.34), and the cases were selected
for a low fine-tuned mean, so part of that is expected from chance alone. The two exceptions are
inception_v3 on Pets (92.23 against 92.77) and convnextv2_base.fcmae on DermaMNIST-C (77.97 against
82.02, reference 84.27). In the second LP-FT fails: it starts at the reference and ends close to
naming the most common class for every image (see above). On Pets the differences from the reference
are small, as were those of normal fine-tuning: the largest shortfall is 92.43 against 93.65
(vit_base_patch16_224.dino), the largest excess 93.63 against 92.83 (resnet152). Only on CIFAR-100
is the gain large (53.00 against 31.65 fine-tuned and 44.21 frozen), for convnextv2_base.fcmae
again, whose fine-tuning is unstable there. Check only: with the LP-FT values in place, the LogME
gap of the standard zoo on Pets changes sign (-0.1455 to +0.0531), but the new value lies inside the
interval of 14.32 for this gap ([-0.2947, +0.0712]) and its sign depends on single cases (see
above), so this is no evidence of a real change. The H-score gap goes from +0.0091 to +0.0575. In
the heterogeneous zoo on Pets the LogME and H-score gaps go from +0.0699 to +0.0909 and from +0.0629
to +0.0769; on CIFAR-100 and DermaMNIST-C nothing changes. Such a ranking mixes two training
methods, LP-FT only where fine-tuning fell short, so normal fine-tuning stays the main result. 3b.
Descriptive. All six direction counts are the same as in 14.18: the shift is in the predicted
direction on 2 of 2 targets for both pairs (for B minus P almost by construction, because P's
correlation is 1), F minus B on 2 of 2 for each gap, and B minus P on 1 of 2 for each gap (opposite
on CIFAR-100, -0.1049 for H-score and -0.0699 for LogME). 3 of the heterogeneous cases on these two
targets have a new rate, and EuroSAT moves most. Its F, already in 14.29, has rho_ref 0.4386 (was
0.7123) and gaps of +0.7128 for H-score (was +0.4110) and +0.7656 for LogME (was +0.3516). Its LP-FT
gaps are +0.5175 (was +0.4126) and +0.5315 (was +0.2937), with the same rho_ref, 0.6084. LP-FT now
lies between P and F for the shift on both targets, which 14.18 did not find on EuroSAT: F minus
LP-FT is -0.1698 there (was +0.1039), negative in all 3 seeds but close to zero in one (-0.0175).
For the H-score gap on EuroSAT the same difference is +0.1953 with one seed below zero (-0.0596).
For the gaps LP-FT lies between P and F on EuroSAT only; on CIFAR-100 its gaps (+0.0629 and +0.0420)
are larger than those of F (+0.0210 and -0.0350). On CIFAR-100 the changes from 14.18 are small (F
had +0.0350 and -0.0140). On EuroSAT the fine-tuned accuracies are close together, and the two
models with a new rate gain little (98.40 to 98.59 and 98.52 to 98.71), so very small differences
reorder the ranking. The second of them, convnext_base.fb_in22k_ft_in1k, is now the best model of F
there, so the best model of LP-FT is no longer that of F._

### 14.35 Vision with five seeds (additional experiment 6)

Task: Prof. Hazra (additional Paper B experiments of 2026-12-27, Experiment 6, optional): two more
seeds for vision at the best learning rate of each case, 23 models x 7 targets x 2 seeds = 322 runs,
because three seeds give only a rough estimate of the noise. Her decision on the vision claim uses
three seeds (14.29); afterwards the paper reports the five-seed results, even if they change the
picture. Design: docs/paperB_vision_five_seeds_design.md (commit 121e321, 2026-12-29), committed
before the training code (ec4c356), the analysis and the job runner (e765f0c) and any run. Evidence
class: pre-specified follow-up after the three-seed results of 14.29 to 14.31 had been read. Three
of the five seeds are the ones already read, so this is not an independent test. The design asks
this section to say whether the two results differ, but not what counts as a difference. Amendment 1
(docs/paperB_vision_five_seeds_amendment1.md, commit 79d8e95) fixes that: 14 main statements, each
with a fixed set of values. It was committed after the runs had started, when 7 of the 322 had
finished (its text gives an earlier check with 0), and before the report that first reads the
accuracies; none had been looked at.

Runs: seeds 3 and 4 with the recipe, data, splits, training code and rates of 14.29, one job per
target and model: 161 jobs, all on 2026-12-30 and 2026-12-31. One job, resnet152 on DTD (13151286),
was killed by signal 9 after 36 seconds on node d1019, before any training output; its log gives no
cause. It was sent again once, as the design allows, and finished (13151381). The other 160 finished
on their first try. All 322 runs are complete, each with 10 epochs and no non-finite loss; 318 ran
on a V100 and 4 (resnet50 and mnasnet1_0 on BloodMNIST) on an A100. No accuracy was looked at before
all 322 runs were complete. Cluster jobs: 13142743 (the test of 5b on simulated data with 5 seeds,
first), 13142879 (case table), 13142903 to 13151381 (training) and 13151598 (report). The report
first reproduces the recorded three-seed gold, tables and report lines and stops if one differs;
none did.

Files (md5): docs/paperB_vision_five_seeds_design.md 788dc89bc8a583d87f07cc62ee02dca4,
docs/paperB_vision_five_seeds_amendment1.md 6ee466210f1ecdd249f4e4dfc3f609a4,
docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af,
docs/paperB_vision_extension_design.md bec1021f6dab82bc4758ef137861b6a3,
analysis/paperB_vision_five_seeds.py 0e94efb52de07ed6f80ff6ff2d7c5bf8, analysis/paperB_seed_noise.py
a9f254f845608d488ff4c9b55748032f, analysis/paperB_vision_checks.py 8a3274b7cbc7dddfcea913d1f1af1fbd,
analysis/paperB_vision_extension.py e6b141ebfc2bf217226416789b08c83d, scripts/c6x_seeds.py
347dce2b489ab454d5dc252ef586f534, scripts/c6x_finetune.py 7e7957c7f1d72d13a67fb0884c47fa5e,
scripts/c6_finetune.py fb6e5c78eaef09be8754e08b8274d887, slurm/generators/gen_c6x_seeds.sh
a7918ec72d450d4d57bb3b6e6e94a40c, tools/run_c6x_seeds.sh 3303ef61e9f91c4ebd20e5bb851bbf6c,
tests/test_paperB_vision_five_seeds.py 3cf89b38e89c6095be73fa73d15e1ce2, tests/test_c6x_seeds.py
fcca51acd9be12f0448f1c7530cec884, tests/test_run_c6x_seeds.py 2a9226d034b50285d77c8a120c97c231,
6_vision_five_seeds.md 96afdc9f3f8562877c7e93886e0aa1c2, simulation_5_seeds.md
de45a90902f2728e533b79784b73a168, 6_vision_five_seeds_gold.tsv 5c3deec2eef0897abb8af9b0529a954c,
6_vision_five_seeds_reliability.tsv 3fc0abf5320368db84bab6d66c790169, 6_vision_five_seeds_tests.tsv
387623a947862f5d7c17015b8b2d317d, 6_vision_five_seeds_corrected.tsv
0b46f60ebbcf62fcda6a0675dd7d3cba, 6_vision_five_seeds_left_out.tsv d45bbee56b9775c6510d3a4d2cdba41e,
6_vision_five_seeds_fixed.tsv d7bef0c22cf221a7e6195956573775ba, 6_vision_five_seeds_fixed_means.tsv
391e11e5539e1113937b81ecd9a9a521, simulation_5_seeds.tsv 9b31dab1762c9a114f9364ff352ed565. The data
files are listed in the report.

Recorded lines this concerns, quoted (section in brackets):

- (14.29) "- (a) gap positive on at least 2 of the 3 new targets: not met. Finished 3 of 3, positive on 1: dermamnist_c -0.0885 (3 of 3 seeds), aircraft +0.0070 (2 of 3 seeds), dtd -0.0350 (0 of 3 seeds)."
- (14.29) "- (b) interval of the mean gap without BloodMNIST above zero: not met. 6 targets, +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537."
- (14.29) "| standard | hscore | 6 | -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | inconclusive |"
- (14.29) "| standard | logme | 6 | -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | below zero |"
- (14.29) "| hetero | hscore | 7 | +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | inconclusive |"
- (14.29) "| hetero | logme | 7 | +0.2666 [+0.0067, +0.5644]; +0.1513 to +0.3250 | above zero |"
- (14.30) "| standard zoo | all targets | hscore | 6 | -0.1145 | +0.1018 | +0.2027 | 1.0000 |"
- (14.30) "| standard zoo | all targets | logme | 6 | -0.1303 | +0.0357 | +0.1421 | 0.9970 |"
- (14.30) "| heterogeneous zoo | all targets | hscore | 7 | +0.2451 | +0.2108 | +0.3117 | 0.2769 |"
- (14.30) "| heterogeneous zoo | all targets | logme | 7 | +0.2666 | +0.2128 | +0.3127 | 0.1889 |"

Main statements with three and with five seeds: 1 of the 14 differs (the number is the one the
statement rests on; part (b) of her rule and the heterogeneous H-score gap without BloodMNIST are
the same number):

| statement | 3 seeds | 5 seeds | differs |
|---|---|---|---|
| her rule for vision, part (a), decided on 3 seeds | not met: Finished 3 of 3, positive on 1: dermamnist_c -0.0885 (3 of 3 seeds), aircraft +0.0070 (2 of 3 seeds), dtd -0.0350 (0 of 3 seeds). | not met: Finished 3 of 3, positive on 1: dermamnist_c -0.1259 (4 of 5 seeds), aircraft +0.0070 (4 of 5 seeds), dtd -0.0350 (0 of 5 seeds). | no |
| her rule for vision, part (b), decided on 3 seeds | not met: 6 targets, +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537. | not met: 6 targets, +0.0923 [-0.0548, +0.3190]; -0.0154 to +0.1360. | no |
| mean gap, standard zoo, hscore, targets: 6 | inconclusive: -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | inconclusive: -0.1423 [-0.2702, +0.0014]; -0.2053 to -0.1016 | no |
| mean gap, standard zoo, hscore, targets: 5, without BloodMNIST | below zero: -0.1993 [-0.3010, -0.0928]; -0.2513 to -0.1627 | below zero: -0.2053 [-0.2922, -0.1064]; -0.2543 to -0.1702 | no |
| mean gap, standard zoo, logme, targets: 6 | below zero: -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | below zero: -0.1552 [-0.2667, -0.0394]; -0.1972 to -0.1171 | no |
| mean gap, standard zoo, logme, targets: 5, without BloodMNIST | below zero: -0.1546 [-0.2891, -0.0090]; -0.2217 to -0.1046 | below zero: -0.1862 [-0.2909, -0.0560]; -0.2464 to -0.1464 | no |
| mean gap, hetero zoo, hscore, targets: 7 | inconclusive: +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | inconclusive: +0.2010 [-0.0280, +0.4775]; +0.0923 to +0.2555 | no |
| mean gap, hetero zoo, hscore, targets: 6, without BloodMNIST | inconclusive: +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537 | inconclusive: +0.0923 [-0.0548, +0.3190]; -0.0154 to +0.1360 | no |
| mean gap, hetero zoo, logme, targets: 7 | above zero: +0.2666 [+0.0067, +0.5644]; +0.1513 to +0.3250 | inconclusive: +0.2281 [-0.0030, +0.4909]; +0.1298 to +0.2801 | yes |
| mean gap, hetero zoo, logme, targets: 6, without BloodMNIST | inconclusive: +0.1513 [-0.0229, +0.4089]; +0.0285 to +0.1984 | inconclusive: +0.1298 [-0.0303, +0.3614]; +0.0182 to +0.1725 | no |
| 5b, standard zoo, all targets, hscore | 0.05 or more: gap -0.1145, mean fake gap +0.1018, p 1.0000 | 0.05 or more: gap -0.1423, mean fake gap +0.0483, p 1.0000 | no |
| 5b, standard zoo, all targets, logme | 0.05 or more: gap -0.1303, mean fake gap +0.0357, p 0.9970 | 0.05 or more: gap -0.1552, mean fake gap +0.0267, p 1.0000 | no |
| 5b, heterogeneous zoo, all targets, hscore | 0.05 or more: gap +0.2451, mean fake gap +0.2108, p 0.2769 | 0.05 or more: gap +0.2010, mean fake gap +0.1719, p 0.2914 | no |
| 5b, heterogeneous zoo, all targets, logme | 0.05 or more: gap +0.2666, mean fake gap +0.2128, p 0.1889 | 0.05 or more: gap +0.2281, mean fake gap +0.1710, p 0.1519 | no |

Reports, headings lowered two levels, with 'Five seeds:' put before the main headings of the first,
whose title is replaced by this heading; otherwise verbatim:

Design docs/paperB_vision_five_seeds_design.md 788dc89bc8a583d87f07cc62ee02dca4. Script md5 0e94efb52de07ed6f80ff6ff2d7c5bf8. Evidence class: pre-specified follow-up after the three-seed results were read; three of the five seeds are the ones already read, so this is not an independent test.

Inputs: vision_extension_gold.tsv 07ecaa327e1340033894ead822caf5d1, vision_extension.md 02c445712670fddbcfb95885a8b2f910, vision.md d5a79f9dfb9605c328bc92772135b541, 4ab_vision.md 93029b5a3205947467b056258f63ae13, kt_nlp_tests.tsv 4222f0a63b06efe2783ce3178eced817, vision_reliability.tsv 42f3cb1b1b09e8c48a46fbcfbf5d195b, vision_tests.tsv 1430ad456a85c5ea3bbb2ead8ee85314, vision_corrected.tsv e3aa703dc2cb5df8d6bd0965449d0317, 4ab_vision_left_out.tsv d31d0ef0792f0f35639f9fcc8f5314e3, 4ab_vision_fixed.tsv 4720bb4800a119e8a348e0c20f91a3e1, 4ab_vision_fixed_means.tsv 644a2a4c8919daa260966d3bf78572dd, c6x_frozen_hetero_aircraft.tsv d7315f264e81c6f7e680f75aca60577b, c6x_frozen_hetero_dermamnist_c.tsv bf99f818f19a7991a06b0b1281759a06, c6x_frozen_hetero_dtd.tsv 6b6abf8052a97bf0c7c2f154b492decb, c6x_frozen_standard_aircraft.tsv 82745e9717ff262023835fed5214a720, c6x_frozen_standard_dermamnist_c.tsv 48de9c8af21d171a433294fa482ef7a7, c6x_frozen_standard_dtd.tsv 9aa280757bcf29dec8edeb325b31cfa1, c6_setup_splits.tsv e5f3a03e7623c69f58e21bcab84ea87a, c6x_splits.tsv 2ac593dacfbf82b1e2f1c61d06d05a79, imagenet_top1.tsv 9e8c13fd40f9de8b06ee62b9cf0fa309, simulation_5_seeds.md de45a90902f2728e533b79784b73a168. New runs: 322, seeds 3 and 4; every accuracy recomputed from the saved predictions.

Reproduced first, with three seeds: the gold table byte for byte, the 6 tables of experiments 4a, 4b and 5a to 5c within 1e-09, and 167 lines of the three reports.

Simulated check of 5b with 5 seeds: pass.

Rows marked 3 use the gold over seeds 42, 1, 2, as recorded; rows marked 5 use the gold over seeds 42, 1, 2, 3, 4 at the same rates. In parentheses: the range over the single-seed golds.

#### Five seeds: Outcome 1. New seeds against the recorded ones (test points)

Per case: mean test accuracy over seeds 3 and 4 minus the recorded mean over seeds 42, 1, 2. No rule.

| target | cases | mean | median |
|---|---|---|---|
| cifar100 | 23 | +1.91 | -0.06 |
| pets | 23 | +0.07 | +0.01 |
| eurosat | 23 | +0.06 | +0.02 |
| bloodmnist | 23 | -0.04 | -0.03 |
| dermamnist_c | 23 | +0.26 | +0.07 |
| aircraft | 23 | +0.40 | -0.12 |
| dtd | 23 | -0.11 | -0.06 |

#### Five seeds: Outcome 2. The gold with three and with five seeds

| zoo | target | tau-b of the two golds | best model, 3 seeds | 5 seeds | below the frozen reference, 3 seeds | 5 seeds |
|---|---|---|---|---|---|---|
| standard | cifar100 | +1.0000 | resnet152 | resnet152 | 0 of 11 | 0 of 11 |
| standard | pets | +0.9273 | inception_v3 | resnet152 | 5 of 11 | 6 of 11 |
| standard | eurosat | +0.9175 | resnet152 | resnet152 | 0 of 11 | 0 of 11 |
| standard | bloodmnist | +0.7091 | resnet101 | resnet101 | 0 of 11 | 0 of 11 |
| standard | dermamnist_c | +0.9074 | densenet201 | densenet201 | 0 of 11 | 0 of 11 |
| standard | aircraft | +0.9273 | densenet201 | densenet201 | 0 of 11 | 0 of 11 |
| standard | dtd | +0.9175 | densenet201 | densenet201 | 3 of 11 | 3 of 11 |
| hetero | cifar100 | +0.9697 | vit_base_patch16_224.augreg_in21k_ft_in1k | vit_base_patch16_224.augreg_in21k_ft_in1k | 1 of 12 | 0 of 12 |
| hetero | pets | +0.9091 | convnext_base.fb_in1k | vit_base_patch14_dinov2.lvd142m | 4 of 12 | 4 of 12 |
| hetero | eurosat | +0.8414 | convnext_base.fb_in22k_ft_in1k | convnext_base.fb_in22k_ft_in1k | 0 of 12 | 0 of 12 |
| hetero | bloodmnist | +0.8092 | convnext_base.fb_in22k_ft_in1k | convnext_base.fb_in22k_ft_in1k | 0 of 12 | 0 of 12 |
| hetero | dermamnist_c | +0.7481 | vit_base_patch16_clip_224.openai | vit_base_patch16_clip_224.openai | 1 of 12 | 1 of 12 |
| hetero | aircraft | +1.0000 | convnext_base.clip_laiona | convnext_base.clip_laiona | 0 of 12 | 0 of 12 |
| hetero | dtd | +1.0000 | vit_base_patch14_dinov2.lvd142m | vit_base_patch14_dinov2.lvd142m | 5 of 12 | 5 of 12 |

Seed spread against model spread (test points):

| gold seeds | zoo | target | lowest | highest | range | SD across models | mean seed SD | ratio |
|---|---|---|---|---|---|---|---|---|
| 3 | standard | cifar100 | 72.32 | 79.07 | 6.75 | 2.19 | 0.30 | 0.14 |
| 5 | standard | cifar100 | 72.29 | 79.07 | 6.78 | 2.22 | 0.27 | 0.12 |
| 3 | standard | pets | 89.25 | 92.77 | 3.52 | 1.22 | 0.27 | 0.22 |
| 5 | standard | pets | 89.41 | 92.71 | 3.30 | 1.18 | 0.24 | 0.21 |
| 3 | standard | eurosat | 98.09 | 98.57 | 0.48 | 0.18 | 0.10 | 0.54 |
| 5 | standard | eurosat | 98.08 | 98.57 | 0.49 | 0.18 | 0.09 | 0.50 |
| 3 | standard | bloodmnist | 99.01 | 99.16 | 0.16 | 0.05 | 0.09 | 1.76 |
| 5 | standard | bloodmnist | 98.97 | 99.16 | 0.19 | 0.06 | 0.11 | 1.89 |
| 3 | standard | dermamnist_c | 92.01 | 93.29 | 1.28 | 0.39 | 0.35 | 0.91 |
| 5 | standard | dermamnist_c | 91.98 | 93.17 | 1.19 | 0.38 | 0.33 | 0.86 |
| 3 | standard | aircraft | 70.68 | 76.73 | 6.05 | 2.02 | 0.52 | 0.26 |
| 5 | standard | aircraft | 70.34 | 76.55 | 6.21 | 2.08 | 0.61 | 0.29 |
| 3 | standard | dtd | 67.48 | 71.47 | 3.99 | 1.46 | 0.56 | 0.38 |
| 5 | standard | dtd | 67.51 | 71.68 | 4.17 | 1.44 | 0.52 | 0.36 |
| 3 | hetero | cifar100 | 31.65 | 91.08 | 59.43 | 15.52 | 3.48 | 0.22 |
| 5 | hetero | cifar100 | 49.82 | 91.05 | 41.22 | 10.70 | 3.35 | 0.31 |
| 3 | hetero | pets | 90.02 | 94.86 | 4.83 | 1.42 | 0.26 | 0.18 |
| 5 | hetero | pets | 90.12 | 94.74 | 4.62 | 1.36 | 0.28 | 0.21 |
| 3 | hetero | eurosat | 95.93 | 98.71 | 2.78 | 0.74 | 0.29 | 0.40 |
| 5 | hetero | eurosat | 96.46 | 98.72 | 2.26 | 0.59 | 0.25 | 0.42 |
| 3 | hetero | bloodmnist | 98.95 | 99.21 | 0.26 | 0.09 | 0.10 | 1.22 |
| 5 | hetero | bloodmnist | 98.92 | 99.22 | 0.30 | 0.08 | 0.11 | 1.37 |
| 3 | hetero | dermamnist_c | 82.02 | 93.83 | 11.82 | 3.14 | 0.63 | 0.20 |
| 5 | hetero | dermamnist_c | 84.17 | 94.00 | 9.83 | 2.55 | 0.84 | 0.33 |
| 3 | hetero | aircraft | 26.29 | 83.80 | 57.51 | 15.10 | 2.31 | 0.15 |
| 5 | hetero | aircraft | 31.20 | 83.89 | 52.69 | 13.86 | 1.91 | 0.14 |
| 3 | hetero | dtd | 62.06 | 81.12 | 19.06 | 5.38 | 0.56 | 0.11 |
| 5 | hetero | dtd | 62.17 | 81.06 | 18.89 | 5.37 | 0.71 | 0.13 |

#### Five seeds: Outcome 3. Correlations and picks per target

Models tied at rank 1 of a score share its top-1 and regret.

| gold seeds | zoo | target | rho_ref | estimator | rho_frozen | rho_tuned | gap | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | standard | cifar100 | +0.7455 (+0.7091 to +0.7727) | hscore | +0.4273 | +0.7727 (+0.7364 to +0.8000) | -0.3455 (-0.3727 to -0.3091) | resnet152 | yes (yes to yes) | 0.00 (0.00 to 0.00) |
| 5 | standard | cifar100 | +0.7455 (+0.7091 to +0.7727) | hscore | +0.4273 | +0.7727 (+0.7364 to +0.8000) | -0.3455 (-0.3727 to -0.3091) | resnet152 | yes (yes to yes) | 0.00 (0.00 to 0.00) |
| 3 | standard | cifar100 | +0.7455 (+0.7091 to +0.7727) | logme | +0.5091 | +0.7545 (+0.7182 to +0.8000) | -0.2455 (-0.2909 to -0.2091) | resnet101 | no (no to no) | 0.72 (0.49 to 1.10) |
| 5 | standard | cifar100 | +0.7455 (+0.7091 to +0.7727) | logme | +0.5091 | +0.7545 (+0.7182 to +0.8000) | -0.2455 (-0.2909 to -0.2091) | resnet101 | no (no to no) | 0.78 (0.49 to 1.24) |
| 3 | standard | pets | +0.9182 (+0.7909 to +0.9182) | hscore | +0.7727 | +0.7636 (+0.6545 to +0.7182) | +0.0091 (+0.0545 to +0.1182) | inception_v3 | yes (no to yes) | 0.00 (0.00 to 0.44) |
| 5 | standard | pets | +0.9182 (+0.7909 to +0.9182) | hscore | +0.7727 | +0.7818 (+0.6545 to +0.7927) | -0.0091 (-0.0200 to +0.1182) | inception_v3 | no (no to yes) | 0.02 (0.00 to 0.44) |
| 3 | standard | pets | +0.9182 (+0.7909 to +0.9182) | logme | +0.6727 | +0.8182 (+0.7182 to +0.7818) | -0.1455 (-0.1091 to -0.0455) | inception_v3 | yes (no to yes) | 0.00 (0.00 to 0.44) |
| 5 | standard | pets | +0.9182 (+0.7909 to +0.9182) | logme | +0.6727 | +0.8455 (+0.7182 to +0.8656) | -0.1727 (-0.1929 to -0.0455) | inception_v3 | no (no to yes) | 0.02 (0.00 to 0.44) |
| 3 | standard | eurosat | +0.4795 (+0.4406 to +0.6333) | hscore | +0.5604 | +0.7517 (+0.6347 to +0.8000) | -0.1913 (-0.2396 to -0.0743) | resnet101 | no (no to yes) | 0.04 (0.00 to 0.20) |
| 5 | standard | eurosat | +0.5695 (+0.4256 to +0.6911) | hscore | +0.5604 | +0.8182 (+0.5708 to +0.8000) | -0.2578 (-0.2396 to -0.0104) | resnet101 | no (no to yes) | 0.00 (0.00 to 0.20) |
| 3 | standard | eurosat | +0.4795 (+0.4406 to +0.6333) | logme | +0.2688 | +0.4100 (+0.2825 to +0.5455) | -0.1412 (-0.2767 to -0.0137) | resnet101 | no (no to yes) | 0.04 (0.00 to 0.20) |
| 5 | standard | eurosat | +0.5695 (+0.4256 to +0.6911) | logme | +0.2688 | +0.4909 (+0.2557 to +0.5455) | -0.2221 (-0.2767 to +0.0131) | resnet101 | no (no to yes) | 0.00 (0.00 to 0.20) |
| 3 | standard | bloodmnist | +0.2909 (+0.0320 to +0.1007) | hscore | +0.5182 | +0.2091 (-0.2151 to +0.4668) | +0.3091 (+0.0514 to +0.7333) | resnet101 | yes (no to yes) | 0.00 (0.00 to 0.12) |
| 5 | standard | bloodmnist | +0.2909 (+0.0320 to +0.2857) | hscore | +0.5182 | +0.3455 (-0.2151 to +0.5557) | +0.1727 (-0.0375 to +0.7333) | resnet101 | yes (no to yes) | 0.00 (0.00 to 0.12) |
| 3 | standard | bloodmnist | +0.2909 (+0.0320 to +0.1007) | logme | +0.0818 | +0.0909 (-0.1968 to +0.1602) | -0.0091 (-0.0784 to +0.2786) | resnet101 | yes (no to yes) | 0.00 (0.00 to 0.12) |
| 5 | standard | bloodmnist | +0.2909 (+0.0320 to +0.2857) | logme | +0.0818 | +0.0818 (-0.1968 to +0.3056) | +0.0000 (-0.2238 to +0.2786) | resnet101 | yes (no to yes) | 0.00 (0.00 to 0.12) |
| 3 | standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | hscore | +0.4374 | +0.6059 (+0.1926 to +0.6606) | -0.1686 (-0.2232 to +0.2448) | resnet101 | no (no to yes) | 0.27 (0.00 to 0.81) |
| 5 | standard | dermamnist_c | +0.3881 (+0.0160 to +0.4384) | hscore | +0.4374 | +0.5968 (+0.1926 to +0.6606) | -0.1595 (-0.2232 to +0.2448) | resnet101 | no (no to yes) | 0.05 (0.00 to 0.81) |
| 3 | standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | logme | +0.6469 | +0.5330 (+0.2349 to +0.6287) | +0.1139 (+0.0182 to +0.4121) | resnet101 | no (no to yes) | 0.27 (0.00 to 0.81) |
| 5 | standard | dermamnist_c | +0.3881 (+0.0160 to +0.4384) | logme | +0.6469 | +0.5923 (+0.2349 to +0.6287) | +0.0547 (+0.0182 to +0.4121) | resnet101 | no (no to yes) | 0.05 (0.00 to 0.81) |
| 3 | standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | sfda | +0.6241 | +0.6424 (+0.2114 to +0.7836) | -0.0182 (-0.1595 to +0.4128) | resnet152 | no (no to no) | 0.76 (0.65 to 1.14) |
| 5 | standard | dermamnist_c | +0.3881 (+0.0160 to +0.4384) | sfda | +0.6241 | +0.6697 (+0.2114 to +0.7836) | -0.0456 (-0.1595 to +0.4128) | resnet152 | no (no to no) | 0.54 (0.49 to 1.14) |
| 3 | standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | transrate | +0.0228 | +0.3736 (+0.0188 to +0.6210) | -0.3508 (-0.5982 to +0.0040) | inception_v3 | no (no to no) | 0.65 (0.33 to 1.22) |
| 5 | standard | dermamnist_c | +0.3881 (+0.0160 to +0.4384) | transrate | +0.0228 | +0.2870 (+0.0188 to +0.6210) | -0.2642 (-0.5982 to +0.0040) | inception_v3 | no (no to no) | 0.55 (0.33 to 1.22) |
| 3 | standard | dermamnist_c | +0.2146 (+0.0160 to +0.4384) | gbc | +0.3554 | +0.2597 (+0.0594 to +0.3872) | +0.0957 (-0.0319 to +0.2960) | mobilenet_v2 | no (no to no) | 0.87 (0.90 to 1.14) |
| 5 | standard | dermamnist_c | +0.3881 (+0.0160 to +0.4384) | gbc | +0.3554 | +0.3189 (-0.0137 to +0.3872) | +0.0364 (-0.0319 to +0.3690) | mobilenet_v2 | no (no to no) | 0.81 (0.90 to 1.30) |
| 3 | standard | aircraft | +0.4909 (+0.4182 to +0.7091) | hscore | +0.1000 | +0.4000 (+0.3091 to +0.4364) | -0.3000 (-0.3364 to -0.2091) | resnet50 | no (no to no) | 3.08 (2.79 to 3.78) |
| 5 | standard | aircraft | +0.5364 (+0.4000 to +0.7091) | hscore | +0.1000 | +0.3545 (+0.3091 to +0.5182) | -0.2545 (-0.4182 to -0.2091) | resnet50 | no (no to no) | 2.91 (2.79 to 3.90) |
| 3 | standard | aircraft | +0.4909 (+0.4182 to +0.7091) | logme | +0.0636 | +0.4182 (+0.3455 to +0.4455) | -0.3545 (-0.3818 to -0.2818) | inception_v3 | no (no to yes) | 0.39 (0.00 to 1.02) |
| 5 | standard | aircraft | +0.5364 (+0.4000 to +0.7091) | logme | +0.0636 | +0.4091 (+0.3455 to +0.6727) | -0.3455 (-0.6091 to -0.2818) | inception_v3 | no (no to yes) | 0.04 (0.00 to 1.41) |
| 3 | standard | aircraft | +0.4909 (+0.4182 to +0.7091) | sfda | +0.0545 | +0.5818 (+0.4909 to +0.6000) | -0.5273 (-0.5455 to -0.4364) | inception_v3 | no (no to yes) | 0.39 (0.00 to 1.02) |
| 5 | standard | aircraft | +0.5364 (+0.4000 to +0.7091) | sfda | +0.0545 | +0.5909 (+0.4909 to +0.7091) | -0.5364 (-0.6545 to -0.4364) | inception_v3 | no (no to yes) | 0.04 (0.00 to 1.41) |
| 3 | standard | aircraft | +0.4909 (+0.4182 to +0.7091) | transrate | +0.0273 | +0.1091 (+0.0364 to +0.1818) | -0.0818 (-0.1545 to -0.0091) | resnet101 | no (no to no) | 2.33 (2.25 to 2.64) |
| 5 | standard | aircraft | +0.5364 (+0.4000 to +0.7091) | transrate | +0.0273 | +0.0727 (+0.0364 to +0.2818) | -0.0455 (-0.2545 to -0.0091) | resnet101 | no (no to no) | 2.11 (2.25 to 3.06) |
| 3 | standard | aircraft | +0.4909 (+0.4182 to +0.7091) | gbc | -0.0364 | -0.0182 (-0.2000 to +0.0818) | -0.0182 (-0.1182 to +0.1636) | inception_v3 | no (no to yes) | 0.39 (0.00 to 1.02) |
| 5 | standard | aircraft | +0.5364 (+0.4000 to +0.7091) | gbc | -0.0364 | -0.0091 (-0.2000 to +0.0818) | -0.0273 (-0.1182 to +0.1636) | inception_v3 | no (no to yes) | 0.04 (0.00 to 1.41) |
| 3 | standard | dtd | +0.6970 (+0.4419 to +0.7545) | hscore | not defined | | | | | |
| 5 | standard | dtd | +0.7273 (+0.4419 to +0.8200) | hscore | not defined | | | | | |
| 3 | standard | dtd | +0.6970 (+0.4419 to +0.7545) | logme | not defined | | | | | |
| 5 | standard | dtd | +0.7273 (+0.4419 to +0.8200) | logme | not defined | | | | | |
| 3 | standard | dtd | +0.6970 (+0.4419 to +0.7545) | sfda | +0.2765 | +0.7358 (+0.5686 to +0.7628) | -0.4593 (-0.4863 to -0.2921) | densenet201 = inception_v3 = resnet101 = resnet152 = resnet50 | 0.20 (0.20 to 0.20) | 0.76 (0.72 to 1.22) |
| 5 | standard | dtd | +0.7273 (+0.4419 to +0.8200) | sfda | +0.2765 | +0.7628 (+0.5686 to +0.7914) | -0.4863 (-0.5149 to -0.2921) | densenet201 = inception_v3 = resnet101 = resnet152 = resnet50 | 0.20 (0.20 to 0.20) | 0.94 (0.72 to 1.27) |
| 3 | standard | dtd | +0.6970 (+0.4419 to +0.7545) | transrate | -0.1636 | +0.2961 (+0.1185 to +0.4055) | -0.4598 (-0.5691 to -0.2821) | inception_v3 | no (no to no) | 1.19 (0.80 to 1.76) |
| 5 | standard | dtd | +0.7273 (+0.4419 to +0.8200) | transrate | -0.1636 | +0.3182 (+0.1185 to +0.4055) | -0.4818 (-0.5691 to -0.2821) | inception_v3 | no (no to no) | 1.56 (0.80 to 2.45) |
| 3 | standard | dtd | +0.6970 (+0.4419 to +0.7545) | gbc | +0.4727 | +0.7016 (+0.5740 to +0.6091) | -0.2289 (-0.1364 to -0.1013) | resnet152 | no (no to yes) | 0.69 (0.00 to 1.81) |
| 5 | standard | dtd | +0.7273 (+0.4419 to +0.8200) | gbc | +0.4727 | +0.7364 (+0.4920 to +0.7273) | -0.2636 (-0.2545 to -0.0193) | resnet152 | no (no to yes) | 0.93 (0.00 to 1.97) |
| 3 | hetero | cifar100 | +0.8881 (+0.8531 to +0.9021) | hscore | +0.8601 | +0.8392 (+0.8112 to +0.8322) | +0.0210 (+0.0280 to +0.0490) | convnext_base.fb_in22k_ft_in1k | no (no to yes) | 0.04 (0.00 to 0.38) |
| 5 | hetero | cifar100 | +0.9021 (+0.8531 to +0.9021) | hscore | +0.8601 | +0.8322 (+0.7902 to +0.8322) | +0.0280 (+0.0280 to +0.0699) | convnext_base.fb_in22k_ft_in1k | no (no to yes) | 0.20 (0.00 to 0.73) |
| 3 | hetero | cifar100 | +0.8881 (+0.8531 to +0.9021) | logme | +0.8951 | +0.9301 (+0.9021 to +0.9231) | -0.0350 (-0.0280 to -0.0070) | convnext_base.fb_in22k_ft_in1k | no (no to yes) | 0.04 (0.00 to 0.38) |
| 5 | hetero | cifar100 | +0.9021 (+0.8531 to +0.9021) | logme | +0.8951 | +0.9231 (+0.8881 to +0.9231) | -0.0280 (-0.0280 to +0.0070) | convnext_base.fb_in22k_ft_in1k | no (no to yes) | 0.20 (0.00 to 0.73) |
| 3 | hetero | pets | +0.7692 (+0.6970 to +0.7762) | hscore | +0.9161 | +0.8531 (+0.7426 to +0.8811) | +0.0629 (+0.0350 to +0.1735) | convnext_base.fb_in1k | yes (no to yes) | 0.00 (0.00 to 0.33) |
| 5 | hetero | pets | +0.7902 (+0.6970 to +0.8182) | hscore | +0.9161 | +0.8671 (+0.7426 to +0.8881) | +0.0490 (+0.0280 to +0.1735) | convnext_base.fb_in1k | no (no to yes) | 0.02 (0.00 to 0.52) |
| 3 | hetero | pets | +0.7692 (+0.6970 to +0.7762) | logme | +0.9301 | +0.8601 (+0.7285 to +0.8741) | +0.0699 (+0.0559 to +0.2015) | convnext_base.fb_in1k | yes (no to yes) | 0.00 (0.00 to 0.33) |
| 5 | hetero | pets | +0.7902 (+0.6970 to +0.8182) | logme | +0.9301 | +0.8601 (+0.7285 to +0.8741) | +0.0699 (+0.0559 to +0.2015) | convnext_base.fb_in1k | no (no to yes) | 0.02 (0.00 to 0.52) |
| 3 | hetero | eurosat | +0.4386 (+0.3363 to +0.6561) | hscore | +0.8531 | +0.1404 (-0.0035 to +0.4000) | +0.7128 (+0.4531 to +0.8566) | convnext_base.clip_laion2b | no (no to yes) | 0.13 (0.00 to 0.31) |
| 5 | hetero | eurosat | +0.4656 (+0.3363 to +0.6561) | hscore | +0.8531 | +0.2222 (-0.0035 to +0.4000) | +0.6309 (+0.4531 to +0.8566) | convnext_base.clip_laion2b | no (no to yes) | 0.11 (0.00 to 0.31) |
| 3 | hetero | eurosat | +0.4386 (+0.3363 to +0.6561) | logme | +0.8042 | +0.0386 (-0.0806 to +0.3018) | +0.7656 (+0.5024 to +0.8848) | convnext_base.clip_laion2b | no (no to yes) | 0.13 (0.00 to 0.31) |
| 5 | hetero | eurosat | +0.4656 (+0.3363 to +0.6561) | logme | +0.8042 | +0.1164 (-0.0806 to +0.3018) | +0.6878 (+0.5024 to +0.8848) | convnext_base.clip_laion2b | no (no to yes) | 0.11 (0.00 to 0.31) |
| 3 | hetero | bloodmnist | +0.1156 (-0.2650 to +0.2382) | hscore | +0.9371 | -0.0981 (-0.3640 to +0.1086) | +1.0351 (+0.8285 to +1.3010) | vit_base_patch16_224.dino | no (no to no) | 0.19 (0.20 to 0.29) |
| 5 | hetero | bloodmnist | +0.2727 (-0.2650 to +0.2716) | hscore | +0.9371 | +0.0839 (-0.3640 to +0.3845) | +0.8531 (+0.5526 to +1.3010) | vit_base_patch16_224.dino | no (no to no) | 0.22 (0.20 to 0.35) |
| 3 | hetero | bloodmnist | +0.1156 (-0.2650 to +0.2382) | logme | +0.9371 | -0.0210 (-0.3110 to +0.1436) | +0.9581 (+0.7935 to +1.2480) | vit_base_patch16_224.dino | no (no to no) | 0.19 (0.20 to 0.29) |
| 5 | hetero | bloodmnist | +0.2727 (-0.2650 to +0.2716) | logme | +0.9371 | +0.1189 (-0.3110 to +0.2998) | +0.8182 (+0.6372 to +1.2480) | vit_base_patch16_224.dino | no (no to no) | 0.22 (0.20 to 0.35) |
| 3 | hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | hscore | +0.5315 | +0.6200 (+0.4534 to +0.5044) | -0.0885 (+0.0270 to +0.0780) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 0.57 (0.57 to 0.98) |
| 5 | hetero | dermamnist_c | +0.4126 (-0.1544 to +0.5009) | hscore | +0.5315 | +0.6573 (+0.3474 to +0.6351) | -0.1259 (-0.1036 to +0.1841) | convnext_base.fb_in22k_ft_in1k | no (no to yes) | 0.29 (0.00 to 0.98) |
| 3 | hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | logme | +0.6084 | +0.5779 (+0.3774 to +0.5202) | +0.0305 (+0.0882 to +0.2310) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 0.57 (0.57 to 0.98) |
| 5 | hetero | dermamnist_c | +0.4126 (-0.1544 to +0.5009) | logme | +0.6084 | +0.6364 (+0.3053 to +0.6491) | -0.0280 (-0.0407 to +0.3031) | convnext_base.fb_in22k_ft_in1k | no (no to yes) | 0.29 (0.00 to 0.98) |
| 3 | hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | sfda | +0.4825 | +0.5534 (+0.4233 to +0.5097) | -0.0709 (-0.0272 to +0.0592) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 0.57 (0.57 to 0.98) |
| 5 | hetero | dermamnist_c | +0.4126 (-0.1544 to +0.5009) | sfda | +0.4825 | +0.5664 (+0.1018 to +0.5298) | -0.0839 (-0.0473 to +0.3808) | convnext_base.fb_in22k_ft_in1k | no (no to yes) | 0.29 (0.00 to 0.98) |
| 3 | hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | transrate | +0.3427 | +0.2837 (+0.1404 to +0.2214) | +0.0589 (+0.1212 to +0.2023) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 0.57 (0.57 to 0.98) |
| 5 | hetero | dermamnist_c | +0.4126 (-0.1544 to +0.5009) | transrate | +0.3427 | +0.4196 (+0.1404 to +0.5018) | -0.0769 (-0.1591 to +0.2023) | convnext_base.fb_in22k_ft_in1k | no (no to yes) | 0.29 (0.00 to 0.98) |
| 3 | hetero | dermamnist_c | +0.5429 (+0.3515 to +0.5009) | gbc | +0.5594 | +0.4168 (+0.2742 to +0.3034) | +0.1426 (+0.2561 to +0.2853) | vit_base_patch16_224.dino | no (no to no) | 0.54 (0.57 to 1.06) |
| 5 | hetero | dermamnist_c | +0.4126 (-0.1544 to +0.5009) | gbc | +0.5594 | +0.4545 (+0.2386 to +0.4947) | +0.1049 (+0.0647 to +0.3208) | vit_base_patch16_224.dino | no (no to no) | 0.95 (0.57 to 1.79) |
| 3 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | hscore | +0.8951 | +0.8881 (+0.8811 to +0.8967) | +0.0070 (-0.0016 to +0.0140) | convnext_base.clip_laiona | yes (no to yes) | 0.00 (0.00 to 0.30) |
| 5 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | hscore | +0.8951 | +0.8881 (+0.8811 to +0.8967) | +0.0070 (-0.0016 to +0.0140) | convnext_base.clip_laiona | yes (no to yes) | 0.00 (0.00 to 0.30) |
| 3 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | logme | +0.9371 | +0.7762 (+0.7622 to +0.7762) | +0.1608 (+0.1608 to +0.1748) | vit_base_patch14_dinov2.lvd142m | no (no to no) | 4.16 (3.27 to 5.07) |
| 5 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | logme | +0.9371 | +0.7762 (+0.7622 to +0.7762) | +0.1608 (+0.1608 to +0.1748) | vit_base_patch14_dinov2.lvd142m | no (no to no) | 3.92 (3.27 to 5.07) |
| 3 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | sfda | +0.7483 | +0.3986 (+0.3916 to +0.4203) | +0.3497 (+0.3279 to +0.3566) | convnext_base.clip_laiona | yes (no to yes) | 0.00 (0.00 to 0.30) |
| 5 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | sfda | +0.7483 | +0.3986 (+0.3916 to +0.4203) | +0.3497 (+0.3279 to +0.3566) | convnext_base.clip_laiona | yes (no to yes) | 0.00 (0.00 to 0.30) |
| 3 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | transrate | +0.4266 | +0.0559 (+0.0350 to +0.0629) | +0.3706 (+0.3636 to +0.3915) | vit_base_patch16_224.augreg_in21k_ft_in1k | no (no to no) | 13.32 (12.36 to 14.40) |
| 5 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | transrate | +0.4266 | +0.0559 (+0.0350 to +0.0629) | +0.3706 (+0.3636 to +0.3915) | vit_base_patch16_224.augreg_in21k_ft_in1k | no (no to no) | 13.57 (12.36 to 14.52) |
| 3 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | gbc | +0.7692 | +0.6643 (+0.6643 to +0.6713) | +0.1049 (+0.0979 to +0.1049) | vit_base_patch16_clip_224.laion2b | no (no to no) | 7.61 (6.69 to 8.43) |
| 5 | hetero | aircraft | +0.7133 (+0.7063 to +0.7285) | gbc | +0.7692 | +0.6643 (+0.6643 to +0.6713) | +0.1049 (+0.0979 to +0.1049) | vit_base_patch16_clip_224.laion2b | no (no to no) | 7.75 (6.69 to 9.00) |
| 3 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | hscore | +0.7133 | +0.7483 (+0.7343 to +0.7706) | -0.0350 (-0.0573 to -0.0210) | convnext_base.clip_laion2b | no (no to no) | 0.37 (0.43 to 0.69) |
| 5 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | hscore | +0.7133 | +0.7483 (+0.7343 to +0.7832) | -0.0350 (-0.0699 to -0.0210) | convnext_base.clip_laion2b | no (no to no) | 0.26 (0.05 to 0.69) |
| 3 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | logme | +0.8671 | +0.9510 (+0.8951 to +0.9597) | -0.0839 (-0.0926 to -0.0280) | vit_base_patch14_dinov2.lvd142m | yes (no to yes) | 0.00 (0.00 to 0.64) |
| 5 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | logme | +0.8671 | +0.9510 (+0.8951 to +0.9597) | -0.0839 (-0.0926 to -0.0280) | vit_base_patch14_dinov2.lvd142m | yes (no to yes) | 0.00 (0.00 to 0.64) |
| 3 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | sfda | +0.6573 | +0.4336 (+0.4476 to +0.4615) | +0.2238 (+0.1958 to +0.2098) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 1.31 (1.06 to 2.23) |
| 5 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | sfda | +0.6573 | +0.4336 (+0.4476 to +0.5105) | +0.2238 (+0.1469 to +0.2098) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 1.47 (0.96 to 2.55) |
| 3 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | transrate | +0.3916 | +0.3706 (+0.3357 to +0.3503) | +0.0210 (+0.0413 to +0.0559) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 1.31 (1.06 to 2.23) |
| 5 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | transrate | +0.3916 | +0.3706 (+0.3357 to +0.4056) | +0.0210 (-0.0140 to +0.0559) | convnext_base.fb_in22k_ft_in1k | no (no to no) | 1.47 (0.96 to 2.55) |
| 3 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | gbc | +0.9371 | +0.9231 (+0.9021 to +0.9282) | +0.0140 (+0.0089 to +0.0350) | vit_base_patch14_dinov2.lvd142m | yes (no to yes) | 0.00 (0.00 to 0.64) |
| 5 | hetero | dtd | +0.8601 (+0.8601 to +0.9021) | gbc | +0.9371 | +0.9231 (+0.9021 to +0.9282) | +0.0140 (+0.0089 to +0.0350) | vit_base_patch14_dinov2.lvd142m | yes (no to yes) | 0.00 (0.00 to 0.64) |

Secondary, in no mean: the standard zoo on DTD scored on training plus validation images.

| gold seeds | zoo | target | rho_ref | estimator | rho_frozen | rho_tuned | gap | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | standard | dtd | +0.6970 (+0.4419 to +0.7545) | hscore | +0.2182 | +0.6970 (+0.5831 to +0.7107) | -0.4789 (-0.4925 to -0.3650) | resnet152 | no (no to yes) | 0.69 (0.00 to 1.81) |
| 5 | standard | dtd | +0.7273 (+0.4419 to +0.8200) | hscore | +0.2182 | +0.7364 (+0.4966 to +0.7727) | -0.5182 (-0.5545 to -0.2784) | resnet152 | no (no to yes) | 0.93 (0.00 to 1.97) |
| 3 | standard | dtd | +0.6970 (+0.4419 to +0.7545) | logme | +0.2818 | +0.7244 (+0.5604 to +0.7472) | -0.4426 (-0.4653 to -0.2785) | resnet152 | no (no to yes) | 0.69 (0.00 to 1.81) |
| 5 | standard | dtd | +0.7273 (+0.4419 to +0.8200) | logme | +0.2818 | +0.7636 (+0.5057 to +0.8000) | -0.4818 (-0.5182 to -0.2239) | resnet152 | no (no to yes) | 0.93 (0.00 to 1.97) |

#### Five seeds: Outcome 4. Mean gap per zoo

95% cluster bootstrap over the targets (20,000 resamples, random.Random(0)), then the leave-one-target-out range. A target on which a score is not defined enters no mean of that score. An interval that spans zero is inconclusive.

| gold seeds | zoo | estimator | targets | mean gap | interval |
|---|---|---|---|---|---|
| 3 | standard | hscore | 6 | -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | inconclusive |
| 5 | standard | hscore | 6 | -0.1423 [-0.2702, +0.0014]; -0.2053 to -0.1016 | inconclusive |
| 3 | standard | hscore | 5, without BloodMNIST | -0.1993 [-0.3010, -0.0928]; -0.2513 to -0.1627 | below zero |
| 5 | standard | hscore | 5, without BloodMNIST | -0.2053 [-0.2922, -0.1064]; -0.2543 to -0.1702 | below zero |
| 3 | standard | logme | 6 | -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | below zero |
| 5 | standard | logme | 6 | -0.1552 [-0.2667, -0.0394]; -0.1972 to -0.1171 | below zero |
| 3 | standard | logme | 5, without BloodMNIST | -0.1546 [-0.2891, -0.0090]; -0.2217 to -0.1046 | below zero |
| 5 | standard | logme | 5, without BloodMNIST | -0.1862 [-0.2909, -0.0560]; -0.2464 to -0.1464 | below zero |
| 3 | hetero | hscore | 7 | +0.2451 [-0.0166, +0.5724]; +0.1134 to +0.3006 | inconclusive |
| 5 | hetero | hscore | 7 | +0.2010 [-0.0280, +0.4775]; +0.0923 to +0.2555 | inconclusive |
| 3 | hetero | hscore | 6, without BloodMNIST | +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537 | inconclusive |
| 5 | hetero | hscore | 6, without BloodMNIST | +0.0923 [-0.0548, +0.3190]; -0.0154 to +0.1360 | inconclusive |
| 3 | hetero | logme | 7 | +0.2666 [+0.0067, +0.5644]; +0.1513 to +0.3250 | above zero |
| 5 | hetero | logme | 7 | +0.2281 [-0.0030, +0.4909]; +0.1298 to +0.2801 | inconclusive |
| 3 | hetero | logme | 6, without BloodMNIST | +0.1513 [-0.0229, +0.4089]; +0.0285 to +0.1984 | inconclusive |
| 5 | hetero | logme | 6, without BloodMNIST | +0.1298 [-0.0303, +0.3614]; +0.0182 to +0.1725 | inconclusive |

#### Five seeds: Outcome 5. The gap against seed noise

##### 5a. Reliability of the fine-tuned ranking

Reliable: R at least 0.5 and the lower limit above 0. nan: the score is not defined on that target, which then enters 5a only.

| gold seeds | setting | target | models | seeds | R [95% limits] | reliable | gap, H-score | gap, LogME |
|---|---|---|---|---|---|---|---|---|
| 3 | standard zoo | cifar100 | 11 | 3 | 0.9934 [0.9817, 0.9981] | yes | -0.3455 | -0.2455 |
| 5 | standard zoo | cifar100 | 11 | 5 | 0.9968 [0.9923, 0.9990] | yes | -0.3455 | -0.2455 |
| 3 | standard zoo | pets | 11 | 3 | 0.9836 [0.9545, 0.9952] | yes | +0.0091 | -0.1455 |
| 5 | standard zoo | pets | 11 | 5 | 0.9916 [0.9800, 0.9974] | yes | -0.0091 | -0.1727 |
| 3 | standard zoo | eurosat | 11 | 3 | 0.8955 [0.7101, 0.9694] | yes | -0.1913 | -0.1412 |
| 5 | standard zoo | eurosat | 11 | 5 | 0.9491 [0.8783, 0.9843] | yes | -0.2578 | -0.2221 |
| 3 | standard zoo | bloodmnist | 11 | 3 | -0.1891 [-2.2983, 0.6522] | no | +0.3091 | -0.0091 |
| 5 | standard zoo | bloodmnist | 11 | 5 | 0.4928 [-0.2112, 0.8442] | no | +0.1727 | +0.0000 |
| 3 | standard zoo | dermamnist_c | 11 | 3 | 0.6544 [0.0414, 0.8989] | yes | -0.1686 | +0.1139 |
| 5 | standard zoo | dermamnist_c | 11 | 5 | 0.8388 [0.6150, 0.9505] | yes | -0.1595 | +0.0547 |
| 3 | standard zoo | aircraft | 11 | 3 | 0.9770 [0.9363, 0.9933] | yes | -0.3000 | -0.3545 |
| 5 | standard zoo | aircraft | 11 | 5 | 0.9841 [0.9621, 0.9951] | yes | -0.2545 | -0.3455 |
| 3 | standard zoo | dtd | 11 | 3 | 0.9431 [0.8422, 0.9834] | yes | nan | nan |
| 5 | standard zoo | dtd | 11 | 5 | 0.9700 [0.9283, 0.9908] | yes | nan | nan |
| 3 | heterogeneous zoo | cifar100 | 12 | 3 | 0.8314 [0.5538, 0.9473] | yes | +0.0210 | -0.0350 |
| 5 | heterogeneous zoo | cifar100 | 12 | 5 | 0.8103 [0.5633, 0.9377] | yes | +0.0280 | -0.0280 |
| 3 | heterogeneous zoo | pets | 12 | 3 | 0.9863 [0.9637, 0.9957] | yes | +0.0629 | +0.0699 |
| 5 | heterogeneous zoo | pets | 12 | 5 | 0.9911 [0.9795, 0.9971] | yes | +0.0490 | +0.0699 |
| 3 | heterogeneous zoo | eurosat | 12 | 3 | 0.6512 [0.0769, 0.8909] | yes | +0.7128 | +0.7656 |
| 5 | heterogeneous zoo | eurosat | 12 | 5 | 0.8102 [0.5632, 0.9377] | yes | +0.6309 | +0.6878 |
| 3 | heterogeneous zoo | bloodmnist | 12 | 3 | 0.5353 [-0.2299, 0.8547] | no | +1.0351 | +0.9581 |
| 5 | heterogeneous zoo | bloodmnist | 12 | 5 | 0.6535 [0.2026, 0.8862] | yes | +0.8531 | +0.8182 |
| 3 | heterogeneous zoo | dermamnist_c | 12 | 3 | 0.9604 [0.8952, 0.9876] | yes | -0.0885 | +0.0305 |
| 5 | heterogeneous zoo | dermamnist_c | 12 | 5 | 0.9221 [0.8207, 0.9744] | yes | -0.1259 | -0.0280 |
| 3 | heterogeneous zoo | aircraft | 12 | 3 | 0.9500 [0.8676, 0.9844] | yes | +0.0070 | +0.1608 |
| 5 | heterogeneous zoo | aircraft | 12 | 5 | 0.9784 [0.9503, 0.9929] | yes | +0.0070 | +0.1608 |
| 3 | heterogeneous zoo | dtd | 12 | 3 | 0.9930 [0.9815, 0.9978] | yes | -0.0350 | -0.0839 |
| 5 | heterogeneous zoo | dtd | 12 | 5 | 0.9954 [0.9894, 0.9985] | yes | -0.0350 | -0.0839 |
| 3 | heterogeneous zoo without convnextv2_base.fcmae | cifar100 | 11 | 3 | 0.9993 [0.9981, 0.9998] | yes | +0.0273 | -0.0455 |
| 5 | heterogeneous zoo without convnextv2_base.fcmae | cifar100 | 11 | 5 | 0.9993 [0.9984, 0.9998] | yes | +0.0364 | -0.0364 |
| 3 | heterogeneous zoo without convnextv2_base.fcmae | pets | 11 | 3 | 0.9785 [0.9404, 0.9937] | yes | +0.0818 | +0.0909 |
| 5 | heterogeneous zoo without convnextv2_base.fcmae | pets | 11 | 5 | 0.9839 [0.9614, 0.9950] | yes | +0.0636 | +0.0909 |
| 3 | heterogeneous zoo without convnextv2_base.fcmae | eurosat | 11 | 3 | 0.8475 [0.5771, 0.9554] | yes | +0.9278 | +0.9966 |
| 5 | heterogeneous zoo without convnextv2_base.fcmae | eurosat | 11 | 5 | 0.9106 [0.7864, 0.9725] | yes | +0.8229 | +0.8972 |
| 3 | heterogeneous zoo without convnextv2_base.fcmae | bloodmnist | 11 | 3 | 0.5576 [-0.2271, 0.8706] | no | +1.0822 | +1.0002 |
| 5 | heterogeneous zoo without convnextv2_base.fcmae | bloodmnist | 11 | 5 | 0.6558 [0.1780, 0.8943] | yes | +1.0545 | +1.0091 |
| 3 | heterogeneous zoo without convnextv2_base.fcmae | dermamnist_c | 11 | 3 | 0.6206 [-0.0524, 0.8890] | no | -0.1148 | +0.0399 |
| 5 | heterogeneous zoo without convnextv2_base.fcmae | dermamnist_c | 11 | 5 | 0.7777 [0.4690, 0.9317] | yes | -0.1636 | -0.0364 |
| 3 | heterogeneous zoo without convnextv2_base.fcmae | aircraft | 11 | 3 | 0.9964 [0.9901, 0.9990] | yes | -0.0091 | +0.2091 |
| 5 | heterogeneous zoo without convnextv2_base.fcmae | aircraft | 11 | 5 | 0.9983 [0.9959, 0.9995] | yes | -0.0091 | +0.2091 |
| 3 | heterogeneous zoo without convnextv2_base.fcmae | dtd | 11 | 3 | 0.9944 [0.9844, 0.9984] | yes | -0.0455 | -0.1091 |
| 5 | heterogeneous zoo without convnextv2_base.fcmae | dtd | 11 | 5 | 0.9953 [0.9889, 0.9986] | yes | -0.0455 | -0.1091 |

##### 5b. The gap against seed noise alone

2000 fake draws. p: share of fake mean gaps at least as large as the real one. Only the rows "all targets" are main results. none: no such row, because no target is reliable.

| gold seeds | setting | version | estimator | targets | gap | mean fake gap | 95th percentile of fake gaps | p |
|---|---|---|---|---|---|---|---|---|
| 3 | standard zoo | all targets | hscore | 6 | -0.1145 | +0.1018 | +0.2027 | 1.0000 |
| 5 | standard zoo | all targets | hscore | 6 | -0.1423 | +0.0483 | +0.1224 | 1.0000 |
| 3 | standard zoo | all targets | logme | 6 | -0.1303 | +0.0357 | +0.1421 | 0.9970 |
| 5 | standard zoo | all targets | logme | 6 | -0.1552 | +0.0267 | +0.1026 | 1.0000 |
| 3 | standard zoo | reliable targets only | hscore | 5 | -0.1993 | +0.0152 | +0.0905 | 1.0000 |
| 5 | standard zoo | reliable targets only | hscore | 5 | -0.2053 | +0.0246 | +0.0795 | 1.0000 |
| 3 | standard zoo | reliable targets only | logme | 5 | -0.1546 | +0.0238 | +0.1013 | 1.0000 |
| 5 | standard zoo | reliable targets only | logme | 5 | -0.1862 | +0.0259 | +0.0831 | 1.0000 |
| 3 | standard zoo | without BloodMNIST | hscore | 5 | -0.1993 | +0.0152 | +0.0905 | 1.0000 |
| 5 | standard zoo | without BloodMNIST | hscore | 5 | -0.2053 | +0.0246 | +0.0795 | 1.0000 |
| 3 | standard zoo | without BloodMNIST | logme | 5 | -0.1546 | +0.0238 | +0.1013 | 1.0000 |
| 5 | standard zoo | without BloodMNIST | logme | 5 | -0.1862 | +0.0259 | +0.0831 | 1.0000 |
| 3 | heterogeneous zoo | all targets | hscore | 7 | +0.2451 | +0.2108 | +0.3117 | 0.2769 |
| 5 | heterogeneous zoo | all targets | hscore | 7 | +0.2010 | +0.1719 | +0.2677 | 0.2914 |
| 3 | heterogeneous zoo | all targets | logme | 7 | +0.2666 | +0.2128 | +0.3127 | 0.1889 |
| 5 | heterogeneous zoo | all targets | logme | 7 | +0.2281 | +0.1710 | +0.2638 | 0.1519 |
| 3 | heterogeneous zoo | reliable targets only | hscore | 6 | +0.1134 | +0.1949 | +0.3031 | 0.8931 |
| 5 | heterogeneous zoo | reliable targets only | hscore | 7 | +0.2010 | +0.1719 | +0.2677 | 0.2914 |
| 3 | heterogeneous zoo | reliable targets only | logme | 6 | +0.1513 | +0.1962 | +0.3054 | 0.7491 |
| 5 | heterogeneous zoo | reliable targets only | logme | 7 | +0.2281 | +0.1710 | +0.2638 | 0.1519 |
| 3 | heterogeneous zoo | without BloodMNIST | hscore | 6 | +0.1134 | +0.1949 | +0.3031 | 0.8931 |
| 5 | heterogeneous zoo | without BloodMNIST | hscore | 6 | +0.0923 | +0.1603 | +0.2634 | 0.8681 |
| 3 | heterogeneous zoo | without BloodMNIST | logme | 6 | +0.1513 | +0.1962 | +0.3054 | 0.7491 |
| 5 | heterogeneous zoo | without BloodMNIST | logme | 6 | +0.1298 | +0.1580 | +0.2622 | 0.6692 |
| 3 | heterogeneous zoo | without convnextv2_base.fcmae | hscore | 7 | +0.2785 | +0.0802 | +0.1533 | 0.0005 |
| 5 | heterogeneous zoo | without convnextv2_base.fcmae | hscore | 7 | +0.2513 | +0.0633 | +0.1260 | 0.0005 |
| 3 | heterogeneous zoo | without convnextv2_base.fcmae | logme | 7 | +0.3117 | +0.0794 | +0.1506 | 0.0005 |
| 5 | heterogeneous zoo | without convnextv2_base.fcmae | logme | 7 | +0.2892 | +0.0555 | +0.1143 | 0.0005 |
| 3 | standard zoo | DTD scored on training and validation images | hscore | 7 | -0.1666 | +0.0965 | +0.1867 | 1.0000 |
| 5 | standard zoo | DTD scored on training and validation images | hscore | 7 | -0.1960 | +0.0537 | +0.1218 | 1.0000 |
| 3 | standard zoo | DTD scored on training and validation images | logme | 7 | -0.1749 | +0.0391 | +0.1360 | 1.0000 |
| 5 | standard zoo | DTD scored on training and validation images | logme | 7 | -0.2018 | +0.0341 | +0.1035 | 1.0000 |

Reading of the main tests, five seeds:

- standard zoo, hscore: could be seed noise, which is not evidence that there is no gap; power on simulated data: 10.0% at correlation 0.8 and R 0.3, 19.2% at correlation 0.8 and R 0.6, 81.8% at correlation 0.8 and R 0.9, 32.4% at correlation 0.5 and R 0.3, 73.4% at correlation 0.5 and R 0.6, 98.8% at correlation 0.5 and R 0.9.
- standard zoo, logme: could be seed noise, which is not evidence that there is no gap; power on simulated data: 10.0% at correlation 0.8 and R 0.3, 19.2% at correlation 0.8 and R 0.6, 81.8% at correlation 0.8 and R 0.9, 32.4% at correlation 0.5 and R 0.3, 73.4% at correlation 0.5 and R 0.6, 98.8% at correlation 0.5 and R 0.9.
- heterogeneous zoo, hscore: could be seed noise, which is not evidence that there is no gap; power on simulated data: 9.4% at correlation 0.8 and R 0.3, 24.2% at correlation 0.8 and R 0.6, 79.2% at correlation 0.8 and R 0.9, 34.0% at correlation 0.5 and R 0.3, 81.0% at correlation 0.5 and R 0.6, 100.0% at correlation 0.5 and R 0.9.
- heterogeneous zoo, logme: could be seed noise, which is not evidence that there is no gap; power on simulated data: 9.4% at correlation 0.8 and R 0.3, 24.2% at correlation 0.8 and R 0.6, 79.2% at correlation 0.8 and R 0.9, 34.0% at correlation 0.5 and R 0.3, 81.0% at correlation 0.5 and R 0.6, 100.0% at correlation 0.5 and R 0.9.

Holm-adjusted p over the 8 main tests (for information; knowledge tracing and NLP as recorded):

| setting | estimator | p, 3 seeds | Holm, 3 seeds | p, 5 seeds | Holm, 5 seeds |
|---|---|---|---|---|---|
| knowledge tracing | hscore | 0.0005 | 0.0040 | 0.0005 | 0.0040 |
| knowledge tracing | logme | 0.0005 | 0.0040 | 0.0005 | 0.0040 |
| NLP | hscore | 0.0005 | 0.0040 | 0.0005 | 0.0040 |
| NLP | logme | 0.0005 | 0.0040 | 0.0005 | 0.0040 |
| standard zoo | hscore | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| standard zoo | logme | 0.9970 | 1.0000 | 1.0000 | 1.0000 |
| heterogeneous zoo | hscore | 0.2769 | 0.8306 | 0.2914 | 0.8741 |
| heterogeneous zoo | logme | 0.1889 | 0.7556 | 0.1519 | 0.6077 |

##### 5c. Corrected gap (appendix only, no test and no reading)

Reliable targets. The rho_tuned of a target is divided by sqrt(R), or by the square root of the upper limit of R, and limited to between -1 and 1.

| gold seeds | setting | estimator | targets | gap | corrected by R | corrected by the upper limit |
|---|---|---|---|---|---|---|
| 3 | standard zoo | hscore | 5 | -0.1993 | -0.2391 | -0.2090 |
| 5 | standard zoo | hscore | 5 | -0.2053 | -0.2221 | -0.2101 |
| 3 | standard zoo | logme | 5 | -0.1546 | -0.1872 | -0.1625 |
| 5 | standard zoo | logme | 5 | -0.1862 | -0.2013 | -0.1905 |
| 3 | heterogeneous zoo | hscore | 6 | +0.1134 | +0.0869 | +0.1059 |
| 5 | heterogeneous zoo | hscore | 7 | +0.2010 | +0.1754 | +0.1934 |
| 3 | heterogeneous zoo | logme | 6 | +0.1513 | +0.1313 | +0.1446 |
| 5 | heterogeneous zoo | logme | 7 | +0.2281 | +0.2054 | +0.2204 |

#### Five seeds: Outcome 6. 4a and 4b

##### 4a. Mean gap with one target or one model left out

Gap: rho_frozen minus rho_tuned. With one model left out, every correlation is computed again on the remaining models. A target on which a score is not defined enters no mean of that score. In parentheses: what was left out. Sign changes: the cases in which the mean does not keep the sign of the full mean.

| gold seeds | zoo | estimator | targets | mean gap | left out | smallest | largest | sign changes |
|---|---|---|---|---|---|---|---|---|
| 3 | standard | hscore | 6, all | -0.1145 | one target | -0.1993 (bloodmnist) | -0.0683 (cifar100) | none |
| 5 | standard | hscore | 6, all | -0.1423 | one target | -0.2053 (bloodmnist) | -0.1016 (cifar100) | none |
| 3 | standard | hscore | 6, all | -0.1145 | one model | -0.2477 (googlenet) | -0.0381 (inception_v3) | none |
| 5 | standard | hscore | 6, all | -0.1423 | one model | -0.2807 (googlenet) | -0.0563 (resnet50) | none |
| 3 | standard | logme | 6, all | -0.1303 | one target | -0.1792 (dermamnist_c) | -0.0855 (aircraft) | none |
| 5 | standard | logme | 6, all | -0.1552 | one target | -0.1972 (dermamnist_c) | -0.1171 (aircraft) | none |
| 3 | standard | logme | 6, all | -0.1303 | one model | -0.2512 (resnet34) | -0.0423 (resnet101) | none |
| 5 | standard | logme | 6, all | -0.1552 | one model | -0.2818 (resnet34) | -0.0675 (resnet101) | none |
| 3 | standard | hscore | 5, without BloodMNIST | -0.1993 | one target | -0.2513 (pets) | -0.1627 (cifar100) | none |
| 5 | standard | hscore | 5, without BloodMNIST | -0.2053 | one target | -0.2543 (pets) | -0.1702 (cifar100) | none |
| 3 | standard | hscore | 5, without BloodMNIST | -0.1993 | one model | -0.2868 (resnet34) | -0.0991 (inception_v3) | none |
| 5 | standard | hscore | 5, without BloodMNIST | -0.2053 | one model | -0.2957 (resnet34) | -0.1160 (inception_v3) | none |
| 3 | standard | logme | 5, without BloodMNIST | -0.1546 | one target | -0.2217 (dermamnist_c) | -0.1046 (aircraft) | none |
| 5 | standard | logme | 5, without BloodMNIST | -0.1862 | one target | -0.2464 (dermamnist_c) | -0.1464 (aircraft) | none |
| 3 | standard | logme | 5, without BloodMNIST | -0.1546 | one model | -0.2529 (resnet34) | -0.0739 (resnet50) | none |
| 5 | standard | logme | 5, without BloodMNIST | -0.1862 | one model | -0.2922 (resnet34) | -0.1087 (resnet50) | none |
| 3 | hetero | hscore | 7, all | +0.2451 | one target | +0.1134 (bloodmnist) | +0.3006 (dermamnist_c) | none |
| 5 | hetero | hscore | 7, all | +0.2010 | one target | +0.0923 (bloodmnist) | +0.2555 (dermamnist_c) | none |
| 3 | hetero | hscore | 7, all | +0.2451 | one model | +0.1964 (convnext_base.fb_in1k) | +0.2991 (convnext_base.fb_in22k_ft_in1k) | none |
| 5 | hetero | hscore | 7, all | +0.2010 | one model | +0.1420 (vit_base_patch16_clip_224.openai) | +0.2561 (convnext_base.fb_in22k_ft_in1k) | none |
| 3 | hetero | logme | 7, all | +0.2666 | one target | +0.1513 (bloodmnist) | +0.3250 (dtd) | none |
| 5 | hetero | logme | 7, all | +0.2281 | one target | +0.1298 (bloodmnist) | +0.2801 (dtd) | none |
| 3 | hetero | logme | 7, all | +0.2666 | one model | +0.2062 (convnext_base.fb_in1k) | +0.3117 (convnextv2_base.fcmae) | none |
| 5 | hetero | logme | 7, all | +0.2281 | one model | +0.1746 (convnext_base.fb_in1k) | +0.2892 (convnextv2_base.fcmae) | none |
| 3 | hetero | hscore | 6, without BloodMNIST | +0.1134 | one target | -0.0065 (eurosat) | +0.1537 (dermamnist_c) | eurosat |
| 5 | hetero | hscore | 6, without BloodMNIST | +0.0923 | one target | -0.0154 (eurosat) | +0.1360 (dermamnist_c) | eurosat |
| 3 | hetero | hscore | 6, without BloodMNIST | +0.1134 | one model | +0.0784 (vit_base_patch16_clip_224.openai) | +0.1452 (vit_base_patch16_224.mae) | none |
| 5 | hetero | hscore | 6, without BloodMNIST | +0.0923 | one model | +0.0445 (vit_base_patch16_clip_224.openai) | +0.1306 (convnext_base.fb_in22k_ft_in1k) | none |
| 3 | hetero | logme | 6, without BloodMNIST | +0.1513 | one target | +0.0285 (eurosat) | +0.1984 (dtd) | none |
| 5 | hetero | logme | 6, without BloodMNIST | +0.1298 | one target | +0.0182 (eurosat) | +0.1725 (dtd) | none |
| 3 | hetero | logme | 6, without BloodMNIST | +0.1513 | one model | +0.1088 (convnext_base.fb_in1k) | +0.1970 (convnextv2_base.fcmae) | none |
| 5 | hetero | logme | 6, without BloodMNIST | +0.1298 | one model | +0.0966 (vit_base_patch16_224.dino) | +0.1692 (convnextv2_base.fcmae) | none |

##### 4b. Two fixed rankings of the standard zoo

ImageNet-1K top-1: published by torchvision 0.20.1 for the IMAGENET1K_V1 weights. Singh et al.: arXiv 2510.06448, section 5.2, by model size and family. Neither uses the target. Models tied at rank 1 share top-1 and regret. Regret in accuracy points.

| gold seeds | target | ranking | rho_frozen | rho_tuned | gap | top-1 | regret |
|---|---|---|---|---|---|---|---|
| 3 | cifar100 | ImageNet-1K top-1 | +0.5909 | +0.9091 | -0.3182 | yes | 0.00 |
| 5 | cifar100 | ImageNet-1K top-1 | +0.5909 | +0.9091 | -0.3182 | yes | 0.00 |
| 3 | cifar100 | Singh et al. order | +0.8636 | +0.8909 | -0.0273 | yes | 0.00 |
| 5 | cifar100 | Singh et al. order | +0.8636 | +0.8909 | -0.0273 | yes | 0.00 |
| 3 | cifar100 | hscore | +0.4273 | +0.7727 | -0.3455 | yes | 0.00 |
| 5 | cifar100 | hscore | +0.4273 | +0.7727 | -0.3455 | yes | 0.00 |
| 3 | cifar100 | logme | +0.5091 | +0.7545 | -0.2455 | no | 0.72 |
| 5 | cifar100 | logme | +0.5091 | +0.7545 | -0.2455 | no | 0.78 |
| 3 | pets | ImageNet-1K top-1 | +0.8545 | +0.8455 | +0.0091 | no | 0.21 |
| 5 | pets | ImageNet-1K top-1 | +0.8545 | +0.8909 | -0.0364 | yes | 0.00 |
| 3 | pets | Singh et al. order | +0.6000 | +0.6455 | -0.0455 | no | 0.21 |
| 5 | pets | Singh et al. order | +0.6000 | +0.7273 | -0.1273 | yes | 0.00 |
| 3 | pets | hscore | +0.7727 | +0.7636 | +0.0091 | yes | 0.00 |
| 5 | pets | hscore | +0.7727 | +0.7818 | -0.0091 | no | 0.02 |
| 3 | pets | logme | +0.6727 | +0.8182 | -0.1455 | yes | 0.00 |
| 5 | pets | logme | +0.6727 | +0.8455 | -0.1727 | no | 0.02 |
| 3 | eurosat | ImageNet-1K top-1 | +0.3872 | +0.6879 | -0.3007 | yes | 0.00 |
| 5 | eurosat | ImageNet-1K top-1 | +0.3872 | +0.7636 | -0.3764 | yes | 0.00 |
| 3 | eurosat | Singh et al. order | +0.6834 | +0.8155 | -0.1321 | yes | 0.00 |
| 5 | eurosat | Singh et al. order | +0.6834 | +0.8273 | -0.1439 | yes | 0.00 |
| 3 | eurosat | hscore | +0.5604 | +0.7517 | -0.1913 | no | 0.04 |
| 5 | eurosat | hscore | +0.5604 | +0.8182 | -0.2578 | no | 0.00 |
| 3 | eurosat | logme | +0.2688 | +0.4100 | -0.1412 | no | 0.04 |
| 5 | eurosat | logme | +0.2688 | +0.4909 | -0.2221 | no | 0.00 |
| 3 | bloodmnist | ImageNet-1K top-1 | +0.3818 | +0.0636 | +0.3182 | no | 0.06 |
| 5 | bloodmnist | ImageNet-1K top-1 | +0.3818 | +0.2091 | +0.1727 | no | 0.09 |
| 3 | bloodmnist | Singh et al. order | +0.5273 | +0.5182 | +0.0091 | no | 0.06 |
| 5 | bloodmnist | Singh et al. order | +0.5273 | +0.6364 | -0.1091 | no | 0.09 |
| 3 | bloodmnist | hscore | +0.5182 | +0.2091 | +0.3091 | yes | 0.00 |
| 5 | bloodmnist | hscore | +0.5182 | +0.3455 | +0.1727 | yes | 0.00 |
| 3 | bloodmnist | logme | +0.0818 | +0.0909 | -0.0091 | yes | 0.00 |
| 5 | bloodmnist | logme | +0.0818 | +0.0818 | +0.0000 | yes | 0.00 |
| 3 | dermamnist_c | ImageNet-1K top-1 | +0.4784 | +0.6014 | -0.1230 | no | 0.76 |
| 5 | dermamnist_c | ImageNet-1K top-1 | +0.4784 | +0.6150 | -0.1367 | no | 0.54 |
| 3 | dermamnist_c | Singh et al. order | +0.7016 | +0.5649 | +0.1367 | no | 0.76 |
| 5 | dermamnist_c | Singh et al. order | +0.7016 | +0.6697 | +0.0319 | no | 0.54 |
| 3 | dermamnist_c | hscore | +0.4374 | +0.6059 | -0.1686 | no | 0.27 |
| 5 | dermamnist_c | hscore | +0.4374 | +0.5968 | -0.1595 | no | 0.05 |
| 3 | dermamnist_c | logme | +0.6469 | +0.5330 | +0.1139 | no | 0.27 |
| 5 | dermamnist_c | logme | +0.6469 | +0.5923 | +0.0547 | no | 0.05 |
| 3 | aircraft | ImageNet-1K top-1 | +0.1455 | +0.6727 | -0.5273 | no | 0.88 |
| 5 | aircraft | ImageNet-1K top-1 | +0.1455 | +0.6364 | -0.4909 | no | 0.91 |
| 3 | aircraft | Singh et al. order | +0.2636 | +0.5273 | -0.2636 | no | 0.88 |
| 5 | aircraft | Singh et al. order | +0.2636 | +0.5182 | -0.2545 | no | 0.91 |
| 3 | aircraft | hscore | +0.1000 | +0.4000 | -0.3000 | no | 3.08 |
| 5 | aircraft | hscore | +0.1000 | +0.3545 | -0.2545 | no | 2.91 |
| 3 | aircraft | logme | +0.0636 | +0.4182 | -0.3545 | no | 0.39 |
| 5 | aircraft | logme | +0.0636 | +0.4091 | -0.3455 | no | 0.04 |
| 3 | dtd | ImageNet-1K top-1 | +0.3091 | +0.7289 | -0.4198 | no | 0.69 |
| 5 | dtd | ImageNet-1K top-1 | +0.3091 | +0.7273 | -0.4182 | no | 0.93 |
| 3 | dtd | Singh et al. order | +0.5455 | +0.7289 | -0.1835 | no | 0.69 |
| 5 | dtd | Singh et al. order | +0.5455 | +0.7545 | -0.2091 | no | 0.93 |
| 3 | dtd | hscore | score not defined | | | | |
| 5 | dtd | hscore | score not defined | | | | |
| 3 | dtd | logme | score not defined | | | | |
| 5 | dtd | logme | score not defined | | | | |

Means over the targets. Intervals: 95% cluster bootstrap over the targets (analysis/intervals.py cluster_ci, 20,000 resamples, random.Random(0)), then the leave-one-out range. An interval that spans zero is inconclusive.

| gold seeds | ranking | targets | rho_frozen | rho_tuned | gap | top-1 share | regret |
|---|---|---|---|---|---|---|---|
| 3 | ImageNet-1K top-1 | 7 | +0.4496 [+0.3047, +0.6099]; +0.3821 to +0.5003 | +0.6442 [+0.4299, +0.7987]; +0.6000 to +0.7409 | -0.1945 [-0.3756, +0.0154]; -0.2800 to -0.1391 | 0.29 [0.00, 0.57]; 0.17 to 0.33 | 0.37 [0.12, 0.64]; 0.29 to 0.43 |
| 5 | ImageNet-1K top-1 | 7 | +0.4496 [+0.3047, +0.6099]; +0.3821 to +0.5003 | +0.6788 [+0.5021, +0.8182]; +0.6404 to +0.7571 | -0.2291 [-0.3829, -0.0559]; -0.2961 to -0.1855 | 0.43 [0.14, 0.86]; 0.33 to 0.50 | 0.35 [0.08, 0.66]; 0.26 to 0.41 |
| 3 | Singh et al. order | 7 | +0.5979 [+0.4641, +0.7204]; +0.5536 to +0.6536 | +0.6702 [+0.5744, +0.7746]; +0.6334 to +0.6955 | -0.0723 [-0.1633, +0.0182]; -0.1071 to -0.0404 | 0.29 [0.00, 0.57]; 0.17 to 0.33 | 0.37 [0.12, 0.64]; 0.29 to 0.43 |
| 5 | Singh et al. order | 7 | +0.5979 [+0.4641, +0.7204]; +0.5536 to +0.6536 | +0.7178 [+0.6316, +0.8000]; +0.6889 to +0.7510 | -0.1199 [-0.1868, -0.0506]; -0.1452 to -0.0975 | 0.43 [0.14, 0.86]; 0.33 to 0.50 | 0.35 [0.08, 0.66]; 0.26 to 0.41 |
| 3 | hscore | 6 | +0.4693 [+0.2939, +0.6185]; +0.4086 to +0.5432 | +0.5838 [+0.3995, +0.7379]; +0.5461 to +0.6588 | -0.1145 [-0.2751, +0.0742]; -0.1993 to -0.0683 | 0.50 [0.17, 0.83]; 0.40 to 0.60 | 0.57 [0.01, 1.59]; 0.06 to 0.68 |
| 5 | hscore | 6 | +0.4693 [+0.2939, +0.6185]; +0.4086 to +0.5432 | +0.6116 [+0.4601, +0.7601]; +0.5703 to +0.6648 | -0.1423 [-0.2702, +0.0014]; -0.2053 to -0.1016 | 0.33 [0.00, 0.67]; 0.20 to 0.40 | 0.50 [0.00, 1.46]; 0.01 to 0.60 |
| 3 | logme | 6 | +0.3738 [+0.1742, +0.5695]; +0.3141 to +0.4359 | +0.5041 [+0.3092, +0.6835]; +0.4413 to +0.5868 | -0.1303 [-0.2486, -0.0090]; -0.1792 to -0.0855 | 0.33 [0.00, 0.67]; 0.20 to 0.40 | 0.24 [0.05, 0.47]; 0.14 to 0.29 |
| 5 | logme | 6 | +0.3738 [+0.1742, +0.5695]; +0.3141 to +0.4359 | +0.5290 [+0.3201, +0.7139]; +0.4657 to +0.6185 | -0.1552 [-0.2667, -0.0394]; -0.1972 to -0.1171 | 0.17 [0.00, 0.50]; 0.00 to 0.20 | 0.15 [0.01, 0.41]; 0.02 to 0.18 |

Paired difference in rho_tuned, fixed ranking minus estimator, over the targets on which the estimator is defined. An interval that spans zero is inconclusive.

| gold seeds | fixed ranking | minus | targets | mean difference | interval |
|---|---|---|---|---|---|
| 3 | ImageNet-1K top-1 | hscore | 6 | +0.0462 [-0.0577, +0.1621]; +0.0009 to +0.0845 | inconclusive |
| 5 | ImageNet-1K top-1 | hscore | 6 | +0.0591 [-0.0454, +0.1727]; +0.0146 to +0.0982 | inconclusive |
| 3 | ImageNet-1K top-1 | logme | 6 | +0.1259 [+0.0371, +0.2154]; +0.0955 to +0.1565 | above zero |
| 5 | ImageNet-1K top-1 | logme | 6 | +0.1417 [+0.0697, +0.2136]; +0.1155 to +0.1655 | above zero |
| 3 | Singh et al. order | hscore | 6 | +0.0765 [-0.0250, +0.1871]; +0.0300 to +0.1155 | inconclusive |
| 5 | Singh et al. order | hscore | 6 | +0.1000 [+0.0167, +0.1909]; +0.0619 to +0.1309 | above zero |
| 3 | Singh et al. order | logme | 6 | +0.1562 [-0.0060, +0.3185]; +0.1020 to +0.2220 | inconclusive |
| 5 | Singh et al. order | logme | 6 | +0.1826 [+0.0273, +0.3659]; +0.1082 to +0.2428 | above zero |

#### Five seeds: Reading rule (H-score, heterogeneous zoo, mean gold)

Three seeds, the decision, as recorded:

- (a) gap positive on at least 2 of the 3 new targets: not met. Finished 3 of 3, positive on 1: dermamnist_c -0.0885 (3 of 3 seeds), aircraft +0.0070 (2 of 3 seeds), dtd -0.0350 (0 of 3 seeds).
- (b) interval of the mean gap without BloodMNIST above zero: not met. 6 targets, +0.1134 [-0.0384, +0.3622]; -0.0065 to +0.1537.
- Beside the rule: gap positive on 4 of 6 targets; mean gap positive on 3 of 3 single-seed golds. When every target's gap is positive, a bootstrap over targets cannot reach zero.

Five seeds, not the decision:

- (a) gap positive on at least 2 of the 3 new targets: not met. Finished 3 of 3, positive on 1: dermamnist_c -0.1259 (4 of 5 seeds), aircraft +0.0070 (4 of 5 seeds), dtd -0.0350 (0 of 5 seeds).
- (b) interval of the mean gap without BloodMNIST above zero: not met. 6 targets, +0.0923 [-0.0548, +0.3190]; -0.0154 to +0.1360.
- Beside the rule: gap positive on 4 of 6 targets; mean gap positive on 5 of 5 single-seed golds. When every target's gap is positive, a bootstrap over targets cannot reach zero.

Tables with five seeds (md5): 6_vision_five_seeds_gold.tsv 5c3deec2eef0897abb8af9b0529a954c, 6_vision_five_seeds_reliability.tsv 3fc0abf5320368db84bab6d66c790169, 6_vision_five_seeds_tests.tsv 387623a947862f5d7c17015b8b2d317d, 6_vision_five_seeds_corrected.tsv 0b46f60ebbcf62fcda6a0675dd7d3cba, 6_vision_five_seeds_left_out.tsv d45bbee56b9775c6510d3a4d2cdba41e, 6_vision_five_seeds_fixed.tsv d7bef0c22cf221a7e6195956573775ba, 6_vision_five_seeds_fixed_means.tsv 391e11e5539e1113937b81ecd9a9a521. In the gold table val_mean is the validation accuracy over seeds 42, 1, 2 that chose the rate.

#### Paper B experiment 6: the seed-noise test on simulated data with 5 seeds

Design docs/paperB_vision_five_seeds_design.md 788dc89bc8a583d87f07cc62ee02dca4. Script md5 0e94efb52de07ed6f80ff6ff2d7c5bf8. Settings: 500 repeats, 2000 fake draws, p below 0.05.

Simulated data only. The last two columns use the reliable targets of each repeat; repeats without one are left out of the share. In the rows "one noisy model" one of the models has 10 times the seed SD on some targets and R is that of the rest (for information, no pass rule).

| table | size | models | seeds | targets | targets with the noisy model | correlation of true and frozen quality | R | p below 0.05 | repeats with a reliable target | p below 0.05, reliable targets only |
|---|---|---|---|---|---|---|---|---|---|---|
| main | standard zoo | 11 | 5 | 7 | 0 | 1.0 | 0.3 | 2.0% | 310 | 22.3% |
| main | standard zoo | 11 | 5 | 7 | 0 | 1.0 | 0.6 | 0.8% | 496 | 6.7% |
| main | standard zoo | 11 | 5 | 7 | 0 | 1.0 | 0.9 | 2.4% | 500 | 2.2% |
| main | standard zoo | 11 | 5 | 7 | 0 | 0.8 | 0.3 | 10.0% | 298 | 35.9% |
| main | standard zoo | 11 | 5 | 7 | 0 | 0.8 | 0.6 | 19.2% | 497 | 39.0% |
| main | standard zoo | 11 | 5 | 7 | 0 | 0.8 | 0.9 | 81.8% | 500 | 81.4% |
| main | standard zoo | 11 | 5 | 7 | 0 | 0.5 | 0.3 | 32.4% | 295 | 55.9% |
| main | standard zoo | 11 | 5 | 7 | 0 | 0.5 | 0.6 | 73.4% | 496 | 80.0% |
| main | standard zoo | 11 | 5 | 7 | 0 | 0.5 | 0.9 | 98.8% | 500 | 98.8% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 1.0 | 0.3 | 2.2% | 304 | 24.3% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 1.0 | 0.6 | 0.4% | 498 | 6.0% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 1.0 | 0.9 | 2.2% | 500 | 2.4% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 0.8 | 0.3 | 9.4% | 313 | 38.7% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 0.8 | 0.6 | 24.2% | 498 | 46.0% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 0.8 | 0.9 | 79.2% | 500 | 80.0% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 0.5 | 0.3 | 34.0% | 309 | 59.9% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 0.5 | 0.6 | 81.0% | 499 | 83.6% |
| main | heterogeneous zoo | 12 | 5 | 7 | 0 | 0.5 | 0.9 | 100.0% | 500 | 100.0% |
| one noisy model | heterogeneous zoo | 12 | 5 | 7 | 0 | 1.0 | 0.9 | 1.2% | 500 | 1.4% |
| one noisy model | heterogeneous zoo | 12 | 5 | 7 | 1 | 1.0 | 0.9 | 2.0% | 500 | 4.2% |
| one noisy model | heterogeneous zoo | 12 | 5 | 7 | 2 | 1.0 | 0.9 | 0.2% | 500 | 2.4% |
| one noisy model | heterogeneous zoo | 12 | 5 | 7 | 0 | 0.5 | 0.9 | 99.6% | 500 | 99.4% |
| one noisy model | heterogeneous zoo | 12 | 5 | 7 | 1 | 0.5 | 0.9 | 96.4% | 500 | 98.8% |
| one noisy model | heterogeneous zoo | 12 | 5 | 7 | 2 | 0.5 | 0.9 | 95.0% | 500 | 99.2% |

Part 1 (without a shift, at most 7% in each of 6 cases): pass.
Part 2 (correlation 0.5, R 0.9, at least 80% in each of 2 sizes): pass.

Table md5 9b31dab1762c9a114f9364ff352ed565.

SIMULATION PASS

How to read the reports: rows marked 3 repeat 14.29 to 14.31, rows marked 5 are new. Definitions:
the five-seed gold is five_seed_cases(), the check of the new runs new_runs() and the reproduction
of the record reproduce() of analysis/paperB_vision_five_seeds.py (lines 155, 138 and 282);
reliability is reliability(), the fake accuracies are fake_means(), and the fake gaps and the
p-value are in noise_test() of analysis/paperB_seed_noise.py (lines 54, 113 and 126). Recomputed
with separate code from the saved predictions, the recorded three-seed gold and the frozen tables,
all equal, p-values and intervals within resampling error: the five-seed gold, outcome 1, the gaps
of outcome 3, outcome 4, R and its limits in 5a, 5b, the means of 4a, and in 4b the gaps of the two
fixed rankings and the four paired differences. Seeds of convnextv2_base.fcmae (42, 1, 2, then 3,
4): CIFAR-100 11.06, 6.23, 77.65, 76.59, 77.59; Aircraft 35.70, 2.28, 40.89, 37.11, 40.02;
DermaMNIST-C 79.38, 80.28, 86.39, 92.99, 81.83; EuroSAT 97.30, 92.83, 97.65, 97.22, 97.30; DTD
63.14, 59.41, 63.62, 59.95, 64.73. Details named in amendment 1, not part of the count: 13 of 105
differ (gap signs of H-score and LogME; gaps that are not defined are left out), and no sign change
of 4a does. They are the sign of the gap on standard Pets (H-score, +0.0091 to -0.0091), standard
BloodMNIST (LogME, -0.0091 to +0.0000) and heterogeneous DermaMNIST-C (LogME, +0.0305 to -0.0280,
and +0.0399 to -0.0364 without convnextv2_base.fcmae); heterogeneous BloodMNIST, now reliable with
and without that model, and DermaMNIST-C, now reliable without it; the best model on standard Pets
(inception_v3 to resnet152) and heterogeneous Pets (convnext_base.fb_in1k to
vit_base_patch14_dinov2.lvd142m); the cases below the frozen reference on standard Pets (5 to 6 of
11) and heterogeneous CIFAR-100 (1 to 0 of 12); and in 4b the order of Singh et al. minus H-score
and minus LogME, both from inconclusive to above zero. Outside this count the sign also changes for
the TransRate gap on heterogeneous DermaMNIST-C (+0.0589 to -0.0769) and for two gaps of the fixed
rankings in 4b, ImageNet-1K top-1 on Pets (+0.0091 to -0.0364) and Singh et al. on BloodMNIST
(+0.0091 to -0.1091). Limits: three of the five seeds were already read, and no correction for this
second look is applied; the rates were chosen on seeds 42, 1 and 2; more seeds do not remove the
uncertainty from having 7 targets or fewer, so the intervals over targets can stay wide; the test
assumes equal noise for all models of a target; LP-FT (14.34), the resampled test images (14.32),
balanced accuracy on DermaMNIST-C (14.29) and the analyses of 14.33 stay on three seeds. How the
result enters Paper B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.35 | outcomes 1 to 6 with five seeds | pre-specified (design before the code and the runs; after the three-seed results were read; three of the five seeds already read) | yes | "Evidence class: pre-specified follow-up after the" |
| 14.35 | what counts as a difference between three and five seeds | pre-specified (amendment 1, after the runs had started and before the report; 7 of 322 runs finished, no accuracy looked at) | yes | "fixes that: 14 main statements," |

_Read: 1 of the 14 main statements differs between three and five seeds, and her rule for vision,
which is decided on three seeds, is met in neither part with five seeds either. The one that differs
is the mean LogME gap over all 7 targets of the heterogeneous zoo: above zero with three seeds
(+0.2666 [+0.0067, +0.5644]), inconclusive with five (+0.2281 [-0.0030, +0.4909]). Both lower limits
are close to zero, so this is a small move across the limit; it is not evidence for an effect of the
added seeds, and the difference was not tested. By the design the five-seed result is the one for
the paper. In it no heterogeneous mean gap is shown to be above zero. The other statements keep
their value, which does not show that the three-seed result was precise, because three of the five
seeds are the same. Her rule on five seeds, not the decision. (a) The H-score gap is positive on 1
of the 3 new targets (Aircraft +0.0070, DermaMNIST-C -0.1259, DTD -0.0350), and the rule asks for 2.
On single seeds it is positive on 4 of 5 for Aircraft and for DermaMNIST-C and on 0 of 5 for DTD.
(b) Without BloodMNIST the mean gap is +0.0923 [-0.0548, +0.3190], inconclusive. Mean gaps. Each of
the 8 mean gaps of outcome 4 is lower with five seeds than with three. In the heterogeneous zoo the
H-score gap over 7 targets is +0.2010 [-0.0280, +0.4775], inconclusive. It still comes from
BloodMNIST (+0.8531) and EuroSAT (+0.6309); on the other five targets it lies between -0.1259 and
+0.0490. In the standard zoo the LogME gap over 6 targets is -0.1552 [-0.2667, -0.0394], below zero,
and the H-score gap -0.1423 [-0.2702, +0.0014], inconclusive; without BloodMNIST both are below
zero. Seed noise (5b). The test passed its check on simulated data with 5 seeds. None of the four
main vision tests has p below 0.05. In the heterogeneous zoo the H-score gap is +0.2010 where seed
noise alone gives +0.1719 on average, p 0.2914, and the LogME gap +0.2281 against +0.1710, p 0.1519.
So these gaps could be seed noise, which is not evidence that there is no gap: in the simulated
cases with 12 models and 5 seeds the test finds a gap at correlation 0.8 in 24.2% of repeats at R
0.6 and in 79.2% at R 0.9. With all 12 models but without BloodMNIST p is 0.8681 (H-score) and
0.6692 (LogME). In the standard zoo the gaps are negative and p is 1.0000 for both; the test only
asks whether a gap is larger than seed noise gives. The heterogeneous result of 5b is still
sensitive to one model. Without convnextv2_base.fcmae the gaps are +0.2513 (H-score) and +0.2892
(LogME) against +0.0633 and +0.0555 from seed noise, p 0.0005 for both. This row was planned, but
the model had been singled out in 14.14 after its result was seen, and the row does not replace the
main result. Its H-score gap comes from BloodMNIST (+1.0545) and EuroSAT (+0.8229); the other five
targets lie between -0.1636 and +0.0636. The row with reliable targets only is now the same as the
main row, because heterogeneous BloodMNIST is reliable with five seeds (R 0.6535, lower limit
0.2026); 5c goes from 6 to 7 heterogeneous targets for the same reason, so its values for three and
five seeds are not like for like. 13 of the 14 rankings are reliable; standard BloodMNIST is not (R
0.4928, lower limit -0.2112). New against old seeds. The median change per target lies between -0.12
and +0.07 test points. The mean change is +1.91 on CIFAR-100 and +0.40 on Aircraft, in both cases
because of convnextv2_base.fcmae, whose seeds are in the note above. Fixed rankings of the standard
zoo (4b, details). In rank correlation with the fine-tuned gold the order of Singh et al. is ahead
of H-score by +0.1000 [+0.0167, +0.1909] and of LogME by +0.1826 [+0.0273, +0.3659], both
inconclusive with three seeds. The ImageNet-1K top-1 ranking stays ahead of LogME (+0.1417 [+0.0697,
+0.2136]) and inconclusive against H-score (+0.0591 [-0.0454, +0.1727]). These are 4 comparisons
without a correction for their number. In regret the fixed rankings are not shown to be ahead: 0.35
points over 7 targets and 0.26 over the 6 on which the scores are defined, against 0.50 for H-score
and 0.15 for LogME there. In picks each fixed ranking finds the best model on 3 of these 6 targets,
H-score on 2 and LogME on 1. No paired test of regret or picks was made. The gaps of the two fixed
rankings, inconclusive with three seeds, are now below zero (-0.2291 [-0.3829, -0.0559] and -0.1199
[-0.1868, -0.0506])._

### 14.36 Our own NLP runs at the tuned rate, missing numbers and figure values (final tasks 1, 3, 4 and 5)

Task: Prof. Hazra (document "Paper B: Final Experiment Tasks Before Writing", received 2026-12-31),
Tasks 1, 3, 4 and 5: the seed-noise test of 14.28 on our own NLP runs at the tuned learning rate,
with a table per setting, the rule for collapsed runs and the frozen ranking; why the standard zoo
leaves out DTD; numbers that were missing or still on three seeds; and the values of the main
figure. Her rule, fixed before the run: "if H-score has p below 0.05 at the tuned rate, the NLP
claim also covers our own runs. If not, it covers only the published results. In both cases the
paper reports the 5e-5 result." Design: docs/paperB_final_tasks_design.md (commit f808afd),
committed before the scripts and tests (f596c0f), both on 2026-12-31, and before the run. Evidence
class: the tests at the tuned rate, on seeds 42, 1, 2 and without collapsed runs are pre-specified
follow-ups. Their runs and most of their gaps had been read (14.25 to 14.28), their p-values had not
been computed. The other tests repeat 14.28 and 14.35. The values of 4a and 4d are descriptive. The
row without BloodMNIST and EuroSAT was chosen after the results were read and is descriptive. Before
the design was committed the script's comparison with the record was tried on the recorded files,
and the test on simulated data; the design says so.

Runs: no new training. The tuned gold is the four-rate gold of 14.27 (5e-6, 1.5e-5, 5e-5, 1.5e-4):
for each setting, encoder and held-out seed the rate with the best mean validation accuracy on the
two other seeds, 3 seeds (42, 1, 2) in each of the 10 settings. Cluster job 13176613 (CPU, c0614,
2027-01-01, COMPLETED 0:0, 9 min 35 s) ran the three test files (14 passed) and then the analysis,
once. It first reproduces the recorded lines and stops if one differs; none did. 1c: a run is
collapsed if its validation accuracy after epoch 10 is at or below that of always predicting the
largest class of its validation rows. The rule was written in docs/paperB_b9_c4_nlp_design.md
(outcome 4, commit da06606, 2026-12-23) before the runs of that campaign. 1d: the frozen ranking is
the published one (Bassignana et al. 2022, table 2); we have no frozen readout of our own on this
benchmark.

Task 3, DTD in the standard zoo (no new analysis). DTD has 1,880 training images, fewer than the
2,048 features of resnet50, resnet101, resnet152 and inception_v3. Their H-score is then at its
largest possible value (the number of classes minus one, 46) whatever the model, and LogME has no
finite value for these four and for densenet201. A target on which a score is not defined for one
model is left out of the means of that score in that zoo. This rule was written on 2026-12-27
(docs/paperB_vision_extension_design.md, commit 5cfe1e3), before any run on DTD. Its condition
missed the four H-scores, because the measured rank was slightly lower than expected. Amendment 2
(2026-12-28, commit 2a7ee9b) therefore named the largest value itself. It was written after the
estimator scores of the new targets had been seen, and before any fine-tuned accuracy or gap of
them. The heterogeneous zoo has 768 or 1,024 features and keeps DTD. With both scores computed on
training plus validation images (3,760), DTD can be included: the five-seed mean gap over 7 targets
is then -0.1960 (H-score) and -0.2018 (LogME), p 1.0000 for both (14.35), against -0.1423 and
-0.1552 without DTD.

Files (md5): docs/paperB_final_tasks_design.md f1b5433bd120f5895931d41fbf847d29,
docs/paperB_seed_noise_and_checks_design.md 9315bc2d3355d072827d152c3278a0af,
docs/paperB_vision_extension_design.md bec1021f6dab82bc4758ef137861b6a3,
docs/paperB_vision_extension_amendment2.md 4e53398e420c6a846115c07cad39c7d5,
docs/paperB_b9_c4_nlp_design.md 35ca007b1b544d3b98ec78fb042f857d, analysis/paperB_final_tasks.py
3bd793e8da5d8ecbfd2bbfdd80863d95, analysis/paperB_seed_noise.py a9f254f845608d488ff4c9b55748032f,
tests/test_paperB_final_tasks.py 90b2841c107c66350512cbb53528836c, 7_final_tasks.md
d78d9962b56d730bb515d00d0213a78b, 7_final_tasks_tests.tsv 8ae3a28c435e7951e5f2dba1326b15d7,
7_final_tasks_settings.tsv d16824bd0c4cf95f978064155711c23f, 7_final_tasks_intervals.tsv
66a941bdc3619f3f96f80e333c3a1d31, 7_final_tasks_reliability.tsv 89c219cfb00871809631fb95da9e5c1c,
7_final_tasks_simulation.tsv 678b7f56c31be05ffefeea2c311b67e0. The data files are listed in the
report.

Recorded lines this concerns, quoted (section in brackets):

- (14.28) "| NLP | own runs at 5e-5 (14.25), 6 seeds | hscore | 10 | +0.1560 | +0.2064 | +0.3190 | 0.7651 |"
- (14.28) "| NLP | own runs at 5e-5 (14.25), 6 seeds | logme | 10 | +0.1512 | +0.1999 | +0.3131 | 0.7631 |"
- (14.35) "| 5 | standard zoo | DTD scored on training and validation images | hscore | 7 | -0.1960 | +0.0537 | +0.1218 | 1.0000 |"
- (14.35) "| 5 | standard zoo | DTD scored on training and validation images | logme | 7 | -0.2018 | +0.0341 | +0.1035 | 1.0000 |"

Report, its title replaced by this heading and its headings lowered two levels; otherwise verbatim:

Design docs/paperB_final_tasks_design.md f1b5433bd120f5895931d41fbf847d29. Script md5 3bd793e8da5d8ecbfd2bbfdd80863d95. Evidence class: the rows "all targets" are recorded in 14.28 and 14.35 and printed again, except those at the tuned rate. The tests at the tuned rate and the other rows of Task 1a were fixed after the recorded gaps were read and before any of their p-values was computed.

Inputs: kt_nlp.md 1f153d00a611a1ae7a7952841c7320b0, 6_vision_five_seeds.md 96afdc9f3f8562877c7e93886e0aa1c2, 6_vision_five_seeds_gold.tsv 5c3deec2eef0897abb8af9b0529a954c, lower_edge_nlp.md b3adb7b5fdcedba7b15980f7975aecff, nlp_lr_sweep_values.tsv 5378abdb25a8c498b45492f9e25b5e51, lower_edge_nlp_values.tsv 28c8d312896ecf3838ab0b83b9d7f0b4, c6x_frozen_hetero_aircraft.tsv d7315f264e81c6f7e680f75aca60577b, c6x_frozen_hetero_dermamnist_c.tsv bf99f818f19a7991a06b0b1281759a06, c6x_frozen_hetero_dtd.tsv 6b6abf8052a97bf0c7c2f154b492decb, c6x_frozen_standard_aircraft.tsv 82745e9717ff262023835fed5214a720, c6x_frozen_standard_dermamnist_c.tsv 48de9c8af21d171a433294fa482ef7a7, c6x_frozen_standard_dtd.tsv 9aa280757bcf29dec8edeb325b31cfa1, executions.tsv 92a3e5250b50727f911fe6f09d4b225b, task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e, bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d, tg1_layerdiag7_kt_algebra2005.jsonl ecbbf30f57b56f161db30f9c821d8a8f, tg1_layerdiag7_kt_algebra2006.jsonl d8cfac6ef74cdf7d0490dff70d263e94, tg1_layerdiag7_kt_assist2009.jsonl 0a61fd7bc75c508e7dceb64ba404457c, tg1_layerdiag7_kt_assist2017.jsonl 3c9c8916de6c7d903b4d4cec7cb5b668, tg1_layerdiag7_kt_bridge2006.jsonl 8cc27fea6b99bced665e313fc9515a16, tg1_layerdiag7_kt_ednet.jsonl 20320c12174d9dc7e90f707665518caf, tg1_layerdiag7_kt_junyi.jsonl 29bb71a86174307385c52fbf50bbcefd, frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6, frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9, frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6, frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246, frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da, frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5, frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3.

Reproduced before the new tests: 33 lines of 14.28 (tests and reliability), 22 of 14.35 (tests, reliability, mean gaps), 4 gap intervals and 20 agreement values of 14.27.

#### Simulated check: 7 models, 10 settings, 6 and 3 seeds

Simulated data only. 500 repeats, 2000 fake draws, share with p below 0.05.

| size | seeds | correlation of true and frozen quality | R | p below 0.05 |
|---|---|---|---|---|
| NLP, own runs at 5e-5 | 6 | 1.0 | 0.3 | 0.8% |
| NLP, own runs at 5e-5 | 6 | 1.0 | 0.6 | 0.2% |
| NLP, own runs at 5e-5 | 6 | 1.0 | 0.9 | 1.4% |
| NLP, own runs at 5e-5 | 6 | 0.8 | 0.3 | 4.8% |
| NLP, own runs at 5e-5 | 6 | 0.8 | 0.6 | 9.8% |
| NLP, own runs at 5e-5 | 6 | 0.8 | 0.9 | 57.6% |
| NLP, own runs at 5e-5 | 6 | 0.5 | 0.3 | 22.0% |
| NLP, own runs at 5e-5 | 6 | 0.5 | 0.6 | 54.8% |
| NLP, own runs at 5e-5 | 6 | 0.5 | 0.9 | 96.6% |
| NLP, own runs at the tuned rate | 3 | 1.0 | 0.3 | 2.0% |
| NLP, own runs at the tuned rate | 3 | 1.0 | 0.6 | 1.6% |
| NLP, own runs at the tuned rate | 3 | 1.0 | 0.9 | 1.0% |
| NLP, own runs at the tuned rate | 3 | 0.8 | 0.3 | 6.4% |
| NLP, own runs at the tuned rate | 3 | 0.8 | 0.6 | 13.4% |
| NLP, own runs at the tuned rate | 3 | 0.8 | 0.9 | 62.8% |
| NLP, own runs at the tuned rate | 3 | 0.5 | 0.3 | 29.0% |
| NLP, own runs at the tuned rate | 3 | 0.5 | 0.6 | 53.8% |
| NLP, own runs at the tuned rate | 3 | 0.5 | 0.9 | 97.2% |

Simulated check: pass (at most 7% without a shift, at least 80% at correlation 0.5 and R 0.9).

#### Task 1a: the seed-noise test on our own NLP runs

Seeds per setting: 3 (42, 1, 2) at the tuned rate, 6 at 5e-5; the published results have 5. Only the rows "all targets" are main results.

| setting | version | estimator | targets | gap | mean fake gap | 95% point of fake gaps | p | lowest fake gap |
|---|---|---|---|---|---|---|---|---|
| NLP | all targets | hscore | 10 | +0.4583 | +0.0469 | +0.1083 | 0.0005 | -0.0440 |
| NLP | all targets | logme | 10 | +0.4440 | +0.0649 | +0.1345 | 0.0005 | -0.0595 |
| NLP, own runs at 5e-5 | all targets | hscore | 10 | +0.1560 | +0.2064 | +0.3190 | 0.7651 | +0.0190 |
| NLP, own runs at 5e-5 | all targets | logme | 10 | +0.1512 | +0.1999 | +0.3131 | 0.7631 | +0.0143 |
| NLP, own runs at the tuned rate | all targets | hscore | 10 | +0.2702 | +0.0431 | +0.0929 | 0.0005 | -0.0238 |
| NLP, own runs at the tuned rate | all targets | logme | 10 | +0.2786 | +0.0356 | +0.0833 | 0.0005 | -0.0345 |
| NLP, own runs at the tuned rate | reliable settings only | hscore | 10 | +0.2702 | +0.0431 | +0.0929 | 0.0005 | -0.0238 |
| NLP, own runs at the tuned rate | reliable settings only | logme | 10 | +0.2786 | +0.0356 | +0.0833 | 0.0005 | -0.0345 |
| NLP, own runs at the tuned rate | one rate per encoder, chosen in sample | hscore | 10 | +0.2452 | +0.0464 | +0.0977 | 0.0005 | -0.0262 |
| NLP, own runs at the tuned rate | one rate per encoder, chosen in sample | logme | 10 | +0.2810 | +0.0371 | +0.0858 | 0.0005 | -0.0548 |
| NLP, own runs at the tuned rate | three rates, without 5e-6 (14.25) | hscore | 10 | +0.3000 | +0.0591 | +0.1119 | 0.0005 | -0.0167 |
| NLP, own runs at the tuned rate | three rates, without 5e-6 (14.25) | logme | 10 | +0.3071 | +0.0475 | +0.1000 | 0.0005 | -0.0417 |
| NLP, own runs at 5e-5 | seeds 42, 1, 2 only | hscore | 10 | +0.2988 | +0.1069 | +0.1905 | 0.0005 | -0.0262 |
| NLP, own runs at 5e-5 | seeds 42, 1, 2 only | logme | 10 | +0.2500 | +0.1002 | +0.1810 | 0.0025 | -0.0274 |
| NLP, own runs at 5e-5 | without collapsed runs | hscore | 10 | +0.2095 | +0.0612 | +0.1190 | 0.0005 | -0.0286 |
| NLP, own runs at 5e-5 | without collapsed runs | logme | 10 | +0.2583 | +0.0563 | +0.1107 | 0.0005 | -0.0369 |

Rule (H-score, tuned rate, all 10 settings, p below 0.05): p = 0.0005, so the NLP claim also covers our own runs. The gap is larger than seed noise alone would give.

Chosen rates (setting, encoder, held-out seed): 5e-6 47, 1.5e-5 134, 5e-5 29, 1.5e-4 0 (of 210).

#### Task 1b: per setting

| setting | published gap, H-score | LogME | gap at 5e-5, H-score | LogME | gap at the tuned rate, H-score | LogME | agreement with the published fine-tuned ranking, 5e-5 | tuned | collapsed runs, 5e-5 | tuned |
|---|---|---|---|---|---|---|---|---|---|---|
| agnews cls | +0.8214 | +0.5000 | +0.2381 | +0.2500 | +0.0833 | +0.0714 | +0.2143 | -0.1429 | 0 of 42 | 0 of 21 |
| agnews mean | +0.7857 | +0.6071 | -0.0119 | +0.0238 | +0.0952 | +0.1310 | +0.0714 | -0.1429 | 0 of 42 | 0 of 21 |
| airline cls | +0.0714 | +0.0714 | +0.0714 | +0.0714 | +0.0714 | +0.0714 | +0.8214 | +1.0000 | 0 of 42 | 0 of 21 |
| airline mean | +0.0714 | +0.0714 | +0.0000 | +0.0000 | +0.0357 | +0.0357 | +0.9643 | +0.9286 | 0 of 42 | 0 of 21 |
| mnli cls | +0.9643 | +1.0714 | +0.2857 | +0.2857 | +0.7143 | +0.7857 | +0.6071 | +0.8929 | 2 of 42 | 0 of 21 |
| mnli mean | +0.0357 | +0.0238 | +0.0000 | -0.0119 | -0.0714 | -0.0833 | +0.9643 | +0.9286 | 0 of 42 | 0 of 21 |
| qnli cls | +0.6786 | +0.7262 | +0.6071 | +0.6667 | +0.3929 | +0.4286 | +0.7857 | +0.9286 | 0 of 42 | 0 of 21 |
| qnli mean | +0.3690 | +0.4405 | +0.4048 | +0.4762 | +0.6310 | +0.7381 | +0.9286 | +0.8214 | 0 of 42 | 0 of 21 |
| rte cls | +0.0714 | +0.7857 | +0.0000 | -0.2857 | -0.0357 | +0.5714 | +0.0000 | +0.6786 | 4 of 42 | 0 of 21 |
| rte mean | +0.7143 | +0.1429 | -0.0357 | +0.0357 | +0.7857 | +0.0357 | +0.6786 | +0.9643 | 2 of 42 | 0 of 21 |
| mean | +0.4583 | +0.4440 | +0.1560 | +0.1512 | +0.2702 | +0.2786 | +0.6036 | +0.6857 | 8 of 420 | 0 of 210 |

#### Task 1c: collapsed runs

Rule: validation accuracy after epoch 10 at or below the accuracy of always predicting the largest class of the validation rows. Written in docs/paperB_b9_c4_nlp_design.md, outcome 4, before the runs.

| rate | collapsed | nearest other run above the line (points) |
|---|---|---|
| 5e-6 | 0 of 210 | 3.25 |
| 1.5e-5 | 0 of 210 | 5.78 |
| 5e-5 | 8 of 420 | 2.89 |
| 1.5e-4 | 144 of 210 | 0.36 |

At 5e-5: twitter-roberta-base on mnli cls, seed 5; roberta-base on mnli cls, seed 3; twitter-roberta-base on rte cls, seed 4; roberta-base on rte cls, seed 1; roberta-base on rte cls, seed 3; roberta-base on rte cls, seed 42; twitter-roberta-base on rte mean, seed 3; roberta-base on rte mean, seed 3.

Side check, 5e-5 without these runs: the row "without collapsed runs" of Task 1a.

#### Task 1d: frozen ranking

Our own runs use the published frozen means (configs/task4/bassignana2022_table2.tsv).

#### Tasks 4a, 4d and 4e: intervals

95% cluster bootstrap over the targets, for NLP over the 5 tasks (20,000 resamples). An interval that spans zero is inconclusive. rho_frozen and rho_tuned: mean Spearman correlation with the frozen and the fine-tuned ranking. The row without BloodMNIST and EuroSAT was chosen after the results were read and is descriptive.

| setting | version | quantity | estimator | settings or targets | value [95% interval]; leave-one-group-out range |
|---|---|---|---|---|---|
| NLP, own runs at 5e-5 | all targets | gap | hscore | 10 | +0.1560 [+0.0298, +0.3393]; +0.0685 to +0.1994 |
| NLP, own runs at 5e-5 | all targets | gap | logme | 10 | +0.1512 [-0.0202, +0.3774]; +0.0461 to +0.2202 |
| NLP, own runs at the tuned rate | all targets | gap | hscore | 10 | +0.2702 [+0.1214, +0.4190]; +0.2098 to +0.3244 |
| NLP, own runs at the tuned rate | all targets | gap | logme | 10 | +0.2786 [+0.1226, +0.4405]; +0.2024 to +0.3348 |
| standard zoo | all targets | gap | hscore | 6 | -0.1423 [-0.2702, +0.0014]; -0.2053 to -0.1016 |
| standard zoo | all targets | gap | logme | 6 | -0.1552 [-0.2667, -0.0394]; -0.1972 to -0.1171 |
| standard zoo | all targets | rho_frozen | hscore | 6 | +0.4693 [+0.2939, +0.6185]; +0.4086 to +0.5432 |
| standard zoo | all targets | rho_frozen | logme | 6 | +0.3738 [+0.1742, +0.5695]; +0.3141 to +0.4359 |
| standard zoo | all targets | rho_tuned | hscore | 6 | +0.6116 [+0.4601, +0.7601]; +0.5703 to +0.6648 |
| standard zoo | all targets | rho_tuned | logme | 6 | +0.5290 [+0.3201, +0.7139]; +0.4657 to +0.6185 |
| heterogeneous zoo | all targets | gap | hscore | 7 | +0.2010 [-0.0280, +0.4775]; +0.0923 to +0.2555 |
| heterogeneous zoo | all targets | gap | logme | 7 | +0.2281 [-0.0030, +0.4909]; +0.1298 to +0.2801 |
| heterogeneous zoo | all targets | rho_frozen | hscore | 7 | +0.8152 [+0.7073, +0.9001]; +0.7949 to +0.8625 |
| heterogeneous zoo | all targets | rho_frozen | logme | 7 | +0.8541 [+0.7642, +0.9201]; +0.8403 to +0.8951 |
| heterogeneous zoo | all targets | rho_tuned | hscore | 7 | +0.6142 [+0.3794, +0.8222]; +0.5685 to +0.7025 |
| heterogeneous zoo | all targets | rho_tuned | logme | 7 | +0.6260 [+0.3716, +0.8591]; +0.5718 to +0.7110 |
| heterogeneous zoo | without BloodMNIST and EuroSAT | gap | hscore | 5 | -0.0154 [-0.0727, +0.0322]; -0.0315 to +0.0122 |
| heterogeneous zoo | without BloodMNIST and EuroSAT | gap | logme | 5 | +0.0182 [-0.0503, +0.1049]; -0.0175 to +0.0437 |

#### Tasks 4b, 4c and 5: every setting of the figure

| setting | version | estimator | targets | gap | mean fake gap | 95% point of fake gaps | p | lowest fake gap |
|---|---|---|---|---|---|---|---|---|
| knowledge tracing | all targets | hscore | 7 | +0.2806 | +0.0697 | +0.1241 | 0.0005 | -0.0136 |
| knowledge tracing | all targets | logme | 7 | +0.2806 | +0.0708 | +0.1293 | 0.0005 | -0.0221 |
| NLP | all targets | hscore | 10 | +0.4583 | +0.0469 | +0.1083 | 0.0005 | -0.0440 |
| NLP | all targets | logme | 10 | +0.4440 | +0.0649 | +0.1345 | 0.0005 | -0.0595 |
| NLP, own runs at 5e-5 | all targets | hscore | 10 | +0.1560 | +0.2064 | +0.3190 | 0.7651 | +0.0190 |
| NLP, own runs at 5e-5 | all targets | logme | 10 | +0.1512 | +0.1999 | +0.3131 | 0.7631 | +0.0143 |
| NLP, own runs at the tuned rate | all targets | hscore | 10 | +0.2702 | +0.0431 | +0.0929 | 0.0005 | -0.0238 |
| NLP, own runs at the tuned rate | all targets | logme | 10 | +0.2786 | +0.0356 | +0.0833 | 0.0005 | -0.0345 |
| standard zoo | all targets | hscore | 6 | -0.1423 | +0.0483 | +0.1224 | 1.0000 | -0.0822 |
| standard zoo | all targets | logme | 6 | -0.1552 | +0.0267 | +0.1026 | 1.0000 | -0.1398 |
| heterogeneous zoo | all targets | hscore | 7 | +0.2010 | +0.1719 | +0.2677 | 0.2914 | +0.0010 |
| heterogeneous zoo | all targets | logme | 7 | +0.2281 | +0.1710 | +0.2638 | 0.1519 | +0.0250 |

The gap is above the 95% point exactly when p is below 0.05: 22 of 22 rows.

#### Task 4f: reliability of the fine-tuned ranking

Reliable: R at least 0.5 and the lower limit above 0. nan: the score is not defined on that target. In rows without collapsed runs the seeds are the harmonic mean over the encoders.

| setting | target | models | seeds | R [95% limits] | reliable | gap, H-score | gap, LogME |
|---|---|---|---|---|---|---|---|
| knowledge tracing | assist2017 | 7 | 6 | 0.9977 [0.9933, 0.9995] | yes | +0.6786 | +0.6786 |
| knowledge tracing | ednet | 7 | 6 | 0.9867 [0.9619, 0.9974] | yes | +0.3810 | +0.3333 |
| knowledge tracing | junyi | 7 | 6 | 0.9925 [0.9786, 0.9985] | yes | +0.1310 | +0.2381 |
| knowledge tracing | algebra2005 | 7 | 6 | 0.9391 [0.8254, 0.9880] | yes | +0.2738 | +0.1310 |
| knowledge tracing | bridge2006 | 7 | 6 | 0.9781 [0.9374, 0.9957] | yes | -0.0238 | -0.0238 |
| knowledge tracing | assist2009 | 7 | 6 | 0.8251 [0.4985, 0.9655] | yes | +0.2976 | +0.3214 |
| knowledge tracing | algebra2006 | 7 | 6 | 0.9858 [0.9593, 0.9972] | yes | +0.2262 | +0.2857 |
| NLP | agnews cls | 7 | 5 | 0.8664 [0.6122, 0.9737] | yes | +0.8214 | +0.5000 |
| NLP | agnews mean | 7 | 5 | 0.7761 [0.3500, 0.9559] | yes | +0.7857 | +0.6071 |
| NLP | airline cls | 7 | 5 | 0.9542 [0.8669, 0.9910] | yes | +0.0714 | +0.0714 |
| NLP | airline mean | 7 | 5 | 0.9231 [0.7769, 0.9849] | yes | +0.0714 | +0.0714 |
| NLP | mnli cls | 7 | 5 | 0.9984 [0.9954, 0.9997] | yes | +0.9643 | +1.0714 |
| NLP | mnli mean | 7 | 5 | 0.8352 [0.5218, 0.9676] | yes | +0.0357 | +0.0238 |
| NLP | qnli cls | 7 | 5 | 0.9925 [0.9782, 0.9985] | yes | +0.6786 | +0.7262 |
| NLP | qnli mean | 7 | 5 | 0.9974 [0.9925, 0.9995] | yes | +0.3690 | +0.4405 |
| NLP | rte cls | 7 | 5 | 0.6198 [-0.1037, 0.9252] | no | +0.0714 | +0.7857 |
| NLP | rte mean | 7 | 5 | 0.9300 [0.7967, 0.9862] | yes | +0.7143 | +0.1429 |
| NLP, own runs at 5e-5 | agnews cls | 7 | 6 | 0.8923 [0.6913, 0.9787] | yes | +0.2381 | +0.2500 |
| NLP, own runs at 5e-5 | agnews mean | 7 | 6 | 0.9557 [0.8729, 0.9912] | yes | -0.0119 | +0.0238 |
| NLP, own runs at 5e-5 | airline cls | 7 | 6 | 0.9543 [0.8690, 0.9910] | yes | +0.0714 | +0.0714 |
| NLP, own runs at 5e-5 | airline mean | 7 | 6 | 0.9462 [0.8458, 0.9894] | yes | +0.0000 | +0.0000 |
| NLP, own runs at 5e-5 | mnli cls | 7 | 6 | -2.8471 [-10.0286, 0.2405] | no | +0.2857 | +0.2857 |
| NLP, own runs at 5e-5 | mnli mean | 7 | 6 | 0.9941 [0.9831, 0.9988] | yes | +0.0000 | -0.0119 |
| NLP, own runs at 5e-5 | qnli cls | 7 | 6 | 0.9205 [0.7720, 0.9843] | yes | +0.6071 | +0.6667 |
| NLP, own runs at 5e-5 | qnli mean | 7 | 6 | 0.9647 [0.8989, 0.9930] | yes | +0.4048 | +0.4762 |
| NLP, own runs at 5e-5 | rte cls | 7 | 6 | 0.4980 [-0.4392, 0.9009] | no | +0.0000 | -0.2857 |
| NLP, own runs at 5e-5 | rte mean | 7 | 6 | 0.1838 [-1.3397, 0.8389] | no | -0.0357 | +0.0357 |
| NLP, own runs at the tuned rate | agnews cls | 7 | 3 | 0.9059 [0.6491, 0.9825] | yes | +0.0833 | +0.0714 |
| NLP, own runs at the tuned rate | agnews mean | 7 | 3 | 0.9699 [0.8879, 0.9944] | yes | +0.0952 | +0.1310 |
| NLP, own runs at the tuned rate | airline cls | 7 | 3 | 0.9592 [0.8480, 0.9924] | yes | +0.0714 | +0.0714 |
| NLP, own runs at the tuned rate | airline mean | 7 | 3 | 0.9733 [0.9006, 0.9950] | yes | +0.0357 | +0.0357 |
| NLP, own runs at the tuned rate | mnli cls | 7 | 3 | 0.9936 [0.9760, 0.9988] | yes | +0.7143 | +0.7857 |
| NLP, own runs at the tuned rate | mnli mean | 7 | 3 | 0.9899 [0.9622, 0.9981] | yes | -0.0714 | -0.0833 |
| NLP, own runs at the tuned rate | qnli cls | 7 | 3 | 0.9617 [0.8574, 0.9929] | yes | +0.3929 | +0.4286 |
| NLP, own runs at the tuned rate | qnli mean | 7 | 3 | 0.9473 [0.8034, 0.9902] | yes | +0.6310 | +0.7381 |
| NLP, own runs at the tuned rate | rte cls | 7 | 3 | 0.9610 [0.8546, 0.9927] | yes | -0.0357 | +0.5714 |
| NLP, own runs at the tuned rate | rte mean | 7 | 3 | 0.9174 [0.6922, 0.9846] | yes | +0.7857 | +0.0357 |
| standard zoo | cifar100 | 11 | 5 | 0.9968 [0.9923, 0.9990] | yes | -0.3455 | -0.2455 |
| standard zoo | pets | 11 | 5 | 0.9916 [0.9800, 0.9974] | yes | -0.0091 | -0.1727 |
| standard zoo | eurosat | 11 | 5 | 0.9491 [0.8783, 0.9843] | yes | -0.2578 | -0.2221 |
| standard zoo | bloodmnist | 11 | 5 | 0.4928 [-0.2112, 0.8442] | no | +0.1727 | +0.0000 |
| standard zoo | dermamnist_c | 11 | 5 | 0.8388 [0.6150, 0.9505] | yes | -0.1595 | +0.0547 |
| standard zoo | aircraft | 11 | 5 | 0.9841 [0.9621, 0.9951] | yes | -0.2545 | -0.3455 |
| standard zoo | dtd | 11 | 5 | 0.9700 [0.9283, 0.9908] | yes | nan | nan |
| heterogeneous zoo | cifar100 | 12 | 5 | 0.8103 [0.5633, 0.9377] | yes | +0.0280 | -0.0280 |
| heterogeneous zoo | pets | 12 | 5 | 0.9911 [0.9795, 0.9971] | yes | +0.0490 | +0.0699 |
| heterogeneous zoo | eurosat | 12 | 5 | 0.8102 [0.5632, 0.9377] | yes | +0.6309 | +0.6878 |
| heterogeneous zoo | bloodmnist | 12 | 5 | 0.6535 [0.2026, 0.8862] | yes | +0.8531 | +0.8182 |
| heterogeneous zoo | dermamnist_c | 12 | 5 | 0.9221 [0.8207, 0.9744] | yes | -0.1259 | -0.0280 |
| heterogeneous zoo | aircraft | 12 | 5 | 0.9784 [0.9503, 0.9929] | yes | +0.0070 | +0.1608 |
| heterogeneous zoo | dtd | 12 | 5 | 0.9954 [0.9894, 0.9985] | yes | -0.0350 | -0.0839 |
| NLP, own runs at 5e-5, without collapsed runs | agnews cls | 7 | 6 | 0.8923 [0.6913, 0.9787] | yes | +0.2381 | +0.2500 |
| NLP, own runs at 5e-5, without collapsed runs | agnews mean | 7 | 6 | 0.9557 [0.8729, 0.9912] | yes | -0.0119 | +0.0238 |
| NLP, own runs at 5e-5, without collapsed runs | airline cls | 7 | 6 | 0.9543 [0.8690, 0.9910] | yes | +0.0714 | +0.0714 |
| NLP, own runs at 5e-5, without collapsed runs | airline mean | 7 | 6 | 0.9462 [0.8458, 0.9894] | yes | +0.0000 | +0.0000 |
| NLP, own runs at 5e-5, without collapsed runs | mnli cls | 7 | 5.68 | 0.9879 [0.9648, 0.9976] | yes | +0.7143 | +0.7857 |
| NLP, own runs at 5e-5, without collapsed runs | mnli mean | 7 | 6 | 0.9941 [0.9831, 0.9988] | yes | +0.0000 | -0.0119 |
| NLP, own runs at 5e-5, without collapsed runs | qnli cls | 7 | 6 | 0.9205 [0.7720, 0.9843] | yes | +0.6071 | +0.6667 |
| NLP, own runs at 5e-5, without collapsed runs | qnli mean | 7 | 6 | 0.9647 [0.8989, 0.9930] | yes | +0.4048 | +0.4762 |
| NLP, own runs at 5e-5, without collapsed runs | rte cls | 7 | 5.12 | 0.9134 [0.7448, 0.9830] | yes | -0.3214 | +0.1786 |
| NLP, own runs at 5e-5, without collapsed runs | rte mean | 7 | 5.68 | 0.8806 [0.6533, 0.9765] | yes | +0.3929 | +0.1429 |

Tables (md5): 7_final_tasks_tests.tsv 8ae3a28c435e7951e5f2dba1326b15d7, 7_final_tasks_settings.tsv d16824bd0c4cf95f978064155711c23f, 7_final_tasks_intervals.tsv 66a941bdc3619f3f96f80e333c3a1d31, 7_final_tasks_reliability.tsv 89c219cfb00871809631fb95da9e5c1c, 7_final_tasks_simulation.tsv 678b7f56c31be05ffefeea2c311b67e0.

Definitions: the rate choice is picks(), the collapse rule load_runs(), the means without collapsed
runs unbalanced(), the lowest fake gap fake_gaps() and the comparison with the record reproduce() of
analysis/paperB_final_tasks.py (lines 78, 55, 92, 121 and 187); the fake accuracies are fake_means()
and the p-value is in noise_test() of analysis/paperB_seed_noise.py (lines 113 and 126). p is (1 +
the number of fake gaps at or above the real one) / 2,001. Recomputed with separate code: the 12
gaps of our own runs (equal), their fake means, 95% points and p-values with another random seed and
20,000 draws (each p on the same side of 0.05), the number of collapsed runs per rate (equal), and
the 18 values of the interval table with their leave-one-group-out ranges (equal; interval ends
within 0.012, with zero inside or outside as reported). Not recomputed: the simulated check and R
per target. How the result enters Paper B is Prof. Hazra's decision.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.36 | tests at the tuned rate, on seeds 42, 1, 2 and without collapsed runs | pre-specified follow-up (design committed before the code and the run; after the runs and most gaps were read) | yes | "and without collapsed runs are pre-specified" |
| 14.36 | heterogeneous gap without BloodMNIST and EuroSAT | descriptive (row chosen after the results were read) | no | "chosen after the results were read and is descriptive. Before" |

_Read: her rule is met. On our own NLP runs at the tuned rate the mean H-score gap over the 10
settings is +0.2702; seed noise alone gives +0.0431 on average and +0.0929 at the 95% point, p
0.0005. For LogME the gap is +0.2786 against +0.0356 and +0.0833, p 0.0005. This is the smallest
p-value the test can give. All 10 settings are reliable at the tuned rate (R from 0.9059 to 0.9936),
so the second check, reliable settings only, is the same row. The test passed its check on simulated
data: without a shift p is below 0.05 in at most 2.0% of repeats, and at correlation 0.5 and R 0.9
in 97.2% with 3 seeds; that simulation has no rate choice in it. The 5e-5 result stands beside it:
+0.1560 against +0.2064 with 6 seeds, p 0.7651. Why the two differ. At 5e-5 the result depends on
which seeds are used and on the collapsed runs. On the three seeds of the tuned gold (42, 1, 2) the
H-score gap is +0.2988 against +0.1069, p 0.0005 (LogME p 0.0025). With all 6 seeds but without the
8 collapsed runs of 420 it is +0.2095 against +0.0612, p 0.0005 for both scores. These 8 runs are 5
of roberta-base and 3 of twitter-roberta-base; the first of these two side rows still holds 2 of
them. They lie in mnli cls, rte cls and rte mean, the 3 settings that are not reliable at 5e-5 (R
-2.8471, 0.4980 and 0.1838); without them R is 0.9879, 0.9134 and 0.8806. Both are side checks:
leaving out runs after training changes what is measured, and the recorded row with all runs stays
the 5e-5 result. Collapsed runs also break the assumption of the test that the noise is equal for
every encoder. At the tuned rate no run used is collapsed. No run collapsed at the two lower rates,
and the two encoders with collapsed runs never get 5e-5 in the tuned gold (14.27). So collapse is
itself linked to the rate, and these checks do not separate the two. At 5e-5 the nearest other run
is 2.89 points above the line, so a slightly looser rule gives the same 8 runs; at 1.5e-4, a rate
never chosen, 144 of 210 runs collapsed. Per setting (1b). The mean at the tuned rate comes from a
few settings. For H-score it is large in 4 of 10 (rte mean +0.7857, mnli cls +0.7143, qnli mean
+0.6310, qnli cls +0.3929) and between -0.0714 and +0.0952 in the other 6. For LogME the 4 large
ones are mnli cls +0.7857, qnli mean +0.7381, rte cls +0.5714 and qnli cls +0.4286, so on rte the
two scores disagree about the pooling. Our fine-tuned ranking agrees with the published one at
+0.6857 on average at the tuned rate and +0.6036 at 5e-5, but at -0.1429 in both agnews settings at
the tuned rate. The large published gaps there (H-score +0.8214 and +0.7857) are +0.0833 and +0.0952
in our runs at the tuned rate. Intervals over the 5 tasks (4a). At the tuned rate both are above
zero: +0.2702 [+0.1214, +0.4190] for H-score and +0.2786 [+0.1226, +0.4405] for LogME. At 5e-5
H-score is above zero (+0.1560 [+0.0298, +0.3393]) and LogME inconclusive (+0.1512 [-0.0202,
+0.3774]). An interval above zero does not contradict p 0.7651: the interval is about variation
between tasks, while seed noise alone already moves the mean gap above zero, which only the test
takes into account. Vision with five seeds (4b to 4e). Mean correlation with the frozen and with the
fine-tuned ranking: standard zoo, H-score +0.4693 and +0.6116, LogME +0.3738 and +0.5290;
heterogeneous zoo, H-score +0.8152 and +0.6142, LogME +0.8541 and +0.6260. Without BloodMNIST and
EuroSAT the heterogeneous gap is -0.0154 [-0.0727, +0.0322] for H-score and +0.0182 [-0.0503,
+0.1049] for LogME, both inconclusive. Figure (5). In 22 of 22 rows the gap is above the 95% point
exactly when p is below 0.05. Limits. The 10 settings come from 5 tasks, the cls and mean settings
of a task share their data, and the test treats them as independent. On rte and airline every seed
scores the same validation rows, so in these 4 of the 10 settings, among them the one with the
largest H-score gap (rte mean), the rate is chosen and scored on the same rows. The tuned row has 3
seeds and the 5e-5 row 6. Choosing the rate adds noise that the test sees only through the
residuals; with one rate per encoder for all seeds, chosen in sample, p is also 0.0005. The frozen
ranking is the published one, so a difference between the published setup and ours is part of the
gap._

### 14.37 LP-FT on the remaining DTD cases (final task 2)

Task: Prof. Hazra (document "Paper B: Final Experiment Tasks Before Writing", received 2026-12-31),
Task 2: LP-FT, fine-tuning that starts from the trained linear head, for the 8 DTD cases below their
frozen reference that 14.34 left out because of its cap of 30 runs, with the same recipe and 3
seeds; the count over these 8 and over all 19; and the number of cases below the reference with five
seeds. Design: docs/paperB_final_tasks_design.md (commit f808afd), committed before the scripts
(f596c0f), both on 2026-12-31, and before the runs. Evidence class: pre-specified follow-up, after
the fine-tuned results and the 11 earlier cases had been read.

Runs: 24 (8 models, seeds 42, 1, 2) in two GPU jobs on d1017, each sent once: 13176614 (5 models of
the heterogeneous zoo, 24 min 47 s) and 13176615 (3 densenets of the standard zoo, 17 min 21 s).
Report: 13177825. All three COMPLETED 0:0 on 2027-01-01, no non-finite loss. The three densenets
failed the start check in 16-bit precision, before any training step: start accuracy 2.13 on the
validation images, which is chance level for 47 classes, against references of 67.98 (densenet121),
69.57 (densenet201) and 70.85 (densenet169). As the design says, all their seeds then ran in float32
and started at exactly these references. In 14.34 the same failure of densenet121 on Pets came from
weights of the frozen readout above the largest float16 value; whether this is the cause here was
not checked.

Files (md5): docs/paperB_final_tasks_design.md f1b5433bd120f5895931d41fbf847d29,
analysis/paperB_lpft_dtd.py b1cbd87091266e2cfae80ac2f89e926d, analysis/paperB_vision_adapt.py
4487b961033c3143bb9cc76265afb9d4, scripts/c6x_adapt_dtd.py 575bf9aab2305b64a48cf5a5dcc46f34,
scripts/c6x_adapt.py e84eb59d3cf870967cfec7203cdb0837, scripts/c6x_adapt_fp32.py
56038d937e6a5664bbe21ba57ceae6de, tests/test_paperB_lpft_dtd.py 3edd729fd3489f0aea2697cf69cd6002,
tests/test_c6x_adapt_dtd.py f8be8e1b684bed67450516a8fcfaf745, 8_lpft_dtd.md
33cd4c489ebc607e72e32a25c6fbb8dd, 8_lpft_dtd.tsv 4e5a9dc961c7d1023ea1de2e409bf5e0. The data files
are listed in the report.

Report, its title replaced by this heading and its headings lowered two levels; otherwise verbatim:

Design docs/paperB_final_tasks_design.md f1b5433bd120f5895931d41fbf847d29. Script md5 b1cbd87091266e2cfae80ac2f89e926d. Evidence class: pre-specified follow-up, fixed after the fine-tuned results and the 11 earlier LP-FT cases were read.

Inputs: vision_extension_gold.tsv 07ecaa327e1340033894ead822caf5d1, paperB_c6_vision_gold.tsv b5bdd82cc27c71dd81628bf9d213e63d, 3_adaptation_3a.tsv 50815e1a34bb386f9c0a609df4d222d0, 6_vision_five_seeds_gold.tsv 5c3deec2eef0897abb8af9b0529a954c, c6x_frozen_standard_dtd.tsv 9aa280757bcf29dec8edeb325b31cfa1, c6x_frozen_hetero_dtd.tsv 6b6abf8052a97bf0c7c2f154b492decb. New runs: 24; every accuracy recomputed from the saved predictions.

#### LP-FT on the 8 remaining DTD cases

LP-FT reaches the reference on 2 of 8 DTD cases, on 5 of the 11 earlier cases, and on 7 of all 19. Compared as numbers of correct images over 3 seeds. Test accuracy in points. Normal fine-tuning stays the main result.

| zoo | target | model | rate | reference | fine-tuned | LP-FT | reaches the reference | precision | non-finite losses |
|---|---|---|---|---|---|---|---|---|---|
| hetero | dtd | vit_base_patch16_224.dino | 0.0001 | 75.90 | 73.23 | 75.04 | no | 16-bit | 0 |
| hetero | dtd | vit_base_patch16_224.augreg_in21k_ft_in1k | 0.0001 | 78.94 | 77.57 | 79.31 | yes | 16-bit | 0 |
| hetero | dtd | vit_base_patch16_clip_224.laion2b | 3e-05 | 81.91 | 80.69 | 82.91 | yes | 16-bit | 0 |
| standard | dtd | densenet121 | 0.0003 | 71.28 | 70.05 | 70.50 | no | float32 | 0 |
| standard | dtd | densenet201 | 0.0003 | 72.13 | 71.47 | 68.74 | no | float32 | 0 |
| hetero | dtd | convnext_base.clip_laiona | 3e-05 | 81.22 | 80.64 | 80.99 | no | 16-bit | 0 |
| standard | dtd | densenet169 | 0.0003 | 71.44 | 70.92 | 69.91 | no | float32 | 0 |
| hetero | dtd | convnext_base.clip_laion2b | 3e-05 | 81.17 | 80.74 | 79.65 | no | 16-bit | 0 |

#### Cases below the frozen reference

Three seeds: 19. Five seeds: 19.

| zoo | target | three seeds | five seeds |
|---|---|---|---|
| hetero | cifar100 | 1 | 0 |
| hetero | dermamnist_c | 1 | 1 |
| hetero | dtd | 5 | 5 |
| hetero | pets | 4 | 4 |
| standard | dtd | 3 | 3 |
| standard | pets | 5 | 6 |

Below with three seeds only: hetero cifar100 convnextv2_base.fcmae (has LP-FT runs).
Below with five seeds only: standard pets googlenet (no LP-FT runs).

Table (md5): 8_lpft_dtd.tsv 4e5a9dc961c7d1023ea1de2e409bf5e0.

Definitions: the comparison with the reference is lpft_check() of analysis/paperB_vision_adapt.py
(line 98); the cases are cases_of() and below() of analysis/paperB_lpft_dtd.py (lines 25 and 40).
Recomputed with separate code from the accuracies in the two job logs: the number of correct test
images per seed, the LP-FT mean and the decision, equal for all 8 cases.

E3 rows (columns and quote rule of 14.24) for this section:

| section | part | class | pre-specified | evidence in RESULTS.md |
|---|---|---|---|---|
| 14.37 | LP-FT on 8 DTD cases | pre-specified follow-up (design committed before the code and the runs; after the fine-tuned results were read) | yes | "runs. Evidence class: pre-specified follow-up, after" |

_Read: LP-FT reaches the frozen reference on 2 of the 8 DTD cases, and on 7 of all 19 with the 5 of
11 in 14.34. The two are vit_base_patch16_224.augreg_in21k_ft_in1k (79.31 against 78.94) and
vit_base_patch16_clip_224.laion2b (82.91 against 81.91). The closest of the other 6 is
convnext_base.clip_laiona (80.99 against 81.22), the furthest densenet201 (68.74 against 72.13).
Against normal fine-tuning LP-FT is higher on 5 of 8 and lower on 3 (densenet201, densenet169,
convnext_base.clip_laion2b); the cases were selected for a low fine-tuned mean, so part of such a
gain is expected from chance alone. So starting from the trained head does not remove most of the
cases in which the fine-tuned model is below its own frozen reference; why they stay below is not
shown by this check. The counts are descriptive: each case compares a mean of 3 seeds with one
frozen readout, without an interval. For the 3 densenets LP-FT ran in float32 and normal fine-tuning
in 16-bit, so there the difference between the two is not only the starting point. With five seeds
19 cases are below the reference too, but not the same 19: convnextv2_base.fcmae on CIFAR-100
(heterogeneous zoo) is no longer below, and googlenet on Pets (standard zoo) is new and has no LP-FT
run. Normal fine-tuning stays the main result._

### 15.1 Paper B corrections (sections 12.3 to 12.21, 13, 14)

Task: the Paper B items of the cross-check (sections 12.3 to 12.21, 13, 14). Evidence class: post
hoc; analysis/crosscheck_20261208_paperB.py recomputes the sign of every cell under both sign
sources, the exact ties of 12.20 and section 14, the NLP estimation parts of 14.7 and two 14.10
intervals at full precision, and aborts unless it reproduces gold_cells.tsv, the stored
negative-pick counts and the printed 14.7, 14.9 and 14.10 values.

Files (md5): analysis/crosscheck_20261208_paperB.py ee42ec70ba7abd622e26b93d8e39fa2f,
tests/test_crosscheck_20261208_paperB.py 043eba033459b9340197f8d8d29766f4,
crosscheck_20261208_paperB_report.md 0e110de191bc0288be9c0a104979c5f9; the report is written to
benchmark_final/ on the cluster.

Corrections:

- PB-1 (12.3, 12.7, 12.21, and the estimator tables behind them). The negative-pick counts use the
  sign of evaluate_estimators.annotate, which starts a fresh random.Random(0) per cell;
  gold_cells.tsv and 12.1 use the sign of build_transfer_benchmark.cell_stats, one random.Random(0)
  stream over all cells. The two differ on one of the seven Track B N=3000 cells: junyi n3000
  src:assist2017, gain -0.001178, evaluator interval [-0.001985, +0.000004] (spans zero), builder
  interval [-0.001985, -0.000015] (negative, by 0.000015, so the cell is borderline). Under the
  builder sign 26 estimator and view rows change (table PB-1 below), for example PARC pretrained 5
  to 6 (practical 3 to 4), per-skill LogME pretrained 5 to 7 (practical 4 to 6), NLEEP k=4
  pretrained 6 to 9 and the fit200 few-shot proxy pretrained 3 to 4. The printed counts are right
  for the evaluator sign; a count should name its sign source, and a count set beside 12.1's list of
  sources below zero should use the builder sign.
- PB-2 (12.7). "it is right on Algebra 2006's test learners (12.11)": 12.11 gives the test
  difference as +0.0017 [-0.0001, +0.0035], an interval that includes zero. Read: its point estimate
  is ahead on Algebra 2006's test learners, with an interval that includes zero (12.11).
- PB-3 (12.13, 12.14, 12.15, 12.19). The reports of analysis/reversal_model.py,
  analysis/reversal_model_v2.py, analysis/nlp_option1_eval.py and analysis/phase3_eval.py are
  introduced as "(headings lowered one level)"; they are lowered two levels.
- PB-4 (12.4). The rank correlations by layer (L0 +0.20 to L6 +0.42) are the practical view (scratch
  is a candidate) of estimators_summary.tsv (a82f6da1cd995a4d13fd4c6a825969a6); the view is not
  stated.
- PB-5 (14.8, about 12.20). The rounding correction finds "2 such values"; 12.20 has 4 exact ties
  printed toward zero (table PB-5 below). The other two are in the matched-coverage table, column
  "frozen margin, same number" (as many recommendations as the rule follows, chosen by the largest
  frozen margins): NLP, seeds 3, 4, 5, epoch 2, exact 4.055, printed 4.05, by the rule 4.06; NLP,
  seeds 6, 7, 8, epoch 1, exact 3.085, printed 3.08, by the rule 3.09. Their stored binary values
  (4.054999999999994, 3.0849999999999973) lie below the half, so a scan of stored values misses
  them. "14.4 already prints the values by the rule" holds for the two AUROCs, not for these two:
  14.4 also prints 4.05 and 3.08, and has 4 further exact ties of its own (PB-6).
- PB-6 (14.2, 14.4, 14.7, 14.9, 14.10). 14 cells are exact decimal ties printed toward zero (table
  PB-6 below, each with its value by the rule): 2.885 (two cells), 2.035 (four cells), -5.825 (two
  cells), -1.725, 4.055, 3.085 and 0.905 (three cells). Each changes the printed value by one unit
  in its last place.
- PB-7 (14.10). "the 10-epoch reruns of 12.28" and "the 10-epoch extension of 12.28": the 10-epoch
  reruns are 12.29; 12.28 is selective trust on the recorded runs.
  docs/paperB_c2_racing_amendment1.md says the same and stays unedited (it is cited by md5); this
  correction applies to it.
- PB-8 (14.8). The reset scores "had been reported only for Algebra 2006 (12.9)": 12.4 also reports
  the reset on ASSISTments 2017 (the pick is unchanged on 3 of 3 seeds).
- PB-9 (14.7, 14.9). (a) Both give estimation parts per unit for KT only (14.7 by target, 14.9 by
  ranking), none of them negative; on NLP they give only the mean over settings. On NLP three
  settings have a negative part (table PB-9 below): H-score rte cls -2.22, LogME agnews cls -0.62
  and LogME agnews mean -0.72 (exact -0.716667). (b) 14.7 finds the shift the smaller part "for
  LogME on KT" on the seed-mean split (shift 0.0007, estimation +0.0010); with 14.9's per-ranking
  reference the split is shift 0.0011, estimation +0.0006, so by point estimate the shift is the
  larger part for LogME on KT too, as it is for H-score in 14.7; no interval on the difference is
  recorded, so neither ordering is established. 14.9 does not say that it reverses 14.7 here; text
  should name the split it uses.
- PB-10 (14.9). The verdict "the bound claim is contradicted by our data for LogME on NLP" applies
  the design's comparison rule, under which any metric that favors the estimator counts,
  inconclusive or not; it rests on two differences, top-1 and tied, each +0.33 with interval [-3.00,
  +4.00]. Prof. Hazra's A1 (feedback of 2026-12-01, not RESULTS.md text) asks whether the reference
  "does not clearly beat H-score". The Read also omits the one NLP interval that excludes zero:
  H-score's rho difference from the reference, -0.1607 [-0.3167, -0.0310].
- PB-11 (14.9). "reproduces 12.10 on every target (pick, rho, top-1, tied, regret)": 12.10 prints no
  tied column. "The NLP reference's tied count (5.00 of 10) is not in section 14": 13.1 records it
  (frozen_oracle, 5/10).
- PB-12 (14.10). The early leader at epoch 2 prints -0.0004 [-0.0009, -0.0000]; the exact upper end
  is -0.000025 (-0.000372 [-0.000900, -0.000025], table PB-12 below), so the interval excludes zero:
  on StudentBERT the rule at epoch 3 has lower mean regret than the early leader at epoch 2. The
  Read does not say so.
- PB-13 (14.10, note, not an error). The epoch 10 and epoch 20 rows print the same difference,
  +0.0011 [-0.0009, +0.0032]; the values differ (+0.001064 [-0.000894, +0.003197] and +0.001071
  [-0.000871, +0.003164]) and the two rules choose differently on 9 decisions.

Report as written by analysis/crosscheck_20261208_paperB.py, its title replaced by this heading and
its headings lowered two levels:

Post-hoc diagnostic for the cross-check of 2026-12-08; it changes no rule and no result. Exact values are Fractions of the decimal strings in the inputs (KT test AUC in executions.tsv, NLP published means in bassignana2022_table2.tsv), rounded once with ROUND_HALF_UP on the exact Decimal (ties half away from zero). Intervals come from the repo functions that define the recorded intervals. Blocks are headed by the fix-list identifiers; each ends with a check line.

Inputs (md5; UNCITED: not cited in RESULTS.md, pinned to the md5-verified copy of the cluster files; early fine-tune folders: md5 of the sorted lines "<file> <md5>" over the JSON files the loaders read):

- code root benchmark_final/executions.tsv 92a3e5250b50727f911fe6f09d4b225b
- code root benchmark_final/gold_cells.tsv (UNCITED) 3e89bb7b7c644ec0c19d95655214c1a7
- code root benchmark_final/estimators_cells.tsv 3a69311ffa9b0d90befdb7287f4ce632
- code root benchmark_final/parc_estimators_cells.tsv (UNCITED) 00cca942dace2762c6bd4a224116f0af
- code root benchmark_final/similarity_cells.tsv f1ca3ab393d465df3dab7ef8c6d28ddd
- code root benchmark_final/best_average_cells.tsv 37a2d6d02d2232da2d06b73248b19596
- code root benchmark_final/frozen_gold_cells.tsv 46008bbac2b0e3fba6b62b7f52359d73
- code root benchmark_final/reversal_pairs.tsv 8f57558d142869b3e34a35ad18d095f7
- code root benchmark_final/trajectories.tsv e93329cbc69ae8a3af843c544d43793b
- code root benchmark_final/warning_metrics.tsv e0f40b73114194830b854e155a47c4b7
- code root benchmark_final/warning_metrics_coverage.tsv 4865675cb63b56d50ed18ccb719bb505
- code root benchmark_final/nlp_head_pairs.tsv d023dd9346eb1020afa11d1dacbaf579
- code root benchmark_final/p2_head_pairs.tsv 9123ad27c17496af7f5f51cdb1987bc1
- code root benchmark_final/p3_head_pairs.tsv 9bad0afce43c426c8105473a6b8f918c
- code root benchmark_final/nlp_head_recs.tsv e533ea40073f9ff4926af3194570008c
- code root benchmark_final/p2_head_recs.tsv a776f71b11a673d815dc6f486e4eb668
- code root benchmark_final/p3_head_recs.tsv 1aaaca3159db41dc1ad1deffcc6d3245
- code root benchmark_final/nlp_head_report.md (UNCITED) 53933ddb37d9d6f3b1157aae42e30d36
- code root benchmark_final/p2_head_report.md (UNCITED) 62702fa6156404a02f6d5f34cf856d1d
- code root benchmark_final/p3_head_report.md (UNCITED) 84b62b7cbdc4bb91b17cbd4b008367a7
- code root tg1_task2_kt_algebra2005.jsonl 268ff75c4c59a23b2fa4d9bcc85b60aa
- code root tg1_task2_kt_algebra2006.jsonl d0f758940ee42bfdd8275e00ff12fe49
- code root tg1_task2_kt_assist2009.jsonl 5823dd2999f96921409b9cce5272d924
- code root tg1_task2_kt_assist2017.jsonl f8a29e8c85e022e3306350ee159e31ff
- code root tg1_task2_kt_bridge2006.jsonl 38235d16b5d18d72d97bb9d8b9a9a0e0
- code root tg1_task2_kt_ednet.jsonl 59096f8a8941896c18ca60515ffdd9f2
- code root tg1_task2_kt_junyi.jsonl bc1af53d5d042f25d57057952795dad0
- code root configs/task4/bassignana2022_table2.tsv 62dee49cdd471e280430885e28d6dd9d
- task4 root task4_scores.jsonl 9dfe5d930681ec04d79cb52c149bbc4e
- task4 root task4_scores_fresh.jsonl 20c403eb43ade91bac987af41538299e
- task4 root task4_scores_p3.jsonl 34ef47d06f1e7d155c585547a51f9220
- frozen root frozen_gold_kt_algebra2005.jsonl d2b9dff9d51114b5232304cafddab7c6
- frozen root frozen_gold_kt_algebra2006.jsonl c11120a2e80b69d6e030e4e5ceefd2e9
- frozen root frozen_gold_kt_assist2009.jsonl 27fb1091d9a0994b938fbb1e148c9ae6
- frozen root frozen_gold_kt_assist2017.jsonl 5c1d61f903a88adb7bd35aff2e997246
- frozen root frozen_gold_kt_bridge2006.jsonl 01b7cd3d047132267f764a4a61a788da
- frozen root frozen_gold_kt_ednet.jsonl 8e45b3dd341e4ea416532968d8fd01d5
- frozen root frozen_gold_kt_junyi.jsonl 90b0fcd329daad8938041bc272c10fc3
- task4 root early_ft/ (210 JSON files read, digest) 4ff75abf863008c8eb39b142fb15fa84 (UNCITED)
- task4 root early_ft_fresh/ (210 JSON files read, digest) 504209a597936eb9760b54a621156ab7 (UNCITED)
- task4 root early_ft_p3/ (210 JSON files read, digest) 81a5a7e50625787e0a5c73bfd52858c3 (UNCITED)

Code (md5): build_transfer_benchmark.py ca042b4d9df9b9c5ea73bb787ec95314, evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22, frozen_gold_report.py 4c699da2ebdd7d315c0c0f6e23b31016, inventory_runs.py f8db80af74487c9aafe8890bdf2149fc, lodo_regime.py 0ad19e0fe300e5abf29e205df9d529bf, paired_bootstrap_objective.py c5949e51867c7a6f0450bc52f46a1338, paperB_a1a2_reference.py 6dbc8f4225ad98685531fc5c2704a20f, paperB_c2_racing.py 996d64eb9904784b4bcb3e29c18a8199, paperB_stats.py ac3eefdebfc1b37130fc8a3374f6fe49, regret_compute.py fd4288700ffd9af74fe92911371935ae, selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, task4_ceiling.py b6c823404ae81070a38f398e326753ca, task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5, warning_metrics.py fb52474862374e4eadc13f2890ac21cb.

#### PB-1. Negative-transfer sign: evaluator against builder

Builder pass (build_transfer_benchmark.cell_stats, one random.Random(0) stream over the 48 cells in sorted order, 20000 resamples) reproduces gold_cells.tsv on gain_ci, transfer_sign, top_equivalent, gain_k_of_n for all 220 candidate rows. Evaluator pass (evaluate_estimators.annotate, a fresh random.Random(0) per cell, 20000 resamples) on the seven Track B N=3000 cells.

junyi n3000 src:assist2017 minus scratch, 6 seeds: gain -0.001178 (exact -5891107754889/5000000000000000; -0.0011782216 to 10 dp).

| source | interval | seeds toward the gain | sign |
|---|---|---|---|
| evaluator (annotate) | [-0.001985, +0.000004] | 5/6 | spans zero |
| builder (gold_cells.tsv) | [-0.001985, -0.000015] | 5/6 | negative |

Cells of the seven N=3000 targets whose sign differs between the sources: 1.

| target | candidate | evaluator interval | evaluator sign | builder interval | builder sign |
|---|---|---|---|---|---|
| junyi | src:assist2017 | [-0.001985, +0.000004] | spans zero | [-0.001985, -0.000015] | negative |

Negative picks per estimator and view, Track B N=3000: stored (negative_choice, checked equal to the evaluator sign), under the evaluator sign and under the builder sign (gold_cells.tsv). similarity_cells.tsv is the 12.7 foreign-source view.

| file | estimator | view | rankings | stored | evaluator sign | builder sign | changes |
|---|---|---|---|---|---|---|---|
| estimators_cells.tsv | fewshot_ft_fit200_e5 | practical | 21 | 3 | 3 | 4 | yes |
| estimators_cells.tsv | fewshot_ft_fit200_e5 | pretrained | 21 | 3 | 3 | 4 | yes |
| estimators_cells.tsv | fewshot_ft_fit50_e5 | practical | 21 | 3 | 3 | 3 |  |
| estimators_cells.tsv | fewshot_ft_fit50_e5 | pretrained | 21 | 3 | 3 | 3 |  |
| estimators_cells.tsv | hscore_kt_causal | practical | 21 | 0 | 0 | 0 |  |
| estimators_cells.tsv | hscore_kt_causal | pretrained | 21 | 0 | 0 | 0 |  |
| estimators_cells.tsv | hscore_shrunk_kt_causal | practical | 21 | 0 | 0 | 0 |  |
| estimators_cells.tsv | hscore_shrunk_kt_causal | pretrained | 21 | 0 | 0 | 0 |  |
| estimators_cells.tsv | largest source | practical | 7 | 0 | 0 | 0 |  |
| estimators_cells.tsv | largest source | pretrained | 7 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal | practical | 21 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal | pretrained | 21 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L0 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L0 | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L0_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L1 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L1 | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L1_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L2 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L2 | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L2_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L3 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L3 | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L3_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L4 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L4 | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L4_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L5 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L5 | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L5_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L6 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L6 | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_L6_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill | practical | 21 | 4 | 4 | 6 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill | pretrained | 21 | 5 | 5 | 7 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L0 | practical | 9 | 0 | 0 | 1 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L0 | pretrained | 9 | 0 | 0 | 1 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L0_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L1 | practical | 9 | 0 | 0 | 2 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L1 | pretrained | 9 | 0 | 0 | 3 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L1_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L2 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L2 | pretrained | 9 | 0 | 0 | 2 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L2_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L3 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L3 | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L3_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L4 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L4 | pretrained | 9 | 0 | 0 | 1 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L4_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L5 | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L5 | pretrained | 9 | 0 | 0 | 1 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L5_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | logme_kt_causal_per_skill_L6 | practical | 9 | 0 | 0 | 2 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L6 | pretrained | 9 | 0 | 0 | 3 | yes |
| estimators_cells.tsv | logme_kt_causal_per_skill_L6_skillrand | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | masked-skill probe | practical | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | masked-skill probe | pretrained | 9 | 0 | 0 | 0 |  |
| estimators_cells.tsv | nleep_k16_kt_causal | practical | 21 | 2 | 2 | 4 | yes |
| estimators_cells.tsv | nleep_k16_kt_causal | pretrained | 21 | 2 | 2 | 4 | yes |
| estimators_cells.tsv | nleep_k4_kt_causal | practical | 21 | 4 | 4 | 7 | yes |
| estimators_cells.tsv | nleep_k4_kt_causal | pretrained | 21 | 6 | 6 | 9 | yes |
| estimators_cells.tsv | nleep_k8_kt_causal | practical | 21 | 3 | 3 | 6 | yes |
| estimators_cells.tsv | nleep_k8_kt_causal | pretrained | 21 | 4 | 4 | 7 | yes |
| parc_estimators_cells.tsv | largest source | practical | 7 | 0 | 0 | 0 |  |
| parc_estimators_cells.tsv | largest source | pretrained | 7 | 0 | 0 | 0 |  |
| parc_estimators_cells.tsv | masked-skill probe | practical | 9 | 0 | 0 | 0 |  |
| parc_estimators_cells.tsv | masked-skill probe | pretrained | 9 | 0 | 0 | 0 |  |
| parc_estimators_cells.tsv | parc_kt_causal | practical | 21 | 3 | 3 | 4 | yes |
| parc_estimators_cells.tsv | parc_kt_causal | pretrained | 21 | 5 | 5 | 6 | yes |
| similarity_cells.tsv | fewshot_ft_fit200_e5 | foreign | 21 | 4 | 4 | 5 | yes |
| similarity_cells.tsv | fewshot_ft_fit50_e5 | foreign | 21 | 5 | 5 | 5 |  |
| similarity_cells.tsv | hscore_kt_causal | foreign | 21 | 0 | 0 | 0 |  |
| similarity_cells.tsv | hscore_shrunk_kt_causal | foreign | 21 | 0 | 0 | 0 |  |
| similarity_cells.tsv | largest source | foreign | 7 | 0 | 0 | 0 |  |
| similarity_cells.tsv | logme_kt_causal | foreign | 21 | 0 | 0 | 0 |  |
| similarity_cells.tsv | logme_kt_causal_per_skill | foreign | 21 | 6 | 6 | 8 | yes |
| similarity_cells.tsv | nleep_k16_kt_causal | foreign | 21 | 2 | 2 | 4 | yes |
| similarity_cells.tsv | nleep_k4_kt_causal | foreign | 21 | 6 | 6 | 9 | yes |
| similarity_cells.tsv | nleep_k8_kt_causal | foreign | 21 | 4 | 4 | 7 | yes |
| similarity_cells.tsv | similarity_inputs | foreign | 7 | 1 | 1 | 1 |  |
| similarity_cells.tsv | similarity_labels | foreign | 7 | 1 | 1 | 1 |  |
| best_average_cells.tsv | best average | foreign | 7 | 1 | 1 | 1 |  |
| best_average_cells.tsv | best average | pretrained | 7 | 0 | 0 | 0 |  |
| best_average_cells.tsv | largest source | foreign | 7 | 0 | 0 | 0 |  |
| best_average_cells.tsv | largest source | pretrained | 7 | 0 | 0 | 0 |  |

Rows whose count changes with the sign source: 26.

check: PB-1 evaluator interval [-0.001985, +0.000004] (spans zero); builder interval [-0.001985, -0.000015] (negative); 1 cell differs; 26 estimator and view rows change

#### PB-5. Exact ties in 12.20

12.20 prints with Python's format of the stored binary value. Exact value: from the decimal inputs (AUROC: twice the pairs won plus the tied pairs, over twice the pairs; regret: published means).

| section | table | row | column | exact (fraction) | exact, 6 dp | value the recording code rounds (float repr) | printed | by the rule | note |
|---|---|---|---|---|---|---|---|---|---|
| 12.20 | detector (warning_metrics.tsv) | NLP, seeds 6, 7, 8, epoch 3 | AUROC | 163/200 | 0.815000 | 0.815 | 0.81 | 0.82 | listed in 14.8 |
| 12.20 | detector (warning_metrics.tsv) | NLP, seeds 6, 7, 8, frozen margin | AUROC | 143/200 | 0.715000 | 0.715 | 0.71 | 0.72 | listed in 14.8 |
| 12.20 | matched coverage (warning_metrics_coverage.tsv) | NLP, seeds 3, 4, 5, epoch 2 | frozen margin, same number | 811/200 | 4.055000 | 4.054999999999994 | 4.05 | 4.06 | not listed in 14.8 |
| 12.20 | matched coverage (warning_metrics_coverage.tsv) | NLP, seeds 6, 7, 8, epoch 1 | frozen margin, same number | 617/200 | 3.085000 | 3.0849999999999973 | 3.08 | 3.09 | not listed in 14.8 |

Cells of 14.4 among the PB-6 rows that are exact ties printed toward zero: 6.

check: PB-5 4 exact ties in 12.20, 2 not listed in 14.8; NLP, seeds 6, 7, 8, epoch 3 AUROC 0.815 printed 0.81, by the rule 0.82; NLP, seeds 6, 7, 8, frozen margin AUROC 0.715 printed 0.71, by the rule 0.72; NLP, seeds 3, 4, 5, epoch 2 frozen margin, same number 4.055 printed 4.05, by the rule 4.06; NLP, seeds 6, 7, 8, epoch 1 frozen margin, same number 3.085 printed 3.08, by the rule 3.09

#### PB-6. Exact ties in section 14

14.1 to 14.9 print with paperB_stats.q (Decimal of the float repr), 14.10 with selective_trust.dec of a Fraction of float inputs. Exact value: the same statistic recomputed in Fractions from the decimal inputs; leave-one-out ends are the minimum or maximum of the exact leave-one-out values.

| section | table | row | column | exact (fraction) | exact, 6 dp | value the recording code rounds (float repr) | printed | by the rule | note |
|---|---|---|---|---|---|---|---|---|---|
| 14.2 | D2 | NLP8 / hscore / regret | leave-one-out range, lower end | 577/200 | 2.885000 | 2.884999999999998 | 2.88 | 2.89 | left out: mnli |
| 14.7 | F1 | NLP8 / hscore / total | raw, leave-one-out lower end | 577/200 | 2.885000 | 2.884999999999998 | 2.88 | 2.89 | left out: mnli |
| 14.7 | F1 | NLP / hscore, ties as zero / shift | raw, leave-one-out upper end | 407/200 | 2.035000 | 2.0349999999999984 | 2.03 | 2.04 | left out: airline |
| 14.7 | F1 | NLP / logme, ties as zero / shift | raw, leave-one-out upper end | 407/200 | 2.035000 | 2.0349999999999984 | 2.03 | 2.04 | left out: airline |
| 14.9 | Outcome 4 (F1) | NLP / hscore / ties as zero / shift | raw, leave-one-out upper end | 407/200 | 2.035000 | 2.0349999999999984 | 2.03 | 2.04 | left out: airline |
| 14.9 | Outcome 4 (F1) | NLP / logme / ties as zero / shift | raw, leave-one-out upper end | 407/200 | 2.035000 | 2.0349999999999984 | 2.03 | 2.04 | left out: airline |
| 14.4 | matched coverage | 42,1,2 / epoch 1 | rule minus margin, leave-one-out lower end | -233/40 | -5.825000 | -5.824999999999996 | -5.82 | -5.83 | left out: airline |
| 14.4 | matched coverage | 42,1,2 / epoch 2 | rule minus margin, leave-one-out upper end | -69/40 | -1.725000 | -1.7249999999999979 | -1.72 | -1.73 | left out: mnli |
| 14.4 | matched coverage | 6,7,8 / epoch 2 | rule minus margin, leave-one-out lower end | -233/40 | -5.825000 | -5.824999999999996 | -5.82 | -5.83 | left out: airline |
| 14.4 | matched coverage | 3,4,5 / epoch 2 | margin, same number | 811/200 | 4.055000 | 4.054999999999994 | 4.05 | 4.06 |  |
| 14.4 | matched coverage | 6,7,8 / epoch 1 | margin, same number | 617/200 | 3.085000 | 3.0849999999999973 | 3.08 | 3.09 |  |
| 14.4 | matched coverage | NLP, all three seed sets / epoch 2 | rule | 181/200 | 0.905000 | 0.9049999999999983 | 0.90 | 0.91 |  |
| 14.10 | nlp | warning, abstain / epoch 2 | mean regret | 181/200 | 0.905000 | 0.9049999999999983 | 0.90 | 0.91 |  |
| 14.10 | nlp agreement diagnostic | epoch 2 | H-score regret, agree | 181/200 | 0.905000 | 0.9049999999999983 | 0.90 | 0.91 |  |

check: PB-6 14 exact ties printed toward zero (6 in 14.4); exact values -5.825, -1.725, 0.905, 2.035, 2.885, 3.085, 4.055

#### PB-9. Shift and estimation parts

Definitions of 14.7 (paperB_stats F1): shift, the frozen reference selector's regret; estimation, total minus shift; normalized, divided by the random-pick regret. Exact values, rounded once.

##### NLP, per setting (regret in points)

| estimator | setting | total | shift | estimation | estimation, 6 dp |
|---|---|---|---|---|---|
| hscore | agnews cls | 0.62 | 0.62 | +0.00 | +0.000000 |
| hscore | agnews mean | 2.15 | 2.15 | +0.00 | +0.000000 |
| hscore | airline cls | 0.00 | 0.00 | +0.00 | +0.000000 |
| hscore | airline mean | 0.00 | 0.00 | +0.00 | +0.000000 |
| hscore | mnli cls | 5.87 | 5.87 | +0.00 | +0.000000 |
| hscore | mnli mean | 3.79 | 0.00 | +3.79 | +3.786667 |
| hscore | qnli cls | 3.66 | 3.66 | +0.00 | +0.000000 |
| hscore | qnli mean | 3.98 | 3.98 | +0.00 | +0.000000 |
| hscore | rte cls | 0.00 | 2.22 | -2.22 | -2.220000 |
| hscore | rte mean | 6.90 | 0.00 | +6.90 | +6.900000 |
| logme | agnews cls | 0.00 | 0.62 | -0.62 | -0.620000 |
| logme | agnews mean | 1.43 | 2.15 | -0.72 | -0.716667 |
| logme | airline cls | 0.00 | 0.00 | +0.00 | +0.000000 |
| logme | airline mean | 0.00 | 0.00 | +0.00 | +0.000000 |
| logme | mnli cls | 5.87 | 5.87 | +0.00 | +0.000000 |
| logme | mnli mean | 5.68 | 0.00 | +5.68 | +5.680000 |
| logme | qnli cls | 3.66 | 3.66 | +0.00 | +0.000000 |
| logme | qnli mean | 3.98 | 3.98 | +0.00 | +0.000000 |
| logme | rte cls | 3.93 | 2.22 | +1.71 | +1.710000 |
| logme | rte mean | 0.00 | 0.00 | +0.00 | +0.000000 |

Settings with a negative estimation part: hscore rte cls -2.22; logme agnews cls -0.62; logme agnews mean -0.72.

##### Means, and the KT split by ranking

KT per ranking: the frozen reference on the same ranking (14.9, paperB_a1a2_reference); KT seed mean: the reference on the seed-mean readout (14.7); NLP: the mean over the 10 settings (14.7). Regret in AUC on KT, points on NLP.

| domain | estimator | split | total | shift | estimation | normalized total | normalized shift | normalized estimation | shift larger than estimation |
|---|---|---|---|---|---|---|---|---|---|
| KT | hscore | per ranking | 0.0012 | 0.0011 | +0.0002 | 0.19 | 0.16 | +0.02 | yes |
| KT | logme | per ranking | 0.0017 | 0.0011 | +0.0006 | 0.25 | 0.16 | +0.09 | yes |
| KT | hscore | seed mean | 0.0012 | 0.0007 | +0.0006 | 0.19 | 0.10 | +0.09 | yes |
| KT | logme | seed mean | 0.0017 | 0.0007 | +0.0010 | 0.25 | 0.10 | +0.15 | no |
| NLP | hscore | setting mean | 2.70 | 1.85 | +0.85 | 0.80 | 0.55 | +0.25 | yes |
| NLP | logme | setting mean | 2.46 | 1.85 | +0.61 | 0.73 | 0.55 | +0.18 | yes |

Every value in this table equals the value printed in 14.7 or 14.9.

check: PB-9 negative NLP estimation parts: hscore rte cls -2.22; logme agnews cls -0.62; logme agnews mean -0.72; KT per ranking logme shift 0.0011, estimation +0.0006

#### PB-12. Rule epoch 3 minus early leader epoch 2

Computed with analysis/paperB_c2_racing (evaluate, paired; cluster bootstrap over targets, 10,000 resamples, random.Random(0)) at the full precision of that computation, rounded once.

| difference (StudentBERT, 21 decisions) | mean, 6 dp | 95% CI, 6 dp | mean, 12 dp | 95% CI, 12 dp | printed in 14.10 |
|---|---|---|---|---|---|
| override rule epoch 3 minus early leader epoch 2 | -0.000372 | [-0.000900, -0.000025] | -0.000371685502 | [-0.000900455656, -0.000025073314] | -0.0004 [-0.0009, -0.0000] |

The interval excludes zero: yes (upper end -0.000025).

check: PB-12 rule epoch 3 minus early leader epoch 2 -0.000372 [-0.000900, -0.000025]; the interval excludes zero

#### PB-13. Rule epochs 10 and 20 minus early leader epoch 5

Computed with analysis/paperB_c2_racing (evaluate, paired; cluster bootstrap over targets, 10,000 resamples, random.Random(0)) at the full precision of that computation, rounded once.

| difference (StudentBERT, 21 decisions) | mean, 6 dp | 95% CI, 6 dp | mean, 12 dp | 95% CI, 12 dp | printed in 14.10 |
|---|---|---|---|---|---|
| override rule epoch 10 minus early leader epoch 5 | +0.001064 | [-0.000894, +0.003197] | +0.001064353869 | [-0.000894014424, +0.003196680551] | +0.0011 [-0.0009, +0.0032] |
| override rule epoch 20 minus early leader epoch 5 | +0.001071 | [-0.000871, +0.003164] | +0.001070649782 | [-0.000871477612, +0.003163722373] | +0.0011 [-0.0009, +0.0032] |

Decisions on which the epoch 10 and epoch 20 rules choose differently: 9 (algebra2006/42, assist2009/1, assist2009/2, assist2017/1, assist2017/2, bridge2006/1, bridge2006/2, bridge2006/42, ednet/42); with a different regret: 9 (algebra2006/42, assist2009/1, assist2009/2, assist2017/1, assist2017/2, bridge2006/1, bridge2006/2, bridge2006/42, ednet/42).

check: PB-13 epoch 10 +0.001064 [-0.000894, +0.003197]; epoch 20 +0.001071 [-0.000871, +0.003164]; the rules differ on 9 decisions

_Read: apart from exact ties, no Paper B table contradicts its data. The one change of substance is
the sign source: one cell (junyi n3000 src:assist2017) is negative by the builder's interval and
spans zero by the evaluator's, which moves the negative-pick counts of 26 estimator and view rows by
1 to 3. The rest are 18 exact ties printed toward zero (4 in 12.20, 14 in section 14),
cross-references and readings that leave out an interval that excludes zero (PB-10, PB-12)._

### 15.6 Follow-up: Paper B (section 14.10)

Task: the PB-12 question of 15.5. Evidence class: post hoc, read from RESULTS.md 14.10,
docs/paperB_c2_racing_design.md and docs/paperB_c2_racing_amendment1.md; nothing is recomputed.

Corrections:

- PB-14 (14.10; 15.1, PB-12). PB-12 is one of 7 paired comparisons in the StudentBERT
  matched-compute table of 14.10 (6 on NLP), each with a 95% cluster-bootstrap interval for that
  comparison alone. Neither 14.10, docs/paperB_c2_racing_design.md nor its amendment 1 adjusts for
  multiple comparisons; the design (lines 88 to 90) notes that several comparators are checked and
  only says that a single dominating comparator whose interval spans zero is reported as such, not
  as a clear loss. PB-12's upper end, -0.000025, is close to zero, and whether it excludes zero
  after an adjustment was not computed. Read PB-12's "the interval excludes zero" as unadjusted.

_Read: PB-12 is an unadjusted interval, one of 7 StudentBERT comparisons in 14.10; no adjusted
interval was computed._

### 15.9 Equal-tail bootstrap intervals (sections 14.2, 14.5, 14.11 to 14.13)

Task: Harry (2026-12-18) asked that the items of the whole-repository audit of that day be fixed.
One item: the cluster-bootstrap intervals of analysis/warning_metrics.py (cluster_ci, line 114) take
the upper end at sorted index int(0.975 n) of the n kept resamples, one above the equal-tail index
(n minus 1 minus int(0.025 n)) whenever 0.025 n is a whole number (n a multiple of 40; with 20,000
resamples and none dropped, index 19500 against 19499); analysis/paired_bootstrap_lak.py (boot_ci,
line 65) does the same. The lower end is unaffected. Evidence class: post hoc correction,
descriptive. analysis/intervals.py (equal_tail, cluster_ci, boot_ci) keeps the same resamples
(random.Random(0), 20,000) and counts the resamples dropped as undefined;
analysis/cluster_ci_recompute.py reruns a recorded script with these functions in place of the old
ones. The recomputes ran on the cluster with the recorded arguments, except that each wrote under a
new output name (the wrapper refuses an existing output) and paperB_stats skipped its F1 figure
(--no-figure; figure() in paperB_stats.py plots point values only). They ran at 76ae079
(cluster_ci_recompute.py 12b26fac8b0af827233ab4d15f8cead4, test_intervals.py
57c7a750ff71bb770936ed74fe62fe1f), C4 at ab40d5e (the md5s below, which add use_equal_tail_142; the
interval code is the same); the logs print no commit, and the cluster test logs show 6 and then 7
tests, as in those two versions. paperB_stats.py was given RESULTS.md as it stood before 14.1 to
14.7 were added (git show 6c65d7b^:RESULTS.md), since its quote check needs each quoted line once
and 14.6 repeats 24 of the 26 lines the script quotes. paperB_c4_lr_sweep.py checks its recorded
gold against the 14.2 cells, so the recompute set its LogME gap check to the equal-tail value
(cluster_ci_recompute.py, use_equal_tail_142); every other check ran as recorded. Unchanged, md5
equal to the cited files: 12.20 warning_metrics_report.md (each of the 40 intervals of that
recompute dropped some resamples as undefined, and no kept count, 19610 to 19992, is a multiple of
40), 14.8 c1_skill_table_report.md, 14.9 a1a2_reference_report.md, the 14.12 and 14.13 rankings, and
the C4 values, rankings and pairs of 14.11; each of the 18 table rows of the paired_bootstrap_lak.py
recompute (lak_12727660.log) is found in RESULTS.md as printed. Not covered here: the same upper
index in analysis/phase2_eval.py, phase2_supplement.py, phase3_eval.py and nlp_option1_supplement.py
(12.16); their recorded intervals are not rechecked.

Files (md5): analysis/intervals.py 967f98569941d0c66223244dd6698543,
analysis/cluster_ci_recompute.py a725ceab70953618c04158f224fdf818, tests/test_intervals.py
37a38c1c1d78b20bde1143cb12a01337, paperB_stats_report.md 6ff97dd4a452c982484a8051b2341fe0,
paperB_stats.tsv 6937e9dd92db300243626d6497edeecd, paperB_c3_layer_mean_report.md
92845553688c9f4760f0b61d0b65d94d, paperB_c3_layer_mean_summary.tsv 3a2e1d68b14be0465c459ad32bc696b3,
c4_lr_sweep_v2_report.md 47f1372862d058bdc3d54983e14512d6, paperB_d6_readout_report.md
73cdf379d7d380ee00edae5d93942b11, paperB_d6_readout_summary.tsv 03a3145d3b011e55094ddbed0f7c5235,
a1a2_reference_summary.tsv 8fe7cba39f8fe76e03abfb05d91f4af3, lak_12727660.log
4b22e97eb4240b843fc1ca9c03126e7f, RESULTS_before_6c65d7b.md 3700313c02db18d4488df1ae282c023e; the
recomputed files are written to /projects/algl/dai.hany/cici_20261219 on the cluster.

Check lines, verbatim from the recomputed reports:

- paperB_stats_report.md: `| KT | hscore | gap_frozen_minus_tuned |  | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | 7 | 7 |`
- paperB_stats_report.md: `| KT | logme | gap_frozen_minus_tuned |  | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 | 7 | 7 |`
- paperB_stats_report.md: `| validation, epoch 2 | +0.5153 [+0.2840, +0.7245]; +0.4603 to +0.5873 | 13/21 | 0.0010 [0.0002, 0.0025]; 0.0003 to 0.0012 |`
- paperB_stats_report.md: `| KT | logme, ties as zero | est | +0.0009 [+0.0000, +0.0022]; +0.0005 to +0.0011 | +0.14 [+0.00, +0.35]; +0.08 to +0.21 |`
- c4_lr_sweep_v2_report.md: `| hscore | gap | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.3163 [+0.1259, +0.5272]; +0.2361 to +0.3730 | excludes zero |`
- c4_lr_sweep_v2_report.md: `| logme | gap | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 | +0.3061 [+0.1276, +0.5034]; +0.2302 to +0.3611 | excludes zero |`
- paperB_c3_layer_mean_report.md: `| KT | hscore | last | +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 | +0.2806 |  |`
- paperB_c3_layer_mean_report.md: `| KT | hscore | lmean | +0.7908 [+0.7041, +0.8707]; +0.7679 to +0.8194 | +0.2653 [+0.0714, +0.4694]; +0.1845 to +0.3254 | +0.2806 | 0.01 |`
- paperB_c3_layer_mean_report.md: `| KT | logme | last | +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718 | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 | +0.2806 |  |`
- paperB_d6_readout_report.md: `| R0 logistic, L2 1e-4 (12.10) | hscore | +0.5221 | +0.8027 [+0.7415, +0.8656]; +0.7778 to +0.8274 | +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313 |`
- paperB_d6_readout_report.md: `| R0 logistic, L2 1e-4 (12.10) | logme | +0.4507 | +0.7313 [+0.6139, +0.8401]; +0.6964 to +0.7718 | +0.2806 [+0.1412, +0.4371]; +0.2143 to +0.3313 |`

Corrections:

- PB-15 (14.2, 14.11, 14.12, 14.13). The knowledge-tracing LogME gap (rank correlation with frozen
  performance minus that with the fine-tuned gold, recorded gold) is +0.2806 [+0.1412, +0.4371];
  +0.2143 to +0.3313, not +0.2806 [+0.1412, +0.4388]; +0.2143 to +0.3313, in the LogME row of the
  14.2 table, the recorded-gold column of the 14.11 LogME gap row, the 14.12 KT LogME last-layer row
  and the 14.13 R0 LogME row. The H-score gap keeps +0.2806 [+0.1412, +0.4388] everywhere, including
  14.2's text, which quotes the H-score interval.
- PB-16 (14.5). The KT fine-tuned rank correlation of the validation proxy at epoch 2 is +0.5153
  [+0.2840, +0.7245]; +0.4603 to +0.5873, not +0.5153 [+0.2840, +0.7262].
- PB-17 (14.12). The KT H-score gap on layer-mean scores is +0.2653 [+0.0714, +0.4694]; +0.1845 to
  +0.3254, not +0.2653 [+0.0714, +0.4711], in the table and in the reading; it still lies above
  zero.
- PB-18 (14.11). The C4 report's check line says the recorded gold reproduces "the gap +0.2806
  [+0.1412, +0.4388], both estimators"; with equal-tail intervals that holds for H-score, and
  LogME's is +0.2806 [+0.1412, +0.4371] (PB-15). The C4 recompute writes the same sentence because
  the text is fixed in paperB_c4_lr_sweep.py.
- PB-19 (14.7, 14.9, 14.13). Upper ends that move only below the displayed precision, so their
  displayed values stay: the KT LogME ties-as-zero estimation share of 14.7 and 14.9 (+0.35), the KT
  F1 shift share of 14.9 and of the 14.13 R0 rows (0.31), the 14.13 readout AUC of R0 (0.7264) and
  R1 (0.7270), and the 14.13 R2 H-score estimation part (+0.0008).

_Read: with equal-tail intervals the upper ends in six table cells of 14.2, 14.5 and 14.11 to 14.13
move to the next lower resample (the KT LogME gap to +0.4371, the epoch 2 validation proxy to
+0.7245, the KT H-score layer-mean gap to +0.4694); no point value, lower end or leave-one-out range
changes, no reading's conclusion changes, and every interval said to exclude zero still does._

### 15.18 Paper B: PARC with standardized PCA components (12.21 rescored)

Task: 14.22 and 14.23 found that the recorded PARC (12.21) omits the per-column standardization of
the official code. Harry decided on 2026-12-22 to rescore PARC with it on the knowledge-tracing and
NLP benchmarks. Design: docs/paperB_b8_parc_standardized_design.md (commit ea9614e, 2026-12-22),
committed before the scorers and the report script existed in the repository (commit 70c6013).
Evidence class: pre-specified (O3 to O5 descriptive). Disclosed in the design: the per-case
parc_scaled scores already existed in the tables of 14.22 and 14.23 and their agreement with the
official code was known; no ranking of parc_scaled against a gold is on record before this run.
Runs: 7 knowledge-tracing scoring jobs (12854090 to 12854096), 1 NLP scoring job (12854097) and the
report job 12854098, CPU, 2026-12-23, each COMPLETED 0:0 in sacct.

Files (md5): docs/paperB_b8_parc_standardized_design.md 35e1f427db9cc4f3d797e42a7ac266d9,
scripts/score_parc_scaled_kt.py 48836d9e44dad0920b6cf1a9de7ec7c7, scripts/task4_score_parc_scaled.py
c61b21144be9ed68c1338537f587d17c, analysis/paperB_b8_parc_scaled.py
051e3717ebcce8647f345a8935c07ef2, tests/test_score_parc_scaled_kt.py
da2e488611e593f1d4bcca2d9d7df1ff, tests/test_task4_score_parc_scaled.py
623ec51054d9ce88555105038131f632, tests/test_paperB_b8_parc_scaled.py
5676d7d4a7a375ad50a40dd589ab3d65, src/estimators/parc.py 7a0cc68bd4b9392c70070b31190badc5,
src/estimators/parc_scaled.py bc44ab07fab6d4ea9589f5e8e31db218, analysis/evaluate_estimators.py
932d47edb25ee618c9af0b241e77eb22, analysis/task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5,
analysis/intervals.py 967f98569941d0c66223244dd6698543, report b8_parc_scaled_report.md
9951fdaa62385f09e692ae0490504340.

Recorded lines this concerns, quoted (section in brackets):

- (12.21) "_Read: PARC, in the version fixed before scoring, is weak on both benchmarks."
- (12.21) "rankings run against the fine-tuned gold (rho -0.23; top choice the best in 1 of 21 rankings; 5"
- (12.21) "depth ensemble on a benchmark of diverse architectures; these numbers characterize the core method"
- (14.22) "parc_scaled (in no recorded result) reaches +0.9921 and +0.9976."
- (14.23) "recorded result and not part of the rule; its difference from the official is the PCA-solver part)"

Report by analysis/paperB_b8_parc_scaled.py, headings lowered, the title to ####:

#### Paper B B8: PARC with standardized features

Design docs/paperB_b8_parc_standardized_design.md (outcomes fixed before any parc_scaled ranking was judged). parc_scaled differs from the recorded parc only by standardizing the PCA components (src/estimators/parc_scaled.py lines 23 and 24); same features, probe rows, PCA, gold and evaluators. Means in Decimal from full-precision values, rounded once to 4 dp half away from zero. Intervals: 95% cluster bootstrap, equal-tail, 20000 resamples, seed 0, clusters the 7 KT targets or the 5 NLP tasks; range: leave one cluster out. k of n: above / below / equal zero.

#### Inputs (md5)

- tg1_parc_kt_algebra2005.jsonl 79d7a17779247908f5f60aca72bcae6f
- tg1_parc_kt_algebra2006.jsonl 042568523fa3b24cd7826d8399c9eb8c
- tg1_parc_kt_assist2009.jsonl e7b98c82b1ee1af19fcce299be4d5869
- tg1_parc_kt_assist2017.jsonl 50338441f0699dacd1f61279e957844e
- tg1_parc_kt_bridge2006.jsonl ba9a9deea80a50e2fe2a17a687b731c8
- tg1_parc_kt_ednet.jsonl 10fef3f7fcb6ee9e6dbe0930c5d42eb5
- tg1_parc_kt_junyi.jsonl b08e7ac34a877e28e760b2c77b083c17
- tg1_parc_scaled_kt_algebra2005.jsonl d662b9733c1c77b2434841aac4f7e70b
- tg1_parc_scaled_kt_algebra2006.jsonl ab74aa7693e92225c7fe573391ec94e6
- tg1_parc_scaled_kt_assist2009.jsonl c434d8d4cba040902dcdb300dc194484
- tg1_parc_scaled_kt_assist2017.jsonl 41486db878b99588546a3d54603c5419
- tg1_parc_scaled_kt_bridge2006.jsonl 23623d131d33f355c6d03076d28a0cd9
- tg1_parc_scaled_kt_ednet.jsonl e827cf10c154d4d15aa991de25776622
- tg1_parc_scaled_kt_junyi.jsonl b879adb427bea181d71d98fe2f06d3c0
- benchmark_final/executions.tsv 92a3e5250b50727f911fe6f09d4b225b
- /projects/algl/dai.hany/task4/task4_parc_scores.jsonl 5ebda1c51835cba7eca0b45a4b33e6a6
- /projects/algl/dai.hany/task4/task4_parc_scaled_scores.jsonl 9b965b23e40e834572116c1880e36e07
- benchmark_final/parc_estimators_summary.tsv d2a05f591c19c208778469ba542179ff
- benchmark_final/estimators_summary.tsv a82f6da1cd995a4d13fd4c6a825969a6
- benchmark_final/task4_parc_summary.tsv 9f83da2b69115ea0d0d6d6d406ba102b

#### Checks

- KT: the PARC rows of the evaluation equal parc_estimators_summary.tsv (12.21) apart from timing, and the other 28 rows equal the 12.7 summary.
- NLP: the evaluator on the recorded file reproduces task4_parc_summary.tsv (12.21).
- Mean rho from the cells equals each summary row at 4 dp (8 of 8); the four PARC rows and the own-encoder line equal 12.21.
- Builder-sign rule (15.1): recorded PARC negative picks 6 (pretrained) and 4 (practical).

#### O1 (primary): paired difference rho(parc_scaled) minus rho(parc)

| domain | rankings | clusters | mean difference | 95% interval | leave-one-out range | above / below / equal | reading |
|---|---|---|---|---|---|---|---|
| KT pretrained | 21 | 7 | +0.0952 | [-0.2262, +0.4099] | +0.0119 to +0.2024 | 13 / 7 / 1 of 21 | spans zero: inconclusive, no difference is claimed |
| NLP tuned | 30 | 5 | +0.1405 | [-0.1726, +0.3940] | +0.0506 to +0.2842 | 19 / 8 / 3 of 30 | spans zero: inconclusive, no difference is claimed |

#### O2 (secondary): mean rho of each variant on the same rankings

| domain | estimator | rankings | mean rho | 95% interval | leave-one-out range |
|---|---|---|---|---|---|
| KT pretrained | parc_kt_causal | 21 | -0.2347 | [-0.5017, +0.0323] | -0.3373 to -0.1349 |
| KT pretrained | parc_scaled_kt_causal | 21 | -0.1395 | [-0.2942, -0.0187] | -0.1706 to -0.0694 |
| NLP tuned | parc | 30 | -0.0131 | [-0.3202, +0.3298] | -0.1518 to +0.0744 |
| NLP tuned | parc_scaled | 30 | +0.1274 | [-0.1595, +0.4869] | -0.0476 to +0.2217 |

- KT pretrained, parc_scaled: wholly below zero: the negative ranking of 12.21 does not come from the omitted standardization.
- NLP tuned, parc_scaled: spans zero: inconclusive.
- O2 says nothing about the PCA solver, the probe size or the features, which both variants share.

#### O3 (descriptive): paired difference on the other view and gold

| domain | rankings | mean difference | 95% interval | leave-one-out range | above / below / equal |
|---|---|---|---|---|---|
| KT practical | 21 | +0.1338 | [-0.1871, +0.4297] | +0.0622 to +0.2447 | 14 / 7 / 0 of 21 |
| NLP frozen | 30 | +0.2583 | [+0.1560, +0.3952] | +0.1935 to +0.2902 | 24 / 5 / 1 of 30 |

#### O4 (descriptive): full rows

##### KT (7 targets x 3 estimator seeds)

| estimator | view | rankings | rho | tau | decisive pairs | top-1 | tied with best | mean regret | max regret | negative picks (evaluator sign) | seed stability |
|---|---|---|---|---|---|---|---|---|---|---|---|
| parc_kt_causal | pretrained | 21 | -0.2347 | -0.1973 | 0.3801 | 1/21 | 1/21 | 0.0067 | 0.0103 | 5 | 0.3651 |
| parc_kt_causal | practical | 21 | -0.2596 | -0.2075 | 0.3520 | 1/21 | 1/21 | 0.0092 | 0.0369 | 3 | 0.3878 |
| parc_scaled_kt_causal | pretrained | 21 | -0.1395 | -0.1066 | 0.4304 | 4/21 | 4/21 | 0.0062 | 0.0278 | 5 | 0.1202 |
| parc_scaled_kt_causal | practical | 21 | -0.1259 | -0.0850 | 0.4364 | 4/21 | 4/21 | 0.0061 | 0.0261 | 4 | 0.0884 |

- parc_kt_causal negative picks, evaluator sign / builder sign: pretrained 5 / 6, practical 3 / 4.
- parc_scaled_kt_causal negative picks, evaluator sign / builder sign: pretrained 5 / 6, practical 4 / 5.
- Own-encoder picks: 2/21. PARC's top pretrained candidate per target at seeds 42, 1 and 2: algebra2005 ednet, bridge2006, assist2017; algebra2006 algebra2005, ednet, ednet; assist2009 ednet, assist2017, assist2017; assist2017 own, own, ednet; bridge2006 ednet, algebra2005, ednet; ednet bridge2006, bridge2006, algebra2005; junyi algebra2005, algebra2005, assist2017.
- Own-encoder picks: 3/21. parc_scaled's top pretrained candidate per target at seeds 42, 1 and 2: algebra2005 bridge2006, bridge2006, assist2017; algebra2006 assist2017, assist2017, own; assist2009 own, assist2017, assist2017; assist2017 ednet, algebra2005, ednet; bridge2006 assist2017, assist2017, assist2009; ednet bridge2006, own, algebra2005; junyi bridge2006, bridge2006, assist2017.

##### NLP (10 settings x 3 seeds)

| estimator | gold | rankings | rho | tau | pairwise | top-1 | tied with best | mean regret | max regret | seed stability |
|---|---|---|---|---|---|---|---|---|---|---|
| parc | frozen | 30 | +0.2821 | +0.1968 | 0.6360 | 10/30 | 14/30 | 1.65 | 5.00 | 0.6317 |
| parc | tuned | 30 | -0.0131 | -0.0063 | 0.5107 | 8/30 | 10/30 | 3.87 | 10.00 | 0.6317 |
| parc_scaled | frozen | 30 | +0.5405 | +0.4317 | 0.7249 | 14/30 | 19/30 | 1.06 | 4.61 | 0.5746 |
| parc_scaled | tuned | 30 | +0.1274 | +0.1079 | 0.5714 | 6/30 | 10/30 | 3.33 | 10.00 | 0.5746 |

#### O5 (descriptive): agreement of parc and parc_scaled within each ranking

| domain | rankings | mean Spearman | lowest | highest | same order | top pick changes |
|---|---|---|---|---|---|---|
| KT | 21 | +0.4303 | +0.0000 | +0.8929 | 0/21 | 13/21 |
| NLP | 30 | +0.6583 | -0.0714 | +0.9643 | 0/30 | 13/30 |

KT rankings use the 7 encoders (scratch left out); top pick: highest score, ties broken by candidate name.

Definitions. parc_scaled divides each PCA component by its standard deviation over the probe before
the distances are taken (src/estimators/parc_scaled.py lines 23 and 24); features, probe rows, PCA,
gold and evaluators are those of the recorded parc. Both scorers recompute the recorded parc and the
parc_scaled values of 14.22 and 14.23 within 1e-6 and stop otherwise (design, steps 1 and 2).
Intervals: cluster bootstrap over 7 targets or 5 tasks; two primary tests, one per domain, no
multiplicity correction. The O2 rule reads parc_scaled only. The recorded parc's own
knowledge-tracing interval spans zero, so its negative mean in 12.21 is itself not separated from
zero, and O1 does not show that the two variants differ. Seven and five clusters are few, and a
cluster bootstrap interval can be too narrow with so few; the mean of parc_scaled on knowledge
tracing is close to zero with one target left out. Seed stability on knowledge tracing is lower for
parc_scaled (0.1202) than for parc (0.3651), so its rankings change more across estimator seeds. The
14.22 and 14.23 remarks that parc_scaled is in no recorded result are out of date with this section,
and the 12.21 sentence on the core method holds for a version without the official standardization
step. Limits (design): parc_scaled still differs from the official code in the PCA solver; PCA
dimension and probe size stay as in 12.21; vision PARC (14.19) is not covered. 12.21 is not changed;
which PARC rows Paper B shows is Prof. Hazra's call.

_Read: whether standardizing the PCA components changes PARC's agreement with fine-tuned performance
is not resolved. The paired difference in rank correlation (parc_scaled minus parc) is +0.0952
[-0.2262, +0.4099] on knowledge tracing (13 of 21 rankings above zero) and +0.1405 [-0.1726,
+0.3940] on the NLP tuned gold (19 of 30), both inconclusive. On knowledge tracing the mean rank
correlation of parc_scaled is below zero, -0.1395 [-0.2942, -0.0187] (-0.1706 to -0.0694 with one
target left out), against -0.2347 [-0.5017, +0.0323] for the recorded parc. By the design's rule the
negative ranking of 12.21 then does not come from the omitted standardization; this says that a
negative mean remains with it, not how much of the recorded mean it accounts for. On the NLP tuned
gold parc_scaled is at +0.1274 [-0.1595, +0.4869], inconclusive. Descriptively, agreement with the
frozen NLP gold rises by +0.2583 [+0.1560, +0.3952], and the knowledge-tracing practical view is
inconclusive (+0.1338 [-0.1871, +0.4297]). The two variants order the candidates differently: the
mean Spearman between them is +0.4303 on knowledge tracing and +0.6583 on NLP, and the top pick
changes in 13/21 and 13/30._

### 15.19 Paper B: shrunk H-score against the regularized H-score, knowledge tracing (12.3, 12.7, 15.1)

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
section holds the Paper B part; 15.20 holds the Paper C part.

Files (md5): docs/hscore_regularized_correction_design.md 529e6a70722efcee08c5332f8101f60e,
analysis/hscore_regularized_correction.py 870daa8cb5252d05f33bfb2d711e75af,
tests/test_hscore_regularized_correction.py 811a1ae8d02cdf2fa275cf0e3b33ea26,
src/estimators/hscore.py a52aeac0e6fe032547ce04535dd3492a, src/estimators/hscore_regularized.py
e2f7155ca658f51294ad02466f21bd0b, analysis/evaluate_estimators.py 932d47edb25ee618c9af0b241e77eb22,
analysis/similarity_baseline.py f962ba559aedebcb69eeab0cbe508809, report
hscore_regularized_correction_report.md df6d0a42d31fb74568647d71c4a06213.

Recorded lines this concerns, quoted (section in brackets):

- (12.3) "regret 0.0012 / 0.0103) at rho +0.5238; the largest-source rule has one ranking per target."

Report by analysis/hscore_regularized_correction.py (this section's rows and blocks), headings lowered, the title to ####, "Against" put before a section number:

#### Shrunk H-score against the regularized H-score, Stage 1 route (a)

#### 1. Order change per ranking (descriptive)

Top-1: the highest score, ties to the candidate name (regret_compute.py line 81). Spearman between the two forms over the ranking's candidates, average ranks for ties. Alpha spread: largest minus smallest shrinkage in the ranking.

| rankings | n | top-1 changes | Spearman mean | Spearman min | below 1 | undefined | alpha spread median | alpha spread max |
|---|---|---|---|---|---|---|---|---|
| KT pretrained | 21 | 0/21 | 0.9983 | 0.9643 | 1 | 0 | 0.000620 | 0.001202 |
| KT practical | 21 | 0/21 | 0.9989 | 0.9762 | 1 | 0 | 0.000620 | 0.001202 |
| KT foreign | 21 | 0/21 | 0.9973 | 0.9429 | 1 | 0 | 0.000620 | 0.001199 |

#### 2 and 3. Recomputed numbers and readings

Each changed line: recorded (the reproduction, equal to the recorded outputs), then regularized, at the recorded rounding. Lines that carry input md5s or file names are counted apart and are not results.

##### Against 12.3 (pretrained and practical views)

Reading: order changes, picks do not (rankings: KT pretrained, KT practical; changed result lines 2; provenance lines 0).
- recorded pretrained view: same pick as hscore_kt_causal 21/21; rho +0.5238; top-1 11/21; tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0 (RESULTS.md line none verbatim)
- recorded practical view: same pick as hscore_kt_causal 21/21; rho +0.5170; top-1 11/21; tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0 (RESULTS.md line none verbatim)
- recorded: pretrained view: same pick as hscore_kt_causal 21/21; rho +0.5238; top-1 11/21; tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0
  regularized: pretrained view: same pick as hscore_kt_causal 21/21; rho +0.5187; top-1 11/21; tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0
- recorded: practical view: same pick as hscore_kt_causal 21/21; rho +0.5170; top-1 11/21; tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0
  regularized: practical view: same pick as hscore_kt_causal 21/21; rho +0.5136; top-1 11/21; tied with best 14/21; regret 0.0012 / 0.0103; negative picks 0

##### Against 12.7 foreign-source view

Reading: order changes, picks do not (rankings: KT foreign; changed result lines 1; provenance lines 0).
- recorded | hscore_shrunk_kt_causal | 21 | +0.3660 | 14/21 | 14/21 | 0.0024 / 0.0233 | 0 | (RESULTS.md line 901)
- recorded foreign-view maximum regret 0.0233: assist2017 seed 42 picks src:bridge2006 (RESULTS.md line none verbatim)
- recorded: | hscore_shrunk_kt_causal | 21 | +0.3660 | 14/21 | 14/21 | 0.0024 / 0.0233 | 0 |
  regularized: | hscore_shrunk_kt_causal | 21 | +0.3578 | 14/21 | 14/21 | 0.0024 / 0.0233 | 0 |

##### Against 15.1 PB-1 negative picks

Reading: order changes, picks do not (rankings: KT pretrained, KT practical, KT foreign; changed result lines 0; provenance lines 0).
- recorded | estimators_cells.tsv | hscore_shrunk_kt_causal | practical | 21 | 0 | 0 | 0 |  | (RESULTS.md line 7634)
- recorded | estimators_cells.tsv | hscore_shrunk_kt_causal | pretrained | 21 | 0 | 0 | 0 |  | (RESULTS.md line 7635)
- recorded | similarity_cells.tsv | hscore_shrunk_kt_causal | foreign | 21 | 0 | 0 | 0 |  | (RESULTS.md line 7701)

Reading the copied blocks: "recorded" is the reproduction, equal to the recorded output;
"regularized" is the same recorded code on H_alpha = (1.0 - shrinkage) * score
(src/estimators/hscore_regularized.py line 12), with the recorded estimator names kept; RESULTS.md
line numbers are at md5 527e8d88, and "line none verbatim" means that no line holds the string as
written. The report's opening paragraphs, md5 lists and its section 4 (a number search with mostly
false hits) are not copied; 12.3, 12.7 and 15.1 were read in full instead. The one sentence that
quotes a changed number is the 12.3 one above (+0.5238, now +0.5187); in 12.7 only the table row
changes. The recorded shrunk form was slightly above plain H-score in rank correlation in two views
(12.3 pretrained: +0.5238 against +0.5221; 12.7: +0.3660 against +0.3578); the regularized form is
slightly below it in the first (+0.5187) and prints the same in the second (+0.3578). No interval
was computed for any of these differences. Each change comes from one ranking of 21 in which the
order below the top changes. Not recomputed, because alpha is not stored (design, stages 2 and 3):
the shrunk rows of 13, 13.1 and 14.12; 14.12 also prints the recorded +0.5238 for the last layer on
knowledge tracing. Which form Paper B calls shrunk H-score is Prof. Hazra's call.

_Read: on knowledge tracing the published form changes no pick. The top candidate is the same in 21
of 21 rankings in each view, still the pick of plain H-score in 21/21 in the pretrained and
practical views, and top-1 agreement, regret and negative picks are unchanged. Only the rank
correlation moves: +0.5238 to +0.5187 (pretrained), +0.5170 to +0.5136 (practical) and +0.3660 to
+0.3578 (foreign sources). The shrinkage varies little across candidates here (largest spread
0.001202). The shrunk rows of 13, 13.1 and 14.12 are not recomputed, so for them the effect is
unknown._

### 15.24 Text corrections from a second read: section 12.18

Task and evidence class as in 15.23: post hoc text corrections from the read of 2026-12-26, no run,
no new analysis, no recorded value changed, and the section is not edited.

Corrections:

- (12.18) "is the only method whose difference from H-score excludes zero" True for the all-tasks
  column of supplement A. In the column for AG News, MNLI and QNLI it is the reverse: the early
  leader's difference excludes zero at epochs 1, 2 and 3 (-1.38 [-3.07, -0.46], -1.93 [-3.22,
  -0.44], -2.08 [-3.26, -0.17]) and the best-average rule's does not (-1.56 [-2.61, +0.00]). That
  column rests on three tasks; both columns were added after the results.

_Read: in 12.18 the best-average rule is the only method whose difference from H-score excludes zero
over all five tasks, but on AG News, MNLI and QNLI alone the early leader's excludes zero at all
three epochs and the best-average rule's does not. No recorded value changes._

### 15.27 Paper B: two BloodMNIST rates of the C6 gold (14.14, 14.15, 14.20)

Task: correct two fine-tuned golds of the C6 vision benchmark that do not follow its own rule, found
on 2026-12-27 while the vision extension was prepared. The rule takes the rate with the highest mean
validation accuracy and the smaller rate on a tie; gold_cell() of analysis/paperB_c6_vision.py (line
150) compares the means as floating-point numbers, so two rates with the same number of correct
validation images can differ in the last digit. Evidence class: post hoc correction by the rule of
14.14, found without test accuracies and fixed in docs/paperB_vision_extension_amendment1.md (commit
deabe99) after 14.14 was recorded and before any run of experiments 1 and 2 of the vision extension.
analysis/paperB_c6_tie_correction.py (commit 7d6ef9f) reruns the recorded scripts of 14.14, 14.15
and 14.20 with the two rates chosen by the number of correct images and stops unless exactly these
two cases of the gold table change; no model was trained. Before its commit it was tried on the Mac
with run values rebuilt from the recorded gold table and, for the two models, their recorded
accuracies at 1e-5 and 3e-5, and without 14.15; the values here are from the cluster run on the
saved predictions (job 13040188), whose reports for 14.14, its post-hoc part and 14.20 equal those
of the trial, apart from the command line that the 14.14 report prints. The earlier sections are not
edited. 14.18 (CIFAR-100 and EuroSAT only) and 14.19 (standard zoo only) do not use the two golds.
In experiment 1 of the vision extension, 'before' is the gold by this rule.

Files (md5): docs/paperB_vision_extension_amendment1.md 41d69a735d3b86f02c1aa14f9e315c2b,
analysis/paperB_c6_tie_correction.py 5398d49f81bc8abdd5f9214e91e48af2,
tests/test_paperB_c6_tie_correction.py 09d7ac43c86c25d02aa18bc1e867066b,
analysis/paperB_c6_vision.py 78e40705383c134c0124ff3aef0dcf02, analysis/paperB_c6_posthoc.py
d258ffae6ac0d66e91ee71e32465dc2e, analysis/paperB_c7_estimators.py 929c4aebe7ba7121c994350821a6ae82,
analysis/paperB_stats_new.py 996127d97961d2065f16060c79bf3772, report correction.md
d7524ff914af3e96fa6b3853d67c8548 (folder benchmark_final/paperB_additional/tie_correction).

Corrections to 14.14, 14.15 and 14.20:

- (14.14) "| hetero | bloodmnist | 1e-05 x3, 3e-05 x7, 0.0001 x2 | 5 of 12 |":
  vit_base_patch16_clip_224.laion2b has 5,100 correct validation images over 3 seeds at both 1e-5
  and 3e-5, and convnext_base.clip_laion2b has 5,094 at both. By the rule both take 1e-5, not 3e-5:
  1e-05 x5, 3e-05 x5, 0.0001 x2, and 7 of 12 at a grid edge. Their golds are 98.9964 (was 99.0256)
  and 98.9574 (was 99.0743).
- (14.14) "on BloodMNIST larger on the mean gold (-0.1333 against 0.2273) but in only 1 of 3 seeds":
  -0.0595 against 0.2273. The rest of the sentence stands, 1 of 3 seeds included.
- (14.14) "they span 0.15 points (standard) and 0.24 (heterogeneous) across models"; (14.14) "(ratio
  1.85 and 1.19;"; (14.14) "(single-seed rho_ref -0.6277 to 0.2772 in the heterogeneous zoo)";
  (14.14) "0.19 against 0.15)": Heterogeneous values: 0.25 points, ratio 1.22, single-seed rho_ref
  -0.4725 to 0.1818, and 0.19 against 0.16. The standard-zoo values stand.
- (14.14) "| hetero | bloodmnist | hscore | +0.9371 | -0.1509 | +1.0879"; (14.14) "| hetero |
  bloodmnist | logme | +0.9371 | -0.1684 | +1.1055": rho_tuned -0.0701 and gap +1.0071 for H-score,
  rho_tuned +0.0070 and gap +0.9301 for LogME. Picks, top-1 and regrets stand.
- (14.14) "| hetero | bloodmnist | hscore | 0.19 | +0.00 | 1.3115 | +0.0000 |"; (14.14) "| hetero |
  bloodmnist | logme | 0.19 | +0.00 | 1.3115 | +0.0000 |": Outcome 4, shift normalized 1.2121 for
  both. analysis/make_paperB_f1_vision.py reads the recorded table of 14.14, so its figure shows
  1.3115.
- (14.15) "where the frozen reference itself has rho_ref -0.1333 against the gold, the gap is
  largest for SFDA (+1.2177), PED (+1.2111) and LEAD (+0.7730), as for H-score (+1.0879) and LogME
  (+1.1055); TransRate's gap there is +0.0301"; (14.15) "| standard | bloodmnist | lead | 11 |
  +0.7273 | +0.0455 | +0.6818": rho_ref -0.0595; SFDA +1.1752, PED +1.1649, H-score +1.0071 and
  LogME +0.9301, still the largest of their 8 cells. LEAD's gap there is +0.6608, so its largest is
  now standard BloodMNIST (+0.6818, the row quoted second, which stands). TransRate's gap there is
  +0.2620; its largest stays heterogeneous Pets. GBC's gap there is +0.5032 (was +0.4993).
- (14.15) "TransRate has 3, 5 and 5 cells"; (14.15) "H1 holds for SFDA 4, GBC 3, TransRate 3, PED 2
  and LEAD 1"; (14.15) "LEAD 2 and TransRate 0 (opposite 3)": TransRate has 3, 5 and 6 cells. H1
  holds for TransRate on 4 of 4 targets (was 3), and H2 in the heterogeneous zoo on 1 (was 0;
  opposite 3 stands). In the table of Outcome 3, LEAD's opposite count for H1 is 3 (was 2) and
  TransRate's is 0 (was 1).
- (14.20) "On the heterogeneous zoo it is +0.3992 [+0.0490, +0.8317] and +0.3782 [+0.0280, +0.8466],
  both above 0 with leave-one-target-out ranges that stay above 0 (+0.1696 to +0.5206 and +0.1358 to
  +0.5090): rho_frozen +0.8916 for both against rho_tuned +0.4924 and +0.5134": +0.3790 [+0.0490,
  +0.7711] and +0.3344 [+0.0280, +0.7150], both still above 0, with leave-one-target-out ranges
  +0.1696 to +0.4937 and +0.1358 to +0.4505; rho_tuned +0.5126 and +0.5572. rho_frozen stands.

Report by analysis/paperB_c6_tie_correction.py, its title replaced by this heading and its
headings lowered two levels:

Rule: docs/paperB_vision_extension_amendment1.md (41d69a735d3b86f02c1aa14f9e315c2b). Validation accuracies are compared as numbers of correct images, the smaller rate wins a tie. The recorded scripts are rerun unchanged with the corrected gold; every other row of the gold table is equal to the recorded one.

| zoo | target | model | recorded rate | rate by the rule | recorded gold | corrected gold | correct test images over 3 seeds |
|---|---|---|---|---|---|---|---|
| hetero | bloodmnist | vit_base_patch16_clip_224.laion2b | 3e-05 | 1e-05 | 99.0256 | 98.9964 | 10,160 of 10,263 |
| hetero | bloodmnist | convnext_base.clip_laion2b | 3e-05 | 1e-05 | 99.0743 | 98.9574 | 10,156 of 10,263 |

#### Section 14.14: 6 of 143 lines change

Gold rates:

| version | zoo | target | rate counts | at a grid edge |
|---|---|---|---|---|
| recorded | hetero | bloodmnist | 1e-05 x3, 3e-05 x7, 0.0001 x2 | 5 of 12 |
| corrected | hetero | bloodmnist | 1e-05 x5, 3e-05 x5, 0.0001 x2 | 7 of 12 |

Outcome 1. Frozen-to-fine-tuned shift (oracle rho; lower is a larger shift):

| version | zoo | target | rho_ref, mean gold | single-seed range | reference pick | top-1 | regret (points) | random-pick regret |
|---|---|---|---|---|---|---|---|---|
| recorded | hetero | bloodmnist | -0.1333 | -0.6277 to 0.2772 | vit_base_patch16_224.dino | no | 0.19 | 0.15 |
| corrected | hetero | bloodmnist | -0.0595 | -0.4725 to 0.1818 | vit_base_patch16_224.dino | no | 0.19 | 0.16 |

Outcome 2. Estimators against the frozen reference and the gold (mean gold):

| version | zoo | target | estimator | rho_frozen | rho_tuned | gap (single-seed range) | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|
| recorded | hetero | bloodmnist | hscore | +0.9371 | -0.1509 | +1.0879 (+0.7336 to +1.4407) | vit_base_patch16_224.dino | no | 0.19 |
| corrected | hetero | bloodmnist | hscore | +0.9371 | -0.0701 | +1.0071 (+0.8042 to +1.2995) | vit_base_patch16_224.dino | no | 0.19 |
| recorded | hetero | bloodmnist | logme | +0.9371 | -0.1684 | +1.1055 (+0.7160 to +1.4832) | vit_base_patch16_224.dino | no | 0.19 |
| corrected | hetero | bloodmnist | logme | +0.9371 | +0.0070 | +0.9301 (+0.7622 to +1.2462) | vit_base_patch16_224.dino | no | 0.19 |

Outcome 4. F1 vision bars (mean gold; definition of RESULTS.md 14.7):

| version | zoo | target | estimator | shift | estimation | shift normalized | estimation normalized |
|---|---|---|---|---|---|---|---|
| recorded | hetero | bloodmnist | hscore | 0.19 | +0.00 | 1.3115 | +0.0000 |
| corrected | hetero | bloodmnist | hscore | 0.19 | +0.00 | 1.2121 | +0.0000 |
| recorded | hetero | bloodmnist | logme | 0.19 | +0.00 | 1.3115 | +0.0000 |
| corrected | hetero | bloodmnist | logme | 0.19 | +0.00 | 1.2121 | +0.0000 |

#### Section 14.14, post hoc: 2 of 58 lines change

1. Heterogeneous zoo without convnextv2_base.fcmae (11 models):

| version | target | rho_ref, 12 models | rho_ref, 11 models | hscore gap, 12 | hscore gap, 11 | logme gap, 12 | logme gap, 11 |
|---|---|---|---|---|---|---|---|
| recorded | bloodmnist | -0.1333 (-0.6277 to 0.2772) | -0.3196 (-0.6745 to 0.1507) | +1.0879 (+0.7336 to +1.4407) | +1.2515 (+0.8634 to +1.4587) | +1.1055 (+0.7160 to +1.4832) | +1.2743 (+0.8406 to +1.5049) |
| corrected | bloodmnist | -0.0595 (-0.4725 to 0.1818) | -0.1777 (-0.4502 to 0.1091) | +1.0071 (+0.8042 to +1.2995) | +1.1004 (+0.8818 to +1.2524) | +0.9301 (+0.7622 to +1.2462) | +1.0184 (+0.8364 to +1.1827) |

2. Seed spread against the spread of the gold across models:

| version | zoo | target | lowest | highest | range | SD across models | best minus second | mean seed SD | ratio |
|---|---|---|---|---|---|---|---|---|---|
| recorded | hetero | bloodmnist | 98.97 | 99.21 | 0.24 | 0.08 | 0.02 | 0.09 | 1.19 |
| corrected | hetero | bloodmnist | 98.96 | 99.21 | 0.25 | 0.08 | 0.02 | 0.10 | 1.22 |

#### Section 14.15: 11 of 154 lines change

Reading (design rule: gap > 0 on at least 6 of 8 cells, the gap holds; at most 2, no gap; otherwise mixed; mean gold):

| version | estimator | cells with gap > 0 | reading | single-seed counts (seeds 42, 1, 2) |
|---|---|---|---|---|
| recorded | transrate | 6 of 8 | the gap holds | 3, 5, 5 |
| corrected | transrate | 6 of 8 | the gap holds | 3, 5, 6 |

Outcomes 1 and 2. Against the frozen reference and the gold (mean gold):

| version | zoo | target | estimator | n | rho_frozen | rho_tuned | gap (single-seed range) | tau_w | pick | top-1 | regret |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recorded | hetero | bloodmnist | hscore | 12 | +0.9371 | -0.1509 | +1.0879 (+0.7336 to +1.4407) | -0.0466 | vit_base_patch16_224.dino | no | 0.19 |
| corrected | hetero | bloodmnist | hscore | 12 | +0.9371 | -0.0701 | +1.0071 (+0.8042 to +1.2995) | +0.0222 | vit_base_patch16_224.dino | no | 0.19 |
| recorded | hetero | bloodmnist | logme | 12 | +0.9371 | -0.1684 | +1.1055 (+0.7160 to +1.4832) | -0.0624 | vit_base_patch16_224.dino | no | 0.19 |
| corrected | hetero | bloodmnist | logme | 12 | +0.9371 | +0.0070 | +0.9301 (+0.7622 to +1.2462) | +0.0512 | vit_base_patch16_224.dino | no | 0.19 |
| recorded | hetero | bloodmnist | sfda | 12 | +0.9510 | -0.2667 | +1.2177 (+0.8598 to +1.5646) | -0.1491 | vit_base_patch16_224.dino | no | 0.19 |
| corrected | hetero | bloodmnist | sfda | 12 | +0.9510 | -0.2242 | +1.1752 (+0.9122 to +1.4769) | -0.0796 | vit_base_patch16_224.dino | no | 0.19 |
| recorded | hetero | bloodmnist | ped | 12 | +0.8392 | -0.3719 | +1.2111 (+0.8041 to +1.6123) | -0.1858 | vit_base_patch16_224.dino | no | 0.19 |
| corrected | hetero | bloodmnist | ped | 12 | +0.8392 | -0.3257 | +1.1649 (+0.8671 to +1.4964) | -0.1237 | vit_base_patch16_224.dino | no | 0.19 |
| recorded | hetero | bloodmnist | transrate | 12 | +0.4196 | +0.3895 | +0.0301 (-0.1891 to +0.2423) | +0.4710 | convnext_base.fb_in22k_ft_in1k | yes | 0.00 |
| corrected | hetero | bloodmnist | transrate | 12 | +0.4196 | +0.1576 | +0.2620 (+0.0104 to +0.4622) | +0.3137 | convnext_base.fb_in22k_ft_in1k | yes | 0.00 |
| recorded | hetero | bloodmnist | gbc | 12 | +0.6993 | +0.2000 | +0.4993 (+0.3505 to +0.9440) | +0.1494 | vit_base_patch16_224.dino | no | 0.19 |
| corrected | hetero | bloodmnist | gbc | 12 | +0.6993 | +0.1961 | +0.5032 (+0.3712 to +0.9267) | +0.2018 | vit_base_patch16_224.dino | no | 0.19 |
| recorded | hetero | bloodmnist | lead | 12 | +0.6993 | -0.0737 | +0.7730 (+0.5818 to +1.3377) | -0.2308 | vit_base_patch16_224.augreg_in21k_ft_in1k | no | 0.24 |
| corrected | hetero | bloodmnist | lead | 12 | +0.6993 | +0.0385 | +0.6608 (+0.5053 to +1.1612) | -0.1218 | vit_base_patch16_224.augreg_in21k_ft_in1k | no | 0.24 |

Outcomes 1 and 2. Against the frozen reference and the gold (mean gold):

- recorded: Frozen reference against the gold (C6 Outcome 1, oracle rho on the mean gold): standard cifar100 0.7455; standard pets 0.8364; standard eurosat 0.4749; standard bloodmnist 0.2273; hetero cifar100 0.8741; hetero pets 0.7692; hetero eurosat 0.7123; hetero bloodmnist -0.1333.
- corrected: Frozen reference against the gold (C6 Outcome 1, oracle rho on the mean gold): standard cifar100 0.7455; standard pets 0.8364; standard eurosat 0.4749; standard bloodmnist 0.2273; hetero cifar100 0.8741; hetero pets 0.7692; hetero eurosat 0.7123; hetero bloodmnist -0.0595.

Outcome 3. C6 hypothesis comparisons on the gap, per added estimator:

| version | estimator | H1 holds | H1 opposite | H2 standard holds | H2 standard opposite | H2 hetero holds | H2 hetero opposite |
|---|---|---|---|---|---|---|---|
| recorded | transrate | 3/4 | 1/4 | 3/4 | 1/4 | 0/4 | 3/4 |
| corrected | transrate | 4/4 | 0/4 | 3/4 | 1/4 | 1/4 | 3/4 |
| recorded | lead | 1/4 | 2/4 | 3/4 | 0/4 | 2/4 | 2/4 |
| corrected | lead | 1/4 | 3/4 | 3/4 | 0/4 | 2/4 | 2/4 |

#### Section 14.20: 5 of 203 lines change

D2 on C6: target-level intervals for the headline numbers (mean gold):

| version | zoo | estimator | quantity | value [interval]; leave-one-target-out range | targets | dropped resamples |
|---|---|---|---|---|---|---|
| recorded | hetero | hscore | rho_tuned | +0.4924 [+0.0931, +0.8392]; +0.3721 to +0.7068 | 4 | 0 |
| corrected | hetero | hscore | rho_tuned | +0.5126 [+0.1538, +0.8392]; +0.3991 to +0.7068 | 4 | 0 |
| recorded | hetero | hscore | gap | +0.3992 [+0.0490, +0.8317]; +0.1696 to +0.5206 | 4 | 0 |
| corrected | hetero | hscore | gap | +0.3790 [+0.0490, +0.7711]; +0.1696 to +0.4937 | 4 | 0 |
| recorded | hetero | logme | rho_tuned | +0.5134 [+0.0887, +0.8846]; +0.3815 to +0.7406 | 4 | 0 |
| corrected | hetero | logme | rho_tuned | +0.5572 [+0.2203, +0.8846]; +0.4399 to +0.7406 | 4 | 0 |
| recorded | hetero | logme | gap | +0.3782 [+0.0280, +0.8466]; +0.1358 to +0.5090 | 4 | 0 |
| corrected | hetero | logme | gap | +0.3344 [+0.0280, +0.7150]; +0.1358 to +0.4505 | 4 | 0 |
| recorded | hetero | reference | rho_tuned | +0.5556 [+0.0923, +0.8337]; +0.4494 to +0.7852 | 4 | 0 |
| corrected | hetero | reference | rho_tuned | +0.5740 [+0.1476, +0.8337]; +0.4740 to +0.7852 | 4 | 0 |

Corrected files (md5):

- paperB_c6_posthoc_report.md 932d3a206b2c08a1073aef22b11eb3e2
- paperB_c6_vision.tsv 459b7fc96d85f6489419aa9fc498b810
- paperB_c6_vision_gold.tsv 8eb6cad9bb9c49acc264eec4eaf4b6d7
- paperB_c6_vision_report.md 2151a2c2dece89a2fa0809df6e9d57e2
- paperB_c7_estimators.tsv 6eef97b8a47e10a542b3e1224f8b3d41
- paperB_c7_estimators_report.md 56caeac5c0d6fc9fa9fbaf8a4a7014b1
- paperB_stats_new.tsv d80e0e8d4aa5944bde5fbd6878eafd2f
- paperB_stats_new_report.md 7ff5461b5f2b7951fa47a1a5b81ac49f

_Read: two of the 92 golds of 14.14 were taken at 3e-5 where the rule of 14.14 gives 1e-5, both in
the heterogeneous zoo on BloodMNIST. The readings of 14.14 (H1 Mixed, H2 Supported in both zoos), of
14.15 (the gap holds for all five added estimators, LogME mixed) and of 14.20 (both heterogeneous
mean gaps above 0) do not change; the Outcome 3 counts of 14.15 change for TransRate and LEAD. The
mean gaps are smaller, +0.3790 for H-score (was +0.3992) and +0.3344 for LogME (was +0.3782). On
this target two exact ties move rho_ref from -0.1333 to -0.0595 and TransRate's gap from +0.0301 to
+0.2620, in line with the note in 14.14 that its golds are nearly equal._

