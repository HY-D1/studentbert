# Other papers (Paper A, LAK, TLT, Papers D and E): sections outside Papers B and C

Generated from RESULTS.md (md5 c872a66d13f108235040155aa05bd8fa) by tools/split_results_by_paper.py. Do not edit: RESULTS.md stays the record, and every section below is copied from it unchanged. Sections, with the md5 of their text:

- 1: 6cbefe62839a6584fd0fe22184804b29
- 1.1: dd4d8bd7185a656b88f805284d1d9ddf
- 2: 05cf52be1ee9aab2b1006a6260876f84
- 2.1: 38b7d6c369daced45af1b841f744bac0
- 2.2: e12e8813515cf63f01652f29bbd2b990
- 3: 64b4ae6ddaf2e0334a1924f2f2ce1d0e
- 3.1: 0d23881400ac88a01ae1f55478ed6e29
- 3.2: a4b4934446f9a41124372a9def75bddf
- 3.3: 332dd6891cc1bfcf8b8409c279dca46a
- 4: e76ce0979236d8395af51dd2b866c257
- 5: 03db38e6e5c1db3973fe88507f9e9b4b
- 6: bb604112198cb8eadabbfd72225b66e1
- 6.1: a8fbf9cea16d2edc5c32793dfa3d06ff
- 6.2: 04b6bc4a2834a2260235b0d68777f16a
- 7: 20ce5944a64fdfe5aeb7ec6dba176597
- 8: 56661725a37010deb55067ad648532a5
- 8.1: ec070cab990f87cf344397ea4640be75
- 8.2: 217c539008c401da79848722179e2d33
- 9: 001d7f796924c22c1e5ba69b2a7d06f9
- 10: c826dccc0aaaa8068c37b25ca875ae96
- 11: 653fe9217873cd5723f24a6aac26f52e
- 11.1: ab948da478cf648b544f594e282e941c
- 12.2: cfb8a894a27caed48851d69e0ab2ffca
- 15.4: 51f16669bcb828773e05ba3cc76811dc
- 15.8: 124935e024c1058369acf88ad9108144
- 15.11: 59a811f0224ec89b544c756624c2a75e
- 15.12: 8a63bb51e03dd1c64a8bbd303227efa9
- 15.13: 991cda6411c66c16d72ab23c04a67e07
- 15.14: 9446308250bf60ed8732741fc1f5e5eb
- 15.15: a5cbed6230664a6008f376be5968f881
- 15.16: a10814e96692074507e9f995dd10964e
- 15.21: ba15c7003612e839ff4b056dc70b7872
- 15.22: 4d3f5c46cf6560d7125aec7b46366add
- 15.23: da7da5382f9fba07e8cb341e54056a31
- 15.25: baf91858458117ad77cb5f6db9428e9e
- 15.26: 2e64bd9470cf5179d9c96f2f2afbfdad

---

## 1. Baseline table (7 datasets) 

HAND-PATCHED 2026-09-05 by tools/patches/patch_results_base2.py. `collect_all_results.py` does NOT regenerate this section and WILL overwrite it. Update the collector before running it again, or re-apply this patch afterwards.

Knowledge-tracing test AUC, mean over 6 seeds (42, 1, 2, 3, 4, 5), parsed from logs. Baselines come from the `base2_` campaign: one run per log, budget matched to the EduBERT row on that dataset (ASSIST2017 its full 1,366 training students, EdNet 20,000, Junyi 40,000, other four `--n_students 100000` which is their full split), 30 epochs, best checkpoint by validation. EduBERT-pretrained is in-domain for the original 3 and the EdNet-source full-objective encoder for the 4 newer sets. Final column is pretrained minus scratch paired by seed, 20,000-resample bootstrap CI, then seeds in the direction of the mean.

| Dataset | DKT | AKT | SAINT+ | scratch | EduBERT-pt | pt - scratch (95% CI) |
|---|---|---|---|---|---|---|
| ASSIST2017 | **0.6974** | 0.6519 | 0.6290 | 0.6697 | 0.6927 | +0.0231 [+0.0220,+0.0239] 6/6 |
| EdNet | 0.6799 | 0.6721 | **0.6860** | 0.6777 | 0.6846 | +0.0070 [+0.0066,+0.0075] 6/6 |
| Junyi | 0.7586 | 0.7534 | **0.7985** | 0.7572 | 0.7581 | +0.0010 [+0.0008,+0.0012] 6/6 |
| Algebra2005 | 0.7985 | 0.7756 | **0.8265** | 0.7806 | 0.7873 | +0.0067 [-0.0033,+0.0229] 2/6 |
| Bridge2006 | 0.7946 | 0.7731 | **0.8534** | 0.7733 | 0.7752 | +0.0018 [+0.0003,+0.0034] 4/6 |
| ASSIST2009 | **0.8762** | 0.8625 | 0.8406 | 0.8698 | 0.8699 | +0.0001 [-0.0011,+0.0016] 3/6 |
| Algebra2006 | 0.8028 | 0.7741 | **0.8748** | 0.7867 | 0.7897 | +0.0029 [+0.0016,+0.0044] 6/6 |

_Read: bold is the highest AUC in the row. SAINT+ is highest on 5 of 7, DKT on 2, EduBERT-pretrained on 0. Pretrained beats scratch on all 7 but only 5 of 7 intervals exclude zero: Algebra2005 (2/6 seeds, scratch pstdev 0.0144) and ASSIST2009 do not. AKT is lowest on 5 of 7, and SAINT+ is lowest on ASSIST2017 and ASSIST2009. CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py): five cells recomputed from per-seed W&B values at full precision (EdNet AKT and gain, Junyi SAINT+, Bridge2006 DKT, ASSIST2009 DKT, Algebra2006 scratch), and the AKT count corrected from 6 to 5. Target budgets differ by row, so rows are comparable within themselves and not with each other. SUPERSEDES the earlier recorded table, in which DKT on ASSIST2017 read 0.690 against a measured 0.6974; that error flipped which model leads the row._

**Agreement with the earlier 3-seed cross-check:** the 12 cells it covered (DKT/AKT/scratch on the 4 newer datasets) reproduce here to within 0.0009, so the two campaigns agree and `base2_` is preferred only because it is 6 seeds, budget matched, and one run per log.

**SAINT+ leakage check, not assumed:** `src/models/saint_plus.py` lines 79-80 build the decoder response stream as START at position 0 and correct[t-1] at position t, with causal masks on encoder, decoder target and memory, so no position sees its own answer.

**SAINT+ response-time caveat (read from `src/models/saint_plus.py`, 2026-09-30):** the leakage check above covers the answer only. The response-time bin is added to the encoder input unshifted (line 74) and the causal mask admits the diagonal, so the timing of the response being predicted is in scope for its own prediction. DKT and AKT do not read the time bin, and EduBERT predicts step t+1 from position t, so none of them sees the target step's timing. The size of the effect on the SAINT+ cells has not been measured.

**Epoch budget per column (log check 2026-09-30, 6 completed logs per condition):** DKT, AKT and SAINT+ `base2_<model>_<ds>` 30 epochs on all 7. scratch and EduBERT-pt: assist2017 `kt_assist_{scratch,indomain}_n3000` 20 epochs at 1,366 train students (the 3,000 request exceeds the split); ednet and junyi `w7_ktfull_<ds>_{scratch,indomain}` 20 epochs; the 4 newer datasets `w8_scratch_<ds>` and `w8_{algabl,bridgeabl,a09abl,alg06abl}_full` 30 epochs. `w7_ktfull_ednet_scratch` seed 42 also has an empty log (job 8176342, 0 epochs) superseded by job 8176348. Superseded campaigns that feed no cell: `w6_akt_baseline` (AKT, assist2017, 100 epochs, seeds 42, 1 and 2, three runs in one log) and `dktclean` (DKT, assist2017, 20 epochs, one run, no --seed).

### 1.1 SAINT+ per-seed KT test AUC, base2 campaign (logs + W&B full precision)

Runs `base2_saint_<ds>_seed{42,1,2,3,4,5}`: 42 of 42 completed, one completed log per seed (43 logs found; the extra one is an attempt that ended before logging). Every run trained 30 epochs (30 epoch lines in each log; W&B config epochs=30, dropout 0.1, batch_size 64). Values are W&B `test/auc` matched by run id, never by name, rounded once to 4 dp; each agrees with its log banner within 5e-5. Mean and population SD from the unrounded values. Produced by `analysis/saint_base2_table.py` (exit 0, 2026-09-30).

| Dataset | s42 | s1 | s2 | s3 | s4 | s5 | mean ±pstdev |
|---|---|---|---|---|---|---|---|
| assist2017 | 0.6286 | 0.6290 | 0.6275 | 0.6322 | 0.6274 | 0.6293 | 0.6290 ±0.0016 |
| ednet | 0.6863 | 0.6867 | 0.6850 | 0.6857 | 0.6863 | 0.6859 | 0.6860 ±0.0005 |
| junyi | 0.7985 | 0.7983 | 0.7994 | 0.7983 | 0.7983 | 0.7979 | 0.7985 ±0.0005 |
| algebra2005 | 0.8420 | 0.8369 | 0.8391 | 0.8270 | 0.7800 | 0.8340 | 0.8265 ±0.0213 |
| bridge2006 | 0.8521 | 0.8552 | 0.8531 | 0.8544 | 0.8547 | 0.8510 | 0.8534 ±0.0015 |
| assist2009 | 0.8363 | 0.8423 | 0.8413 | 0.8416 | 0.8409 | 0.8411 | 0.8406 ±0.0019 |
| algebra2006 | 0.8762 | 0.8741 | 0.8760 | 0.8748 | 0.8741 | 0.8734 | 0.8748 ±0.0010 |

Model and training (`scripts/train_baseline.py` line 206, `src/models/saint_plus.py`): encoder-decoder transformer, 2 encoder and 2 decoder layers, d_model 256, 8 heads, d_ff 1,024, dropout 0.1, max_len 512; Adam lr 1e-3, batch 64, linear warm-up over the first 10% of steps then linear decay (`--warmup_frac` default 0.1, not overridden by `slurm/generators/gen_baselines_uniform.sh`, so it applies to DKT, AKT and SAINT+ alike); best checkpoint by validation AUC.

_Read: every mean reproduces the SAINT+ column of section 1. Algebra2005 is the one high-variance cell (pstdev 0.0213): seed 4 at 0.7800 against 0.8270 to 0.8420 for the other five; excluding it gives 0.8358. Either value is above DKT on that row (0.7985). `slurm/run_saint_100.sbatch` (100 epochs, assist2017 only, run_type baseline) is a superseded campaign and feeds no cell._

---
## 2. Source comparison: scale > granularity  

- **Central finding (parsed from logs, 6 seeds):** ranking cross-dataset sources by pretraining corpus size reproduces the observed transfer ordering on all 3 targets. Source sizes are TRAINING-SPLIT students, since pretraining reads the train split only: ASSIST 1,366, Junyi 49,153, EdNet 353,597. On the EdNet target, ASSIST (closest granularity, 102 skills vs 142) gives -0.0004 CI [-0.0016,+0.0009] 2/6, so it does not transfer at all, while Junyi (1,326 skills, far granularity) gives +0.0043 6/6. On the Junyi target ASSIST gives -0.0012 CI [-0.0020,-0.0001] 1/6, so there it costs accuracy. CAVEAT: for the ASSIST2017 target the N=3000 condition is its FULL training split, since 1,366 < 3000, so that column is not a reduced-data condition.
- **Loss != transfer (parsed from pretrain logs):** best mlm_loss is EdNet 2.8784, Junyi 1.6294, ASSIST2017 1.1236, the exact inverse of the transfer ordering. CAVEAT: these losses are not directly comparable across datasets because the label spaces differ; chance-level skill loss ln(K+1) is 4.63 (ASSIST2017), 4.96 (EdNet), 7.19 (Junyi).
- **Moderator:** sequence density (practice-per-skill) - see section 5.

---
### 2.1 Source comparison at N=3000, all 3 targets (KT test AUC, parsed from logs, 6 seeds)

Runs `edubert_<target>_kt_<t>_{scratch|indomain|fromednet|fromjunyi|fromassist}_n3000_seed{42,1,2,3,4,5}`, mean ±pstdev, then the gain vs scratch paired by seed with a 20,000-resample bootstrap CI and the count of seeds with a positive gain. SUPERSEDES the earlier 3-seed table. CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py): means, gains and intervals recomputed at full precision with the same bootstrap; four cells moved by 0.0001, and the count column holds positive seeds, as the two negative rows always did.

| Target | scratch | indomain | fromednet | fromjunyi | fromassist |
|---|---|---|---|---|---|
| assist2017 | 0.6697 ±0.0008 | 0.6927 ±0.0018 (+0.0231 [+0.0220,+0.0239] 6/6) | 0.6957 ±0.0021 (+0.0261 [+0.0251,+0.0274] 6/6) | 0.6910 ±0.0016 (+0.0214 [+0.0196,+0.0231] 6/6) | (=indomain) |
| ednet | 0.6644 ±0.0014 | 0.6732 ±0.0007 (+0.0088 [+0.0076,+0.0099] 6/6) | (=indomain) | 0.6687 ±0.0010 (+0.0043 [+0.0032,+0.0053] 6/6) | 0.6640 ±0.0017 (-0.0004 [-0.0016,+0.0009] 2/6) |
| junyi | 0.7352 ±0.0007 | 0.7394 ±0.0007 (+0.0042 [+0.0032,+0.0051] 6/6) | 0.7416 ±0.0004 (+0.0065 [+0.0057,+0.0072] 6/6) | (=indomain) | 0.7340 ±0.0009 (-0.0012 [-0.0020,-0.0001] 1/6) |

Per-seed gains are in the inventory; recover them with `analysis/paired_bootstrap_pair.py --tsv run_inventory.tsv --metric test_auc --a <cond stem> --b <scratch stem>`.

_Read: ranking cross-dataset sources by pretraining corpus size (training-split students: ASSIST 1,366, Junyi 49,153, EdNet 353,597) reproduces the observed ordering on all 3 targets. EdNet as a foreign source beats in-domain on both cross-domain targets with NON-OVERLAPPING intervals (assist2017 +0.0261 [+0.0251,+0.0274] vs +0.0231 [+0.0220,+0.0239]; junyi +0.0065 [+0.0057,+0.0072] vs +0.0042 [+0.0032,+0.0051]). On EdNet's own target in-domain leads (+0.0088). The granularity-closest source (ASSIST, 102 skills vs EdNet's 142) does NOT transfer on the EdNet target: -0.0004 with an interval spanning zero, 2/6 seeds, so write "fails to transfer", not "worse than scratch". On the Junyi target ASSIST is -0.0012 with an interval EXCLUDING zero, 1/6 seeds, so there it does cost accuracy. CAVEAT: for the assist2017 target, N=3000 is its FULL training split (1,366 < 3000), so that row is not a reduced-data condition._

### 2.2 Source comparison at N=3000, next-skill macro-OVR AUC (parsed from logs, 6 seeds)

Runs `edubert_<target>_ns_<t>_<cond>_n3000_seed{42,1,2,3,4,5}`, same budget and same sources as 2.1, second task. Same reporting format. CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py): two interval ends recomputed at full precision.

| Target | scratch | indomain | fromednet | fromjunyi | fromassist |
|---|---|---|---|---|---|
| assist2017 (92 classes) | 0.9796 ±0.0002 | 0.9820 ±0.0002 (+0.0024 [+0.0021,+0.0026] 6/6) | 0.9815 ±0.0003 (+0.0019 [+0.0016,+0.0022] 6/6) | 0.9822 ±0.0002 (+0.0026 [+0.0023,+0.0028] 6/6) | - |
| ednet (142 classes) | 0.8704 ±0.0007 | 0.8849 ±0.0007 (+0.0145 [+0.0143,+0.0147] 6/6) | - | 0.8752 ±0.0006 (+0.0047 [+0.0043,+0.0053] 6/6) | 0.8732 ±0.0005 (+0.0028 [+0.0024,+0.0034] 6/6) |
| junyi (1326 classes) | 0.9883 ±0.0013 | 0.9912 ±0.0004 (+0.0029 [+0.0019,+0.0043] 6/6) | 0.9897 ±0.0002 (+0.0015 [+0.0004,+0.0028] 4/6) | - | 0.9900 ±0.0001 (+0.0018 [+0.0008,+0.0030] 6/6) |

_Read: THE SCALE ORDERING OF 2.1 DOES NOT CARRY TO THIS TASK. It reproduces on the ednet target only (Junyi +0.0047 > ASSIST +0.0028). On assist2017 the smaller Junyi source beats the larger EdNet source (+0.0026 vs +0.0019), and on junyi the smallest source beats the largest (+0.0018 vs +0.0015, the latter 4/6 seeds). In-domain is also best on 2 of 3 targets here, so the foreign-beats-in-domain reversal of 2.1 does not reproduce either. Absolute values sit between 0.87 and 0.99, so read the ordering and not the magnitude. SCOPE both the scale claim and the foreign-beats-in-domain claim to KNOWLEDGE TRACING._

## 3. Low-resource advantage & scale boundary  

- **Scale boundary (parsed from logs, 6 seeds):** cross-dataset transfer gains are largest when the target is data-poor; at full target scale every cross-dataset gain falls to within noise of zero.
- **Only survivor at full scale (parsed from logs):** in-domain EdNet KT at 20,000 target students, 0.6846 ±0.0004 against scratch 0.6777 ±0.0004, gain +0.0070 CI [+0.0066,+0.0075], 6/6 seeds, both n=6. CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py): recomputed from per-seed W&B values at full precision (0.0069654); the 4 dp log values average to exactly 0.00695, which had been rounded to +0.0069.
- **Takeaway:** cross-dataset pretraining is a low-resource tool. State the boundary plainly.

### 3.1 Next-skill N-sweep, assist2017 target (parsed from logs)

Source: `parse_nextskill_full.py` over `w5_nextskill_sweep_*.log` + `w5_nsauc_s*.log`. 144 raw run records dedup to 72 unique (cond, N, seed); nsauc runs preferred on overlap (EdNet 60 epochs at N<=50 for convergence fairness). 4 conditions x 6 N x 3 seeds (42, 1, 2), every cell n=3. macro_top1 not logged in this sweep: NOT FOUND (assist2017; macro_top1 exists only for the Junyi W7 run, section 8).

**Test top-1 accuracy (mean ±std, n=3):**

| Condition | N=25 | N=50 | N=100 | N=200 | N=500 | N=1000 |
|---|---|---|---|---|---|---|
| scratch | 0.6577 ±0.0186 | 0.7511 ±0.0034 | 0.7664 ±0.0006 | 0.7717 ±0.0006 | 0.7773 ±0.0008 | 0.7855 ±0.0001 |
| indomain | 0.7498 ±0.0015 | 0.7651 ±0.0003 | 0.7727 ±0.0002 | 0.7784 ±0.0010 | 0.7887 ±0.0010 | 0.7975 ±0.0008 |
| ednet | 0.6917 ±0.0455 | 0.7465 ±0.0138 | 0.7649 ±0.0057 | 0.7743 ±0.0030 | 0.7862 ±0.0017 | 0.7975 ±0.0016 |
| junyi | 0.7435 ±0.0042 | 0.7627 ±0.0020 | 0.7729 ±0.0010 | 0.7794 ±0.0010 | 0.7910 ±0.0010 | 0.8000 ±0.0009 |

**Test top-5 accuracy (mean ±std, n=3):**

| Condition | N=25 | N=50 | N=100 | N=200 | N=500 | N=1000 |
|---|---|---|---|---|---|---|
| scratch | 0.7463 ±0.0134 | 0.8374 ±0.0015 | 0.8647 ±0.0011 | 0.8764 ±0.0004 | 0.8849 ±0.0015 | 0.8911 ±0.0008 |
| indomain | 0.8505 ±0.0022 | 0.8706 ±0.0012 | 0.8790 ±0.0006 | 0.8852 ±0.0005 | 0.8911 ±0.0002 | 0.8958 ±0.0005 |
| ednet | 0.7975 ±0.0317 | 0.8438 ±0.0087 | 0.8649 ±0.0051 | 0.8788 ±0.0021 | 0.8890 ±0.0016 | 0.8949 ±0.0000 |
| junyi | 0.8369 ±0.0053 | 0.8635 ±0.0010 | 0.8751 ±0.0006 | 0.8836 ±0.0008 | 0.8909 ±0.0010 | 0.8961 ±0.0004 |

**Test macro-OVR AUC (mean ±std, n=3):**

| Condition | N=25 | N=50 | N=100 | N=200 | N=500 | N=1000 |
|---|---|---|---|---|---|---|
| scratch | 0.8547 ±0.0134 | 0.9327 ±0.0022 | 0.9562 ±0.0014 | 0.9670 ±0.0001 | 0.9734 ±0.0003 | 0.9773 ±0.0002 |
| indomain | 0.9434 ±0.0020 | 0.9597 ±0.0006 | 0.9678 ±0.0006 | 0.9729 ±0.0003 | 0.9768 ±0.0002 | 0.9806 ±0.0001 |
| ednet | 0.9003 ±0.0214 | 0.9408 ±0.0029 | 0.9571 ±0.0024 | 0.9691 ±0.0005 | 0.9761 ±0.0007 | 0.9800 ±0.0003 |
| junyi | 0.9328 ±0.0049 | 0.9578 ±0.0013 | 0.9665 ±0.0003 | 0.9725 ±0.0004 | 0.9777 ±0.0003 | 0.9809 ±0.0003 |

**Test weighted-OVR AUC (mean ±std, n=3):**

| Condition | N=25 | N=50 | N=100 | N=200 | N=500 | N=1000 |
|---|---|---|---|---|---|---|
| scratch | 0.9170 ±0.0048 | 0.9586 ±0.0007 | 0.9686 ±0.0001 | 0.9729 ±0.0002 | 0.9766 ±0.0001 | 0.9793 ±0.0002 |
| indomain | 0.9624 ±0.0012 | 0.9707 ±0.0001 | 0.9745 ±0.0002 | 0.9769 ±0.0002 | 0.9797 ±0.0001 | 0.9821 ±0.0001 |
| ednet | 0.9417 ±0.0092 | 0.9615 ±0.0014 | 0.9697 ±0.0015 | 0.9747 ±0.0005 | 0.9789 ±0.0004 | 0.9818 ±0.0003 |
| junyi | 0.9566 ±0.0023 | 0.9687 ±0.0004 | 0.9732 ±0.0004 | 0.9764 ±0.0001 | 0.9800 ±0.0000 | 0.9823 ±0.0001 |

**Gap vs scratch (mean of per-seed means):**

| Condition, metric | N=25 | N=50 | N=100 | N=200 | N=500 | N=1000 |
|---|---|---|---|---|---|---|
| indomain, top-1 | +0.0922 | +0.0140 | +0.0063 | +0.0067 | +0.0115 | +0.0120 |
| ednet, top-1 | +0.0340 | -0.0046 | -0.0015 | +0.0027 | +0.0089 | +0.0120 |
| junyi, top-1 | +0.0858 | +0.0116 | +0.0066 | +0.0077 | +0.0137 | +0.0145 |
| indomain, macro AUC | +0.0887 | +0.0270 | +0.0116 | +0.0059 | +0.0035 | +0.0033 |
| ednet, macro AUC | +0.0456 | +0.0081 | +0.0008 | +0.0022 | +0.0027 | +0.0027 |
| junyi, macro AUC | +0.0781 | +0.0251 | +0.0103 | +0.0056 | +0.0043 | +0.0036 |

Note: ednet at N=25 is high variance (top-1 std 0.0455). Full per-seed values: `nextskill_results_long.csv` / `nextskill_results_agg.csv` (gitignored, regenerable).

---
### 3.2 Paired-by-seed next-skill gaps, assist2017 target (top-1, recomputed from nextskill_results_long.csv)

Same runs as 3.1, but each pretrained condition is differenced against scratch at the
same N *within* a seed, since a seed fixes the target subsample (`first_n_students`
draws per seed). Regenerate with `python3 analysis/paired_bootstrap_lak.py`.

| N | condition | seeds | per-seed gaps | mean gap | 95% CI (paired boot) | +/n | sign-test p |
|---|---|---|---|---|---|---|---|
| 25 | ednet | 3 | -0.0058 +0.0225 +0.0852 | +0.0340 | [-0.0058, +0.0852] includes 0 | 2/3 | 0.500 |
| 25 | indomain | 3 | +0.0765 +0.1195 +0.0804 | +0.0922 | [+0.0765, +0.1195] excludes 0 | 3/3 | 0.125 |
| 25 | junyi | 3 | +0.0694 +0.1092 +0.0789 | +0.0858 | [+0.0694, +0.1092] excludes 0 | 3/3 | 0.125 |
| 50 | ednet | 3 | -0.0091 -0.0170 +0.0122 | -0.0046 | [-0.0170, +0.0122] includes 0 | 1/3 | 0.875 |
| 50 | indomain | 3 | +0.0102 +0.0178 +0.0139 | +0.0140 | [+0.0102, +0.0178] excludes 0 | 3/3 | 0.125 |
| 50 | junyi | 3 | +0.0077 +0.0134 +0.0138 | +0.0116 | [+0.0077, +0.0138] excludes 0 | 3/3 | 0.125 |
| 100 | ednet | 3 | -0.0046 -0.0064 +0.0064 | -0.0015 | [-0.0064, +0.0064] includes 0 | 1/3 | 0.875 |
| 100 | indomain | 3 | +0.0067 +0.0058 +0.0064 | +0.0063 | [+0.0058, +0.0067] excludes 0 | 3/3 | 0.125 |
| 100 | junyi | 3 | +0.0074 +0.0046 +0.0077 | +0.0066 | [+0.0046, +0.0077] excludes 0 | 3/3 | 0.125 |
| 200 | ednet | 3 | +0.0003 +0.0013 +0.0063 | +0.0027 | [+0.0003, +0.0063] excludes 0 | 3/3 | 0.125 |
| 200 | indomain | 3 | +0.0058 +0.0068 +0.0076 | +0.0067 | [+0.0058, +0.0076] excludes 0 | 3/3 | 0.125 |
| 200 | junyi | 3 | +0.0079 +0.0072 +0.0081 | +0.0077 | [+0.0072, +0.0081] excludes 0 | 3/3 | 0.125 |
| 500 | ednet | 3 | +0.0074 +0.0090 +0.0104 | +0.0089 | [+0.0074, +0.0104] excludes 0 | 3/3 | 0.125 |
| 500 | indomain | 3 | +0.0104 +0.0140 +0.0100 | +0.0115 | [+0.0100, +0.0140] excludes 0 | 3/3 | 0.125 |
| 500 | junyi | 3 | +0.0126 +0.0144 +0.0142 | +0.0137 | [+0.0126, +0.0144] excludes 0 | 3/3 | 0.125 |
| 1000 | ednet | 3 | +0.0117 +0.0104 +0.0140 | +0.0120 | [+0.0104, +0.0140] excludes 0 | 3/3 | 0.125 |
| 1000 | indomain | 3 | +0.0129 +0.0109 +0.0122 | +0.0120 | [+0.0109, +0.0129] excludes 0 | 3/3 | 0.125 |
| 1000 | junyi | 3 | +0.0148 +0.0134 +0.0152 | +0.0145 | [+0.0134, +0.0152] excludes 0 | 3/3 | 0.125 |

_Read: gaps are pretrained minus scratch at the same N, paired by seed. The bootstrap resamples the paired per-seed gaps._

> CAVEAT, n=3 seeds per cell. Two consequences, both real:
> 1. The exact one-sided sign test cannot go below 0.125 even when every seed agrees, so no cell here can reach p<0.05 by that test. Reaching p<0.05 needs at least 5 seeds.
> 2. A bootstrap over 3 values resamples from only 10 distinct multisets, so the CI is coarse and anti-conservative. Treat it as indicative, not as a significance test.
> The defensible claim at this seed count is the per-seed evidence itself: the gap direction and how many seeds agree. That is what the poster reports.

_Read: in-domain and Junyi sources are positive on 3/3 seeds at every budget. The
EdNet source is not: 2/3 seeds at N=25 with a per-seed spread of -0.0058 to +0.0852,
and 1/3 seeds at both N=50 and N=100 where its mean gap is negative (-0.0046 and
-0.0015). It only becomes consistently positive from N=200. So the largest source is
not merely noisy at small N, it is the wrong default there; low-N guidance should name
in-domain first, then Junyi. The gap is also not monotone in N: it collapses from
+0.092 at N=25 to +0.006 at N=100, then recovers to +0.012 to +0.015 by N=1000, with
tight per-seed spread at the high end, so the recovery is not seed noise. At n=3 seeds
these are per-seed evidence, not significance tests; see the caveat above._

### 3.3 Macro-top-1 backfill, assist2017 target (parsed from the `_mt1_` reruns)

`macro_top1` was never logged for the original sweep (section 9). These runs fill it
at N=25 and N=1000: `edubert_assist2017_<cond>_mt1_n<N>_seed<S>`, 3 seeds, generated by
`slurm/generators/gen_macrotop1_assist.sh`. Gains are paired by seed against scratch at
the same N.

| N | cond | top-1 | macro-top-1 | top-1 gain | macro-top-1 gain |
|---|---|---|---|---|---|
| 25 | scratch | 0.6595 ±0.0220 | 0.3392 ±0.0299 | - | - |
| 25 | indomain | 0.7502 ±0.0011 | 0.5194 ±0.0040 | +0.0907 (3/3) | +0.1803 (3/3) |
| 25 | ednet | 0.6922 ±0.0440 | 0.4256 ±0.0848 | +0.0327 (2/3) | +0.0864 (2/3) |
| 25 | junyi | 0.7426 ±0.0044 | 0.5015 ±0.0145 | +0.0831 (3/3) | +0.1623 (3/3) |
| 1000 | scratch | 0.7861 ±0.0007 | 0.6782 ±0.0018 | - | - |
| 1000 | indomain | 0.7972 ±0.0010 | 0.6971 ±0.0045 | +0.0111 (3/3) | +0.0188 (3/3) |
| 1000 | ednet | 0.7981 ±0.0010 | 0.6966 ±0.0085 | +0.0120 (3/3) | +0.0184 (3/3) |
| 1000 | junyi | 0.7998 ±0.0002 | 0.7098 ±0.0052 | +0.0137 (3/3) | +0.0316 (3/3) |

_Read: the pretraining gain is roughly twice as large under macro-top-1 as under plain
top-1 (indomain at N=25 2.0x, ednet at N=25 2.6x, junyi at N=25 2.0x, indomain at N=1000 1.7x, ednet at N=1000 1.5x, junyi at N=1000 2.3x). Plain top-1 is per-interaction, so frequent skills and the `noskill`
placeholder (10.1% of test interactions, section 10) dominate it; macro-top-1 averages
per class. Scratch at N=25 reaches 0.6595 top-1
but only 0.3392 macro-top-1, i.e. it
largely fails on rare skills, and pretraining recovers much of that. The low-N advantage
is therefore NOT a frequent-skill artifact; it is concentrated on the long tail.
Re-running with identical seeds and data reproduces the section 3.1 top-1 to within 0.0101 on all 24 cells (median |delta| 0.0007); the pipeline is therefore reproducible to about the third decimal, not bit-exact. Every gain below is far larger than that drift._

## 4. Objective reversal (headline)  

Best pretraining objective is target-dependent. Per-dataset objective ablation (EdNet-source encoders: full / skill_only / correct_only -> target, EXCEPT the ednet row, whose encoders are Junyi-source: every w8_regime_ednet log loads edubert_junyi_pretrain_{full,junyi_skill_only,junyi_correct_only}_encoder.pt), from logs. CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py): the ednet-row source, and means and pstdev recomputed from per-seed W&B values at full precision.

| Target | full | skill_only | correct_only | pattern |
|---|---|---|---|---|
| assist2017 | 0.6896 ±0.0022 (n=6) | 0.6860 ±0.0021 (n=6) | 0.6619 ±0.0008 (n=6) | skill-driven (skill>=correct) |
| ednet | 0.6599 ±0.0008 (n=6) | 0.6552 ±0.0010 (n=6) | 0.6620 ±0.0009 (n=6) | correctness-driven (correct>skill) |
| junyi | 0.7228 ±0.0028 (n=6) | 0.7154 ±0.0022 (n=6) | 0.7276 ±0.0017 (n=6) | correctness-driven (correct>skill) |
| algebra2005 | 0.7873 ±0.0038 (n=6) | 0.7871 ±0.0023 (n=6) | 0.7644 ±0.0057 (n=6) | skill-driven (skill>=correct) |
| bridge2006 | 0.7752 ±0.0009 (n=6) | 0.7739 ±0.0012 (n=6) | 0.7633 ±0.0018 (n=6) | skill-driven (skill>=correct) |
| assist2009 | 0.8699 ±0.0018 (n=6) | 0.8692 ±0.0016 (n=6) | 0.8662 ±0.0006 (n=6) | skill-driven (skill>=correct) |
| algebra2006 | 0.7897 ±0.0011 (n=6) | 0.7897 ±0.0009 (n=6) | 0.7711 ±0.0044 (n=6) | skill-driven (skill>=correct) |

**Recorded reversals (paired bootstrap):**
- EdNet->ASSIST: skill 0.686 ~ full 0.690 >> correct 0.662; gap skill-correct large; 6/6 seeds, CI excludes 0 (recorded)
- EdNet->Junyi: correct 0.728 > full 0.723 > skill 0.715; 6/6 seeds, CI excludes 0 (recorded)
- Algebra2006 (seventh and last dataset added): skill-correct +0.0186 CI [+0.0148,+0.0227] 6/6 (analysis/paired_bootstrap_objective.py). NOT an advance-record claim: git shows the written prediction entered the repo at ca13880 on 2026-07-25 18:39:09, while the skill_only logs finished 18:22-18:25 the same evening, so no timestamped record separates specification from outcome. Report as an out-of-sample test: the dataset was prepared and evaluated after the ordering was fixed on the other six. Do NOT use the words prospective, predict-before-test, or advance-registration language.

---
## 5. What governs the regime: practice-per-skill 

Practice-per-skill (pps = median seq length / n_skills) orders all 7 datasets:

| Dataset | pps | regime |
|---|---|---|
| Junyi | 0.066 | correctness-driven |
| EdNet | 0.211 | correctness-driven |
| ASSIST2009 | 0.325 | skill-driven |
| Algebra2006 | 2.414 | skill-driven |
| Bridge2006 | 2.790 | skill-driven |
| ASSIST2017 | 4.324 | skill-driven |
| Algebra2005 | 5.330 | skill-driven |

_practice-per-skill orders all 7: skill-driven >=0.325, correctness-driven <=0.211 (recorded)_

**Causal truncation flip (recorded):** truncating ASSIST2017 sequence length while holding skill count (102) and #students (1708) FIXED flips the regime:
- K=512 (UNTRUNCATED, pps 4.32): correct-skill -0.0265 CI [-0.0280,-0.0253] (0/6) -> ASSIST2017 at K=512 is the untruncated condition, because the median sequence is 441 < 512, so pps is 441/102 = 4.32 and NOT 512/102 = 5.02 (recorded)
- K=10 (pps~0.10): correct-skill +0.0121 CI [+0.0033,+0.0212] (4/6; CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py): the seed count read 6/6, but 4 of the 6 per-seed differences are positive at 4 dp and at full precision) -> ASSIST2017 truncated K=10/pps0.10: correctness-driven (correct-skill positive); regime FLIPPED holding skills+students fixed (recorded)
- The from-scratch control now covers every K including 512 (0.6347, 0.6476, 0.6423, 0.6523, 0.6586, 0.6597, 0.6675 at K=10..512; the K=512 cell added 2026-08-11, jobs 9081378-9081383, 6 seeds, 1366 train students, 30 epochs, per-seed 0.6653/0.6684/0.6686/0.6680/0.6667/0.6683). It is not monotone. From K=320 to K=512 every condition gains the same additional interactions, but scratch gains only +0.0078 while full gains +0.0327 and skill_only +0.0331, and correct_only gains +0.0056, less than scratch; at K=512 correct_only (0.6655) falls BELOW scratch (0.6675). A generic data-quantity explanation is therefore ruled out, because the control experiences the same change and does not reproduce the pattern. The skill_only minus correct_only gap is negative at every tested K through 320 (pps 3.14) and positive only at K=512 (pps 4.32): the sign change is bracketed between pps 3.14 and 4.32, NOT near 1.5 (at K=160, pps 1.57, the gap is still -0.0046). Truncation retains each learner's most recent K interactions, so it lowers total interactions, time horizon and skill composition together; the control isolates density from data quantity but not from every co-varying property.

**Truncation sweep (from logs, KT AUC means; CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py): four cells recomputed at full precision):**

| K | full | skill_only | correct_only | scratch |
|---|---|---|---|---|
| 10 | 0.6357 | 0.6362 | 0.6483 | 0.6347 |
| 20 | 0.6410 | 0.6399 | 0.6427 | 0.6476 |
| 40 | 0.6437 | 0.6415 | 0.6503 | 0.6423 |
| 80 | 0.6497 | 0.6450 | 0.6509 | 0.6523 |
| 160 | 0.6609 | 0.6559 | 0.6605 | 0.6586 |
| 320 | 0.6614 | 0.6589 | 0.6599 | 0.6597 |
| 512 | 0.6941 | 0.6920 | 0.6655 | 0.6675 |

**Truncation provenance (log check 2026-09-30):** `w8_trunc_{full,skill_only,correct_only,scratch}_k{10,20,40,80,160,320,512}`, 28 cells, 6 logs each. The pretrained cells load `edubert_ednet_pretrain_full_encoder.pt`, `edubert_ednet_pretrain_ednet_skill_only_encoder.pt` and `edubert_ednet_pretrain_ednet_correct_only_encoder.pt` (EdNet source); every run trained 30 epochs on all 1,366 assist2017 train students (no --n_students).

**Honest limit:** precise threshold fuzzy. The empty pps interval is 0.325-2.414 on raw median length and narrows to 0.325-1.041 under the 512-step model cap, which lowers Algebra2005 to 4.697, Bridge2006 to 1.041 and Algebra2006 to 1.058; the ordering and the regime split are identical under both definitions, so state which one any interval claim uses. LODO does not generalize (analysis/lodo_regime.py, reproducible, all 7 folds): n_students 6/7, n_interactions 6/7, n_skills 6/7, pps 5/7 under both definitions, correct_rate 3/7. Four features separate all 7 in-sample, so in-sample separation is uninformative; nothing reaches 7/7; the 2 folds holding out a correctness-driven dataset leave a single such example in training. NEGATIVE.

---
## 6. Probe mechanism (7 datasets)

Masked-skill probe on the frozen representation (EdNet-full encoder vs scratch). Higher = skill more decodable. From logs:

| Dataset | pretrained | scratch | gain |
|---|---|---|---|
| assist2017 | 0.1416 ±0.0011 (n=3) | 0.1366 ±0.0011 (n=3) | +0.0050 |
| ednet | 0.1437 ±0.0000 (n=3) | 0.1294 ±0.0003 (n=3) | +0.0143 |
| junyi | 0.0209 ±0.0002 (n=3) | 0.0165 ±0.0004 (n=3) | +0.0044 |
| algebra2005 | 0.1729 ±0.0009 (n=3) | 0.1447 ±0.0027 (n=3) | +0.0282 |
| bridge2006 | 0.1368 ±0.0017 (n=3) | 0.1054 ±0.0025 (n=3) | +0.0314 |
| assist2009 | 0.1629 ±0.0015 (n=3) | 0.1240 ±0.0027 (n=3) | +0.0389 |
| algebra2006 | 0.1081 ±0.0006 (n=3) | 0.0970 ±0.0011 (n=3) | +0.0111 |

CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py): assist2017 pretrained 0.1417 -> 0.1416 (pstdev 0.0011) and its gain +0.0051 -> +0.0050, full precision; the same runs appear in the probe2 table below.

_Pretrained beats scratch on all 7 (recorded gains +0.004 to +0.039, all positive). Mechanism: pretraining organizes the representation around skills._

**Encoder scope (verified against w6_probe2 logs).** The 7-dataset table above holds the SOURCE FIXED (EdNet full-objective encoder vs scratch) so all 7 gains are comparable with no cross-dataset confound. The W6 probe did sweep MULTIPLE sources, on the original 3 targets only (probe_edubert_v2, 3 seeds, mean +/-std):

| Probe target | in-domain | EdNet-source | Junyi-source | ASSIST-source | scratch |
|---|---|---|---|---|---|
| assist2017 | **0.1458 +/-0.0002** | 0.1416 +/-0.0011 | 0.1414 +/-0.0004 | (= in-domain) | 0.1366 +/-0.0011 |
| ednet | **0.1437 +/-0.0000** | (= in-domain) | 0.1354 +/-0.0002 | 0.1337 +/-0.0005 | 0.1294 +/-0.0003 |
| junyi | 0.0202 +/-0.0001 | **0.0209 +/-0.0002** | (= in-domain) | 0.0187 +/-0.0003 | 0.0165 +/-0.0004 |

_Consistency: for the original 3 targets the probe7 "pretrained" cells above ARE these same runs (assist2017 probe7-full == probe2 EdNet-source 0.1416; ednet probe7-full == probe2 in-domain 0.1437; junyi probe7-full == probe2 EdNet-source 0.0209), verified identical seed-by-seed._

_Per-target probe ordering tracks transfer ordering: Spearman rho ASSIST +0.5, EdNet +1.0, Junyi +1.0, mean +0.83. Report ORDINAL within-target, never pooled r (pooled r=0.26, attenuated by a target-baseline confound). On Junyi, EdNet-source beats in-domain in BOTH probe and transfer. In-domain full-objective encoders now exist for all 7 datasets, so extending the in-domain column to all 7 would be about 21 short probe jobs (NOT yet run)._

_Parsing caveat: restrict probe greps to `w6_probe2*.log` and `w8_probe7*.log`. `w6_probe_*.log` (header `=== probe (skill-identity)`) holds the DEPRECATED v1 probe, which was circular (skill visible at the probed position, accuracies 0.96 to 0.9996; confirmed present in w6_probe_7988582.log and w6_probe_7988933.log); those values must never be reported._

---
### 6.1 LogME vs the domain probe (w7_logme_8263344.log, scripts/compute_logme.py)

LogME on frozen encoders (full-objective + scratch), 3 targets, higher = better:

| Target | scratch | indomain | fromednet | fromjunyi | fromassist |
|---|---|---|---|---|---|
| assist2017 | -0.669368 | -0.563884 | -0.565629 | -0.624513 | (=indomain) |
| ednet | -0.650869 | -0.548155 | (=indomain) | -0.611066 | -0.569707 |
| junyi | -0.574950 | -0.551480 | -0.439082 | (=indomain) | -0.506391 |

Per-target Spearman rho against the same N=3000 KT gains (section 2.1), 3 pretrained sources per target:
LogME [0.5, 0.5, 0.5] mean 0.50; probe [0.5, 1.0, 1.0] mean 0.83.

_Read: identical 9 source-target pairs, identical gains. LogME does rank scratch last on all 3 targets (the coarse pretrain-vs-not signal is right) but mis-orders the pretrained sources on every target; the domain-specific masked-skill probe (section 6) tracks the source ordering better (0.83 vs 0.50)._

### 6.2 Objective-conditioned probe, assist2017 and junyi (EdNet-source skill_only and correct_only encoders; runs `probe2_<ds>_obj_<obj>_seed*` and `tg_probe7_<ds>_<obj>_s*`)

Every run loaded 79/82 tensors from `edubert_ednet_pretrain_ednet_{skill_only,correct_only}_encoder.pt`, so these are cross-dataset EdNet-source encoders, not in-domain ones (log check 2026-09-30). The two campaigns return identical 4 dp values. Values are 4 dp log banners; mean and population SD computed from them.

| Target | objective | s42 | s1 | s2 | mean ±pstdev |
|---|---|---|---|---|---|
| assist2017 | skill_only | 0.1451 | 0.1464 | 0.1444 | 0.1453 ±0.0008 |
| assist2017 | correct_only | 0.1114 | 0.1118 | 0.1133 | 0.1122 ±0.0008 |
| junyi | skill_only | 0.0209 | 0.0210 | 0.0204 | 0.0208 ±0.0003 |
| junyi | correct_only | 0.0137 | 0.0139 | 0.0136 | 0.0137 ±0.0001 |

Comparators from section 6, same source: EdNet full-objective encoder 0.1416 ±0.0011 (assist2017) and 0.0209 ±0.0002 (junyi), re-read at full precision from `wandb_by_id.jsonl` on 2026-09-30 as 0.141640 ±0.001067 and 0.020918 ±0.000214; scratch 0.1366 ±0.0011 and 0.0165 ±0.0004.

_Read: skill_only is above correct_only on both targets with no overlap across seeds, and correct_only is below scratch on both. The in-domain full-objective probes are the separate source-sweep cells above (assist2017 0.1458, junyi 0.0202)._

## 7. Embedding geometry (honest negative) 

- vocab-invariant coherence separated regimes raw, but matched-skill (top-100) control: confound persisted r=+0.87 AND separation broke (Algebra2006 skill rose above EdNet corr). REPORT AS NEGATIVE.
- Tie-in: raw rho=-0.68 is a vocab-size artifact (both track n_skills); clean coherence-vs-probe-gain rho=-0.32 n.s. DROPPED.
- **Report as:** we checked whether embedding geometry differs by regime; it did not survive a vocabulary-size control. Probe (section 6) carries the representational evidence.

---
## 8. Downstream tasks 

- **Dropout (recomputed from per-seed logs, 20,000-resample paired bootstrap):** ASSIST2017 in-domain pretraining is WORSE than scratch at every clean K, not merely unhelpful. In-domain: -0.0376 [-0.0541,-0.0264] at K=5, -0.0456 [-0.0597,-0.0350] at K=10, -0.0390 [-0.0748,-0.0190] at K=20, -0.0373 [-0.0651,+0.0007] at K=50, 0/3 seeds positive at K=5/10/20 and 1/3 at K=50. Junyi is clean with in-domain best: +0.0371 [+0.0335,+0.0440] at K=5 and +0.0389 [+0.0326,+0.0428] at K=10, both 3/3. EdNet is mostly inconclusive at 8 seeds; only two of six cells clear (in-domain K=5 +0.0968 [+0.0295,+0.1637] 6/8; fromJunyi K=10 +0.0952 [+0.0569,+0.1315] 8/8). Clean K is dataset-dependent (ASSIST K<=50, EdNet/Junyi K<=10); use --window_censor for high K.
- **Next-skill, assist2017 target:** full N-sweep now parsed from logs, see section 3.1 (4 conditions x N=25..1000 x 3 seeds, top-1/top-5/macro/weighted).
- **Next-skill, Junyi target (parsed from logs, n=3):** frequency-saturated; plain top-1 flat (in-domain 0.4903 vs scratch 0.4933), macro-top1 in-domain +0.0070 (0.4925 vs 0.4855), top-5 in-domain +0.0561 (0.8500 vs 0.7939).

### 8.1 ASSIST dropout K-sweep by condition (parsed from w6_dropoutK logs)

Test AUC, mean +/-std, n=3 seeds (42, 1, 2). Run names `edubert_assist2017_{cond}_dropout_k{K}_seed{S}`.
K<=50 = clean eval points. K=100/200 UNCENSORED = LEAKED (14% / 74% per the leak panel), listed only to document the leak signature; the honest high-K numbers are the W7 censored runs quoted below.

| K | scratch | indomain | ednet | junyi | read |
|---|---|---|---|---|---|
| 5 | **0.7118 +/-0.0256** | 0.6742 +/-0.0158 | 0.6804 +/-0.0307 | 0.6991 +/-0.0122 | scratch best (+0.0127) |
| 10 | **0.7210 +/-0.0055** | 0.6754 +/-0.0080 | 0.7144 +/-0.0106 | 0.7028 +/-0.0045 | scratch best (+0.0066) |
| 20 | **0.7024 +/-0.0080** | 0.6634 +/-0.0175 | 0.6815 +/-0.0318 | 0.6747 +/-0.0175 | scratch best (+0.0209) |
| 50 | 0.7654 +/-0.0053 | 0.7281 +/-0.0253 | 0.7508 +/-0.0330 | **0.7699 +/-0.0025** | tied (junyi +0.0045, within seed noise) |
| 100 (LEAKED) | 0.7891 +/-0.0122 | 0.8068 +/-0.0026 | 0.7832 +/-0.0284 | 0.8033 +/-0.0061 | inflated, do not report |
| 200 (LEAKED) | 0.8865 +/-0.0454 | 0.8971 +/-0.0121 | 0.9029 +/-0.0163 | 0.9085 +/-0.0143 | inflated, do not report |

Source for K=5/10/20/50: w6_dropoutK_s42 (7987745), w6_dropoutK_s1 (7987751), w6_dropoutK_s2 (7987752). Per-seed AUC read from the W&B run summaries at 5 dp, not from the 4 dp log banners; means and standard deviations formed before rounding, ties rounded away from zero. K=100/200 rows are unchanged 4 dp values and are not reported anywhere. w5_dropout_k50 (7853281) covers K=50 only and is superseded; it is kept below as a reproduction check, not as a data source.

Reproduction check, same command, same encoder checkpoints, same seed, unchanged dropout code path, all nodes gpu:v100-sxm2: 7853281 ran on d1002, 7987745 on d1019, 7987751 and 7987752 on d1017. Same-seed absolute differences across the 12 K=50 cells are min 0.0012, median 0.0134, max 0.0435. The 8 cells comparing d1002 with d1017 span 0.0035 to 0.0435, so node pairing does not predict the size. src/utils.py set_seed seeds random, numpy and torch and sets no determinism flags. KT n3000 runs duplicated the same way differ by at most 0.0024.

_Read: in-domain pretraining is WORSE than scratch on ASSIST dropout at every clean K. In-domain intervals exclude zero at K=5/10/20 with 0/3 seeds positive; at K=50 seed42 reaches +0.0007, so that interval spans zero and 1/3 seeds are positive. From-junyi is +0.0045 at K=50 on 3/3 seeds, which is inside the reproduction spread recorded above, so no direction is read from it. Write "produces a worse student-level classifier than random initialization", not "does not help". W7 censored recovery (recorded): K=100 scratch 0.768 > ednet 0.765 > junyi 0.763 > indomain 0.759 (cohort 1315/1366); K=200 scratch 0.732, indomain 0.762, ednet 0.692, junyi 0.731 (cohort 1118, high variance, report with N caveat)._

---
### 8.2 EdNet dropout at n3000: corrected full 8-seed grid

Runs `edubert_ednet_drop_ednet_{scratch|indomain|fromassist|fromjunyi}_k{5,10}_n3000_seed{1..7,42}`, test AUC. Extraction MUST be comma-anchored (`grep -A4 -F "=== dropout (NAME,"`): a bare-name grep collides seed4 with seed42 (prefix) and silently duplicates values; 7 seed4 cells below were corrected this way on July 30 2026. indomain k10 seed42 = 0.7261 recovered from the W&B run output.log (run completed and synced; the local log lost its tail) - W&B and local logs agree exactly on the junyi indomain k10 seed2/seed42 cross-checks (0.6240 / 0.6259). indomain k10 seed2 has no value and the cell stands at n=7. Every completed run of this condition logs exactly 165766 optimizer steps. Throughput is node-dependent by an order of magnitude: 59-92 steps/s on the fast nodes (d4052, h200, cascadelake; wall-clock 0.50-0.78 h) against 6.3 steps/s on a V100 node (c2207, v100-pcie, zen; 1 CPU allocated, GPU utilisation 2%, so the loader and not the GPU is the bottleneck), which needs 7.3 h. Against the 6 h walltime in the sbatch, a slow-node draw cannot finish: the original attempt reached 137073 steps (82.7%) at 5.98 h and died at the wall, and the July 30 2026 rerun (job 8839160) was on the same trajectory, 40.0% at 2.93 h projecting to 81.9% at the wall, and was cancelled. An earlier rerun that day (job 8838715) failed in 19 s at wandb.init after /home/dai.hany/.bashrc was lost, taking the WANDB_API_KEY with it. Completing this cell needs --time=08:00:00 and more than one CPU, not a plain resubmit; the seed42 value in this table came from a slow-node run that took 7.29 h. No claim depends on it either way.

| cond | K | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s42 | mean ±pstdev |
|---|---|---|---|---|---|---|---|---|---|---|
| scratch | 5 | 0.6623 | 0.5238 | 0.6342 | 0.4995 | 0.5000 | 0.5185 | 0.5196 | 0.7029 | 0.5701 ±0.0771 (n=8) |
| scratch | 10 | 0.5124 | 0.7183 | 0.5180 | 0.5977 | 0.5264 | 0.6752 | 0.6348 | 0.5378 | 0.5901 ±0.0740 (n=8) |
| indomain | 5 | 0.6949 | 0.6970 | 0.6118 | 0.5172 | 0.7156 | 0.7110 | 0.7047 | 0.6834 | 0.6669 ±0.0644 (n=8) |
| indomain | 10 | 0.5802 | died | 0.6817 | 0.6852 | 0.7273 | 0.5861 | 0.5405 | 0.7261 | 0.6467 ±0.0706 (n=7) |
| fromassist | 5 | 0.5164 | 0.6053 | 0.5000 | 0.5218 | 0.6753 | 0.5364 | 0.5130 | 0.5122 | 0.5475 ±0.0571 (n=8) |
| fromassist | 10 | 0.5229 | 0.6912 | 0.5043 | 0.7367 | 0.6113 | 0.6456 | 0.6081 | 0.5463 | 0.6083 ±0.0764 (n=8) |
| fromjunyi | 5 | 0.5077 | 0.7025 | 0.5128 | 0.6132 | 0.5371 | 0.5230 | 0.6797 | 0.6666 | 0.5928 ±0.0767 (n=8) |
| fromjunyi | 10 | 0.6459 | 0.7214 | 0.6846 | 0.7311 | 0.5719 | 0.7302 | 0.7106 | 0.6867 | 0.6853 ±0.0506 (n=8) |

CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py). Seven seed-condition pairs in this grid were executed twice and the copies disagree: scratch k5 s4 (0.4995 / 0.5285) and s5 (0.5000 / 0.5275); fromassist k5 s3 (0.5000 / 0.5139), s6 (0.5364 / 0.7159) and s7 (0.5130 / 0.4995); fromassist k10 s3 (0.5043 / 0.7152) and s6 (0.6456 / 0.5194). The table shows the first copy. Those seeds are now dropped from every comparison they enter instead of taking a copy; where one copy came from a job that later timed out (scratch and indomain k5 s42), the completed job's copy is kept, as in the table. The fromjunyi k10 and indomain k10 cells touch no disagreeing pair and are unchanged.

Paired-by-seed effects vs scratch on this corrected grid, matching the recorded 8-seed paired-bootstrap results exactly (so the original analysis used correct extraction):
- indomain k5: mean +0.0902 [+0.0153, +0.1601], 4/6 seeds positive, seeds 4 and 5 dropped (paired_bootstrap_pair.py, rng seed 42, W&B values). It read +0.0968 [+0.0295, +0.1637] 6/8 on the first copies.
- fromjunyi k10: mean +0.0952 (8/8 positive) - recorded +0.095, CI [+0.057, +0.132].
- indomain k10 (n=7 paired): mean +0.0750, per-seed range -0.094 to +0.201 - high variance, NO claim.
- All other cells: high variance, no claims beyond the two effects above. EdNet dropout remains mostly inconclusive; report it that way.

## 9. Honest negatives & caveats 

- Embedding coherence does not separate regimes under a vocab control (section 7).
- Coherence-vs-probe tie-in is a vocab-size artifact - dropped (section 7).
- LODO cross-dataset prediction does not generalize at n=6 (overparameterized).
- Regime threshold is fuzzy (empty pps gap 0.33-2.41, no dataset between assist2009 at 0.325 and algebra2006 at 2.414); pps ordering holds, exact boundary not localized.
- Scale/pps observationally confounded at n=7; the causal claim rests on the single ASSIST2017 truncation manipulation.
- EdNet dropout high-variance; ASSIST dropout pretraining doesn't help.
- ednet-source next-skill at N=25 is high variance (top-1 std 0.0455); low-N claims anchor on indomain/junyi (section 3.1).
- macro_top1 was absent from the original assist2017 sweep (added in W7, after it ran). It has since been backfilled at N=25 and N=1000 by targeted reruns (section 3.3) and remains absent at N=50, 100, 200 and 500. NOT recoverable offline either, per-example predictions were never saved and the fine-tuned _best.pt checkpoints were deleted after AUC collection, so obtaining it requires a targeted rerun (N=25 and N=1000, 4 conditions x 3 seeds = 24 short jobs). Mitigation: assist2017 has 102 skills vs Junyi 1326 and is far less frequency-saturated, and macro vs weighted OVR AUC give the identical ordering there (section 3.1), so the skew concern is already covered.

---

---
## 10. Appendix: skill-frequency skew (ASSISTments 2017, test split)

Regenerated by `analysis/skill_freq_report.py` (read-only, CPU, seconds). Full per-skill table: `skill_freq_assist2017.md` (gitignored, regenerable). This is the standing artifact for the previously recorded "92 of 102 skills, 17x skew" note, now confirmed exactly.

| Statistic | Value |
|---|---|
| Students in test split | 172 |
| Interactions in test split | 87,756 |
| Skills in vocabulary (K) | 102 |
| Skills PRESENT in test split | 92 |
| Skills ABSENT from test split | 10 |
| Skills with <50 instances | 10 |
| Skills with <20 instances | 4 |
| Skills with <10 instances | 1 |
| Max instance count | 8,891 |
| Median instance count (present) | 519.5 |
| Max/median skew | 17.1x |

Most frequent test skills: noskill 8,891; probability 7,230; pattern-finding 4,398; area 3,285; equation-solving 2,992. Rarest present: similar-triangles 8; circumference 16; surface-area-and-volume 18; multiplying-positive-negative-numbers 18; reduce-fraction 27.

_Implication: macro-OVR AUC is reliable over the ~82 well-populated skills and noisy on the rare tail, which is why macro AND weighted OVR are both reported everywhere (section 3.1); the ordering being identical under both is the metric-robustness claim._

_DATA CAVEAT (new, worth disclosing in any paper using this dataset): the single most frequent "skill" in the test split is the placeholder label `noskill`, at 8,891 of 87,756 interactions (10.1%). It is a real vocabulary entry (skill_idx 60), not a preprocessing bug, but it is an unlabeled bucket rather than a pedagogical skill. Next-skill metrics therefore include a large non-semantic class. Options if a reviewer asks: report next-skill with and without `noskill`, or state the share plainly. NOT yet re-run either way._
## 11. Matched-scale source ablation: does corpus size cause transfer quality?

Source identity held FIXED at EdNet KT1, only the number of pretraining
students varied. This is the manipulation that separates source SIZE from
source IDENTITY, which are perfectly confounded in section 2.1 (three sources,
three sizes, three platforms).

Encoders `edubert_ednet_pretrain_ednet_n{SIZE}{,d1,d2}_encoder.pt`, built by
`slurm/generators/gen_source_scale.sh` with `scripts/pretrain_edubert.py
--n_students SIZE --seed {42,1,2} --epochs 10 --batch_size 128 --lr 1e-3
--warmup_frac 0.05`. THREE INDEPENDENT ENCODERS PER SIZE; the draw seed is the
pretrain `--seed`, so each draw differs in both the sampled students and the
initialization, and the spread across draws bounds total encoder-build variance
at that size, not sampling variance alone.

Transfer runs `edubert_<target>_kt_<t>_fromednet_n{SIZE}{,d1,d2}_src_n3000_seed{42,1,2,3,4,5}`,
targets assist2017 and junyi only (the two where EdNet is foreign), KT only,
N=3000 target budget, 6 seeds, all pinned to gpu:v100-sxm2. Scratch controls
are REUSED from the n3000 grid (`kt_{assist,junyi}_scratch_n3000_seed*`), same
budget, same seeds, same GPU model, so the pairing is valid and no scratch jobs
were re-run. The 353,597 row is the pre-existing full-corpus encoder
`edubert_ednet_pretrain_full_encoder.pt` and its existing n3000 transfer runs.

| Source students | mlm loss (3 draws) | assist2017 gain | junyi gain | draw spread (assist) |
|---|---|---|---|---|
| 1,366 | 4.5344 / 5.2432 / 5.2274 / 4.8507 | UNSTABLE, see below | UNSTABLE | 0.0533 |
| 5,000 | 4.0644 / 4.0596 / 4.0566 | -0.0018 | -0.0037 | 0.0013 |
| 15,000 | 3.6959 / 3.6867 / 3.6952 | +0.0002 | -0.0023 | 0.0010 |
| 49,153 | 3.1054 / 3.0965 / 3.1116 | +0.0177 | +0.0014 | 0.0018 |
| 150,000 | 2.9565 / 2.9613 / 2.9585 | +0.0241 | +0.0043 | 0.0012 |
| 353,597 | 2.8784 / 2.8872 / 2.8740 | +0.0259 | +0.0062 | 0.0017 |

Gains are means over the three draws, each draw itself a 6-seed mean paired
against the same scratch controls (assist2017 scratch 0.6697, junyi 0.7352).
1,366 and 49,153 are the ASSISTments and Junyi TRAINING-SPLIT sizes, so those
two rows are exact size matches to the other two sources in section 2.1.

Per-draw gains at 150,000, assist2017: +0.0234 / +0.0245 / +0.0243.
Per-draw gains at 150,000, junyi: +0.0043 / +0.0042 / +0.0044.
Per-draw gains at 353,597, assist2017: +0.0261 / +0.0250 / +0.0267.
Per-draw gains at 353,597, junyi: +0.0065 / +0.0062 / +0.0060.
All eighteen 353,597 draw-by-target cells are positive on 6 of 6 seeds and
every per-draw bootstrap interval excludes zero.

THE 353,597 ROW WAS CORRECTED ON 2026-09-23 (tools/patches/patch_results_full_precision.py). The 2026-09-18 revision below entered the 150,000 draw-42 values (+0.0233 / +0.0043) in place of the 353,597 draw-42 values. Draw 42 at 353,597 is the pre-existing encoder and its n3000 transfer runs (section 2.1), +0.0261 / +0.0065 at full precision, so the row is +0.0259 / +0.0062 with draw spreads 0.0017 / 0.0004, and the pre-existing encoder is the middle draw on assist2017 and the strongest on junyi, not the weakest. The superseded 2026-09-18 note follows for provenance. THE 353,597 ROW WAS REVISED DOWNWARD ON 2026-09-18. It previously read +0.0260
and +0.0064 from a single encoder, `edubert_ednet_pretrain_full_encoder.pt`
(loss 2.8784, log `pretrain_ednet_7744629.log`, built 2026-06-20). Two further
encoders were built under the section-11 recipe, `..._n353597d1` (loss 2.8872,
job 10410464) and `..._n353597d2` (loss 2.8740, job 10410468), and their 24
transfer runs collected (jobs 10418184 to 10418706, all COMPLETED). The
pre-existing encoder is the WEAKEST of the three on both targets, so the
single-draw figures were low rather than high. Quote +0.0250 and +0.0055.

ONE PROPERTY OF THIS ROW DIFFERS FROM EVERY OTHER SIZE. At full corpus
`--n_students 353597` selects the entire training split, so there is nothing to
subsample and the three draws differ in the pretraining seed ONLY. At every
smaller size a draw varies both the sampled students and the initialization.
The 0.0017 and 0.0004 spreads here therefore bound initialization variance
alone and are not directly comparable to the spreads in the table above. Worth
noting that they are nonetheless the same order of magnitude, which suggests
initialization variance rather than sampling variance dominates encoder fit
across the whole ladder.

THE 1,366 ROW IS A STABILITY BOUNDARY, NOT A MEASUREMENT. Four encoders at that
size span 0.7088 in final mlm loss (4.5344 to 5.2432) against a chance value of
ln(143) + ln(2) = 5.656, so they range from barely-trained to nearly-untrained.
Downstream the fine-tune becomes bimodal: 24 runs were executed TWICE with an
identical command, identical encoder and identical seed, and differ by up to
0.0700 AUC, median 0.0198 to 0.0423 depending on the cell, with junyi values
piling up at either ~0.6835 or ~0.732 and almost nothing between. For scale,
the largest effect anywhere in this file is +0.0261. Report this row as a
characterized failure mode with the duplicate-execution evidence attached;
never as a point estimate.

PROVENANCE NOTE ON THE 1,366 d42 ENCODER: it was built interactively (job
10349907, node d1013, 2026-09-14 17:58:52 to 18:00:12) without `--wandb`, so it
has no job log and no W&B run, and it is the only encoder in the ladder on
unpinned hardware. Its loss of 4.5344 is recorded from the terminal session.

DISCARDED RUNS: a first batch of 24 transfer runs at 150,000 (jobs 10362252 to
10362281, submitted 12:07) loaded encoders that had not finished training; the
pretraining script writes a checkpoint on every loss improvement, and jobs
10361662 and 10361663 did not end until 13:17. Those logs are quarantined in
`stale_n150000d/` and MUST NOT be aggregated. They produced a spurious draw
spread of 0.0175 which disappeared to 0.0012 on the valid rerun. One run,
`kt_junyi_fromednet_n150000d2_src_n3000_seed5`, executed twice in the valid
batch (0.7388 and 0.7391); either is usable.

_Read: holding source identity fixed and varying only student count reproduces
the entire range of behaviour seen across the three real sources. Below ~15,000
pretraining students EdNet-as-source does not help and on junyi actively hurts;
above ~49,153 it helps on both targets; the sign flip sits between 15,000 and
49,153 and replicates on both targets across three independently built encoders
per size, with a draw spread never above 0.0018. Corpus SIZE is therefore doing
the work, not corpus identity. Two further observations. (a) EdNet cut to
Junyi's 49,153 students gives +0.0177 [+0.0162,+0.0194] on assist2017 against
real Junyi's +0.0214 [+0.0196,+0.0231], so at matched size EdNet is if anything
the weaker corpus per student and its full-scale advantage is entirely a size
effect. (b) Within a fixed vocabulary the pretraining losses ARE comparable, so
this is the first clean loss-versus-transfer test: loss falls smoothly and
monotonically while transfer is a threshold, with 50.6% of the total loss
improvement (4.5344 to 3.6959) buying a transfer change of -0.0001 to -0.0004.
Loss tracks transfer ordinally (Spearman -0.83 on both targets) but not
proportionally. (c) The curve keeps rising at the top, with diminishing returns (CORRECTED 2026-09-23 (tools/patches/patch_results_full_precision.py); it read "saturates" on the copied 353,597 value). Going from
150,000 to the full 353,597 students, a 2.4-fold increase in corpus, buys
+0.0018 on assist2017 (+0.0241 to +0.0259) and +0.0019 on junyi (+0.0043 to
+0.0062), and every 353,597 draw exceeds every 150,000 draw on both targets
(exact one-sided rank test p = 0.05, the floor at three draws per size). The step
is smaller than the one below it (+0.0063 and +0.0029 from 49,153 to 150,000).
The defensible statement is that transfer rises steeply from 5,000 to 49,153,
continues to 150,000, and keeps rising more slowly to the full corpus; no plateau
appears in the measured range. The target side (section 3) differs: there the
benefit shrinks as target data grows._

CORRECTION (2026-10-09, see 11.1). Two statements in the reading above do not hold once the number
of optimizer updates is matched. "Corpus SIZE is therefore doing the work": at the 49,153 rung's
3,850 updates, 15,000 learners transfer as well as 49,153, so the sign flip between 15,000 and
49,153 is an update effect; a shortfall remains at 5,000. "(a) ... at matched size EdNet is if
anything the weaker corpus per student": the Junyi encoder trained for 20 epochs (7,700 updates)
against 10 for EdNet 49,153 (3,850), and at matched learners and updates the two tie. The interval
[+0.0162,+0.0194] has no recorded method; by the method of 11.1 the 49,153 gain on assist2017 is
+0.0177 [+0.0172, +0.0185], draw spread 0.0018. Points (b) and (c) keep their numbers, but (b)'s
losses are training losses at a fixed 10 epochs, so they also vary with the number of updates.

DIGIT COLLISION: this Spearman -0.83 is a THIRD quantity at that magnitude,
alongside the probe-vs-transfer rho +0.83 (section 6) and the scale/pps
confound r -0.83 (section 5). Never mix them.
### 11.1 Update-matched controls: number of updates against number of learners (2026-10-09; analysis/budget_control.py, slurm/generators/gen_budget_control.sh)

Why. Every encoder in the table above trains for 10 epochs at batch 128, so the number of optimizer
updates is ceil(learners / 128) x 10 and grows with the corpus, from 400 at 5,000 learners to 27,630
at 353,597. The checkpoints record the source encoders' recipes (recipe_check_10871830.log): Junyi
20 epochs, batch 128, lr 1e-3, warm-up 0.05 (best epoch 20, so 7,700 updates over 49,153 learners);
EdNet full corpus and EdNet 49,153 (draw 42) 10 epochs, batch 128, warm-up 0.05 (best epoch 10);
ASSISTments 2017 100 epochs, batch 64, warm-up 0.1 (best epoch 95). Each saved encoder is the one
with the lowest training loss (scripts/pretrain_edubert.py), so the losses in the table above are
training losses, not held-out losses.

Design. Encoders edubert_ednet_pretrain_ednet_n{SIZE}e{EPOCHS}{,d1,d2}_encoder.pt with the
section-11 recipe except the epoch count and the same draw seeds (42, 1, 2, so the same sampled
learners): 49,153 x 20 epochs (7,700 updates, Junyi's), 15,000 x 33 (3,894) and 5,000 x 96 (3,840),
the last two matched to the 49,153 rung's 3,850. Fine-tunes
kt_<t>_fromednet_n{SIZE}e{EPOCHS}{,d1,d2}_bud_n3000_seed{1,2,3,4,5,42} on assist2017 and junyi,
N=3000, 20 epochs, gpu:v100-sxm2: 108 runs, paired with the scratch controls above. Test AUC is the
W&B full-precision value (wandb_budget_by_id.jsonl), each checked against its log's 4 dp value; the
training losses come from the budget_pretrain_ednet_n{SIZE}e{EPOCHS}*_<job>.log files.

Method, for this subsection and the per-size intervals of the 10-epoch ladder: a draw's gain is its
6-seed mean of (run - scratch at that seed); a condition's gain is the mean over its draws; the 95%
interval resamples the 6 seeds of the across-draw mean (20,000 resamples, random.Random(0),
boot_mean_ci of analysis/build_transfer_benchmark.py); the draw spread (encoder-build variance) is
reported beside it; differences pair the across-draw means by seed.

Files (md5): budget_control_summary.tsv c1b14438e4d6a547af7952ebbc4b9fe4, budget_control_diffs.tsv
722e1164514e934329a671a1f9ef06fd, budget_control_runs.tsv 27cb94677b1c1bc9f7adca203fb252c6,
wandb_budget_by_id.jsonl b2166758dde5ec76272fb7e69155c5b1.

| target | source learners | epochs | updates | gain [95% CI] | seeds + | draw spread | best training loss (d42 / d1 / d2) |
|---|---|---|---|---|---|---|---|
| assist2017 | 5,000 | 10 | 400 | -0.0018 [-0.0024, -0.0011] | 0/6 | 0.0013 | section 11 table |
| assist2017 | 15,000 | 10 | 1,180 | +0.0002 [-0.0003, +0.0008] | 4/6 | 0.0010 | section 11 table |
| assist2017 | 49,153 | 10 | 3,850 | +0.0177 [+0.0172, +0.0185] | 6/6 | 0.0018 | section 11 table |
| assist2017 | 150,000 | 10 | 11,720 | +0.0241 [+0.0236, +0.0244] | 6/6 | 0.0012 | section 11 table |
| assist2017 | 353,597 | 10 | 27,630 | +0.0259 [+0.0251, +0.0269] | 6/6 | 0.0017 | section 11 table |
| assist2017 | 49,153 | 20 | 7,700 | +0.0216 [+0.0209, +0.0224] | 6/6 | 0.0005 | 2.9946 / 2.9960 / 2.9946 |
| assist2017 | 15,000 | 33 | 3,894 | +0.0177 [+0.0175, +0.0179] | 6/6 | 0.0026 | 3.0984 / 3.0743 / 3.0798 |
| assist2017 | 5,000 | 96 | 3,840 | +0.0148 [+0.0143, +0.0152] | 6/6 | 0.0035 | 2.9866 / 2.9907 / 3.0080 |
| junyi | 5,000 | 10 | 400 | -0.0037 [-0.0045, -0.0028] | 0/6 | 0.0006 | section 11 table |
| junyi | 15,000 | 10 | 1,180 | -0.0023 [-0.0030, -0.0016] | 0/6 | 0.0010 | section 11 table |
| junyi | 49,153 | 10 | 3,850 | +0.0014 [+0.0007, +0.0021] | 6/6 | 0.0008 | section 11 table |
| junyi | 150,000 | 10 | 11,720 | +0.0043 [+0.0033, +0.0052] | 6/6 | 0.0002 | section 11 table |
| junyi | 353,597 | 10 | 27,630 | +0.0062 [+0.0055, +0.0070] | 6/6 | 0.0004 | section 11 table |
| junyi | 49,153 | 20 | 7,700 | +0.0032 [+0.0024, +0.0040] | 6/6 | 0.0008 | 2.9946 / 2.9960 / 2.9946 |
| junyi | 15,000 | 33 | 3,894 | +0.0008 [+0.0000, +0.0015] | 5/6 | 0.0002 | 3.0984 / 3.0743 / 3.0798 |
| junyi | 5,000 | 96 | 3,840 | -0.0002 [-0.0010, +0.0004] | 4/6 | 0.0006 | 2.9866 / 2.9907 / 3.0080 |
| assist2017 | 49,153 (Junyi encoder) | 20 | 7,700 | +0.0214 [+0.0197, +0.0232] | 6/6 | one encoder | not comparable (Junyi vocabulary) |

| target | a minus b | difference [95% CI] | seeds + |
|---|---|---|---|
| assist2017 | matched 49153 20 minus ladder 49153 10 | +0.0039 [+0.0028, +0.0049] | 6/6 |
| assist2017 | matched 15000 33 minus ladder 15000 10 | +0.0175 [+0.0170, +0.0181] | 6/6 |
| assist2017 | matched 5000 96 minus ladder 5000 10 | +0.0165 [+0.0157, +0.0173] | 6/6 |
| assist2017 | matched 15000 33 minus ladder 49153 10 | -0.0000 [-0.0007, +0.0006] | 3/6 |
| assist2017 | matched 5000 96 minus ladder 49153 10 | -0.0030 [-0.0041, -0.0021] | 0/6 |
| junyi | matched 49153 20 minus ladder 49153 10 | +0.0018 [+0.0013, +0.0023] | 6/6 |
| junyi | matched 15000 33 minus ladder 15000 10 | +0.0031 [+0.0026, +0.0036] | 6/6 |
| junyi | matched 5000 96 minus ladder 5000 10 | +0.0035 [+0.0028, +0.0042] | 6/6 |
| junyi | matched 15000 33 minus ladder 49153 10 | -0.0005 [-0.0011, +0.0000] | 2/6 |
| junyi | matched 5000 96 minus ladder 49153 10 | -0.0015 [-0.0022, -0.0009] | 0/6 |
| assist2017 | junyi_source 49153 20 minus matched 49153 20 | -0.0002 [-0.0019, +0.0016] | 2/6 |
| assist2017 | junyi_source 49153 20 minus ladder 49153 10 | +0.0037 [+0.0023, +0.0051] | 6/6 |

_Read: with the number of updates matched to the 49,153 rung, 15,000 learners transfer as well as
49,153 learners trained for 10 epochs: the difference is -0.0000 [-0.0007, +0.0006] on assist2017
and -0.0005 [-0.0011, +0.0000] on junyi. At the same update count 5,000 learners fall short, -0.0030
and -0.0015 with both intervals below zero. Doubling the updates at 49,153 learners adds +0.0039 and
+0.0018. At matched learners and updates the Junyi encoder and EdNet 49,153 tie on assist2017
(-0.0002 [-0.0019, +0.0016]), while against the 10-epoch EdNet 49,153 Junyi leads by +0.0037. So the
sign change between 15,000 and 49,153 in the ladder is an effect of the number of updates, and a
data shortfall remains at 5,000 learners at this update count. Going from 150,000 to 353,597
learners at 10 epochs adds +0.0018 on assist2017 and +0.0019 on junyi at full precision, and every
353,597 draw exceeds every 150,000 draw on both targets; that step also multiplies the updates by
2.4 (11,720 to 27,630), so it is not budget-matched either. Caveats: 96 epochs on 5,000 learners may
overfit (only training loss is recorded); the matched-scale comparison has one target; the 5,000 x
96 draw spread on assist2017 (0.0035) is the largest in this section._

### 12.2 Recipe-matched objective comparison (each objective rebuilt 3 times under the full encoder's recipe, 10 epochs, batch 128, 5% warm-up; per-seed values averaged over the builds; 6 seeds; EdNet source)

| target | full | skill_only | correct_only | scratch | skill minus correct | best (top-equivalent) |
|---|---|---|---|---|---|---|
| assist2017 | 0.6895 | 0.6863 | 0.6639 | 0.6648 | +0.0224 | full |
| junyi | 0.7231 | 0.7159 | 0.7283 | 0.7121 | -0.0124 | correct_only |
| algebra2005 | 0.7867 | 0.7876 | 0.7721 | 0.7806 | +0.0155 | skill_only, full, scratch |
| bridge2006 | 0.7748 | 0.7731 | 0.7670 | 0.7733 | +0.0060 | full |
| assist2009 | 0.8704 | 0.8695 | 0.8670 | 0.8698 | +0.0025 | full, scratch |
| algebra2006 | 0.7892 | 0.7886 | 0.7785 | 0.7867 | +0.0102 | full, skill_only |

Build against seed variance (draw by seed layout, 3 builds on shared fine-tune seeds, all 18
objective-target pairs): the full objective shows no build effect on any target (every p above
0.5); the single-signal objectives reach p < 0.05 in 3 of 12 pairs, about one expected by chance.
Every build SD is at most 0.0012, against seed SDs of 0.0007 to 0.0045 (0.0161 for the noisy
algebra2005 correct_only cell).

_Read: skill minus correct keeps its sign on all six targets, so the objective reversal is not a
product of the recipe mismatch in the original single-signal encoders, and correct_only stays below
scratch on the four later datasets. Decision uncertainty in this benchmark comes mainly from
fine-tune seeds, not encoder builds._

### 15.4 Other papers' corrections (sections 1 to 11.1, 12.2, EXPERIMENTS.md)

Task: the other papers' items of the cross-check (sections 1 to 11.1, 12.2, EXPERIMENTS.md).
Evidence class: post hoc; analysis/crosscheck_20261208_other.py recomputes the full-scale section 3
gains from W&B values at full precision, the listed exact ties of sections 3 to 11 (a full scan of
3.2 only), the 12.2 top-equivalent set and the chance-level losses, and aborts unless it reproduces
the values these sections print where it overlaps them.

Files (md5): analysis/crosscheck_20261208_other.py f5948fae3972890f81d1d9bc4003be60,
tests/test_crosscheck_20261208_other.py 927d77d10fcfdba104456d7d180d07b8,
crosscheck_20261208_other_report.md 02308ef54408308a9ed964180a6808e2; the report is written to
benchmark_final/ on the cluster.

Corrections:

- PO-1 (3). "at full target scale every cross-dataset gain falls to within noise of zero" and "Only
  survivor at full scale": on the full-scale runs (table PO-1 below; W&B values at full precision,
  the bootstrap of analysis/paired_bootstrap_pair.py) EdNet from Junyi is +0.0011 [+0.0008, +0.0014]
  6/6 and Junyi from ASSIST -0.0003 [-0.0005, -0.0000] 1/6 (exact upper end -0.000002), so two
  cross-dataset intervals exclude zero, and Junyi in-domain +0.0010 [+0.0008, +0.0012] 6/6 is a
  second in-domain survivor beside EdNet in-domain +0.0070 [+0.0066, +0.0075] 6/6. The Junyi from
  ASSIST interval excludes zero by 0.000002 on 6 seeds, so it is borderline. Read: at full target
  scale the largest cross-dataset gain is +0.0011 (EdNet from Junyi), against in-domain +0.0070
  (EdNet) and +0.0010 (Junyi).
- PO-2 (5). "| Bridge2006 | 2.790 |": 1373.0 / 492 = 2.79065, so 2.791 at 3 dp, as section 0.1
  prints.
- PO-3 (3.1, 3.2, 3.3, 8.2, 11). 15 cells are exact decimal ties printed toward zero (table PO-3
  below, each with its value by the rule), on the basis each section used: 5 dp W&B summaries for
  3.1 and 3.2, 4 dp log banners for 3.3, 8.2 and 11. On full-precision W&B values the 8.2 mean is
  0.5476 (not a tie); the 3.3 and 11 cells were not recomputed at full precision. Each changes the
  printed value by one unit in its last place.
- PO-4 (8). The section 8 summary still quotes in-domain K=5 +0.0968 [+0.0295,+0.1637] 6/8, the
  first-copy value; on the corrected grid of 8.2 it is +0.0902 [+0.0153, +0.1601] 4/6 (seeds 4 and 5
  dropped).
- PO-5 (12.2). The assist2009 row lists the top-equivalent set as "full, scratch"; skill_only trails
  full by 0.000927, inside the 0.001 practical tie, and gold_cells.tsv marks it top_equivalent no,
  top_equivalent_practical yes (table PO-5 below). The column is the strict set; the practical set
  is full, skill_only, scratch.
- PO-6 (12.2). "Every build SD is at most 0.0012, against seed SDs of 0.0007 to 0.0045": the record
  does not define the build SD or the seed SD, and the cross-check could reproduce them only under
  one assumed decomposition. Treat both definitions as unrecorded.
- PO-7 (wording). (a) Section 5: "the ordering and the regime split are identical under both
  definitions": under the 512-step cap Bridge2006 (1.041) falls below Algebra2006 (1.058), while on
  raw length it is above (2.791 against 2.414); the regime split is unchanged. (b) Section 8: "WORSE
  than scratch at every clean K": the K=50 interval, -0.0373 [-0.0651,+0.0007], spans zero, which
  the 8.1 Read notes after opening with the same "every clean K" claim; and "ASSIST dropout
  pretraining doesn't help" (section 9) is the wording 8.1 says not to use. (c) Section 11: "All
  eighteen 353,597 draw-by-target cells": 3 draws by 2 targets are six cells. (d) Section 2: the
  chance-level skill loss ln(K+1) (4.63, 4.96, 7.19) leaves out the correctness term ln 2 that
  section 11 includes for the same loss; with it, 5.33, 5.66 and 7.88 (table PO-7 below). (e)
  Section 9: the macro_top1 gap "requires a targeted rerun (N=25 and N=1000": those reruns were done
  (section 3.3); the open gap is N=50, 100, 200 and 500.
- PO-8 (no surviving source). The cross-check found no log, output or pinned input that holds these
  values, so they cannot be rechecked and are marked unsupported, not replaced: the scratch cells of
  the earlier 3-seed cross-check (section 1, "reproduce here to within 0.0009"); the pooled r = 0.26
  (section 6); the section 7 geometry values (r=+0.87, rho=-0.68, rho=-0.32;
  scripts/analyze_skill_embeddings.py computes such quantities, but no run of it is recorded);
  indomain K=10 seed 42 0.7261 (8.2); the 1,366 d42 loss 4.5344 (section 11, already marked as from
  the terminal session) and with it the 50.6% loss improvement and the transfer change of -0.0001 to
  -0.0004; the Spearman -0.83 on both targets (section 11); and the scale/pps confound r -0.83 that
  section 11 attributes to section 5, which records no such value. The n_skills LODO 6/7 (section 5)
  is supported: analysis/lodo_regime.py (0ad19e0fe300e5abf29e205df9d529bf), which needs no input
  files, reproduces it.
- PO-9 (4). The objective-ablation table mixes target sizes without saying so: the assist2017, ednet
  and junyi rows are on n1000 targets (runs edubert_assist2017_objabl_*_n1000_seed*,
  edubert_ednet_regime_ednet_*_n1000_seed*, edubert_junyi_objabl2_*_n1000_seed*), the algebra2005,
  bridge2006, assist2009 and algebra2006 rows on their full splits.
- PO-10 (EXPERIMENTS.md). The Week 6 experiments map was undated and partly superseded (its AKT
  baselines by the base2 campaign of section 1); it now carries a dated header that points to this
  record. Its content is unchanged.

Report as written by analysis/crosscheck_20261208_other.py, its title replaced by this heading and
its headings lowered two levels:

Post-hoc diagnostic for the cross-check of 2026-12-08; it changes no rule and no result.

Inputs (relative to the code root; processed/ relative to the processed root; a log group manifest is the sorted list of "name md5" lines, one per file):

- wandb_by_id.jsonl 5e75c932fc9e133b3283502d9f700623
- nextskill_results_long.csv 463504ed0ac37ea9b5019262267b9b01
- benchmark_final/gold_cells.tsv 3e89bb7b7c644ec0c19d95655214c1a7
- processed/assist2017/vocab_stats.md aaecb94bdd274b5516fd56c820bbedd5
- processed/assist2017/skill_vocab.json df1abddb2417981670de288f927a7629
- processed/ednet/vocab_stats.md 2361457ef58f4792c37a6642b219cbe5
- processed/ednet/skill_vocab.json 6517924254a1208307671bb90209d602
- processed/junyi/vocab_stats.md d92323db6140ea114e89864edc82d9e2
- processed/junyi/skill_vocab.json 1230839d8eaeadace69721e1a4be9c08
- processed/bridge2006/vocab_stats.md d4ddac94cd1ec3bcbee50f6e62c61715
- processed/bridge2006/skill_vocab.json e7556d4a2e1fe31bf1ba2f62a2772f3e
- log group s3_ktfull (w7_ktfull_*.log): 49 files, manifest md5 df3e1a1497365768ac11da6dd148979c
- log group s31_sweep (w5_nextskill_sweep_*.log + w5_nsauc_*.log): 4 files, manifest md5 a9a82c0009f4378c3dc6c9c89e1b3114
- log group s33_mt1 (w9_mt1_*.log): 6 files, manifest md5 6319ed4a7174ef661aa65009f20dbac7
- log group s82_fromassist_k5 (w6_de_fromassist_k5_*.log + w6_drop_ednet_k5_*.log + w7_de_fromassist_k5_*.log): 11 files, manifest md5 201d9dad758f2ac1e7d0dce6bdaa8a64
- log group s11_n1366 (kt_assist_fromednet_n1366d[12]_src_n3000_seed*.log + kt_junyi_fromednet_n1366d[12]_src_n3000_seed*.log): 48 files, manifest md5 3eac63da7cbb90e26c1a0d5e61c14281

Code:

- analysis/crosscheck_20261208_other.py f5948fae3972890f81d1d9bc4003be60
- analysis/paired_bootstrap_lak.py 890722874f807c9174e47775ab271714 (imported: boot_ci, the section 3.2 bootstrap)
- analysis/paired_bootstrap_pair.py a7bcfc4e2af24110e08577b255317f7d (resampling replicated: the section 3 bootstrap)

Rounding: exact values (Fraction over the stored decimal text; square roots and logarithms at 60 significant digits), rounded once, ties half away from zero (Decimal ROUND_HALF_UP).

#### PO-1. Section 3, full-scale KT (w7_ktfull runs)

Basis: W&B summary test/auc at full precision, each run joined to its log by the W&B run id in the log's View run line; for every joined run the 4 dp log banner equals the W&B value rounded to 4 dp. 49 logs; 48 joined runs, 48 run names; 48 ktfull runs in the W&B export, all joined.

Mean and population SD over seeds 1, 2, 3, 4, 5, 42. Gain: mean of the per-seed differences against scratch, paired by seed. Interval: the bootstrap of analysis/paired_bootstrap_pair.py (random.Random(42), 20,000 resamples of the paired gaps in sorted seed order, lower end sorted[500], upper end sorted[19499]), with the resample means computed exactly. k: seeds with a positive gain.

| target | source | n | mean ±pstdev | gain | 95% interval | k/n | gain (6 dp) | interval (6 dp) | interval excludes 0 |
|---|---|---|---|---|---|---|---|---|---|
| EdNet (n20000) | scratch | 6 | 0.6777 ±0.0004 | - | - | - | - | - | - |
| EdNet (n20000) | in-domain | 6 | 0.6846 ±0.0004 | +0.0070 | [+0.0066, +0.0075] | 6/6 | +0.006965 | [+0.006573, +0.007492] | yes |
| EdNet (n20000) | from Junyi | 6 | 0.6788 ±0.0003 | +0.0011 | [+0.0008, +0.0014] | 6/6 | +0.001103 | [+0.000847, +0.001393] | yes |
| EdNet (n20000) | from ASSIST | 6 | 0.6777 ±0.0005 | +0.0001 | [-0.0003, +0.0004] | 3/6 | +0.000059 | [-0.000314, +0.000406] | no |
| Junyi (n40000) | scratch | 6 | 0.7572 ±0.0003 | - | - | - | - | - | - |
| Junyi (n40000) | in-domain | 6 | 0.7581 ±0.0001 | +0.0010 | [+0.0008, +0.0012] | 6/6 | +0.000967 | [+0.000770, +0.001223] | yes |
| Junyi (n40000) | from EdNet | 6 | 0.7570 ±0.0003 | -0.0001 | [-0.0003, +0.0001] | 2/6 | -0.000128 | [-0.000347, +0.000092] | no |
| Junyi (n40000) | from ASSIST | 6 | 0.7569 ±0.0001 | -0.0003 | [-0.0005, -0.0000] | 1/6 | -0.000286 | [-0.000527, -0.000002] | yes |

Reproduction: EdNet in-domain gives +0.0070 [+0.0066, +0.0075] 6/6, as recorded in section 3.

check: PO-1 EdNet in-domain +0.0070 [+0.0066, +0.0075] 6/6; EdNet from Junyi +0.0011 [+0.0008, +0.0014] 6/6; EdNet from ASSIST +0.0001 [-0.0003, +0.0004] 3/6; Junyi in-domain +0.0010 [+0.0008, +0.0012] 6/6; Junyi from EdNet -0.0001 [-0.0003, +0.0001] 2/6; Junyi from ASSIST -0.0003 [-0.0005, -0.0000] 1/6

#### PO-2. Section 5, Bridge2006 practice per skill

processed/bridge2006/vocab_stats.md: median sequence length 1373.0, skills (first-KC) 492; skill_vocab.json holds 492.

- 1373.0 / 492 = 2.790650406504 (12 dp); 5 dp 2.79065; 3 dp 2.791

check: PO-2 Bridge2006 1373.0/492 = 2.79065 (5 dp), 2.791 (3 dp)

#### PO-3. Exact decimal ties printed toward zero (sections 3.1, 3.2, 3.3, 8.2, 11)

Each value is computed exactly from the values the section used (basis column) and lies exactly halfway at 4 dp. Printed: the value in RESULTS.md (9d78685f46477fb34dd6c65d3403d076). Under the rule: ties half away from zero. The 3.1 and 3.2 basis, nextskill_results_long.csv, equals the W&B summary blocks of the w5 sweep logs for all 72 runs. For 3.2 the printed values are also recomputed on the float path of analysis/paired_bootstrap_lak.py (per-seed gaps in seed order 1, 2, 42; bootstrap random.Random(0), 20,000 resamples; interval ends taken exactly on the same resamples) and match.

| section | cell | basis | exact | printed | under the rule |
|---|---|---|---|---|---|
| 3.1 | test top-1 table, row ednet, N=200 (mean of 3 seeds) | 5 dp W&B summary (nextskill_results_long.csv) | 0.77435 | 0.7743 | 0.7744 |
| 3.2 | row N=25 junyi, per-seed gap, seed 42 | 5 dp W&B summary (nextskill_results_long.csv) | +0.07895 | +0.0789 | +0.0790 |
| 3.2 | row N=100 ednet, per-seed gap, seed 42 | 5 dp W&B summary (nextskill_results_long.csv) | +0.00645 | +0.0064 | +0.0065 |
| 3.2 | row N=200 ednet, per-seed gap, seed 1 | 5 dp W&B summary (nextskill_results_long.csv) | +0.00035 | +0.0003 | +0.0004 |
| 3.2 | row N=500 ednet, per-seed gap, seed 42 | 5 dp W&B summary (nextskill_results_long.csv) | +0.01045 | +0.0104 | +0.0105 |
| 3.2 | row N=500 junyi, per-seed gap, seed 2 | 5 dp W&B summary (nextskill_results_long.csv) | +0.01445 | +0.0144 | +0.0145 |
| 3.2 | row N=1000 junyi, per-seed gap, seed 42 | 5 dp W&B summary (nextskill_results_long.csv) | +0.01525 | +0.0152 | +0.0153 |
| 3.2 | row N=100 ednet, 95% CI upper end | 5 dp W&B summary (nextskill_results_long.csv) | +0.00645 | +0.0064 | +0.0065 |
| 3.2 | row N=200 ednet, 95% CI lower end | 5 dp W&B summary (nextskill_results_long.csv) | +0.00035 | +0.0003 | +0.0004 |
| 3.2 | row N=500 ednet, 95% CI upper end | 5 dp W&B summary (nextskill_results_long.csv) | +0.01045 | +0.0104 | +0.0105 |
| 3.2 | row N=500 junyi, 95% CI upper end | 5 dp W&B summary (nextskill_results_long.csv) | +0.01445 | +0.0144 | +0.0145 |
| 3.2 | row N=1000 junyi, 95% CI upper end | 5 dp W&B summary (nextskill_results_long.csv) | +0.01525 | +0.0152 | +0.0153 |
| 3.3 | Read, median absolute delta of the mt1 top-1 against 3.1 over the 24 cells (max 0.0101) | 4 dp log banners (nsauc run preferred, as in 3.1) | 0.00075 | 0.0007 | 0.0008 |
| 8.2 | row fromassist, K=5, mean (n=8; per seed s1 0.5164, s2 0.6053, s3 0.5000, s4 0.5218, s5 0.6753, s6 0.5364, s7 0.5130, s42 0.5122) | 4 dp log banners, first copy by job id | 0.54755 | 0.5475 | 0.5476 |
| 11 | 1,366 row, duplicate executions, assist2017 draw d1, median absolute difference over 6 seed pairs (lower end of the printed range) | 4 dp log banners | 0.01985 | 0.0198 | 0.0199 |

Other values in the same tables and cells (no change):

- 3.2 row N=50 ednet, per-seed gap, seed 2: exact -0.01695, printed -0.0170, by the rule
- 3.2 row N=50 ednet, 95% CI lower end: exact -0.01695, printed -0.0170, by the rule
- 3.2 row N=500 ednet, per-seed gap, seed 1: exact +0.00735, printed +0.0074, by the rule
- 3.2 row N=500 ednet, 95% CI lower end: exact +0.00735, printed +0.0074, by the rule
- 3.2 row N=500 indomain, per-seed gap, seed 2: exact +0.01395, printed +0.0140, by the rule
- 3.2 row N=500 indomain, 95% CI upper end: exact +0.01395, printed +0.0140, by the rule
- 3.2 row N=1000 ednet, per-seed gap, seed 2: exact +0.01035, printed +0.0104, by the rule
- 3.2 row N=1000 ednet, per-seed gap, seed 42: exact +0.01395, printed +0.0140, by the rule
- 3.2 row N=1000 ednet, 95% CI lower end: exact +0.01035, printed +0.0104, by the rule
- 3.2 row N=1000 ednet, 95% CI upper end: exact +0.01395, printed +0.0140, by the rule
- 8.2 row fromassist, K=5: pstdev on the same basis 0.0571; mean of the full-precision W&B values of the same copies 0.5476 (not a tie)
- 11 1,366 duplicates assist2017 d2: median 0.04225 (exact tie), 4 dp 0.0423, printed 0.0423, by the rule; max 0.0573
- 11 1,366 duplicates junyi d1: median 0.0403 (not a tie), 4 dp 0.0403; max 0.0480
- 11 1,366 duplicates junyi d2: median 0.0209 (not a tie), 4 dp 0.0209; max 0.0497
- 11 1,366 duplicates: largest absolute difference over the 24 pairs 0.0700

check: PO-3 15 cells are exact ties on their basis and printed toward zero (1 in 3.1, 6 gaps and 5 interval ends in 3.2, 1 in 3.3, 1 in 8.2, 1 in 11)

#### PO-5. Section 12.2, assist2009 top-equivalent set

benchmark_final/gold_cells.tsv, track A-r128, target assist2009, budget full_split (the 12.2 recipe-matched comparison):

| candidate | mean | 4 dp | top_equivalent | top_equivalent_practical |
|---|---|---|---|---|
| full | 0.8704038415768093 | 0.8704 | best | yes |
| skill_only | 0.869477045069186 | 0.8695 | no | yes |
| correct_only | 0.8669572282272272 | 0.8670 | no | no |
| scratch | 0.8697517641789245 | 0.8698 | yes | yes |

- full minus skill_only: exact +0.0009267965076233 (decimal values of the stored means), 6 dp +0.000927; below 0.001: yes
- skill_only: top_equivalent no, top_equivalent_practical yes

check: PO-5 assist2009 A-r128 full minus skill_only +0.000927; skill_only top_equivalent no, top_equivalent_practical yes

#### PO-7 (S16). Section 2, chance-level skill loss

K from the Distinct skills line of each processed/<dataset>/vocab_stats.md, equal to the length of its skill_vocab.json. ln at 60 significant digits, rounded once.

| dataset | K | ln(K+1) | 2 dp | ln(K+1) + ln 2 | 2 dp |
|---|---|---|---|---|---|
| assist2017 | 102 | 4.634729 | 4.63 | 5.327876 | 5.33 |
| ednet | 142 | 4.962845 | 4.96 | 5.655992 | 5.66 |
| junyi | 1326 | 7.190676 | 7.19 | 7.883823 | 7.88 |

check: PO-7 ln(K+1) 4.63 / 4.96 / 7.19; with ln 2 5.33 / 5.66 / 7.88 (K = 102, 142, 1326; assist2017, ednet, junyi)

_Read: one reading of substance changes: at full target scale two cross-dataset intervals exclude
zero (EdNet from Junyi +0.0011; Junyi from ASSIST -0.0003, borderline), so section 3's "within noise
of zero" and "only survivor" are too strong, although the largest full-scale cross-dataset gain is
+0.0011, against +0.0070 for EdNet in-domain. The rest are 15 exact ties, a stale summary value in
section 8, wording errors, an unstated table design in section 4, and values with no surviving
source, now marked._

### 15.8 Follow-up: other papers (section 11; 15.4)

Task: the section 11 question of 15.5. Evidence class: post hoc; the values are in part F3 of the
report in 15.5.

Corrections:

- PO-11 (11; 15.4, PO-3). "differ by up to 0.0700 AUC, median 0.0198 to 0.0423 depending on the
  cell" describes the 24 duplicated runs of the 1,366 row (48 executions); section 11 names no
  basis. On the 4 dp log banners (report part F3) the medians are 0.0199 (assist2017 d1, exact
  0.01985, printed toward zero as 0.0198; PO-3), 0.0423 (assist2017 d2, exact 0.04225), 0.0403
  (junyi d1) and 0.0209 (junyi d2), largest difference 0.0700; on the full-precision W&B values they
  are 0.0199, 0.0422, 0.0404 and 0.0209, largest difference 0.0699. PO-3's "the 3.3 and 11 cells
  were not recomputed at full precision" no longer holds for section 11. Read: differ by up to
  0.0699 AUC, median 0.0199 to 0.0422 depending on the cell (W&B full precision).

_Read: at full precision the 24 duplicated runs of the 1,366 row (48 executions) differ by up to
0.0699 AUC, with medians 0.0199 to 0.0422 by cell._

### 15.11 Correction: section 5 truncation below K = 512 lost the pretrained positional table

Task: the code audit of 2026-12-01 (item 1) found that the section 5 truncation fine-tunes could not
load the encoders' pretrained positional table below K = 512; a correction was recorded as due after
the Paper B experiments (decisions_log, 2026-12-08). Section 5 is an Other-papers section (TLT
range). Design: docs/section5_truncation_check_design.md (commit 4965e60, 2026-12-21), committed
before the check ran on any log; the script and its tests (commit e74af2b) were tested on synthetic
fixtures only before that run. Evidence class: descriptive (a code and log audit); no AUC in section
5 is recomputed or changed. Method: the fine-tunes ran scripts/finetune_edubert.py as it was before
commit bc69195 (md5 07ccdf17174827b58b2a28154d5f4335), which built the model's positional table with
--max_seq_len rows and loaded only the encoder tensors whose shape matched;
slurm/generators/gen_task1_truncation.sh passes --max_seq_len K for K = 10 to 320 and
slurm/generators/gen_task1_anchor.sh passes --max_seq_len 512 for the pretrained K = 512 cells.
scripts/pretrain_edubert.py builds the encoder's table with --max_seq_len rows (default 512); which
command built these three checkpoints is not checked here, but their table fits the K = 512 models.
Since bc69195 the fine-tune script stops when a shared tensor does not fit and takes --model_max_len
for the table size. analysis/section5_truncation_check.py (job 12769340, 2026-12-21) read the 168
logs of the 28 cells named in section 5's provenance line (6 seeds each) and counted, per cell, the
logs whose skipped-tensor list holds pos_emb.weight; a log without a skipped-tensor line counts as
not skipping it. The result equals the expectation the design stated before the run.

Files (md5): docs/section5_truncation_check_design.md 578d61dbe745158eb6854b513350f2e9,
analysis/section5_truncation_check.py 193d146d48dbd4b35598bf1c3d9fcdbe,
tests/test_section5_truncation_check.py fcdb0558bb72f1f7eab83e3671a381fe,
slurm/generators/gen_task1_truncation.sh 6df84d864f46e42cd30eea36a16211ad,
slurm/generators/gen_task1_anchor.sh d6b3cb9ef35c50efbc426759f0fc5369, scripts/pretrain_edubert.py
cb61e9ae6b9d8814311cac75d202dd7e, scripts/finetune_edubert.py 6e2f70315b430e873c2e94f032309aed,
src/models/edubert.py 3c3f4ea6f150a642f3d4557499585b3b, report section5_trunc_check.md
504d1e4a33524221b84569fcb3feeeff.

Readings this concerns, quoted (section in brackets):

- (5) "A generic data-quantity explanation is therefore ruled out"
- (5) "regime FLIPPED holding skills+students fixed"
- (5) "the sign change is bracketed between pps 3.14 and 4.32, NOT near 1.5"
- (9) "the causal claim rests on the single ASSIST2017 truncation manipulation"

Report as written by analysis/section5_truncation_check.py, its title replaced by this heading:

#### Section 5 truncation check (positional table at load)

Logs w8_trunc_{full,skill_only,correct_only,scratch}_k{10,20,40,80,160,320,512}_s<seed>_<job>.log, 6 seeds per cell (42, 1, 2, 3, 4, 5).

| cell | logs | checkpoint | logs with pos_emb.weight skipped | other shared tensors skipped |
|---|---|---|---|---|
| full K=10 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |
| skill_only K=10 | 6 | edubert_ednet_pretrain_ednet_skill_only_encoder.pt | 6 | none |
| correct_only K=10 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 6 | none |
| full K=20 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |
| skill_only K=20 | 6 | edubert_ednet_pretrain_ednet_skill_only_encoder.pt | 6 | none |
| correct_only K=20 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 6 | none |
| full K=40 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |
| skill_only K=40 | 6 | edubert_ednet_pretrain_ednet_skill_only_encoder.pt | 6 | none |
| correct_only K=40 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 6 | none |
| full K=80 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |
| skill_only K=80 | 6 | edubert_ednet_pretrain_ednet_skill_only_encoder.pt | 6 | none |
| correct_only K=80 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 6 | none |
| full K=160 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |
| skill_only K=160 | 6 | edubert_ednet_pretrain_ednet_skill_only_encoder.pt | 6 | none |
| correct_only K=160 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 6 | none |
| full K=320 | 6 | edubert_ednet_pretrain_full_encoder.pt | 6 | none |
| skill_only K=320 | 6 | edubert_ednet_pretrain_ednet_skill_only_encoder.pt | 6 | none |
| correct_only K=320 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 6 | none |
| full K=512 | 6 | edubert_ednet_pretrain_full_encoder.pt | 0 | none |
| skill_only K=512 | 6 | edubert_ednet_pretrain_ednet_skill_only_encoder.pt | 0 | none |
| correct_only K=512 | 6 | edubert_ednet_pretrain_ednet_correct_only_encoder.pt | 0 | none |
| scratch K=10 | 6 | none (scratch) | n/a | n/a |
| scratch K=20 | 6 | none (scratch) | n/a | n/a |
| scratch K=40 | 6 | none (scratch) | n/a | n/a |
| scratch K=80 | 6 | none (scratch) | n/a | n/a |
| scratch K=160 | 6 | none (scratch) | n/a | n/a |
| scratch K=320 | 6 | none (scratch) | n/a | n/a |
| scratch K=512 | 6 | none (scratch) | n/a | n/a |

- pretrained K < 512 cells with pos_emb.weight skipped in 6 of 6 logs: 18 of 18
- pretrained K = 512 cells with pos_emb.weight skipped in 0 of 6 logs: 3 of 3
- pretrained cells with another shared tensor skipped: 0 of 21
- scratch cells with no tensor loaded: 7 of 7

Scope: the provenance line's statement that the pretrained cells load the three encoders holds below
K = 512 for every shared tensor except pos_emb.weight. The scratch curve is not affected (scratch
never loads a table). Comparisons among the pretrained cells of one K below 512 compare encoders
that all lack the pretrained table: no table difference separates them, but they measure the
encoders without it. Pretrained against scratch at one K below 512 compares an encoder without its
own positional table with a scratch model and is not tested here. The practice-per-skill table and
the LODO rows use no truncation cell, and the K = 512 comparisons set cells against each other in
which no pretrained log lists the table as skipped. Not tested here: whether the readings hold with
the table kept, which needs the pretrained cells below 512 rerun with --model_max_len 512; reruns
are Prof. Hazra's call.

_Read: in all 18 pretrained truncation cells below K = 512 the pretrained positional table was
skipped at load in 6 of 6 logs (so, from the code, it started from random and was trained), while no
log of the 3 pretrained K = 512 cells lists it as skipped (0 of 6 each); no other shared tensor was
skipped (0 of 21 cells), and the 7 scratch cells loaded nothing. So each reading that sets a
pretrained cell below K = 512 against one at K = 512 compares encoders with and without their
pretrained positional table as well as different K: the K = 320 to 512 gains of the three pretrained
cells against scratch and the conclusion that a generic data-quantity explanation is ruled out, the
regime flip between K = 10 and K = 512 and the quoted causal claim that rests on it, and the
skill_only minus correct_only sign change bracketed between K = 320 and 512. These readings are
confounded with the table and are not supported by these runs as stated; the AUC values stand as
measured._

### 15.12 Paper D: SAINT+ with the response-time stream shifted (ASSIST2017, Algebra2006)

Task: Prof. Hazra's plan (2026-11-25) lists for Paper D (temporal leakage in knowledge tracing)
"complete leakage-safe experiments"; Harry's 2026-12-21 instruction to keep going with the items
that wait on no decision of Prof. Hazra was read as his yes to this item (decisions_log). Design:
docs/paperD_saint_time_shift_design.md (commit 933a462, 2026-12-21), committed before any run of the
shifted model; the analysis script, its tests and the generator (commit 3b4cf3f) were tested on
synthetic logs only before the runs (the tests read the real RESULTS.md). Commit 8f41bb8, after the
runs and before the report, added to the script a pin of analysis/intervals.py and a printed
settings line; it changes no definition. Evidence class: pre-specified (outcomes 2 and 3
descriptive). Runs: 24 jobs (base3_<model>_<dataset>_seed<S>, seeds 42, 1, 2, 3, 4, 5, 30 epochs,
v100-sxm2, no W&B), all COMPLETED 0:0 in sacct, one completed log each. Models: A is the recorded
SAINT+ (src/models/saint_plus.py), whose encoder input adds the response-time bin of step t
unshifted while the causal mask admits the diagonal, so the prediction at step t sees the response
time of step t (tests/test_kt_baseline_leakage.py); B (src/models/saint_plus_shifted.py) gives the
encoder skill and position only and the decoder the previous step's correctness and time bin. B
changes two things, the one-step shift and the move from encoder to decoder, and this experiment
does not separate them. A, rerun under the current code, is the same-code control; the primary
outcome uses the new runs only. Per-seed values are the 4 dp log banners, so a difference of two
banners carries at most 0.0001 of rounding. Report: analysis/paperD_saint_shift.py (job 12770625,
2026-12-21).

Files (md5): docs/paperD_saint_time_shift_design.md 5d4ce512eae8afff03d564c3847383b7,
analysis/paperD_saint_shift.py 6d0dc4790bb4caa1997ecd9b441da575, tests/test_paperD_saint_shift.py
81175ecbf777db984bb0d2d3f10b7955, analysis/intervals.py 967f98569941d0c66223244dd6698543,
slurm/generators/gen_paperd_saint_shift.sh a15b337b0de8fee4288870fb774128dd,
scripts/train_baseline.py fe2d682310bb437f1c9d6a47246f12fa, src/models/saint_plus.py
cd2a660d10cc03762a78930c1127ceb1, src/models/saint_plus_shifted.py 15055afec2f1aef4bd99df7161171bcf,
tests/test_kt_baseline_leakage.py dc8905f487dba9d99e778176b5eabc2b, report paperD_saint_shift.md
b8f798bdcc85fd7ef09da0985d2c28cd.

Reading this concerns, quoted (section in brackets):

- (1) "The size of the effect on the SAINT+ cells has not been measured."

Report by analysis/paperD_saint_shift.py, title replaced by this heading, headings lowered:

#### Paper D: SAINT+ with the response-time stream shifted

Logs base3_{saint,saint_shifted}_{assist2017,algebra2006}_seed<S>_<job>.log, one completed log each (30 epochs, seeds 42, 1, 2, 3, 4, 5). Per-seed values are the 4 dp log banners. Incomplete logs ignored: none.

Settings: metric test AUC; 20000 bootstrap resamples, seed 0; reproduction tolerance 0.005. Inputs: RESULTS.md fe4b5475437de7d11b1318b3bd6ebab1, analysis/intervals.py 967f98569941d0c66223244dd6698543.

#### ASSIST2017 (assist2017)

| seed | SAINT+ rerun (A) | SAINT+ shifted (B) | B - A | SAINT+ recorded (1.1) | A - recorded |
|---|---|---|---|---|---|
| 42 | 0.6286 | 0.6374 | +0.0088 | 0.6286 | +0.0000 |
| 1 | 0.6282 | 0.6372 | +0.0090 | 0.6290 | -0.0008 |
| 2 | 0.6284 | 0.6371 | +0.0087 | 0.6275 | +0.0009 |
| 3 | 0.6340 | 0.6363 | +0.0023 | 0.6322 | +0.0018 |
| 4 | 0.6274 | 0.6352 | +0.0078 | 0.6274 | +0.0000 |
| 5 | 0.6295 | 0.6360 | +0.0065 | 0.6293 | +0.0002 |

- Outcome 1: mean B - A +0.0072, 95% bootstrap interval [+0.0051, +0.0087] (20000 resamples over 6 seeds), wholly above zero; B below A in 0 of 6 seeds.
- Outcome 2: SAINT+ shifted mean 0.6365; section 1 row: DKT 0.6974, AKT 0.6519, SAINT+ 0.6290; the shifted mean ranks 3 of 4.
- Outcome 3: SAINT+ rerun mean 0.6294 against recorded 0.6290, mean difference +0.0004, largest absolute difference 0.0018; reproduces within 0.005.

#### Algebra2006 (algebra2006)

| seed | SAINT+ rerun (A) | SAINT+ shifted (B) | B - A | SAINT+ recorded (1.1) | A - recorded |
|---|---|---|---|---|---|
| 42 | 0.8762 | 0.6743 | -0.2019 | 0.8762 | +0.0000 |
| 1 | 0.8747 | 0.6875 | -0.1872 | 0.8741 | +0.0006 |
| 2 | 0.8745 | 0.6728 | -0.2017 | 0.8760 | -0.0015 |
| 3 | 0.8754 | 0.6777 | -0.1977 | 0.8748 | +0.0006 |
| 4 | 0.8742 | 0.6778 | -0.1964 | 0.8741 | +0.0001 |
| 5 | 0.8742 | 0.6669 | -0.2073 | 0.8734 | +0.0008 |

- Outcome 1: mean B - A -0.1987, 95% bootstrap interval [-0.2032, -0.1936] (20000 resamples over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.
- Outcome 2: SAINT+ shifted mean 0.6762; section 1 row: DKT 0.8028, AKT 0.7741, SAINT+ 0.8748; the shifted mean ranks 4 of 4.
- Outcome 3: SAINT+ rerun mean 0.8749 against recorded 0.8748, mean difference +0.0001, largest absolute difference 0.0015; reproduces within 0.005.

Reading rule (design, outcome 1): an interval wholly below zero reads that the recorded SAINT+
result on that dataset depends on the time stream as recorded (shift and placement together); an
interval spanning zero is inconclusive; an interval wholly above zero is reported as found. Outcome
2 is descriptive: the section 1 means come from other runs. Algebra2006 was chosen as the row where
the recorded SAINT+ leads DKT by the most and ASSIST2017 as the cheapest (design), so the two are
not a random sample of the rows. Scope: two of the seven section 1 datasets; the other five need an
amendment and Harry's yes. AUC only. Claims and framing for Paper D are Prof. Hazra's.

_Read: on Algebra2006 the shifted model is below the rerun of the recorded model (A) on 6 of 6
seeds, mean B - A -0.1987 [-0.2032, -0.1936], wholly below zero, so by the design's rule the
recorded SAINT+ result there depends on the time stream as recorded (shift and placement together,
not separated). Descriptively (other runs), the shifted mean 0.6762 would rank 4 of 4 with the three
section 1 baselines (DKT 0.8028, AKT 0.7741, SAINT+ 0.8748). On ASSIST2017 the shifted model is
above A (B below A in 0 of 6 seeds), mean +0.0072 [+0.0051, +0.0087], wholly above zero, reported as
found. Descriptively (other runs), the shifted mean 0.6365 would rank 3 of 4 with the three section
1 baselines, above SAINT+ 0.6290 and below DKT 0.6974 and AKT 0.6519. The rerun A reproduces the
section 1.1 per-seed values of both datasets within 0.005 per seed (exactly on three seed values;
largest absolute differences 0.0018 and 0.0015). This gives, on these two datasets, the combined
effect of the shift and the move to the decoder; the part due to the step-t time alone, which the
section 1 caveat names, is not separated, and the other five datasets are not measured._

### 15.13 Paper E: dropout reproducibility under deterministic GPU settings (8.1, 8.2)

Task: Prof. Hazra's plan (2026-11-25) lists for Paper E (pretraining transfer across educational
prediction tasks) "verify dropout reproducibility and leakage-safe evaluation"; Harry's 2026-12-21
instruction to keep going with the items that wait on no decision of Prof. Hazra was read as his yes
to this item (decisions_log). Design: docs/paperE_dropout_reproducibility_design.md (commit 6d6a852,
2026-12-21), committed before the deterministic wrapper and the analysis script existed; the
wrapper, the script, their tests and the generator were committed together (commit 70b7836); the
wrapper and the script were tested on synthetic fixtures only before the runs
(tests/test_downstream_edubert_det.py, tests/test_paperE_dropout_det.py; the report tests read the
real RESULTS.md), and the generator has no test. Evidence class: pre-specified (outcomes 3 and 4
descriptive). Runs: 84 runs (85 jobs; one stage B run was submitted twice, below) through
scripts/downstream_edubert_det.py, which sets CUBLAS_WORKSPACE_CONFIG=:4096:8,
torch.use_deterministic_algorithms(True) without warn_only, cudnn deterministic and benchmark off,
then runs scripts/downstream_edubert.py unchanged; the recorded command lines with the run_type
prefixed det_, no W&B, one run per job, v100-sxm2 (the sbatch GRES): stage A 4 (two cells, each
twice), stage B1 48 (the 8.1 grid, ASSIST2017, 30 epochs), stage B2 32 (the 8.2 cells, EdNet, 15
epochs). sacct: the 4 stage A jobs COMPLETED 0:0 (12770658 to 12770661); of the 81 stage B jobs, 80
COMPLETED and 1 FAILED (the job below); 84 completed logs, one per run, each with one test AUC
banner and the wrapper's line. Per-seed values are the 4 dp log banners. Reports:
analysis/paperE_dropout_det.py, stage A (job 12775185, 2026-12-21, stageA.md) and all stages (job
12812077, 2026-12-22).

Files (md5): docs/paperE_dropout_reproducibility_design.md 914a386aac4d50f0b02f00a51443e349,
analysis/paperE_dropout_det.py ab37637a65812a0a25e8ac907dfa756c, tests/test_paperE_dropout_det.py
d1ebda4dc577c7cb1866cb62b5bd8ab5, scripts/downstream_edubert_det.py
a3590ea0f75a23b797d81b51b6ba4f37, tests/test_downstream_edubert_det.py
5dea827d4e26cb9220d5ee43c66c98d1, scripts/downstream_edubert.py c0c5e229037a045ae1e056510f204923,
analysis/intervals.py 967f98569941d0c66223244dd6698543, slurm/generators/gen_paperE_dropout_det.sh
f20321c8b63b7b511fa5ce5275f1c2c4, benchmark_final/paperE_dropout_det/stageA.md
fdd8c70861320b145350607ef4976f37, report paperE_dropout_det.md fcf4104704c76621d0587da795f9d5fb.

Reading this concerns, quoted (section in brackets):

- (8) "EdNet dropout at n3000: corrected full 8-seed grid"
- (8) "Per-seed AUC read from the W&B run summaries at 5 dp, not from the 4 dp log banners"
- (8) "scratch k5 s4 (0.4995 / 0.5285) and s5 (0.5000 / 0.5275)"
- (8) "s6 (0.5364 / 0.7159)"
- (8) "mean +0.0902 [+0.0153, +0.1601], 4/6 seeds positive, seeds 4 and 5 dropped"
- (8) "all nodes gpu:v100-sxm2"

Report by analysis/paperE_dropout_det.py, title replaced by this heading, headings lowered:

#### Paper E: dropout reproducibility under deterministic GPU settings

Logs det_*_<job>.log in dropdet_logs: 84 runs, one completed log each, every log with the line `deterministic=True cublas=:4096:8`. Per-seed values are the 4 dp log banners.

Settings: stage all; metric test AUC; 20000 bootstrap resamples, seed 0; collapse at or below 0.5200; recorded same-seed spread 0.0435. Inputs: RESULTS.md 9d2e932fc1412e2c49095679b507542f, analysis/intervals.py 967f98569941d0c66223244dd6698543.

#### Outcome 1: determinism (stage A)

| cell | repeat 1 test AUC | repeat 2 test AUC | epoch val_AUC lines identical | result |
|---|---|---|---|---|
| 8.1 indomain K=50 seed 42 | 0.7638 | 0.7638 | 30 of 30 | identical |
| 8.2 fromassist k5 seed 6 | 0.5364 | 0.5364 | 15 of 15 | identical |

- Outcome 1: pass, both cells identical.

#### Per-seed test AUC

8.1 grid (ASSIST2017, 30 epochs):

| K | condition | s42 | s1 | s2 | mean |
|---|---|---|---|---|---|
| 5 | scratch | 0.6784 | 0.7164 | 0.7407 | 0.7118 |
| 5 | indomain | 0.6520 | 0.6841 | 0.6866 | 0.6742 |
| 5 | ednet | 0.7064 | 0.6373 | 0.6975 | 0.6804 |
| 5 | junyi | 0.6939 | 0.6874 | 0.7159 | 0.6991 |
| 10 | scratch | 0.7256 | 0.7241 | 0.7133 | 0.7210 |
| 10 | indomain | 0.6834 | 0.6644 | 0.6783 | 0.6754 |
| 10 | ednet | 0.7002 | 0.7174 | 0.7257 | 0.7144 |
| 10 | junyi | 0.7080 | 0.7034 | 0.6970 | 0.7028 |
| 20 | scratch | 0.6972 | 0.7136 | 0.6962 | 0.7023 |
| 20 | indomain | 0.6782 | 0.6388 | 0.6731 | 0.6634 |
| 20 | ednet | 0.6987 | 0.6369 | 0.7088 | 0.6815 |
| 20 | junyi | 0.6928 | 0.6803 | 0.6510 | 0.6747 |
| 50 | scratch | 0.7631 | 0.7603 | 0.7728 | 0.7654 |
| 50 | indomain | 0.7638 | 0.7130 | 0.7077 | 0.7282 |
| 50 | ednet | 0.7043 | 0.7780 | 0.7700 | 0.7508 |
| 50 | junyi | 0.7689 | 0.7675 | 0.7733 | 0.7699 |

8.2 cells (EdNet, 15 epochs):

| condition | K | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s42 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| scratch | 5 | 0.6623 | 0.5238 | 0.6342 | 0.5285 | 0.5275 | 0.5185 | 0.5196 | 0.7029 | 0.5772 |
| indomain | 5 | 0.6949 | 0.6970 | 0.6118 | 0.5172 | 0.7156 | 0.7110 | 0.7047 | 0.6834 | 0.6670 |
| scratch | 10 | 0.5124 | 0.7183 | 0.5180 | 0.5977 | 0.5264 | 0.6752 | 0.6348 | 0.5378 | 0.5901 |
| fromjunyi | 10 | 0.6459 | 0.7214 | 0.6846 | 0.7311 | 0.5719 | 0.7302 | 0.7106 | 0.6867 | 0.6853 |

#### Outcome 2: paired differences, condition minus scratch, by seed

| grid | contrast | K | mean | 95% interval | interval | k of n positive | recorded | reading |
|---|---|---|---|---|---|---|---|---|
| 8.1 | indomain - scratch | 5 | -0.0376 | [-0.0541, -0.0264] | wholly below zero | 0 of 3 | -0.0376 [-0.0541, -0.0264] | holds |
| 8.1 | indomain - scratch | 10 | -0.0456 | [-0.0597, -0.0350] | wholly below zero | 0 of 3 | -0.0456 [-0.0597, -0.0350] | holds |
| 8.1 | indomain - scratch | 20 | -0.0390 | [-0.0748, -0.0190] | wholly below zero | 0 of 3 | -0.0390 [-0.0748, -0.0190] | holds |
| 8.1 | indomain - scratch | 50 | -0.0372 | [-0.0651, +0.0007] | spans zero (inconclusive) | 1 of 3 | -0.0373 [-0.0651, +0.0007] | holds |
| 8.1 | ednet - scratch | 5 | -0.0314 | [-0.0791, +0.0280] | spans zero (inconclusive) | 1 of 3 | none | reported as found |
| 8.1 | ednet - scratch | 10 | -0.0066 | [-0.0254, +0.0124] | spans zero (inconclusive) | 1 of 3 | none | reported as found |
| 8.1 | ednet - scratch | 20 | -0.0209 | [-0.0767, +0.0126] | spans zero (inconclusive) | 2 of 3 | none | reported as found |
| 8.1 | ednet - scratch | 50 | -0.0146 | [-0.0588, +0.0177] | spans zero (inconclusive) | 1 of 3 | none | reported as found |
| 8.1 | junyi - scratch | 5 | -0.0128 | [-0.0290, +0.0155] | spans zero (inconclusive) | 1 of 3 | none | reported as found |
| 8.1 | junyi - scratch | 10 | -0.0182 | [-0.0207, -0.0163] | wholly below zero | 0 of 3 | none | reported as found |
| 8.1 | junyi - scratch | 20 | -0.0276 | [-0.0452, -0.0044] | wholly below zero | 0 of 3 | none | reported as found |
| 8.1 | junyi - scratch | 50 | +0.0045 | [+0.0005, +0.0072] | wholly above zero | 3 of 3 | none | reported as found |
| 8.2 | indomain - scratch | 5 | +0.0898 | [+0.0215, +0.1590] | wholly above zero | 5 of 8 | +0.0902 [+0.0153, +0.1601] | holds |
| 8.2 | fromjunyi - scratch | 10 | +0.0952 | [+0.0566, +0.1317] | wholly above zero | 8 of 8 | +0.0952 [+0.0569, +0.1315] | holds |

Intervals: 20000 resamples over seeds, seed 0, equal-tail 95%.

#### Outcome 3: cell means against the recorded tables (descriptive)

| grid | condition | K | deterministic mean | recorded mean | difference | within 0.0435 |
|---|---|---|---|---|---|---|
| 8.1 | scratch | 5 | 0.7118 | 0.7118 | +0.0000 | yes |
| 8.1 | indomain | 5 | 0.6742 | 0.6742 | +0.0000 | yes |
| 8.1 | ednet | 5 | 0.6804 | 0.6804 | +0.0000 | yes |
| 8.1 | junyi | 5 | 0.6991 | 0.6991 | +-0.0000 | yes |
| 8.1 | scratch | 10 | 0.7210 | 0.7210 | +0.0000 | yes |
| 8.1 | indomain | 10 | 0.6754 | 0.6754 | +-0.0000 | yes |
| 8.1 | ednet | 10 | 0.7144 | 0.7144 | +0.0000 | yes |
| 8.1 | junyi | 10 | 0.7028 | 0.7028 | +0.0000 | yes |
| 8.1 | scratch | 20 | 0.7023 | 0.7024 | -0.0001 | yes |
| 8.1 | indomain | 20 | 0.6634 | 0.6634 | +-0.0000 | yes |
| 8.1 | ednet | 20 | 0.6815 | 0.6815 | +-0.0000 | yes |
| 8.1 | junyi | 20 | 0.6747 | 0.6747 | +0.0000 | yes |
| 8.1 | scratch | 50 | 0.7654 | 0.7654 | +0.0000 | yes |
| 8.1 | indomain | 50 | 0.7282 | 0.7281 | +0.0001 | yes |
| 8.1 | ednet | 50 | 0.7508 | 0.7508 | +-0.0000 | yes |
| 8.1 | junyi | 50 | 0.7699 | 0.7699 | +0.0000 | yes |
| 8.2 | scratch | 5 | 0.5772 | 0.5701 | +0.0071 | yes |
| 8.2 | indomain | 5 | 0.6670 | 0.6669 | +0.0001 | yes |
| 8.2 | scratch | 10 | 0.5901 | 0.5901 | +-0.0000 | yes |
| 8.2 | fromjunyi | 10 | 0.6853 | 0.6853 | +0.0000 | yes |

- Outcome 3: 20 of 20 cell means within 0.0435 of the recorded mean.

#### Outcome 4: collapse count (test AUC at or below 0.5200)

| stage | cell | collapsed |
|---|---|---|
| A | indomain_dropout_k50 | 0 of 2 |
| A | drop_ednet_fromassist_k5_n3000 | 0 of 2 |
| B1 | scratch_dropout_k5 | 0 of 3 |
| B1 | indomain_dropout_k5 | 0 of 3 |
| B1 | ednet_dropout_k5 | 0 of 3 |
| B1 | junyi_dropout_k5 | 0 of 3 |
| B1 | scratch_dropout_k10 | 0 of 3 |
| B1 | indomain_dropout_k10 | 0 of 3 |
| B1 | ednet_dropout_k10 | 0 of 3 |
| B1 | junyi_dropout_k10 | 0 of 3 |
| B1 | scratch_dropout_k20 | 0 of 3 |
| B1 | indomain_dropout_k20 | 0 of 3 |
| B1 | ednet_dropout_k20 | 0 of 3 |
| B1 | junyi_dropout_k20 | 0 of 3 |
| B1 | scratch_dropout_k50 | 0 of 3 |
| B1 | indomain_dropout_k50 | 0 of 3 |
| B1 | ednet_dropout_k50 | 0 of 3 |
| B1 | junyi_dropout_k50 | 0 of 3 |
| B2 | drop_ednet_scratch_k5_n3000 | 2 of 8 |
| B2 | drop_ednet_indomain_k5_n3000 | 1 of 8 |
| B2 | drop_ednet_scratch_k10_n3000 | 2 of 8 |
| B2 | drop_ednet_fromjunyi_k10_n3000 | 0 of 8 |

- Stage A: 0 of 4 runs collapsed.
- Stage B1: 0 of 48 runs collapsed.
- Stage B2: 5 of 32 runs collapsed.

Cohort (design, known from the code before the runs): scripts/downstream_edubert.py lines 492 to 497
ignore --n_students for the dropout task and print that a run name containing nNNNN does not
describe the cohort. The 8.2 runs and their det_ reruns pass --n_students 3000, so the 8.2 heading
"EdNet dropout at n3000" does not describe the training cohort, which is the full eligible training
split. Section 8.2 itself is unchanged.

Operations (no definition changed): job 12775409 (det_drop_ednet_fromjunyi_k10_n3000_seed4) on node
d1020 ended FAILED 0:9 after 3:37, its batch step CANCELLED at MaxRSS 2846416K of a 48G request with
no traceback in the log; who cancelled it is unverified. Its log was moved to failed_logs/
(tools/move_failed_logs.sh) and the run was submitted again (job 12779048 on node d1007, COMPLETED
0:0 after 1:09:10). Then the 70 stage B sbatch files still in the drip queue (69 plus the rerun)
were edited to exclude node d1020 as well as c0615; the 11 stage B jobs already submitted (3 of them
still pending) kept c0615 only, and slurm/generators/gen_paperE_dropout_det.sh was not changed. The
report reads one completed log per run.

Reading rules (design, outcome 2): a recorded interval holds if the deterministic interval excludes
zero on the same side, is not reproduced if the new interval spans zero, and is reversed if it
excludes zero on the other side; the 8.1 indomain K = 50 interval, which spans zero as recorded,
holds if the new one also spans zero. The ednet and junyi rows of 8.1 have no recorded interval and
no reading rule, so no direction is read from them here. Outcomes 3 and 4 are descriptive, and stage
B is read only because outcome 1 passed. Seeds: the 8.1 intervals rest on three seeds, so the
percentile bootstrap has at most 10 distinct resample means, as in the recorded intervals. The
recorded 8.2 indomain k5 interval dropped seeds 4 and 5, whose scratch k5 copies disagree (section
8.2, 4 of 6 positive); the deterministic runs have one value per seed, so the design's contrast uses
all 8 seeds. Rounding and display: the 8.1 recorded means were formed from 5 dp W&B values (section
8.1 source note) and the deterministic means from 4 dp banners, so the 8.1 outcome 3 differences of
0.0001 are within that rounding. Six outcome 3 rows print the difference as "+-0.0000": a negative
difference smaller than 0.00005 rounds to -0.0000, and signed() (analysis/paperE_dropout_det.py line
59) prefixes "+" because -0.0000 does not compare below zero; read it as zero at 4 dp. The within
test uses the unrounded difference. Outcome 4 counts test AUC only: the stage A audit of the two
fromassist k5 seed 6 logs (cluster logs, not a pinned file) found that neither run learned on
validation, yet both end above 0.5200, so a run that fails to learn is not always counted. Post hoc
(not a design outcome; descriptive): stage A fromassist k5 seed 6 gives 0.5364 twice, the first of
its two recorded copies (section 8.2 correction note, 0.5364 / 0.7159). Compared seed by seed with
the section 8.2 table, 30 of the 32 stage B2 values are equal; scratch k5 seeds 4 and 5 give 0.5285
and 0.5275, the second copies in the section 8.2 correction note (0.4995 / 0.5285, 0.5000 / 0.5275),
and these two make the whole +0.0071 of that cell in outcome 3; the eight indomain k5 values equal
the table, so its +0.0001 is the rounding of the recorded mean. RESULTS.md holds no 8.1 per-seed
test AUC values, so 8.1 is not compared seed by seed. This experiment does not show why earlier
copies of the same runs disagreed (job 7853281 against the w6 jobs in 8.1, the 8.2 duplicates).
Scope and limits (design): determinism makes a rerun repeatable; it does not make one seed's value
representative, so seed variance and collapse still decide the intervals. Deterministic kernels can
differ numerically from the default ones, so outcome 3 is descriptive. GPU type: the 8.1 recorded
runs ran on v100-sxm2 (section 8.1 reproduction note); the recorded 8.2 runs requested any GPU
(slurm/w7_de_*.sbatch, --gres=gpu:1) and section 8.2 names other node types among them, while every
deterministic run requested v100-sxm2 (GRES); the GPU type of the recorded runs of the four rerun
8.2 cells is unverified. Junyi dropout and the next-skill grids are not rerun, and leakage-safe
evaluation for dropout (the K-censoring of 8.1) is taken as recorded. Claims and framing for Paper E
are Prof. Hazra's.

_Read: under the deterministic settings both stage A cells repeat exactly (0.7638 and 0.5364 twice;
30 of 30 and 15 of 15 epoch val_AUC lines identical), so outcome 1 passes. By the design's rule all
six recorded readings hold. On ASSIST2017 (8.1), indomain minus scratch is wholly below zero at K =
5, 10 and 20 (-0.0376 [-0.0541, -0.0264], -0.0456 [-0.0597, -0.0350], -0.0390 [-0.0748, -0.0190], 0
of 3 seeds positive each) and spans zero at K = 50 as recorded (-0.0372 [-0.0651, +0.0007], 1 of 3).
On EdNet (8.2), indomain k5 minus scratch is +0.0898 [+0.0215, +0.1590] with 5 of 8 seeds positive
and fromjunyi k10 minus scratch +0.0952 [+0.0566, +0.1317] with 8 of 8, both wholly above zero. The
ednet and junyi rows of 8.1 are reported as found, on three seeds each, with no reading.
Descriptively, 20 of 20 cell means are within 0.0435 of the recorded means, and by test AUC 5 of the
32 stage B2 runs end at or below 0.5200 against none of the 4 stage A and 48 stage B1 runs. This
answers whether the six recorded section 8 dropout intervals re-derived here hold under
deterministic GPU kernels (they do, by the design's rule); the other section 8 dropout readings were
not rerun, and it does not explain why earlier copies of the same runs disagreed._

### 15.14 Paper D: SAINT+ time shift, stage 2 (EdNet, Junyi, Algebra2005, Bridge2006, ASSIST2009)

Task: Prof. Hazra's plan (2026-11-25) lists for Paper D (temporal leakage in knowledge tracing)
"complete leakage-safe experiments"; 15.12 ran two of the seven section 1 datasets and named the
other five as needing an amendment and Harry's yes, which he gave on 2026-12-21 (decisions_log).
Design: docs/paperD_saint_time_shift_design.md (commit 933a462) and
docs/paperD_saint_time_shift_amendment1_stage2.md (commit 1cdb1a5, 2026-12-21), drafted before any
stage 1 result was seen and committed after 15.12 was recorded and before any stage 2 run; its
outcomes are the design's, unchanged, and the edits made after the stage 1 result was known are the
logs folder and queue, the node exclusion, the stage 1 check in the report script and the closing
table (amendment, lines 6 to 8). The report script, its tests and the generator (commit d41d2d3, a
child of 1cdb1a5) were written with the amendment and tested on synthetic logs only before the runs
(the tests read the real RESULTS.md). Evidence class: pre-specified for stage 2 (outcomes 2 and 3
descriptive), with the stage 1 result known when the amendment was committed. Runs: 60 jobs
(base3_<model>_<dataset>_seed<S>, seeds 42, 1, 2, 3, 4, 5, 30 epochs, v100-sxm2, base2 budgets:
EdNet 20000 and Junyi 40000 students, the other three 100000; no W&B; nodes c0615 and d1020
excluded), all 60 COMPLETED in sacct, a test AUC in every log, and one completed log per model,
dataset and seed (the report script's completeness check). The script computes the outcomes with the
stage 1 function dataset_block and, before writing, checks the two stage 1 blocks recomputed from
the stage 1 logs against the stage 1 report (md5 pinned in the script and printed in the report's
settings). Report: benchmark_final/paperD_saint_shift/paperD_saint_shift_stage2.md, written by
analysis/paperD_saint_shift_stage2.py (job 12841880, 2026-12-22) and rebuilt byte for byte on the
Mac from the job's printed output (md5 equal to the md5 the job printed).

Files (md5): docs/paperD_saint_time_shift_design.md 5d4ce512eae8afff03d564c3847383b7,
docs/paperD_saint_time_shift_amendment1_stage2.md 78cf37b3933dba7409bcc8c20cbed46d,
analysis/paperD_saint_shift_stage2.py eaa8dc14e02641b6bec7121a1fc10802,
tests/test_paperD_saint_shift_stage2.py 7e5c42846a9b43b822b5f66af5148b6d,
analysis/paperD_saint_shift.py 6d0dc4790bb4caa1997ecd9b441da575, analysis/intervals.py
967f98569941d0c66223244dd6698543, slurm/generators/gen_paperd_saint_shift_stage2.sh
080e0feae8ea059b6f01d39ea876a56c, scripts/train_baseline.py fe2d682310bb437f1c9d6a47246f12fa,
src/models/saint_plus.py cd2a660d10cc03762a78930c1127ceb1, src/models/saint_plus_shifted.py
15055afec2f1aef4bd99df7161171bcf, report paperD_saint_shift_stage2.md
f246ee1245dbd8c601bac422a494eead.

Reading this concerns, quoted (section in brackets):

- (1) "SAINT+ is highest on 5 of 7, DKT on 2, EduBERT-pretrained on 0."
- (1) "The response-time bin is added to the encoder input unshifted (line 74) and the causal mask admits the diagonal, so the timing of the response being predicted is in scope for its own prediction."

Report by analysis/paperD_saint_shift_stage2.py, headings lowered, the title to ####:

#### Paper D: SAINT+ with the response-time stream shifted, stage 2 (five datasets)

Logs base3_{saint,saint_shifted}_<dataset>_seed<S>_<job>.log for ednet, junyi, algebra2005, bridge2006 and assist2009, one completed log each (30 epochs, seeds 42, 1, 2, 3, 4, 5). Per-seed values are the 4 dp log banners. Incomplete logs ignored: none.

Settings: metric test AUC; 20000 bootstrap resamples, seed 0; reproduction tolerance 0.005. Inputs: RESULTS.md a29df431fed5bc80cda9cea0c10e9df3, analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/paperD_saint_shift.py 6d0dc4790bb4caa1997ecd9b441da575, stage 1 report paperD_saint_shift.md b8f798bdcc85fd7ef09da0985d2c28cd.

Stage 1 check: the ASSIST2017 and Algebra2006 blocks recomputed from saintshift_logs equal the stage 1 report.

#### EdNet (ednet)

| seed | SAINT+ rerun (A) | SAINT+ shifted (B) | B - A | SAINT+ recorded (1.1) | A - recorded |
|---|---|---|---|---|---|
| 42 | 0.6857 | 0.6715 | -0.0142 | 0.6863 | -0.0006 |
| 1 | 0.6861 | 0.6708 | -0.0153 | 0.6867 | -0.0006 |
| 2 | 0.6848 | 0.6709 | -0.0139 | 0.6850 | -0.0002 |
| 3 | 0.6855 | 0.6710 | -0.0145 | 0.6857 | -0.0002 |
| 4 | 0.6862 | 0.6717 | -0.0145 | 0.6863 | -0.0001 |
| 5 | 0.6856 | 0.6721 | -0.0135 | 0.6859 | -0.0003 |

- Outcome 1: mean B - A -0.0143, 95% bootstrap interval [-0.0148, -0.0139] (20000 resamples over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.
- Outcome 2: SAINT+ shifted mean 0.6713; section 1 row: DKT 0.6799, AKT 0.6721, SAINT+ 0.6860; the shifted mean ranks 4 of 4.
- Outcome 3: SAINT+ rerun mean 0.6857 against recorded 0.6860, mean difference -0.0003, largest absolute difference 0.0006; reproduces within 0.005.

#### Junyi (junyi)

| seed | SAINT+ rerun (A) | SAINT+ shifted (B) | B - A | SAINT+ recorded (1.1) | A - recorded |
|---|---|---|---|---|---|
| 42 | 0.7985 | 0.7540 | -0.0445 | 0.7985 | +0.0000 |
| 1 | 0.7985 | 0.7537 | -0.0448 | 0.7983 | +0.0002 |
| 2 | 0.7991 | 0.7538 | -0.0453 | 0.7994 | -0.0003 |
| 3 | 0.7982 | 0.7538 | -0.0444 | 0.7983 | -0.0001 |
| 4 | 0.7985 | 0.7537 | -0.0448 | 0.7983 | +0.0002 |
| 5 | 0.7982 | 0.7537 | -0.0445 | 0.7979 | +0.0003 |

- Outcome 1: mean B - A -0.0447, 95% bootstrap interval [-0.0450, -0.0445] (20000 resamples over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.
- Outcome 2: SAINT+ shifted mean 0.7538; section 1 row: DKT 0.7586, AKT 0.7534, SAINT+ 0.7985; the shifted mean ranks 3 of 4.
- Outcome 3: SAINT+ rerun mean 0.7985 against recorded 0.7985, mean difference +0.0001, largest absolute difference 0.0003; reproduces within 0.005.

#### Algebra2005 (algebra2005)

| seed | SAINT+ rerun (A) | SAINT+ shifted (B) | B - A | SAINT+ recorded (1.1) | A - recorded |
|---|---|---|---|---|---|
| 42 | 0.8413 | 0.6434 | -0.1979 | 0.8420 | -0.0007 |
| 1 | 0.8382 | 0.6394 | -0.1988 | 0.8369 | +0.0013 |
| 2 | 0.8433 | 0.6357 | -0.2076 | 0.8391 | +0.0042 |
| 3 | 0.8270 | 0.6451 | -0.1819 | 0.8270 | +0.0000 |
| 4 | 0.7782 | 0.6366 | -0.1416 | 0.7800 | -0.0018 |
| 5 | 0.8398 | 0.6412 | -0.1986 | 0.8340 | +0.0058 |

- Outcome 1: mean B - A -0.1877, 95% bootstrap interval [-0.2016, -0.1674] (20000 resamples over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.
- Outcome 2: SAINT+ shifted mean 0.6402; section 1 row: DKT 0.7985, AKT 0.7756, SAINT+ 0.8265; the shifted mean ranks 4 of 4.
- Outcome 3: SAINT+ rerun mean 0.8280 against recorded 0.8265, mean difference +0.0015, largest absolute difference 0.0058; does NOT reproduce within 0.005 (current code or hardware).

#### Bridge2006 (bridge2006)

| seed | SAINT+ rerun (A) | SAINT+ shifted (B) | B - A | SAINT+ recorded (1.1) | A - recorded |
|---|---|---|---|---|---|
| 42 | 0.8529 | 0.6847 | -0.1682 | 0.8521 | +0.0008 |
| 1 | 0.8546 | 0.6865 | -0.1681 | 0.8552 | -0.0006 |
| 2 | 0.8525 | 0.6826 | -0.1699 | 0.8531 | -0.0006 |
| 3 | 0.8552 | 0.6812 | -0.1740 | 0.8544 | +0.0008 |
| 4 | 0.8548 | 0.6855 | -0.1693 | 0.8547 | +0.0001 |
| 5 | 0.8524 | 0.6848 | -0.1676 | 0.8510 | +0.0014 |

- Outcome 1: mean B - A -0.1695, 95% bootstrap interval [-0.1715, -0.1682] (20000 resamples over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.
- Outcome 2: SAINT+ shifted mean 0.6842; section 1 row: DKT 0.7946, AKT 0.7731, SAINT+ 0.8534; the shifted mean ranks 4 of 4.
- Outcome 3: SAINT+ rerun mean 0.8537 against recorded 0.8534, mean difference +0.0003, largest absolute difference 0.0014; reproduces within 0.005.

#### ASSIST2009 (assist2009)

| seed | SAINT+ rerun (A) | SAINT+ shifted (B) | B - A | SAINT+ recorded (1.1) | A - recorded |
|---|---|---|---|---|---|
| 42 | 0.8358 | 0.8331 | -0.0027 | 0.8363 | -0.0005 |
| 1 | 0.8404 | 0.8336 | -0.0068 | 0.8423 | -0.0019 |
| 2 | 0.8391 | 0.8346 | -0.0045 | 0.8413 | -0.0022 |
| 3 | 0.8376 | 0.8348 | -0.0028 | 0.8416 | -0.0040 |
| 4 | 0.8422 | 0.8337 | -0.0085 | 0.8409 | +0.0013 |
| 5 | 0.8388 | 0.8323 | -0.0065 | 0.8411 | -0.0023 |

- Outcome 1: mean B - A -0.0053, 95% bootstrap interval [-0.0070, -0.0037] (20000 resamples over 6 seeds), wholly below zero; B below A in 6 of 6 seeds.
- Outcome 2: SAINT+ shifted mean 0.8337; section 1 row: DKT 0.8762, AKT 0.8625, SAINT+ 0.8406; the shifted mean ranks 4 of 4.
- Outcome 3: SAINT+ rerun mean 0.8390 against recorded 0.8406, mean difference -0.0016, largest absolute difference 0.0040; reproduces within 0.005.

#### Outcome 1 reading, all seven datasets

| dataset | stage | mean B - A | 95% bootstrap interval | reading |
|---|---|---|---|---|
| ASSIST2017 | 1 | +0.0072 | [+0.0051, +0.0087] | wholly above zero |
| EdNet | 2 | -0.0143 | [-0.0148, -0.0139] | wholly below zero |
| Junyi | 2 | -0.0447 | [-0.0450, -0.0445] | wholly below zero |
| Algebra2005 | 2 | -0.1877 | [-0.2016, -0.1674] | wholly below zero |
| Bridge2006 | 2 | -0.1695 | [-0.1715, -0.1682] | wholly below zero |
| ASSIST2009 | 2 | -0.0053 | [-0.0070, -0.0037] | wholly below zero |
| Algebra2006 | 1 | -0.1987 | [-0.2032, -0.1936] | wholly below zero |

Datasets by reading (of 7): wholly below zero 6, spans zero 0, wholly above zero 1. No pooled mean over datasets.

Reading rule (design, outcome 1): an interval wholly below zero reads that the recorded SAINT+
result on that dataset depends on the time stream as recorded (shift and placement together); an
interval spanning zero is inconclusive; an interval wholly above zero is reported as found. Outcome
2 is descriptive: the section 1 means come from other runs. The report's closing table repeats the
two stage 1 rows of 15.12, so all seven section 1 datasets are now measured. The amendment named
Algebra2005 seed 4 (section 1.1: 0.7800) as a possible cause of a non-reproduction and a wide
interval there. Limits (design): the one-step shift and the move from encoder to decoder are not
separated, so the part due to the step-t time alone, which the section 1 caveat names, is not
measured; per-seed values are 4 dp banners; AUC only. Claims and framing for Paper D are Prof.
Hazra's.

_Read: on each of the five stage 2 datasets the shifted model is below the rerun of the recorded
model (A) on 6 of 6 seeds and the interval is wholly below zero: EdNet -0.0143 [-0.0148, -0.0139],
Junyi -0.0447 [-0.0450, -0.0445], Algebra2005 -0.1877 [-0.2016, -0.1674], Bridge2006 -0.1695
[-0.1715, -0.1682] and ASSIST2009 -0.0053 [-0.0070, -0.0037]. By the design's rule, the recorded
SAINT+ result on each of these five datasets depends on the time stream as recorded (shift and
placement together, not separated). With the two stage 1 datasets, 6 of 7 read wholly below zero, 0
span zero and 1 (ASSIST2017, +0.0072 [+0.0051, +0.0087]) reads wholly above zero, reported as found;
among the six below zero the mean ranges from -0.0053 (ASSIST2009) to -0.1987 (Algebra2006), and no
mean over datasets is formed. Descriptively (other runs), the shifted mean would rank 4 of 4 with
the three section 1 baselines on EdNet (0.6713, below AKT 0.6721 and DKT 0.6799), Algebra2005
(0.6402), Bridge2006 (0.6842) and ASSIST2009 (0.8337), and 3 of 4 on Junyi (0.7538, below DKT 0.7586
and above AKT 0.7534). Algebra2005 has the widest interval: its seed 4 gives -0.1416, the other five
seeds -0.1819 to -0.2076. The rerun A reproduces the section 1.1 per-seed values within 0.005 per
seed on EdNet, Junyi, Bridge2006 and ASSIST2009 (largest absolute differences 0.0006, 0.0003, 0.0014
and 0.0040); on Algebra2005 it does not: seed 5 differs by +0.0058, while seed 4, the low recorded
seed, differs by -0.0018 (A mean 0.8280 against 0.8265 recorded). The primary outcome uses the new
runs only, so this does not change its numbers._

### 15.15 Paper E: leakage-safe evaluation check (dropout input length, labels, splits, causality)

Task: Prof. Hazra's plan (2026-11-25) lists for Paper E (pretraining transfer across educational
prediction tasks) "verify dropout reproducibility and leakage-safe evaluation"; 15.13 covers the
first half, and Harry asked for this check of the second half on 2026-12-22 (decisions_log). Design:
docs/paperE_leakage_check_design.md (commit c142a05, 2026-12-22), committed before the check script
existed in the repository; the script and both tests (commit a4dcd8b, a child of c142a05) were
tested before the run on synthetic data only (tests/test_paperE_leakage_check.py) and on random
model inputs (tests/test_edubert_causality.py, no data). Evidence class: pre-specified (L2, L4 and
L5 descriptive). Run: one CPU job (job 12841937, 2026-12-22, COMPLETED 0:0 in sacct) ran
tests/test_paperE_leakage_check.py (9 passed, 0 failed), tests/test_edubert_causality.py (2 passed,
0 failed, in the cluster's sb environment) and analysis/paperE_leakage_check.py on
../processed/{assist2017, ednet, junyi} and the encoder checkpoints pretrained on those datasets
(input md5s in the report's settings). Before its checks the script reproduces the 8.1 leak shares
at K = 100 and 200 by the rule of scripts/check_dropout_leak.py and stops otherwise. Report:
benchmark_final/paperE_leakage_check/paperE_leakage_check.md, written by
analysis/paperE_leakage_check.py in that job and rebuilt byte for byte on the Mac from the job's
printed output (md5 equal to the md5 the job printed).

Files (md5): docs/paperE_leakage_check_design.md 6888c9ccdb948f4f9a7344c9ac2a7f37,
analysis/paperE_leakage_check.py be4b8a3c569d2670399bb4aa6043cc08,
tests/test_paperE_leakage_check.py 6c3b2de66756b719634f143979d278d8, tests/test_edubert_causality.py
69ca14dbfce7bd3c6646798f878e3085, scripts/build_dropout_labels_npz.py
b7a2ad0df4fab8692d2ae439ed66e51d, scripts/check_dropout_leak.py 57ad26ffa1518725976e6f041a091bca,
scripts/downstream_edubert.py c0c5e229037a045ae1e056510f204923, scripts/finetune_edubert.py
6e2f70315b430e873c2e94f032309aed, src/models/edubert.py 3c3f4ea6f150a642f3d4557499585b3b,
slurm/w6_dropoutK_s42.sbatch 93407ccc033fd6ce169a1632909f9a28, slurm/w6_dropoutK_s1.sbatch
d981330a7db0490af6d3cb4f8a7ada17, slurm/w6_dropoutK_s2.sbatch ea9ce22739c793cdbe422dc0d8ca0166,
slurm/w7_dropoutK_censored.sbatch ad8af939099101314a328a031f9dff81, report paperE_leakage_check.md
caa82084dacefcc17ce6a16603da067b.

Readings this concerns, quoted (section in brackets):

- (8) "Clean K is dataset-dependent (ASSIST K<=50, EdNet/Junyi K<=10); use --window_censor for high K."
- (8) "ASSIST2017 in-domain pretraining is WORSE than scratch at every clean K, not merely unhelpful."
- (8.1) "K<=50 = clean eval points."
- (8.1) "in-domain pretraining is WORSE than scratch on ASSIST dropout at every clean K."
- (9) "ASSIST dropout pretraining doesn't help."

Report by analysis/paperE_leakage_check.py, headings lowered, the title to ####:

#### Paper E: leakage-safe evaluation check (docs/paperE_leakage_check_design.md)

#### Settings

- assist2017/sequences.npz md5 0006239d1f187ebaccfee00f6329ae2e
- assist2017/splits.json md5 9868cd385233334a521209428434c105
- assist2017/dropout_labels.json md5 818fb85ca429e396c065d30bace9f7b7
- ednet/sequences.npz md5 8940a5e000c447179f4c73d4e9069dd6
- ednet/splits.json md5 f6f76ac0cc6e05b57318d6947707b8bb
- ednet/dropout_labels.json md5 0edf72be3f86bcb8f87bdbf0c27429d6
- junyi/sequences.npz md5 e9024e20c1885f5fed75aaabb0d311ab
- junyi/splits.json md5 53f5374a399eb9369af2350acff7779a
- junyi/dropout_labels.json md5 62e6bc5b93a033fd5f551570accb5240
- edubert_assist2017_pretrain_full_encoder.pt md5 e44d549fe95b71a49607f77808796286
- edubert_ednet_pretrain_full_encoder.pt md5 aa1f3f581b7a37c689f742fc9cc99e44
- edubert_junyi_pretrain_full_encoder.pt md5 df122098183e4ab48963872d9b2a1a54
- K grid: assist2017 [5, 10, 20, 50], ednet [5, 10], junyi [5, 10]; length rule: total below K; clean iff 0 in train, val and test
- Reproduction: assist2017 label-1 learners with total below K=100, all splits pooled: 14% (RESULTS.md 8.1 records 14%)
- Reproduction: assist2017 label-1 learners with total below K=200, all splits pooled: 74% (RESULTS.md 8.1 records 74%)

#### L1: length channel

| dataset | K | split | learners | below K | below K, label 1 |
|---|---|---|---|---|---|
| assist2017 | 5 | train | 1366 | 0 | 0 |
| assist2017 | 5 | val | 170 | 0 | 0 |
| assist2017 | 5 | test | 172 | 0 | 0 |
| assist2017 | 10 | train | 1366 | 0 | 0 |
| assist2017 | 10 | val | 170 | 0 | 0 |
| assist2017 | 10 | test | 172 | 0 | 0 |
| assist2017 | 20 | train | 1366 | 3 | 3 |
| assist2017 | 20 | val | 170 | 0 | 0 |
| assist2017 | 20 | test | 172 | 0 | 0 |
| assist2017 | 50 | train | 1366 | 10 | 10 |
| assist2017 | 50 | val | 170 | 0 | 0 |
| assist2017 | 50 | test | 172 | 1 | 1 |
| ednet | 5 | train | 353597 | 0 | 0 |
| ednet | 5 | val | 44199 | 0 | 0 |
| ednet | 5 | test | 44201 | 0 | 0 |
| ednet | 10 | train | 353597 | 0 | 0 |
| ednet | 10 | val | 44199 | 0 | 0 |
| ednet | 10 | test | 44201 | 0 | 0 |
| junyi | 5 | train | 49153 | 0 | 0 |
| junyi | 5 | val | 6144 | 0 | 0 |
| junyi | 5 | test | 6145 | 0 | 0 |
| junyi | 10 | train | 49153 | 0 | 0 |
| junyi | 10 | val | 6144 | 0 | 0 |
| junyi | 10 | test | 6145 | 0 | 0 |

- L1 assist2017 K=5: length-clean
- L1 assist2017 K=10: length-clean
- L1 assist2017 K=20: NOT length-clean
- L1 assist2017 K=50: NOT length-clean
- L1 ednet K=5: length-clean
- L1 ednet K=10: length-clean
- L1 junyi K=5: length-clean
- L1 junyi K=10: length-clean
- L1 summary: 6 of 8 cells length-clean

#### L2: label definition

- L2 assist2017: _meta {"definition": "bottom-25% total interactions among >= 5-interaction cohort", "min_interactions": 5, "n_eligible_labeled": 1708, "n_students_in_npz": 1708, "positive_count": 427, "positive_rate": 0.25, "threshold_interactions": 238.75}
- L2 assist2017: has _meta True; learners without a label 0; labels not in sequences.npz 0; no finding
- L2 ednet: _meta {"definition": "bottom-25% total interactions among >= 5-interaction cohort (from npz)", "min_interactions": 5, "n_eligible_labeled": 441997, "n_students_in_npz": 441997, "positive_count": 114653, "positive_rate": 0.2593976882196033, "threshold_interactions": 18.0}
- L2 ednet: has _meta True; learners without a label 0; labels not in sequences.npz 0; no finding
- L2 junyi: _meta {"definition": "bottom-25% total interactions among >= 5-interaction cohort (from npz)", "min_interactions": 5, "n_eligible_labeled": 61442, "n_students_in_npz": 61442, "positive_count": 15480, "positive_rate": 0.2519449236678494, "threshold_interactions": 31.0}
- L2 junyi: has _meta True; learners without a label 0; labels not in sequences.npz 0; no finding

#### L3: split integrity

- L3 assist2017: sizes {'train': 1366, 'val': 170, 'test': 172}; ids unique True; overlaps {'train&val': 0, 'train&test': 0, 'val&test': 0}; disjoint True; union equals sequences.npz True; pass
- L3 ednet: sizes {'train': 353597, 'val': 44199, 'test': 44201}; ids unique True; overlaps {'train&val': 0, 'train&test': 0, 'val&test': 0}; disjoint True; union equals sequences.npz True; pass
- L3 junyi: sizes {'train': 49153, 'val': 6144, 'test': 6145}; ids unique True; overlaps {'train&val': 0, 'train&test': 0, 'val&test': 0}; disjoint True; union equals sequences.npz True; pass
- L3 summary: pass (3 of 3 datasets)

#### L4: split provenance (descriptive)

- L4 assist2017: splits.json mtime 1780738059, edubert_assist2017_pretrain_full_encoder.pt mtime 1781244681; stored processed_dir ../processed/assist2017 (ok); consistent
- L4 ednet: splits.json mtime 1780805284, edubert_ednet_pretrain_full_encoder.pt mtime 1781929327; stored processed_dir ../processed/ednet (ok); consistent
- L4 junyi: splits.json mtime 1780739065, edubert_junyi_pretrain_full_encoder.pt mtime 1781938735; stored processed_dir ../processed/junyi (ok); consistent

#### L5: train-only threshold (descriptive)

- L5 assist2017: not computed: label file not built from sequences.npz totals
- L5 ednet: quantile 0.25, minimum 5, threshold all splits 18.0, train only 18.0; val 0 of 44199 labels change; test 0 of 44201 labels change
- L5 junyi: quantile 0.25, minimum 5, threshold all splits 31.0, train only 31.0; val 0 of 6144 labels change; test 0 of 6145 labels change

L6 (EduBERT causality) is tests/test_edubert_causality.py; its result is in the job log.

Definitions. Label, EdNet and Junyi (their _meta definition ends "(from npz)", which
scripts/build_dropout_labels_npz.py line 45 appends; lines 29 to 41): 1 if and only if a learner's
total interaction count in sequences.npz is at or below the 25th percentile of totals among learners
with at least the minimum (5), the threshold taken over all splits. Label, ASSIST2017: its _meta
definition lacks "(from npz)" and matches scripts/build_dropout_labels.py lines 47 to 48, which
takes the totals and the threshold from the raw CSV over all its eligible learners (lines 35 to 37);
which builder made the file is not recorded (design, known 3), so its totals may differ from the
sequences.npz totals that L1 counts. L1 counts the sequences.npz totals because they set the input
length. Input (scripts/downstream_edubert.py lines 108 to 110 and 120 to 121): the first K
interactions, so a learner whose total is below K gives a shorter input, and a short total is what
label 1 means. Each preprocessor keeps learners with at least 10 interactions by default
(MIN_INTERACTIONS = 10, the default of --min_interactions); the L1 zeros at K = 10 agree. Reading
rule (design, L1): a (dataset, K) cell is length-clean if and only if the count of learners with
total below K is 0 in train, val and test; otherwise the recorded cells at that K are not
leakage-safe by this design, and whether to rerun them with --window_censor is Prof. Hazra's call.
The three 8.1 grid files (slurm/w6_dropoutK_s{42,1,2}.sbatch, pinned) contain no --window_censor;
only the K = 100 and 200 runs of slurm/w7_dropoutK_censored.sbatch use it. The same K = 20 and 50
rows also feed the section 8 dropout bullet, the section 9 line quoted above, 15.4 PO-7(b) (which
notes that the section 8 "every clean K" claim fails at K = 50 because the interval spans zero) and
the 8.1 grid of 15.13 (which measures reproducibility, not leakage). L3 passes if and only if, on
all three datasets, ids are unique, the splits are pairwise disjoint and their union equals the ids
in sequences.npz. L6 passes if and only if tests/test_edubert_causality.py passes: for
EduBERTForNextSkill and the KT model of scripts/finetune_edubert.py, with padded batches in train
and eval mode, changing the skill, the answer or the time bin at position p changes no output before
p; in a positive control some output from p on does change, and the plain bidirectional EduBERT
encoder fails one instance of the check (the answer changed at p = 6, eval mode). L5 for ASSIST2017:
the script rebuilds the threshold only for a label file whose _meta definition says it was built
from sequences.npz totals and whose stored threshold and labels it first reproduces
(tests/test_paperE_leakage_check.py); the ASSIST2017 definition does not say so, so L5 is not
computed there. That condition is the script's, not the design's, so L5 departs from the design for
ASSIST2017. Limits (design): timestamp ties, skills seen only in val or test (the skill vocabulary
is built over all learners) and learners shared across datasets are not checked; L1 covers the
input-length route only; the threshold stays set over all splits. The size of any effect of the
short inputs on the recorded AUCs is not measured. Claims and framing for Paper E are Prof. Hazra's.

_Read: L1, the primary check, finds 6 of 8 cells length-clean. ASSIST2017 at K=20 and K=50 are not:
at K=20, 3 of 1366 train learners have inputs shorter than K (3 with label 1), 0 of 170 val and 0 of
172 test; at K=50, 10 of 1366 train (10 with label 1), 0 of 170 val and 1 of 172 test (1 with label
1). By the design's rule the recorded 8.1 cells at K=20 and K=50 are therefore not leakage-safe, so
the clean ASSIST2017 points by this check are K=5 and K=10, not K<=50 as quoted from section 8 and
8.1; the readings quoted above that rest on "every clean K" and the section 9 line include the K=20
and K=50 rows. EdNet and Junyi are length-clean at K=5 and K=10, the K values of their recorded
grids. Whether to rerun K=20 and K=50 with --window_censor is Prof. Hazra's call, and the size of
any effect of the short inputs on the recorded AUCs is not measured. L3 passes on 3 of 3 datasets.
L2: each label file has _meta and every learner in each sequences.npz has a label (minimum 5;
thresholds 238.75, 18.0 and 31.0). L4 (descriptive): consistent on 3 of 3 datasets. L5
(descriptive): on EdNet and Junyi a training-only threshold equals the all-split one (18.0 and 31.0)
and 0 val and 0 test labels change; not computed for ASSIST2017, a departure from the design (the
condition is the script's). L6: the causality test passed (job log). The check reproduces the 8.1
leak shares, 14% at K=100 and 74% at K=200._

### 15.16 Paper E: ASSIST2017 dropout at K = 20 and 50 with window censoring

Task: RESULTS.md 15.15 (L1) found the ASSIST2017 dropout cells at K = 20 and 50 not length-clean
(some learners have fewer than K interactions, all with label 1). Harry decided on 2026-12-22 to
rerun both cells with --window_censor, which drops learners with no more than K interactions, as the
censored K = 100 and 200 runs of 8.1 do. Design: docs/paperE_dropout_censored_design.md (commit
ea9614e, 2026-12-22), committed before the analysis script and the generator existed in the
repository (commit ff509de, a child of ea9614e); the script was revised after an independent code
audit (commit f78d68d, 2026-12-23), when the runs had finished and before the report was written;
the design was not changed. Its tests use synthetic run logs and the recorded RESULTS.md. Evidence
class: pre-specified (outcome 3 and the collapse count descriptive). Runs: 24 GPU runs written by
slurm/generators/gen_paperE_dropout_censored.sh, 2026-12-23, 24 of 24 COMPLETED 0:0 in sacct. The
report was written in job 12854051, which first reproduces the 15.13 uncensored means at K = 20 and
50 and the 15.15 L1 counts and stops otherwise.

Files (md5): docs/paperE_dropout_censored_design.md ace9f9eff0480bec62d1597234373d30,
analysis/paperE_dropout_censored.py 6d4ab2997ad7849600dbf3dcc21f2602,
tests/test_paperE_dropout_censored.py 99acb8c17201311ab79bd63d1fa702b0,
slurm/generators/gen_paperE_dropout_censored.sh fc9a1bf95d6fdcdc5f0bafc2c04e435d,
analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/paperE_dropout_det.py
ab37637a65812a0a25e8ac907dfa756c, analysis/paperE_leakage_check.py be4b8a3c569d2670399bb4aa6043cc08,
scripts/downstream_edubert.py c0c5e229037a045ae1e056510f204923, scripts/downstream_edubert_det.py
a3590ea0f75a23b797d81b51b6ba4f37, report paperE_dropout_censored.md
3dca501147c2a370c23dd494f1b946e2.

Recorded lines this concerns, quoted (section in brackets):

- (8) "ASSIST2017 in-domain pretraining is WORSE than scratch at every clean K, not merely unhelpful."
- (9) "ASSIST dropout pretraining doesn't help."
- (8.1) "in-domain pretraining is WORSE than scratch on ASSIST dropout at every clean K. In-domain intervals exclude zero at K=5/10/20 with 0/3 seeds positive"
- (8.1) "From-junyi is +0.0045 at K=50 on 3/3 seeds, which is inside the reproduction spread recorded above, so no direction is read from it."
- (15.13) "| 8.1 | indomain - scratch | 20 | -0.0390 | [-0.0748, -0.0190] | wholly below zero | 0 of 3 | -0.0390 [-0.0748, -0.0190] | holds |"

Report by analysis/paperE_dropout_censored.py, headings lowered, the title to ####:

#### Paper E: ASSIST2017 dropout at K = 20 and 50 with window censoring

Logs detc_*_<job>.log in dropcens_logs: 24 runs, one completed log each, every log with the line `deterministic=True cublas=:4096:8` and three window_censor lines equal to the counts below. Per-seed values are the 4 dp log banners; uncensored values are the 15.13 per-seed rows.

Settings: K [20, 50]; conditions ['scratch', 'indomain', 'ednet', 'junyi']; seeds ['42', '1', '2']; 30 epochs; metric test AUC; 20000 bootstrap resamples, seed 0; collapse at or below 0.5200. Inputs: RESULTS.md 527e8d889d216a2f8c19fe5f6c9c0572, sequences.npz 0006239d1f187ebaccfee00f6329ae2e, splits.json 9868cd385233334a521209428434c105, dropout_labels.json 818fb85ca429e396c065d30bace9f7b7, edubert_assist2017_pretrain_full_encoder.pt e44d549fe95b71a49607f77808796286, edubert_ednet_pretrain_full_encoder.pt aa1f3f581b7a37c689f742fc9cc99e44, edubert_junyi_pretrain_full_encoder.pt df122098183e4ab48963872d9b2a1a54, analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/paperE_dropout_det.py ab37637a65812a0a25e8ac907dfa756c, analysis/paperE_leakage_check.py be4b8a3c569d2670399bb4aa6043cc08, scripts/downstream_edubert.py c0c5e229037a045ae1e056510f204923, scripts/downstream_edubert_det.py a3590ea0f75a23b797d81b51b6ba4f37. Eligible split sizes and the below-K counts (all and label 1) equal 15.15 L1 at both K.

#### Outcome 1: censoring counts (learners with total <= K removed, every split)

| K | split | eligible | kept | removed, below K | of them label 1 | removed, equal to K | of them label 1 |
|---|---|---|---|---|---|---|---|
| 20 | train | 1366 | 1362 | 3 | 3 | 1 | 1 |
| 20 | val | 170 | 170 | 0 | 0 | 0 | 0 |
| 20 | test | 172 | 172 | 0 | 0 | 0 | 0 |
| 50 | train | 1366 | 1356 | 10 | 10 | 0 | 0 |
| 50 | val | 170 | 170 | 0 | 0 | 0 | 0 |
| 50 | test | 172 | 171 | 1 | 1 | 0 | 0 |

#### Per-seed test AUC, censored (ASSIST2017, 30 epochs)

| K | condition | s42 | s1 | s2 | mean |
|---|---|---|---|---|---|
| 20 | scratch | 0.7039 | 0.6777 | 0.7087 | 0.6968 |
| 20 | indomain | 0.6292 | 0.6875 | 0.6638 | 0.6602 |
| 20 | ednet | 0.6948 | 0.6574 | 0.6551 | 0.6691 |
| 20 | junyi | 0.6841 | 0.6720 | 0.6844 | 0.6802 |
| 50 | scratch | 0.7615 | 0.7705 | 0.7655 | 0.7658 |
| 50 | indomain | 0.7628 | 0.7119 | 0.6924 | 0.7224 |
| 50 | ednet | 0.7297 | 0.7700 | 0.7539 | 0.7512 |
| 50 | junyi | 0.7335 | 0.7790 | 0.7255 | 0.7460 |

#### Outcome 2: condition minus scratch under censoring, by seed (primary)

| contrast | K | mean | 95% interval | interval | k of n positive | uncensored (15.13) | recorded 8.1 | reading |
|---|---|---|---|---|---|---|---|---|
| indomain - scratch | 20 | -0.0366 | [-0.0747, +0.0098] | spans zero (inconclusive) | 1 of 3 | -0.0390 [-0.0748, -0.0190] | -0.0390 [-0.0748, -0.0190] | not reproduced |
| indomain - scratch | 50 | -0.0435 | [-0.0731, +0.0013] | spans zero (inconclusive) | 1 of 3 | -0.0372 [-0.0651, +0.0007] | -0.0373 [-0.0651, +0.0007] | holds |
| ednet - scratch | 20 | -0.0277 | [-0.0536, -0.0091] | wholly below zero | 0 of 3 | -0.0209 [-0.0767, +0.0126] | none | new side |
| ednet - scratch | 50 | -0.0146 | [-0.0318, -0.0005] | wholly below zero | 0 of 3 | -0.0146 [-0.0588, +0.0177] | none | new side |
| junyi - scratch | 20 | -0.0166 | [-0.0243, -0.0057] | wholly below zero | 0 of 3 | -0.0276 [-0.0452, -0.0044] | none | holds |
| junyi - scratch | 50 | -0.0198 | [-0.0400, +0.0085] | spans zero (inconclusive) | 1 of 3 | +0.0045 [+0.0005, +0.0072] | none | not reproduced |

Intervals: 20000 resamples over seeds, seed 0, equal-tail 95%. Reading against the 15.13 uncensored interval: holds (same side, or both span zero), not reproduced (it excludes zero, censored spans), reversed (opposite sides), new side (it spans zero, censored excludes).

#### Outcome 3: censored minus uncensored (15.13), per cell (descriptive)

| K | condition | s42 | s1 | s2 | mean |
|---|---|---|---|---|---|
| 20 | scratch | +0.0067 | -0.0359 | +0.0125 | -0.0056 |
| 20 | indomain | -0.0490 | +0.0487 | -0.0093 | -0.0032 |
| 20 | ednet | -0.0039 | +0.0205 | -0.0537 | -0.0124 |
| 20 | junyi | -0.0087 | -0.0083 | +0.0334 | +0.0055 |
| 50 | scratch | -0.0016 | +0.0102 | -0.0073 | +0.0004 |
| 50 | indomain | -0.0010 | -0.0011 | -0.0153 | -0.0058 |
| 50 | ednet | +0.0254 | -0.0080 | -0.0161 | +0.0004 |
| 50 | junyi | -0.0354 | +0.0115 | -0.0478 | -0.0239 |

No interval and no reading: censoring also changes the evaluated learners (outcome 1).

#### Outcome 4: collapse count (test AUC at or below 0.5200)

| K | condition | collapsed |
|---|---|---|
| 20 | scratch | 0 of 3 |
| 20 | indomain | 0 of 3 |
| 20 | ednet | 0 of 3 |
| 20 | junyi | 0 of 3 |
| 50 | scratch | 0 of 3 |
| 50 | indomain | 0 of 3 |
| 50 | ednet | 0 of 3 |
| 50 | junyi | 0 of 3 |

- 0 of 24 runs collapsed.

Definitions. --window_censor keeps a learner only if the total number of interactions is above K
(scripts/downstream_edubert.py lines 94 to 101), in train, val and test alike, so both arms of a
contrast train and test on the same learners. Interval: analysis/intervals.py boot_ci over the 3
seeds. With 3 values the 2.5% and 97.5% points are the smallest and the largest seed gap in each of
the 6 contrasts, so "wholly below zero" means that all 3 seeds are negative and no more; the EdNet K
= 50 interval ends at -0.0005, the gap of one seed. Six contrasts are read without a multiplicity
correction. The fixed sentence under outcome 3, that censoring also changes the evaluated learners,
is true of the test set at K = 50 only (1 learner); at K = 20 no val or test learner is removed.
There 4 of 1366 training learners are removed and single seeds move by -0.0537 to +0.0487, so the
change per cell mixes the removed learners with a different training run and is not a measurement of
the leak. Same-seed repeats of the K = 50 cells without deterministic settings differed by up to
0.0435 (8.1); the runs here are deterministic, but the size of each of the 6 mean differences is no
larger than that spread. Section 8 repeats the K = 20 interval and "every clean K", and the section
9 line "ASSIST dropout pretraining doesn't help" rests on the same cells; for the length-clean grid
the in-domain intervals wholly below zero are those at K = 5 and 10. Limits (design): 3 seeds per
cell; uncensored models scored on the censored test set were not run; timestamp ties, skills seen
only in val or test and the threshold set over all splits are not addressed. The length-clean cells
K = 5 and 10 were not rerun and stand as in 15.13. Claims and framing for Paper E are Prof. Hazra's.

_Read: with the learners of at most K interactions removed (4 of 1366 train at K = 20; 10 of 1366
train and 1 of 172 test at K = 50), every pretrained source has a mean below scratch at both K (6 of
6 contrasts), but the seeds agree in 3 of 6. In-domain minus scratch at K = 20 is -0.0366 [-0.0747,
+0.0098], 1 of 3 seeds positive: the recorded reading (wholly below zero) is not reproduced,
although the mean is close to the uncensored -0.0390. At K = 50 it is -0.0435 [-0.0731, +0.0013],
inconclusive as recorded. EdNet minus scratch is wholly below zero at K = 20 (-0.0277 [-0.0536,
-0.0091]) and K = 50 (-0.0146 [-0.0318, -0.0005]), where the uncensored intervals spanned zero.
Junyi minus scratch stays below zero at K = 20 (-0.0166 [-0.0243, -0.0057]); at K = 50 the
uncensored difference (+0.0045 [+0.0005, +0.0072]) is not reproduced (-0.0198 [-0.0400, +0.0085],
inconclusive). With 3 seeds an interval that excludes zero says only that all 3 seeds agree in sign.
No run collapsed (0 of 24). How much of any change comes from the short inputs is not measured._

### 15.21 Section 5 truncation rerun with the pretrained positional table kept (5, 9, 15.11)

Task: RESULTS.md 15.11 found that the 18 pretrained cells below K = 512 in section 5 dropped the
encoder's pretrained positional table at load, and named the missing test: the same cells with
--model_max_len 512. Harry decided on 2026-12-23 to run it. Design:
docs/section5_truncation_rerun_design.md (commit da06606, 2026-12-23), committed before the wrapper,
the generator, the analysis and their tests (commit c1bb744); commit 189876a then filled in the md5s
of the skill_only and correct_only encoders, before any run. The tests use synthetic logs. Evidence
class: pre-specified (outcome 6 and the difference rows of outcome 5 descriptive); the section 5
values were known when the rules were written. Runs: 218 GPU runs in 40 jobs (4 pilot jobs, 12856598
to 12856601, and 36 jobs of one condition and size each), started 2026-12-23, one v100-sxm2 per job;
each run's log ends with run_exit=0. The report was written in CPU job 12887639, 2026-12-24,
COMPLETED 0:0 in sacct.

Files (md5): docs/section5_truncation_rerun_design.md 6c00fd60f28eef9726544b971180bbc6,
analysis/section5_rerun.py d8f5812405770915c1bfc90806d3376f, tests/test_section5_rerun.py
28f6427c1da24c8b096d2bb050dcb18f, scripts/finetune_edubert_det.py 87d4d09036e5c0727002756d3dbbdfbf,
tests/test_finetune_edubert_det.py 5ec5a864a3b72583711ad46c3eb47b96, scripts/finetune_edubert.py
6e2f70315b430e873c2e94f032309aed, slurm/generators/gen_section5_rerun.sh
8938b92160a78ffe0f1aaa0ce61f1d73, analysis/intervals.py 967f98569941d0c66223244dd6698543, report
section5_rerun.md 77b8b14ad01a51c2734da7f3196eaa15.

Recorded lines this concerns, quoted (section in brackets):

- (5) "truncating ASSIST2017 sequence length while holding skill count (102) and #students (1708) FIXED flips the regime"
- (5) "A generic data-quantity explanation is therefore ruled out"
- (5) "the sign change is bracketed between pps 3.14 and 4.32, NOT near 1.5"
- (9) "the causal claim rests on the single ASSIST2017 truncation manipulation."
- (15.11) "confounded with the table and are not supported by these runs as stated"

Report by analysis/section5_rerun.py, headings lowered, the title to ####:

#### Section 5 truncation rerun with the pretrained positional table kept

Stage all. Logs s5r_*_<job>.log in section5_logs: 218 runs, one finished log each. Every completed log has the line `deterministic=True cublas=:4096:8`, a V100-SXM2 GPU, the pinned encoder md5 and exactly the arguments of the design, and no shared tensor was dropped at load.

Settings: metric test AUC (4 dp log banners); seeds 42, 1, 2, 3, 4, 5; 20000 bootstrap resamples over seeds, seed 0, equal-tail 95%. Inputs: RESULTS.md 242867eaefbeb209a092d580666848d1, analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/paperE_dropout_det.py ab37637a65812a0a25e8ac907dfa756c, scripts/finetune_edubert.py 6e2f70315b430e873c2e94f032309aed, scripts/finetune_edubert_det.py 87d4d09036e5c0727002756d3dbbdfbf, src/data/dataset.py 5ce5e5f6bf3b95a7c0cd6f3d12ea7daa, src/models/edubert.py 3c3f4ea6f150a642f3d4557499585b3b, src/eval/metrics.py 96cb03f51327c33d2afb8965c8f714bd, src/estimators/features.py a3f9c3d09388dee858712e5b93605484, src/utils.py 3b844382de8b06fd4d4c7fa006b37f82, sequences.npz 0006239d1f187ebaccfee00f6329ae2e, splits.json 9868cd385233334a521209428434c105, edubert_ednet_pretrain_full_encoder.pt aa1f3f581b7a37c689f742fc9cc99e44, edubert_ednet_pretrain_ednet_skill_only_encoder.pt 94fd45c0d67f3a3793736c754930a908, edubert_ednet_pretrain_ednet_correct_only_encoder.pt 9ddc8cde9969645329410b3e6493c5c2.

GPU time of the completed runs: 21630 seconds.

No failed or killed run.

#### Outcome 1: determinism (pilot)

| cell | run 1 test AUC | run 2 test AUC | epoch lines identical (train_loss and val_AUC) | seconds | result |
|---|---|---|---|---|---|
| full K=10 seed 42 | 0.6428 | 0.6428 | 30 of 30 | 31, 66 | identical |
| skill_only K=512 seed 42 | 0.6956 | 0.6956 | 30 of 30 | 172, 172 | identical |

- Outcome 1: pass, both pairs identical.

#### Outcome 2: flip (primary), D = correct_only minus skill_only by seed

| quantity | mean | 95% interval | seeds positive | interval |
|---|---|---|---|---|
| D(K = 10) | +0.0159 | [+0.0098, +0.0216] | 6 of 6 | wholly above zero |
| D(K = 512) | -0.0270 | [-0.0291, -0.0252] | 0 of 6 | wholly below zero |
| D(10) - D(512) | +0.0428 | [+0.0353, +0.0503] | 6 of 6 | wholly above zero |

- Outcome 2: Holds with the table kept.

#### Outcome 3: location of the sign change

| K | D mean | 95% interval | seeds positive | interval |
|---|---|---|---|---|
| 10 | +0.0159 | [+0.0098, +0.0216] | 6 of 6 | wholly above zero |
| 20 | +0.0053 | [-0.0003, +0.0131] | 5 of 6 | spans zero (inconclusive) |
| 40 | -0.0001 | [-0.0032, +0.0032] | 3 of 6 | spans zero (inconclusive) |
| 80 | +0.0017 | [-0.0008, +0.0040] | 5 of 6 | spans zero (inconclusive) |
| 160 | -0.0108 | [-0.0133, -0.0086] | 0 of 6 | wholly below zero |
| 320 | -0.0220 | [-0.0241, -0.0206] | 0 of 6 | wholly below zero |
| 512 | -0.0270 | [-0.0291, -0.0252] | 0 of 6 | wholly below zero |

- Outcome 3: the recorded bracket (between K = 320 and 512) does not hold; the sign change lies between K = 10 and 160.

#### Outcome 4: gain from K = 320 to 512, encoder minus scratch by seed

| encoder | gain minus scratch gain | 95% interval | seeds positive | interval | recorded reading |
|---|---|---|---|---|---|
| full | +0.0033 | [+0.0015, +0.0052] | 6 of 6 | wholly above zero | holds |
| skill_only | +0.0030 | [+0.0019, +0.0044] | 6 of 6 | wholly above zero | holds |

#### Outcome 5: training quantity at the full window (Part B)

| learners | D mean | 95% interval | seeds positive | interval | Part A cell | reading |
|---|---|---|---|---|---|---|
| 36 | +0.0480 | [+0.0428, +0.0529] | 6 of 6 | wholly above zero | K = 10: wholly above zero | this reduction also gives the correctness-driven order; the order at K = 10 cannot be credited to sequence length alone |
| 144 | +0.0163 | [+0.0126, +0.0198] | 6 of 6 | wholly above zero | K = 40: spans zero (inconclusive) | no reading (Part A's D at K = 40 is not wholly above zero) |

Descriptive, no reading: D at each size minus D at K = 512 with all 1366 learners (same test sequences).

| learners | difference | 95% interval | seeds positive |
|---|---|---|---|
| 36 | +0.0749 | [+0.0693, +0.0804] | 6 of 6 |
| 144 | +0.0433 | [+0.0386, +0.0486] | 6 of 6 |

#### Outcome 6: descriptive

Part A, mean test AUC:

| K | full | skill_only | correct_only | scratch |
|---|---|---|---|---|
| 10 | 0.6438 | 0.6374 | 0.6533 | 0.6429 |
| 20 | 0.6533 | 0.6481 | 0.6534 | 0.6406 |
| 40 | 0.6505 | 0.6478 | 0.6477 | 0.6427 |
| 80 | 0.6619 | 0.6555 | 0.6573 | 0.6506 |
| 160 | 0.6770 | 0.6720 | 0.6612 | 0.6593 |
| 320 | 0.6843 | 0.6824 | 0.6604 | 0.6613 |
| 512 | 0.6943 | 0.6922 | 0.6653 | 0.6680 |

Part B, mean test AUC (512-step test sequences, not comparable in level with K < 512):

| learners | full | skill_only | correct_only | scratch |
|---|---|---|---|---|
| 36 | 0.6004 | 0.5744 | 0.6224 | 0.6074 |
| 144 | 0.6436 | 0.6283 | 0.6446 | 0.6320 |

Each encoder minus scratch, by seed:

| K | encoder | mean | 95% interval | seeds positive |
|---|---|---|---|---|
| 10 | full | +0.0009 | [-0.0129, +0.0139] | 3 of 6 |
| 10 | skill_only | -0.0055 | [-0.0154, +0.0039] | 4 of 6 |
| 10 | correct_only | +0.0104 | [+0.0020, +0.0194] | 5 of 6 |
| 20 | full | +0.0127 | [+0.0072, +0.0181] | 6 of 6 |
| 20 | skill_only | +0.0075 | [+0.0026, +0.0121] | 5 of 6 |
| 20 | correct_only | +0.0128 | [+0.0095, +0.0166] | 6 of 6 |
| 40 | full | +0.0078 | [+0.0024, +0.0137] | 5 of 6 |
| 40 | skill_only | +0.0051 | [-0.0003, +0.0121] | 4 of 6 |
| 40 | correct_only | +0.0050 | [-0.0001, +0.0105] | 5 of 6 |
| 80 | full | +0.0113 | [+0.0095, +0.0132] | 6 of 6 |
| 80 | skill_only | +0.0049 | [+0.0001, +0.0090] | 5 of 6 |
| 80 | correct_only | +0.0067 | [+0.0035, +0.0094] | 6 of 6 |
| 160 | full | +0.0177 | [+0.0157, +0.0199] | 6 of 6 |
| 160 | skill_only | +0.0127 | [+0.0116, +0.0140] | 6 of 6 |
| 160 | correct_only | +0.0019 | [+0.0005, +0.0034] | 5 of 6 |
| 320 | full | +0.0231 | [+0.0206, +0.0256] | 6 of 6 |
| 320 | skill_only | +0.0212 | [+0.0184, +0.0244] | 6 of 6 |
| 320 | correct_only | -0.0009 | [-0.0028, +0.0008] | 2 of 6 |
| 512 | full | +0.0263 | [+0.0250, +0.0286] | 6 of 6 |
| 512 | skill_only | +0.0242 | [+0.0218, +0.0271] | 6 of 6 |
| 512 | correct_only | -0.0027 | [-0.0039, -0.0017] | 0 of 6 |

New mean minus the recorded section 5 mean (below 512 this mixes the table, the deterministic kernels, the GPU type and the random stream):

| K | full | skill_only | correct_only | scratch |
|---|---|---|---|---|
| 10 | +0.0081 | +0.0012 | +0.0050 | +0.0082 |
| 20 | +0.0123 | +0.0082 | +0.0107 | -0.0070 |
| 40 | +0.0068 | +0.0063 | -0.0026 | +0.0004 |
| 80 | +0.0122 | +0.0105 | +0.0064 | -0.0017 |
| 160 | +0.0161 | +0.0161 | +0.0007 | +0.0007 |
| 320 | +0.0229 | +0.0235 | +0.0005 | +0.0016 |
| 512 | +0.0002 | +0.0002 | -0.0003 | +0.0005 |

Training interactions:

| Part A, K | 10 | 20 | 40 | 80 | 160 | 320 | 512 |
|---|---|---|---|---|---|---|---|
| all learners | 13660 | 27303 | 54528 | 108463 | 210048 | 376117 | 518536 |

| Part B, learners | s42 | s1 | s2 | s3 | s4 | s5 | mean | Part A target |
|---|---|---|---|---|---|---|---|---|
| 36 | 13676 | 13426 | 14943 | 13454 | 13048 | 13711 | 13709.7 | 13660 (K = 10) |
| 144 | 54685 | 52627 | 53495 | 53841 | 52489 | 52996 | 53355.5 | 54528 (K = 40) |

#### Per-seed test AUC

| cell | condition | s42 | s1 | s2 | s3 | s4 | s5 | mean |
|---|---|---|---|---|---|---|---|---|
| K = 10 | full | 0.6428 | 0.6408 | 0.6478 | 0.6305 | 0.6489 | 0.6518 | 0.6438 |
| K = 10 | skill_only | 0.6303 | 0.6454 | 0.6340 | 0.6327 | 0.6500 | 0.6319 | 0.6374 |
| K = 10 | correct_only | 0.6558 | 0.6535 | 0.6552 | 0.6518 | 0.6541 | 0.6491 | 0.6533 |
| K = 10 | scratch | 0.6513 | 0.6437 | 0.6263 | 0.6577 | 0.6470 | 0.6311 | 0.6429 |
| K = 20 | full | 0.6513 | 0.6624 | 0.6572 | 0.6468 | 0.6535 | 0.6488 | 0.6533 |
| K = 20 | skill_only | 0.6454 | 0.6513 | 0.6493 | 0.6576 | 0.6279 | 0.6571 | 0.6481 |
| K = 20 | correct_only | 0.6486 | 0.6518 | 0.6566 | 0.6544 | 0.6514 | 0.6576 | 0.6534 |
| K = 20 | scratch | 0.6390 | 0.6434 | 0.6439 | 0.6455 | 0.6311 | 0.6408 | 0.6406 |
| K = 40 | full | 0.6543 | 0.6535 | 0.6562 | 0.6514 | 0.6425 | 0.6452 | 0.6505 |
| K = 40 | skill_only | 0.6446 | 0.6449 | 0.6485 | 0.6526 | 0.6486 | 0.6475 | 0.6478 |
| K = 40 | correct_only | 0.6498 | 0.6416 | 0.6470 | 0.6468 | 0.6492 | 0.6518 | 0.6477 |
| K = 40 | scratch | 0.6469 | 0.6470 | 0.6449 | 0.6311 | 0.6453 | 0.6412 | 0.6427 |
| K = 80 | full | 0.6668 | 0.6666 | 0.6606 | 0.6634 | 0.6566 | 0.6575 | 0.6619 |
| K = 80 | skill_only | 0.6496 | 0.6535 | 0.6552 | 0.6569 | 0.6565 | 0.6615 | 0.6555 |
| K = 80 | correct_only | 0.6554 | 0.6548 | 0.6587 | 0.6596 | 0.6576 | 0.6574 | 0.6573 |
| K = 80 | scratch | 0.6552 | 0.6512 | 0.6506 | 0.6507 | 0.6462 | 0.6497 | 0.6506 |
| K = 160 | full | 0.6820 | 0.6759 | 0.6788 | 0.6728 | 0.6763 | 0.6760 | 0.6770 |
| K = 160 | skill_only | 0.6763 | 0.6721 | 0.6687 | 0.6710 | 0.6717 | 0.6722 | 0.6720 |
| K = 160 | correct_only | 0.6601 | 0.6606 | 0.6614 | 0.6626 | 0.6621 | 0.6604 | 0.6612 |
| K = 160 | scratch | 0.6608 | 0.6585 | 0.6574 | 0.6582 | 0.6606 | 0.6601 | 0.6593 |
| K = 320 | full | 0.6874 | 0.6837 | 0.6843 | 0.6828 | 0.6851 | 0.6825 | 0.6843 |
| K = 320 | skill_only | 0.6868 | 0.6816 | 0.6808 | 0.6830 | 0.6829 | 0.6795 | 0.6824 |
| K = 320 | correct_only | 0.6601 | 0.6615 | 0.6601 | 0.6607 | 0.6611 | 0.6589 | 0.6604 |
| K = 320 | scratch | 0.6589 | 0.6603 | 0.6603 | 0.6629 | 0.6611 | 0.6640 | 0.6613 |
| K = 512 | full | 0.6971 | 0.6941 | 0.6930 | 0.6929 | 0.6932 | 0.6956 | 0.6943 |
| K = 512 | skill_only | 0.6956 | 0.6918 | 0.6912 | 0.6940 | 0.6911 | 0.6895 | 0.6922 |
| K = 512 | correct_only | 0.6641 | 0.6663 | 0.6641 | 0.6658 | 0.6662 | 0.6650 | 0.6653 |
| K = 512 | scratch | 0.6654 | 0.6685 | 0.6685 | 0.6678 | 0.6678 | 0.6699 | 0.6680 |
| 36 learners | full | 0.6062 | 0.5800 | 0.6127 | 0.6066 | 0.5922 | 0.6047 | 0.6004 |
| 36 learners | skill_only | 0.5681 | 0.5628 | 0.5859 | 0.5787 | 0.5646 | 0.5861 | 0.5744 |
| 36 learners | correct_only | 0.6201 | 0.6195 | 0.6247 | 0.6244 | 0.6178 | 0.6276 | 0.6224 |
| 36 learners | scratch | 0.6080 | 0.6011 | 0.6156 | 0.6076 | 0.5981 | 0.6137 | 0.6074 |
| 144 learners | full | 0.6459 | 0.6424 | 0.6403 | 0.6472 | 0.6438 | 0.6421 | 0.6436 |
| 144 learners | skill_only | 0.6199 | 0.6337 | 0.6316 | 0.6317 | 0.6246 | 0.6283 | 0.6283 |
| 144 learners | correct_only | 0.6427 | 0.6422 | 0.6467 | 0.6458 | 0.6447 | 0.6456 | 0.6446 |
| 144 learners | scratch | 0.6270 | 0.6304 | 0.6338 | 0.6342 | 0.6314 | 0.6349 | 0.6320 |

Definitions. D is the test AUC of correct_only minus skill_only at the same seed. Every model has a
512-row positional table (--model_max_len 512), so each pretrained cell loads the encoder's whole
table; the report stops on any log that lists a skipped shared tensor (analysis/section5_rerun.py
lines 156 to 162). Interval: analysis/intervals.py boot_ci over the six seeds. What each quoted line
of section 5 becomes. The flip between K = 10 and 512 is found again with the table kept. The
bracket is not: in the practice-per-skill units of section 5 (K / 102) the new bracket runs from
about 0.10 to 1.57, and no K between 10 and 160 has an interval that excludes zero, so the runs do
not place the change more closely. By the same rule the recorded runs bracket the change only
between K = 40 and 512 (design); the recorded 320 to 512 rests on means. The gains from K = 320 to
512 of full and skill_only still exceed that of scratch, but they are smaller than recorded: section
5 gives +0.0327, +0.0331 and +0.0078 (scratch), while the new means rise from 0.6843 to 0.6943,
0.6824 to 0.6922 and 0.6613 to 0.6680. At K = 320 the new means are above the recorded ones by
+0.0229 (full), +0.0235 (skill_only), +0.0005 (correct_only) and +0.0016 (scratch); at K = 512,
where no table was lost, all four conditions are within 0.0005. These differences are descriptive
and are not a measurement of the table: below 512 they also mix the deterministic kernels, the GPU
type and the random stream, correct_only regained its table too and hardly moved at K = 320, and
scratch, which never had one, moved by +0.0082 at K = 10 and -0.0070 at K = 20. The line that a
data-quantity explanation is ruled out rests on the scratch curve; Part B tests quantity on D
itself, and with 36 learners at the full window the order is correct_only above skill_only, as at K
= 10, so for that order these runs do not support ruling out training quantity. The causal claim
quoted from section 9 rests on the truncation; these runs do not isolate sequence length as the
cause. Part B does not shorten sequences below the 512-step window. It matches the optimizer steps
(660) but changes the number of learners, the passes over the data (660 and 220 epochs against 30),
the validation checks from which the best checkpoint is kept (as many as the epochs) and the tokens
per step together with the training interactions, so it does not show which of these produces the
order. The design records that 1,000 learners at the full window (about 380,000 interactions,
section 4 runs) keep the skill-driven order, D = -0.0240 [-0.0262, -0.0222], 0 of 6, so the
36-learner result does not extend to that size. Its test sequences are the full-window ones, so its
AUC levels are not comparable with K < 512; only the sign of D is read across. Limits (design): one
target, one source, one model size; at K = 10 the test set gives 1,548 predictions; the intervals
cover seeds and, in Part B, the draw of learners, not test learners; six seeds make a percentile
interval narrow; no multiplicity correction. Truncation still lowers horizon, skill composition and
evaluation length together. Sections 5 and 9 are not edited. Claims and framing are Prof. Hazra's.

_Read: with the pretrained positional table kept in every cell, the order of the two
single-objective encoders still changes with K (outcome 2 holds): correct_only minus skill_only is
+0.0159 [+0.0098, +0.0216] at K = 10 (6 of 6 seeds positive) and -0.0270 [-0.0291, -0.0252] at K =
512 (0 of 6). The recorded place of the change does not hold: the difference is already wholly below
zero at K = 160 (-0.0108 [-0.0133, -0.0086]) and K = 320 (-0.0220 [-0.0241, -0.0206]) and spans zero
at K = 20, 40 and 80, so the change lies between K = 10 and 160, not between 320 and 512. The order
at K = 10 cannot be credited to sequence length alone: 36 learners at the full window, with about as
many training interactions as all learners at K = 10 (13709.7 on average against 13660), also give
correct_only above skill_only, +0.0480 [+0.0428, +0.0529], 6 of 6. With 144 learners the difference
is +0.0163 [+0.0126, +0.0198], 6 of 6, but by the design it gets no reading, because the difference
at K = 40 spans zero. From K = 320 to 512 full and skill_only gain more than scratch by +0.0033
[+0.0015, +0.0052] and +0.0030 [+0.0019, +0.0044], 6 of 6 each, so that recorded reading holds in
sign, with smaller gains than recorded. One target, one source and six seeds._

### 15.22 Paper E: matched dropout grid and cross-task consistency (2.1, 2.2, 8, 15.13)

Task: Paper E asks whether pretraining transfers across educational prediction tasks. Knowledge
tracing (2.1) and next-skill (2.2) are recorded on three targets with six seeds; dropout was not,
and no section compared the three tasks. Harry decided on 2026-12-23 to complete the dropout grid.
Design: docs/paperE_dropout_matched_design.md (commit da06606, 2026-12-23), committed before the
generator, the analysis and the tests (commit e943b3e), which came before any run. The run logs in
the tests are synthetic. Evidence class: pre-specified for outcomes 1 to 3, descriptive for outcomes
4 to 6, retrospective for outcome 7, whose runs were finished before the design. The design lists
what was known: the reused values, most EdNet values and three Junyi seeds. While the code was
checked, before its commit, the outcome 7 contrasts of 6 of the 9 pairs were printed; no rule was
changed after that. Runs: 106 GPU runs in 34 jobs (2 reuse checks and 104 new runs), 2026-12-23 to
2026-12-24, one v100-sxm2 per job; each run's log ends with run_exit=0. The reuse check passed
before the grid was submitted. The report was written in CPU job 12887681, 2026-12-24, COMPLETED 0:0
in sacct.

Files (md5): docs/paperE_dropout_matched_design.md d0f0bfa76f787014fc18d79af4971bd3,
analysis/paperE_cross_task.py 52254a17cb8aeca8c0b2d37900a42ec6, tests/test_paperE_cross_task.py
d2952a7baa204789e419c799a336f7fc, slurm/generators/gen_paperE_dropout_grid.sh
e42b9955b28d1b6aaf6bfcaa9a17da6d, scripts/downstream_edubert_det.py
a3590ea0f75a23b797d81b51b6ba4f37, scripts/downstream_edubert.py c0c5e229037a045ae1e056510f204923,
analysis/paperE_dropout_det.py ab37637a65812a0a25e8ac907dfa756c, analysis/section5_rerun.py
d8f5812405770915c1bfc90806d3376f, analysis/intervals.py 967f98569941d0c66223244dd6698543, report
paperE_cross_task.md 8e9ccb559bb7cb1d9196611e25c8e336.

Recorded lines this concerns, quoted (section in brackets):

- (8) "ASSIST2017 in-domain pretraining is WORSE than scratch at every clean K, not merely unhelpful."
- (8) "Junyi is clean with in-domain best: +0.0371 [+0.0335,+0.0440] at K=5 and +0.0389 [+0.0326,+0.0428] at K=10, both 3/3."
- (8) "EdNet is mostly inconclusive at 8 seeds; only two of six cells clear"
- (8.2) "indomain k10 (n=7 paired): mean +0.0750, per-seed range -0.094 to +0.201 - high variance, NO claim."
- (2.2) "THE SCALE ORDERING OF 2.1 DOES NOT CARRY TO THIS TASK."

Report by analysis/paperE_cross_task.py, headings lowered, the title to ####:

#### Paper E: matched dropout grid and cross-task consistency

Stage all. New runs: 106 in dropgrid_logs, one finished log each, with the line `deterministic=True cublas=:4096:8`, a V100-SXM2 GPU and exactly the arguments of the design. Reused runs: 56 in dropdet_logs, test AUCs equal to the per-seed tables of RESULTS.md 15.13.

Settings: metric test AUC (4 dp log banners); primary seeds 42, 1, 2, 3, 4, 5, EdNet also 6, 7; 20000 bootstrap resamples over seeds, seed 0, equal-tail 95%. Inputs: RESULTS.md 242867eaefbeb209a092d580666848d1, analysis/intervals.py 967f98569941d0c66223244dd6698543, analysis/paperE_dropout_det.py ab37637a65812a0a25e8ac907dfa756c, analysis/section5_rerun.py d8f5812405770915c1bfc90806d3376f, scripts/downstream_edubert.py c0c5e229037a045ae1e056510f204923, scripts/downstream_edubert_det.py a3590ea0f75a23b797d81b51b6ba4f37, src/models/edubert.py 3c3f4ea6f150a642f3d4557499585b3b, src/data/dataset.py 5ce5e5f6bf3b95a7c0cd6f3d12ea7daa, src/eval/metrics.py 96cb03f51327c33d2afb8965c8f714bd, src/estimators/features.py a3f9c3d09388dee858712e5b93605484, src/utils.py 3b844382de8b06fd4d4c7fa006b37f82, assist2017/sequences.npz 0006239d1f187ebaccfee00f6329ae2e, assist2017/splits.json 9868cd385233334a521209428434c105, assist2017/dropout_labels.json 818fb85ca429e396c065d30bace9f7b7, ednet/sequences.npz 8940a5e000c447179f4c73d4e9069dd6, ednet/splits.json f6f76ac0cc6e05b57318d6947707b8bb, ednet/dropout_labels.json 0edf72be3f86bcb8f87bdbf0c27429d6, junyi/sequences.npz e9024e20c1885f5fed75aaabb0d311ab, junyi/splits.json 53f5374a399eb9369af2350acff7779a, junyi/dropout_labels.json 62e6bc5b93a033fd5f551570accb5240, edubert_assist2017_pretrain_full_encoder.pt e44d549fe95b71a49607f77808796286, edubert_ednet_pretrain_full_encoder.pt aa1f3f581b7a37c689f742fc9cc99e44, edubert_junyi_pretrain_full_encoder.pt df122098183e4ab48963872d9b2a1a54.

GPU time of the completed new runs: 217278 seconds.

No failed or killed run.

#### Reuse check

| run | new test AUC | 15.13 test AUC | val_AUC lines identical | seconds | result |
|---|---|---|---|---|---|
| det_indomain_dropout_k5_seed42 | 0.6520 | 0.6520 | 30 of 30 | 75 | identical |
| det_drop_ednet_fromjunyi_k10_n3000_seed2 | 0.7214 | 0.7214 | 15 of 15 | 4203 | identical |

- Reuse check: pass, both runs identical; the 15.13 runs are reused.

#### Outcome 1: dropout gain, condition minus scratch by seed (primary, 6 seeds)

| pair | K | mean | 95% interval | seeds positive | reading |
|---|---|---|---|---|---|
| ednet to assist2017 | 5 | -0.0251 | [-0.0615, +0.0109] | 2 of 6 | spans zero (inconclusive) |
| ednet to assist2017 | 10 | -0.0100 | [-0.0303, +0.0069] | 3 of 6 | spans zero (inconclusive) |
| junyi to assist2017 | 5 | -0.0082 | [-0.0227, +0.0068] | 2 of 6 | spans zero (inconclusive) |
| junyi to assist2017 | 10 | -0.0345 | [-0.0548, -0.0203] | 0 of 6 | wholly below zero |
| assist2017 to assist2017 (in-domain) | 5 | -0.0333 | [-0.0430, -0.0243] | 0 of 6 | wholly below zero |
| assist2017 to assist2017 (in-domain) | 10 | -0.0264 | [-0.0455, -0.0048] | 1 of 6 | wholly below zero |
| ednet to ednet (in-domain) | 5 | +0.0568 | [-0.0104, +0.1265] | 3 of 6 | spans zero (inconclusive) |
| ednet to ednet (in-domain) | 10 | +0.1367 | [+0.0569, +0.1985] | 5 of 6 | wholly above zero |
| junyi to ednet | 5 | -0.0066 | [-0.0965, +0.0865] | 3 of 6 | spans zero (inconclusive) |
| junyi to ednet | 10 | +0.1052 | [+0.0547, +0.1496] | 6 of 6 | wholly above zero |
| assist2017 to ednet | 5 | -0.0605 | [-0.1322, +0.0114] | 1 of 6 | spans zero (inconclusive) |
| assist2017 to ednet | 10 | +0.0579 | [-0.0090, +0.1347] | 4 of 6 | spans zero (inconclusive) |
| ednet to junyi | 5 | -0.0016 | [-0.0159, +0.0108] | 3 of 6 | spans zero (inconclusive) |
| ednet to junyi | 10 | +0.0115 | [+0.0050, +0.0181] | 5 of 6 | wholly above zero |
| junyi to junyi (in-domain) | 5 | +0.0345 | [+0.0309, +0.0387] | 6 of 6 | wholly above zero |
| junyi to junyi (in-domain) | 10 | +0.0398 | [+0.0343, +0.0448] | 6 of 6 | wholly above zero |
| assist2017 to junyi | 5 | +0.0019 | [-0.0018, +0.0046] | 5 of 6 | spans zero (inconclusive) |
| assist2017 to junyi | 10 | +0.0093 | [+0.0059, +0.0125] | 6 of 6 | wholly above zero |

- Outcome 1: of 18 contrasts, 6 wholly above zero, 3 wholly below, 9 inconclusive, 0 not read.
- Strict count (interval excludes zero and all seeds share the sign): 6 of 18.

Secondary, EdNet on its eight seeds:

| pair | K | mean | 95% interval | seeds positive | reading |
|---|---|---|---|---|---|
| ednet to ednet (in-domain) | 5 | +0.0898 | [+0.0215, +0.1593] | 5 of 8 | wholly above zero |
| ednet to ednet (in-domain) | 10 | +0.0796 | [-0.0115, +0.1645] | 5 of 8 | spans zero (inconclusive) |
| junyi to ednet | 5 | +0.0157 | [-0.0621, +0.0936] | 5 of 8 | spans zero (inconclusive) |
| junyi to ednet | 10 | +0.0952 | [+0.0570, +0.1315] | 8 of 8 | wholly above zero |
| assist2017 to ednet | 5 | -0.0440 | [-0.1043, +0.0114] | 2 of 8 | spans zero (inconclusive) |
| assist2017 to ednet | 10 | +0.0243 | [-0.0409, +0.0978] | 4 of 8 | spans zero (inconclusive) |

#### Outcome 2: cross-task consistency

| pair | KT | next-skill (macro-OVR AUC) | dropout K = 5 | dropout K = 10 | dropout | reading |
|---|---|---|---|---|---|---|
| ednet to assist2017 | + | + | 0 | 0 | 0 | not settled |
| junyi to assist2017 | + | + | 0 | - | 0 | not settled |
| assist2017 to assist2017 (in-domain) | + | + | - | - | - | opposite |
| ednet to ednet (in-domain) | + | + | 0 | + | 0 | not settled |
| junyi to ednet | + | + | 0 | + | 0 | not settled |
| assist2017 to ednet | 0 | + | 0 | 0 | 0 | not settled |
| ednet to junyi | + | + | 0 | + | 0 | not settled |
| junyi to junyi (in-domain) | + | + | + | + | + | same direction |
| assist2017 to junyi | - | + | 0 | + | 0 | opposite |

- Of 9 pairs: 1 same direction, 2 opposite, 6 not settled.

#### Outcome 3: source scale on dropout, larger minus smaller foreign source by seed

| target | larger - smaller | K | mean | 95% interval | seeds positive | KT order |
|---|---|---|---|---|---|---|
| assist2017 | ednet - junyi | 5 | -0.0170 | [-0.0399, +0.0048] | 2 of 6 | inconclusive |
| assist2017 | ednet - junyi | 10 | +0.0245 | [-0.0021, +0.0541] | 4 of 6 | inconclusive |
| ednet | junyi - assist2017 | 5 | +0.0540 | [+0.0013, +0.1072] | 4 of 6 | carries |
| ednet | junyi - assist2017 | 10 | +0.0472 | [-0.0552, +0.1345] | 4 of 6 | inconclusive |
| junyi | ednet - assist2017 | 5 | -0.0035 | [-0.0173, +0.0075] | 2 of 6 | inconclusive |
| junyi | ednet - assist2017 | 10 | +0.0023 | [-0.0036, +0.0084] | 3 of 6 | inconclusive |

#### Outcome 4: source order by mean gain (descriptive)

| target | KT | next-skill | dropout K = 5 | dropout K = 10 |
|---|---|---|---|---|
| assist2017 | ednet > assist2017 > junyi | junyi > assist2017 > ednet | junyi > ednet > assist2017 | ednet > assist2017 > junyi |
| ednet | ednet > junyi > assist2017 | ednet > junyi > assist2017 | ednet > junyi > assist2017 | ednet > junyi > assist2017 |
| junyi | ednet > junyi > assist2017 | junyi > assist2017 > ednet | junyi > assist2017 > ednet | junyi > ednet > assist2017 |

Source pairs (of 3) ordered the same way by two columns (a tie counts as not the same):

| target | KT / next-skill | KT / dropout K = 5 | KT / dropout K = 10 | next-skill / dropout K = 5 | next-skill / dropout K = 10 | dropout K = 5 / dropout K = 10 |
|---|---|---|---|---|---|---|
| assist2017 | 0 | 1 | 3 | 2 | 0 | 1 |
| ednet | 3 | 3 | 3 | 3 | 3 | 3 |
| junyi | 1 | 1 | 2 | 3 | 2 | 2 |

#### Outcome 5: failed training (at or below 0.5200; descriptive, runs stay in every outcome)

| target | K | condition | test AUC | best validation AUC | runs |
|---|---|---|---|---|---|
| assist2017 | 5 | scratch | 0 | 0 | 6 |
| assist2017 | 5 | ednet | 0 | 0 | 6 |
| assist2017 | 5 | junyi | 0 | 0 | 6 |
| assist2017 | 5 | indomain | 0 | 0 | 6 |
| assist2017 | 10 | scratch | 0 | 0 | 6 |
| assist2017 | 10 | ednet | 0 | 0 | 6 |
| assist2017 | 10 | junyi | 0 | 0 | 6 |
| assist2017 | 10 | indomain | 0 | 0 | 6 |
| ednet | 5 | scratch | 2 (seed 6, 7) | 2 (seed 6, 7) | 8 |
| ednet | 5 | indomain | 1 (seed 4) | 1 (seed 4) | 8 |
| ednet | 5 | fromjunyi | 2 (seed 1, 3) | 3 (seed 1, 3, 6) | 8 |
| ednet | 5 | fromassist | 4 (seed 42, 1, 5, 7) | 2 (seed 42, 5) | 8 |
| ednet | 10 | scratch | 2 (seed 1, 3) | 1 (seed 1) | 8 |
| ednet | 10 | indomain | 0 | 0 | 8 |
| ednet | 10 | fromjunyi | 0 | 0 | 8 |
| ednet | 10 | fromassist | 2 (seed 3, 7) | 2 (seed 3, 7) | 8 |
| junyi | 5 | scratch | 0 | 0 | 6 |
| junyi | 5 | fromednet | 0 | 0 | 6 |
| junyi | 5 | indomain | 0 | 0 | 6 |
| junyi | 5 | fromassist | 0 | 0 | 6 |
| junyi | 10 | scratch | 0 | 0 | 6 |
| junyi | 10 | fromednet | 0 | 0 | 6 |
| junyi | 10 | indomain | 0 | 0 | 6 |
| junyi | 10 | fromassist | 0 | 0 | 6 |

#### Outcome 6: Junyi, new minus recorded test AUC at the same seed (descriptive)

| K | condition | s42 | s1 | s2 |
|---|---|---|---|---|
| 5 | scratch | +0.0000 | +0.0000 | +0.0000 |
| 5 | fromednet | +0.0000 | +0.0000 | +0.0000 |
| 5 | indomain | +0.0000 | +0.0000 | +0.0000 |
| 5 | fromassist | +0.0000 | +0.0000 | +0.0000 |
| 10 | scratch | +0.0000 | +0.0000 | +0.0000 |
| 10 | fromednet | +0.0000 | +0.0000 | +0.0000 |
| 10 | indomain | +0.0000 | +0.0000 | +0.0000 |
| 10 | fromassist | +0.0000 | +0.0000 | +0.0000 |

- Equal at 4 dp: 24 of 24; largest absolute difference 0.0000.

#### Outcome 7: next-skill at N = 3000 on top-1 and macro-top-1 (retrospective, existing runs)

| metric | pair | mean | 95% interval | seeds positive | reading |
|---|---|---|---|---|---|
| top-1 | ednet to assist2017 | +0.0104 | [+0.0098, +0.0111] | 6 of 6 | wholly above zero |
| top-1 | junyi to assist2017 | +0.0119 | [+0.0113, +0.0126] | 6 of 6 | wholly above zero |
| top-1 | assist2017 to assist2017 (in-domain) | +0.0101 | [+0.0095, +0.0107] | 6 of 6 | wholly above zero |
| top-1 | ednet to ednet (in-domain) | +0.0192 | [+0.0187, +0.0196] | 6 of 6 | wholly above zero |
| top-1 | junyi to ednet | +0.0053 | [+0.0046, +0.0060] | 6 of 6 | wholly above zero |
| top-1 | assist2017 to ednet | +0.0022 | [+0.0017, +0.0028] | 6 of 6 | wholly above zero |
| top-1 | ednet to junyi | -0.0083 | [-0.0099, -0.0072] | 0 of 6 | wholly below zero |
| top-1 | junyi to junyi (in-domain) | -0.0013 | [-0.0021, -0.0003] | 1 of 6 | wholly below zero |
| top-1 | assist2017 to junyi | -0.0063 | [-0.0085, -0.0048] | 0 of 6 | wholly below zero |
| macro-top-1 | ednet to assist2017 | +0.0141 | [+0.0093, +0.0208] | 6 of 6 | wholly above zero |
| macro-top-1 | junyi to assist2017 | +0.0253 | [+0.0211, +0.0301] | 6 of 6 | wholly above zero |
| macro-top-1 | assist2017 to assist2017 (in-domain) | +0.0182 | [+0.0156, +0.0218] | 6 of 6 | wholly above zero |
| macro-top-1 | ednet to ednet (in-domain) | +0.0151 | [+0.0141, +0.0161] | 6 of 6 | wholly above zero |
| macro-top-1 | junyi to ednet | +0.0031 | [+0.0010, +0.0051] | 5 of 6 | wholly above zero |
| macro-top-1 | assist2017 to ednet | -0.0005 | [-0.0017, +0.0014] | 1 of 6 | spans zero (inconclusive) |
| macro-top-1 | ednet to junyi | +0.0001 | [-0.0041, +0.0056] | 2 of 6 | spans zero (inconclusive) |
| macro-top-1 | junyi to junyi (in-domain) | +0.0090 | [+0.0035, +0.0140] | 5 of 6 | wholly above zero |
| macro-top-1 | assist2017 to junyi | +0.0039 | [-0.0009, +0.0087] | 4 of 6 | spans zero (inconclusive) |

#### Outcome 7, cross-task consistency with next-skill read on macro-top-1

| pair | KT | next-skill (macro-top-1) | dropout K = 5 | dropout K = 10 | dropout | reading |
|---|---|---|---|---|---|---|
| ednet to assist2017 | + | + | 0 | 0 | 0 | not settled |
| junyi to assist2017 | + | + | 0 | - | 0 | not settled |
| assist2017 to assist2017 (in-domain) | + | + | - | - | - | opposite |
| ednet to ednet (in-domain) | + | + | 0 | + | 0 | not settled |
| junyi to ednet | + | + | 0 | + | 0 | not settled |
| assist2017 to ednet | 0 | 0 | 0 | 0 | 0 | not settled |
| ednet to junyi | + | 0 | 0 | + | 0 | not settled |
| junyi to junyi (in-domain) | + | + | + | + | + | same direction |
| assist2017 to junyi | - | 0 | 0 | + | 0 | not settled |

- Of 9 pairs: 1 same direction, 1 opposite, 7 not settled.

#### Per-seed test AUC

Values marked * are reused from 15.13.

| target | K | condition | s42 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | mean of 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| assist2017 | 5 | scratch | 0.6784* | 0.7164* | 0.7407* | 0.7341 | 0.6683 | 0.7231 | n/a | n/a | 0.7102 |
| assist2017 | 5 | ednet | 0.7064* | 0.6373* | 0.6975* | 0.6539 | 0.6972 | 0.7179 | n/a | n/a | 0.6850 |
| assist2017 | 5 | junyi | 0.6939* | 0.6874* | 0.7159* | 0.7108 | 0.6862 | 0.7179 | n/a | n/a | 0.7020 |
| assist2017 | 5 | indomain | 0.6520* | 0.6841* | 0.6866* | 0.6990 | 0.6530 | 0.6864 | n/a | n/a | 0.6769 |
| assist2017 | 10 | scratch | 0.7256* | 0.7241* | 0.7133* | 0.7118 | 0.6898 | 0.7261 | n/a | n/a | 0.7151 |
| assist2017 | 10 | ednet | 0.7002* | 0.7174* | 0.7257* | 0.6577 | 0.7007 | 0.7289 | n/a | n/a | 0.7051 |
| assist2017 | 10 | junyi | 0.7080* | 0.7034* | 0.6970* | 0.6774 | 0.6090 | 0.6889 | n/a | n/a | 0.6806 |
| assist2017 | 10 | indomain | 0.6834* | 0.6644* | 0.6783* | 0.7297 | 0.6557 | 0.7211 | n/a | n/a | 0.6888 |
| ednet | 5 | scratch | 0.7029* | 0.6623* | 0.5238* | 0.6342* | 0.5285* | 0.5275* | 0.5185* | 0.5196* | 0.5965 |
| ednet | 5 | indomain | 0.6834* | 0.6949* | 0.6970* | 0.6118* | 0.5172* | 0.7156* | 0.7110* | 0.7047* | 0.6533 |
| ednet | 5 | fromjunyi | 0.6666 | 0.5077 | 0.7025 | 0.5128 | 0.6132 | 0.5371 | 0.5230 | 0.6797 | 0.5900 |
| ednet | 5 | fromassist | 0.5122 | 0.5164 | 0.6053 | 0.5480 | 0.5218 | 0.5123 | 0.5364 | 0.5130 | 0.5360 |
| ednet | 10 | scratch | 0.5378* | 0.5124* | 0.7183* | 0.5180* | 0.5977* | 0.5264* | 0.6752* | 0.6348* | 0.5684 |
| ednet | 10 | indomain | 0.7261 | 0.7368 | 0.6735 | 0.6817 | 0.6852 | 0.7273 | 0.5861 | 0.5405 | 0.7051 |
| ednet | 10 | fromjunyi | 0.6867* | 0.6459* | 0.7214* | 0.6846* | 0.7311* | 0.5719* | 0.7302* | 0.7106* | 0.6736 |
| ednet | 10 | fromassist | 0.5463 | 0.5229 | 0.6912 | 0.5043 | 0.7460 | 0.7475 | 0.6456 | 0.5114 | 0.6264 |
| junyi | 5 | scratch | 0.5788 | 0.5661 | 0.5676 | 0.5750 | 0.5911 | 0.5755 | n/a | n/a | 0.5757 |
| junyi | 5 | fromednet | 0.5461 | 0.5795 | 0.5862 | 0.5686 | 0.5838 | 0.5802 | n/a | n/a | 0.5741 |
| junyi | 5 | indomain | 0.6228 | 0.5998 | 0.6011 | 0.6116 | 0.6204 | 0.6051 | n/a | n/a | 0.6101 |
| junyi | 5 | fromassist | 0.5813 | 0.5692 | 0.5734 | 0.5764 | 0.5842 | 0.5808 | n/a | n/a | 0.5776 |
| junyi | 10 | scratch | 0.5933 | 0.5674 | 0.5812 | 0.5732 | 0.5809 | 0.5925 | n/a | n/a | 0.5814 |
| junyi | 10 | fromednet | 0.5998 | 0.5922 | 0.5886 | 0.5904 | 0.5948 | 0.5919 | n/a | n/a | 0.5930 |
| junyi | 10 | indomain | 0.6259 | 0.6087 | 0.6240 | 0.6170 | 0.6293 | 0.6222 | n/a | n/a | 0.6212 |
| junyi | 10 | fromassist | 0.5999 | 0.5770 | 0.5833 | 0.5867 | 0.5952 | 0.6020 | n/a | n/a | 0.5907 |

Definitions. A gain is the test AUC of the pretrained condition minus scratch at the same seed. The
sign of a pair on dropout is + or - only when K = 5 and K = 10 both have it, else 0; KT and
next-skill signs are read from the intervals printed in 2.1 and 2.2. "Same direction" needs three +
or three -, "opposite" needs one + and one -, the rest is "not settled" (design, outcome 2).
Interval: analysis/intervals.py boot_ci over seeds. Against section 8. In-domain pretraining stays
below scratch on ASSIST2017 at K = 5 and 10 with six seeds (0 of 6 and 1 of 6 positive; 15.13 had 0
of 3 at both). The in-domain gain on Junyi stays above zero at both K with six seeds. On EdNet the
in-domain reading depends on the seeds: on the six primary seeds it spans zero at K = 5 and is above
zero at K = 10, on all eight it is above zero at K = 5 and spans zero at K = 10; on eight seeds the
two cells that clear are the two of section 8. The outcome 5 table counts 13 of the 64 EdNet runs
with test AUC at or below 0.5200 and none on the other two targets. By best validation AUC it counts
11. A failed scratch run inflates the gain at its seed: at K = 10 these are seeds 1 and 3, inside
the primary six, and at K = 5 seeds 6 and 7, the only two seeds added when the in-domain interval
moves from spanning zero to above zero. In the one outcome 3 cell where the KT order carries, 5 of
the 12 pretrained runs are at or below 0.5200. Outcome 6 repeats 24 recorded Junyi runs that had no
determinism flags, and all are equal at 4 dp. Post hoc, not a design outcome: of the 31 values that
the 8.2 table holds for the four EdNet cells rerun here, 25 are equal; the other six are fromassist
K = 5 seeds 3 and 5, fromassist K = 10 seeds 4, 5 and 7, and indomain K = 10 seed 1, with absolute
differences from 0.0093 to 0.1630; five of the six (all but fromassist K = 5 seed 3) are not among
the disagreeing copies listed in 8.2. Known in advance (design): two of the 18 contrasts (EdNet
in-domain K = 5 and Junyi to EdNet K = 10, reused runs) and the readings of two of the 9 pairs
(ASSIST2017 to Junyi, opposite; EdNet in-domain, not settled) were fixed by recorded values before
the runs and are not new evidence. Also post hoc: with next-skill read on top-1, which the design
does not do, the rule of outcome 2 gives 0 pairs in the same direction, 3 opposite and 6 not
settled. Limits (design): 18 intervals without a multiplicity correction on six seeds, hence the
strict count. The nine pairs share targets and sources, so no test is run on the counts. Needing two
intervals makes a 0 more likely on dropout than on the other tasks. The cohorts differ: dropout
trains on the full training split, KT and next-skill on 3,000 learners on EdNet and Junyi.
Attention, input length, batch size, epochs, the checkpoint rule and determinism differ as well, so
a sign difference cannot be assigned to the task itself. The dropout label is the bottom quartile of
total interactions (15.15). Nothing here explains a negative gain or a failed run. Four other
datasets have no dropout or next-skill runs. Sections 2 and 8 are not edited. Claims and framing for
Paper E are Prof. Hazra's.

_Read: on six matched seeds, 6 of 18 dropout gains are wholly above zero, 3 wholly below and 9
inconclusive; in 6 of 18 the interval excludes zero and all seeds agree in sign. In-domain
pretraining raises dropout AUC on Junyi (+0.0345 [+0.0309, +0.0387] at K = 5 and +0.0398 [+0.0343,
+0.0448] at K = 10, 6 of 6 each) and lowers it on ASSIST2017 (-0.0333 [-0.0430, -0.0243], 0 of 6,
and -0.0264 [-0.0455, -0.0048], 1 of 6). By the design's rule the three tasks agree in direction for
1 of 9 target and source pairs (Junyi in-domain), are opposite for 2 and are not settled for 6. The
two opposite pairs are ASSIST2017 in-domain, above zero on KT and next-skill and below zero on
dropout, and ASSIST2017 to Junyi, below zero on KT and above zero on next-skill; the second becomes
not settled when next-skill is read on macro-top-1 (1 opposite, 7 not settled). The one agreement
holds on macro-OVR AUC and macro-top-1 but not on top-1, where the Junyi in-domain next-skill gain
is wholly below zero (-0.0013 [-0.0021, -0.0003], 1 of 6). The readings of ASSIST2017 to Junyi and
of EdNet in-domain were fixed by recorded values before the runs. In all 6 pairs that are not
settled the dropout sign is 0. The KT source order carries to dropout in 1 of 6 cells (EdNet target,
K = 5, +0.0540 [+0.0013, +0.1072], 4 of 6), is reversed in 0 and is inconclusive in 5. Runs with
test AUC at or below 0.5200 occur on EdNet only, in 6 of its 8 cells, so the EdNet gains are read
with the outcome 5 table beside them. The tasks also differ in cohort and settings, so a difference
in sign is not evidence about the task alone._

### 15.23 Text corrections from a second read: sections 3.3, 8.1, 9 and 11

Task: on 2026-12-26 the italic readings of this file, with the text around them, were read against
each other and against the tables they rest on. The items below are sentences that recorded lines of
this file contradict or limit and that no earlier correction names; the read is not a proof that no
other is left. Evidence class: post hoc text corrections; no run, no new analysis and no change to a
recorded value. The sections themselves are not edited; each item quotes the sentence and names the
sections whose recorded lines decide it.

Corrections:

- (3.3) "Every gain below is far larger than that drift." The gains are above the sentence, not
  below, and it does not hold for top-1 at N=1000: the gains +0.0111, +0.0120 and +0.0137 are 1.1,
  1.2 and 1.4 times the largest rerun difference, 0.0101. It holds at N=25 (+0.0327 and above), and
  against the median difference, 0.0008 (15.4 PO-3), it holds for every gain. The 0.0101 is the
  largest over all 24 cells; the four N=1000 top-1 means printed in 3.1 and 3.3 differ by 0.0006 or
  less, so the N=1000 gains themselves are not in question.
- (8.1) "KT n3000 runs duplicated the same way differ by at most 0.0024." This is not a bound on
  duplicated KT n3000 runs: the 24 duplicated runs of the 1,366 row of section 11, also n3000,
  differ by up to 0.0699 (W&B full precision, 15.8 PO-11). That row is a recorded failure mode, so
  0.0699 is not typical of other KT reruns. Which runs gave 0.0024 is not recorded in this file.
- (11) "the largest effect anywhere in this file is +0.0261." +0.0261 is the largest gain of the
  three-target KT table of 2.1, not of the file. Larger ones include the KT gain of Junyi on Algebra
  2005 (+0.0369, 12.1) and, on next-skill at N=25, +0.0922 top-1 (3.2) and +0.1803 macro-top-1
  (3.3). The point made there stands for these KT gains: the largest duplicate difference of the
  1,366 row, 0.0699, is above both.
- (11) "Below ~15,000 pretraining students EdNet-as-source does not help and on junyi actively
  hurts;" True for the ladder's fixed 10 pretraining epochs. With updates matched to the 49,153 rung
  (11.1), EdNet helps on assist2017 at 5,000 students (+0.0148 [+0.0143, +0.0152], 6/6) and at
  15,000 (+0.0177 [+0.0175, +0.0179], 6/6). On junyi it no longer hurts, but at 5,000 it still does
  not help (-0.0002 [-0.0010, +0.0004], 4/6), and at 15,000 it gives +0.0008 [+0.0000, +0.0015]
  (5/6). The 2026-10-09 correction in section 11 names the size sentence, point (a) and the sign
  flip, not this clause.
- (9) "LODO cross-dataset prediction does not generalize at n=6 (overparameterized)." The
  leave-one-dataset-out analysis has 7 folds, one per dataset (section 5). The reading, that it does
  not generalize, is unchanged; section 5 reports single-feature rules only, so "overparameterized"
  no longer applies.
- (head) "_Auto-generated by `collect_all_results.py`. Every number below is parsed from a logged
  run or transcribed from a prior verified analysis" Sections 0 to 9 are the generated base, since
  changed by patchers in places (section 1 is no longer regenerated). Sections 3.1, 8.1 and 10 were
  added by direct commits and the other added sections by the patchers in tools/patches/. The
  heading of section 15 describes 15.1 to 15.8; from 15.9 on it also holds later corrections,
  follow-ups and experiments.

_Read: five sentences of sections 3.3, 8.1, 9 and 11 say more than the tables of this file support,
or give a wrong count, and the header describes the generated base only. No recorded value or
interval changes. Two matter most for a reader, both in section 11: +0.0261 is the largest gain of
table 2.1, not of the file, and the statement that EdNet does not help below about 15,000 students
fails on assist2017 once updates are matched (+0.0148 [+0.0143, +0.0152] with 5,000 students); on
junyi at 5,000 it still does not help._

### 15.25 Source check for the values of 15.4, PO-8 (sections 1, 6, 7, 8.2 and 11)

Task: 15.4, PO-8 marks a list of printed values as unsupported because the cross-check of 2026-12-08
found "no log, output or pinned input" that holds them. On 2026-12-26 two files behind the section 7
values were found on the cluster, and every other value of the list was traced again; on 2026-12-27
the logs that hold the loss 4.5344 were read there. Evidence class: post hoc.
analysis/po8_sources.py recomputes from recorded files and tables what can be recomputed, stops
unless it reproduces the section 1, 2.1 and 11 values it overlaps, and changes no rule and no
recorded value. The earlier sections are not edited. Where the record does not define a value, the
definition is inferred from the match and marked so; a match is weaker evidence than a source.

Files (md5): analysis/po8_sources.py 3e18ca39b9c6b6d68410dd20652b05ea, tests/test_po8_sources.py
49088a44b66ac0857159ccabb90c2292, report po8_sources.md 4770f72ae3eebc3cf757473bbb5b9631, written to
benchmark_final/ on the cluster.

Corrections to 15.4, PO-8:

- (7) "confound persisted r=+0.87"; (7) "raw rho=-0.68 is a vocab-size artifact"; (7) "clean
  coherence-vs-probe-gain rho=-0.32 n.s.": Source found: the two outputs of
  scripts/analyze_skill_embeddings.py, raw and restricted to the 100 most frequent skills, in the
  git-ignored folders embedding_analysis/ and embedding_analysis_matched/ on the cluster. The values
  below use their co-occurring pairs. r=+0.87 is the Pearson correlation of the top-100 coherence
  with the number of skills, +0.8657; analysis/make_appendix_tables.py (commit dfaee1d, removed in
  3032547) computed that quantity. rho=-0.68 and rho=-0.32 are the Spearman correlations of the raw
  coherence with the probe accuracy, -0.6786 (exact permutation p = 0.1095), and with the probe
  gain, -0.3214 (p = 0.4976), of section 6 (inferred). "Clean" therefore does not seem to mean the
  top-100 file, where the two are -0.8214 (p = 0.0341) and -0.4643 (p = 0.3024); these are four
  tests on seven datasets, without a correction. The regimes separate on the raw file and overlap on
  the top-100 file, as section 7 says. The top-100 coherence still tracks the number of skills, so
  these files neither confirm nor refute the reading of sections 7 and 9 that the link with probe
  accuracy is a vocabulary-size artifact.
- (11) "confound r -0.83 (section 5)": Section 5 records no such value. The Pearson correlation of
  log(students) with log(pps) over the seven datasets of 0.1 is -0.8299 (inferred).
- (11) "Spearman -0.83 on both targets": Matched, -0.8286 on both targets, by the draw-42 encoders
  of the six sizes (inferred). This includes the 1,366 rung, which section 11 says is never a point
  estimate; on the other five sizes it is -1.0000 on both targets.
- (11) "with 50.6% of the total loss improvement (4.5344 to 3.6959) buying a transfer change of
  -0.0001 to -0.0004": 50.6% is arithmetic on the losses of the ladder; the one that PO-8 marks,
  4.5344, has a source (next item). -0.0001 and -0.0004 do not seem to be changes: they match the
  assist2017 gains of draw 42 at 1,366 and at 15,000 students, taken as differences of means rounded
  to 4 dp (inferred); at full precision the first is -0.00003. The change between the two sizes is
  -0.0004 on assist2017 and -0.0003 on junyi, for draw 42 only and with the 1,366 rung in it.
- (11) "Its loss of 4.5344 is recorded from the terminal session.": Source found:
  scripts/pretrain_edubert.py stores the loss in the encoder checkpoint, and
  scripts/finetune_edubert.py prints it when it loads the encoder. The logs of the 12 transfer runs
  of this encoder (campaign S11 in executions.tsv) all print epoch 10, mlm 4.5344; they are listed
  after the report. For this section the checkpoint was not opened, and encoder_configs.tsv, to
  which analysis/dump_encoder_configs.py writes the stored loss of each encoder, was not read. The
  pretraining run still has no job log and no W&B run, as section 11 says.
- (8.2) "indomain k10 seed42 = 0.7261 recovered from the W&B run output.log": Reproduced: the new
  run of this cell in 15.22 gives 0.7261. Of the 7 seeds that 8.2 records for the cell, 6 equal
  their new run; seed 1 does not. The W&B output.log was not read again.
- (1) "reproduce here to within 0.0009": Source found: the table is in the RESULTS.md of the commits
  before bb02ac7 (2026-09-07), and its runs are in executions.tsv (campaign W8). It has 3 seeds for
  DKT and AKT but 6 for scratch, so there are no 3-seed scratch cells to find. The largest
  difference is 0.00085. The agreement says less than it seems to: the scratch cells are the runs of
  section 1 themselves, and the 24 DKT and AKT runs at seeds 42, 1 and 2 give the same value in both
  campaigns, so the differences come from the three added seeds.
- (6) "pooled r=0.26": Not reproduced at full precision: the Pearson correlation of probe gain with
  KT gain over the 9 pairs is +0.2540 on the 3-seed KT runs and +0.2710 on the 6-seed runs. With the
  3-seed KT gains first rounded to 3 dp it is +0.2600, but the record does not say that this was
  done, and it is one match among several variants tried. Section 6 already says never to report a
  pooled r.
- (15) "and values with no surviving source"; (15.4) "and values with no surviving source"; (15.5)
  "and the values of 15.4, PO-8 have no surviving source": After this section, r=+0.87, the loss
  4.5344 with the 50.6%, and the section 1 cells have a source; 0.7261 is reproduced by a new run;
  the two rho values of section 7, both -0.83 values and the "-0.0001 to -0.0004" are only matched
  by an inferred definition; the pooled r is not reproduced at full precision. The section 7 values
  trace to files and the loss 4.5344 to the logs of other runs (its pretraining run has no W&B run),
  so they stay exceptions to the W&B line of section 0.

Report by analysis/po8_sources.py, its title replaced by this heading and its headings
lowered two levels:

Evidence class: post hoc recomputation from recorded files and tables; no run and no change to a recorded value.

Inputs (md5): embedding_analysis/coherence_results.json 7dea204c1544e18f28cf0a03f1db949a, embedding_analysis_matched/coherence_results.json c1aacae6d589018604e4159813317439, benchmark_final/executions.tsv 92a3e5250b50727f911fe6f09d4b225b; sections of RESULTS.md: 0.1 683f04b403a1390de2f6a594fec3de79, 1 6cbefe62839a6584fd0fe22184804b29, 2.1 38b7d6c369daced45af1b841f744bac0, 6 bb604112198cb8eadabbfd72225b66e1, 8.2 217c539008c401da79848722179e2d33, 11 653fe9217873cd5723f24a6aac26f52e, 15.22 4d3f5c46cf6560d7125aec7b46366add.

#### 1. Section 7, embedding geometry

| dataset | regime | skills | coherence, raw | coherence, top-100 skills | probe accuracy | probe gain |
|---|---|---|---|---|---|---|
| assist2017 | skill | 102 | -0.0140 | -0.0136 | 0.1416 | +0.0050 |
| ednet | corr | 142 | +0.0341 | +0.0471 | 0.1437 | +0.0143 |
| junyi | corr | 1326 | +0.0482 | +0.1155 | 0.0209 | +0.0044 |
| algebra2005 | skill | 109 | -0.0233 | -0.0267 | 0.1729 | +0.0282 |
| bridge2006 | skill | 492 | +0.0055 | +0.0131 | 0.1368 | +0.0314 |
| assist2009 | skill | 123 | -0.0133 | +0.0007 | 0.1629 | +0.0389 |
| algebra2006 | skill | 484 | -0.0008 | +0.0497 | 0.1081 | +0.0111 |

| coherence | pairs | Pearson with skills | Spearman with skills | Spearman with probe accuracy | Spearman with probe gain |
|---|---|---|---|---|---|
| raw | co-occurring | +0.7181 | +0.8571 | -0.6786 | -0.3214 |
| raw | all | +0.6020 | +0.7857 | -0.4286 | -0.1071 |
| top-100 skills | co-occurring | +0.8657 | +0.8571 | -0.8214 | -0.4643 |
| top-100 skills | all | +0.8612 | +0.8929 | -0.7143 | -0.3571 |

- Skills against probe accuracy, Spearman -0.7500; against probe gain -0.1786.
- raw, co-occurring pairs: exact two-sided permutation p = 552/5040 = 0.1095 against probe accuracy and 2508/5040 = 0.4976 against probe gain.
- raw: lowest correctness-driven ednet +0.0341, highest skill-driven bridge2006 +0.0055; the regimes separate.
- top-100 skills, co-occurring pairs: exact two-sided permutation p = 172/5040 = 0.0341 against probe accuracy and 1524/5040 = 0.3024 against probe gain.
- top-100 skills: lowest correctness-driven ednet +0.0471, highest skill-driven algebra2006 +0.0497; the regimes overlap.

#### 2. Section 11, scale and pps

- log(students) against log(pps), the 7 datasets of section 0.1: Pearson -0.8299, Spearman -0.8571.

#### 3. Section 11, pretraining loss and transfer, draw-42 encoders

| source students | loss | assist2017 gain | junyi gain |
|---|---|---|---|
| 1,366 | 4.5344 | -0.00003 | -0.00188 |
| 5,000 | 4.0644 | -0.00179 | -0.00404 |
| 15,000 | 3.6959 | -0.00040 | -0.00218 |
| 49,153 | 3.1054 | +0.01775 | +0.00098 |
| 150,000 | 2.9565 | +0.02337 | +0.00428 |
| 353,597 | 2.8784 | +0.02606 | +0.00646 |

- assist2017: Spearman of loss with gain -0.8286 on the six sizes, -1.0000 without 1,366; gain at 15,000 minus gain at 1,366 -0.0004. As differences of means rounded to 4 dp, the gain is -0.0001 at 1,366 and -0.0004 at 15,000.
- junyi: Spearman of loss with gain -0.8286 on the six sizes, -1.0000 without 1,366; gain at 15,000 minus gain at 1,366 -0.0003. As differences of means rounded to 4 dp, the gain is -0.0019 at 1,366 and -0.0022 at 15,000.
- Loss: (4.5344 - 3.6959) / (4.5344 - 2.8784) = 50.6%.

#### 4. Section 6, pooled r

- Probe gain over scratch against KT gain at N=3000, 9 source-target pairs: Pearson +0.2540 on the 3-seed KT runs, +0.2710 on the 6-seed runs of section 2.1. With the 3-seed KT gains first rounded to 3 dp: +0.2600.

#### 5. Section 1, the earlier cross-check

| dataset | model | seeds | earlier mean | section 1 mean | absolute difference |
|---|---|---|---|---|---|
| algebra2005 | DKT | 3 | 0.7983 | 0.7985 | 0.00017 |
| algebra2005 | AKT | 3 | 0.7756 | 0.7756 | 0.00007 |
| algebra2005 | scratch | 6 | 0.7806 | 0.7806 | 0.00000 |
| bridge2006 | DKT | 3 | 0.7952 | 0.7946 | 0.00053 |
| bridge2006 | AKT | 3 | 0.7728 | 0.7731 | 0.00026 |
| bridge2006 | scratch | 6 | 0.7733 | 0.7733 | 0.00000 |
| assist2009 | DKT | 3 | 0.8762 | 0.8762 | 0.00009 |
| assist2009 | AKT | 3 | 0.8626 | 0.8625 | 0.00011 |
| assist2009 | scratch | 6 | 0.8698 | 0.8698 | 0.00000 |
| algebra2006 | DKT | 3 | 0.8034 | 0.8028 | 0.00059 |
| algebra2006 | AKT | 3 | 0.7750 | 0.7741 | 0.00085 |
| algebra2006 | scratch | 6 | 0.7867 | 0.7867 | 0.00000 |

- Largest absolute difference 0.00085. The scratch rows are the runs of section 1 themselves. DKT and AKT: 24 of 24 runs at seeds 42, 1 and 2 are equal in both campaigns at full precision.

#### 6. Section 8.2, EdNet in-domain K=10 seed 42

- 8.2 0.7261; new run of 15.22 0.7261; equal. Of the 7 seeds that 8.2 records for this cell, 6 equal their new run.

Logs read for the loss 4.5344 (md5), in the code root on the cluster; each holds this line once:

`loaded 79/82 tensors from ../checkpoints/edubert_ednet_pretrain_ednet_n1366_encoder.pt (epoch 10, mlm 4.5344)`

- kt_assist_fromednet_n1366_src_n3000_seed1_10351523.log 6a63fc52e771c96d8acdc537d2ec9c7e
- kt_assist_fromednet_n1366_src_n3000_seed2_10351524.log 1f7b018de0d63e8fe73ad3acc392f363
- kt_assist_fromednet_n1366_src_n3000_seed3_10351525.log c7b36d05a17531bca70ee507c2b41199
- kt_assist_fromednet_n1366_src_n3000_seed4_10351527.log 0a8cbbfe91476acda9ffafc6339aeae9
- kt_assist_fromednet_n1366_src_n3000_seed42_10351526.log 3aa013e8ae79d82e7c3c2a71d13300df
- kt_assist_fromednet_n1366_src_n3000_seed5_10351528.log 67ad56fd53f8805ed0aa5a3298fd983c
- kt_junyi_fromednet_n1366_src_n3000_seed1_10351825.log 2bd3091f1c109141e4fafcbf6c922590
- kt_junyi_fromednet_n1366_src_n3000_seed2_10351826.log 585f97782cc004173ee89702269f057a
- kt_junyi_fromednet_n1366_src_n3000_seed3_10351863.log f04a05b1eccda9ba338a5c435cfc663d
- kt_junyi_fromednet_n1366_src_n3000_seed4_10351865.log e90182c8fa7bae99bd9c2a30c6bd6b4b
- kt_junyi_fromednet_n1366_src_n3000_seed42_10351864.log 78d78fff77c1bdaac03ebe48a83234e9
- kt_junyi_fromednet_n1366_src_n3000_seed5_10351879.log 3d8b49cb484810e9b943efe7ce9c8e79

_Read: of the values that 15.4, PO-8 marks unsupported, r=+0.87 (section 7), the loss 4.5344
(section 11), with it the 50.6%, and the earlier cross-check cells (section 1) now have a source,
0.7261 (8.2) is reproduced by a new run, and rho=-0.68 and rho=-0.32 (section 7), both -0.83 values
and the "-0.0001 to -0.0004" of section 11 are matched by an inferred definition. One stays open,
not reproduced at full precision: the pooled r = 0.26 of section 6. The regime overlap of section 7
is confirmed on its files; its reading as a vocabulary-size artifact is not settled by them. In
section 11 the Spearman -0.83 depends on the 1,366 rung (-1.0000 without it), and "-0.0001 to
-0.0004" reads as two gains, not as a change (inferred)._

### 15.26 The pooled r of section 6 (15.4, PO-8; 15.25)

Task: 15.25 left one value of 15.4, PO-8 open, the pooled r = 0.26 of section 6, because the
full-precision runs give another value. Here it is recomputed from the 4 dp values recorded in the
same days of July 2026. Evidence class: post hoc. The earlier sections are not edited and no
recorded value changes. The definition is the one of 15.25 (Pearson correlation of probe gain with
KT gain at N=3000 over the 9 source-target pairs, on the 3-seed KT runs); it is inferred, because
the calculation itself is not on record.

Files (md5): analysis/po8_pooled_r.py 5ffada628a32e869d5575ccd8ca53a95, tests/test_po8_pooled_r.py
eed1b38496582660f7635dc0bfe62547, report po8_pooled_r.md 8192b9a9b9ad45bd2ff23b10e81a5714, made on
the Mac from the inputs below.

Corrections to 15.4, PO-8 and 15.25:

- (6) "pooled r=0.26"; (15.25) "Not reproduced at full precision: the Pearson correlation": A weak
  match by the July values, +0.2557, which is +0.26 at 2 dp. These are the per-seed AUCs and the
  probe means, both at 4 dp, that tools/patches/patch_results_n3000_logme.py holds (committed on
  2026-07-30 in e099da7, the day after the r was printed in 965aa2d), with the scratch probe means
  of the section 6 table. The match depends on details that the record does not settle. With the KT
  gains each rounded to 4 dp, as section 2.1 first printed them, the r is +0.2546 (+0.25). It also
  needs two probe means that section 6 has corrected since, assist2017 from ednet 0.1417 (now
  0.1416) and junyi in-domain 0.0201 (now 0.0202): with the probe means as section 6 prints them now
  the r is +0.2484 (+0.25). At full precision the same runs give +0.2540, as in 15.25 (+0.25).
- (15.25) "the pooled r is not reproduced at full precision"; (15.25) "One stays open, not
  reproduced at full precision: the pooled r = 0.26 of section 6.": Still true. The value has a weak
  match by an inferred definition, which is not a source: 3 of the 7 combinations tried here round
  to +0.26, and all three use the July probe means. The 3 dp variant of 15.25 is not among the 7; it
  uses full-precision probe means.

Report by analysis/po8_pooled_r.py, its title replaced by this heading:

Evidence class: post hoc recomputation from recorded values; no run and no change to a recorded value.

Inputs (md5): tools/patches/patch_results_n3000_logme.py 754da3f4bccef1cc74fe27e60b5eacdb, benchmark_final/executions.tsv 92a3e5250b50727f911fe6f09d4b225b, analysis/po8_sources.py 3e18ca39b9c6b6d68410dd20652b05ea; RESULTS.md section 6 bb604112198cb8eadabbfd72225b66e1.

| target | source | probe gain, July values | KT gain, July values | probe gain, full precision | KT gain, full precision |
|---|---|---|---|---|---|
| assist2017 | indomain | +0.0092 | +0.02323 | +0.00922 | +0.02323 |
| assist2017 | fromednet | +0.0051 | +0.02687 | +0.00503 | +0.02686 |
| assist2017 | fromjunyi | +0.0048 | +0.01887 | +0.00480 | +0.01887 |
| ednet | indomain | +0.0143 | +0.00763 | +0.01425 | +0.00765 |
| ednet | fromjunyi | +0.0060 | +0.00410 | +0.00601 | +0.00410 |
| ednet | fromassist | +0.0043 | -0.00050 | +0.00429 | -0.00050 |
| junyi | indomain | +0.0036 | +0.00363 | +0.00364 | +0.00363 |
| junyi | fromednet | +0.0044 | +0.00620 | +0.00440 | +0.00618 |
| junyi | fromassist | +0.0022 | -0.00097 | +0.00219 | -0.00098 |

| probe gain and KT gain from | Pearson | at 2 dp |
|---|---|---|
| July values | +0.2557 | +0.26 |
| July values, gains as differences of the means printed to 4 dp | +0.2560 | +0.26 |
| July values, each gain rounded to 4 dp, as section 2.1 first printed them | +0.2546 | +0.25 |
| July probe means, full-precision KT gains | +0.2563 | +0.26 |
| probe means as section 6 prints them now, July KT gains | +0.2484 | +0.25 |
| full-precision probe means, July KT gains | +0.2534 | +0.25 |
| full precision, the same runs | +0.2540 | +0.25 |

- 3 of the 7 combinations give +0.26 at 2 dp.
- Check of the July values: 36 of 36 per-seed AUCs equal the full-precision value rounded to 4 dp; 2 of 9 probe means do not: assist2017 fromednet 0.1417 (now 0.1416), junyi indomain 0.0201 (now 0.0202).

_Read: the pooled r = 0.26 of section 6 has a weak match and no source. The values recorded in July
2026 give +0.2557, but 4 of the 7 combinations tried, full precision among them, give +0.25 at 2 dp.
The full-precision value is +0.2540. Section 6 already says never to report a pooled r, and that
stands._

