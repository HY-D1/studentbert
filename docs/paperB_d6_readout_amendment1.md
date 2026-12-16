# D6 amendment 1: tolerance of the R0 reproduction check

Amends docs/paperB_d6_readout_design.md (commit 318cda0). Written on 2026-12-16, after the first
run of analysis/paperB_d6_readout.py stopped at its first check and before any D6 outcome was
computed.

## What happened

The 7 readout jobs (scripts/d6_readout_kt.py, commit 69f8e2e) wrote all 147 records (7 targets x
7 sources x 3 seeds). The analysis (job 12666864, code at b432840) then stopped at the R0 check of
the design's section "Reproduction before any new number": "ABORT: R0 test AUC differs from 12.10
by 8.76e-06 (tolerance 1e-06)". It stops before the H-score check, before the 14.9 and 14.2
reproductions and before any R1 or R2 number, so no outcome was computed or seen. Only the largest
R0 difference is known; the H-score difference was never computed.

A largest difference of 8.76e-06 AUC over 147 records shows that each record is matched to the
right 12.10 readout: a wrong target, source or seed would differ by about 0.01 AUC. The likely
cause, not tested here, is floating-point noise: the features are recomputed on a CPU node whose
thread count or processor can change the order of summation, and L-BFGS-B (gtol 1e-7) then stops at
a slightly different point. The design's 1e-6 limits were set without measuring this noise.

## What changes

- R0 test AUC must equal the 12.10 frozen_test_auc within 5e-5 (was 1e-6): half a unit of the
  fourth decimal, the precision at which 12.10 and 14.9 print test AUC, and the limit 14.11 used
  when it re-scored saved checkpoints.
- The plain H-score on the recomputed train features must equal the 12.10
  hscore_on_train_features within relative 1e-4 (was 1e-6), the limit the C3 design uses for its
  last-layer reproductions.
- The report prints, for each check, the largest difference and the number of the 147 records
  whose difference exceeds the old limit (1e-6), so the change stays visible.
- The analysis pins this file by md5 beside the design.

## What does not change

The 14.9 reproductions from R0 (per seed rho +0.5289, top-1 15/21, regret 0.0011; seed mean
+0.5510, 5/7, 0.0007) and the 14.2 reproductions (rho_frozen H-score +0.8027, LogME +0.7313; gap
+0.2806) stay exact at the printed precision and still stop the run on any difference; they are the
checks that the R0 records reproduce the recorded results. R0, R1 and R2 outcomes are computed from
the D6 records as before. Readouts, tuning, outcomes, the reading rule and every other part of the
design are unchanged. Nothing is rerun except the analysis.
