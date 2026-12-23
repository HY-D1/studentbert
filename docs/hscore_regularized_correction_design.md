# O4: shrunk H-score against the published regularized H-score (design, stages 0 and 1)

Drafted 2026-12-21 and finalized 2026-12-22, when Harry decided to run stages 0 and 1 (context
decision log). Which form the papers call "shrunk H-score", and every claim, stay Prof. Hazra's.

Baseline read for this draft: studentbert HEAD 3b4cf3f; RESULTS.md md5
fe4b5475437de7d11b1318b3bd6ebab1. Every "line N" below is a RESULTS.md line at that md5. The
impact inventory (reports/hscore_shrunk_impact_2026-12-17.md, md5 756c464f55bf52f5358de7358e1fa510)
cites lines at HEAD a408cb4; 12.34 was inserted since, so sections from 13 on have moved, and the
lines here are the current ones.

## Why

The 2026-12-17 repo audit (finding 1) found that src/estimators/hscore.py (md5
a52aeac0e6fe032547ce04535dd3492a), hscore(..., shrink=True) (lines 40 to 58), returns
tr(Sigma_alpha^-1 Sigma_z). The regularized H-score of Ibrahim et al. (arXiv 2110.06893 v3, Sec.
4.1, Eq. 2) is H_alpha = tr(Sigma_alpha^-1 (1 - alpha) Sigma_z), so the recorded value is
H_alpha / (1 - alpha) (inventory lines 5 to 7). alpha, the Ledoit-Wolf shrinkage (hscore.py lines
16 to 29), differs per candidate, so the two forms can order the same candidates differently;
tests/test_hscore_regularized.py (test_two_candidate_flip, lines 45 to 61) builds a synthetic pair
where they do. The recorded values are correct for the form the code defines; the question is
whether the results recorded as "shrunk H-score" hold for the published form.

Harry's decision of 2026-12-17 (context/decisions_log.md lines 264 to 269) made the published form
a new estimator and requires a design and a decision by Harry and Prof. Hazra (claims) before any
recorded result is corrected; plan row O4 (context/plan_finish_papers_2026-12-19.md line 62). On
2026-12-22 Harry decided to compute stages 0 and 1 now; the recorded sections are not corrected by
this note (they stay correct for the form the code defines), and the claims stay hers. This note
fixes what is computed and how it is read. It makes no claim.

## What is known (before this note)

- src/estimators/hscore_regularized.py (md5 e2f7155ca658f51294ad02466f21bd0b, commit 4de97c6)
  returns (1.0 - info["shrinkage"]) * hscore(..., shrink=True) and the same info (line 12).
  tests/test_hscore_regularized.py (md5 497440cacf00c6991e999b126c47c16f) checks it against a
  hand computation of Eq. 2 with sklearn's Ledoit-Wolf shrinkage (lines 12 to 30) and checks
  `new == (1.0 - shrinkage) * old` exactly (line 41).
- Stored alpha (inventory lines 18 to 24): scripts/score_task2.py writes `uncertainty_signals=info`
  (line 90), so the KT files tg1_task2_kt_<target>.jsonl should hold `shrinkage`;
  analysis/qt_score.py keeps every scalar of info (line 106), so qt_scores.jsonl should too.
  Neither file has been opened: both are Unverified until Stage 0. scripts/task4_score.py (NLP)
  and both C3 scorers keep only `converged`.
- Affected sections: inventory lines 47 to 64, rechecked here at the md5 above. One section was
  added after the inventory and reads the shrunk score: 12.34 (line 3400), whose Quick-Tune block
  uses H-score's order and matches the static choice at 40.56 (line 3856).
- No score has been recomputed; no ranking change is known.

## The comparison that isolates the effect

The two forms on identical features, labels and candidates: per candidate the only difference is
the factor (1 - alpha). Route (a) takes both from one stored record, route (b) from one call on one
feature array. Everything downstream (gold, decisions, costs, bootstrap seeds, tie rules) is the
recorded code on the recorded inputs; only the H-score values change. A difference in a table is
therefore the effect of the form alone.

## Routes, and which comes first

(a) Stored alpha. Where a record keeps alpha, H_alpha = (1.0 - shrinkage) * score, the expression
of hscore_regularized.py line 12, applied to the stored float. CPU, no features, no rescoring.

(b) Rescore from features. Where alpha is not stored, hscore(F, y, shrink=True) is called again on
the saved features, its value is checked against the stored one, and H_alpha comes from that call.

Route (a) is used wherever a record keeps alpha, because it is exact (the same float through the
same expression gives what hscore_regularized gives on the same features, test line 41), it needs
no feature file that may since have been deleted, its input is the recorded score itself, and it
takes seconds. Route (b) is used only where (a) is impossible.

Stage 0, read-only: shell on a login node, no Python, prints counts only (it computes no score, so
it may run before this note is committed):
1. the count of records holding "shrinkage" in the 7 tg1_task2_kt files and in qt_scores.jsonl;
2. the count of saved feature files: Quick-Tune /projects/algl/dai.hany/quicktune/features
   (analysis/qt_model_level.py line 11; context/environment.md lines 36 to 37), NLP
   /projects/algl/dai.hany/task4/features (scripts/task4_score.py line 8), and C3 NLP .npz files
   (written by scripts/c3_layer_mean_nlp_extract.py line 122) under
   /projects/algl/dai.hany/c3_layer_mean (tools/patches/patch_results_section14_12_c3_rev3.py
   line 13; exact subfolder Unverified).
If the KT or Quick-Tune records lack alpha, those sections move to route (b) through an amendment
committed before Stage 1.

## What would be recomputed

Route (a), knowledge tracing (tg1_task2_kt_<target>.jsonl, md5s at lines 2743 to 2747; 168
shrunk records expected, 7 targets x 3 seeds x 8 candidates, the count regret_compute.py line 190
requires for the plain form; Unverified):
- 12.3 (line 711): the sentence at lines 725 to 727 (same pick as plain H-score in 21 of 21
  rankings, top-1 11/21, tied with best 14/21, regret 0.0012 / 0.0103, rho +0.5238), in both views
  the heading names.
- 12.7 (line 861): the foreign-view row at line 901 (rho +0.3660, top-1 14/21, tied with best
  14/21, regret 0.0024 / 0.0233, 0 negative picks) and the reading at lines 940 to 941.
- 15.1 (line 7477), PB-1: the negative-pick rows at lines 7634, 7635 and 7701.

Route (a), Quick-Tune micro (qt_scores.jsonl, md5 b7f48f2f5c6ee9c45ce17201a6d2f9ea, line 2393;
2022 shrunk scores, line 2404):
- 12.25 (line 2372): the estimator row (line 2404); the warning-rule table and its settling lines
  (lines 2410 to 2427); the post-hoc diagnostic line for hscore_shrunk (line 2464), kept post hoc
  as recorded; the numbers quoted in the reading (lines 2470 to 2477).
- 12.26 (line 2485): the raw rows (lines 2518, 2531, 2544), including the column "score with
  log-dimension", through summarize() of analysis/qt_model_level.py (line 101) on the raw scores;
  the numbers quoted in the reading (lines 2553 to 2565).
- 12.27 (line 2567): every row of the Quick-Tune block (lines 2653 to 2693). Static, override and
  abstain use H-score's pick (analysis/regret_compute.py lines 109 to 126); the early leader,
  successive halving and full fine-tuning break ties on equal validation values by H-score's
  order (lines 81, 103, 137, 161). Compute is unchanged by construction: route (a) reuses the
  stored seconds (line 291).
- 12.28 (line 2716): the Quick-Tune block (from line 2792); the leave-one-domain-out table (from
  line 2811), where the Quick-Tune decisions also enter the thresholds chosen for the other two
  held-out domains; the domain-specific budget table (from line 2836).
- 12.29 (line 2870): item 5 only (from line 2979), the leave-one-domain-out transfer at k = 5 and
  10. Items 1 to 4 are NLP, which uses plain H-score (regret_compute.py line 209).
- 12.30 (line 3021): the Quick-Tune block (lines 3136 to 3181): the static row, and in every row
  the reading column and the column "difference from the static choice".
- 12.31 (line 3199): item 5's Quick-Tune clause (lines 3267 to 3269), which quotes 12.30.
- 12.34 (line 3400): the Quick-Tune block (lines 3741 to 3860), whose informed variants use
  H-score's order, and the Quick-Tune part of its reading. Not in the inventory.
- 15.2 (line 7836), PC-5: cells C4 to C6 (lines 7979 to 7981) and C8 to C10 (lines 7983 to 7985);
  15.5 F4 (line 8394) and 15.7 PC-8 (line 8470) re-read those cells.

Route (b) on the CPU, only if Stage 0 finds the features:
- 12.26 pca128 rows (lines 2521, 2534, 2547): computed in memory by pca_scores()
  (qt_model_level.py lines 71 to 98) and never stored; rescored from the Quick-Tune features.
- 13 (line 3895), rows 3939 to 3940; 13.1 (line 3968), rows 4004 to 4005 and 4015 to 4016 and the
  reading at line 4039: 210 shrunk records (task4_scores.jsonl, md5 at line 3992, has 630 lines,
  line 3986, over the 3 estimators of task4_score.py lines 32 to 36); rescored from the NLP
  features.
- 14.12 (line 5184), NLP side: Outcome 3 (lines 5285, 5286, 5292, 5293), line 5302 of the mean
  rho_tuned table, Outcome 4 (line 5313), Outcome 5 (line 5324) and the reading (lines 5334 to
  5337); rescored from the C3 NLP features and checked against c3_nlp_scores.jsonl (md5 at line
  5233).

Route (b) on the GPU:
- 14.12, KT side: Outcome 3 (lines 5283, 5284, 5290, 5291), line 5300, Outcome 4 (line 5310),
  Outcome 5 (line 5321). scripts/c3_layer_mean_kt.py extracts the layer features in memory and
  stores no alpha (lines 55 to 71), so last, lmean and lmean0 all need re-extraction: 7 jobs, one
  per target, as the recorded jobs 12664944 to 12664950 (line 5194); checked against the stored
  c3_kt_<target>.jsonl (md5s at lines 5228 to 5233).

Checked and not affected: 12.24 (line 2369: H-score's choice does not yet exist on Quick-Tune);
12.6 (lines 775 to 860 name no shrunk row); the StudentBERT and NLP blocks of 12.27 to 12.30 and
12.34, which use plain H-score (regret_compute.py lines 175 and 209); 14.10 (no Quick-Tune block);
15.9 (names no shrunk row). No line from 5338 to 7476 names the shrunk form (grep); a section that
uses it under another name would be missed (Unverified).

## Checks before any conversion (each aborts the run)

1. Inputs and code pinned by md5: the stored score files above, every input the recorded scripts
   pin, and every imported module at its recorded md5. At HEAD 3b4cf3f, and again at 58fb90e on
   2026-12-22, these all equal their RESULTS.md values: qt_score.py
   3ace18aa5aee44106002d00f7a78defb, qt_reversal.py 1877ad66cf8d54f28fddf358aa9c2791,
   qt_model_level.py
   498ccccb5d9ed6de7a71417d1a1c40b2, regret_compute.py fd4288700ffd9af74fe92911371935ae,
   selective_trust.py 561f9d471f9df4686c35bf6f5c7129a0, nlp_budget_extension.py
   39d08a0959e4f99f5c01510912b2b840, noise_floor.py fcc5c16b485fc061a04ff43599851224,
   prior_informed_halving.py 9e8f31704210e0ef6bf2e8fe6c171200, evaluate_estimators.py
   932d47edb25ee618c9af0b241e77eb22, task4_evaluate.py bcb74e0ded1b80212dba8e2a3b9d71b5,
   c3_layer_mean_kt.py cc951c881c80bf12b5659d5d98d9c29c, paperB_c3_layer_mean.py
   57d9c6ff99f8941d0fd286dde38c7085.
2. Counts and alpha, route (a): every shrunk record holds a finite `shrinkage` with
   0 <= alpha <= 1, and the counts are 168 (KT) and 2022 (Quick-Tune); the first failure is named.
   alpha = 1 gives H_alpha = 0; such records are counted and reported.
3. Reproduction, route (a): the recorded code on the unconverted inputs reproduces exactly the
   hscore_shrunk_kt_causal rows of estimators_summary.tsv, estimators_cells.tsv,
   similarity_summary.tsv and similarity_cells.tsv (md5s at lines 872 to 875), field for field;
   and byte for byte (md5) qt_reversal.tsv (line 2431), the raw rows of qt_model_level.tsv (line
   2551; the whole file in Stage 2), regret_compute.tsv (lines 2587 to 2588), selective_trust.tsv
   (line 2848), nlp_budget_extension.tsv (line 3000), noise_floor.tsv (line 3181) and
   prior_informed_halving_r3.tsv (line 3860). No score is converted before all of these match.
4. Reproduction, route (b): the rescored shrunk value matches every stored one within a relative
   difference of 0.0001, the tolerance 14.12 used (line 5242), with the same candidate order in
   every ranking; the pca128 path reproduces qt_model_level.tsv (line 2551); the evaluations
   reproduce task4_eval_summary.tsv (line 3914), task4_eval_10_summary.tsv (line 3994) and
   paperB_c3_layer_mean_summary.tsv (line 5235). Route (b) cannot be bitwise exact (linear algebra
   run again on the same features), hence the recorded tolerance.
5. Outputs: new paths only; the script refuses to overwrite. Converted copies keep the recorded
   estimator names, since the recorded scripts select by name (regret_compute.py line 287,
   qt_model_level.py line 37), under new file names; every report built on them says
   "regularized". regret_compute pins inputs by file name (lines 61 to 65), so a new name passes
   its CLI; where a recorded script refuses a converted input, the new script calls its functions
   instead (which way each script needs is Unverified until written).

## Outcomes and reading rules (fixed before any run)

A ranking is one recorded selection problem on its recorded candidate set: KT 21 per view (7
targets x 3 seeds), Quick-Tune 90 (30 tasks x 3 seeds), NLP 24 (section 13, line 3933) and 30
(13.1, line 4009), C3 21 (KT) and 30 (NLP) per feature.

1. Order change per ranking (primary, descriptive), for each affected table:
   - top-1 change: k of n rankings whose top candidate differs between the forms; top is the
     highest score, ties to the candidate name, as regret_compute.py line 81 (the recomputed
     tables keep each recorded script's own tie rule);
   - Spearman between the two forms' scores over the ranking's candidates, average ranks for
     ties: mean, minimum, and the count of rankings below 1;
   - alpha spread: per ranking, the largest minus the smallest alpha; median and maximum over
     rankings.
2. Recomputed tables: every number listed in "What would be recomputed", by the recorded code,
   printed beside the recorded value at the recorded rounding.
3. Reading per table, exactly one of:
   - unchanged: no top-1 change and every recomputed number prints as recorded;
   - order changes, picks do not: some Spearman below 1 and no top-1 change; the numbers that
     differ are listed (rank correlations, and the tie-broken methods of 12.27 to 12.34, can move
     without a top-1 change);
   - picks change: at least one top-1 change; every number that differs is listed.
   Also every categorical reading a recorded section applies is compared and each change listed:
   the 12.27 frontier column, the thresholds chosen and "reached / not reached" in 12.28 and
   12.29, the 12.30 reading column, the matched configurations of 12.34, and whether an interval
   includes zero.
4. Quoted text: every recorded sentence that quotes a number that changed (the _Read_ paragraphs,
   12.31 item 5, the 15.x cells) is listed once by line and quoted once, as 15.11 does. The script
   does not judge whether a conclusion changes; that is Prof. Hazra's call.

## How a result would be recorded

Through patchers in tools/patches/ (skill write-patcher), as new 15.x correction sections (numbers
not picked here), one per paper as in 15.1 (line 7477) and 15.2 (line 7836): Paper B for 12.3,
12.7, 13, 13.1, 14.12 and 15.1; Paper C for 12.25 to 12.31, 12.34, 15.2 and the cells of 15.5 F4
and 15.7 PC-8. Each is assigned in tools/split_results_by_paper.py and the split files are
regenerated. The result is recorded whatever it is, "unchanged" included. Recorded sections are not
edited: their values stay correct for the form the code defines. New rows are named
hscore_regularized (hscore_regularized.py line 7).

## Runs

- Stage 0: shell, login node, read-only, seconds.
- Stage 1, route (a): one CPU job (short partition, sb env). The conversion of about 2,190 records
  (168 expected KT plus 2,022 Quick-Tune) takes seconds; the recorded analyses run twice
  (reproduction, then converted inputs), each about as long as its recorded job. RESULTS.md does
  not record those times; sacct for jobs 11808894, 11851877, 11919022, 11951748, 12136024,
  12136043 and 12739841 (the section headings) would. Unverified.
- Stage 2, route (b) on the CPU: three jobs (Quick-Tune pca128, NLP, C3 NLP). Time Unverified.
- Stage 3, route (b) on the GPU: 7 jobs (C3 KT re-extraction). GPU-hours Unverified.
- Which stages run is decided before Stage 1 and does not depend on Stage 1's result: Stage 0 and
  Stage 1 only (Harry, 2026-12-22). Stages 2 and 3 are not run; they would need an amendment.
- New code (names provisional): analysis/hscore_regularized_correction.py and
  tests/test_hscore_regularized_correction.py on synthetic fixtures, one test per definition
  (conversion, alpha checks, top-1 with ties, Spearman between forms, alpha spread, abort on a
  failed reproduction); for Stage 3, a new KT scorer that reuses c3_layer_mean_kt.py and writes
  alpha. Pinned files are not edited.
- Hours: plan row O4, 6 h or more (Unverified).

## Evidence class and limits

Pre-specified once this note is committed to docs/ before any code computes a result. The recorded
shrunk values are known (they are in RESULTS.md); the regularized values and every order comparison
are new. 12.34 itself stays "designed before the run", as recorded. The inventory read no score,
and the synthetic flip test shows only that a flip is possible. If any part is test-run on real
data before the commit, the report says so.

Limits:
- Stages 2 and 3 are not run, so the route (b) sections (12.26 pca128 rows, 13, 13.1 and both
  sides of 14.12) are not recomputed; for them the effect of the form stays unknown.
- Only the H-score form changes. Rule A, the image split and the link to feature dimension in 12.25
  and 12.26 remain as recorded.
- Route (b) needs the saved features. If they are gone, those sections need new extraction (NLP:
  7 GPU jobs for section 13, line 3903, and 7 for 13.1, line 3983; Quick-Tune: H200 extraction,
  12.25) and an amendment.
- Both forms go through the same recorded interval code, so the comparison is like for like, but
  the intervals keep whatever 15.9 recorded about that code; this note does not apply 15.9's rule.
- Eq. 2 is taken from the 2026-12-17 audit and the hand-computed test; checking it against the
  paper itself before any paper use is part of the citation check.
- The paper asset scripts (analysis/make_paperB_assets.py and others, inventory lines 30 to 34)
  are not regenerated here.

## Decisions taken (Harry, 2026-12-22)

1. Which form carries the name "shrunk H-score" in Papers B and C stays Prof. Hazra's call; the
   new rows are named hscore_regularized and the recorded rows keep their names.
2. Scope: Stage 0 and Stage 1 only (route (a), exact, CPU).
3. Quick-Tune: the regularized form is reported beside the recorded primary; it is not made the
   primary of a new analysis.
4. No paired regret difference is added.
5. How Paper B presents any change against 12.3's 21 of 21 is Prof. Hazra's call.
