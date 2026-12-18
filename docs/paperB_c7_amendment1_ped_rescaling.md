# C7 amendment 1: PED's rescaling input (ImageNet main run, target-feature sensitivity)

Amends docs/paperB_c7_estimators_design.md (md5 8866ba38, unchanged) before any C7 code or run
exists. Decided by Harry on 2026-12-18 ("go with Recommendation: A as the main run, B as a labelled
sensitivity check, both fixed in a C7 design amendment before any run"). The design's rule (official
code, run unchanged, a new harness calls it) and its reading rule stay as they are.

## Setup facts this amendment rests on (read on 2026-12-18)

- Official repositories cloned on the cluster in /projects/algl/dai.hany/c7_repos (outside the
  studentbert clone): SFDA at commit 3b7edf76bd682acb1eba4f4c5eb7ea7f3f7f6c59, PED at commit
  e5af6e79779cbbf16c3c1b4e1961fa74c9a282d2, both with a clean tree. The md5 of every file (93) is in
  setup_files_2026-12-18.md5 there (md5 23aecd70344aa0c52802aa5108513d13); SFDA/metrics.py
  3a3302b6ea241ccb133478a99afc38ee, PED/metrics.py dcc07c00066b171cdf0bde42f780770f.
- Both scores take features and labels only (SFDA_Score(X, y); PED_Score(X, y, general_X, ...)), so
  every C6 candidate is scorable; no source classifier head is needed.
- PED's own driver (PED/evaluate_metric_cpu.py) passes general_X = the same model's features on the
  ImageNet validation set, and its README asks for that feature distribution. In
  PED/metrics.py One_Step_PED, general_X = None raises NotImplementedError, so PED cannot run
  without a rescaling input unless its code is edited, which the design does not allow.
- The PED paper (Li et al., ICCV 2023, arXiv 2308.15074v1, appendix B) normalizes downstream
  features with the ImageNet feature mean and standard deviation, computed on 50,000 images. Its
  Fig. 9 shows the effect only qualitatively; the paper reports no score with and without it.
- A search on 2026-12-18 found no independent rerun of PED that states its rescaling input
  (context note, not a claim about the literature as a whole).
- SFDA_Score overwrites its feature array in place (the ConfMix step), and PED_Score passes its
  array on to SFDA_Score. The SFDA class and SFDA_Score in PED/metrics.py equal those in
  SFDA/metrics.py apart from blank lines.

## Change

- PED main run (A, the authors' setting): general_X is the candidate's own pooled penultimate
  features on the 50,000 images of the ImageNet-1k validation set, extracted exactly as the C6
  features (each checkpoint's own preprocessing and the C6 input-size exceptions, eval mode, no
  augmentation), by a new script that imports the C6 extractor's model loading and feature code
  unchanged. Labels of these images are not used. The PED reading under the design's reading rule,
  and PED's part of Outcome 4, use run A.
- PED sensitivity (B, labelled "sensitivity, not the authors' setting"): general_X is the
  candidate's own training features on the scored target, the same array as X. Run B changes only
  this input. It is reported next to A for every (zoo, target) cell: the gap under B, the reading
  category under B, and the number of cells whose gap sign differs between A and B. It is not a
  gate and does not replace A. If the reading category differs between A and B, the report says
  that the PED reading depends on the rescaling input.
- PED settings, both runs: the official driver's defaults, not tuned on our golds: type SFDA,
  time_step 0.1, exit_ratio 0.5, nsigma 0.6 (the code comment names 0.3 as the other candidate; it
  is not run), constant 1, eps 1e-3 (the function default); at most 6 steps (fixed in the code).
  component_ratio is passed as in the driver (5, or 1 on Pets) and has no effect with type SFDA.
- SFDA (as a C7 estimator in its own right) is called from the SFDA repository, PED from the PED
  repository. The harness passes each call a fresh copy of the feature array, so no call sees an
  array changed by an earlier one, and it checks that labels are the integers 0 to K-1.
- Outcome 5 lists the ImageNet feature extraction time of run A (GPU) separately from the scoring
  time (CPU).

## ImageNet validation images

- Run A needs a copy of the ImageNet-1k validation set (50,000 images) that is already on the
  cluster, or one Harry obtains under its terms of access; the agent does not accept terms or create
  accounts. The setup step records its path, the image count (must be 50,000; any other count
  stops the step) and the md5 of its sorted file list.
- If no copy is available when the C7 harness is ready to run, B becomes the PED main run, the
  report and the RESULTS.md reading say so in their first PED line, and PED's Outcome 4 values are
  labelled "not the authors' rescaling". No other substitute (a subset, ImageNetV2, another
  dataset) is used without a further amendment.

## Limitations

- Run A rescales with ImageNet statistics even for the CLIP-style and self-supervised candidates,
  as PED's driver does for every model; the authors' benchmarks did not include CLIP models.
- B and A differ only in the rescaling input, so their comparison isolates that input; it says
  nothing about PED's other settings, which stay at the driver defaults.
- With 4 targets per zoo the A-to-B comparison is a count of cells, not a significance claim.
