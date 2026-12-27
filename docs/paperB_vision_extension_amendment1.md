# Amendment 1 to docs/paperB_vision_extension_design.md: exact ties in the choice of the rate

Written on 2026-12-27, before any run of experiments 1 and 2. It changes no rule. It corrects how ties
are found and, as a result, the number of cases of experiment 1.

## What was found

The gold rule (C6 design, and "Common recipe" of the extension design) takes the rate with the highest
mean validation accuracy over the 3 seeds, and the smaller rate on a tie. The C6 code compares the means
as floating-point numbers. Two rates with the same number of correct validation images can then differ in
the last digit, and the larger rate can win.

All 92 cases of benchmark_final/paperB_c6_vision_gold.tsv (b5bdd82cc27c71dd81628bf9d213e63d) were
recounted from its validation means and the 2,000, 736, 2,000 and 1,712 validation images of the 4 targets.
6 cases have a tie at the top. 4 are recorded as the rule says. 2 are not, both in the heterogeneous zoo on
BloodMNIST:

| model | correct validation images over 3 seeds at 1e-5, 3e-5, 1e-4 | recorded rate | rate by the rule |
|---|---|---|---|
| vit_base_patch16_clip_224.laion2b | 5,100, 5,100, 5,091 | 3e-5 | 1e-5 |
| convnext_base.clip_laion2b | 5,094, 5,094, 5,089 | 3e-5 | 1e-5 |

Test accuracies were not used to find or to settle this.

## What changes

1. Rates whose mean validation accuracies differ by less than 1e-9 points count as tied, and the smaller one
   is taken. One image out of all validation images of a case changes the mean by at least 0.01 points, so
   only equal counts are affected.
2. In the final gold, every mean over seeds is computed from the total number of correct images, so equal
   totals give equal values and models with equal totals share their rank.
3. The two models above are edge cases at 1e-5 and get the added rate 3e-6. Experiment 1 has 54 cases and
   162 runs: heterogeneous, best rate 1e-5, 12 cases (CIFAR-100 3, Pets 1, EuroSAT 3, BloodMNIST 5). The
   other rows of the design's table stay. The 42 cases outside BloodMNIST go first, then its 12.
4. The gold table and RESULTS.md 14.14 stay as recorded; a correction gives the heterogeneous BloodMNIST
   values with the two models at 1e-5, from the saved runs. In experiment 1, "before" is this corrected gold,
   and the recorded values are printed beside it where they differ.

The rerun check, the pilots and all other rules are unchanged.
