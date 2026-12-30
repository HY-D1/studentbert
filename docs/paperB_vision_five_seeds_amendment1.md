# Amendment 1 to docs/paperB_vision_five_seeds_design.md: when the three-seed and five-seed results differ

Written on 2026-12-30, after experiment 6 had started and before any accuracy of seed 3 or 4 was looked at. It
changes no run, no outcome, no reading and no code of the design (788dc89bc8a583d87f07cc62ee02dca4).

## Why

The design says: "If the two differ, both are given and the section says so." It does not say when the two
results differ. Without a rule, that choice would be made after the five-seed values are known.

## State when this was written

- Experiment 6 started on 2026-12-30 at 16:26 cluster time. At the last check, about 16:35, its simulated
  check was running and 0 of the 322 runs had finished. The accuracies are first read by the analysis, which
  runs only after all 322 runs are complete.
- All three-seed values were known (RESULTS.md 14.29 to 14.31).
- The rules below were first written earlier the same day, outside the repository, together with a script that
  reads the statements from the report. That script was run on made-up accuracies for seeds 3 and 4 only. This
  file adds how the limits are applied; the statements and their values are the same.

## Main statements

| statement | number | values |
|---|---|---|
| Her rule for vision, parts (a) and (b), on five seeds marked as not the decision | 2 | met, not met |
| Outcome 4, mean gap per zoo, for H-score and LogME, over all targets and without BloodMNIST | 8 | above zero, below zero, inconclusive |
| 5b, the four main tests (each zoo and score, all targets) | 4 | p below 0.05, p of 0.05 or more |

- A main statement differs if its value with five seeds is not its value with three seeds. A number that moves
  without changing the value is not a difference.
- The section gives first how many of the 14 differ, then all 14 with both values and both numbers.
- If 5b with five seeds is not used because the simulated check failed, its 4 statements are left out and the
  count is out of 10.

How the limits are applied:

- Interval: above zero if its lower limit is above 0, below zero if its upper limit is below 0, otherwise
  inconclusive, on the unrounded limits.
- p: on the exact value, (1 + k) / 2,001 with k the number of fake gaps at least as large as the observed
  one. So p is below 0.05 for k up to 99; k = 99 gives 0.04998, which is printed as 0.0500 and counts as
  below 0.05.

## Details

Listed after the main statements and not part of the count: the side rows of 5b; reliable or not in 5a; the sign
of each target's gap, as printed with four decimals; the best model and the number of cases below the frozen
reference per zoo and target; the sign changes of 4a; and the readings of the paired differences of 4b.

## Reading

- A statement that differs is reported as having crossed its limit. It is not evidence for an effect of the
  added seeds: three of the five seeds are shared, and no test of the difference is made.
- A count of 0 does not show that the three-seed result was precise, for the same reason.
- Which result decides her rule, and which one is the main one to report, stays as in the design.

Evidence class: pre-specified, once this file is committed before the report of experiment 6 exists. Like the
design, it follows three-seed results that had already been read.
