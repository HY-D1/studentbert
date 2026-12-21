# Amendment to docs/paperB_stats_design.md, E3: addendum 2 for the sections 14.22 onward

RESULTS.md 14.21 records the E3 rows (pre-specified against exploratory analyses) for the Paper B
sections 14.18 to 14.20 under docs/paperB_stats_amendment_e3_addendum.md, whose coverage rule asks
for a row for every Paper B section from 14.18 onward. Two Paper B sections were recorded after it:
14.22 (E1 Part A1) and 14.23 (E1 Part A2). The script of 14.21,
analysis/paperB_e3_labels_addendum.py, is cited by md5 in 14.21 and is not edited; this addendum
adds the rows for the new sections through a new script. Written on 2026-12-21.

## What is fixed

- Classes, row rule and quote rule as in docs/paperB_stats_amendment_e3_sections14.md and the first
  addendum: one row per section part whose evidence class differs from its neighbors; each row
  quotes one line of its own section, which must occur exactly once in RESULTS.md outside the E3
  tables (14.6, 14.17, 14.21 and this addendum's own section) and lie inside its section.
- Coverage: every Paper B section from 14.22 onward must have a row (the script stops otherwise).
- Code: a new script, analysis/paperB_e3_labels_addendum2.py, that imports the class list of
  analysis/paperB_e3_labels.py and the quote check of analysis/paperB_stats.py (both pinned by md5)
  and holds only the new rows. The 14.17 and 14.21 scripts and their tests stay unchanged. Run on
  the live file, both scripts (and the 14.17 test, which reads it) stop on the later sections by
  their coverage rules, so they are no longer run on it.
- Output: a report and a tab-separated table, recorded as the next 14.x section by a patcher.

## Disclosure

The rows are read from sections already recorded (14.23 once its patcher is applied). The table
adds no number. Judgments, fixed here:

- 14.22 gets one pre-specified row (amendment 3 committed before any Part A code; as 14.22 states,
  its synthetic group was test-run on the Mac without project data before the code commit).
- 14.23 gets three rows: a pre-specified row for the checks, verdicts and sign question (amendment
  3 and the script committed before any Part A2 run); a descriptive row for the count of rankings
  with a Spearman correlation below 0, which the script reports but neither the design nor
  amendment 3 names; and a post hoc row for its post-hoc diagnostics (the within-ranking agreement
  of our NLEEP and the reference, and the per-target mean Spearman), written after the Part A2
  report and its independent review were read.
