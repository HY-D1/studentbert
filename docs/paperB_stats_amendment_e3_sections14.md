# Amendment to docs/paperB_stats_design.md, E3: the Paper B task sections 14.8 onward

Prof. Hazra's E3 asks for a short table separating pre-specified from exploratory analyses. The
design (docs/paperB_stats_design.md, E3 part, commit 5c09bde) lists the Paper B sections of the
time (12.3 to 12.21, 12.32, 13, 13.1), and RESULTS.md 14.6 records that table. The same design
says its scripts are rerun on the new results as they arrive. This amendment extends the E3 table
to the Paper B task sections recorded since: 14.8 onward, and the corrections 15.6 and 15.9 that
re-read them. Written on 2026-12-20.

## What is fixed

- Rows: one per section part whose evidence class differs from its neighbors (for example a
  pre-specified main analysis and a post-hoc diagnostic in the same section), with the classes of
  the design unchanged: pre-specified (a docs/ design committed before the code that computed the
  result), designed before the run (fixed in a script or a context file before the run, without a
  docs/ commit), descriptive, retrospective, post hoc. An amendment row carries its timing in the
  class (for example "pre-specified (amendment after the runs finished, before any outcome was
  read)").
- Evidence: each row quotes one line of its own section, checked to occur exactly once in
  RESULTS.md and to lie inside that section; the script stops on any Paper B section from 14.8
  onward without a row.
- Output: a report and a tab-separated table, recorded as a new 14.x section by a patcher, as 14.6
  was.

## Disclosure

The mapping script (analysis/paperB_e3_labels.py) was written and run on RESULTS.md before this
amendment existed (on 2026-12-19 and 2026-12-20, on the versions with sections up to 14.15). The
table adds no number: each class is read from the text of its section, so running it earlier could
change a label but no result. The class of a row is a judgment where a section mixes timings; the
rows that needed one are listed in the patcher's text with the reason for each.
