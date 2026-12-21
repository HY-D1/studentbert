# Amendment to docs/paperB_stats_design.md, E3: addendum for the sections 14.18 onward

RESULTS.md 14.17 records the E3 table (pre-specified against exploratory analyses) for the Paper
B task sections 14.8 to 14.16 and the corrections 15.1, 15.6 and 15.9, under
docs/paperB_stats_amendment_e3_sections14.md. Three Paper B sections were recorded after it: 14.18
(C5 vision subset), 14.19 (E1 Part B) and 14.20 (D1 and D2 on the new results). This addendum
extends the table to them without changing 14.17 or its script. Written on 2026-12-20.

## What is fixed

- Classes, row rule and quote rule as in docs/paperB_stats_amendment_e3_sections14.md: one row per
  section part whose evidence class differs from its neighbors; each row quotes one line of its
  own section, which must occur exactly once in RESULTS.md outside the E3 tables (14.6, 14.17 and
  this addendum's own section) and lie inside its section.
- Coverage: every Paper B section from 14.18 onward must have a row (the script stops otherwise),
  so the addendum is rerun, with new rows, when later sections arrive.
- Code: a new script, analysis/paperB_e3_labels_addendum.py, that imports the class list and the
  quote check of analysis/paperB_e3_labels.py (pinned by md5) and holds only the new rows; the
  14.17 script and its test stay unchanged. That test reads the live RESULTS.md and stops on
  14.18 onward by design (its coverage rule), so it is no longer run on the live file.
- Output: a report and a tab-separated table, recorded as the next 14.x section by a patcher.

## Disclosure

The rows are read from sections already recorded; while writing this file their candidate quotes
were checked with grep to occur once in RESULTS.md (md5 d91c325142f746390f4aaa7672e4a3ce). The
table adds no number. Two judgments: 14.18's LP-FT comparisons and accuracies get a descriptive row
of their own (the design gave LP-FT no reading rule); 14.20 gets one descriptive row, since its
procedure was fixed in docs/ before the script but its inputs were recorded results, and its note
1 (an input fix after the first run stopped, before any number) does not change that class.
