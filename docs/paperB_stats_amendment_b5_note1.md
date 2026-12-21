# Paper B statistics, amendment B5, note 1: the C4 tuned_rate column

Note to docs/paperB_stats_amendment_b5.md (md5 2922c7778dbafd46abbd4652ceafbd1b). It changes no
definition, outcome, margin or input.

The amendment selects the C4 rows "whose rate equals tuned_rate". In c4_lr_sweep_values.tsv
(md5 65b306fe583090d1ee44b51dddacf2db) the column tuned_rate is a flag: 1 on the rows at the
source's tuned rate, 0 on the others (147 rows flagged 1, 294 flagged 0; exactly one rate per
target and source, three seeds each). The intended rows are the ones flagged 1, and
analysis/paperB_stats_new.py now selects those and stops on any flag value other than 0 or 1.

The first cluster run (job 12758940) stopped at this input check, before any B5 number was
computed, with "ABORT: C4 tuned values are not 7 targets x 7 sources x seeds". The corrected
script was then run on md5-verified copies of the six inputs on the Mac before this note was
committed; every reproduction check passed (C6 regrets within 1e-9 points, C4 and C5 regrets
within 1e-12). No definition was changed after that run.
