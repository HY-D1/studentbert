# Paper B B9: amendment 1, a run stopped by a storage error before training

Amends docs/paperB_b9_c4_nlp_design.md (35ca007b, commit da06606). Written on 2026-12-25 while the
campaign was running (757 of 840 runs finished at the last count) and before its report existed. No
validation accuracy, collapse count or ranking of the campaign was in any output read for this note:
the pilot gate and the progress checks print none, and the log lines quoted below were read with
validation accuracy and loss withheld.

## What happened

Run b9_lr1.5e-5/rte/cardiffnlp__twitter-roberta-base_mean_s42 (job 12900972, node d1010, started
2026-12-24 23:22 cluster time) stopped in load_dataset() with "OSError: [Errno 116] Stale file handle",
raised by the lock file of the dataset cache on the shared file system. The training data were not
loaded yet, so no model was built and no training step was made. The other two seeds of the same job
finished. On 2026-12-25 at 12:41 cluster time this was the only nonzero exit in the campaign's logs;
all 272 finished jobs had the state COMPLETED.

## Why amend

The design counts every script error as a failed run (its example is a NaN loss) and leaves the rate
out for that encoder-setting. It resubmits job kills, node faults and timeouts, because they say
nothing about the learning rate. A storage error before the first training step is of that second
kind. Kept as a failed run, it would leave rte mean without a ranking at 1.5e-5 (outcome 1) and take
1.5e-5 out of this encoder's tuned choice there (outcomes 2 and 3), for a reason unrelated to the rate.

## Rule

1. A run that stops on an OSError (or a subclass of it) with no epoch line in its part of the job log
   is resubmitted once, like a node fault. This holds for the run above and for any later run of the
   campaign.
2. The resubmission is the generated job file as it was first submitted: same code version, settings,
   seeds, GPU type and output folder. The job skips the seeds that are finished.
3. If the same run stops on a script error again, of any kind, it is a listed failure under the
   design's rule. Every other script error, such as a NaN loss or any error after the first epoch
   line, stays a failed run and is not resubmitted. A determinism error still stops the campaign.
4. The first error stays in its log. The report lists such a run under "Finished runs with an earlier
   script error", and the RESULTS.md section names this amendment.
5. If a report was already written when a run is resubmitted, that report is kept and named in the
   section, and the report over the completed campaign goes to a new file.

Outcomes, definitions, reading rules, rates, seeds and code are unchanged. Evidence class: the
analysis stays pre-specified; this rule was added after the campaign had started and before any of
its results was read, and the section says so.
