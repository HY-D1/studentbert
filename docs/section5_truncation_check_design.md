# Section 5 truncation check (design for the correction of RESULTS.md section 5)

Written 2026-12-21, before the check script runs on any log. The script and its tests are written
with this note and tested on synthetic fixtures only; the first run on the cluster logs comes
after this note is committed.

## Why

The code audit of 2026-12-01 (item 1) found that the truncation fine-tunes of RESULTS.md section 5
built the model with a positional table of size --max_seq_len (scripts/finetune_edubert.py as run,
md5 07ccdf17174827b58b2a28154d5f4335, the version before bc69195) and loaded only the encoder
tensors whose shape matched. The encoders were pretrained at 512 positions, so for K < 512 the
pretrained positional table (pos_emb.weight, 512 x 256) cannot fit and is not loaded; at K = 512 it
is. Section 5 compares pretrained cells at K < 512 with the same cells at K = 512 (the K = 320 to
512 gains, the regime flip between K = 10 and K = 512). The decision of 2026-12-08 (D7) records the
correction after the Paper B experiments. Reruns are Prof. Hazra's call and are not part of this
check.

## What the check does

analysis/section5_truncation_check.py reads the fine-tune logs named in section 5's provenance
line, w8_trunc_{full,skill_only,correct_only,scratch}_k{10,20,40,80,160,320,512}_s<seed>_<job>.log,
from the code root, and for each of the 28 cells:

1. requires exactly 6 logs, one per seed 42, 1, 2, 3, 4, 5, or stops;
2. pretrained cells (full, skill_only, correct_only): requires one "loaded N/M tensors from
   <checkpoint>" line per log and records the checkpoint name; parses the "skipped ... : [...]"
   list, if any; counts the logs whose skipped list holds pos_emb.weight, and lists any skipped
   tensor that is neither pos_emb.weight nor vocabulary-specific (prefixes skill_emb., skill_head.);
3. scratch cells: requires no "loaded" line (nothing pretrained to lose).

The report gives one row per cell (logs, checkpoint, logs with pos_emb.weight skipped, other
shared tensors skipped) and three counts: pretrained K < 512 cells with pos_emb.weight skipped in
6 of 6 logs, pretrained K = 512 cells with it skipped in 0 of 6, and scratch cells with no load.

## Expected result (stated before the run)

From the code: every pretrained K < 512 cell skips pos_emb.weight in 6 of 6 logs (18 cells), no
pretrained K = 512 cell skips it (3 cells), no other shared tensor is skipped, and the 7 scratch
cells load nothing. Any other result is reported as found and changes the correction's wording.

## Evidence class and use

Descriptive (a code and log audit). No AUC or other number in section 5 is recomputed or changed.
The correction section (15.11, assigned to Other papers) states which section 5 readings rest on
comparing K < 512 pretrained cells with K = 512 cells, quoting them exactly once, and that they are
confounded with the loss of the pretrained positional table; comparisons within one K (all cells
at that K equally without, or with, the table) and the scratch control are named separately.
