#!/usr/bin/env bash
set -uo pipefail

if [ "$#" -lt 1 ]; then
  echo "usage: bash tools/move_failed_logs.sh LOG [LOG ...]"
  exit 2
fi
if ! live=$(squeue -u "${USER:-$(id -un)}" -h -o %i 2>/dev/null); then
  echo "ABORT: squeue failed; nothing moved"
  exit 1
fi
mkdir -p failed_logs
moved=0
for f in "$@"; do
  [ -f "$f" ] || continue
  # Success lines: trainers (test AUC), pretrain_edubert.py, probe_edubert_v2.py.
  grep -qE "^(test AUC|best mlm_loss|test probe acc)" "$f" && continue
  # scripts/c6_finetune.py prints one result line per run and nothing at the end, so a C6 log is
  # finished only if its last line is a result line (a failure, ABORT or kill message comes last).
  grep -v '^[[:space:]]*$' "$f" | tail -n 1 | grep -qE ' seed [0-9]+: val [0-9.]+, test [0-9.]+, loss ' && continue
  id="${f%.log}"
  id="${id##*_}"
  if printf '%s\n' "$live" | grep -qx "$id"; then
    echo "  queued or running, kept: $f"
    continue
  fi
  mv "$f" failed_logs/
  echo "  moved (no final result line): $f"
  moved=$((moved + 1))
done
echo "moved $moved log(s) to failed_logs/"
