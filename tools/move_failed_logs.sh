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
