#!/usr/bin/env bash
# =============================================================================
# drip_submit.sh
#
# Submits sbatch files from a queue directory a few at a time, respecting the
# ~8-job QOS submit cap. Idempotent: a submitted file is moved to done/, so
# rerunning after a dropped connection never resubmits the same job.
#
#   bash tools/drip_submit.sh queue_mt1
#   bash tools/drip_submit.sh queue_probe
#   CAP=6 SLEEP=90 bash tools/drip_submit.sh queue_mt1
#   DRYRUN=1 bash tools/drip_submit.sh queue_mt1     # show, submit nothing
#
# The loop dies if the login node changes (explorer-01 vs -02). That is fine:
# check `squeue -u $USER`, then rerun this exact command. Never run two loops
# over the same queue directory.
# =============================================================================
set -uo pipefail

QDIR="${1:-}"
CAP="${CAP:-7}"
SLEEP="${SLEEP:-60}"
DRYRUN="${DRYRUN:-0}"
ME="${USER:-$(id -un)}"

if [ -z "$QDIR" ] || [ ! -d "$QDIR" ]; then
  echo "usage: bash tools/drip_submit.sh <queue-dir>"
  echo "  e.g. bash tools/drip_submit.sh queue_mt1"
  exit 1
fi

QDIR="${QDIR%/}"
mkdir -p "$QDIR/done"
if [ -L "$QDIR" ] || [ ! -O "$QDIR" ] || [ -L "$QDIR/done" ] || [ ! -O "$QDIR/done" ] \
    || [ -n "$(find "$QDIR" "$QDIR/done" -maxdepth 0 -perm -0002)" ]; then
  echo "ABORT: $QDIR or its done/ is a link, not owned by you, or writable by others; refusing to submit from it" >&2
  exit 1
fi
if [ "$DRYRUN" != "1" ] && command -v flock >/dev/null 2>&1; then
  exec 9>"$QDIR/.drip.lock"
  if ! flock -n 9; then
    echo "another drip_submit loop already owns $QDIR; exiting, nothing submitted"
    exit 1
  fi
fi
total=$(ls "$QDIR"/*.sbatch 2>/dev/null | wc -l)
if [ "$total" -eq 0 ]; then
  echo "nothing to submit: $QDIR holds no *.sbatch (already drained?)"
  echo "submitted so far: $(ls "$QDIR/done" 2>/dev/null | wc -l)"
  exit 0
fi

echo "queue      : $QDIR"
echo "to submit  : $total"
echo "cap        : $CAP concurrent, polling every ${SLEEP}s"
echo "node       : $(hostname)"
[ "$DRYRUN" = "1" ] && echo "DRYRUN: nothing will actually be submitted"
echo
if [ "$DRYRUN" = "1" ]; then
  for g in "$QDIR"/*.sbatch; do echo "[dry] would submit $(basename "$g")"; done
  echo "DRYRUN: queue left untouched, $total file(s) pending"
  exit 0
fi

while :; do
  pending=$(ls "$QDIR"/*.sbatch 2>/dev/null | wc -l)
  [ "$pending" -eq 0 ] && break

  if ! jobs=$(squeue -u "$ME" -h 2>/dev/null); then
    echo "$(date +%H:%M:%S)  squeue failed; not submitting until it answers"
    sleep "$SLEEP"
    continue
  fi
  mine=$(printf '%s' "$jobs" | grep -c .)
  if [ "$mine" -lt "$CAP" ]; then
    f=$(ls "$QDIR"/*.sbatch 2>/dev/null | head -1)
    [ -z "$f" ] && break
    b=$(basename "$f")
    if [ -e "$QDIR/done/$b" ]; then
      echo "$(date +%H:%M:%S)  $b is already in done/; dropping the queued copy, not resubmitting"
      rm -f "$f"
      continue
    fi
    s0=$(($(date +%s) - 120))
    t0=$(date -d "@$s0" +%Y-%m-%dT%H:%M:%S 2>/dev/null || date -r "$s0" +%Y-%m-%dT%H:%M:%S)
    if [ -z "$t0" ]; then
      echo "ABORT: cannot format the submit time; $b left in the queue" >&2
      exit 1
    fi
    mv "$f" "$QDIR/done/$b"
    out=$(sbatch "$QDIR/done/$b" 2>&1)
    rc=$?
    if [ $rc -eq 0 ]; then
      echo "$(date +%H:%M:%S)  $out   <- $b"
    else
      sleep 5
      if SLURM_TIME_FORMAT=standard sacct -X -n -P -S "$t0" --name="$b" -o Submit 2>/dev/null \
          | awk -v t="$t0" '$1 >= t {f = 1} END {exit !f}'; then
        echo "$(date +%H:%M:%S)  sbatch reported an error but $b was submitted: $out"
      else
        mv "$QDIR/done/$b" "$f"
        echo "$(date +%H:%M:%S)  SUBMIT FAILED for $b: $out"
        echo "  left in the queue; fix the cause and rerun this script"
        sleep "$SLEEP"
      fi
    fi
  else
    echo "$(date +%H:%M:%S)  $mine jobs queued or running (cap $CAP), waiting"
    sleep "$SLEEP"
  fi
done

echo
echo "queue drained. submitted: $(ls "$QDIR/done" | wc -l)"
echo "watch with : squeue -u $ME"
echo "after they finish, check states with:"
echo "  sacct -X --format=JobID,JobName%22,State,Elapsed,ExitCode -S \$(date +%F)"
