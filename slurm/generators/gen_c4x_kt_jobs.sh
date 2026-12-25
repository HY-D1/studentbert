#!/usr/bin/env bash
set -uo pipefail

STAGE="${1:-}"
CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_c4x_kt}"
LOGS="$CODE/c4x_logs"
GATE="${GATE:-$CODE/benchmark_final/paperB_c4x/pilot_gate_kt.md}"
GPUTYPE=v100-sxm2
DATASETS="assist2017 ednet junyi algebra2005 bridge2006 assist2009 algebra2006"
NEW=1e-4
RERUN=3e-4
FINISHED='^run_exit=(0|[1-9]|[1-9][0-9]|1[01][0-9]|12[0-7])$'
STOPPED='^run_exit=([1-9]|[1-9][0-9]|1[01][0-9]|12[0-7])$'

case "$STAGE" in
  pilot) ;;
  rest)
    grep -q '^GATE: pass' "$GATE" 2>/dev/null || { echo "ABORT: no passing pilot gate report at $GATE"; exit 1; } ;;
  *) echo "usage: bash gen_c4x_kt_jobs.sh pilot|rest"; exit 2 ;;
esac
for DS in $DATASETS; do
  [ -d "$CODE/../processed/$DS" ] || { echo "ABORT: no processed data for $DS"; exit 1; }
  F="$CODE/../checkpoints/edubert_${DS}_pretrain_full_encoder.pt"
  [ -f "$F" ] || { echo "ABORT: missing encoder $F"; exit 1; }
done
[ -f "$CODE/scripts/finetune_edubert.py" ] || { echo "ABORT: no scripts/finetune_edubert.py"; exit 1; }
if ! sinfo -p gpu -h -o "%G" | grep -q "gpu:${GPUTYPE}:"; then
  echo "ABORT: GPU type '$GPUTYPE' is not in any gpu GRES"
  exit 1
fi
if ! running=$(squeue -h -u "$ME" -o %j); then
  echo "ABORT: squeue failed, so running jobs are unknown; nothing written" >&2
  exit 1
fi

gpu_ok() {
  "$PY" -c 'import torch; torch.zeros(8, device="cuda").sum().item()' 2>/dev/null
}

mkdir -p "$Q" "$Q/done" "$LOGS"
n=0
runs=0
skipped=0
cut=""

emit() {
  local PRE="$1" LR="$2" DS="$3" SRC="$4" SEEDS="$5" STEM JOB S LIMIT=02:00:00 todo=""
  STEM="${PRE}_${DS}_from${SRC}_lr${LR}_n3000"
  JOB="${STEM}_s${SEEDS// /-}"
  [ "$DS" = ednet ] && LIMIT=04:00:00
  for S in $SEEDS; do
    grep -qE "$FINISHED" "$LOGS/${STEM}_seed${S}"_[0-9]*.log 2>/dev/null || todo="$todo $S"
  done
  if [ -z "$todo" ] || [ -e "$Q/${JOB}.sbatch" ] || grep -qxF "${JOB}.sbatch" <<< "$running"; then
    skipped=$((skipped + 1)); return
  fi
  if [ -e "$Q/done/${JOB}.sbatch" ]; then
    cut="$cut ${JOB}.sbatch"; return
  fi
  {
    cat <<HEAD
#!/bin/bash
#SBATCH --job-name=${JOB}.sbatch
#SBATCH --partition=gpu
#SBATCH --exclude=c0615,d1020
#SBATCH --gres=gpu:${GPUTYPE}:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=${LIMIT}
#SBATCH --output=$LOGS/job_%x_%j.log
cd "$CODE" || exit 1
LOGS="$LOGS"
PY="$PY"
STOPPED='$STOPPED'
$(declare -f gpu_ok)
gpu_ok || { echo "node fault: no usable GPU on \$(hostname); no run started"; exit 1; }
HEAD
    cat <<'BODY'
run() {
  local RT="$1" L t0 rc
  shift
  if grep -qx 'run_exit=0' "$LOGS/$RT"_[0-9]*.log 2>/dev/null; then
    echo "skip $RT: finished before"; return
  fi
  if grep -qE "$STOPPED" "$LOGS/$RT"_[0-9]*.log 2>/dev/null && [[ " ${RETRY:-} " != *" $RT "* ]]; then
    echo "skip $RT: stopped on a script error before, not named in RETRY"; return
  fi
  L="$LOGS/${RT}_${SLURM_JOB_ID}.log"
  echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)" > "$L"
  t0=$SECONDS
  PYTHONPATH=. "$PY" -u scripts/finetune_edubert.py "$@" --run_type "$RT" >> "$L" 2>&1
  rc=$?
  echo "run_seconds=$((SECONDS - t0))" >> "$L"
  if [ "$rc" -ne 0 ] && ! gpu_ok; then
    echo "run_exit=254" >> "$L"
    echo "node fault: no usable GPU after $RT, exit $rc"; exit 1
  fi
  echo "run_exit=$rc" >> "$L"
  echo "$RT exit $rc"
}
BODY
    for S in $todo; do
      echo "run ${STEM}_seed${S} --processed_dir ../processed/$DS --init pretrained --encoder_ckpt ../checkpoints/edubert_${SRC}_pretrain_full_encoder.pt --n_students 3000 --seed $S --epochs 20 --lr $LR"
    done
  } > "$Q/${JOB}.sbatch"
  n=$((n + 1))
  runs=$((runs + $(wc -w <<< "$todo")))
}

for SRC in $DATASETS; do
  if [ "$STAGE" = pilot ]; then
    emit c4x_rerun "$RERUN" assist2017 "$SRC" "42"
    emit c4x "$NEW" assist2017 "$SRC" "42"
    continue
  fi
  for DS in $DATASETS; do
    emit c4x "$NEW" "$DS" "$SRC" "42 1 2"
  done
done

echo "$STAGE: wrote $n sbatch files with $runs runs to $Q (skipped $skipped: finished, running or queued)"
if [ -n "$cut" ]; then
  echo "submitted before with runs not finished (remove from done/ to resubmit):$cut"
fi
failed=$(grep -lE "$STOPPED" "$LOGS"/c4x_*.log 2>/dev/null)
[ -n "$failed" ] && printf 'logs with a script error (read them, do not move them):\n%s\n' "$failed"
echo "submit with: bash tools/drip_submit.sh $Q"
