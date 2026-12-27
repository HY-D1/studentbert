#!/usr/bin/env bash
set -uo pipefail

CASES="${1:-}"
BASE="${BASE:-/projects/algl/dai.hany}"
CODE="${CODE:-$BASE/studentbert/code}"
PY="${PY:-$BASE/envs/qt/bin/python}"
RUNS="${RUNS:-$BASE/c6x_runs}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_c6x}"
LOGS="$CODE/c6x_logs"
OLD_SPLITS="$CODE/benchmark_final/c6_setup_splits.tsv"
NEW_SPLITS="$BASE/c6x_setup/c6x_splits.tsv"

if [ ! -f "$CASES" ]; then
  echo "usage: bash slurm/generators/gen_c6x.sh <cases.tsv from scripts/c6x_cases.py>"
  exit 1
fi
for f in "$CODE/scripts/c6x_finetune.py" "$OLD_SPLITS" "$NEW_SPLITS"; do
  if [ ! -f "$f" ]; then
    echo "MISSING: $f"
    exit 1
  fi
done
if [ "$(head -1 "$CASES")" != "$(printf 'kind\torder\ttarget\tmodel\tlr\tseeds')" ]; then
  echo "ABORT: $CASES is not a c6x_cases.py table"
  exit 1
fi
mkdir -p "$Q" "$Q/done" "$LOGS"
if command -v flock >/dev/null 2>&1; then
  exec 9>"$Q/.drip.lock"
  if ! flock -n 9; then
    echo "ABORT: a drip loop or another generator owns $Q; nothing written" >&2
    exit 1
  fi
fi
if ! running=$(squeue -h -u "$ME" -o %j); then
  echo "ABORT: squeue failed, so running jobs are unknown; nothing written" >&2
  exit 1
fi

n=0
runs=0
complete=0
live=0
queued=0
again=0
twice=""
while IFS="$(printf '\t')" read -r K O T M LR SEEDS; do
  [ "$K" = kind ] && continue
  case "$T" in
    cifar100|pets|eurosat|bloodmnist) DATA="$BASE/c6_data"; SPLITS="$OLD_SPLITS" ;;
    dermamnist_c|aircraft|dtd) DATA="$BASE/c6x_data"; SPLITS="$NEW_SPLITS" ;;
    *) echo "ABORT: unknown target $T"; exit 1 ;;
  esac
  OUT="$RUNS"
  [ "$K" = rerun ] && OUT="${RUNS}_rerun"
  todo=0
  for S in $SEEDS; do
    [ -f "$OUT/$T/$M/lr${LR}_seed${S}.json" ] || todo=$((todo + 1))
  done
  if [ "$todo" -eq 0 ]; then
    complete=$((complete + 1))
    continue
  fi
  NAME="c6x_${K}_${O}_${T}_${M}_lr${LR}"
  PILOT="c6x_pilot_${O}_${T}_${M}_lr${LR}"
  if printf '%s\n' "$running" | grep -qxF -e "${NAME}.sbatch" -e "${PILOT}.sbatch"; then
    live=$((live + 1))
    continue
  fi
  if [ -e "$Q/${NAME}.sbatch" ] || [ -e "$Q/${PILOT}.sbatch" ]; then
    queued=$((queued + 1))
    continue
  fi
  if [ -e "$Q/done/${NAME}.sbatch" ]; then
    if [ -e "$Q/done/${NAME}.first" ]; then
      twice="$twice $NAME"
      continue
    fi
    mv "$Q/done/${NAME}.sbatch" "$Q/done/${NAME}.first"
    again=$((again + 1))
  fi
  {
    echo '#!/bin/bash'
    echo '#SBATCH --partition=gpu'
    echo '#SBATCH --gres=gpu:1'
    echo '#SBATCH --exclude=c0615'
    echo '#SBATCH --cpus-per-task=8'
    echo '#SBATCH --time=04:00:00'
    echo '#SBATCH --mem=48G'
    echo "#SBATCH --output=$LOGS/${NAME}_%j.log"
    echo "cd $CODE"
    echo "TORCH_HOME=$BASE/torch_cache HF_HOME=$BASE/hf_cache PYTHONPATH=. $PY scripts/c6x_finetune.py --root $DATA --splits $SPLITS --out $OUT --target $T --model $M --lrs $LR --seeds $SEEDS --workers 8"
  } > "$Q/${NAME}.sbatch"
  n=$((n + 1))
  runs=$((runs + todo))
done < "$CASES"
echo "c6x jobs written: $n (second attempts: $again), runs to do: $runs, already complete: $complete, in squeue: $live, already queued: $queued (queue $Q on $(hostname -s))"
for x in $twice; do
  echo "FAILED TWICE, not resubmitted: $x"
done
echo "next: bash tools/drip_submit.sh $Q on $(hostname -s); never rerun this generator while that loop runs"
