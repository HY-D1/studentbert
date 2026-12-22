#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_saintshift2}"
LOGS="$CODE/saintshift2_logs"
GPUTYPE="${GPUTYPE:-v100-sxm2}"
EXCLUDE="${EXCLUDE:-c0615,d1020}"
SEEDS="42 1 2 3 4 5"
DATASETS="ednet junyi algebra2005 bridge2006 assist2009"

for DS in $DATASETS; do
  if [ ! -d "$CODE/../processed/$DS" ]; then
    echo "MISSING DATASET DIR: $CODE/../processed/$DS"
    exit 1
  fi
done
if ! sinfo -p gpu -h -o "%G" | grep -q "gpu:${GPUTYPE}:"; then
  echo "ABORT: GPUTYPE '$GPUTYPE' is not in any gpu GRES"
  exit 1
fi
if ! running=$(squeue -h -u "$ME" -o %j); then
  echo "ABORT: squeue failed, so running jobs are unknown; nothing written" >&2
  exit 1
fi

mkdir -p "$Q" "$Q/done" "$LOGS"
n=0
skipped=0
cut=""
for DS in $DATASETS; do
  case "$DS" in
    ednet) BUDGET="--n_students 20000" ; WALL=04:00:00 ;;
    junyi) BUDGET="--n_students 40000" ; WALL=04:00:00 ;;
    *)     BUDGET="--n_students 100000" ; WALL=02:00:00 ;;
  esac
  for MODEL in saint saint_shifted; do
    for S in $SEEDS; do
      NAME="base3_${MODEL}_${DS}_seed${S}"
      if grep -lq "^test AUC" "$LOGS/${NAME}"_*.log 2>/dev/null; then
        skipped=$((skipped + 1))
        continue
      fi
      if printf '%s\n' "$running" | grep -qxF "${NAME}.sbatch"; then
        skipped=$((skipped + 1))
        continue
      fi
      if [ -e "$Q/${NAME}.sbatch" ]; then
        skipped=$((skipped + 1))
        continue
      fi
      if [ -e "$Q/done/${NAME}.sbatch" ]; then
        cut="$cut ${NAME}.sbatch"
        continue
      fi
      {
        echo '#!/bin/bash'
        echo '#SBATCH --partition=gpu'
        echo "#SBATCH --gres=gpu:${GPUTYPE}:1"
        echo "#SBATCH --exclude=${EXCLUDE}"
        echo '#SBATCH --cpus-per-task=8'
        echo "#SBATCH --time=${WALL}"
        echo '#SBATCH --mem=24G'
        echo "#SBATCH --output=$LOGS/${NAME}_%j.log"
        echo "cd $CODE"
        echo "PYTHONPATH=. $PY scripts/train_baseline.py --model $MODEL --processed_dir ../processed/$DS $BUDGET --seed $S --epochs 30 --run_type $NAME"
      } > "$Q/${NAME}.sbatch"
      n=$((n + 1))
    done
  done
done

echo "wrote $n sbatch files to $Q (skipped $skipped: completed, running or queued)"
if [ -n "$cut" ]; then
  echo "submitted before but no completed log (move the failed log aside, remove from done/):$cut"
fi
echo "submit with: bash tools/drip_submit.sh $Q"
