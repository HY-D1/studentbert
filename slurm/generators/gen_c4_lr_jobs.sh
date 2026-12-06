#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
PILOT="${PILOT:-0}"
DATASETS7="assist2017 ednet junyi algebra2005 bridge2006 assist2009 algebra2006"
RATES="3e-4 3e-3"
: "${C4_GPU:?set C4_GPU to the N=3000 grid pool (v100-sxm2)}"

cd "$CODE" || exit 1
if ! sinfo -p gpu -h -o "%G" | grep -q "gpu:$C4_GPU:"; then
  echo "GPU type '$C4_GPU' is not in any gpu GRES on this cluster"
  exit 1
fi

if [ "$PILOT" = "1" ]; then
  TARGETS="assist2017"
  SEEDS="42"
  Q="$CODE/queue_c4_pilot"
else
  TARGETS="$DATASETS7"
  SEEDS="42 1 2"
  Q="$CODE/queue_c4_lr"
  if ! grep -l -q "^GATE PASS" c4_pilot_gate_*.log 2>/dev/null; then
    echo "no GATE PASS line in any c4_pilot_gate_*.log; pass the pilot gate first"
    exit 1
  fi
fi

for SRC in $DATASETS7; do
  if [ ! -f "../checkpoints/edubert_${SRC}_pretrain_full_encoder.pt" ]; then
    echo "MISSING ENCODER: ../checkpoints/edubert_${SRC}_pretrain_full_encoder.pt"
    exit 1
  fi
done

KNOWN="$(mktemp)"
trap 'rm -f "$KNOWN"' EXIT
grep -h -o -E "run=[^ ]+" ./*.log 2>/dev/null | sort -u > "$KNOWN"

mkdir -p "$Q"
rm -f "$Q"/*.sbatch
written=0
skip_log=0
skip_done=0
for T in $TARGETS; do
  for SRC in $DATASETS7; do
    CK="../checkpoints/edubert_${SRC}_pretrain_full_encoder.pt"
    for LR in $RATES; do
      for S in $SEEDS; do
        RT="c4_${T}_from${SRC}_lr${LR}_n3000_seed${S}"
        if grep -qxF "run=edubert_${T}_${RT}" "$KNOWN"; then
          skip_log=$((skip_log + 1))
          echo "  skip, a log already holds edubert_${T}_${RT}"
          continue
        fi
        if [ -f "$Q/done/$RT.sbatch" ]; then
          skip_done=$((skip_done + 1))
          continue
        fi
        {
          echo '#!/bin/bash'
          echo '#SBATCH --partition=gpu'
          echo '#SBATCH --exclude=d1020'
          echo "#SBATCH --gres=gpu:$C4_GPU:1"
          echo '#SBATCH --cpus-per-task=8'
          echo '#SBATCH --time=02:00:00'
          echo '#SBATCH --mem=24G'
          echo "#SBATCH --output=${RT}_%j.log"
          echo "cd $CODE"
          echo "PYTHONPATH=. $PY scripts/finetune_edubert.py --processed_dir ../processed/$T --init pretrained --encoder_ckpt $CK --n_students 3000 --seed $S --epochs 20 --lr $LR --run_type $RT --wandb"
        } > "$Q/$RT.sbatch"
        written=$((written + 1))
      done
    done
  done
done
echo "queue $Q: written $written   skipped (log exists) $skip_log   skipped (already submitted) $skip_done"
