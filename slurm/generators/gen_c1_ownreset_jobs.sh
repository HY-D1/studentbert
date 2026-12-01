#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
PILOT="${PILOT:-0}"
DATASETS7="assist2017 ednet junyi algebra2005 bridge2006 assist2009 algebra2006"
: "${C1_GPU:?set C1_GPU to the N=3000 grid pool (v100-sxm2)}"

cd "$CODE" || exit 1
if ! sinfo -p gpu -h -o "%G" | grep -q "gpu:$C1_GPU:"; then
  echo "GPU type '$C1_GPU' is not in any gpu GRES on this cluster"
  exit 1
fi

if [ "$PILOT" = "1" ]; then
  SET="assist2017"
  SEEDS="42"
  Q="$CODE/queue_c1_pilot"
else
  SET="$DATASETS7"
  SEEDS="42 1 2 3 4 5"
  Q="$CODE/queue_c1_ownreset"
  if ! grep -l -q "^GATE PASS" c1_pilot_gate_*.log 2>/dev/null; then
    echo "no GATE PASS line in any c1_pilot_gate_*.log; pass the pilot gate first"
    exit 1
  fi
fi

for T in $SET; do
  CK="../checkpoints/c1_ownreset/edubert_${T}_pretrain_full_encoder.pt"
  if [ ! -f "$CK" ]; then
    echo "MISSING STRIPPED COPY: $CK (run tools/strip_skill_table.py strip first)"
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
for T in $SET; do
  CK="../checkpoints/c1_ownreset/edubert_${T}_pretrain_full_encoder.pt"
  for S in $SEEDS; do
    RT="c1_${T}_ownreset_n3000_seed${S}"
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
      echo "#SBATCH --gres=gpu:$C1_GPU:1"
      echo '#SBATCH --cpus-per-task=8'
      echo '#SBATCH --time=02:00:00'
      echo '#SBATCH --mem=24G'
      echo "#SBATCH --output=${RT}_%j.log"
      echo "cd $CODE"
      echo "PYTHONPATH=. $PY scripts/finetune_edubert.py --processed_dir ../processed/$T --init pretrained --encoder_ckpt $CK --n_students 3000 --seed $S --epochs 20 --run_type $RT --wandb"
    } > "$Q/$RT.sbatch"
    written=$((written + 1))
  done
done
echo "queue $Q: written $written   skipped (log exists) $skip_log   skipped (already submitted) $skip_done"
