#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
PILOT="${PILOT:-0}"
DATASETS7="assist2017 ednet junyi algebra2005 bridge2006 assist2009 algebra2006"
REGIMES="probe block lpft"
ME="${USER:-$(id -un)}"
: "${C5_GPU:?set C5_GPU to the N=3000 grid pool (v100-sxm2)}"

cd "$CODE" || exit 1
if ! sinfo -p gpu -h -o "%G" | grep -q "gpu:$C5_GPU:"; then
  echo "GPU type '$C5_GPU' is not in any gpu GRES on this cluster"
  exit 1
fi

if [ "$PILOT" = "1" ]; then
  TARGETS="assist2017"
  SEEDS="42"
  Q="${Q:-/tmp/dai.hany_queue_c5pilot}"
else
  TARGETS="$DATASETS7"
  SEEDS="${SEEDS:-42 1 2}"
  Q="${Q:-/tmp/dai.hany_queue_c5}"
  if ! grep -l -q "^GATE PASS" c5_pilot_gate_*.log 2>/dev/null; then
    echo "no GATE PASS line in any c5_pilot_gate_*.log; pass the pilot gate first"
    exit 1
  fi
fi

for SRC in $DATASETS7; do
  if [ ! -f "../checkpoints/edubert_${SRC}_pretrain_full_encoder.pt" ]; then
    echo "MISSING ENCODER: ../checkpoints/edubert_${SRC}_pretrain_full_encoder.pt"
    exit 1
  fi
done

if ! running=$(squeue -h -u "$ME" -o %j); then
  echo "ABORT: squeue failed, so running jobs are unknown; nothing written" >&2
  exit 1
fi

KNOWN="$(mktemp)" || { echo "ABORT: mktemp failed, so finished runs cannot be skipped"; exit 1; }
trap 'rm -f "$KNOWN"' EXIT
grep -h -o -E "run=[^ ]+" ./*.log 2>/dev/null | sort -u > "$KNOWN"

mkdir -p "$Q"
if [ -L "$Q" ] || [ ! -O "$Q" ]; then
  echo "ABORT: $Q is a link or not owned by you; refusing to write a queue there"
  exit 1
fi
chmod 700 "$Q" || exit 1
rm -f "$Q"/*.sbatch
written=0
skip_log=0
live=0
cut=""
for R in $REGIMES; do
  for T in $TARGETS; do
    for SRC in $DATASETS7; do
      CK="../checkpoints/edubert_${SRC}_pretrain_full_encoder.pt"
      for S in $SEEDS; do
        RT="c5_${R}_${T}_from${SRC}_n3000_seed${S}"
        if grep -qxF "run=edubert_${T}_${RT}" "$KNOWN"; then
          skip_log=$((skip_log + 1))
          echo "  skip, a log already holds edubert_${T}_${RT}"
          continue
        fi
        if printf '%s\n' "$running" | grep -qxF "${RT}.sbatch"; then
          live=$((live + 1))
          continue
        fi
        if [ -f "$Q/done/$RT.sbatch" ]; then
          cut="$cut ${RT}.sbatch"
          continue
        fi
        {
          echo '#!/bin/bash'
          echo '#SBATCH --partition=gpu'
          echo '#SBATCH --exclude=c0615,d1020'
          echo "#SBATCH --gres=gpu:$C5_GPU:1"
          echo '#SBATCH --cpus-per-task=8'
          echo '#SBATCH --time=03:00:00'
          echo '#SBATCH --mem=24G'
          echo "#SBATCH --job-name=${RT}.sbatch"
          echo "#SBATCH --output=$CODE/${RT}_%j.log"
          echo "cd $CODE"
          echo "PYTHONPATH=. $PY scripts/c5_adapt.py --processed_dir ../processed/$T --encoder_ckpt $CK --regime $R --n_students 3000 --seed $S --epochs 20 --lr 1e-3 --run_type $RT"
        } > "$Q/$RT.sbatch"
        written=$((written + 1))
      done
    done
  done
done
echo "queue $Q: written $written   skipped (log exists) $skip_log   skipped (in squeue) $live"
for c in $cut; do
  echo "failed or cut (in done/, no log, not in squeue): move $Q/done/$c back to $Q to rerun it"
done
