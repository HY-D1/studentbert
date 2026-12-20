#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/qt/bin/python}"
DATA="${DATA:-/projects/algl/dai.hany/c6_data}"
RUNS="${RUNS:-/projects/algl/dai.hany/c5v_runs}"
READOUTS="${READOUTS:-/projects/algl/dai.hany/c5v_readouts}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_c5v}"
LOGS="$CODE/c5v_logs"
REGIMES="block lpft"
TARGETS="cifar100 eurosat"
HETERO="vit_base_patch16_224.augreg_in21k_ft_in1k deit_base_patch16_224.fb_in1k vit_base_patch16_224.dino vit_base_patch16_224.mae vit_base_patch14_dinov2.lvd142m vit_base_patch16_clip_224.openai vit_base_patch16_clip_224.laion2b convnext_base.fb_in1k convnext_base.fb_in22k_ft_in1k convnextv2_base.fcmae convnext_base.clip_laion2b convnext_base.clip_laiona"
SEEDS="42 1 2"

for f in "$CODE/scripts/c5_vision.py" "$CODE/benchmark_final/c6_setup_splits.tsv" "$CODE/benchmark_final/paperB_c6_vision_gold.tsv" "$READOUTS/readout_log.jsonl"; do
  if [ ! -f "$f" ]; then
    echo "MISSING: $f"
    exit 1
  fi
done
if [ ! -d "$DATA" ]; then
  echo "MISSING DATA FOLDER: $DATA"
  exit 1
fi

if ! running=$(squeue -h -u "$ME" -o %j); then
  echo "ABORT: squeue failed, so running jobs are unknown; nothing written" >&2
  exit 1
fi

mkdir -p "$Q" "$Q/done" "$LOGS"
n=0
skipped=0
runs=0
live=0
queued=0
cut=""
for G in $REGIMES; do
  for T in $TARGETS; do
    for M in $HETERO; do
      todo=0
      for S in $SEEDS; do
        [ -f "$RUNS/$G/$T/$M/seed${S}.json" ] || todo=$((todo + 1))
      done
      if [ "$todo" -eq 0 ]; then
        skipped=$((skipped + 1))
        continue
      fi
      NAME="c5v_${G}_${T}_${M}"
      if printf '%s\n' "$running" | grep -qxF "${NAME}.sbatch"; then
        live=$((live + 1))
        continue
      fi
      if [ -e "$Q/${NAME}.sbatch" ]; then
        queued=$((queued + 1))
        continue
      fi
      if [ -e "$Q/done/${NAME}.sbatch" ]; then
        cut="$cut ${NAME}.sbatch"
        continue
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
        echo "TORCH_HOME=/projects/algl/dai.hany/torch_cache HF_HOME=/projects/algl/dai.hany/hf_cache PYTHONPATH=. $PY scripts/c5_vision.py train --root $DATA --splits benchmark_final/c6_setup_splits.tsv --frozen-dir benchmark_final --gold benchmark_final/paperB_c6_vision_gold.tsv --readouts $READOUTS --out $RUNS --regime $G --models $M --targets $T --seeds $SEEDS --workers 8"
      } > "$Q/${NAME}.sbatch"
      n=$((n + 1))
      runs=$((runs + todo))
    done
  done
done
echo "C5 vision jobs written: $n, runs to do: $runs, cells already complete: $skipped, in squeue: $live, already queued: $queued (queue $Q on $(hostname -s))"
for c in $cut; do
  echo "failed or cut (in done/, not in squeue, runs missing): move $Q/done/$c back to $Q to rerun it"
done
echo "next: bash tools/drip_submit.sh $Q on $(hostname -s); never rerun this generator while that loop runs"
