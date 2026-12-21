#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_dropdet}"
LOGS="$CODE/dropdet_logs"
GPUTYPE="${GPUTYPE:-v100-sxm2}"
STAGE="${STAGE:-}"
CK="../checkpoints"

case "$STAGE" in
  A|B) ;;
  *) echo "ABORT: set STAGE=A (4 determinism runs) or STAGE=B (80 grid runs)"; exit 1 ;;
esac
for P in "$CODE/../processed/assist2017" "$CODE/../processed/ednet"; do
  [ -d "$P" ] || { echo "ABORT: missing dataset dir $P"; exit 1; }
done
for SRC in assist2017 ednet junyi; do
  F="$CODE/$CK/edubert_${SRC}_pretrain_full_encoder.pt"
  [ -f "$F" ] || { echo "ABORT: missing encoder $F"; exit 1; }
done
[ -f "$CODE/scripts/downstream_edubert_det.py" ] || { echo "ABORT: no scripts/downstream_edubert_det.py"; exit 1; }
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

emit() {
  local RT="$1" DS="$2" SRC="$3" K="$4" S="$5"
  local EP WALL MEM EXTRA INIT
  if [ "$DS" = ednet ]; then
    EP=15; WALL=06:00:00; MEM=48G; EXTRA="--n_students 3000"
  else
    EP=30; WALL=01:00:00; MEM=32G; EXTRA=""
  fi
  if [ "$SRC" = none ]; then
    INIT="--init scratch"
  else
    INIT="--init pretrained --encoder_ckpt $CK/edubert_${SRC}_pretrain_full_encoder.pt"
  fi
  if grep -lq "^test AUC" "$LOGS/${RT}"_*.log 2>/dev/null; then
    skipped=$((skipped + 1)); return
  fi
  if printf '%s\n' "$running" | grep -qxF "${RT}.sbatch"; then
    skipped=$((skipped + 1)); return
  fi
  if [ -e "$Q/${RT}.sbatch" ]; then
    skipped=$((skipped + 1)); return
  fi
  if [ -e "$Q/done/${RT}.sbatch" ]; then
    cut="$cut ${RT}.sbatch"; return
  fi
  {
    echo '#!/bin/bash'
    echo '#SBATCH --partition=gpu'
    echo "#SBATCH --gres=gpu:${GPUTYPE}:1"
    echo '#SBATCH --exclude=c0615'
    echo '#SBATCH --cpus-per-task=8'
    echo "#SBATCH --time=${WALL}"
    echo "#SBATCH --mem=${MEM}"
    echo "#SBATCH --output=$LOGS/${RT}_%j.log"
    echo "cd $CODE"
    echo "PYTHONPATH=. $PY scripts/downstream_edubert_det.py --task dropout --processed_dir ../processed/$DS $INIT --k_prefix $K $EXTRA --seed $S --epochs $EP --run_type $RT"
  } > "$Q/${RT}.sbatch"
  n=$((n + 1))
}

if [ "$STAGE" = A ]; then
  for R in 1 2; do
    emit "det_r${R}_indomain_dropout_k50_seed42" assist2017 assist2017 50 42
    emit "det_r${R}_drop_ednet_fromassist_k5_n3000_seed6" ednet assist2017 5 6
  done
else
  for K in 5 10 20 50; do
    for C in scratch indomain ednet junyi; do
      case "$C" in
        scratch) SRC=none ;;
        indomain) SRC=assist2017 ;;
        *) SRC="$C" ;;
      esac
      for S in 42 1 2; do
        emit "det_${C}_dropout_k${K}_seed${S}" assist2017 "$SRC" "$K" "$S"
      done
    done
  done
  for CELL in scratch:5:none indomain:5:ednet scratch:10:none fromjunyi:10:junyi; do
    IFS=: read -r C K SRC <<< "$CELL"
    for S in 1 2 3 4 5 6 7 42; do
      emit "det_drop_ednet_${C}_k${K}_n3000_seed${S}" ednet "$SRC" "$K" "$S"
    done
  done
fi

echo "stage $STAGE: wrote $n sbatch files to $Q (skipped $skipped: completed, running or queued)"
if [ -n "$cut" ]; then
  echo "submitted before but no completed log (move the failed log aside, remove from done/):$cut"
fi
echo "submit with: bash tools/drip_submit.sh $Q"
