#!/usr/bin/env bash
set -uo pipefail

CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_dropcens}"
LOGS="$CODE/dropcens_logs"
GPUTYPE="${GPUTYPE:-v100-sxm2}"
CK="../checkpoints"

[ -d "$CODE/../processed/assist2017" ] || { echo "ABORT: missing dataset dir $CODE/../processed/assist2017"; exit 1; }
for SRC in assist2017 ednet junyi; do
  F="$CODE/$CK/edubert_${SRC}_pretrain_full_encoder.pt"
  [ -f "$F" ] || { echo "ABORT: missing encoder $F"; exit 1; }
done
[ -f "$CODE/scripts/downstream_edubert_det.py" ] || { echo "ABORT: no scripts/downstream_edubert_det.py"; exit 1; }
grep -q -- '--window_censor' "$CODE/scripts/downstream_edubert.py" || { echo "ABORT: downstream_edubert.py has no --window_censor"; exit 1; }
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
  local RT="$1" SRC="$2" K="$3" S="$4"
  local INIT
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
    echo '#SBATCH --time=01:00:00'
    echo '#SBATCH --mem=32G'
    echo "#SBATCH --output=$LOGS/${RT}_%j.log"
    echo "cd $CODE"
    echo "PYTHONPATH=. $PY scripts/downstream_edubert_det.py --task dropout --processed_dir ../processed/assist2017 $INIT --k_prefix $K --window_censor --seed $S --epochs 30 --run_type $RT"
  } > "$Q/${RT}.sbatch"
  n=$((n + 1))
}

for K in 20 50; do
  for C in scratch indomain ednet junyi; do
    case "$C" in
      scratch) SRC=none ;;
      indomain) SRC=assist2017 ;;
      *) SRC="$C" ;;
    esac
    for S in 42 1 2; do
      emit "detc_${C}_dropout_k${K}_seed${S}" "$SRC" "$K" "$S"
    done
  done
done

echo "wrote $n sbatch files to $Q (skipped $skipped: completed, running or queued)"
if [ -n "$cut" ]; then
  echo "submitted before but no completed log (move the failed log aside, remove from done/):$cut"
fi
echo "submit with: bash tools/drip_submit.sh $Q"
