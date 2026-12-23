#!/usr/bin/env bash
set -uo pipefail

STAGE="${1:-}"
CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_section5}"
LOGS="$CODE/section5_logs"
PILOT="$CODE/benchmark_final/section5_rerun/pilot.md"
GPUTYPE=v100-sxm2
CK="../checkpoints"
SEEDS="42 1 2 3 4 5"
FINISHED='^run_exit=(0|[1-9]|[1-9][0-9]|1[01][0-9]|12[0-7])$'

case "$STAGE" in
  pilot) ;;
  rest)
    grep -q '^- Outcome 1: pass' "$PILOT" 2>/dev/null || { echo "ABORT: no passing pilot report at $PILOT"; exit 1; } ;;
  *) echo "usage: bash gen_section5_rerun.sh pilot|rest"; exit 2 ;;
esac
[ -d "$CODE/../processed/assist2017" ] || { echo "ABORT: missing dataset dir $CODE/../processed/assist2017"; exit 1; }
for E in full ednet_skill_only ednet_correct_only; do
  F="$CODE/$CK/edubert_ednet_pretrain_${E}_encoder.pt"
  [ -f "$F" ] || { echo "ABORT: missing encoder $F"; exit 1; }
done
[ -f "$CODE/scripts/finetune_edubert_det.py" ] || { echo "ABORT: no scripts/finetune_edubert_det.py"; exit 1; }
if ! sinfo -p gpu -h -o "%G" | grep -q "gpu:${GPUTYPE}:"; then
  echo "ABORT: GPU type '$GPUTYPE' is not in any gpu GRES"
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

finished() {
  grep -qE "$FINISHED" "$LOGS/$1"_[0-9]*.log 2>/dev/null
}

emit() {
  local JOB="$1" C="$2" SIZE="$3" LIMIT="$4" RUNS="$5"
  local INIT ENC="" RT S todo=0
  case "$C" in
    scratch) INIT="--init scratch" ;;
    full) ENC="$CK/edubert_ednet_pretrain_full_encoder.pt" ;;
    *) ENC="$CK/edubert_ednet_pretrain_ednet_${C}_encoder.pt" ;;
  esac
  [ -n "$ENC" ] && INIT="--init pretrained --encoder_ckpt $ENC"
  for RT in $RUNS; do
    finished "$RT" || todo=$((todo + 1))
  done
  if [ "$todo" -eq 0 ] || [ -e "$Q/${JOB}.sbatch" ] \
      || printf '%s\n' "$running" | grep -qxF "${JOB}.sbatch"; then
    skipped=$((skipped + 1)); return
  fi
  if [ -e "$Q/done/${JOB}.sbatch" ]; then
    cut="$cut ${JOB}.sbatch"; return
  fi
  {
    cat <<HEAD
#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:${GPUTYPE}:1
#SBATCH --exclude=c0615,d1020
#SBATCH --cpus-per-task=4
#SBATCH --time=${LIMIT}
#SBATCH --mem=32G
#SBATCH --output=$LOGS/job_%x_%j.log
cd "$CODE" || exit 1
LOGS="$LOGS"
PY="$PY"
ENC="$ENC"
FINISHED='$FINISHED'
HEAD
    cat <<'BODY'
run() {
  local RT="$1" L t0 rc
  shift
  if grep -qE "$FINISHED" "$LOGS/$RT"_[0-9]*.log 2>/dev/null; then
    echo "skip $RT: finished before"; return
  fi
  L="$LOGS/${RT}_${SLURM_JOB_ID}.log"
  echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)" > "$L"
  [ -n "$ENC" ] && echo "encoder_md5=$(md5sum "$ENC" | cut -d' ' -f1)" >> "$L"
  t0=$SECONDS
  PYTHONPATH=. "$PY" -u scripts/finetune_edubert_det.py "$@" --run_type "$RT" >> "$L" 2>&1
  rc=$?
  echo "run_seconds=$((SECONDS - t0))" >> "$L"
  echo "run_exit=$rc" >> "$L"
  echo "$RT exit $rc"
}
BODY
    for RT in $RUNS; do
      S="${RT##*_seed}"
      S="${S%_rep2}"
      echo "run $RT --processed_dir ../processed/assist2017 $INIT $SIZE --model_max_len 512 --seed $S --ckpt_dir $CK/section5_rerun"
    done
  } > "$Q/${JOB}.sbatch"
  n=$((n + 1))
}

if [ "$STAGE" = pilot ]; then
  for P in "full 10" "skill_only 512"; do
    C="${P% *}"
    K="${P#* }"
    for RT in "s5r_${C}_k${K}_seed42" "s5r_${C}_k${K}_seed42_rep2"; do
      emit "$RT" "$C" "--max_seq_len $K --epochs 30" 01:00:00 "$RT"
    done
  done
else
  for C in full skill_only correct_only scratch; do
    for CELL in k10 k20 k40 k80 k160 k320 k512 n36 n144; do
      case "$CELL" in
        k*) SIZE="--max_seq_len ${CELL#k} --epochs 30"; LIMIT="${TIME_A:-02:00:00}" ;;
        n36) SIZE="--max_seq_len 512 --n_students 36 --epochs 660"; LIMIT="${TIME_B:-04:00:00}" ;;
        n144) SIZE="--max_seq_len 512 --n_students 144 --epochs 220"; LIMIT="${TIME_B:-04:00:00}" ;;
      esac
      RUNS=""
      for S in $SEEDS; do
        RUNS="$RUNS s5r_${C}_${CELL}_seed${S}"
      done
      emit "s5r_${C}_${CELL}" "$C" "$SIZE" "$LIMIT" "$RUNS"
    done
  done
fi

echo "$STAGE: wrote $n sbatch files to $Q (skipped $skipped: finished, running or queued)"
if [ -n "$cut" ]; then
  echo "submitted before with runs not finished (remove from done/ to resubmit):$cut"
fi
echo "submit with: bash tools/drip_submit.sh $Q"
