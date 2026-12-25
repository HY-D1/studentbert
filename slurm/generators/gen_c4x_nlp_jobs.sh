#!/usr/bin/env bash
set -uo pipefail

STAGE="${1:-}"
ROOT="${ROOT:-/projects/algl/dai.hany}"
CODE="${CODE:-$ROOT/studentbert/code}"
T4="${T4:-$ROOT/task4}"
PY="${PY:-$ROOT/envs/t4/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_c4x_nlp}"
GATE="${GATE:-$CODE/benchmark_final/paperB_c4x/pilot_gate_nlp.md}"
GPUTYPE=v100-sxm2
MODELS="bert-base-uncased roberta-base distilbert-base-uncased emilyalsentzer/Bio_ClinicalBERT dmis-lab/biobert-v1.1 cardiffnlp/twitter-roberta-base allenai/scibert_scivocab_uncased"
TASKS="agnews mnli qnli rte airline"
NEW=5e-6
RERUN=1.5e-5
DETERMINISM='^RuntimeError: .*use_deterministic_algorithms\(True\)'

case "$STAGE" in
  pilot) ;;
  rest)
    grep -q '^GATE: pass' "$GATE" 2>/dev/null || { echo "ABORT: no passing pilot gate report at $GATE"; exit 1; } ;;
  *) echo "usage: bash gen_c4x_nlp_jobs.sh pilot|rest"; exit 2 ;;
esac
[ -f "$CODE/scripts/task4_early_ft_det.py" ] || { echo "ABORT: no $CODE/scripts/task4_early_ft_det.py"; exit 1; }
[ -d "$T4/b9_lr$RERUN" ] || { echo "ABORT: no recorded runs at $T4/b9_lr$RERUN"; exit 1; }
if ! sinfo -p gpu -h -o "%G" | grep -q "gpu:${GPUTYPE}:"; then
  echo "ABORT: GPU type '$GPUTYPE' is not in any gpu GRES"
  exit 1
fi
if ! running=$(squeue -h -u "$ME" -o %j); then
  echo "ABORT: squeue failed, so running jobs are unknown; nothing written" >&2
  exit 1
fi
if grep -lE "$DETERMINISM" "$T4"/b9x_*/logs/*.log 2>/dev/null; then
  echo "ABORT: the logs above hold a determinism error; nothing more is generated until an amendment"
  exit 1
fi

script_errors() {
  cat "$T4"/b9x_*/logs/*.log 2>/dev/null \
    | sed -nE 's/^c4x_exit=([1-9]|[1-9][0-9]|1[01][0-9]|12[0-7]) run=(.*)$/\2/p'
}

is_complete() {
  grep -q '"deterministic": true' "$1" 2>/dev/null && [ "$(tail -c 1 "$1")" = "}" ]
}

gpu_ok() {
  "$PY" -c 'import torch; torch.zeros(8, device="cuda").sum().item()' 2>/dev/null
}

mkdir -p "$Q" "$Q/done"
errors=$(script_errors)
stopped=""
n=0
runs=0
skipped=0
cut=""

emit() {
  local DIR="$1" LR="$2" MODEL="$3" TASK="$4" POOLING="$5" SEEDS="$6"
  local STEM="${MODEL//\//__}_${POOLING}" OUT="$T4/$1" JOB S REL todo=""
  JOB="${DIR}_${TASK}_${STEM}_s${SEEDS// /-}"
  for S in $SEEDS; do
    REL="$TASK/${STEM}_s${S}.json"
    is_complete "$OUT/$REL" && continue
    if grep -qxF "$DIR/$REL" <<< "$errors"; then
      stopped="$stopped $DIR/$REL"; continue
    fi
    todo="$todo $S"
  done
  if [ -z "$todo" ] || [ -e "$Q/${JOB}.sbatch" ] \
      || grep -qxF "${JOB}.sbatch" <<< "$running"; then
    skipped=$((skipped + 1)); return
  fi
  if [ -e "$Q/done/${JOB}.sbatch" ]; then
    cut="$cut ${JOB}.sbatch"; return
  fi
  mkdir -p "$OUT/logs"
  {
    cat <<HEAD
#!/bin/bash
#SBATCH --job-name=${JOB}.sbatch
#SBATCH --partition=gpu
#SBATCH --exclude=c0615,d1020
#SBATCH --gres=gpu:${GPUTYPE}:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=$OUT/logs/%x_%j.log
cd "$CODE" || exit 1
export HF_HOME="$ROOT/hf_cache" PYTHONPATH=.
PY="$PY"
T4="$T4"
STAGE="$STAGE"
DETERMINISM='$DETERMINISM'
$(declare -f is_complete gpu_ok script_errors)
gpu_ok || { echo "node fault: no usable GPU on \$(hostname); no run started"; exit 1; }
HEAD
    cat <<'BODY'
run() {
  local RUN="$1" rc
  shift
  if is_complete "$T4/$RUN"; then echo "skip $RUN: complete"; return; fi
  if grep -qxF "$RUN" <<< "$(script_errors)" && [[ " ${RETRY:-} " != *" $RUN "* ]]; then
    echo "skip $RUN: stopped on a script error before, not named in RETRY"; return
  fi
  if [ "$STAGE" = rest ] && grep -lE "$DETERMINISM" "$T4"/b9x_*/logs/*.log 2>/dev/null; then
    echo "stopped: the logs above hold a determinism error; the campaign needs an amendment"; exit 1
  fi
  if [ -e "$T4/$RUN" ]; then
    mv "$T4/$RUN" "$T4/$RUN.interrupted_$SLURM_JOB_ID" || return
  fi
  "$PY" -u scripts/task4_early_ft_det.py "$@"
  rc=$?
  if [ "$rc" -ne 0 ] && [ -e "$T4/$RUN" ]; then
    printf '\nexit %s after training, before the determinism fields: interrupted, not failed\n' "$rc"
    rc=254
  elif [ "$rc" -ne 0 ] && ! gpu_ok; then
    printf '\nnode fault: no usable GPU after exit %s\nc4x_exit=254 run=%s\n' "$rc" "$RUN"; exit 1
  fi
  printf '\nc4x_exit=%s run=%s\n' "$rc" "$RUN"
}
BODY
    for S in $todo; do
      echo "run $DIR/$TASK/${STEM}_s${S}.json --model $MODEL --task $TASK --pooling $POOLING --seed $S --lr $LR --epochs 10 --out_dir $OUT"
    done
  } > "$Q/${JOB}.sbatch"
  n=$((n + 1))
  runs=$((runs + $(wc -w <<< "$todo")))
}

for MODEL in $MODELS; do
  if [ "$STAGE" = pilot ]; then
    emit "b9x_rerun_lr$RERUN" "$RERUN" "$MODEL" rte cls "42"
    emit "b9x_lr$NEW" "$NEW" "$MODEL" rte cls "42"
    continue
  fi
  for TASK in $TASKS; do
    for POOLING in cls mean; do
      emit "b9x_lr$NEW" "$NEW" "$MODEL" "$TASK" "$POOLING" "42 1 2"
    done
  done
done

echo "$STAGE: wrote $n sbatch files with $runs runs to $Q (skipped $skipped: finished, running or queued)"
if [ -n "$cut" ]; then
  echo "submitted before with runs not finished (remove from done/ to resubmit):$cut"
fi
if [ -n "$stopped" ]; then
  echo "stopped on a script error (read their logs, do not move them):"
  printf '  %s\n' $stopped
fi
echo "submit with: bash tools/drip_submit.sh $Q"
