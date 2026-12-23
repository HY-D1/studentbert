#!/usr/bin/env bash
set -uo pipefail

STAGE="${1:-}"
CODE="${CODE:-/projects/algl/dai.hany/studentbert/code}"
PY="${PY:-/projects/algl/dai.hany/envs/sb/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_dropgrid}"
LOGS="$CODE/dropgrid_logs"
CHECK="$CODE/benchmark_final/paperE_cross_task/reuse_check.md"
GPUTYPE=v100-sxm2
CK="../checkpoints"
FINISHED='^run_exit=(0|[1-9]|[1-9][0-9]|1[01][0-9]|12[0-7])$'

case "$STAGE" in
  check) ;;
  grid)
    grep -q '^- Reuse check: pass' "$CHECK" 2>/dev/null || { echo "ABORT: no passing reuse check at $CHECK"; exit 1; } ;;
  *) echo "usage: bash gen_paperE_dropout_grid.sh check|grid"; exit 2 ;;
esac
for DS in assist2017 ednet junyi; do
  [ -f "$CODE/../processed/$DS/dropout_labels.json" ] || { echo "ABORT: no dropout labels for $DS"; exit 1; }
  F="$CODE/$CK/edubert_${DS}_pretrain_full_encoder.pt"
  [ -f "$F" ] || { echo "ABORT: missing encoder $F"; exit 1; }
done
[ -f "$CODE/scripts/downstream_edubert_det.py" ] || { echo "ABORT: no scripts/downstream_edubert_det.py"; exit 1; }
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

gpu_ok() {
  "$PY" -c 'import torch; torch.zeros(8, device="cuda").sum().item()' 2>/dev/null
}

finished() {
  grep -qE "$FINISHED" "$LOGS/$1"_[0-9]*.log 2>/dev/null
}

emit() {
  local JOB="$1" DS="$2" SRC="$3" K="$4" LIMIT="$5" RUNS="$6"
  local INIT="--init scratch" EXTRA="" EP=30 RT todo=0
  [ "$DS" != assist2017 ] && EXTRA="--n_students 3000"
  [ "$DS" = ednet ] && EP=15
  [ "$SRC" != none ] && INIT="--init pretrained --encoder_ckpt $CK/edubert_${SRC}_pretrain_full_encoder.pt"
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
#SBATCH --cpus-per-task=8
#SBATCH --time=${LIMIT}
#SBATCH --mem=48G
#SBATCH --output=$LOGS/job_%x_%j.log
cd "$CODE" || exit 1
LOGS="$LOGS"
PY="$PY"
FINISHED='$FINISHED'
$(declare -f gpu_ok)
gpu_ok || { echo "node fault: no usable GPU on \$(hostname); no run started"; exit 1; }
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
  echo "args: $* --run_type $RT" >> "$L"
  t0=$SECONDS
  PYTHONPATH=. "$PY" -u scripts/downstream_edubert_det.py "$@" --run_type "$RT" >> "$L" 2>&1
  rc=$?
  echo "run_seconds=$((SECONDS - t0))" >> "$L"
  if [ "$rc" -ne 0 ] && ! gpu_ok; then
    echo "node fault: no usable GPU after exit $rc" >> "$L"
    echo "run_exit=254" >> "$L"
    echo "$RT node fault"; exit 1
  fi
  echo "run_exit=$rc" >> "$L"
  echo "$RT exit $rc"
}
BODY
    for RT in $RUNS; do
      echo "run $RT --task dropout --processed_dir ../processed/$DS $INIT --k_prefix $K $EXTRA --seed ${RT##*_seed} --epochs $EP"
    done
  } > "$Q/${JOB}.sbatch"
  n=$((n + 1))
}

names() {
  local STEM="$1" S OUT=""
  shift
  for S in "$@"; do OUT="$OUT ${STEM}_seed${S}"; done
  echo "$OUT"
}

if [ "$STAGE" = check ]; then
  emit det_re_assist_indomain_k5 assist2017 assist2017 5 01:00:00 det_re_indomain_dropout_k5_seed42
  emit det_re_ednet_fromjunyi_k10 ednet junyi 10 06:00:00 det_re_drop_ednet_fromjunyi_k10_n3000_seed2
else
  for K in 5 10; do
    for CELL in scratch:none indomain:assist2017 ednet:ednet junyi:junyi; do
      C="${CELL%:*}"
      emit "det_assist_${C}_k${K}" assist2017 "${CELL#*:}" "$K" 01:00:00 "$(names "det_${C}_dropout_k${K}" 3 4 5)"
    done
    for CELL in scratch:none indomain:junyi fromednet:ednet fromassist:assist2017; do
      C="${CELL%:*}"
      emit "det_junyi_${C}_k${K}" junyi "${CELL#*:}" "$K" 08:00:00 \
        "$(names "det_drop_junyi_${C}_k${K}_n3000" 42 1 2 3 4 5)"
    done
  done
  for CELL in fromassist:5:assist2017 fromassist:10:assist2017 indomain:10:ednet fromjunyi:5:junyi; do
    IFS=: read -r C K SRC <<< "$CELL"
    for PAIR in "42 1" "2 3" "4 5" "6 7"; do
      emit "det_ednet_${C}_k${K}_s${PAIR/ /_}" ednet "$SRC" "$K" 08:00:00 \
        "$(names "det_drop_ednet_${C}_k${K}_n3000" $PAIR)"
    done
  done
fi

echo "$STAGE: wrote $n sbatch files to $Q (skipped $skipped: finished, running or queued)"
if [ -n "$cut" ]; then
  echo "submitted before with runs not finished (remove from done/ to resubmit):$cut"
fi
failed=$(grep -lE '^run_exit=([1-9]|[1-9][0-9]|1[01][0-9]|12[0-7])$' "$LOGS"/det_*.log 2>/dev/null)
[ -n "$failed" ] && printf 'stopped on a script error, not rerun (read these logs, do not move them):\n%s\n' "$failed"
echo "submit with: bash tools/drip_submit.sh $Q"
