#!/usr/bin/env bash
set -uo pipefail

MODE="${1:-}"
ROOT="${ROOT:-/projects/algl/dai.hany}"
CODE="${CODE:-$ROOT/studentbert/code}"
T4="${T4:-$ROOT/task4}"
SBPY="${SBPY:-$ROOT/envs/sb/bin/python}"
ME="${USER:-$(id -un)}"
QROOT="${QROOT:-/tmp/${ME}}"
SLEEP="${SLEEP:-60}"
PASSES="${PASSES:-4}"
LOGS="$CODE/finish_logs"
B="$CODE/benchmark_final"
S5="$B/section5_rerun/section5_rerun.md"
REUSE="$B/paperE_cross_task/reuse_check.md"
GRID="$B/paperE_cross_task/paperE_cross_task.md"
GATE="$B/paperB_b9/pilot_gate.md"
B9="$B/paperB_b9/nlp_lr_sweep.md"
ERROR='([1-9]|[1-9][0-9]|1[01][0-9]|12[0-7])'

say() { echo "$(date '+%F %T') $*"; }

count() {
  local P="$1"
  shift
  { grep -lE "$P" "$@" 2>/dev/null || true; } | wc -l | tr -d ' '
}

status() {
  local F
  echo "section 5: $(count "^run_exit=(0|$ERROR)\$" "$CODE"/section5_logs/s5r_*.log) of 218 runs ended, $(count "^run_exit=$ERROR\$" "$CODE"/section5_logs/s5r_*.log) of them on a script error"
  echo "Paper E  : $(count "^run_exit=(0|$ERROR)\$" "$CODE"/dropgrid_logs/det_*.log) of 106 runs ended, $(count "^run_exit=$ERROR\$" "$CODE"/dropgrid_logs/det_*.log) of them on a script error"
  echo "B9       : $(count '"deterministic": true' "$T4"/b9_lr*/*/*.json) of 840 runs complete, $(count "^b9_exit=$ERROR " "$T4"/b9_lr*/logs/*.log) job logs with a script error"
  for F in "$S5" "$REUSE" "$GRID" "$GATE" "$B9"; do
    if [ -s "$F" ]; then echo "written: $(md5sum "$F")"; else echo "NOT WRITTEN: $F"; fi
  done
}

busy() {
  local jobs
  jobs=$(squeue -h -u "$ME" -o %j) || return 0
  grep -qE '^(s5r_|det_|b9_|fin_)' <<< "$jobs"
}

wait_jobs() {
  while busy; do sleep "$SLEEP"; done
  sleep "$SLEEP"
}

waiting() {
  local Q n=0
  for Q in "$@"; do n=$((n + $(find "$Q" -maxdepth 1 -name '*.sbatch' | wc -l))); done
  echo "$n"
}

generate() {
  local Q="$1" GEN="$2" STAGE="$3" try
  for try in 1 2 3 4 5; do
    out=$(Q="$Q" bash "$CODE/slurm/generators/$GEN" "$STAGE" 2>&1)
    rc=$?
    echo "$out"
    [ "$rc" -eq 0 ] && return 0
    grep -qE 'squeue failed|is not in any gpu GRES' <<< "$out" || return 1
    sleep "$SLEEP"
  done
  return 1
}

fill() {
  local Q="$1" out rc cut J
  generate "$@" || return 1
  cut=$(sed -n 's/^submitted before with runs not finished (remove from done\/ to resubmit)://p' <<< "$out")
  [ -z "$cut" ] && return 0
  mkdir -p "$Q/killed"
  for J in $cut; do
    say "resubmitting $J: it left the queue with runs not finished"
    mv "$Q/done/$J" "$Q/killed/$J.$(date +%s)" || return 1
  done
  generate "$@"
}

phase() {
  local pass item NAME GEN STAGE QS
  for pass in $(seq "$PASSES"); do
    QS=()
    for item in "$@"; do
      read -r NAME GEN STAGE <<< "$item"
      say "pass $pass: $NAME $STAGE"
      if fill "${QROOT}_queue_$NAME" "$GEN" "$STAGE"; then
        QS+=("${QROOT}_queue_$NAME")
      else
        say "LEFT OUT: $NAME $STAGE, its generator refused (reason above)"
      fi
    done
    [ "${#QS[@]}" -eq 0 ] && return
    [ "$(waiting "${QS[@]}")" -eq 0 ] && ! busy && return
    SLEEP="$SLEEP" bash "$CODE/tools/drip_multi.sh" "${QS[@]}"
    if [ "$(waiting "${QS[@]}")" -ne 0 ]; then
      say "ABORT: jobs are left in the queue folders; rerun this command"
      exit 1
    fi
    wait_jobs
  done
  say "stopped after $PASSES passes; a report below names any run still missing"
}

job() {
  local NAME="$1"
  shift
  sbatch --wait -p short --exclude=c0615,d1020 --time=04:00:00 --cpus-per-task=2 --mem=16G \
    --job-name="fin_$NAME.sbatch" --output="$LOGS/${NAME}_%j.log" \
    --wrap="cd $CODE && PYTHONPATH=. $SBPY $*"
  wait_jobs
}

report() {
  local NAME="$1" OUT="$2"
  shift 2
  if [ -s "$OUT" ]; then say "$NAME: written before"; return; fi
  say "$NAME: report"
  job "$NAME" "$@"
  tail -n 5 "$(ls -t "$LOGS/${NAME}"_*.log | head -1)"
  if [ -s "$OUT" ]; then say "$NAME: $(md5sum "$OUT")"; else say "NOT WRITTEN: $NAME"; fi
}

case "$MODE" in
  status) status; exit 0 ;;
  run) ;;
  *) echo "usage: bash tools/run_finish_all.sh run|status"; exit 2 ;;
esac

cd "$CODE" || exit 1
mkdir -p "$LOGS"
for NAME in section5 dropgrid b9; do
  D="${QROOT}_queue_$NAME"
  mkdir -p -m 700 "$D"
  if [ -L "$D" ] || [ ! -O "$D" ] || ! chmod 700 "$D" || [ -n "$(find "$D" ! -user "$(id -u)" 2>&1)" ]; then
    say "ABORT: $D is a link, or it or a file in it belongs to another user"
    exit 1
  fi
done
exec 7>"${QROOT}_queue_section5/.finish_all.lock"
if ! flock -n 7; then
  say "ABORT: another run_finish_all.sh holds the lock"
  exit 1
fi
say "start on $(hostname), code $(git rev-parse --short HEAD)"

FIRST=("dropgrid gen_paperE_dropout_grid.sh check")
REST=("section5 gen_section5_rerun.sh rest" "dropgrid gen_paperE_dropout_grid.sh grid")
if [ ! -e "$LOGS/b9_inputs.ok" ]; then
  say "B9: input check before any GPU job (the report script must stop only on the missing runs)"
  job b9_inputs analysis/paperB_b9_nlp_lr_sweep.py --out benchmark_final/paperB_b9/inputs.md
  if grep -qE '^ABORT: [0-9]+ runs are missing, killed or interrupted' "$LOGS"/b9_inputs_*.log; then
    touch "$LOGS/b9_inputs.ok"
  fi
fi
if [ -e "$LOGS/b9_inputs.ok" ]; then
  FIRST+=("b9 gen_b9_nlp_lr_jobs.sh pilot")
  REST+=("b9 gen_b9_nlp_lr_jobs.sh rest")
else
  say "LEFT OUT: B9, its inputs do not pass (see $LOGS/b9_inputs_*.log)"
fi

phase "${FIRST[@]}"
report reuse_check "$REUSE" analysis/paperE_cross_task.py --stage check
[ -e "$LOGS/b9_inputs.ok" ] && report pilot_gate "$GATE" analysis/paperB_b9_pilot_gate.py
phase "${REST[@]}"
report section5 "$S5" analysis/section5_rerun.py --stage all
report paperE "$GRID" analysis/paperE_cross_task.py --stage all
[ -e "$LOGS/b9_inputs.ok" ] && report b9 "$B9" analysis/paperB_b9_nlp_lr_sweep.py
status
say "ALL STEPS ENDED"
