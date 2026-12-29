#!/usr/bin/env bash
set -uo pipefail

MODE="${1:-}"
BASE="${BASE:-/projects/algl/dai.hany}"
CODE="${CODE:-$BASE/studentbert/code}"
PY="${PY:-$BASE/envs/qt/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_c6x_seeds}"
SLEEP="${SLEEP:-60}"
CASES_MD5="${CASES_MD5:-babf1b7a822e9e45d1d6fd3b707fb86e}"
export SQUEUE_STATES="${SQUEUE_STATES:-PENDING,RUNNING,CONFIGURING,SUSPENDED}"
RUNS="$BASE/c6x_seed_runs"
W="$BASE/c6x_seeds"
B=benchmark_final
O=$B/paperB_additional
SIM=$B/paperB_seed_noise/simulation_5_seeds
S=analysis/paperB_vision_five_seeds.py
TARGETS="cifar100 pets eurosat bloodmnist dermamnist_c aircraft dtd"

say() { echo "$(date '+%F %T') $*"; }

stop() {
  say "ABORT: $*"
  exit 1
}

queue() {
  local jobs
  until jobs=$(squeue -h -u "$ME" -o %j); do sleep "$SLEEP"; done
  echo "$jobs"
}

wait_jobs() {
  local jobs
  while jobs=$(queue) && grep -qE "$1" <<< "$jobs"; do sleep "$SLEEP"; done
  sleep "$SLEEP"
}

step() {
  local NAME="$1" OUT="$2" CMD="$3" try
  for try in 1 2; do
    [ -s "$OUT" ] || wait_jobs "^c6xs_$NAME\.sbatch$"
    [ -s "$OUT" ] && break
    say "$NAME: try $try"
    sbatch --wait -p short --exclude=c0615 --time=02:00:00 --cpus-per-task=4 --mem=32G \
      --job-name="c6xs_$NAME.sbatch" --output="$W/${NAME}_%j.log" \
      --wrap="cd $CODE && PYTHONPATH=. $PY $CMD"
    wait_jobs "^c6xs_$NAME\.sbatch$"
  done
  [ -s "$OUT" ] || stop "$NAME left no $OUT, see $W/${NAME}_*.log"
  say "$NAME: done"
}

generate() {
  local try
  for try in 1 2 3 4 5; do
    GEN=$(BASE="$BASE" CODE="$CODE" PY="$PY" RUNS="$RUNS" Q="$Q" USER="$ME" \
      bash slurm/generators/gen_c6x_seeds.sh "$W/cases.tsv" 2>&1) && break
    echo "$GEN"
    [ "$try" -lt 5 ] || stop "the generator failed; nothing of this pass was submitted"
    sleep "$SLEEP"
  done
  grep '^c6x jobs written:\|^FAILED TWICE' <<< "$GEN"
}

status() {
  local T
  for T in $TARGETS; do
    echo "$T: $(find "$RUNS/$T" -name 'lr*_seed*.json' ! -name '*.part.json' 2>/dev/null | wc -l | tr -d ' ') of 46 runs finished"
  done
  find "$RUNS" -name '*.error.txt' 2>/dev/null
  find "$CODE/$O" "$CODE/$B/paperB_seed_noise" -name '*five_seeds*' -exec md5sum {} + 2>/dev/null
  find "$CODE/$B/paperB_seed_noise" -name 'simulation_5_seeds*' -exec md5sum {} + 2>/dev/null
}

case "$MODE" in
  status) status; exit 0 ;;
  run) ;;
  *) echo "usage: bash tools/run_c6x_seeds.sh run|status"; exit 2 ;;
esac

cd "$CODE" || exit 1
grep -q '^LOOP ENDED' "$BASE/c6x_cases/run_c6x.log" || stop "experiments 1 to 5 are not finished"
for f in vision_extension 4ab_vision 5e_resample 3_adaptation 3c_final_gold; do
  [ -s "$O/$f.md" ] || stop "$O/$f.md is missing; Experiment 6 starts after experiments 1 to 5"
done
mkdir -p "$W" "$RUNS"
mkdir -p -m 700 "$Q"
if [ -L "$Q" ] || [ ! -O "$Q" ]; then stop "$Q is a link or belongs to another user"; fi
exec 7>"$Q/.run_c6x_seeds.lock"
flock -n 7 || stop "another run_c6x_seeds.sh holds the lock"
NODE=$(hostname -s)
if [ -e "$W/node" ]; then
  [ "$(cat "$W/node")" = "$NODE" ] || stop "Experiment 6 was started on $(cat "$W/node"); run this there, not on $NODE"
  [ -e "$Q/.started" ] || stop "$Q was emptied since the first start, so used tries are unknown"
else
  touch "$Q/.started" && echo "$NODE" > "$W/node" || stop "cannot write $W/node"
fi
say "start on $NODE, code $(git rev-parse --short HEAD)"

step simulate "$SIM.md" "$S simulate --out $SIM"
step cases "$W/cases.tsv" "scripts/c6x_seeds.py cases --out $W/cases.tsv"
[ "$(md5sum < "$W/cases.tsv" | cut -d' ' -f1)" = "$CASES_MD5" ] || stop "$W/cases.tsv is not the expected case table"

for pass in 1 2 3 4 5; do
  say "pass $pass"
  generate
  grep -q '^c6x jobs written: 0 .* in squeue: 0, already queued: 0 ' <<< "$GEN" && break
  SLEEP="$SLEEP" USER="$ME" bash tools/drip_submit.sh "$Q"
  [ -z "$(find "$Q" -maxdepth 1 -name '*.sbatch')" ] || stop "jobs are left in $Q; rerun this command"
  wait_jobs '^c6x_seeds_'
done
grep -q ' already complete: 161,' <<< "$GEN" \
  || { status; stop "not all 322 runs are complete after two tries; the outcomes wait for an amendment"; }

step analyze "$O/6_vision_five_seeds.md" "$S analyze --c6-frozen $B --frozen $BASE/c6x_frozen --c6-splits $B/c6_setup_splits.tsv --c6x-splits $BASE/c6x_setup/c6x_splits.tsv --imagenet $BASE/c6x_cases/imagenet_top1.tsv --runs $RUNS --simulation $SIM --out $O/6_vision_five_seeds"
status
say "EXPERIMENT 6 ENDED"
