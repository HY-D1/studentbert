#!/usr/bin/env bash
set -uo pipefail

MODE="${1:-}"
BASE="${BASE:-/projects/algl/dai.hany}"
CODE="${CODE:-$BASE/studentbert/code}"
PY="${PY:-$BASE/envs/qt/bin/python}"
ME="${USER:-$(id -un)}"
Q="${Q:-/tmp/${ME}_queue_c6x}"
SLEEP="${SLEEP:-60}"
PASSES="${PASSES:-12}"
C="$BASE/c6x_cases"
L="$BASE/c6x_steps"
RUNS="$BASE/c6x_runs"
FEATS="$BASE/c6x_features"
FROZEN="$BASE/c6x_frozen"
REFITS="$BASE/c6x_refits"
ADAPT="$BASE/c6x_adapt_runs"
SPLITS="$BASE/c6x_setup/c6x_splits.tsv"
B=benchmark_final
O=$B/paperB_additional
N=$B/paperB_seed_noise
GOLD=$B/paperB_c6_vision_gold.tsv
OLD="cifar100 pets eurosat bloodmnist"
NEW="dermamnist_c aircraft dtd"
STEPS="kt_readout parc tie_correction refit_standard refit_hetero extract_standard extract_hetero
  score_standard score_hetero outcomes noise_vision checks_vision resample adapt_cases"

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

running() {
  local jobs
  jobs=$(queue)
  grep -qE "$1" <<< "$jobs"
}

wait_jobs() {
  while running "$1"; do sleep "$SLEEP"; done
  sleep "$SLEEP"
}

ok() {
  local try
  for try in 1 2 3; do
    [ -e "$L/$1.ok" ] && return 0
    sleep "$SLEEP"
  done
  return 1
}

done_step() {
  local KIND HOURS CMD
  ok "$1" && return
  if [ -e "$L/$1.job" ]; then
    { read -r KIND; read -r HOURS; read -r CMD; } < "$L/$1.job"
    say "$1: no result, sent a second time"
    job "$1" "$KIND" "$HOURS" "$CMD"
    wait_jobs "^c6x_$1\.sbatch$"
    ok "$1" && return
  fi
  say "NOT DONE: $1, see $L/$1_*.log"
  return 1
}

job() {
  local NAME="$1" KIND="$2" HOURS="$3" CMD="$4" RES try
  printf '%s\n' "$KIND" "$HOURS" "$CMD" > "$L/$NAME.job"
  if [ -e "$L/$NAME.ok" ]; then
    say "$NAME: done before"
    return
  fi
  if running "^c6x_$NAME\.sbatch$"; then
    say "$NAME: in the queue"
    return
  fi
  RES=(-p short --cpus-per-task=8 --mem=48G)
  if [ "$KIND" = gpu ]; then
    RES=(-p gpu --gres=gpu:1 --cpus-per-task=8 --mem=48G)
    while [ "$(queue | grep -c .)" -ge 7 ]; do sleep "$SLEEP"; done
  fi
  for try in 1 2 3 4 5; do
    sbatch "${RES[@]}" --exclude=c0615 --time="$HOURS:00:00" --job-name="c6x_$NAME.sbatch" \
      --output="$L/${NAME}_%j.log" --wrap="cd $CODE && export PYTHONPATH=. OMP_NUM_THREADS=8 TORCH_HOME=$BASE/torch_cache HF_HOME=$BASE/hf_cache && $CMD && touch $L/$NAME.ok" && return
    sleep "$SLEEP"
    if [ -e "$L/$NAME.ok" ] || running "^c6x_$NAME\.sbatch$"; then return; fi
  done
  say "NOT SUBMITTED: $NAME"
}

feed() {
  local KIND="$1" try
  shift
  while running '^c6x_cases\.sbatch$'; do sleep "$SLEEP"; done
  for try in 1 2; do
    TABLE="$C/run_${KIND}_$(date +%Y%m%d_%H%M%S)_$RANDOM.tsv"
    rm -f "$L/cases.ok"
    job cases cpu 2 "$PY scripts/c6x_cases.py --kind $KIND --targets $* --gold $GOLD --runs $RUNS --out $TABLE"
    wait_jobs '^c6x_cases\.sbatch$'
    ok cases && break
  done
  [ -e "$L/cases.ok" ] && [ -s "$TABLE" ] || stop "no case table for $KIND $*, see $L/cases_*.log"
  for try in 1 2 3 4 5; do
    GEN=$(BASE="$BASE" CODE="$CODE" PY="$PY" RUNS="$RUNS" Q="$Q" USER="$ME" \
      bash slurm/generators/gen_c6x.sh "$TABLE" 2>&1) && break
    echo "$GEN"
    sleep "$SLEEP"
  done
  grep '^c6x jobs written:\|^FAILED TWICE' <<< "$GEN"
  grep -q '^c6x jobs written:' <<< "$GEN" || stop "the generator refused $TABLE"
  SLEEP="$SLEEP" USER="$ME" bash tools/drip_submit.sh "$Q"
  [ -z "$(find "$Q" -maxdepth 1 -name '*.sbatch')" ] || stop "jobs are left in $Q; rerun this command"
}

settle() {
  local KIND="$1" pass
  shift
  for pass in $(seq "$PASSES"); do
    say "$KIND pass $pass: $*"
    feed "$KIND" "$@"
    [ "$(wc -l < "$TABLE")" -eq 1 ] && return
    grep -q 'jobs written: 0 .* in squeue: 0, already queued: 0' <<< "$GEN" \
      && { [ "$KIND" = pilot ] || grep -q 'already complete: 0,' <<< "$GEN"; } && return
    wait_jobs "^c6x_${KIND}_"
  done
  say "stopped after $PASSES passes"
}

status() {
  local T S
  for T in $OLD $NEW; do
    echo "$T: $(find "$RUNS/$T" -name 'lr*_seed*.json' ! -name '*.part.json' 2>/dev/null | wc -l | tr -d ' ') new runs finished"
  done
  echo "Experiment 3: $(find "$ADAPT" -name 'seed*.json' ! -name '*.part.json' 2>/dev/null | wc -l | tr -d ' ') runs finished"
  for T in $NEW; do
    echo "pilot gate $T: $(grep -h '^GATE' "$C/pilot_gate_$T.md" 2>/dev/null || echo not run)"
  done
  for S in $STEPS; do
    if [ -e "$L/$S.ok" ]; then
      echo "$S: done"
    elif running "^c6x_$S\.sbatch$"; then
      echo "$S: in the queue"
    else
      echo "$S: not done, logs: $(find "$L" -name "${S}_[0-9]*.log" 2>/dev/null | wc -l | tr -d ' ')"
    fi
  done
  find "$CODE/$O" "$CODE/$N" "$C" -name '*.md' -exec md5sum {} + 2>/dev/null
}

case "$MODE" in
  status) status; exit 0 ;;
  run) ;;
  *) echo "usage: bash tools/run_c6x.sh run|status"; exit 2 ;;
esac

cd "$CODE" || exit 1
mkdir -p "$L" "$C" "$O" "$FROZEN" "$REFITS"
mkdir -p -m 700 "$Q"
if [ -L "$Q" ] || [ ! -O "$Q" ]; then stop "$Q is a link or belongs to another user"; fi
exec 7>"$Q/.run_c6x.lock"
flock -n 7 || stop "another run_c6x.sh holds the lock"
[ -s "$SPLITS" ] || stop "$SPLITS is missing"
grep -q "\"new\": \"$(md5sum < "$SPLITS" | cut -d' ' -f1)\"" scripts/c6x_finetune.py \
  || stop "scripts/c6x_finetune.py does not pin $SPLITS"
LEAD=$(find "$CODE" -maxdepth 3 -name c7lead_standard_12713268.log | head -1)
say "start on $(hostname), code $(git rev-parse --short HEAD)"

job kt_readout cpu 2 "$PY analysis/paperB_vision_checks.py kt-readout --frozen-cells $B/frozen_gold_cells.tsv --out $O/4c_kt_readout"
job parc cpu 2 "$PY analysis/paperB_vision_checks.py parc --executions $B/executions.tsv --frozen-kt $BASE/frozen_gold/frozen_gold_kt_*.jsonl --kt-scaled tg1_parc_scaled_kt_*.jsonl --nlp-scaled $BASE/task4/task4_parc_scaled_scores.jsonl --gold configs/task4/bassignana2022_table2.tsv --out $O/4d_parc"
job tie_correction cpu 4 "$PY analysis/paperB_c6_tie_correction.py --runs $BASE/c6_runs --frozen $B --published configs/c6/logme2021_table5.tsv --c7-scores $B --lead-logs $(dirname "${LEAD:-missing/x}") --c4-values $B/c4_lr_sweep_values.tsv --c4-rankings $B/c4_lr_sweep_rankings.tsv --c5-runs $BASE/c5kt_v2_20261220/paperB_c5_regimes_runs.tsv --c5-targets $BASE/c5kt_v2_20261220/paperB_c5_regimes_targets.tsv --recorded $B --out $L/tie_\$SLURM_JOB_ID && mv $L/tie_\$SLURM_JOB_ID $O/tie_correction"

say "Experiment 1, second steps"
feed campaign $OLD
for Z in standard hetero; do
  job "extract_$Z" gpu 8 "$PY scripts/c6x_frozen.py extract --splits $SPLITS --features $FEATS/$Z --zoo $Z --root $BASE/c6x_data --workers 8"
done
settle pilot $NEW
for T in $NEW; do
  job "gate_$T" cpu 1 "$PY analysis/paperB_c6x_gates.py pilot --target $T --splits $SPLITS --runs $RUNS --out $C/pilot_gate_$T.md"
done
wait_jobs '^c6x_gate_'
GO=""
for T in $NEW; do
  [ -e "$C/pilot_gate_$T.md" ] || done_step "gate_$T"
  if grep -qx "GATE PASS: pilot $T" "$C/pilot_gate_$T.md"; then
    GO="$GO $T"
  else
    say "LEFT OUT: $T, its pilot gate did not pass"
  fi
done
wait_jobs '^c6x_extract_'
for Z in standard hetero; do
  job "refit_$Z" cpu 24 "$PY analysis/paperB_vision_resample.py refit --features $BASE/c6_features/$Z --frozen $B --zoo $Z --out $REFITS"
  done_step "extract_$Z" && job "score_$Z" cpu 24 "$PY scripts/c6x_frozen.py score --splits $SPLITS --features $FEATS/$Z --zoo $Z --repos $BASE/c7_repos --out $L/score_${Z}_\$SLURM_JOB_ID && cp -R $L/score_${Z}_\$SLURM_JOB_ID/. $FROZEN/"
done

READY="$OLD"
for T in $GO; do
  READY="$READY $T"
  say "campaign: $T, with the edge steps of the targets before it"
  feed campaign $READY
done
settle campaign $READY
OPEN=$(awk -F'\t' 'NR > 1 {print $3}' "$TABLE" | sort -u | tr '\n' ' ')
[ -z "$OPEN" ] || stop "cases not finished on: $OPEN(table $TABLE); they wait for an amendment"
[ "$(wc -w <<< "$GO")" -eq 3 ] || stop "not all three new targets passed their gate; the outcomes wait"

wait_jobs '^c6x_(score|refit)_'
for Z in standard hetero; do done_step "score_$Z" || stop "the frozen side is not complete"; done
X=$O/vision_extension
job outcomes cpu 8 "$PY analysis/paperB_vision_extension.py --finished $OLD $NEW --c6-runs $BASE/c6_runs --c6-gold $GOLD --c6-table $B/paperB_c6_vision.tsv --c6-frozen $B --runs $RUNS --frozen $FROZEN --out $X"
wait_jobs '^c6x_outcomes\.sbatch$'
done_step outcomes || stop "no final gold"
FINAL="--c6-frozen $B --frozen $FROZEN --final-gold ${X}_gold.tsv --new-targets $NEW"
C6="--c6-gold $GOLD --c6-table $B/paperB_c6_vision.tsv"
job noise_vision cpu 4 "$PY analysis/paperB_seed_noise.py vision $FINAL $C6 --first $N/kt_nlp --simulation $N/simulation --out $N/vision"
job checks_vision cpu 4 "$PY analysis/paperB_vision_checks.py vision $FINAL $C6 --imagenet $C/imagenet_top1.tsv --out $O/4ab_vision"
done_step refit_standard && done_step refit_hetero \
  && job resample cpu 8 "$PY analysis/paperB_vision_resample.py resample $FINAL --refits $REFITS --c6-runs $BASE/c6_runs --runs $RUNS --out $O/5e_resample"

say "Experiment 3, LP-FT check and adaptation runs"
RATES="--final-gold ${X}_gold.tsv --gold $GOLD"
job adapt_cases cpu 1 "$PY scripts/c6x_adapt.py cases $RATES --out $O/adapt_cases.tsv"
wait_jobs '^c6x_adapt_cases\.sbatch$'
JOBS=""
if done_step adapt_cases; then
  while IFS=$'\t' read -r -u 3 _ FROM G T M _; do
    [ "$FROM" = new ] || continue
    case " $OLD " in
      *" $T "*) DATA="$BASE/c6_data --splits $B/c6_setup_splits.tsv" ;;
      *) DATA="$BASE/c6x_data --splits $SPLITS" ;;
    esac
    job "adapt_${G}_${T}_$M" gpu 4 "$PY scripts/c6x_adapt.py train $RATES --regime $G --target $T --model $M --root $DATA --c6-frozen $B --frozen $FROZEN --c5-readouts $BASE/c5v_readouts --refits $REFITS --out $ADAPT --workers 8"
    JOBS="$JOBS adapt_${G}_${T}_$M"
  done 3< "$O/adapt_cases.tsv"
fi
wait_jobs '^c6x_adapt_'
for S in $JOBS; do done_step "$S"; done
wait_jobs '^c6x_(noise_vision|checks_vision|resample|kt_readout|parc|tie_correction)\.sbatch$'
for S in kt_readout parc tie_correction noise_vision checks_vision; do done_step "$S"; done
[ ! -e "$L/resample.job" ] || done_step resample
status
say "ALL STEPS ENDED"
