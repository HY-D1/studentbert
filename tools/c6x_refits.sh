#!/usr/bin/env bash
set -uo pipefail

BASE="${BASE:-/projects/algl/dai.hany}"
CODE="${CODE:-$BASE/studentbert/code}"
PY="${PY:-$BASE/envs/qt/bin/python}"
ME="${USER:-$(id -un)}"
SLEEP="${SLEEP:-60}"
LOCK="${LOCK:-/tmp/${ME}_c6x_refits.lock}"
W="$BASE/c6x_refit_tries"
REFITS="$BASE/c6x_refits"
STEPS="$BASE/c6x_steps"
B=benchmark_final

say() { echo "$(date '+%F %T') $*"; }

stop() {
  say "ABORT: $*"
  exit 1
}

in_queue() {
  local jobs
  until jobs=$(squeue -h -u "$ME" -o %j); do sleep "$SLEEP"; done
  grep -qE "$1" <<< "$jobs"
}

usable() {
  local state
  until state=$(sinfo -N -h -p short -n "$1" -o %t); do sleep "$SLEEP"; done
  state=$(head -1 <<< "$state")
  case "$state" in ""|*[*~]|down*|drain*|drng*|fail*|maint*|unk*|inval*|no_respond*|pow*) ;; *) return 0 ;; esac
  say "$1: state ${state:-not in the short partition}, skipped"
  return 1
}

free_c3() {
  local nodes
  until nodes=$(sinfo -N -h -p short -o '%N %t %c'); do sleep "$SLEEP"; done
  awk '$1 ~ /^c3/ && $3 == 20 && $2 ~ /^(idle|mix)-?$/ {print $1}' <<< "$nodes" | sort -u | head -2
}

attempt() {
  local Z="$1" T="$2" N="$3" OUT="$W/$1_$2_$3" NAME="rf_$1_$2_$3" try sub
  for try in 1 2; do
    [ -s "$OUT/refit_$Z.jsonl" ] && return 0
    if ! in_queue "^$NAME\.sbatch$"; then
      grep -qs 'refit differs from the record by' "$W/$NAME"_*.log && return 1
      say "$Z $T on $N, try $try"
      for sub in 1 2 3 4 5; do
        sbatch -p short -w "$N" --time=08:00:00 --cpus-per-task=8 --mem=32G --job-name="$NAME.sbatch" \
          --output="$W/${NAME}_%j.log" --wrap="cd $CODE && hostname && lscpu | grep 'Model name'; PYTHONPATH=. $PY analysis/paperB_vision_resample.py refit --features $BASE/c6_features/$Z --frozen $B --zoo $Z --targets $T --out $OUT" && break
        sleep "$SLEEP"
        in_queue "^$NAME\.sbatch$" && break
        [ "$sub" -lt 5 ] || stop "sbatch refuses $NAME; rerun this command later"
      done
    fi
    while in_queue "^$NAME\.sbatch$"; do sleep "$SLEEP"; done
    sleep "$SLEEP"
  done
  [ -s "$OUT/refit_$Z.jsonl" ] && return 0
  grep -qs 'refit differs from the record by' "$W/$NAME"_*.log || say "OTHER ERROR: $Z $T on $N, see $W/${NAME}_*.log"
  return 1
}

settle() {
  local Z="$1" T="$2" N
  shift 2
  if [ -s "$W/${Z}_$T.node" ]; then
    say "ACCEPTED before: $Z $T on $(cat "$W/${Z}_$T.node")"
    return
  fi
  for N in "$@"; do
    usable "$N" || [ -s "$W/${Z}_${T}_$N/refit_$Z.jsonl" ] || continue
    if attempt "$Z" "$T" "$N"; then
      echo "$N" > "$W/${Z}_$T.node"
      say "ACCEPTED: $Z $T on $N"
      return
    fi
    say "not accepted: $Z $T on $N"
  done
  say "NO NODE LEFT: $Z $T"
}

merge() {
  local Z="$1" WANT="$2" T D
  if [ -e "$STEPS/refit_$Z.ok" ]; then
    say "refit_$Z: done before"
    return
  fi
  for T in cifar100 pets eurosat bloodmnist; do
    if [ ! -s "$W/${Z}_$T.node" ]; then
      say "NOT MERGED: $Z, $T has no accepted refit"
      return 1
    fi
  done
  in_queue "^c6x_refit_$Z\.sbatch$" && stop "the runner is refitting $Z now; rerun this command later"
  mkdir -p "$REFITS/readouts"
  : > "$W/refit_$Z.jsonl"
  for T in cifar100 pets eurosat bloodmnist; do
    D="$W/${Z}_${T}_$(cat "$W/${Z}_$T.node")"
    cp -R "$D/readouts/." "$REFITS/readouts/" || stop "copy of $D failed"
    cat "$D/refit_$Z.jsonl" >> "$W/refit_$Z.jsonl"
  done
  [ "$(wc -l < "$W/refit_$Z.jsonl")" -eq "$WANT" ] || stop "$W/refit_$Z.jsonl does not hold $WANT readouts"
  { cp "$W/refit_$Z.jsonl" "$REFITS/refit_$Z.jsonl.part" && mv "$REFITS/refit_$Z.jsonl.part" "$REFITS/refit_$Z.jsonl" \
    && touch "$STEPS/refit_$Z.ok"; } || stop "the log of $Z could not be written to $REFITS"
  say "MERGED: $Z, $WANT readouts, log md5 $(md5sum < "$REFITS/refit_$Z.jsonl" | cut -d' ' -f1)"
}

cd "$CODE" || exit 1
mkdir -p "$W"
exec 7>"$LOCK"
flock -n 7 || stop "another c6x_refits.sh holds $LOCK"
say "start on $(hostname), code $(git rev-parse --short HEAD)"
[ -e "$W/c3_nodes" ] || { free_c3 > "$W/c3_nodes.part" && mv "$W/c3_nodes.part" "$W/c3_nodes"; }
read -r -d '' -a C3 < "$W/c3_nodes" || true
say "free 20-CPU nodes: ${C3[*]:-none}"
settle standard pets d0142 d0146
settle standard eurosat d0142 d0146
settle standard bloodmnist d0146 d0142
settle hetero cifar100 d0142 d0146 c0625
settle hetero pets ${C3[@]+"${C3[@]}"} d0142
settle hetero eurosat d0038 d0031
settle hetero bloodmnist d0142 d0146
settle standard cifar100 d0097 d0038 d0142
merge standard 44
merge hetero 48
tail -n +1 "$W"/rf_*.log
say "REFITS ENDED"
