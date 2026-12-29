#!/usr/bin/env bash
set -uo pipefail

CASES="${1:-}"
export BASE="${BASE:-/projects/algl/dai.hany}"
export CODE="${CODE:-$BASE/studentbert/code}"
export RUNS="${RUNS:-$BASE/c6x_seed_runs}"
export Q="${Q:-/tmp/${USER:-$(id -un)}_queue_c6x_seeds}"

if [ ! -f "$CASES" ]; then
  echo "usage: bash slurm/generators/gen_c6x_seeds.sh <cases.tsv from scripts/c6x_seeds.py cases>"
  exit 1
fi
if [ ! -f "$CODE/scripts/c6x_seeds.py" ]; then
  echo "MISSING: $CODE/scripts/c6x_seeds.py"
  exit 1
fi
if ! awk -F'\t' 'NR > 1 && ($1 != "seeds" || $6 != "3 4") {bad = 1} END {exit bad || NR < 2}' "$CASES"; then
  echo "ABORT: $CASES is not a c6x_seeds.py table"
  exit 1
fi
bash "$(dirname "$0")/gen_c6x.sh" "$CASES" || exit 1
for f in "$Q"/*.sbatch; do
  [ -e "$f" ] || continue
  sed -e 's# scripts/c6x_finetune\.py # scripts/c6x_seeds.py train #' \
    -e 's/^#SBATCH --exclude=c0615$/#SBATCH --exclude=c0615,d1025/' "$f" > "$f.part" \
    && mv "$f.part" "$f" || exit 1
done
