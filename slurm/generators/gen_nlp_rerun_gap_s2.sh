#!/bin/bash
set -euo pipefail
ROOT=${ROOT:-/projects/algl/dai.hany}
CODE=$ROOT/studentbert/code
S2=$ROOT/task4/rerun_gap_s2
T4PY=$ROOT/envs/t4/bin/python
Q=$CODE/queue_gap2
ME="${USER:-$(id -un)}"

[ -x "$T4PY" ] || { echo "ABORT: no $T4PY"; exit 1; }
md5sum "$CODE/scripts/task4_early_ft.py" | grep -q '^9c87a401c955fc90aca772e5c17cbf08 ' || { echo "ABORT: scripts/task4_early_ft.py is not the pinned version"; exit 1; }
md5sum "$CODE/scripts/task4_early_ft_det.py" | grep -q '^9a6487a5ec294ea2b50b77b6d471fa73 ' || { echo "ABORT: scripts/task4_early_ft_det.py is not the pinned version"; exit 1; }
[ -e "$S2" ] && { echo "ABORT: $S2 exists; stage 2 writes fresh folders only"; exit 1; }
if ! running=$(squeue -h -u "$ME" -o %j); then
  echo "ABORT: squeue failed, so running jobs are unknown; nothing written" >&2
  exit 1
fi
if grep -q '^t4gap2_' <<< "$running"; then
  echo "ABORT: a t4gap2 job is in squeue; nothing written"
  exit 1
fi

mkdir -p "$S2/logs" "$Q"
rm -f "$Q"/*.sbatch
n=0
for cfg in "K1:roberta-base:mnli:mean:42" "K2:roberta-base:rte:cls:7" "K3:cardiffnlp/twitter-roberta-base:qnli:cls:6" "K4:roberta-base:rte:mean:42"; do
  IFS=: read -r id model task pooling seed <<< "$cfg"
  name="t4gap2_${id}"
  {
    echo '#!/bin/bash'
    echo "#SBATCH --job-name=${name}.sbatch"
    echo '#SBATCH --partition=gpu'
    echo '#SBATCH --exclude=d1020'
    echo '#SBATCH --gres=gpu:v100-sxm2:1'
    echo '#SBATCH --cpus-per-task=8'
    echo '#SBATCH --mem=32G'
    echo '#SBATCH --time=01:00:00'
    echo "#SBATCH --output=$S2/logs/%x_%j.log"
    echo 'set -uo pipefail'
    echo "cd $CODE"
    echo "export HF_HOME=$ROOT/hf_cache PYTHONPATH=. PYTHONUNBUFFERED=1"
    echo 'unset CUBLAS_WORKSPACE_CONFIG'
    echo 'echo "host: $(hostname)"'
    echo 'echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"'
    echo 'for arm in p1 d1 p2 d2 p3; do'
    echo '  case $arm in p*) script=scripts/task4_early_ft.py ;; *) script=scripts/task4_early_ft_det.py ;; esac'
    echo "  $T4PY \$script --model $model --task $task --pooling $pooling --seed $seed --epochs 3 --out_dir $S2/\$arm"
    echo '  echo "arm $arm exit $?"'
    echo 'done'
  } > "$Q/${name}.sbatch"
  n=$((n + 1))
done
echo "jobs written: $n in $Q; logs in $S2/logs"
