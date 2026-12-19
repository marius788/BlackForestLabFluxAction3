#!/usr/bin/env bash
# Each call uses a new dataset name. Throttle the array and submit training separately.
set -euo pipefail
: "${QK_ROOT:?}" "${CALIBRATION:?}"
cd "$QK_ROOT"
name=${1:?name}
shards=${2:-20}
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]]
mkdir -p nexarm-f3a/outputs
mkdir "nexarm-f3a/outputs/$name"
export QK_ROOT CALIBRATION name
concurrency=${QKV_CONCURRENCY:-2}
sbatch --parsable --nice=10000 --array="0-$((shards-1))%$concurrency" --time=02:00:00 -p gpu0 --gres=gpu:l20:1 --cpus-per-task=4 --mem=12G \
  -J qkv_data -o 'logs/%x-%A-%a.log' --wrap='bash nexarm-f3a/vision/slurm/job.sbatch synthetic "outputs/$name/shard-$SLURM_ARRAY_TASK_ID" --calibration "$CALIBRATION" --seed 48 --start "$((1000*SLURM_ARRAY_TASK_ID))" --count 1000'
