#!/usr/bin/env bash
#SBATCH -J qkv_demo
#SBATCH -p gpu0
#SBATCH --gres=gpu:l20:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --nice=10000
#SBATCH -o logs/%x-%A-%a.log
set -euo pipefail
: "${QK_ROOT:?}" "${MODEL1:?}" "${MODEL2:?}" "${VISION:?}"
bash "$QK_ROOT/nexarm-f3a/vision/slurm/job.sbatch" pipeline_demo \
    "outputs/scenario-${SLURM_ARRAY_TASK_ID:-0}" --model1 "$MODEL1" --model2 "$MODEL2" \
    --weights "$VISION" --device cuda --scenario "${SLURM_ARRAY_TASK_ID:-0}"
