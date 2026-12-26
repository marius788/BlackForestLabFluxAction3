#!/usr/bin/env bash
#SBATCH -J qkv_stability
#SBATCH -p gpu0
#SBATCH --gres=gpu:l20:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --nice=10000
#SBATCH -o logs/%x-%A-%a.log
set -euo pipefail
: "${QK_ROOT:?}" "${MODEL1:?}" "${MODEL2:?}" "${VISION:?}" "${TRIAL_SEED:?}"
source <(tr -d '\r' < "$QK_ROOT/nexarm-f3a/rl/slurm/qk_common.sh")
trial=${SLURM_ARRAY_TASK_ID:-0}
for retry in 0 20; do
  "$PY" -m vision.live_trials "outputs/retry-$retry/scenario-$trial" \
    --model1 "$MODEL1" --model2 "$MODEL2" --weights "$VISION" --device cuda --headless \
    --start "$trial" --episodes 1 --seed "$TRIAL_SEED" --retry-steps "$retry" --trace
done
