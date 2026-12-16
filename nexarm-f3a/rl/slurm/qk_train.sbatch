#!/usr/bin/env bash
#SBATCH -J qk_train
#SBATCH -p gpu0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH -o /data/keckmarius/queens_kiss/logs/%x_%A_%a.log
# One seed (= array index) of one method. First argument: bc | sac | residual; further arguments go
# to qk_train.py, e.g.  sbatch --array=0-2 -J qk_sac qk_train.sbatch sac --steps 150000
set -euo pipefail
source /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_common.sh
MODE=${1:?bc, sac or residual}
shift
SEED=${SLURM_ARRAY_TASK_ID:-0}
$PY rl/qk_train.py --mode "$MODE" --seed "$SEED" --workers 8 "$@"
