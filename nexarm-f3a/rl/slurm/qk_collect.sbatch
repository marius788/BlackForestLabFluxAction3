#!/usr/bin/env bash
#SBATCH -J qk_collect
#SBATCH -p gpu0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH -o /data/keckmarius/queens_kiss/logs/%x_%j.log
# Scripted-expert vision demos. First argument: sac (-> qk_demos_vision.npz) or residual
# (-> qk_demos_residual.npz); further arguments go to qk_collect_demos.py.
set -euo pipefail
source /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_common.sh
KIND=${1:-sac}
shift || true
if [ "$KIND" = "sac" ]; then N=120; else N=80; fi
$PY rl/qk_collect_demos.py --kind "$KIND" --n-success $N --max-episodes 800 --workers 16 --noise 0.05 "$@"
