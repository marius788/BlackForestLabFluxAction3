#!/usr/bin/env bash
#SBATCH -J qkv
#SBATCH -p gpu0
#SBATCH --gres=gpu:l20:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --nice=10000
#SBATCH -o logs/%x-%j.log
set -euo pipefail
: "${QK_ROOT:?Set to isolated snapshot}"
[[ "$QK_ROOT" != /data/keckmarius/queens_kiss && -d "$QK_ROOT/nexarm-f3a/vision" ]]
source <(tr -d '\r' < "$QK_ROOT/nexarm-f3a/rl/slurm/qk_common.sh")
export OMP_NUM_THREADS=2
module=$1
shift
case "$module" in
  synthetic|train|evaluate|handover|pipeline_demo) "$PY" -m "vision.$module" "$@" ;;
  *) exit 2 ;;
esac
