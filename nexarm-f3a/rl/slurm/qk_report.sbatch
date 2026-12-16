#!/usr/bin/env bash
#SBATCH -J qk_report
#SBATCH -p gpu0
#SBATCH --gres=shard:l20:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o /data/keckmarius/queens_kiss/logs/%x_%j.log
# Learning curves (mean +- std over seeds), fresh-scenario re-eval table + before/after GIFs
# (Vision-BC vs Vision-SAC, vs residual).
set -euo pipefail
source /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_common.sh
O=outputs/rl
$PY rl/qk_evaluate.py plot
$PY rl/qk_evaluate.py reeval || echo "re-eval table failed"
for s in 0 1 2; do
    [ -f $O/qk_bc/seed$s/policy.pt ] && [ -f $O/qk_sac/seed$s/policy.pt ] || continue
    $PY rl/qk_evaluate.py gif --a $O/qk_bc/seed$s/policy.pt --b $O/qk_sac/seed$s/policy.pt --out $O/qk_bc_vs_sac_seed$s.gif
    break
done
for s in 0 1 2; do
    [ -f $O/qk_bc/seed$s/policy.pt ] && [ -f $O/qk_residual/seed$s/policy.pt ] || continue
    $PY rl/qk_evaluate.py gif --a $O/qk_bc/seed$s/policy.pt --b $O/qk_residual/seed$s/policy.pt --out $O/qk_bc_vs_residual_seed$s.gif
    break
done
