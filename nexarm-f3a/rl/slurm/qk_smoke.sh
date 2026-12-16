#!/usr/bin/env bash
# Whole Queens Kiss pipeline in miniature on the debug L20 (< 20 min): collect -> BC -> SAC -> residual
# -> GIF. Run on the login node:
#   srun -p debug --gres=shard:l20dbg:1 --cpus-per-task=4 --time=00:20:00 \
#        bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_smoke.sh
set -euo pipefail
source "$(dirname "$0")/qk_common.sh"
S=outputs/rl/qk_smoke
rm -rf "$S"
mkdir -p "$S"
W=4
t0=$(date +%s)
$PY rl/qk_collect_demos.py --kind sac --n-success 2 --max-episodes 8 --workers $W --out $S/demos.npz
$PY rl/qk_collect_demos.py --kind residual --n-success 1 --max-episodes 6 --workers $W --out $S/demos_res.npz
echo "== collect done after $(( $(date +%s) - t0 )) s"
$PY rl/qk_train.py --mode bc --seed 0 --bc-steps 300 --eval-episodes 4 --workers $W --demos $S/demos.npz \
    --out-dir $S/bc
echo "== bc done after $(( $(date +%s) - t0 )) s"
$PY rl/qk_train.py --mode sac --seed 0 --steps 800 --eval-every 400 --eval-episodes 4 --workers $W \
    --warmup 200 --actor-delay 200 --bc-reg 1.0 --bc-reg-end 0.1 --bc-reg-steps 400 \
    --bc $S/bc/policy.pt --demos $S/demos.npz --out-dir $S/sac
echo "== sac done after $(( $(date +%s) - t0 )) s"
$PY rl/qk_train.py --mode residual --seed 0 --steps 600 --eval-every 300 --eval-episodes 4 --workers $W \
    --warmup 200 --actor-delay 200 --demos $S/demos_res.npz --out-dir $S/residual
echo "== residual done after $(( $(date +%s) - t0 )) s"
$PY rl/qk_evaluate.py eval --policy $S/sac/policy.pt --episodes 4 --eval-seed 9000 --workers $W
$PY rl/qk_evaluate.py gif --a $S/bc/policy.pt --b $S/sac/policy.pt --episode 0 --out $S/bc_vs_sac.gif
echo "== smoke test passed in $(( $(date +%s) - t0 )) s"
