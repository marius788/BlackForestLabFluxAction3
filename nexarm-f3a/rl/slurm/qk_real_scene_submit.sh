#!/usr/bin/env bash
# Model 1 (phase 1) for the real arm without the lower push and the placement shift: residual SAC in the
# 'real' scene (measured colours, cameras and board pose, see REAL_QK_DR in rl/qk_env.py), fresh demos of
# an expert that follows the shifted board. Run on the login node after sync_to_sztu.sh:
#   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_real_scene_submit.sh [smoke]
# SCENE=real_sharp: sharper render and fitted wrist camera. SEEDS=0-2: array range.
# AFTER=<afterok|afterany>:<job id> delays the real chain.
set -euo pipefail
SCENE=${SCENE:-real}
cd /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm
# short jobs: debug partition (30 min, own GPU), small enough to start next to the long runs
SHORT="-p debug --gres=gpu:l20dbg:1 --mem=20G --time=00:30:00"
BC="--bc-reg 1.0 --bc-reg-end 0.5 --bc-reg-steps 100000 --actor-delay 20000 --init-alpha 0.01"
if [ "${1:-}" = "smoke" ]; then
    D=outputs/rl/qk_demos_${SCENE}_smoke.npz
    C=$(sbatch --parsable $SHORT -J qk_c_smoke qk_collect.sbatch residual --scene $SCENE --workers 8 --n-success 6 --max-episodes 16 --out $D)
    R=$(sbatch --parsable $SHORT --array=0 -J qk_r_smoke --dependency=afterok:"$C" \
        --export=ALL,QK_RUN_NAME=qk_${SCENE}_smoke,QK_REEVAL_EPISODES=8 qk_train.sbatch residual --scene $SCENE \
        --steps 1200 --eval-every 600 --eval-episodes 8 --warmup 100 --demos $D $BC --actor-delay 300)
else
    D=outputs/rl/qk_demos_${SCENE}_20261223.npz
    C=$(sbatch --parsable $SHORT ${AFTER:+--dependency=$AFTER} -J qk_c_real qk_collect.sbatch residual --scene $SCENE --workers 8 --refresh-screen --n-success 160 --out $D)
    R=$(sbatch --parsable --time=20:00:00 --array=${SEEDS:-0-2} -J qk_r_real --dependency=afterok:"$C" \
        --export=ALL,QK_RUN_NAME=qk_residual_$SCENE,QK_REEVAL_STEPS=300000 qk_train.sbatch residual --scene $SCENE --steps 600000 --demos $D $BC)
fi
echo "submitted: collect $C | residual $R"
