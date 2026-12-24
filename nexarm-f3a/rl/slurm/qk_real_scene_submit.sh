#!/usr/bin/env bash
# Model 1 (phase 1) for the real arm without the lower push and the placement shift: residual SAC in the
# 'real' scene (measured colours, cameras and board pose, see REAL_QK_DR in rl/qk_env.py), fresh demos of
# an expert that follows the shifted board. Run on the login node after sync_to_sztu.sh:
#   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_real_scene_submit.sh [smoke]
# SCENE=real_sharp: sharper render and fitted wrist camera. SEEDS=0-2: array range.
# STEPS=100000 (default): the 600k run of 2026-12-23 peaked at 35k-55k and fell below 20 % after 250k.
# AFTER=<afterok|afterany>:<job id> delays the real chain.
set -euo pipefail
SCENE=${SCENE:-real}
STEPS=${STEPS:-100000}
# SHIFT=1 trains with a smaller random image shift in its own run dir; DEMOS=<npz> reuses demos.
SHIFT=${SHIFT:-4}
RUN=qk_residual_$SCENE; [ "$SHIFT" = 4 ] || RUN=${RUN}_shift$SHIFT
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
    D=${DEMOS:-outputs/rl/qk_demos_${SCENE}_20261223.npz}
    C=none
    [ -n "${DEMOS:-}" ] || C=$(sbatch --parsable $SHORT ${AFTER:+--dependency=$AFTER} -J qk_c_real qk_collect.sbatch residual --scene $SCENE --workers 8 --refresh-screen --n-success 160 --out $D)
    R=$(sbatch --parsable --time=05:00:00 --array=${SEEDS:-0-2} -J qk_r_real $([ "$C" = none ] || echo --dependency=afterok:$C) \
        --export=ALL,QK_RUN_NAME=$RUN qk_train.sbatch residual --scene $SCENE --steps $STEPS --shift-pad $SHIFT --demos $D $BC)
fi
echo "submitted: collect $C | residual $R"
