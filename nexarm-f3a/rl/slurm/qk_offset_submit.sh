#!/usr/bin/env bash
# Vision-Residual-SAC with random board and camera offsets, so that the policy needs neither the
# lower push nor the placement shift on the real arm. Run on the login node after sync_to_sztu.sh:
#   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_offset_submit.sh
# Collects fresh demos first: qk_demos_residual.npz of 2026-12-16 predates the measured King mass and
# the board magnets. The expert replays its track blindly in phase 1, so the demos keep the small offsets.
set -euo pipefail
cd /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm
DEMOS=outputs/rl/qk_demos_residual_20261223.npz
C=$(sbatch --parsable -J qk_collect_off qk_collect.sbatch residual --refresh-screen --out "$DEMOS")
R=$(sbatch --parsable --array=0-2 -J qk_res_off --dependency=afterok:"$C" \
    --export=ALL,QK_RUN_NAME=qk_residual_off qk_train.sbatch residual --steps 600000 --demos "$DEMOS" \
    --board-offset-mm 15 --camera-pos-mm 3 --camera-rot-deg 2)
echo "submitted: collect $C | residual $R (seeds 0-2)"
