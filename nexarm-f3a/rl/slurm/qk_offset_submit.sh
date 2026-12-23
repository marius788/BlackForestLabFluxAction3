#!/usr/bin/env bash
# Vision-Residual-SAC with random board and camera offsets, so that the policy needs neither the
# lower push nor the placement shift on the real arm. Run on the login node after sync_to_sztu.sh:
#   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_offset_submit.sh
set -euo pipefail
cd /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm
sbatch --array=0-2 -J qk_res_off --export=ALL,QK_RUN_NAME=qk_residual_off qk_train.sbatch residual \
    --steps 600000 --board-offset-mm 15 --camera-pos-mm 3 --camera-rot-deg 2
