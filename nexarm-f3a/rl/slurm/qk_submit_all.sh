#!/usr/bin/env bash
# Submit the whole Queens Kiss pipeline on gpu0 with dependencies (run on the login node):
#   collect sac demos -> Vision-BC x3 -> Vision-SAC x3 --+
#   collect residual demos -> Vision-Residual-SAC x3 ----+--> plots + GIFs
#   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_submit_all.sh [SAC_STEPS]
set -euo pipefail
cd /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm
STEPS=${1:-150000}
# Vision-SAC collapse protection (see rl/qk_train.py docstring); residual keeps the 2026-12-16 settings
SAC_PROTECT="--bc-reg 1.0 --bc-reg-end 0.1 --bc-reg-steps 100000 --actor-delay 20000 --init-alpha 0.01"
C1=$(sbatch --parsable -J qk_collect_sac qk_collect.sbatch sac)
C2=$(sbatch --parsable -J qk_collect_res qk_collect.sbatch residual)
B=$(sbatch --parsable -J qk_bc --array=0-2 --time=03:00:00 --dependency=afterok:$C1 qk_train.sbatch bc)
S=$(sbatch --parsable -J qk_sac --array=0-2 --dependency=afterok:$B qk_train.sbatch sac --steps "$STEPS" $SAC_PROTECT)
R=$(sbatch --parsable -J qk_residual --array=0-2 --dependency=afterok:$C2 qk_train.sbatch residual --steps "$STEPS")
P=$(sbatch --parsable --dependency=afterany:$S:$R qk_report.sbatch)
cat <<EOF
submitted: collect_sac $C1 | collect_res $C2 | bc $B | sac $S | residual $R | report $P
monitor:
  squeue -u \$USER -o '%.12i %.14j %.2t %.10M %.12l %R'
  tail -f /data/keckmarius/queens_kiss/logs/qk_collect_sac_$C1.log
  tail -f /data/keckmarius/queens_kiss/logs/qk_sac_${S}_0.log
  grep -h 'eval success' /data/keckmarius/queens_kiss/logs/qk_{sac,residual}_*.log | tail
EOF
