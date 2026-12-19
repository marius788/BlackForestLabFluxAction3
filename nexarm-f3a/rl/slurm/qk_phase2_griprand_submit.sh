#!/usr/bin/env bash
# Queens Kiss model 2 with a randomized gripper dead time (run on the login node after sync_to_sztu.sh).
# Why: the residual SAC of 2026-12-19 tuned its release to the simulated gripper, which lets go 3-5 frames
# earlier than the real one; with the gripper 200 ms (6 frames) late it fell back to the base
# (outputs/experiments/2026-12-19_qk_model2/grip_robustness). Here the delay is drawn per episode, uniform over 0..6 frames.
#
#   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_phase2_griprand_submit.sh [STEPS]   (default 1000000)
#   QK_GRIP_RANGE=0,6  QK_RUN_NAME=qk_p2_griprand  QK_TIME=12:00:00  QK_NO_EXTRA=1 (only the training jobs)
#
#   griprand x5  residual SAC as the main run (measurement error up to 12 mm / 35 deg) + gripper delay range
#                -> outputs/rl/<QK_RUN_NAME>/seed<k>; final sweeps at gripper delay 0 and 6
#   base @6      scripted base at delay 6 -> outputs/rl/qk_p2_base/sweep200_grip6.json
#   old @6       every finished policy of qk_p2_residual and qk_p2_residual_nonoise at delay 6
#                -> policy_sweep200_grip6.json beside it
# Only new files: refuses an existing run directory; eval refuses existing result files (logged, job ends).
set -euo pipefail
ROOT=/data/keckmarius/queens_kiss/nexarm-f3a
cd "$ROOT/rl/slurm"
STEPS=${1:-1000000}
RANGE=${QK_GRIP_RANGE:-0,6}
NAME=${QK_RUN_NAME:-qk_p2_griprand}
TIME=${QK_TIME:-12:00:00}
if [ -e "$ROOT/outputs/rl/$NAME" ]; then
    echo "outputs/rl/$NAME exists - nothing submitted (set QK_RUN_NAME to a new name)" >&2
    exit 1
fi
M=$(QK_RUN_NAME=$NAME QK_SWEEP_GRIP="0 6" sbatch --parsable -J qk_p2_griprand --array=0-4 --time="$TIME" \
    qk_phase2.sbatch train --steps "$STEPS" --grip-delay-range "$RANGE")
echo "submitted: griprand x5 $M ($STEPS steps, gripper delay $RANGE frames, limit $TIME) -> outputs/rl/$NAME"
if [ -z "${QK_NO_EXTRA:-}" ]; then
    if [ ! -e "$ROOT/outputs/rl/qk_p2_base/sweep200_grip6.json" ]; then
        B=$(sbatch --parsable -J qk_p2_base_g6 --time=02:00:00 qk_phase2.sbatch base --grip-delay-frames 6)
        echo "submitted: base @6 $B"
    fi
    for P in "$ROOT"/outputs/rl/qk_p2_residual/seed*/policy.pt "$ROOT"/outputs/rl/qk_p2_residual_nonoise/seed*/policy.pt; do
        [ -f "$P" ] || continue
        [ -e "${P%.pt}_sweep200_grip6.json" ] && continue
        J=$(sbatch --parsable -J qk_p2_old_g6 --time=02:00:00 qk_phase2.sbatch eval --policy "$P" --grip-delay-frames 6)
        echo "submitted: $P @6 $J"
    done
fi
echo "monitor: squeue -u \$USER;  grep -h 'eval success' /data/keckmarius/queens_kiss/logs/qk_p2_griprand_${M}_*.log | tail"
