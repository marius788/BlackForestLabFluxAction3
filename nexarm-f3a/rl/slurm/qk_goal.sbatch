#!/usr/bin/env bash
#SBATCH -J qk_goal
#SBATCH -p gpu0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH -o /data/keckmarius/queens_kiss/logs/%x_%A_%a.log
# Queens Kiss on free squares (rl/qk_goal_train.py); submitted by qk_goal_submit.sh. First argument:
#   collect   demos of the scripted expert on the training pairs
#   train     one seed (= array index) of residual SAC, then the final test
#   bc        the same network trained only on the demos, then the same final test: what does the RL add?
#   practice  one seed of learning by practising without a base track (rl/qk_goal_practice.py), then the final test
# Further arguments go to the script. QK_RUN_NAME: folder in outputs/rl, QK_REEVAL_EPISODES: size of the test,
# QK_TEST_PAIRS: pairs of the final test, QK_INIT: run (folder in outputs/rl) whose cloned policy the RL starts from.
set -euo pipefail
source "${QK_ROOT:-/data/keckmarius/queens_kiss}/nexarm-f3a/rl/slurm/qk_common.sh"
WHAT=${1:?collect, train, bc or practice}
shift
source rl/slurm/qk_guard.sh
LOG=/data/keckmarius/queens_kiss/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-4294967294}.log
if [ "$WHAT" = collect ]; then
    run_guarded "$LOG" $PY rl/qk_goal_train.py collect --workers 8 "$@"
    exit
fi
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=outputs/rl/${QK_RUN_NAME:-qk_goal}/seed${SEED}
if [ "$WHAT" = bc ]; then
    $PY rl/qk_goal_train.py bc --seed "$SEED" --out-dir "$OUT" "$@"
    BEST=$OUT/policy.pt
elif [ "$WHAT" = practice ]; then
    run_guarded "$LOG" $PY rl/qk_goal_practice.py --seed "$SEED" --workers "${SLURM_CPUS_PER_TASK:-8}" \
        --out-dir "$OUT" --init "outputs/rl/$QK_INIT/seed$SEED/policy.pt" "$@"
    BEST=$($PY rl/qk_goal_train.py best "$OUT")
else
    run_guarded "$LOG" $PY rl/qk_goal_train.py train --seed "$SEED" --workers 8 --out-dir "$OUT" \
        ${QK_INIT:+--init outputs/rl/$QK_INIT/seed$SEED/policy.pt} "$@"
    BEST=$($PY rl/qk_goal_train.py best "$OUT")
fi

# Final test with new random numbers. The checkpoint was chosen on the training pairs only; track and expert drive the
# same episodes, so every episode can be compared. best.pt is the one for the arm. The time limit keeps a hanging
# test from blocking the GPU.
N=${QK_REEVAL_EPISODES:-200}
echo "final test of $BEST"
cp "$BEST" "$OUT/best.pt"
for PAIRS in ${QK_TEST_PAIRS:-test train}; do
    run_guarded "$LOG" timeout 1500 $PY rl/qk_goal_env.py eval --policy "$BEST" --what track expert --pairs $PAIRS \
        --episodes "$N" --workers "${SLURM_CPUS_PER_TASK:-8}" --out "$OUT/final_$PAIRS.json" ||
        echo "final test on the $PAIRS pairs failed"
done
