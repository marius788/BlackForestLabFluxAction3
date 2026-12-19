#!/usr/bin/env bash
#SBATCH -J qk_p2
#SBATCH -p gpu0
#SBATCH --gres=shard:l20:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=20G
#SBATCH --time=12:00:00
#SBATCH -o /data/keckmarius/queens_kiss/logs/%x_%A_%a.log
# Queens Kiss phase 2 ("model 2", rl/qk_phase2_train.py). State-based: the simulation runs on the CPUs,
# the small MLPs need only a GPU shard.
#   sbatch --array=0-4 qk_phase2.sbatch train --steps 300000      one seed per array index
#   sbatch qk_phase2.sbatch base                                  scripted base alone ("before RL")
#   sbatch qk_phase2.sbatch eval --policy <policy.pt> ...         one more sweep of an existing policy
# Optional: QK_RUN_NAME=<dir> -> outputs/rl/<dir>/seed<k> (ablations), QK_SWEEP_EPISODES (default 200),
# QK_SWEEP_GRIP="0 6": gripper delays (frames) of the final sweeps (default 0; files of delay n end _grip<n>).
# Nothing is overwritten: train refuses a non-empty run directory, eval an existing result file.
set -euo pipefail
source /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_common.sh
MODE=${1:?train or base}
shift
W=15
N_RE=${QK_SWEEP_EPISODES:-200}
if [ "$MODE" = "base" ]; then
    $PY rl/qk_phase2_train.py eval --base-only --episodes "$N_RE" --workers $W "$@"
    exit 0
fi
if [ "$MODE" = "eval" ]; then
    $PY rl/qk_phase2_train.py eval --episodes "$N_RE" --workers $W "$@"
    exit 0
fi
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=outputs/rl/${QK_RUN_NAME:-qk_p2_residual}/seed${SEED}
$PY rl/qk_phase2_train.py train --seed "$SEED" --workers $W --out-dir "$OUT" "$@"

# Fresh scenarios (eval seed 9100, never used for checkpoint selection) at fixed measurement errors:
# final policy and best training checkpoint, at every gripper delay of QK_SWEEP_GRIP. Must not fail the job.
BEST=$($PY -c "import json,sys; h=json.load(open(sys.argv[1])); s=h['succ']; print(h['steps'][s.index(max(s))])" \
    "$OUT/hist.json") || BEST=""
for G in ${QK_SWEEP_GRIP:-0}; do
    $PY rl/qk_phase2_train.py eval --policy "$OUT/policy.pt" --episodes "$N_RE" --workers $W --grip-delay-frames "$G" \
        || echo "sweep of $OUT/policy.pt (gripper delay $G) failed"
    if [ -n "$BEST" ]; then
        $PY rl/qk_phase2_train.py eval --policy "$(printf '%s/ckpt/step_%06d.pt' "$OUT" "$BEST")" \
            --episodes "$N_RE" --workers $W --grip-delay-frames "$G" \
            || echo "sweep of the best checkpoint of $OUT (gripper delay $G) failed"
    fi
done
