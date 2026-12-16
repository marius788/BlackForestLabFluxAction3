#!/usr/bin/env bash
#SBATCH -J qk_train
#SBATCH -p gpu0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH -o /data/keckmarius/queens_kiss/logs/%x_%A_%a.log
# One seed (= array index) of one method. First argument: bc | sac | residual; further arguments go
# to qk_train.py, e.g.  sbatch --array=0-2 -J qk_sac qk_train.sbatch sac --steps 150000
set -euo pipefail
source /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_common.sh
MODE=${1:?bc, sac or residual}
shift
SEED=${SLURM_ARRAY_TASK_ID:-0}
$PY rl/qk_train.py --mode "$MODE" --seed "$SEED" --workers 8 "$@"

# Re-evaluate the final and the best checkpoint on fresh scenarios (eval seed 9000 is never used for
# checkpoint selection; training evals use 7000). Writes <policy>_eval200.json next to the policy.
# Must not fail the job: the SAC array waits for the BC array with afterok.
N_RE=${QK_REEVAL_EPISODES:-200}
OUT=outputs/rl/qk_${MODE}/seed${SEED}
if [ "$N_RE" -gt 0 ] && [ -f "$OUT/policy.pt" ]; then
    REEVAL="$PY rl/qk_evaluate.py eval --episodes $N_RE --eval-seed 9000 --workers 8"
    $REEVAL --policy "$OUT/policy.pt" || echo "re-eval of $OUT/policy.pt failed"
    if [ -d "$OUT/ckpt" ]; then
        BEST=$($PY -c "import json,sys; h=json.load(open(sys.argv[1])); s=h['succ']; print(h['steps'][s.index(max(s))])" \
            "$OUT/hist.json") && $REEVAL --policy "$(printf '%s/ckpt/step_%06d.pt' "$OUT" "$BEST")" \
            || echo "re-eval of the best checkpoint of $OUT failed"
    fi
fi
