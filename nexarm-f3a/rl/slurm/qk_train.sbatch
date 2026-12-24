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
# Optional environment (sbatch --export=ALL,...):
#   QK_RUN_NAME=<dir>        output dir outputs/rl/<dir>/seed<k> (default qk_<mode>), e.g. for ablations
#   QK_REEVAL_STEPS="300000" also re-evaluate these checkpoints on the fresh scenarios (long runs)
set -euo pipefail
source /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_common.sh
MODE=${1:?bc, sac or residual}
shift
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=outputs/rl/${QK_RUN_NAME:-qk_${MODE}}/seed${SEED}
source rl/slurm/qk_guard.sh
LOG=/data/keckmarius/queens_kiss/logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-4294967294}.log
run_guarded "$LOG" $PY rl/qk_train.py --mode "$MODE" --seed "$SEED" --workers 8 --out-dir "$OUT" "$@"

# Re-evaluate the final and the best checkpoint on fresh scenarios (eval seed 9000 is never used for
# checkpoint selection; training evals use 7000). Writes <policy>_eval200.json next to the policy.
# Must not fail the job: the SAC array waits for the BC array with afterok.
N_RE=${QK_REEVAL_EPISODES:-200}
if [ "$N_RE" -gt 0 ] && [ -f "$OUT/policy.pt" ]; then
    REEVAL="timeout 1200 $PY rl/qk_evaluate.py eval --episodes $N_RE --eval-seed 9000 --workers 8"
    $REEVAL --policy "$OUT/policy.pt" || echo "re-eval of $OUT/policy.pt failed"
    if [ -d "$OUT/ckpt" ]; then
        BEST=$($PY -c "import json,sys; h=json.load(open(sys.argv[1])); s=h['succ']; print(h['steps'][s.index(max(s))])" \
            "$OUT/hist.json") && $REEVAL --policy "$(printf '%s/ckpt/step_%06d.pt' "$OUT" "$BEST")" \
            || echo "re-eval of the best checkpoint of $OUT failed"
    fi
    # Long runs: also the checkpoint at STEP and the best checkpoint up to STEP (comparison with shorter runs)
    for STEP in ${QK_REEVAL_STEPS:-}; do
        $REEVAL --policy "$(printf '%s/ckpt/step_%06d.pt' "$OUT" "$STEP")" || echo "re-eval of step $STEP of $OUT failed"
        BEST=$($PY -c "import json,sys; h=json.load(open(sys.argv[1])); p=[(st,s) for st,s in zip(h['steps'],h['succ']) if st<=int(sys.argv[2])]; print(max(p,key=lambda x:x[1])[0])" \
            "$OUT/hist.json" "$STEP") && [ ! -f "$(printf '%s/ckpt/step_%06d_eval%d.json' "$OUT" "$BEST" "$N_RE")" ] \
            && $REEVAL --policy "$(printf '%s/ckpt/step_%06d.pt' "$OUT" "$BEST")" || true
    done
fi
