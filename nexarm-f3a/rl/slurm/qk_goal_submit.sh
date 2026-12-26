#!/usr/bin/env bash
# Queens Kiss on free squares (rl/qk_goal_train.py): demos, reinforcement learning and the same network trained only on
# the demos as a comparison. The jobs wait for each other, never more than one GPU at a time. Run on the login node
# after sync_to_sztu.sh:
#   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_goal_submit.sh smoke     # all steps in a few minutes
#   bash .../qk_goal_submit.sh                                    # on the computed track: seed 0, 100 000 steps
#   TRACK=no bash .../qk_goal_submit.sh [smoke]                   # without the track: seed 0, 100 rounds of practice
#   SEEDS=1-2 DEMOS=outputs/rl/qk_goal_demos.npz bash .../qk_goal_submit.sh           # two more seeds, one by one
# Without the track the network drives alone. It first learns from demos on 200 pairs of squares; then it practises on
# 1662 pairs and learns from its own successes (rl/qk_goal_practice.py, 24 CPUs for the simulation, ROUNDS=100). The
# final test has the 5 test pairs and 200 new ones.
# AFTER=<afterok|afterany>:<job id> starts the chain after another job. Checkpoints are saved during the training.
set -euo pipefail
cd "${QK_ROOT:-/data/keckmarius/queens_kiss}/nexarm-f3a/rl/slurm"
NAME=qk_goal; FLAG=; MANY=; TESTS="test train"; CLONE=
if [ "${TRACK:-yes}" != yes ]; then
    NAME=qk_goal_no_track; FLAG=--no-track; TESTS="test new"
    MANY="--n-success 600 --max-episodes 900"; CLONE="--steps 40000"
fi
DEMO_FILE=${DEMOS:-outputs/rl/${NAME}_demos.npz}
TRAIN="--steps ${STEPS:-100000}"; PRACTICE="--rounds ${ROUNDS:-100} --hours ${HOURS:-2.5}"; TIME="-p gpu0"; TAG=; ENV=ALL
if [ "${1:-}" = smoke ]; then
    TAG=_smoke; ENV=ALL,QK_REEVAL_EPISODES=10; DEMO_FILE=outputs/rl/${NAME}_demos_smoke.npz; DEMOS=
    MANY="--n-success 16 --max-episodes 24"; CLONE="--steps 500"
    TRAIN="--steps 1200 --eval-every 600 --eval-episodes 8 --warmup 100 --actor-delay 300"
    PRACTICE="--rounds 2 --episodes 48 --updates 200 --eval-every 1 --eval-episodes 24"
fi
# short jobs: debug partition (30 min, own GPU)
SHORT="-p debug --gres=gpu:l20dbg:1 --mem=20G --time=00:30:00"
[ -z "$TAG" ] || TIME=$SHORT
SEEDS=${SEEDS:-0}

job() {                 # job <name> <run folder> <wait for> <sbatch options> <arguments of qk_goal.sbatch>
    sbatch --parsable $4 -J "$1$TAG" ${3:+--dependency=$3} --export="$ENV,QK_RUN_NAME=$2" qk_goal.sbatch $5
}
export QK_TEST_PAIRS=$TESTS
WAIT=${AFTER:-}; C=none
if [ -z "${DEMOS:-}" ]; then
    C=$(job qk_g_demos "" "$WAIT" "$SHORT" "collect $FLAG $MANY --out $DEMO_FILE"); WAIT=afterok:$C
fi
if [ -z "$FLAG" ]; then
    R=$(job qk_g_train $NAME$TAG "$WAIT" "$TIME --array=$SEEDS%1" "train $TRAIN --demos $DEMO_FILE")
    B=$(job qk_g_bc ${NAME}_bc$TAG "afterany:$R" "$SHORT --array=$SEEDS%1" "bc $CLONE --demos $DEMO_FILE")
else                    # practising goes on from the cloned policy
    B=$(job qk_g_bc ${NAME}_bc$TAG "$WAIT" "$SHORT --array=$SEEDS%1" "bc $FLAG $CLONE --demos $DEMO_FILE")
    export QK_INIT=${NAME}_bc$TAG
    R=$(job qk_g_practice $NAME$TAG "afterok:$B" "$TIME --array=$SEEDS%1 --cpus-per-task=24 --mem=64G" \
        "practice $PRACTICE --demos $DEMO_FILE")
fi
echo "submitted: demos $C | training $R | only demos $B -> outputs/rl/$NAME*$TAG"
