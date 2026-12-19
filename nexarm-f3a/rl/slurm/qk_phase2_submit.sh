#!/usr/bin/env bash
# Queens Kiss phase 2 ("model 2") night run on gpu0 (run on the login node after sync_to_sztu.sh):
#   bash /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm/qk_phase2_submit.sh [STEPS]
#   QK_TIME=36:00:00 ... 2000000     long run: time limit of the training jobs (default 12 h; ~160k steps/h on gpu0)
#   base       scripted pick-and-toss alone, measured-King error sweep    ("before RL")
#   main x5    residual SAC, trained with measurement error sigma U(0, 12 mm) / U(0, 35 deg)
#   QK_TOSS=real uses the recorded tosses (rl/qk_real_tosses.json) instead of the scripted one
#   nonoise x3 ablation: trained without measurement error, evaluated with the same sweep
# Every training job ends with the sweep of its final and best checkpoint (qk_phase2.sbatch).
set -euo pipefail
cd /data/keckmarius/queens_kiss/nexarm-f3a/rl/slurm
STEPS=${1:-300000}
TOSS=${QK_TOSS:-scripted}
TIME=${QK_TIME:-12:00:00}
B=$(sbatch --parsable -J qk_p2_base --time=03:00:00 qk_phase2.sbatch base --toss "$TOSS")
M=$(sbatch --parsable -J qk_p2 --array=0-4 --time="$TIME" qk_phase2.sbatch train --steps "$STEPS" --toss "$TOSS")
A=$(sbatch --parsable -J qk_p2_nonoise --array=0-2 --time="$TIME" --export=ALL,QK_RUN_NAME=qk_p2_residual_nonoise \
    qk_phase2.sbatch train --steps "$STEPS" --toss "$TOSS" --pos-sigma-max 0 --angle-sigma-max 0)
cat <<MSG
submitted: base $B | residual x5 $M | no-noise ablation x3 $A   ($STEPS steps, toss $TOSS, limit $TIME)
monitor:
  squeue -u \$USER -o '%.12i %.14j %.2t %.10M %.12l %R'
  grep -h 'eval success' /data/keckmarius/queens_kiss/logs/qk_p2_${M}_*.log | tail
  tail -f /data/keckmarius/queens_kiss/logs/qk_p2_base_$B.log
fetch:  bash nexarm-f3a/rl/slurm/sync_to_sztu.sh --pull      (outputs/rl/qk_p2_*)
MSG
