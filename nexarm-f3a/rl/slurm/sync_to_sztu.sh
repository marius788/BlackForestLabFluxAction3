#!/usr/bin/env bash
# Copy everything the Queens Kiss RL pipeline needs to the SZTU GPU node (sztu-gpu, /data NVMe).
#
#   bash nexarm-f3a/rl/slurm/sync_to_sztu.sh            code + course files (seconds)
#   bash nexarm-f3a/rl/slurm/sync_to_sztu.sh --pull     fetch results (outputs/rl/qk*) back here
#
# Git Bash on Windows: uses the Windows OpenSSH client (its agent holds the key; Git Bash's own ssh
# is refused with "Permission denied (publickey)").
set -euo pipefail
export MSYS_NO_PATHCONV=1                              # keep /data/... remote paths intact in Git Bash
SSH=${SSH:-/c/Windows/System32/OpenSSH/ssh.exe}
[ -x "$SSH" ] || SSH=ssh
HOST=${HOST_ALIAS:-sztu-gpu}
REMOTE=${REMOTE:-/data/keckmarius/queens_kiss}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)          # repo root (contains Schach/ and nexarm-f3a/)
LAB12=${LAB12_DIR:-"$ROOT/../Lap Sessions/Week12/Lab12_Vision_DRL_en"}

if [ "${1:-}" = "--pull" ]; then
    mkdir -p "$ROOT/nexarm-f3a/outputs/rl"
    "$SSH" "$HOST" "cd $REMOTE/nexarm-f3a/outputs/rl && tar --exclude='*.npz' --exclude='online_replay*' -czf - qk_* 2>/dev/null" \
        | tar -C "$ROOT/nexarm-f3a/outputs/rl" -xzf -
    echo "pulled -> $ROOT/nexarm-f3a/outputs/rl"
    exit 0
fi

cd "$ROOT"
tar --exclude=__pycache__ --exclude='sim_v3/outputs' --exclude='*.pyc' -czf - \
    Schach \
    nexarm-f3a/cloud nexarm-f3a/config nexarm-f3a/calibration nexarm-f3a/sim_v3 nexarm-f3a/rl nexarm-f3a/tests \
    nexarm-f3a/plugin/src/lerobot_robot_nexarm \
    nexarm-f3a/third_party/khanhthanhdev-lerobot-nexarm/sim \
    | "$SSH" "$HOST" "mkdir -p $REMOTE/logs $REMOTE/nexarm-f3a/outputs/rl && tar -C $REMOTE -xzf -"
tar -C "$LAB12" -czf - lab12_util.py lab12_vision.py \
    | "$SSH" "$HOST" "mkdir -p $REMOTE/lab12 && tar -C $REMOTE/lab12 -xzf -"
echo "synced -> $HOST:$REMOTE"
