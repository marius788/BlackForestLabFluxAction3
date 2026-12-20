#!/usr/bin/env bash
# Run with Git Bash, from the isolated worktree. A fresh destination is mandatory.
set -euo pipefail
export MSYS_NO_PATHCONV=1
SSH=${SSH:-/c/Windows/System32/OpenSSH/ssh.exe}
[[ -x "$SSH" ]] || SSH=ssh
host=${HOST_ALIAS:-sztu-gpu}
id=${1:?new version required}
[[ "$id" =~ ^[a-zA-Z0-9_-]+$ ]]
root=/data/keckmarius/qkv_"$id"
cd "$(dirname "$0")/../../.."
"$SSH" "$host" "mkdir '$root' && mkdir '$root/logs'"
tar --exclude=__pycache__ --exclude='*.pyc' --exclude=outputs -czf - Schach \
  nexarm-f3a/{cloud,config,calibration,sim_v3,rl,vision} \
  nexarm-f3a/plugin/src/lerobot_robot_nexarm nexarm-f3a/third_party/khanhthanhdev-lerobot-nexarm/sim \
  nexarm-f3a/tools/{qk_king_measure,qk_scene_probe,extract_qk_tosses}.py \
  | "$SSH" "$host" "cd '$root' && tar -xzf - && sed -i 's/\r$//' nexarm-f3a/vision/slurm/*"
echo "export QK_ROOT=$root"
