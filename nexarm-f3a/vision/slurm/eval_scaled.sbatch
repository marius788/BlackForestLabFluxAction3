#!/usr/bin/env bash
#SBATCH -J qkv_scale_eval
#SBATCH -p gpu0
#SBATCH --gres=gpu:l20:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --nice=10000
#SBATCH -o logs/%x-%j.log
set -euo pipefail
: "${QK_ROOT:?}" "${CALIBRATION:?}" "${PILOT:?}" "${PILOT_WEIGHTS:?}"
source <(tr -d '\r' < "$QK_ROOT/nexarm-f3a/rl/slurm/qk_common.sh")
scaled=$1
run=$2
out=$3
parts=("$scaled"/shard-*)
best=$("$PY" -c 'import json,sys,pathlib
p=pathlib.Path(sys.argv[1])
best=min(map(json.loads,(p/"metrics.jsonl").read_text().splitlines()),key=lambda x:x["val"])
print(p/best["checkpoint"])' "$run")
"$PY" -m vision.evaluate "${out}_calibrated" "${parts[@]}" --weights "$PILOT_WEIGHTS" "$best" --calibration "$CALIBRATION"
"$PY" -m vision.evaluate "${out}_nominal" "$PILOT" --weights "$PILOT_WEIGHTS" "$best" --reference "$PILOT/0000014.jpg"
