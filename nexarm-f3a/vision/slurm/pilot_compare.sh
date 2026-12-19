#!/usr/bin/env bash
# Run from an isolated snapshot. All inputs must be complete.
set -euo pipefail
: "${QK_ROOT:?}" "${RUNS:?}" "${PILOT:?}" "${POLICY:?}"
cd "$QK_ROOT"
export QK_ROOT
PY=${QK_PY:-/data/keckmarius/venv/bin/python}
best_checkpoint() {
    "$PY" -c 'import json,sys,pathlib
p=pathlib.Path(sys.argv[1])
print(p/min(map(json.loads,(p/"metrics.jsonl").read_text().splitlines()),key=lambda x:x["val"])["checkpoint"])' "$1"
}
tiny=$(best_checkpoint "$RUNS/tiny1000")
multi=$(best_checkpoint "$RUNS/multi481000")
ref="$PILOT/0000014.jpg"
submit=(sbatch --parsable --time=01:30:00 nexarm-f3a/vision/slurm/job.sbatch)
"${submit[@]}" evaluate outputs/test "$PILOT" --weights "$tiny" "$multi" --reference "$ref"
"${submit[@]}" handover outputs/matched --policy "$POLICY" --weights "$multi" --reference "$ref" --episodes "${N:-20}"
