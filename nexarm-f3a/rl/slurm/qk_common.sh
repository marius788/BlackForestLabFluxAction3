# Sourced by every Queens Kiss job on sztu-gpu (node sjd). Paths of the synced tree (sync_to_sztu.sh).
ROOT=${QK_ROOT:-/data/keckmarius/queens_kiss}
PY=${QK_PY:-/data/keckmarius/venv/bin/python}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export LAB12_DIR=$ROOT/lab12
export PYTHONUNBUFFERED=1
cd "$ROOT/nexarm-f3a"
echo "== $(date '+%F %T') job ${SLURM_JOB_ID:-local} ${SLURM_JOB_NAME:-} on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
