#!/usr/bin/env bash
#SBATCH -J qkv_weights
#SBATCH -p gpu0
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --nice=10000
#SBATCH -o logs/%x-%j.log
set -euo pipefail
: "${QK_ROOT:?}" "${TORCH_HOME:?}" "${HF_HOME:?}" "${PYTHONPATH:?}"
PY=${QK_PY:-/data/keckmarius/venv/bin/python}
case "${1:?dino or hrnet}" in
  dino)
    dir="$TORCH_HOME/hub/checkpoints"
    mkdir -p "$dir"
    weight="$dir/dinov2_vitl14_pretrain.pth"
    if [ -f "$weight" ] && [ "$(stat -c%s "$weight")" = 1217586395 ]; then
      exit 0
    fi
    if [ -e "$weight" ]; then
      echo "Unexpected existing blob: $weight" >&2
      exit 1
    fi
    tmp="$weight.qkv-part"
    curl --fail --silent --show-error --location --continue-at - --retry 4 --output "$tmp" \
      https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth
    [[ "$(stat -c%s "$tmp")" = 1217586395 ]]
    mv -n "$tmp" "$weight"
    ;;
  hrnet)
    : "${HRNET48_WEIGHTS:?}"
    if [ -e "$HRNET48_WEIGHTS" ]; then
      test -s "$HRNET48_WEIGHTS"
      exit
    fi
    tmp="$HRNET48_WEIGHTS.qkv-part"
    curl --fail --silent --show-error --location --continue-at - --retry 4 --output "$tmp" \
      https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-hrnet/hrnetv2_w48-abd2e6ab.pth
    test -s "$tmp"
    mv -n "$tmp" "$HRNET48_WEIGHTS"
    ;;
  *) exit 2 ;;
esac
