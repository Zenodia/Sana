#!/usr/bin/env bash
# SANA-Video Gradio on port 7861 (loads HF_TOKEN from .env for weight downloads).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${REPO_ROOT}/scripts/docker_env.sh"
load_repo_env "${REPO_ROOT}"

HF_ENV=()
if [ -n "${HF_TOKEN:-}" ]; then
  HF_ENV=(-e "HF_TOKEN=${HF_TOKEN}" -e "HUGGINGFACE_HUB_TOKEN=${HF_TOKEN}")
fi

DOCKER=(docker)
if ! docker info &>/dev/null 2>&1; then
  DOCKER=(sudo -E docker)
fi

"${DOCKER[@]}" run --gpus all --ipc=host -p 7861:7861 -it \
  "${HF_ENV[@]}" \
  -v "${REPO_ROOT}:/app" \
  -w /app \
  sana \
  python app/app_sana_video.py --share
