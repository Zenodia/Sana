#!/usr/bin/env bash
# Gradio demo (default image CMD): loads HF_TOKEN from .env or your shell.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/docker_env.sh
source "${REPO_ROOT}/scripts/docker_env.sh"
load_repo_env "${REPO_ROOT}"

HF_ENV=()
if [ -n "${HF_TOKEN:-}" ]; then
    HF_ENV=(-e "HF_TOKEN=${HF_TOKEN}" -e "HUGGINGFACE_HUB_TOKEN=${HF_TOKEN}")
    echo "[docker] Using HF_TOKEN from .env or environment."
else
    echo "[docker] Warning: HF_TOKEN not set; gated downloads (e.g. shieldgemma-2b) may fail." >&2
    echo "[docker] Add HF_TOKEN=hf_... to ${REPO_ROOT}/.env or export it." >&2
fi

DOCKER=(docker)
if ! docker info &>/dev/null 2>&1; then
    DOCKER=(sudo -E docker)
fi

"${DOCKER[@]}" run --gpus all --ipc=host -p 7860:7860 -it \
    "${HF_ENV[@]}" \
    sana
