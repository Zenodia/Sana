#!/usr/bin/env bash
# Batch inference: loads HF_TOKEN from .env or your shell for gated HF models at runtime.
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

"${DOCKER[@]}" run --gpus all --ipc=host -it \
    "${HF_ENV[@]}" \
    -v "${REPO_ROOT}:/app" \
    -w /app \
    sana \
    python scripts/inference.py \
        --config=configs/sana_config/1024ms/Sana_1600M_img1024.yaml \
        --model_path=hf://Efficient-Large-Model/Sana_1600M_1024px/checkpoints/Sana_1600M_1024px.pth \
        --txt_file=asset/samples/samples_mini.txt
