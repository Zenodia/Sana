#!/usr/bin/env bash
# Build the sana image (no HF_TOKEN required — pass token at docker run instead).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

DOCKER=(docker)
if ! docker info &>/dev/null 2>&1; then
    DOCKER=(sudo docker)
fi

echo "[docker] Building sana (Hugging Face auth happens at run time via .env or -e HF_TOKEN)."
"${DOCKER[@]}" build -t sana .
