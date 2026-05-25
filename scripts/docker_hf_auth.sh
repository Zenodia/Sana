#!/usr/bin/env bash
# Authenticate to Hugging Face when HF_TOKEN is set (Docker build or run).
set -euo pipefail

if [ -z "${HF_TOKEN:-}" ]; then
    echo "[docker] HF_TOKEN is not set; skipping Hugging Face login."
    exit 0
fi

export HUGGINGFACE_HUB_TOKEN="${HF_TOKEN}"
python - <<'PY'
import os
from huggingface_hub import login

token = os.environ["HF_TOKEN"]
login(token=token, add_to_git_credential=False)
print("[docker] Hugging Face login OK.")
PY
