#!/usr/bin/env bash
# Pre-download weights used by the default Gradio app (docker build with PRELOAD_HF_MODELS=1).
set -euo pipefail

if [ -z "${HF_TOKEN:-}" ]; then
    echo "[docker] HF_TOKEN is not set; cannot prefetch gated models (e.g. shieldgemma-2b)." >&2
    exit 1
fi

bash "$(dirname "$0")/docker_hf_auth.sh"

python - <<'PY'
import os
from huggingface_hub import hf_hub_download, snapshot_download

token = os.environ["HF_TOKEN"]

repos = [
    ("mit-han-lab/dc-ae-f32c32-sana-1.1-diffusers", None),
    ("google/gemma-2-2b-it", None),
    ("google/shieldgemma-2b", None),
    ("Efficient-Large-Model/Sana_1600M_1024px", None),
]

for repo_id, _ in repos:
    print(f"[docker] prefetch {repo_id} ...")
    snapshot_download(repo_id=repo_id, token=token)

hf_hub_download(
    repo_id="Efficient-Large-Model/Sana_1600M_1024px",
    filename="checkpoints/Sana_1600M_1024px.pth",
    token=token,
)
print("[docker] prefetch done.")
PY
