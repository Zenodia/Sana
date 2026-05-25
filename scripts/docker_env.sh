#!/usr/bin/env bash
# Load HF_TOKEN (and optional PRELOAD_HF_MODELS) from repo .env — never commit .env.
set -euo pipefail

load_repo_env() {
    local root="${1:?}"
    local env_file="${root}/.env"
    if [ ! -f "${env_file}" ]; then
        return 0
    fi
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
}
