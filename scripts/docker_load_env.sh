#!/usr/bin/env bash
# Load HF_TOKEN (and optional PRELOAD_HF_MODELS) from repo-root .env for docker scripts.
# Usage: source "$(dirname "$0")/docker_load_env.sh"   OR   source scripts/docker_load_env.sh
set -euo pipefail

_docker_env_root="${DOCKER_ENV_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
_env_file="${_docker_env_root}/.env"

if [ -f "${_env_file}" ]; then
    echo "[docker] Loading ${_env_file}"
    while IFS= read -r _line || [ -n "${_line}" ]; do
        _line="${_line%%#*}"
        _line="${_line#"${_line%%[![:space:]]*}"}"
        _line="${_line%"${_line##*[![:space:]]}"}"
        [ -z "${_line}" ] && continue
        case "${_line}" in
            HF_TOKEN=*|PRELOAD_HF_MODELS=*)
                export "${_line}"
                ;;
        esac
    done < "${_env_file}"
fi
