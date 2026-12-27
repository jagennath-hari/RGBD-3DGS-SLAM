#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
export PATH="/opt/venv/bin:$PATH"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"
if [[ ${1:-} == bash || ${1:-} == /bin/bash ]]; then
    exec "$@"
fi
exec python -u slam.py "$@"
