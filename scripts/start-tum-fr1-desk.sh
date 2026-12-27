#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Download/reuse FR1 desk and launch the MonoGS Open3D viewer.
# All start.sh options are accepted, including --headless, --data and --output.
exec "$ROOT_DIR/scripts/start.sh" --gui \
    --config "$ROOT_DIR/config/tum-fr1-desk.yaml" "$@"
