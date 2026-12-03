#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

# Download/reuse FR3 office and launch the existing SLAM + PlotJuggler setup.
# All start.sh options are accepted, including --headless, --data and --output.
exec "$ROOT_DIR/scripts/start.sh" --viewer plotjuggler \
    --config "$ROOT_DIR/config/tum.yaml" "$@"
