#!/usr/bin/env bash
# MCP uses stdout for its protocol; send all launcher diagnostics to stderr.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"

usage() {
    cat <<'HELP'
Usage: scripts/plotjuggler-mcp.sh [--mcp-bridge]

Connect an MCP client to PlotJuggler in the running SLAM container over stdio.
Start scripts/start.sh --viewer plotjuggler first. This script does not build
images or start SLAM. CONTAINER_NAME follows config/docker.env or the environment.
No Codex credentials are required or forwarded to the container.
HELP
}
fail() { echo "Error: $*" >&2; exit 1; }
if (($#)); then
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --mcp-bridge) shift ;;
        *) fail "Unknown argument: $1 (see --help)" ;;
    esac
fi
(($# == 0)) || fail 'Unexpected arguments (see --help)'
command -v docker >/dev/null || fail 'Docker is not installed'
command -v python3 >/dev/null || fail 'Python 3 is required for the MCP compatibility bridge'
state=$(docker inspect --type container --format '{{.State.Running}} {{index .Config.Labels "org.rgbd-slam.viewer"}}' "$CONTAINER_NAME") \
    || fail "Cannot inspect '$CONTAINER_NAME'; start scripts/start.sh --viewer plotjuggler first and check Docker access"
[[ $state == 'true plotjuggler' ]] \
    || fail "'$CONTAINER_NAME' must be running with --viewer plotjuggler"

# docker exec inherits the container's app user, HOME, XDG paths and display
# settings. Use -i without a TTY so JSON-RPC stdin/stdout remain intact.
# Bypass the SLAM entrypoint; only the viewer needs the packaged Qt/Python runtime.
exec python3 "$ROOT_DIR/scripts/plotjuggler-mcp.py" docker exec -i "$CONTAINER_NAME" \
    env -u PYTHONPATH -u VIRTUAL_ENV QT_QPA_PLATFORM=xcb PJ_GRAPHICS_API=opengl \
    plotjuggler4 --mcp-bridge
