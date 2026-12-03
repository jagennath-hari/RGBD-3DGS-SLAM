#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"

usage() {
    cat <<'HELP'
Usage: scripts/codex.sh [Codex options] [prompt]

Launch host Codex with the running PlotJuggler container connected over MCP.
Requires Codex CLI, Python 3 and Docker on the host. If needed, opens Codex's
sign-in flow. MCP settings apply only to this launch; no manual registration
or changes to ~/.codex/config.toml are needed.

First start a viewer in another terminal:
  ./scripts/start-tum-fr3-office.sh --output output/fr3-office
  # or ./scripts/start-tum-fr1-desk.sh --output output/fr1-desk

Then run:
  ./scripts/codex.sh
  ./scripts/codex.sh "Read the live FPS and tracking times and plot them."

CONTAINER_NAME follows config/docker.env or the environment.
HELP
}
fail() { echo "Error: $*" >&2; exit 1; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
esac

command -v codex >/dev/null || fail 'Install Codex CLI on the host, then rerun this script'
command -v python3 >/dev/null || fail 'Python 3 is required for the MCP bridge'
command -v docker >/dev/null || fail 'Docker is not installed'
state=$(docker inspect --type container --format '{{.State.Running}} {{index .Config.Labels "org.rgbd-slam.viewer"}}' "$CONTAINER_NAME") \
    || fail "Cannot inspect '$CONTAINER_NAME'; start a TUM viewer script first and check Docker access"
[[ $state == 'true plotjuggler' ]] \
    || fail "'$CONTAINER_NAME' must be running with --viewer plotjuggler"

if ! codex login status >/dev/null 2>&1; then
    echo 'Sign in to host Codex to continue.'
    codex login
fi

# Encode paths as TOML strings, including checkouts containing spaces or quotes.
# Explicitly pass the container name because MCP filters inherited variables.
mcp_config=$(python3 - "$ROOT_DIR/scripts/plotjuggler-mcp.sh" "$CONTAINER_NAME" <<'PY'
import json
import sys

bridge, container = (json.dumps(value, ensure_ascii=False) for value in sys.argv[1:])
print('mcp_servers.plotjuggler = { '
      f'command = {bridge}, args = [], env = {{ CONTAINER_NAME = {container} }}, '
      'enabled = true, required = true, startup_timeout_sec = 20, tool_timeout_sec = 900 }')
PY
)

exec codex --cd "$ROOT_DIR" --config "$mcp_config" "$@"
