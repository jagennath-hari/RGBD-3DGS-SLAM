#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"
source "$ROOT_DIR/scripts/docker-common.sh"

build_only=false
cache="$ROOT_DIR/.cache/splatslam-viewer"
while (($#)); do
    case "$1" in
        --build-only) build_only=true; shift ;;
        --cache)
            [[ -n ${2:-} && $2 != --* ]] || fail '--cache requires a directory'
            cache="$2"; shift 2 ;;
        -h|--help)
            echo 'Usage: scripts/start-splatslam-viewer.sh [--build-only] [--cache DIR]'
            echo 'Start the PlotJuggler dashboard for the SplatSLAM ROS 2 topics.'
            exit 0 ;;
        *) fail "Unknown viewer option: $1 (see --help)" ;;
    esac
done
source "$ROOT_DIR/scripts/splatslam-viewer-common.sh"
check_docker
prepare_viewer "$build_only" "$cache"
if ! $build_only; then
    launch_viewer
    if [[ -n ${SPLATSLAM_VALIDATION_DIR:-} ]]; then
        touch "$SPLATSLAM_VALIDATION_DIR/viewer-started"
    fi
    wait_for_viewer
fi
