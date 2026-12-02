#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
export PATH="/opt/venv/bin:$PATH"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME"
if [[ ${1:-} == bash || ${1:-} == /bin/bash ]]; then
    exec "$@"
fi
if [[ ${1:-} == plotjuggler ]]; then
    shift
    command -v plotjuggler4 >/dev/null || { echo 'PlotJuggler image is required' >&2; exit 1; }
    slam_pid=''
    viewer_pid=''
    stop_children() {
        [[ -z "$slam_pid" ]] || kill -TERM "$slam_pid" 2>/dev/null || true
        [[ -z "$viewer_pid" ]] || kill -TERM "$viewer_pid" 2>/dev/null || true
    }
    trap stop_children EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    # Scope Qt and embedded-Python settings to the viewer process. The packaged
    # launcher supplies its own Qt runtime without affecting SLAM's Python.
    env -u PYTHONPATH -u VIRTUAL_ENV QT_QPA_PLATFORM=xcb PJ_GRAPHICS_API=opengl plotjuggler4 --nosplash \
        --layout /opt/RGBD-3DGS-SLAM/config/plotjuggler/monogs.pj4.xml &
    viewer_pid=$!
    MPLBACKEND=Agg python -u slam.py "$@" &
    slam_pid=$!
    status=0
    wait -n -p finished "$slam_pid" "$viewer_pid" || status=$?
    if [[ $finished == "$slam_pid" && $status == 0 ]]; then
        slam_pid=''
        echo 'SLAM finished. Close PlotJuggler when you are done inspecting the map.'
        wait "$viewer_pid" || status=$?
    fi
    exit "$status"
fi
exec python -u slam.py "$@"
