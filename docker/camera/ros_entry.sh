#!/bin/bash
set -eo pipefail
# Keep the predictor and telemetry pipes free of ROS setup messages.
# shellcheck source=/dev/null
source /opt/ros/humble/setup.bash >&2
exec /opt/venv/bin/python -u "$@"
