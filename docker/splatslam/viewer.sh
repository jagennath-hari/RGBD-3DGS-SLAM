#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
# Keep the bundled Qt/Python environment isolated from the ROS Python bindings.
exec env -u PYTHONPATH -u VIRTUAL_ENV PJ_GRAPHICS_API=opengl \
    plotjuggler4 --nosplash --layout /opt/splatslam/layout.xml
