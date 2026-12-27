#!/bin/bash
set -eu
apt-get update && apt-get install -y --no-install-recommends \
      /downloads/plotjuggler.deb \
      libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
      libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 \
      libxcb-xkb1 libxkbcommon-x11-0 libdbus-1-3 \
      ros-humble-rosbag2-cpp ros-humble-rosidl-typesupport-introspection-cpp
