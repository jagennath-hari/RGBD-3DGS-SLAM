#!/usr/bin/env bash
# Publish a single repeated image with fresh timestamps, using an isolated test domain.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/config/docker.env"
source "$root/scripts/docker-common.sh"
if [[ $# != 1 || ! -f $1 ]]; then fail "Usage: $0 RGB_640x480.png"; fi
check_docker
export ROS_DOMAIN_ID=${SPLATSLAM_TEST_DOMAIN:-87}
image="$IMAGE_PREFIX/foundationgeo-trt:$IMAGE_TAG"
"$root/scripts/start-splatslam.sh" --ros --build-only
docker run --rm --init --user "$host_uid:$host_gid" --network host --ipc host \
    --cap-drop=ALL --security-opt=no-new-privileges -e ROS_DOMAIN_ID \
    -v "$(realpath -- "$1"):/sample.png:ro" -v "$root/tests/integration/camera.py:/check.py:ro" \
    --entrypoint bash "$image" ros_entry.sh /check.py /sample.png &
observer=$!
trap 'kill "$observer" 2>/dev/null || true' EXIT
timeout -k 20 200 "$root/scripts/start-splatslam.sh" --rgb-topic /integration_test/camera --frames 12
wait "$observer"
trap - EXIT
