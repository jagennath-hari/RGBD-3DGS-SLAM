#!/usr/bin/env bash
# Exercise the packaged ROS bridge on CPU, isolated from the host's DDS domain.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

docker build -f docker/camera/Dockerfile --target sensor --iidfile "$work/image" \
    --build-arg CUDA_RUNTIME_IMAGE=ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f .

# Mount only the test. The implementation must come from the sensor image.
docker run --rm --init --network none --cap-drop=ALL --security-opt=no-new-privileges \
    -e ROS_LOCALHOST_ONLY=1 -e ROS_DOMAIN_ID=87 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$PWD/tests/test_ros.py:/opt/inference/test_ros.py:ro" \
    --entrypoint timeout "$(<"$work/image")" -k 5 60 bash ros_entry.sh -m unittest -v test_ros \
    2>&1 | tee "$work/results"

# unittest exits successfully when a test is skipped. Require the DDS test
# by name and a clean suite summary (a skip would print "OK (skipped=...)").
if ! grep -q '^test_ros_round_trip ' "$work/results" || ! grep -Fxq OK "$work/results"; then
    echo "Expected the ROS 2 DDS round trip to run and the bridge suite to pass without skips." >&2
    exit 1
fi
