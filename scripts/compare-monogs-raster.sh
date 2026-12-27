#!/usr/bin/env bash
# Reuse the benchmark images without linking either rasterizer into the other.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source config/docker.env
if (($# < 1 || $# > 3)) || [[ ! ${2:-0} =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 RUN [GPU_INDEX] [SPLATSLAM_RUN]" >&2
    exit 2
fi
run=$(realpath -- "$1")
image=$(cat "$run/image.txt")
[[ $image =~ ^sha256:[0-9a-f]{64}$ && -s "$run/estimates.json" ]] || exit 1
data="$PWD/data/rgbd_dataset_freiburg3_long_office_household"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
args=(--rm --init --network none --gpus "device=${2:-0}" --user "$(id -u):$(id -g)"
    --cap-drop=ALL --security-opt=no-new-privileges -e MPLCONFIGDIR=/tmp/matplotlib
    -v "$run:/run_data:ro" -v "$scratch:/work"
    -v "$data/rgb:/data/rgb:ro" -v "$data/rgb.txt:/data/rgb.txt:ro")
test_file="$PWD/tests/compare-monogs-raster.py"
docker run "${args[@]}" -v "$test_file:/opt/RGBD-3DGS-SLAM/MonoGS/compare.py:ro" \
    "$image" bash -c 'python -u compare.py monogs'
if [[ -n ${3:-} ]]; then
    [[ -s $3/map.pt && -s $3/trajectory.jsonl ]] || exit 1
    args+=(-v "$(realpath -- "$3"):/source:ro")
fi
for mode in splatslam clip stable; do
    docker run "${args[@]}" -v "$test_file:/opt/experiment/compare.py:ro" \
        -v "$PWD/.cache/splatslam:/cache:ro" "$IMAGE_PREFIX/splatslam:$IMAGE_TAG" python -u compare.py "$mode"
done
mkdir -p "$run/scores"
for engine in monogs splatslam clip stable; do
    cp "$scratch/$engine.json" "$run/scores/raster-$engine.json"
done
