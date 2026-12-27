#!/usr/bin/env bash
# Offline only. The tracking container never sees groundtruth.txt.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (($# < 1 || $# > 3)) || [[ ! ${2:-0} =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 RUN [GPU_INDEX] [COMMON_KEYFRAME_MANIFEST]" >&2
    exit 2
fi
run=$(realpath -- "$1")
gpu=${2:-0}
data="$PWD/data/rgbd_dataset_freiburg3_long_office_household"
cache="$PWD/.cache/splatslam/torch"
image=$(cat "$run/image.txt")
[[ $image =~ ^sha256:[0-9a-f]{64}$ && -s "$run/estimates.json" ]] || exit 1
scores="$run/scores"
mkdir -p "$scores"
views=()
if [[ -n ${3:-} ]]; then views=(--keyframes "$3"); fi
python3 tests/evaluate-monogs-replay.py "$run" "$data" "${views[@]}" > "$scores/trajectory.json"
docker run --rm --init --network none --gpus "device=$gpu" --user "$(id -u):$(id -g)" \
    --cap-drop=ALL --security-opt=no-new-privileges -e MPLBACKEND=Agg -e TORCH_HOME=/weights \
    -v "$cache:/weights:ro" -v "$run:/run_data:ro" -v "$scores:/scores" \
    -v "$data/rgb:/data/rgb:ro" -v "$data/rgb.txt:/data/rgb.txt:ro" \
    -v "$PWD/tests/evaluate-monogs-images.py:/opt/RGBD-3DGS-SLAM/MonoGS/evaluate.py:ro" \
    "$image" bash -c 'python -u evaluate.py'
./scripts/evaluate-splatslam.sh images "$run" --gpu "$gpu" > "$scores/images.json"
if ((${#views[@]})); then
    ./scripts/evaluate-splatslam.sh images "$run" --gpu "$gpu" "${views[@]}" > "$scores/common-views.json"
fi
echo "Saved metrics to $scores"
