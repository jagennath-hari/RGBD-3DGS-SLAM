#!/usr/bin/env bash
# Offline only. The tracking container never sees groundtruth.txt.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/docker-common.sh
if (($# < 1 || $# > 3)) || [[ ! ${2:-0} =~ ^[0-9]+$ ]]; then
    echo "Usage: $0 RUN [GPU_INDEX] [COMMON_KEYFRAME_MANIFEST]" >&2
    exit 2
fi
run=$(realpath -- "$1")
gpu=${2:-0}
cache="$PWD/.cache/splatslam/torch"
image=$(cat "$run/image.txt")
[[ $image =~ ^sha256:[0-9a-f]{64}$ && -s "$run/estimates.json" ]] || exit 1
sequence=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("sequence","fr3-office"))' "$run/estimates.json")
folder=$(sequence_folder "$sequence") || fail "Unknown MonoGS replay sequence: $sequence"
data="$PWD/data/$folder"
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
if tum_ready "$data"; then
    ./scripts/evaluate-splatslam.sh geometry "$run" --gpu "$gpu" > "$scores/geometry.json"
fi
if ((${#views[@]})); then
    ./scripts/evaluate-splatslam.sh images "$run" --gpu "$gpu" "${views[@]}" > "$scores/common-views.json"
fi
echo "Saved metrics to $scores"
