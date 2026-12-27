#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
source config/docker.env
source scripts/docker-common.sh
usage() {
    echo "Usage: $0 [GPU_INDEX] [native|fixed] [--sequence fr3-office|fr1-desk|fr2-xyz|ta-house-p003|ta-house-p006]"
}

sequence=fr3-office
positional=()
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --sequence)
            (($# >= 2)) || { usage >&2; exit 2; }
            sequence=$2; shift 2 ;;
        -*) usage >&2; exit 2 ;;
        *) positional+=("$1"); shift ;;
    esac
done
gpu=${positional[0]:-0}
mode=${positional[1]:-native}
if ((${#positional[@]} > 2)) || [[ ! $gpu =~ ^[0-9]+$ ]]; then usage >&2; exit 2; fi
case "$mode" in
    native) fixed=0 ;;
    fixed) fixed=1 ;;
    *) usage >&2; exit 2 ;;
esac
scene=$(sequence_folder "$sequence") || { usage >&2; exit 2; }
data="$PWD/data/$scene"
[[ -d "$data/rgb" && -s "$data/rgb.txt" ]] || { echo "Missing RGB dataset in $data" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'nvidia-smi is required for memory sampling' >&2; exit 1; }
./scripts/start.sh --headless --config config/tum.yaml --build-only
mkdir -p output/monogs
prefix=$mode
if [[ $sequence != fr3-office ]]; then prefix="$mode-$sequence"; fi
out=$(mktemp -d "$PWD/output/monogs/$prefix-XXXXXXXX")
echo "$out"
mkdir "$out/neural_depth"
image=$(docker image inspect "$IMAGE_PREFIX/runtime:$IMAGE_TAG" --format '{{.Id}}')
echo "$image" > "$out/image.txt"
git -C MonoGS rev-parse HEAD > "$out/monogs.txt"
nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -lms 200 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
docker run --rm --init --network none --gpus "device=$gpu" --shm-size=8g \
    --cap-drop=ALL --security-opt=no-new-privileges --user "$(id -u):$(id -g)" \
    -e HF_HUB_OFFLINE=1 -e WANDB_MODE=disabled -e MPLBACKEND=Agg -e FIXED_POSES="$fixed" \
    -e BENCHMARK_SEQUENCE="$sequence" -e TUM_SCENE="$scene" -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -v "$PWD/.cache/docker:/home/appuser/.cache" -v "$out:/output" \
    -v "$data/rgb:/data/$scene/rgb:ro" -v "$data/rgb.txt:/data/$scene/rgb.txt:ro" \
    -v "$out/neural_depth:/data/$scene/neural_depth" \
    -v "$PWD/config/tum.yaml:/config/tum.yaml:ro" \
    -v "$PWD/tests/benchmark-monogs.py:/opt/RGBD-3DGS-SLAM/MonoGS/benchmark.py:ro" \
    "$image" bash -c 'python -u benchmark.py' 2>&1 | tee "$out/run.log"
