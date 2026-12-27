#!/usr/bin/env bash
# Read-only evaluation of completed replays using the existing mapper image.
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"
source "$ROOT_DIR/scripts/docker-common.sh"

usage() {
    echo "Usage: scripts/evaluate-splatslam.sh images|raster RUN [--gpu N] [--stride N] [--data DATA_PARENT] [--cache CACHE]"
    echo "Images accept a MonoGS replay directly or --keyframes MANIFEST [--monogs-ply FILE] for archived maps without intrinsics."
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (($# < 2)); then usage >&2; exit 1; fi
case "$1" in
    images) evaluator=evaluate-splatslam-images.py ;;
    raster) evaluator=compare-splatslam-raster.py ;;
    *) fail "Select images or raster" ;;
esac
run=$(realpath -- "$2")
shift 2
gpu=0
stride=1
extras=()
files=()
data_dir="$ROOT_DIR/data"
cache="$ROOT_DIR/.cache/splatslam"
while (($#)); do
    [[ -n ${2:-} ]] || fail "$1 requires a value"
    case "$1" in
        --gpu) gpu="$2" ;;
        --stride) stride="$2" ;;
        --data) data_dir="$2" ;;
        --cache) cache="$2" ;;
        --keyframes|--monogs-ply)
            [[ $evaluator == evaluate-splatslam-images.py && -f "$2" ]] || fail "Expected an image evaluation input file"
            files+=(-v "$(realpath -- "$2"):/inputs/${1#--}:ro")
            extras+=("$1" "/inputs/${1#--}") ;;
        *) fail "Unknown option: $1" ;;
    esac
    shift 2
done
[[ $gpu =~ ^[0-9]+$ && $stride =~ ^[1-9][0-9]*$ ]] || fail "Invalid GPU index or stride"
if [[ $evaluator == evaluate-splatslam-images.py && -s "$run/estimates.json" ]]; then
    [[ -s "$run/timestamps.json" && -s "$run/point_cloud/final/point_cloud.ply" ]] || fail "Incomplete MonoGS replay"
else
    [[ -s "$run/metrics.json" && -s "$run/map.pt" && -s "$run/trajectory.jsonl" ]] || fail "Expected a completed run"
fi
check_docker
image="$IMAGE_PREFIX/splatslam:$IMAGE_TAG"
docker image inspect "$image" >/dev/null || fail "Run scripts/start-splatslam.sh --check to build the mapper image"
mounts=(-v "$run:/results/$(basename -- "$run"):ro" -v "$ROOT_DIR/tests/$evaluator:/opt/experiment/evaluate.py:ro")
if [[ $evaluator == evaluate-splatslam-images.py ]]; then
    dataset=$(realpath -- "$data_dir/rgbd_dataset_freiburg3_long_office_household")
    tum_ready "$dataset" rgb || fail "Expected rgb.txt and rgb/"
    mounts+=(-v "$dataset/rgb:/data/rgb:ro" -v "$dataset/rgb.txt:/data/rgb.txt:ro")
fi
[[ -d "$cache" ]] || fail "Expected the mapper cache from a completed run"
exec docker run --rm --init --network none -e MPLCONFIGDIR=/tmp/matplotlib --gpus "device=$gpu" --user "$host_uid:$host_gid" \
    --cap-drop=ALL --security-opt=no-new-privileges -v "$(realpath -- "$cache"):/cache:ro" \
    "${mounts[@]}" "${files[@]}" "$image" python -u evaluate.py "/results/$(basename -- "$run")" --stride "$stride" "${extras[@]}"
