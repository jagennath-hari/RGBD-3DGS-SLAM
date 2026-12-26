#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"
source "$ROOT_DIR/scripts/docker-common.sh"

usage() {
    cat <<'HELP'
Usage: scripts/start-splatslam.sh [options]
  --build-only   Build the isolated Nerfstudio image and exit
  --check        Verify both plugins and RGB/depth CUDA gradients without a dataset
  --mode MODE    baseline (original), rgb, depth-init or rgbd (metric experiments)
  --steps N      Training iterations (default 1500, original full schedule 60000)
  --gpu N        Host GPU index (default 0)
  --data DIR     Dataset parent (default data/, downloads TUM FR3 if missing)
  --output DIR   Parent for unique run directories (default output/splatslam/)
  --cache DIR    Writable model and library cache (default .cache/splatslam/)
  -h, --help     Print this message
HELP
}

action=train
gpu=0
steps=1500
mode=baseline
data_dir="$ROOT_DIR/data"
output_dir="$ROOT_DIR/output/splatslam"
cache_dir="$ROOT_DIR/.cache/splatslam"
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --build-only|--check)
            [[ $action == train ]] || fail 'Select only one action'
            action="$1"; shift ;;
        --mode|--steps|--gpu|--data|--output|--cache)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            case "$1" in
                --mode) mode="$2" ;;
                --steps) steps="$2" ;;
                --gpu) gpu="$2" ;;
                --data) data_dir="$2" ;;
                --output) output_dir="$2" ;;
                --cache) cache_dir="$2" ;;
            esac
            shift 2 ;;
        *) fail "Unknown option: $1 (see --help)" ;;
    esac
done
case "$mode" in
    baseline|rgb|depth-init|rgbd) ;;
    *) fail "Unknown mode: $mode" ;;
esac
[[ $steps =~ ^[1-9][0-9]*$ ]] || fail '--steps must be a positive integer'
[[ $gpu =~ ^[0-9]+$ ]] || fail '--gpu must be a device index'
[[ -f "$ROOT_DIR/SplatSLAM/pyproject.toml" ]] || fail 'Run git submodule update --init -- SplatSLAM'
check_docker
revision=$(git -C "$ROOT_DIR/SplatSLAM" describe --always --dirty --abbrev=40)
image=$(build_image "$IMAGE_PREFIX/splatslam:$IMAGE_TAG" -f "$ROOT_DIR/docker/splatslam/Dockerfile" \
    --build-arg "MAX_JOBS=$MAX_JOBS" --build-arg "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" \
    --build-arg "SPLATSLAM_REVISION=$revision" "$ROOT_DIR")
[[ $action != --build-only ]] || exit 0

mkdir -p -- "$cache_dir"
run=(docker run --rm --init --gpus "device=$gpu" --user "$host_uid:$host_gid"
     --cap-drop=ALL --security-opt=no-new-privileges
     -v "$(realpath -- "$cache_dir"):/cache")
if [[ $action == --check ]]; then
    exec "${run[@]}" "$image" python experiment.py --check
fi

mkdir -p -- "$data_dir" "$output_dir"
sequence=rgbd_dataset_freiburg3_long_office_household
ensure_tum_dataset "$data_dir" "$sequence" freiburg3
exec "${run[@]}" -v "$(realpath -- "$data_dir/$sequence"):/data:ro" \
    -v "$(realpath -- "$output_dir"):/output" "$image" python experiment.py --steps "$steps" --mode "$mode"
