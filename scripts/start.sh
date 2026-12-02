#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"

usage() {
    cat <<'HELP'
Usage: scripts/start.sh [options] [-- extra SLAM arguments]
  --headless           Run without a viewer (default)
  --gui                Show the existing viewer using X11/XWayland
  --config FILE        Host SLAM YAML (default: config/ros.yaml)
  --data DIR           Host dataset directory (default: data/)
  --output DIR         Host results directory (default: output/)
  --cache DIR          Persistent model cache (default: .cache/docker/)
  --build              Rebuild images before launching
  --build-only         Build images and exit; no GPU/display required
  --shell              Open Bash instead of starting SLAM
  -h, --help           Show this help

Relative paths are resolved from your current directory. Images are built on
first use. Change shared build settings in config/docker.env or the environment.
HELP
}
fail() { echo "Error: $*" >&2; exit 1; }
mode=--headless
config_path="$ROOT_DIR/config/ros.yaml"
data_dir="$ROOT_DIR/data"
output_dir="$ROOT_DIR/output"
cache_dir="$ROOT_DIR/.cache/docker"
rebuild=false
build_only=false
shell=false
extra=()
while (($#)); do
    case "$1" in
        --headless|--gui) mode="$1"; shift ;;
        --config|--data|--output|--cache)
            (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail "$1 requires a path"
            case "$1" in
                --config) config_path="$2" ;;
                --data) data_dir="$2" ;;
                --output) output_dir="$2" ;;
                --cache) cache_dir="$2" ;;
            esac
            shift 2 ;;
        --build) rebuild=true; shift ;;
        --build-only) rebuild=true; build_only=true; shift ;;
        --shell) shell=true; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; extra=("$@"); break ;;
        *) fail "Unknown option: $1 (see --help)" ;;
    esac
done
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Linux x86_64 is required'
host_uid=$(id -u)
host_gid=$(id -g)
[[ $host_uid -gt 0 && $host_gid -gt 0 ]] || fail 'Run as your regular host user, without sudo'
command -v docker >/dev/null || fail 'Docker is not installed'
docker info >/dev/null 2>&1 || fail 'Cannot access Docker; check that the daemon is running and your user has access'
base_image="$IMAGE_PREFIX/base:$IMAGE_TAG"
builder_image="$IMAGE_PREFIX/builder:$IMAGE_TAG"
runtime_image="$IMAGE_PREFIX/runtime:$IMAGE_TAG"
image_ids=$(docker image inspect --format '{{index .Config.Labels "org.rgbd-slam.uid"}}:{{index .Config.Labels "org.rgbd-slam.gid"}}' "$runtime_image" 2>/dev/null || true)
[[ $image_ids == "$host_uid:$host_gid" ]] || rebuild=true
if $rebuild; then
    for path in MonoGS/slam.py MonoGS/submodules/simple-knn/setup.py \
        MonoGS/submodules/diff-gaussian-rasterization/third_party/glm/glm/glm.hpp UniDepth/pyproject.toml; do
        [[ -f "$ROOT_DIR/$path" ]] || fail 'Missing submodules. Run: git submodule update --init --recursive'
    done
    export DOCKER_BUILDKIT=1
    docker build --platform linux/amd64 -f "$ROOT_DIR/docker/Dockerfile.base" \
        --build-arg "BASE_FROM=$CUDA_RUNTIME_IMAGE" -t "$base_image" "$ROOT_DIR"
    docker build --platform linux/amd64 -f "$ROOT_DIR/docker/Dockerfile.build" \
        --build-arg "BASE_FROM=$base_image" --build-arg "CUDA_DEVEL_IMAGE=$CUDA_DEVEL_IMAGE" \
        --build-arg "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" --build-arg "MAX_JOBS=$MAX_JOBS" \
        -t "$builder_image" "$ROOT_DIR"
    docker build --platform linux/amd64 -f "$ROOT_DIR/docker/Dockerfile.runtime" \
        --build-arg "BASE_FROM=$base_image" --build-arg "BUILDER_FROM=$builder_image" \
        --build-arg USERNAME=appuser --build-arg "USER_UID=$host_uid" --build-arg "USER_GID=$host_gid" \
        -t "$runtime_image" "$ROOT_DIR"
fi
$build_only && exit 0
[[ -f "$config_path" ]] || fail "Config not found: $config_path"
config_path=$(realpath -- "$config_path")
mkdir -p -- "$data_dir" "$output_dir" "$cache_dir"
data_dir=$(realpath -- "$data_dir")
output_dir=$(realpath -- "$output_dir")
cache_dir=$(realpath -- "$cache_dir")
run=(docker run --rm --init --gpus all --network host --shm-size "$SHM_SIZE"
    --user "$host_uid:$host_gid"
    -e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
    -e "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
    -v "$data_dir:/data" -v "$output_dir:/output"
    -v "$cache_dir:/home/appuser/.cache"
    -v "$(dirname -- "$config_path"):/config:ro")
# The explicit group list also supports host display/device permissions.
for gid in $(id -G); do
    [[ $gid == "$host_gid" ]] || run+=(--group-add "$gid")
done
[[ -t 0 ]] && run+=(-i)
[[ -t 0 && -t 1 ]] && run+=(-t)
auth_dir=''
cleanup() { [[ -z "$auth_dir" ]] || rm -rf -- "$auth_dir"; }
trap cleanup EXIT
if [[ $mode == --gui ]]; then
    [[ -n ${DISPLAY:-} ]] || fail 'DISPLAY is unset; use --headless or run from an X11/XWayland desktop'
    [[ -d /tmp/.X11-unix ]] || fail 'Local X11 socket directory is missing'
    command -v xauth >/dev/null || fail 'Install xauth on the host to use --gui'
    auth_dir=$(mktemp -d)
    touch "$auth_dir/Xauthority"
    # FamilyWild allows the host cookie to match the container hostname.
    xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$auth_dir/Xauthority" nmerge -
    [[ -s "$auth_dir/Xauthority" ]] || fail 'No X11 authentication cookie found for DISPLAY'
    run+=(-e "DISPLAY=$DISPLAY" -e XAUTHORITY=/home/appuser/.Xauthority
        -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
        -e XDG_RUNTIME_DIR=/tmp/slam-runtime
        --tmpfs "/tmp/slam-runtime:uid=$host_uid,gid=$host_gid,mode=0700"
        -v /tmp/.X11-unix:/tmp/.X11-unix:ro
        -v "$auth_dir/Xauthority:/home/appuser/.Xauthority:ro")
else
    run+=(-e MPLBACKEND=Agg)
fi
if $shell; then
    "${run[@]}" "$runtime_image" bash "${extra[@]}"
else
    "${run[@]}" "$runtime_image" "$mode" --config "/config/$(basename -- "$config_path")" \
        --output /output "${extra[@]}"
fi
