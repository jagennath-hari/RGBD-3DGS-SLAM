#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"

usage() {
    cat <<'HELP'
Usage: scripts/start.sh [options] [-- extra SLAM arguments]
  --headless           Run without a viewer (default)
  --gui                Show the existing Open3D viewer using X11/XWayland
  --viewer NAME        none, open3d, or plotjuggler (default: none)
  --config FILE        Host SLAM YAML (default: config/ros.yaml; bundled TUM configs auto-download)
  --data DIR           Host dataset directory (default: data/)
  --output DIR         Host results directory (default: output/)
  --cache DIR          Persistent model cache (default: .cache/docker/)
  --build-only         Build the selected image and exit
  --shell              Open Bash instead of starting SLAM
  -h, --help           Show this help

Relative paths are resolved from your current directory. Every launch builds
the selected images using Docker's cache, then runs the container. Change shared build
settings in config/docker.env or the environment.
HELP
}
source "$ROOT_DIR/scripts/docker-common.sh"

mode=--headless
viewer=none
config_path="$ROOT_DIR/config/ros.yaml"
data_dir="$ROOT_DIR/data"
output_dir="$ROOT_DIR/output"
cache_dir="$ROOT_DIR/.cache/docker"
shell=false
build_only=false
extra=()
while (($#)); do
    case "$1" in
        --headless) mode=--headless; viewer=none; shift ;;
        --gui) mode=--gui; viewer=open3d; shift ;;
        --viewer)
            (($# >= 2)) || fail '--viewer requires none, open3d, or plotjuggler'
            case "$2" in
                none|plotjuggler) viewer="$2"; mode=--headless ;;
                open3d) viewer=open3d; mode=--gui ;;
                *) fail "Unknown viewer: $2" ;;
            esac
            shift 2 ;;
        --config|--data|--output|--cache)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a path"
            case "$1" in
                --config) config_path="$2" ;;
                --data) data_dir="$2" ;;
                --output) output_dir="$2" ;;
                --cache) cache_dir="$2" ;;
            esac
            shift 2 ;;
        --build-only) build_only=true; shift ;;
        --shell) shell=true; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; extra=("$@"); break ;;
        *) fail "Unknown option: $1 (see --help)" ;;
    esac
done
[[ -f "$config_path" ]] || fail "Config not found: $config_path"
check_docker
target=runtime
if [[ $viewer == plotjuggler ]]; then
    target=plotjuggler
    [[ -f "$ROOT_DIR/PlotJuggler/versions.env" ]] || fail 'Missing PlotJuggler submodule. Run: git submodule update --init --recursive'
fi
for path in MonoGS/slam.py MonoGS/submodules/simple-knn/setup.py \
    MonoGS/submodules/diff-gaussian-rasterization/third_party/glm/glm/glm.hpp UniDepth/pyproject.toml; do
    [[ -f "$ROOT_DIR/$path" ]] || fail 'Missing submodules. Run: git submodule update --init --recursive'
done
run_image=$(build_image "$IMAGE_PREFIX/$target:$IMAGE_TAG" -f "$ROOT_DIR/docker/Dockerfile" \
    --target "$target" --build-arg "CUDA_RUNTIME_IMAGE=$CUDA_RUNTIME_IMAGE" \
    --build-arg "CUDA_DEVEL_IMAGE=$CUDA_DEVEL_IMAGE" \
    --build-arg "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" --build-arg "MAX_JOBS=$MAX_JOBS" \
    --build-arg "USER_UID=$host_uid" --build-arg "USER_GID=$host_gid" "$ROOT_DIR")
[[ $build_only == false ]] || exit 0
config_path=$(realpath -- "$config_path")
mkdir -p -- "$data_dir" "$output_dir" "$cache_dir"
data_dir=$(realpath -- "$data_dir")
output_dir=$(realpath -- "$output_dir")
cache_dir=$(realpath -- "$cache_dir")
if ! $shell; then
    case "$config_path" in
        "$ROOT_DIR/config/tum.yaml")
            ensure_tum_dataset "$data_dir" rgbd_dataset_freiburg3_long_office_household freiburg3 ;;
        "$ROOT_DIR/config/tum-fr1-desk.yaml")
            ensure_tum_dataset "$data_dir" rgbd_dataset_freiburg1_desk freiburg1 ;;
    esac
fi
run=(docker run --rm --init --gpus all --network host --pid host --ipc host
    --name "$CONTAINER_NAME" --label "org.rgbd-slam.viewer=$viewer"
    --user "$host_uid:$host_gid"
    -e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
    -e "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
    -v "$data_dir:/data" -v "$output_dir:/output"
    -v "$cache_dir:/home/appuser/.cache"
    -e XDG_CONFIG_HOME=/home/appuser/.cache/desktop/config
    -e XDG_DATA_HOME=/home/appuser/.cache/desktop/data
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
if [[ $viewer != none ]]; then
    [[ -n ${DISPLAY:-} ]] || fail 'DISPLAY is unset; use --headless or run from an X11/XWayland desktop'
    [[ -d /tmp/.X11-unix ]] || fail 'Local X11 socket directory is missing'
    command -v xauth >/dev/null || fail 'Install xauth on the host to use a graphical viewer'
    auth_dir=$(mktemp -d)
    touch "$auth_dir/Xauthority"
    # FamilyWild allows the host cookie to match the container hostname.
    xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$auth_dir/Xauthority" nmerge -
    [[ -s "$auth_dir/Xauthority" ]] || fail 'No X11 authentication cookie found for DISPLAY'
    run+=(-e "DISPLAY=$DISPLAY" -e XAUTHORITY=/home/appuser/.Xauthority
        -e "NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display"
        -e XDG_RUNTIME_DIR=/tmp/slam-runtime
        --tmpfs "/tmp/slam-runtime:uid=$host_uid,gid=$host_gid,mode=0700"
        -v /tmp/.X11-unix:/tmp/.X11-unix:ro
        -v "$auth_dir/Xauthority:/home/appuser/.Xauthority:ro")
else
    run+=(-e MPLBACKEND=Agg)
fi
if $shell; then
    "${run[@]}" "$run_image" bash "${extra[@]}"
elif [[ $viewer == plotjuggler ]]; then
    "${run[@]}" "$run_image" plotjuggler --headless --config "/config/$(basename -- "$config_path")" \
        --output /output "${extra[@]}"
else
    "${run[@]}" "$run_image" "$mode" --config "/config/$(basename -- "$config_path")" \
        --output /output "${extra[@]}"
fi
