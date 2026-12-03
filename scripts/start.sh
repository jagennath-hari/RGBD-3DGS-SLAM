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
  --shell              Open Bash instead of starting SLAM
  -h, --help           Show this help

Relative paths are resolved from your current directory. Every launch builds
the selected images using Docker's cache, then runs the container. Change shared build
settings in config/docker.env or the environment.
HELP
}
fail() { echo "Error: $*" >&2; exit 1; }
# Download the sequence selected by a bundled TUM config. Extract into a temporary
# directory so interrupted downloads never appear to be a ready dataset.
tum_ready() {
    local dataset="$1"
    [[ -s "$dataset/rgb.txt" && -s "$dataset/depth.txt" && -s "$dataset/groundtruth.txt" \
        && -d "$dataset/rgb" && -d "$dataset/depth" ]]
}
ensure_tum_dataset() (
    local sequence="$1"
    local family="$2"
    local dataset="$data_dir/$sequence"
    local url="https://vision.in.tum.de/rgbd/dataset/$family/$sequence.tgz"
    if tum_ready "$dataset"; then
        echo "Using existing TUM dataset: $dataset"
        return
    fi
    [[ ! -e "$dataset" ]] || fail "TUM dataset is incomplete: $dataset. Move it aside and relaunch to download a fresh copy."
    command -v tar >/dev/null || fail 'tar is required to extract the TUM dataset'
    local download_dir
    download_dir=$(mktemp -d "$data_dir/.tum-download.XXXXXX")
    trap 'rm -rf -- "$download_dir"' EXIT
    echo "Downloading TUM office sequence into $data_dir ..."
    if command -v curl >/dev/null; then
        curl --fail --location --retry 3 --connect-timeout 30 \
            --output "$download_dir/dataset.tgz" "$url"
    elif command -v wget >/dev/null; then
        wget --tries=3 --timeout=30 --output-document="$download_dir/dataset.tgz" "$url"
    else
        fail 'Install curl or wget on the host to download the TUM dataset'
    fi
    tar --extract --gzip --no-same-owner --file "$download_dir/dataset.tgz" --directory "$download_dir"
    tum_ready "$download_dir/$sequence" || fail 'Downloaded TUM archive is missing required dataset files'
    mv -T -- "$download_dir/$sequence" "$dataset"
    echo "TUM dataset ready: $dataset"
)

mode=--headless
viewer=none
config_path="$ROOT_DIR/config/ros.yaml"
data_dir="$ROOT_DIR/data"
output_dir="$ROOT_DIR/output"
cache_dir="$ROOT_DIR/.cache/docker"
shell=false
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
            (($# >= 2)) && [[ -n "$2" && "$2" != --* ]] || fail "$1 requires a path"
            case "$1" in
                --config) config_path="$2" ;;
                --data) data_dir="$2" ;;
                --output) output_dir="$2" ;;
                --cache) cache_dir="$2" ;;
            esac
            shift 2 ;;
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
run_image="$runtime_image"
if [[ $viewer == plotjuggler ]]; then
    [[ -f "$ROOT_DIR/PlotJuggler/versions.env" ]] || fail 'Missing PlotJuggler submodule. Run: git submodule update --init --recursive'
fi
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
if [[ $viewer == plotjuggler ]]; then
    run_image="$IMAGE_PREFIX/plotjuggler:$IMAGE_TAG"
    docker build --platform linux/amd64 -f "$ROOT_DIR/docker/Dockerfile.plotjuggler" \
        --build-arg "BASE_FROM=$runtime_image" \
        --build-arg "USER_UID=$host_uid" --build-arg "USER_GID=$host_gid" \
        -t "$run_image" "$ROOT_DIR"
fi
[[ -f "$config_path" ]] || fail "Config not found: $config_path"
config_path=$(realpath -- "$config_path")
mkdir -p -- "$data_dir" "$output_dir" "$cache_dir"
data_dir=$(realpath -- "$data_dir")
output_dir=$(realpath -- "$output_dir")
cache_dir=$(realpath -- "$cache_dir")
if ! $shell; then
    case "$config_path" in
        "$ROOT_DIR/config/tum.yaml")
            ensure_tum_dataset rgbd_dataset_freiburg3_long_office_household freiburg3 ;;
        "$ROOT_DIR/config/tum-fr1-desk.yaml")
            ensure_tum_dataset rgbd_dataset_freiburg1_desk freiburg1 ;;
    esac
fi
run=(docker run --rm --init --privileged --gpus all --network host --pid host --ipc host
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
        -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display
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
