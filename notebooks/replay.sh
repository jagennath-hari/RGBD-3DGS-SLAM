#!/usr/bin/env bash
# Replay one TUM sequence with the same binary RGB-D stream as the Docker demo.
set -euo pipefail
base=$(realpath "${1:?Pass the setup directory}")
bundle=$(realpath "${2:?Pass a new output directory}")
cd "$(dirname "$0")/.."
source scripts/docker-common.sh
unset PYTHONHOME VIRTUAL_ENV SPLATSLAM_RGB_TOPIC SPLATSLAM_INFO_TOPIC SPLATSLAM_DEPTH_TOPIC
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg
export SPLATSLAM_LIVE_MAP=0 SPLATSLAM_ROS=0 SPLATSLAM_SEQUENCE="${3-fr1-desk}"
export SPLATSLAM_VALIDATION=1 FIXED_CAMERA=1 DEPTH_BACKEND=foundationgeo-trt
export XFEAT_DIR="$base/xfeat"
export XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/cache/torch" HF_HOME="$base/cache/huggingface"
# The first response from the model CDN can exceed the hub's 10 s default.
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-180}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-60}
export CUDA_VISIBLE_DEVICES=0
RGBD_SLAM_REVISION=$(git describe --always --dirty --abbrev=40)
SPLATSLAM_REVISION=$(git -C SplatSLAM rev-parse HEAD)
FOUNDATIONGEO_REVISION=$(git -C FoundationGeo rev-parse HEAD)
export RGBD_SLAM_REVISION SPLATSLAM_REVISION FOUNDATIONGEO_REVISION

folder=$(sequence_folder "$SPLATSLAM_SEQUENCE") || fail "Unknown TUM sequence: $SPLATSLAM_SEQUENCE"
mode=${4-rgb}
case "$mode:$SPLATSLAM_SEQUENCE" in
    rgb:*|wheels:fr2-pioneer-*) ;;
    wheels:*) fail 'Wheel odometry is available only on FR2 Pioneer drives' ;;
    *) fail 'Choose rgb or wheels' ;;
esac

input="$base/input/$folder"
mkdir -p "$base/data" "$input"
ensure_replay_rgb "$base/data" "$folder"
data="$base/data/$folder"
[[ -s $data/groundtruth.txt && -s $data/depth.txt && -d $data/depth ]] || fail "Incomplete $SPLATSLAM_SEQUENCE evaluation data"
ln -sfn "$data/rgb" "$input/rgb"
ln -sfn "$data/rgb.txt" "$input/rgb.txt"
SPLATSLAM_TOTAL_FRAMES=$(awk 'NF && $1 !~ /^#/ {n++} END {print n+0}' "$data/rgb.txt")
(( SPLATSLAM_TOTAL_FRAMES > 0 )) || fail 'Empty RGB index'
export SPLATSLAM_TOTAL_FRAMES

# Cache just the extracted /pose samples. Never give the mapper the ROS bag.
prepare_wheels() (
    local target=$1 tmp uv="$base/bootstrap/bin/uv" python="$base/bagreader/bin/python"
    [[ ! -s $target ]] || return 0
    export UV_PYTHON_INSTALL_DIR="$base/python" UV_CACHE_DIR="$base/uv"
    [[ -x $python ]] || "$uv" venv --python 3.10.17 "$base/bagreader"
    "$uv" pip install --python "$python" rosbags==0.11.11
    tmp=$(mktemp -d "$base/data/.odometry.XXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    echo "Downloading $SPLATSLAM_SEQUENCE wheel odometry from TUM ..."
    curl --fail --silent --show-error --location --retry 3 --connect-timeout 30 \
        "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg2/$folder.bag" -o "$tmp/robot.bag"
    "$python" scripts/bag_wheels.py "$tmp/robot.bag" "$tmp/wheels.txt"
    mv "$tmp/wheels.txt" "$target"
)
motion=()
if [[ $mode == wheels ]]; then
    wheels="$base/data/$folder-wheels.txt"
    prepare_wheels "$wheels"
    motion=(--wheels "$wheels" --wheel-fusion graph --wheel-offset "0.1,-0.04")
fi

camera() {
    PYTHONPATH="$PWD/FoundationGeo:$base/geometry:$PWD/src/shared" \
        SPLATSLAM_RGB_DIR="$input" "$base/camera/bin/python" -u src/camera/predict.py \
        --backend "$DEPTH_BACKEND" --fixed-camera --semantics "$@"
}
mapper() {
    PATH="$base/mapper/bin:$PATH" PYTHONPATH="$PWD:$PWD/src/mapper:$PWD/src/shared:$PWD/SplatSLAM" \
        LD_LIBRARY_PATH="$base/mapper/lib/python3.10/site-packages/torch/lib:$base/cuda/lib:${LD_LIBRARY_PATH:-}" \
        "$base/mapper/bin/python" -u "$@"
}
progress() {
    tee -i "$bundle/$1.log" | "$base/mapper/bin/python" scripts/splatslam-progress.py
}
stage_error() {
    tail -n 20 "$bundle/$1.log" >&2
    fail "$1 failed. See $bundle/$1.log"
}

# Build TensorRT before the mapper occupies device memory.
echo 'Preparing FoundationGeo weights and TensorRT engines ...'
camera --check 2>&1 | progress check || stage_error check
echo "Mapping $SPLATSLAM_SEQUENCE ($mode, $SPLATSLAM_TOTAL_FRAMES frames) with semantic regions and ORB + XFeat ..."
trap ':' INT
{
    camera | SPLATSLAM_OUTPUT_DIR="$bundle" mapper src/mapper/experiment.py \
        --profile splatslam-rgbd --semantics --motion-prior orb-xfeat --exposure --local-ba \
        --adaptive-seeds --densify --raster-overlap --scheduled-pruning --near-plane 0.2 --stable-projection \
        "${motion[@]}"
} 2>&1 | progress replay || stage_error replay
runs=("$bundle"/*-online-*)
[[ ${#runs[@]} == 1 && -s ${runs[0]}/metrics.json ]] || fail 'Expected one completed replay'
run=${runs[0]}
mapper evaluation/audit.py "$run" "$data/rgb.txt" > "$bundle/audit.json"
echo 'Scoring trajectories, images and geometry ...'
mkdir "$run/evaluation"
SPLATSLAM_DATA_DIR="$data" SPLATSLAM_EVALUATION_DIR="$run/evaluation" \
    mapper -m evaluation.export "$run" --all 2>&1 | progress scoring || stage_error scoring
trap - INT
mapper scripts/summarize-splatslam.py "$run"
