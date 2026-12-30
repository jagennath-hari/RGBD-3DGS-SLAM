#!/usr/bin/env bash
# Headless FR1 Desk validation with the same binary RGB-D stream as the Docker demo.
set -euo pipefail
base=$(realpath "${1:?Pass the setup directory}")
bundle=$(realpath "${2:?Pass a new output directory}")
cd "$(dirname "$0")/.."
source scripts/docker-common.sh
unset PYTHONHOME VIRTUAL_ENV SPLATSLAM_RGB_TOPIC SPLATSLAM_INFO_TOPIC SPLATSLAM_DEPTH_TOPIC
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg
export SPLATSLAM_LIVE_MAP=0 SPLATSLAM_ROS=0 SPLATSLAM_SEQUENCE=fr1-desk
export SPLATSLAM_VALIDATION=1 FIXED_CAMERA=1 DEPTH_BACKEND=foundationgeo-trt
export XFEAT_DIR="$base/xfeat"
export XDG_CACHE_HOME="$base/cache" TORCH_HOME="$base/cache/torch" HF_HOME="$base/cache/huggingface"
export CUDA_VISIBLE_DEVICES=0
RGBD_SLAM_REVISION=$(git describe --always --dirty --abbrev=40)
SPLATSLAM_REVISION=$(git -C SplatSLAM rev-parse HEAD)
FOUNDATIONGEO_REVISION=$(git -C FoundationGeo rev-parse HEAD)
export RGBD_SLAM_REVISION SPLATSLAM_REVISION FOUNDATIONGEO_REVISION

folder=$(sequence_folder "$SPLATSLAM_SEQUENCE")
mkdir -p "$base/data" "$base/input"
ensure_replay_rgb "$base/data" "$folder"
data="$base/data/$folder"
[[ -s $data/groundtruth.txt && -s $data/depth.txt && -d $data/depth ]] || fail 'Incomplete FR1 Desk evaluation data'
ln -sfn "$data/rgb" "$base/input/rgb"
ln -sfn "$data/rgb.txt" "$base/input/rgb.txt"
SPLATSLAM_TOTAL_FRAMES=$(awk 'NF && $1 !~ /^#/ {n++} END {print n+0}' "$data/rgb.txt")
[[ $SPLATSLAM_TOTAL_FRAMES == 613 ]] || fail 'Expected all 613 FR1 Desk images'
export SPLATSLAM_TOTAL_FRAMES

camera() {
    PYTHONPATH="$PWD/FoundationGeo:$base/geometry:$PWD/src/shared" \
        SPLATSLAM_RGB_DIR="$base/input" "$base/camera/bin/python" -u src/camera/predict.py \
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
echo 'Mapping FR1 Desk with semantic regions, ORB + PnP, XFeat fallback and up to 60 pose updates ...'
trap ':' INT
{
    camera | SPLATSLAM_OUTPUT_DIR="$bundle" mapper src/mapper/experiment.py \
        --profile splatslam-rgbd --semantics --motion-prior orb-xfeat --exposure --local-ba \
        --adaptive-seeds --densify --raster-overlap --scheduled-pruning --near-plane 0.2 --stable-projection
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
