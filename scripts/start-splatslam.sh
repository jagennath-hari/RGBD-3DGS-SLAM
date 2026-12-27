#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"
source "$ROOT_DIR/scripts/docker-common.sh"

usage() {
    cat <<'HELP'
Usage: scripts/start-splatslam.sh [options]
  --build-only   Build the UniDepthV2 and SplatSLAM images and exit
  --check        Check inference, raster tracking and RGB-D mapping without a dataset
  --depth-backend NAME  trt-tuned-graph (default), pytorch, fp32, trt-fp32, trt-linear,
                        trt-attention, trt-mixed, trt-balanced, trt-mixed-depth,
                        trt-half, trt-tuned-base or trt-tuned
  --benchmark-depth  Compare TensorRT profiles and PyTorch against FP32 on identical RGB frames
  --probe-depth      Isolate FP16 effects by operation group in PyTorch
  --probe-trt        Toggle one FP16 group at a time in the trt-mixed encoder
  --mode MODE    Only rgbd is supported (default)
  --frames N     Optional debug frame limit (default entire sequence)
  --start N      Zero-based first RGB row (default 0)
  --stride N     RGB row interval (default 1, process every frame)
  --tracking-steps N  Pose updates per frame after initialization (default 12)
  --profile NAME splatslam (default), splatslam-keyframes, splatslam-window or splatslam-rgbd
  --exposure     Fit per-camera RGB gain and bias in splatslam-window
  --local-ba     Jointly optimize recent keyframe poses and Gaussians in splatslam-window
  splatslam-rgbd enables both plus keyframe-only insertion and density control
  --keyframe-steps N  Total mapping steps per later keyframe (150 single-view, 10 joint)
  --motion-prior NAME  Keyframe profiles only. Use last, smooth or regularized
  --rotation-keyframes  Also select keyframes on turns above 0.1 radians
  --adaptive-seeds  Initialize Gaussian scales from local three-neighbor distances
  --densify      Split and clone Gaussians using screen-space gradients
  --raster-overlap  Use compositor visibility for keyframes and window eviction
  --scheduled-pruning  Periodically prune weak or oversized Gaussians and reset opacity
  --stable-projection  Use a pose derivative matching the clamped projected covariance
  --near-plane M Tracking near plane for keyframe profiles (0.01 or 0.2 metres)
  --seed-spacing N  Gaussian seed grid interval in pixels (default 8)
  --fixed-camera  Estimate one camera from the first five selected RGB images
  --mapping-steps N   RGB-D updates per frame (default 4, plus 60 bootstrap updates)
  --steps N      Legacy total mapping budget for a limited --frames run
  --depth-cache DIR  UniDepthV2 cache (default .cache/docker/)
  --gpu N        Host GPU index (default 0)
  --data DIR     Dataset parent (default data/, downloads TUM FR3 if missing)
  --output DIR   Parent for unique run directories (default output/splatslam/)
  --cache DIR    Writable model and library cache (default .cache/splatslam/)
  -h, --help     Print this message
HELP
}

action=train
backend=
gpu=0
steps=
tracking_steps=
profile=splatslam
prior=()
rotation=()
seed_spacing=8
refinements=()
adjustments=()
keyframe_steps=
camera=()
mapping_steps=
mode=rgbd
frames=
start=0
stride=1
depth_cache="$ROOT_DIR/.cache/docker"
data_dir="$ROOT_DIR/data"
output_dir="$ROOT_DIR/output/splatslam"
cache_dir="$ROOT_DIR/.cache/splatslam"
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --exposure|--local-ba) adjustments+=("$1"); shift ;;
        --adaptive-seeds|--densify|--raster-overlap|--scheduled-pruning|--stable-projection) refinements+=("$1"); shift ;;
        --rotation-keyframes) rotation=(--rotation-keyframes); shift ;;
        --fixed-camera) camera=(--fixed-camera); shift ;;
        --build-only|--check|--benchmark-depth|--probe-depth|--probe-trt)
            [[ $action == train ]] || fail 'Select only one action'
            action="$1"; shift ;;
        --near-plane|--profile|--motion-prior|--seed-spacing|--keyframe-steps|--depth-backend|--mode|--tracking-steps|--mapping-steps|--frames|--start|--stride|--depth-cache|--steps|--gpu|--data|--output|--cache)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            case "$1" in
                --near-plane)
                    [[ $2 == 0.01 || $2 == 0.2 ]] || fail "Use --near-plane 0.01 or 0.2"
                    refinements+=("$1" "$2") ;;
                --seed-spacing) seed_spacing="$2" ;;
                --motion-prior)
                    case "$2" in
                        last|smooth|regularized) prior=(--motion-prior "$2") ;;
                        *) fail 'Unknown motion prior (see --help)' ;;
                    esac ;;
                --profile) profile="$2" ;;
                --keyframe-steps) keyframe_steps="$2" ;;
                --tracking-steps) tracking_steps="$2" ;;
                --mapping-steps) mapping_steps="$2" ;;
                --depth-backend) backend="$2" ;;
                --mode) mode="$2" ;;
                --frames) frames="$2" ;;
                --start) start="$2" ;;
                --stride) stride="$2" ;;
                --depth-cache) depth_cache="$2" ;;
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
[[ $mode == rgbd ]] || fail 'Only UniDepthV2 RGB-D supervision is supported'
[[ ( -z $frames || $frames =~ ^[1-9][0-9]*$ ) && $stride =~ ^[1-9][0-9]*$ ]] || fail 'Frames and stride must be positive integers'
[[ $start =~ ^(0|[1-9][0-9]*)$ ]] || fail 'Start must be a nonnegative integer'
[[ $seed_spacing =~ ^[1-9][0-9]*$ ]] || fail 'Seed spacing must be a positive integer'
# Normalize historical CLI spellings before building either container command.
case "$profile" in
    monogs) profile=splatslam-keyframes ;;
    monogs-window) profile=splatslam-window ;;
    monogs-native) profile=splatslam-rgbd ;;
esac
if [[ $profile == splatslam-rgbd ]]; then
    [[ $seed_spacing == 8 && ${#prior[@]} == 0 && ${#rotation[@]} == 0 && ${#refinements[@]} == 0 ]] || fail 'Use splatslam-window to override the RGB-D camera, sampling or density settings'
    adjustments=(--exposure --local-ba --adaptive-seeds --densify --raster-overlap --scheduled-pruning --near-plane 0.2 --stable-projection)
fi
[[ $profile == splatslam-window || $profile == splatslam-rgbd || ${#adjustments[@]} == 0 ]] || fail 'Exposure and local BA require splatslam-window or splatslam-rgbd'
profile_args=(--profile "$profile" --seed-spacing "$seed_spacing" "${prior[@]}" "${rotation[@]}" "${refinements[@]}" "${adjustments[@]}")
case "$profile" in
    splatslam-keyframes|splatslam-window|splatslam-rgbd)
        camera=(--fixed-camera)
        tracking_steps=${tracking_steps:-100}
        mapping_steps=${mapping_steps:-1}
        if [[ $profile != splatslam-keyframes ]]; then
            keyframe_steps=${keyframe_steps:-10}
        else
            keyframe_steps=${keyframe_steps:-150}
        fi
        [[ -z $steps && $keyframe_steps =~ ^[1-9][0-9]*$ && $mapping_steps =~ ^[1-9][0-9]*$ ]] \
            || fail 'Use positive per-frame and keyframe budgets with keyframe profiles'
        ((keyframe_steps >= mapping_steps)) || fail 'Keyframe steps must cover mapping steps'
        profile_args+=(--keyframe-steps "$keyframe_steps") ;;
    splatslam)
        ((${#refinements[@]} == 0)) || fail "Refinements require a keyframe profile"
        ((${#rotation[@]} == 0)) || fail "Rotation keyframes require a keyframe profile"
        ((${#prior[@]} == 0)) || fail "The splatslam profile already uses a motion prior"
        [[ -z $keyframe_steps ]] || fail '--keyframe-steps requires a keyframe profile'
        tracking_steps=${tracking_steps:-12} ;;
    *) fail 'Unknown profile (see --help)' ;;
esac
[[ $tracking_steps =~ ^[1-9][0-9]*$ && ${mapping_steps:-4} =~ ^[1-9][0-9]*$ ]] || fail 'Use positive tracking and mapping steps'
budget=(--mapping-steps "${mapping_steps:-4}")
if [[ -n $steps ]]; then
    [[ -z $mapping_steps && -n $frames && $steps =~ ^[1-9][0-9]*$ && $steps -ge $frames ]] || fail 'Use --steps only with --frames, at least one step per frame and no --mapping-steps'
    budget=(--steps "$steps")
fi
[[ $gpu =~ ^[0-9]+$ ]] || fail '--gpu must be a device index'
[[ -f "$ROOT_DIR/SplatSLAM/gaussian_splatting_slam/online.py" && -f "$ROOT_DIR/UniDepth/hubconf.py" ]] \
    || fail 'Run git submodule update --init -- SplatSLAM UniDepth'
target=unidepth
comparison=()
if [[ $action == --benchmark-depth || $action == --probe-depth || $action == --probe-trt ]]; then
    ((${#camera[@]} == 0)) || fail 'Fixed camera requires replay or --check'
    [[ $action == --probe-depth ]] || target=unidepth-trt
    comparison=("$action")
    if [[ -n $backend ]]; then
        [[ $action == --benchmark-depth && $backend == trt-* ]] || fail 'Only --benchmark-depth accepts a TensorRT candidate'
        comparison+=(--candidate "$backend")
    fi
else
    backend=${backend:-trt-tuned-graph}
fi
case "$backend" in
    ""|pytorch|fp32) ;;
    trt-fp32|trt-linear|trt-attention|trt-mixed|trt-balanced|trt-mixed-depth|trt-half|trt-tuned-base|trt-tuned|trt-tuned-graph) target=unidepth-trt ;;
    *) fail 'Unknown depth backend (see --help)' ;;
esac
check_docker
depth_revision=$(git -C "$ROOT_DIR/UniDepth" describe --always --dirty --abbrev=40)
depth_image=$(build_image "$IMAGE_PREFIX/$target:$IMAGE_TAG" -f "$ROOT_DIR/docker/Dockerfile" \
    --target "$target" --build-arg "CUDA_RUNTIME_IMAGE=$CUDA_RUNTIME_IMAGE" "$ROOT_DIR")
if ((${#comparison[@]} == 0)); then
    revision=$(git -C "$ROOT_DIR/SplatSLAM" describe --always --dirty --abbrev=40)
    image=$(build_image "$IMAGE_PREFIX/splatslam:$IMAGE_TAG" -f "$ROOT_DIR/docker/splatslam/Dockerfile" \
        --build-arg "MAX_JOBS=$MAX_JOBS" --build-arg "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" \
        --build-arg "SPLATSLAM_REVISION=$revision" "$ROOT_DIR")
fi
[[ $action != --build-only ]] || exit 0

mkdir -p -- "$cache_dir" "$depth_cache"
run=(docker run --rm --init --gpus "device=$gpu" --user "$host_uid:$host_gid"
     --cap-drop=ALL --security-opt=no-new-privileges)
predict=("${run[@]}" -e "UNIDEPTH_REVISION=$depth_revision" --log-driver=none -v "$(realpath -- "$depth_cache"):/cache")
map_rgbd=("${run[@]}" -e "DEPTH_BACKEND=$backend" -v "$(realpath -- "$cache_dir"):/cache" -e "UNIDEPTH_REVISION=$depth_revision")
if ((${#camera[@]})); then map_rgbd+=(-e FIXED_CAMERA=1); fi
if [[ $action == --check ]]; then
    "${predict[@]}" "$depth_image" --backend "$backend" "${camera[@]}" --check
    exec "${map_rgbd[@]}" "$image" python experiment.py --check "${profile_args[@]}" "${budget[@]}"
fi

mkdir -p -- "$data_dir" "$output_dir"
sequence=rgbd_dataset_freiburg3_long_office_household
ensure_tum_dataset "$data_dir" "$sequence" freiburg3 rgb
dataset=$(realpath -- "$data_dir/$sequence")
selection=(--start "$start" --stride "$stride")
[[ -z $frames ]] || selection+=(--frames "$frames")
predict+=(-v "$dataset/rgb:/data/rgb:ro" -v "$dataset/rgb.txt:/data/rgb.txt:ro")
out=$(realpath -- "$output_dir")
if ((${#comparison[@]})); then
    exec "${predict[@]}" -v "$out:/output" --entrypoint python "$depth_image" \
        -u benchmark.py "${comparison[@]}" "${selection[@]}"
fi
# Only the predictor sees RGB. The mapper reads a bounded binary pipe and has no dataset mount.
"${predict[@]}" "$depth_image" --backend "$backend" "${camera[@]}" "${selection[@]}" | \
    "${map_rgbd[@]}" -i -v "$out:/output" \
    "$image" python experiment.py "${profile_args[@]}" --tracking-steps "$tracking_steps" "${budget[@]}" "${selection[@]}"
