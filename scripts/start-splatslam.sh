#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"
source "$ROOT_DIR/scripts/docker-common.sh"

usage() {
    cat <<'HELP'
Usage: scripts/start-splatslam.sh [options]
  --build-only   Build the camera and SplatSLAM images and exit
  --fresh-build  Pull base images and rebuild both images without cached layers
  --check        Check inference, raster tracking and RGB-D mapping without a dataset
  --depth-backend NAME  trt-tuned-graph (default), foundationgeo, foundationgeo-trt, depthmaster, pytorch, fp32, trt-fp32, trt-linear,
                        trt-attention, trt-mixed, trt-balanced, trt-mixed-depth,
                        trt-half, trt-tuned-base or trt-tuned
  --calibrate-depth  Compare predicted depth with depth/ of a TUM format sequence and print
                     the --depth-scale for that camera (needs --intrinsics, first 10 selected images)
  --benchmark-depth  Compare TensorRT profiles and PyTorch against FP32 on identical RGB frames
  --probe-depth      Isolate FP16 effects by operation group in PyTorch
  --probe-trt        Toggle one FP16 group at a time in the trt-mixed encoder
  --mode MODE    Only rgbd is supported (default)
  --frames N     Optional debug frame limit (default entire sequence)
  --start N      Zero-based first RGB row (default 0)
  --stride N     RGB row interval (default 1, process every frame)
  --tracking-steps N  Maximum pose updates (60 with orb-pnp or orb-xfeat, 100 for other
                      keyframe runs, 12 for the original splatslam profile)
  --profile NAME splatslam-rgbd (ROS default), splatslam (legacy replay default), splatslam-keyframes or splatslam-window
  --exposure     Fit per-camera RGB gain and bias in splatslam-window
  --local-ba     Jointly optimize recent keyframe poses and Gaussians in splatslam-window
  splatslam-rgbd enables both plus keyframe-only insertion and density control
  --keyframe-steps N  Total mapping steps per later keyframe (150 single-view, 10 joint)
  --motion-prior NAME  raster, orb-pnp or orb-xfeat for RGB-D. Keyframe/window profiles
                       and live RGB-D also support last, smooth or regularized
  --revisit      Correct drift at places seen before (splatslam-rgbd with orb-xfeat)
  --rotation-keyframes  Also select keyframes on turns above 0.1 radians
  --adaptive-seeds  Initialize Gaussian scales from local three-neighbor distances
  --densify      Split and clone Gaussians using screen-space gradients
  --raster-overlap  Use compositor visibility for keyframes and window eviction
  --scheduled-pruning  Periodically prune weak or oversized Gaussians and reset opacity
  --stable-projection  Use a pose derivative matching the clamped projected covariance
  --near-plane M Tracking near plane for keyframe profiles (0.01 or 0.2 metres)
  --seed-spacing N  Gaussian seed grid interval in pixels (default 8)
  --fixed-camera  Estimate one camera from the first five selected RGB images
  --intrinsics FX,FY,CX,CY  Use this pinhole calibration, in pixels, for a replay
  --mapping-steps N   RGB-D updates per ordinary frame (1 for keyframe profiles, otherwise 4)
  --steps N      Legacy total mapping budget for a limited --frames run
  --depth-cache DIR  Depth model cache (default .cache/docker/)
  --gpu N        Host GPU index (default 0)
  --sequence NAME   fr3-office (default), fr1-desk, fr1-desk2, fr1-room, fr2-desk or fr2-xyz
  --sequence-dir DIR   Custom 640x480 RGB sequence with rgb.txt and rgb/
  --data DIR     Parent of datasets (default data/, auto-downloads TUM)
  --ros          Publish images, camera, TF, path, odometry, points and metrics via ROS 2
  --rgb-topic TOPIC  Live 640x480 RGB ROS 2 input instead of replay (implies --ros)
  --camera-info-topic TOPIC  Optional live sensor_msgs/CameraInfo
  --depth-topic TOPIC  Optional live aligned 16UC1 (mm) or 32FC1 (m) depth
  --depth-scale auto  Reuse a matching saved calibration with fixed intrinsics
  --depth-scale N  Multiply predicted depth, or override metres per raw unit with --depth-topic
  --headless     Run without a display (default)
  --semantics    Feature regions with splatslam-rgbd and trt-tuned-graph, foundationgeo, foundationgeo-trt or depthmaster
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
profile=
sequence=
sequence_dir=
rgb_topic=
ros=0
info_topic=
depth_topic=
depth_scale=
scaling=()
prior=()
semantics=()
revisit=()
rotation=()
seed_spacing=8
refinements=()
adjustments=()
keyframe_steps=
camera=()
intrinsics=
mapping_steps=
build_flags=()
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
        --fresh-build) build_flags=(--pull --no-cache); shift ;;
        --ros) ros=1; shift ;;
        --headless) shift ;;
        --semantics) semantics=(--semantics); shift ;;
        --camera-info-topic|--depth-topic|--depth-scale)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            case "$1" in
                --camera-info-topic) info_topic=$2 ;;
                --depth-topic) depth_topic=$2 ;;
                --depth-scale) depth_scale=$2 ;;
            esac
            shift 2 ;;
        --sequence|--sequence-dir|--rgb-topic)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            [[ -z $sequence ]] || fail 'Select exactly one sequence or live RGB topic'
            case "$1" in
                --sequence)
                    sequence_folder "$2" >/dev/null || fail 'Unknown sequence (see --help)'
                    sequence=$2 ;;
                --sequence-dir) sequence=custom; sequence_dir=$2 ;;
                --rgb-topic) sequence=live; rgb_topic=$2; ros=1 ;;
            esac
            shift 2 ;;
        --exposure|--local-ba) adjustments+=("$1"); shift ;;
        --adaptive-seeds|--densify|--raster-overlap|--scheduled-pruning|--stable-projection) refinements+=("$1"); shift ;;
        --revisit) revisit=(--revisit); shift ;;
        --rotation-keyframes) rotation=(--rotation-keyframes); shift ;;
        --fixed-camera) camera=(--fixed-camera); shift ;;
        --build-only|--check|--calibrate-depth|--benchmark-depth|--probe-depth|--probe-trt)
            [[ $action == train ]] || fail 'Select only one action'
            action="$1"; shift ;;
        --intrinsics|--near-plane|--profile|--motion-prior|--seed-spacing|--keyframe-steps|--depth-backend|--mode|--tracking-steps|--mapping-steps|--frames|--start|--stride|--depth-cache|--steps|--gpu|--data|--output|--cache)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            case "$1" in
                --intrinsics) intrinsics="$2" ;;
                --near-plane)
                    [[ $2 == 0.01 || $2 == 0.2 ]] || fail "Use --near-plane 0.01 or 0.2"
                    refinements+=("$1" "$2") ;;
                --seed-spacing) seed_spacing="$2" ;;
                --motion-prior)
                    case "$2" in
                        last|smooth|regularized|raster|orb-pnp|orb-xfeat) prior=(--motion-prior "$2") ;;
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
[[ $mode == rgbd ]] || fail 'Only RGB-D supervision is supported'
[[ ( -z $frames || $frames =~ ^[1-9][0-9]*$ ) && $stride =~ ^[1-9][0-9]*$ ]] || fail 'Frames and stride must be positive integers'
[[ $start =~ ^(0|[1-9][0-9]*)$ ]] || fail 'Start must be a nonnegative integer'
[[ $seed_spacing =~ ^[1-9][0-9]*$ ]] || fail 'Seed spacing must be a positive integer'
sequence=${sequence:-fr3-office}
if [[ -n $info_topic || -n $depth_topic ]]; then
    [[ $sequence == live ]] || fail 'Camera inputs require --rgb-topic'
fi
camera_id=${SPLATSLAM_CAMERA_ID:-}
if [[ -z $camera_id && $sequence == fr[123]-* ]]; then camera_id="tum-${sequence%%-*}"; fi
if [[ $depth_scale == auto ]]; then
    [[ -z $depth_topic && -n $intrinsics && -n $camera_id && $sequence != live ]] ||
        fail 'Automatic depth scale needs replay with known intrinsics and a camera ID'
    depth_scale=$(python3 "$ROOT_DIR/src/shared/depth_profiles.py" "$depth_cache" "$camera_id" "${backend:-trt-tuned-graph}" "$intrinsics")
    echo "Loaded $camera_id depth scale $depth_scale" >&2
fi
if [[ -n $depth_scale ]]; then
    [[ $depth_scale =~ ^[0-9]*[.]?[0-9]+$ && $depth_scale =~ [1-9] ]] || fail 'Use --depth-scale with a positive decimal multiplier'
    if [[ -z $depth_topic ]]; then
        awk -v scale="$depth_scale" 'BEGIN {exit !(scale >= 0.2 && scale <= 5)}' ||
            fail 'Without --depth-topic, --depth-scale is a correction near 1 (0.2 to 5), not metres per raw unit'
        scaling=(--depth-scale "$depth_scale")
    fi
fi
if [[ $action == --calibrate-depth ]]; then
    [[ -n $intrinsics && -z $depth_scale ]] || fail '--calibrate-depth requires --intrinsics and no --depth-scale'
fi
if [[ -n $intrinsics ]]; then
    check_intrinsics "$intrinsics"
    [[ $sequence != live ]] || fail 'Live RGB takes its calibration from --camera-info-topic'
    ((${#camera[@]} == 0)) || fail 'Select either --fixed-camera or --intrinsics'
    camera=(--intrinsics "$intrinsics")
fi
if [[ $sequence == custom ]]; then
    tum_ready "$sequence_dir" || fail 'Custom sequence requires rgb/ and rgb.txt'
elif [[ $sequence == live ]]; then
    [[ $start == 0 && $stride == 1 ]] || fail 'Live RGB does not support replay indexing'
    for topic in "$rgb_topic" "$info_topic" "$depth_topic"; do
        [[ -z $topic ]] && continue
        [[ $topic =~ ^(/[a-zA-Z_][a-zA-Z_0-9]*)+$ && $topic != /splatslam/* ]] \
            || fail 'Use absolute input topics outside /splatslam/'
    done
    [[ $rgb_topic != "$info_topic" && $rgb_topic != "$depth_topic" && ( -z $info_topic || $info_topic != "$depth_topic" ) ]] \
        || fail 'Use distinct RGB, CameraInfo and depth topics'
fi
if ((ros)); then
    [[ $action == train || $action == --build-only ]] || fail 'ROS requires replay or live mapping'
    [[ $ROS_DOMAIN_ID =~ ^(0|[1-9][0-9]?)$ || $ROS_DOMAIN_ID =~ ^(1[0-9]{2}|2[0-2][0-9]|23[0-2])$ ]] || fail 'ROS_DOMAIN_ID must be 0 to 232'
    profile=${profile:-splatslam-rgbd}
fi
if ((${#semantics[@]})); then profile=${profile:-splatslam-rgbd}; fi
profile=${profile:-splatslam}
# Normalize historical CLI spellings before building either container command.
case "$profile" in
    monogs) profile=splatslam-keyframes ;;
    monogs-window) profile=splatslam-window ;;
    monogs-native) profile=splatslam-rgbd ;;
esac
if [[ $profile == splatslam-rgbd ]]; then
    [[ $seed_spacing == 8 && ( $sequence == live || ${#prior[@]} == 0 || ${prior[1]:-} =~ ^(raster|orb-pnp|orb-xfeat)$ ) && ${#rotation[@]} == 0 && ${#refinements[@]} == 0 ]] || fail 'Use splatslam-window to override the RGB-D camera, sampling or density settings'
    adjustments=(--exposure --local-ba --adaptive-seeds --densify --raster-overlap --scheduled-pruning --near-plane 0.2 --stable-projection)
fi
((${#revisit[@]} == 0)) || [[ $profile == splatslam-rgbd && ${prior[1]:-} == orb-xfeat ]] \
    || fail 'Use --revisit with splatslam-rgbd and --motion-prior orb-xfeat'
[[ $profile == splatslam-window || $profile == splatslam-rgbd || ${#adjustments[@]} == 0 ]] || fail 'Exposure and local BA require splatslam-window or splatslam-rgbd'
profile_args=(--profile "$profile" --seed-spacing "$seed_spacing" "${prior[@]}" "${revisit[@]}" "${rotation[@]}" "${refinements[@]}" "${adjustments[@]}")
case "$profile" in
    splatslam-keyframes|splatslam-window|splatslam-rgbd)
        [[ -n $intrinsics ]] || camera=(--fixed-camera)
        if [[ ${prior[1]:-} =~ ^orb-(pnp|xfeat)$ ]]; then
            tracking_steps=${tracking_steps:-60}
        else
            tracking_steps=${tracking_steps:-100}
        fi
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
[[ -f "$ROOT_DIR/SplatSLAM/gaussian_splatting_slam/online.py" ]] \
    || fail 'Run git submodule update --init -- SplatSLAM UniDepth'
target=unidepth
depth_name=UniDepthV2
comparison=()
if [[ $action == --benchmark-depth || $action == --probe-depth || $action == --probe-trt ]]; then
    ((${#camera[@]} + ${#scaling[@]} == 0)) || fail 'Camera options require replay or --check'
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
    foundationgeo|foundationgeo-trt|depthmaster)
        target=$backend
        if [[ $backend == depthmaster ]]; then depth_name=DepthMaster; else depth_name=FoundationGeo; fi
        [[ -z $depth_topic ]] || fail "$depth_name requires RGB input without a depth topic" ;;
    trt-fp32|trt-linear|trt-attention|trt-mixed|trt-balanced|trt-mixed-depth|trt-half|trt-tuned-base|trt-tuned|trt-tuned-graph) target=unidepth-trt ;;
    *) fail 'Unknown depth backend (see --help)' ;;
esac
if ((${#semantics[@]})); then
    [[ $profile == splatslam-rgbd && ( $backend == trt-tuned-graph || $backend == foundationgeo || $backend == foundationgeo-trt || $backend == depthmaster ) && -z $depth_topic ]] \
        || fail 'Semantic regions require splatslam-rgbd and predicted depth with trt-tuned-graph, foundationgeo, foundationgeo-trt or depthmaster'
    camera+=("--semantics")
    profile_args+=("--semantics")
fi
depth_revision=
if [[ -n $info_topic && -n $depth_topic ]]; then
    target=sensor
    backend=sensor
elif [[ $target == unidepth* ]]; then
    [[ -f "$ROOT_DIR/UniDepth/hubconf.py" ]] || fail 'Run git submodule update --init -- UniDepth'
    depth_revision=$(git -C "$ROOT_DIR/UniDepth" describe --always --dirty --abbrev=40)
fi
check_docker
if [[ -n ${SPLATSLAM_VALIDATION_DIR:-} && $action == train ]]; then
    # Replay the exact images checked in this run, even if another build moves the tags.
    read -r depth_image image < "$SPLATSLAM_VALIDATION_DIR/images.txt"
else
    depth_image=$(build_image "$IMAGE_PREFIX/$target:$IMAGE_TAG" "${build_flags[@]}" -f "$ROOT_DIR/docker/camera/Dockerfile" \
        --target "$target" --build-arg "CUDA_RUNTIME_IMAGE=$SPLATSLAM_BASE_IMAGE" "$ROOT_DIR")
    if [[ ${#comparison[@]} == 0 && $action != --calibrate-depth ]]; then
        revision=$(git -C "$ROOT_DIR/SplatSLAM" describe --always --dirty --abbrev=40)
        image=$(build_image "$IMAGE_PREFIX/splatslam:$IMAGE_TAG" "${build_flags[@]}" -f "$ROOT_DIR/docker/mapper/Dockerfile" \
            --build-arg "MAX_JOBS=$MAX_JOBS" --build-arg "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST" \
            --build-arg "SPLATSLAM_REVISION=$revision" "$ROOT_DIR")
    fi
fi
[[ $action != --build-only ]] || exit 0

mkdir -p -- "$cache_dir"
run=(docker run --rm --init --user "$host_uid:$host_gid" --cap-drop=ALL --security-opt=no-new-privileges)
predict=("${run[@]}" --log-driver=none)
if [[ $target != sensor ]]; then
    mkdir -p -- "$depth_cache"
    predict+=(--gpus "device=$gpu" -e "UNIDEPTH_REVISION=$depth_revision" -v "$(realpath -- "$depth_cache"):/cache")
fi
map_rgbd=("${run[@]}" --gpus "device=$gpu" -e "DEPTH_BACKEND=$backend" -v "$(realpath -- "$cache_dir"):/cache" -e "UNIDEPTH_REVISION=$depth_revision")
if [[ $sequence == live ]]; then
    inputs=(-e "SPLATSLAM_INFO_TOPIC=$info_topic" -e "SPLATSLAM_DEPTH_TOPIC=$depth_topic" -e "SPLATSLAM_DEPTH_SCALE=$depth_scale")
    predict+=("${inputs[@]}")
    map_rgbd+=("${inputs[@]}")
elif ((${#scaling[@]})); then
    map_rgbd+=(-e "SPLATSLAM_DEPTH_SCALE=$depth_scale")
fi
if [[ -n ${SPLATSLAM_VALIDATION_DIR:-} ]]; then
    if [[ $action == --check ]]; then
        printf '%s %s\n' "$depth_image" "$image" > "$SPLATSLAM_VALIDATION_DIR/images.txt"
    fi
    # Capture both runtime streams in the validation log, after native Docker progress.
    exec 2>&1
    read -r project_revision < "$SPLATSLAM_VALIDATION_DIR/revision.txt"
    map_rgbd+=(-e SPLATSLAM_VALIDATION=1 -e "RGBD_SLAM_REVISION=$project_revision")
elif [[ $sequence == live && ${SPLATSLAM_DEMO:-0} == 1 ]]; then
    exec 2>&1
    if [[ $target != sensor ]]; then echo "Preparing $depth_name weights ..."; fi
fi
if ((${#camera[@]})); then map_rgbd+=(-e FIXED_CAMERA=1 -e "SPLATSLAM_INTRINSICS=$intrinsics"); fi
if [[ $action == --check ]]; then
    if [[ ${SPLATSLAM_DEMO:-0} == 1 ]]; then echo "Preparing $depth_name weights ..."; fi
    "${predict[@]}" "$depth_image" --backend "$backend" "${camera[@]}" --check
    # The demo prepares TensorRT before the mapper occupies GPU memory. Keep
    # the full CUDA test suite for explicit validation and developer checks.
    if [[ ${SPLATSLAM_DEMO:-0} == 1 ]]; then exit 0; fi
    exec "${map_rgbd[@]}" --mount "type=bind,src=$ROOT_DIR/tests/gpu,dst=/checks,readonly" \
        "$image" python experiment.py --check "${profile_args[@]}" "${budget[@]}"
fi

mkdir -p -- "$output_dir"
if [[ $sequence != live ]]; then
    if [[ $sequence != custom ]]; then
        mkdir -p -- "$data_dir"
        folder=$(sequence_folder "$sequence")
        ensure_replay_rgb "$data_dir" "$folder"
        sequence_dir="$data_dir/$folder"
    fi
    dataset=$(realpath -- "$sequence_dir")
    if [[ -n ${SPLATSLAM_VALIDATION_DIR:-} ]]; then
        total=$(awk -v stride="$stride" 'NF && $1 !~ /^#/ {n++} END {print int((n + stride - 1) / stride)}' "$dataset/rgb.txt")
        map_rgbd+=(-e "SPLATSLAM_TOTAL_FRAMES=$total")
    fi
    predict+=(-v "$dataset/rgb:/data/rgb:ro" -v "$dataset/rgb.txt:/data/rgb.txt:ro")
fi
selection=(--start "$start" --stride "$stride")
[[ -z $frames ]] || selection+=(--frames "$frames")
out=$(realpath -- "$output_dir")
if ((${#comparison[@]})); then
    exec "${predict[@]}" -v "$out:/output" -v "$ROOT_DIR/tools/benchmark.py:/opt/inference/benchmark.py:ro" \
        --entrypoint python "$depth_image" \
        -u benchmark.py "${comparison[@]}" "${selection[@]}"
fi

if [[ $action == --calibrate-depth ]]; then
    # The only action that mounts sensor depth.
    [[ -s "$dataset/depth.txt" && -d "$dataset/depth" ]] || fail 'Depth calibration requires depth/ and depth.txt'
    exec "${predict[@]}" -e "SPLATSLAM_CAMERA_ID=$camera_id" -v "$dataset/depth:/data/depth:ro" -v "$dataset/depth.txt:/data/depth.txt:ro" \
        "$depth_image" --backend "$backend" "${camera[@]}" --calibrate-depth --frames 10 "${selection[@]}" 2>&1
fi

# Only the predictor sees RGB. The mapper reads a binary pipe and has no dataset mount.
map_rgbd+=(-e "SPLATSLAM_SEQUENCE=$sequence" -i -v "$out:/output")
if [[ -n ${SPLATSLAM_LIVE_DIR:-} ]]; then
    map_rgbd+=(-e SPLATSLAM_LIVE_MAP=1 -v "$SPLATSLAM_LIVE_DIR:/live")
fi
if ((ros)); then
    # A private socket carries frame acknowledgements, never pose data.
    sync_dir=$(mktemp -d)
    cleanup_ros() {
        rm -f -- "$sync_dir/delivered.sock"
        rmdir -- "$sync_dir"
    }
    trap cleanup_ros EXIT
    # Only the downstream CPU publisher can read the optional plot reference.
    reference=()
    if [[ $sequence != live && -f $dataset/groundtruth.txt && -s $dataset/groundtruth.txt ]]; then
        reference=(-v "$dataset/groundtruth.txt:/reference/groundtruth.txt:ro")
    fi
    dds=(--network host --ipc host -e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
         -e "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}" -e SPLATSLAM_ROS=1 --entrypoint bash)
    predict+=("${dds[@]}" -v "$sync_dir:/run/splatslam" -e "SPLATSLAM_RGB_TOPIC=$rgb_topic" "$depth_image" ros_entry.sh predict.py)
    map_rgbd+=(-e SPLATSLAM_ROS=1 --log-driver=none)
    publish=(docker run --rm --init -i --user "$host_uid:$host_gid" --cap-drop=ALL
             --security-opt=no-new-privileges "${dds[@]}" -v "$sync_dir:/run/splatslam:ro"
             "${reference[@]}" "$depth_image" ros_entry.sh ros_output.py)
else
    predict+=("$depth_image")
fi
predict+=(--backend "$backend" "${camera[@]}" "${scaling[@]}" "${selection[@]}")
map_rgbd+=("$image" python -u experiment.py "${profile_args[@]}" --tracking-steps "$tracking_steps" "${budget[@]}" "${selection[@]}")
# Only the predictor stops acquisition. Preserve its pipe through map export.
trap ':' INT
echo 'During mapping, press Ctrl+C once to finish the current frame and save progress.' >&2
if ((ros)); then
    "${predict[@]}" | (trap '' INT; exec "${map_rgbd[@]}") | (trap '' INT; exec "${publish[@]}")
else
    "${predict[@]}" | (trap '' INT; exec "${map_rgbd[@]}")
fi
trap - INT
