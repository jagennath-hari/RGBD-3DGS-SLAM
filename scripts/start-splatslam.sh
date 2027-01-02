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
  --depth-backend NAME  foundationgeo-trt (default) or foundationgeo (PyTorch)
  --calibrate-depth  Compare predicted depth with depth/ of a TUM format sequence and print
                     the --depth-scale for that camera (needs --intrinsics, first 10 selected images)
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
  --motion-prior NAME  orb-xfeat (RGB-D default), orb-pnp, raster or none. Keyframe/window profiles
                       and live RGB-D also support last, smooth or regularized
  --splat-graph  Use the incremental RGB-D iSAM2 graph with revisits
  --revisit      Correct drift at places seen before (splatslam-rgbd with orb-xfeat)
  --wheels FILE  Fuse wheel odometry with camera tracking during replay
                 (timestamp_s x_m y_m yaw_rad, needs orb-xfeat or orb-pnp)
  --wheel-offset X,Y  Camera position in the wheel base, in metres (default 0,0)
  --wheel-fusion MODE  graph (default), joint, filter or scale
                       joint optimizes pose and predicted depth scale with GTSAM
                       (splatslam-rgbd with orb-xfeat)
  --wheel-depth  Scale each predicted depth image by the wheels (needs --wheels and orb-xfeat)
  --accelerometer FILE  Constrain gravity with TUM accelerometer.txt (requires --wheel-fusion joint)
  --wheel-tilt auto  Estimate camera tilt from turns (requires --wheel-fusion joint)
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
  --sequence NAME   TUM dataset (default fr3-office, see list below)
  --sequence-dir DIR   Custom 640x480 RGB sequence with rgb.txt and rgb/
  --data DIR     Parent of datasets (default data/, auto-downloads TUM)
  --ros          Publish images, camera, TF, path, odometry, points and metrics via ROS 2
  --rgb-topic TOPIC  Live 640x480 RGB ROS 2 input instead of replay (implies --ros)
  --camera-info-topic TOPIC  Optional live sensor_msgs/CameraInfo
  --depth-topic TOPIC  Optional live aligned 16UC1 (mm) or 32FC1 (m) depth
  --depth-scale auto  Reuse a matching saved calibration with fixed intrinsics
  --depth-scale N  Multiply predicted depth, or override metres per raw unit with --depth-topic
  --headless     Run without a display (default)
  --no-semantics Disable feature regions (on for splatslam-rgbd with predicted depth)
  --output DIR   Parent for unique run directories (default output/splatslam/)
  --cache DIR    Writable model and library cache (default .cache/splatslam/)
  -h, --help     Print this message
HELP
    sequence_help
}

action=train
backend=foundationgeo-trt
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
semantics=auto
revisit=()
wheels=
accelerometer=
wheel_offset=0,0
wheel_fusion=
wheel_tilt=
wheel_depth=()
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
        --semantics) semantics=on; shift ;;
        --no-semantics) semantics=off; shift ;;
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
        --revisit|--splat-graph) revisit+=("$1"); shift ;;
        --wheel-depth) wheel_depth=(--wheel-depth); shift ;;
        --rotation-keyframes) rotation=(--rotation-keyframes); shift ;;
        --fixed-camera) camera=(--fixed-camera); shift ;;
        --build-only|--check|--calibrate-depth)
            [[ $action == train ]] || fail 'Select only one action'
            action="$1"; shift ;;
        --wheels|--wheel-fusion|--wheel-tilt|--wheel-offset|--accelerometer|--intrinsics|--near-plane|--profile|--motion-prior|--seed-spacing|--keyframe-steps|--depth-backend|--mode|--tracking-steps|--mapping-steps|--frames|--start|--stride|--depth-cache|--steps|--gpu|--data|--output|--cache)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            case "$1" in
                --wheels) wheels="$2" ;;
                --accelerometer) accelerometer="$2" ;;
                --wheel-tilt)
                    [[ $2 == auto ]] || fail 'Choose auto for --wheel-tilt'
                    wheel_tilt="$2" ;;
                --wheel-fusion)
                    [[ $2 =~ ^(graph|joint|filter|scale)$ ]] || fail 'Choose graph, joint, filter or scale for --wheel-fusion'
                    wheel_fusion="$2" ;;
                --wheel-offset) wheel_offset="$2" ;;
                --intrinsics) intrinsics="$2" ;;
                --near-plane)
                    [[ $2 == 0.01 || $2 == 0.2 ]] || fail "Use --near-plane 0.01 or 0.2"
                    refinements+=("$1" "$2") ;;
                --seed-spacing) seed_spacing="$2" ;;
                --motion-prior)
                    case "$2" in
                        none|last|smooth|regularized|raster|orb-pnp|orb-xfeat) prior=(--motion-prior "$2") ;;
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
    depth_scale=$(python3 "$ROOT_DIR/src/shared/depth_profiles.py" "$depth_cache" "$camera_id" "$backend" "$intrinsics")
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
if [[ $semantics == on ]]; then profile=${profile:-splatslam-rgbd}; fi
profile=${profile:-splatslam}
# Normalize historical CLI spellings before building either container command.
case "$profile" in
    monogs) profile=splatslam-keyframes ;;
    monogs-window) profile=splatslam-window ;;
    monogs-native) profile=splatslam-rgbd ;;
esac
if [[ $profile == splatslam-rgbd ]]; then
    if ((${#prior[@]} == 0)); then prior=(--motion-prior orb-xfeat); fi
    [[ $seed_spacing == 8 && ( $sequence == live || ${prior[1]} =~ ^(none|raster|orb-pnp|orb-xfeat)$ ) && ${#rotation[@]} == 0 && ${#refinements[@]} == 0 ]] || fail 'Use splatslam-window to override the RGB-D camera, sampling or density settings'
    adjustments=(--exposure --local-ba --adaptive-seeds --densify --raster-overlap --scheduled-pruning --near-plane 0.2 --stable-projection)
fi
((${#revisit[@]} == 0)) || [[ $profile == splatslam-rgbd && ${prior[1]:-} == orb-xfeat ]] \
    || fail 'Use --revisit with splatslam-rgbd and --motion-prior orb-xfeat'
[[ $profile == splatslam-window || $profile == splatslam-rgbd || ${#adjustments[@]} == 0 ]] || fail 'Exposure and local BA require splatslam-window or splatslam-rgbd'
if [[ -n $wheels || -n $wheel_fusion || $wheel_offset != 0,0 ]]; then
    check_wheels "$wheels" "$wheel_offset"
    [[ $sequence != live && ${prior[1]:-} =~ ^orb-(pnp|xfeat)$ ]] || fail 'Use --wheels with a replay and orb-xfeat or orb-pnp'
fi
if [[ -n $accelerometer ]]; then
    [[ $wheel_fusion == joint ]] || fail 'Use --accelerometer with --wheel-fusion joint'
    [[ -f $accelerometer && -s $accelerometer && -r $accelerometer ]] \
        || fail 'Use --accelerometer with a readable file of timestamp_s ax ay az rows'
fi
[[ -z $wheel_tilt || $wheel_fusion == joint ]] || fail 'Use --wheel-tilt with --wheel-fusion joint'
if [[ -n $wheels && " ${revisit[*]} " == *" --splat-graph "* && $wheel_fusion != joint ]]; then
    fail 'Use --wheel-fusion joint with --splat-graph and wheels'
fi
if [[ $wheel_fusion == joint ]]; then
    [[ $profile == splatslam-rgbd && ${prior[1]:-} == orb-xfeat && -z $depth_topic ]] \
        || fail 'Joint wheel fusion requires splatslam-rgbd, orb-xfeat and predicted depth'
    [[ ! ,${SPLAT_EXPERIMENTS:-}, =~ ,(multiview|spatial|jointdepth), ]] \
        || fail 'Joint wheel fusion cannot combine with depth refinement'
    wheel_depth=(--wheel-depth)
fi
((${#wheel_depth[@]} == 0)) || [[ -n $wheels && -z $depth_topic && ${prior[1]:-} == orb-xfeat ]] \
    || fail 'Use --wheel-depth with --wheels, predicted depth and orb-xfeat'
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
    || fail 'Run git submodule update --init -- SplatSLAM'
case "$backend" in
    foundationgeo|foundationgeo-trt) ;;
    *) fail 'Choose foundationgeo-trt or foundationgeo' ;;
esac
# Both ends of the frame stream must agree on whether it carries features.
if [[ $profile == splatslam-rgbd && -z $depth_topic && $action != --calibrate-depth ]]; then
    if [[ $semantics != off ]]; then
        camera+=(--semantics)
        profile_args+=(--semantics)
    fi
elif [[ $semantics == on ]]; then
    fail 'Semantic regions require splatslam-rgbd mapping and predicted depth'
fi
depth_revision=
if [[ -n $info_topic && -n $depth_topic ]]; then
    backend=sensor
else
    [[ -f "$ROOT_DIR/FoundationGeo/foundationgeo/model/v1.py" ]] \
        || fail 'Run git submodule update --init -- FoundationGeo'
    depth_revision=$(git -C "$ROOT_DIR/FoundationGeo" describe --always --dirty --abbrev=40)
fi
check_docker
if [[ -n ${SPLATSLAM_VALIDATION_DIR:-} && $action == train ]]; then
    # Replay the exact images checked in this run, even if another build moves the tags.
    read -r depth_image image < "$SPLATSLAM_VALIDATION_DIR/images.txt"
else
    depth_image=$(build_image "$IMAGE_PREFIX/$backend:$IMAGE_TAG" "${build_flags[@]}" -f "$ROOT_DIR/docker/camera/Dockerfile" \
        --target "$backend" --build-arg "CUDA_RUNTIME_IMAGE=$SPLATSLAM_BASE_IMAGE" "$ROOT_DIR")
    if [[ $action != --calibrate-depth ]]; then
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
if [[ $backend != sensor ]]; then
    mkdir -p -- "$depth_cache"
    predict+=(--gpus "device=$gpu" -v "$(realpath -- "$depth_cache"):/cache")
fi
map_rgbd=("${run[@]}" --gpus "device=$gpu" -e "DEPTH_BACKEND=$backend" -v "$(realpath -- "$cache_dir"):/cache" -e "FOUNDATIONGEO_REVISION=$depth_revision")
if [[ -n ${SPLAT_EXPERIMENTS:-} ]]; then
    map_rgbd+=(-e "SPLAT_EXPERIMENTS=$SPLAT_EXPERIMENTS")
fi
if [[ -v SPLAT_SEED ]]; then
    map_rgbd+=(-e "SPLAT_SEED=$SPLAT_SEED")
fi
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
    if [[ $backend != sensor ]]; then echo "Preparing FoundationGeo weights ..."; fi
fi
if ((${#camera[@]})); then map_rgbd+=(-e FIXED_CAMERA=1 -e "SPLATSLAM_INTRINSICS=$intrinsics"); fi
if [[ $action == --check ]]; then
    if [[ ${SPLATSLAM_DEMO:-0} == 1 ]]; then echo "Preparing FoundationGeo weights ..."; fi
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
if [[ $action == --calibrate-depth ]]; then
    # The only action that mounts sensor depth.
    [[ -s "$dataset/depth.txt" && -d "$dataset/depth" ]] || fail 'Depth calibration requires depth/ and depth.txt'
    exec "${predict[@]}" -e "SPLATSLAM_CAMERA_ID=$camera_id" -v "$dataset/depth:/data/depth:ro" -v "$dataset/depth.txt:/data/depth.txt:ro" \
        "$depth_image" --backend "$backend" "${camera[@]}" --calibrate-depth --frames 10 "${selection[@]}" 2>&1
fi

# Only the predictor sees RGB. The mapper reads a binary pipe and has no dataset mount.
map_rgbd+=(-e "SPLATSLAM_SEQUENCE=$sequence" -i -v "$out:/output")
if [[ -n $wheels ]]; then
    map_rgbd+=(-v "$(realpath -- "$wheels"):/wheels.txt:ro")
    profile_args+=(--wheels /wheels.txt "--wheel-offset=$wheel_offset" --wheel-fusion "${wheel_fusion:-graph}" "${wheel_depth[@]}")
    if [[ -n $wheel_tilt ]]; then profile_args+=(--wheel-tilt "$wheel_tilt"); fi
fi
if [[ -n $accelerometer ]]; then
    map_rgbd+=(-v "$(realpath -- "$accelerometer"):/accelerometer.txt:ro")
    profile_args+=(--accelerometer /accelerometer.txt)
fi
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
