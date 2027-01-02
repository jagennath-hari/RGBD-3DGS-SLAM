#!/usr/bin/env bash
# Exercise the complete recommended replay and leave an auditable result bundle.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/scripts/docker-common.sh"
gpu=0
sequence=
inputs=()
info_topic=
depth_topic=
rgb_topic=
ros=(--ros)
headless=0
prior=()
revisit=()
wheels=()
camera=()
scaling=()
tracking=()
semantics=()
backend=()
depth_name=FoundationGeo
stride=1
build=()
while (($#)); do
    case "$1" in
        --gpu) gpu=${2:?Missing GPU index}; shift 2 ;;
        --sequence) sequence=${2:?Missing sequence}; shift 2 ;;
        --depth-scale)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            scaling=("$1" "$2"); shift 2 ;;
        --rgb-topic|--camera-info-topic|--depth-topic)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            case "$1" in
                --rgb-topic) rgb_topic=$2 ;;
                --camera-info-topic) info_topic=$2 ;;
                --depth-topic) depth_topic=$2 ;;
            esac
            inputs+=("$1" "$2"); shift 2 ;;
        --fresh-build) build=(--fresh-build); shift ;;
        --headless) headless=1; shift ;;
        --semantics|--no-semantics) semantics=("$1"); shift ;;
        --depth-backend)
            case "${2:-}" in
                foundationgeo|foundationgeo-trt) ;;
                *) fail 'Choose foundationgeo-trt or foundationgeo' ;;
            esac
            backend=(--depth-backend "$2"); shift 2 ;;
        --tracking-steps|--stride)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || fail "$1 requires a positive integer"
            if [[ $1 == --stride ]]; then stride=$2; else tracking=(--tracking-steps "$2"); fi
            shift 2 ;;
        --intrinsics)
            check_intrinsics "${2:-}"
            camera=("$1" "$2"); shift 2 ;;
        --motion-prior)
            [[ ${2:-} =~ ^(none|raster|orb-pnp|orb-xfeat)$ ]] || fail 'Choose orb-xfeat, orb-pnp, raster or none'
            prior=(--motion-prior "$2"); shift 2 ;;
        --wheels|--wheel-offset|--wheel-fusion|--wheel-tilt|--accelerometer)
            [[ -n ${2:-} && $2 != --* ]] || fail "$1 requires a value"
            wheels+=("$1" "$2"); shift 2 ;;
        --wheel-depth) wheels+=("$1"); shift ;;
        --revisit|--splat-graph) revisit+=("$1"); shift ;;
        --ros) ros=(--ros); shift ;;
        --no-ros) ros=(); shift ;;
        -h|--help)
            cat <<'HELP'
Run ./run.sh to download and score TUM FR1 Desk on GPU 0 with ROS 2.
On a desktop the Gaussian map opens in your browser before mapping.
It stays available after the report until you close the tab.
Press Ctrl+C once during mapping or scoring to save a partial report.

For live ROS 2 use ./run.sh --rgb-topic /camera/image_raw
Optionally supply --camera-info-topic and/or --depth-topic for registered
640x480 RGB-D. With --depth-topic, --depth-scale sets the metres per raw unit.

Optional settings
  --sequence NAME      TUM dataset (default fr1-desk, see list below)
  --gpu N              Select another GPU
  --headless           Skip the viewer and keep the full dataset report
  --depth-backend NAME foundationgeo-trt (default) or foundationgeo (PyTorch)
  --no-semantics       Disable feature regions (on by default with predicted depth)
  --no-ros             Skip ROS publishing and observation
  --fresh-build        Pull base images and ignore cached build layers
  --motion-prior NAME  orb-xfeat (default) or orb-pnp (60 updates), raster or none (100)
  --splat-graph        Use the incremental RGB-D iSAM2 graph with revisits
  --revisit            Correct drift at places seen before (requires orb-xfeat)
  --wheels FILE        Fuse wheel odometry during replay (docs/inputs.md)
  --wheel-fusion MODE  graph (default), joint, filter or scale
                       joint optimizes pose and predicted depth scale with GTSAM
                       (requires orb-xfeat)
  --wheel-depth        Scale each predicted depth image by the wheels
  --accelerometer FILE Constrain gravity with TUM accelerometer.txt (requires --wheel-fusion joint)
  --wheel-tilt auto    Estimate camera tilt from turns (requires --wheel-fusion joint)
  --wheel-offset X,Y   Camera position in the wheel base, in metres
  --tracking-steps N   Override the maximum pose updates per tracked frame
  --intrinsics FX,FY,CX,CY
                       Use this calibration instead of estimating it from RGB
  --depth-scale auto   Reuse a saved profile for this camera and backend
  --depth-scale N      Multiply predicted depth to correct its metric scale
  --stride N           Replay every Nth RGB image (default 1)
HELP
            sequence_help
            exit 0 ;;
        *) fail "Unknown validation option $1" ;;
    esac
done
[[ $gpu =~ ^[0-9]+$ ]] || fail 'Use a numeric GPU index'
((${#revisit[@]} == 0)) || [[ ${prior[1]:-orb-xfeat} == orb-xfeat ]] || fail 'Use --revisit with --motion-prior orb-xfeat'
if ((${#inputs[@]})); then
    [[ -n $rgb_topic && -z $sequence && ${#ros[@]} == 1 ]] || fail 'Use --rgb-topic without --sequence or --no-ros for live inputs'
    [[ $stride == 1 ]] || fail 'Live RGB does not support replay indexing'
    ((${#wheels[@]} == 0)) || fail 'Use --wheels with a replay'
    sequence=live
    folder=
else
    sequence=${sequence:-fr1-desk}
    folder=$(sequence_folder "$sequence") || fail 'Unknown validation sequence'
fi
cd "$root"
[[ -z $depth_topic || ${semantics[0]:-} != --semantics ]] || fail "Semantic regions require predicted depth"
check_docker
command -v setsid >/dev/null || fail 'Install util-linux for setsid'
command -v python3 >/dev/null || fail 'Install Python 3 for progress reporting and replay checks'
missing=()
[[ -f SplatSLAM/gaussian_splatting_slam/online.py ]] || missing+=(SplatSLAM)
[[ -f FoundationGeo/foundationgeo/model/v1.py || ( -n $info_topic && -n $depth_topic ) ]] || missing+=(FoundationGeo)
if ((${#missing[@]})); then
    git submodule update --init -- "${missing[@]}"
fi
mkdir -p output/validation
bundle=$(mktemp -d "output/validation/$sequence-XXXXXXXX")
echo "Validation output $bundle"
git describe --always --dirty --abbrev=40 > "$bundle/revision.txt"
nvidia-smi -i "$gpu" --query-gpu=name,driver_version,memory.total --format=csv | tee "$bundle/gpu.csv"
# Compile only for the selected GPU when supported by the pinned CUDA toolchain.
if [[ -z ${TORCH_CUDA_ARCH_LIST:-} ]]; then
    arch=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)
    case "$arch" in
        7.0|7.5|8.0|8.6|8.9|9.0) export TORCH_CUDA_ARCH_LIST="$arch" ;;
    esac
fi
source "$root/config/docker.env"
# Device-level sampling includes plan building, mapping and offline evaluation.
# Keep the sampler and observer outside the terminal's Ctrl+C process group.
setsid nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,nounits -lms 500 > "$bundle/samples.csv" &
sampler=$!
observer=
viewer=
live_dir=
unset SPLATSLAM_LIVE_DIR
# shellcheck disable=SC2317,SC2329  # Invoked through the EXIT trap.
cleanup() {
    if [[ -n $live_dir ]]; then
        # The browser server keeps the final scene in memory after the replay.
        rm -f -- "$live_dir/active" "$live_dir/current.npz" "$live_dir/writing.npz"
        rmdir -- "$live_dir"
    fi
    if [[ -n $viewer ]]; then
        kill -TERM -- "-$viewer" 2>/dev/null || true
        wait "$viewer" || true
    fi
    if [[ -n $observer ]]; then
        kill "$observer" 2>/dev/null || true
        wait "$observer" || true
    fi
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" || true
}
trap cleanup EXIT

open_dashboard() {
    if ((headless)); then
        echo 'Headless mode. Using terminal progress.'
        return
    fi
    if [[ -z ${DISPLAY:-} && -z ${WAYLAND_DISPLAY:-} ]]; then
        echo 'No desktop detected. Using terminal progress.'
        return
    fi
    echo 'Preparing the Gaussian viewer ...'
    local image deadline url
    local reference=()
    if [[ -n $folder && -s data/$folder/groundtruth.txt ]]; then
        reference=(-v "$root/data/$folder/groundtruth.txt:/reference/groundtruth.txt:ro")
    fi
    if ! image=$(build_image "$IMAGE_PREFIX/gaussian-viewer:$IMAGE_TAG" "${build[@]}" \
        -f "$root/docker/viewer/Dockerfile" --target gaussian-viewer "$root"); then
        echo 'Viewer build failed. Continuing in the terminal.'
        return
    fi
    if ! live_dir=$(mktemp -d /dev/shm/splatslam.XXXXXXXX); then
        echo 'Shared memory unavailable. Continuing in the terminal.'
        return
    fi
    if ! touch "$live_dir/active"; then
        echo 'Cannot initialize the viewer. Continuing in the terminal.'
        return
    fi
    : > "$bundle/viewer.log"
    setsid docker run --rm --init --network host --user "$host_uid:$host_gid" \
        --cap-drop=ALL --security-opt=no-new-privileges -v "$live_dir:/live:ro" \
        -e "SPLATSLAM_DEPTH_TOPIC=$depth_topic" -e "SPLATSLAM_DEPTH_NAME=$depth_name" "${reference[@]}" "$image" > "$bundle/viewer.log" 2>&1 &
    viewer=$!
    deadline=$((SECONDS + 20))
    while kill -0 "$viewer" 2>/dev/null && ((SECONDS < deadline)); do
        url=$(awk '/^Viewer ready http:\/\/127[.]0[.]0[.]1:[0-9]+$/ {print $3; exit}' "$bundle/viewer.log")
        if [[ -n $url ]]; then
            export SPLATSLAM_LIVE_DIR="$live_dir"
            echo "Live Gaussian map at $url"
            if command -v xdg-open >/dev/null; then
                setsid xdg-open "$url" </dev/null >/dev/null 2>&1 &
            fi
            return
        fi
        sleep 0.2
    done
    echo "Viewer unavailable. Continuing in the terminal. See $bundle/viewer.log"
}

keep_viewer() {
    if [[ -n ${SPLATSLAM_LIVE_DIR:-} ]]; then
        if kill -0 "$viewer" 2>/dev/null; then
            viewer=
            echo 'Keep the Gaussian viewer tab open to explore the map. Close it when finished.'
        else
            echo "Viewer exited early. See $bundle/viewer.log"
        fi
    fi
}

# Keep diagnostics for troubleshooting. Only show milestones and progress in the demo.
progress() (
    trap '' INT
    if [[ ${SPLATSLAM_DEMO:-0} != 1 ]]; then exec cat; fi
    exec python3 scripts/splatslam-progress.py
)
stage_error() {
    tail -n 15 "$1" >&2
    fail "Stage failed. See $1"
}
launcher=(./scripts/start-splatslam.sh --profile splatslam-rgbd --gpu "$gpu" "${tracking[@]}" "${semantics[@]}" "${backend[@]}" "${camera[@]}" "${scaling[@]}")
if [[ $sequence == live ]]; then
    # No dataset or offline ground truth exists for a camera session.
    open_dashboard
    trap ':' INT
    "${launcher[@]}" "${inputs[@]}" "${build[@]}" "${prior[@]}" "${revisit[@]}" --output "$bundle" \
        | tee -i "$bundle/live.log" | progress || stage_error "$bundle/live.log"
    trap - INT
    keep_viewer
    echo "Saved live map and metrics under $bundle"
    exit 0
fi
# Let BuildKit see the terminal on stderr. The launcher merges runtime logs after building.
export SPLATSLAM_VALIDATION_DIR="$root/$bundle"
# Validate the replay settings before building images or downloading the dataset.
launcher+=("${prior[@]}" "${revisit[@]}" "${wheels[@]}")
echo "Preparing Docker images and $depth_name ..."
"${launcher[@]}" --check --sequence "$sequence" "${build[@]}" | tee "$bundle/check.log" | progress || stage_error "$bundle/check.log"
audit=(--stride "$stride")
if ((${#ros[@]})) || [[ ${SPLATSLAM_DEMO:-0} == 1 ]]; then
    mkdir -p data
    ensure_replay_rgb "$root/data" "$folder"
    if [[ ${SPLATSLAM_DEMO:-0} == 1 ]]; then open_dashboard; fi
fi
if ((${#ros[@]})); then
    read -r depth_image _ < "$bundle/images.txt"
    echo "Observing ROS 2 on domain $ROS_DOMAIN_ID"
    setsid docker run --rm --init --network host --ipc host --user "$host_uid:$host_gid" \
        --cap-drop=ALL --security-opt=no-new-privileges -e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" \
        -e "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}" \
        -v "$root/evaluation/observer.py:/observer.py:ro" \
        --entrypoint bash "$depth_image" ros_entry.sh /observer.py \
        > "$bundle/ros-receipts.csv" &
    observer=$!
    audit+=(--ros-receipts "$bundle/ros-receipts.csv")
fi
# Catch (don't ignore) INT so the predictor can handle it and close the stream.
trap ':' INT
echo "Starting $sequence. Initializing the map from the first RGB frames ..."
"${launcher[@]}" --sequence "$sequence" --stride "$stride" --output "$bundle" "${ros[@]}" | tee -i "$bundle/replay.log" | progress || stage_error "$bundle/replay.log"
trap - INT
if [[ -n $observer ]]; then
    wait "$observer"
    observer=
fi
runs=("$bundle"/*-online-*)
[[ ${#runs[@]} == 1 && -s ${runs[0]}/metrics.json ]] || fail "Missing completed replay in $bundle"
run=${runs[0]}
python3 evaluation/audit.py "$run" "data/$folder/rgb.txt" "${audit[@]}" > "$bundle/audit.json"
echo 'Scoring saved frames and exporting the map. Ctrl+C saves available scores.'
trap ':' INT
./scripts/evaluate-splatslam.sh all "$run" --gpu "$gpu" 2>&1 > "$bundle/evaluation.log" | tee -i "$bundle/scoring.log" | progress || stage_error "$bundle/scoring.log"
trap - INT
kill -0 "$sampler" || fail 'GPU memory sampling stopped early'
awk -F, 'NR > 1 && $2+0 > peak {peak=$2+0} END {if (!peak) exit 1; print peak}' "$bundle/samples.csv" > "$bundle/peak-device-mib.txt"
status=0
python3 scripts/summarize-splatslam.py "$run" || status=$?
if ((status == 0 || status == 130)); then keep_viewer; fi
exit "$status"
