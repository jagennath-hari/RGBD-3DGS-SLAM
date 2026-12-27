#!/usr/bin/env bash
# Exercise the complete recommended replay and leave an auditable result bundle.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$root/scripts/docker-common.sh"
gpu=0
sequence=fr1-desk
ros=(--ros)
prior=()
build=()
while (($#)); do
    case "$1" in
        --gpu) gpu=${2:?Missing GPU index}; shift 2 ;;
        --sequence) sequence=${2:?Missing sequence}; shift 2 ;;
        --fresh-build) build=(--fresh-build); shift ;;
        --motion-prior)
            [[ ${2:-} == raster ]] || fail 'Validation supports --motion-prior raster'
            prior=(--motion-prior raster); shift 2 ;;
        --ros) ros=(--ros); shift ;;
        --no-ros) ros=(); shift ;;
        -h|--help)
            cat <<'HELP'
Run ./run.sh to download and score TUM FR1 Desk on GPU 0 with ROS 2.
PlotJuggler opens before mapping on a local X11 or XWayland desktop.
It stays open after the report until you close the window.
Press Ctrl+C once during mapping or scoring to save a partial report.

Optional settings
  --sequence NAME      fr1-desk, fr3-office or fr2-xyz
  --gpu N              Select another GPU
  --no-ros             Skip ROS publishing and observation
  --fresh-build        Pull base images and ignore cached build layers
  --motion-prior raster  Test additional pose hypotheses
HELP
            exit 0 ;;
        *) fail "Unknown validation option $1" ;;
    esac
done
[[ $gpu =~ ^[0-9]+$ ]] || fail 'Use a numeric GPU index'
folder=$(sequence_folder "$sequence") || fail 'Unknown validation sequence'
cd "$root"
check_docker
command -v setsid >/dev/null || fail 'Install util-linux for setsid'
command -v python3 >/dev/null || fail 'Install Python 3 for the replay audit'
missing=()
[[ -f SplatSLAM/gaussian_splatting_slam/online.py ]] || missing+=(SplatSLAM)
[[ -f UniDepth/hubconf.py ]] || missing+=(UniDepth)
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
viewer_ready=false
# shellcheck disable=SC2317  # Invoked through the EXIT trap.
cleanup() {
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

sync_dashboard() {
    # A parent git pull can leave a previously initialized viewer on the old tag.
    if [[ -e PlotJuggler/.git ]]; then
        [[ $(git -C PlotJuggler rev-parse HEAD) != "$(git rev-parse :PlotJuggler)" ]] || return 0
        if git -C PlotJuggler symbolic-ref -q HEAD || [[ -n $(git -C PlotJuggler status --porcelain) ]]; then
            echo 'PlotJuggler is on a branch or has local changes. Leaving it untouched.'
            return 1
        fi
    fi
    git submodule update --init --depth 1 -- PlotJuggler
}

open_dashboard() {
    if [[ -z ${DISPLAY:-} || ! -d /tmp/.X11-unix ]] || ! command -v xauth >/dev/null; then
        echo 'Using terminal progress. PlotJuggler needs a local X11 or XWayland display and xauth.'
        return
    fi
    echo 'Preparing the PlotJuggler dashboard ...'
    if ! sync_dashboard > "$bundle/viewer.log" 2>&1; then
        echo "Could not prepare PlotJuggler. Continuing in the terminal. See $bundle/viewer.log"
        return
    fi
    setsid ./scripts/start-splatslam-viewer.sh >> "$bundle/viewer.log" 2>&1 &
    viewer=$!
    # Allow the initial Docker build to finish before timing window startup.
    while [[ ! -f $bundle/viewer-started ]] && kill -0 "$viewer" 2>/dev/null; do sleep 0.25; done
    local deadline=$((SECONDS + 20))
    while kill -0 "$viewer" 2>/dev/null && ((SECONDS < deadline)); do
        if grep -q 'scene2dMediaViewer' "$bundle/viewer.log"; then
            viewer_ready=true
            echo 'PlotJuggler is open. RGB, predicted depth, the map and path appear with the first pose.'
            return
        fi
        sleep 0.25
    done
    echo "Could not confirm PlotJuggler startup. Continuing in the terminal. See $bundle/viewer.log"
}

# Keep diagnostics for troubleshooting. Only show milestones and progress in the demo.
progress() (
    trap '' INT
    if [[ ${SPLATSLAM_DEMO:-0} != 1 ]]; then exec cat; fi
    local line
    while IFS= read -r line; do
        case "$line" in
            'Building mixed-precision'*|'Loading TensorRT'*|'During mapping,'*|'Replay interrupted'*|'Evaluation interrupted'*) echo "$line" ;;
            'Mapping '*|'Images scored '*|'Depth pairs scored '*)
                if [[ -t 1 ]]; then printf '\r\033[K%s' "$line"; else echo "$line"; fi ;;
        esac
    done
    echo
)
stage_error() {
    tail -n 15 "$1" >&2
    fail "Stage failed. See $1"
}
launcher=(./scripts/start-splatslam.sh --profile splatslam-rgbd --gpu "$gpu")
# Let BuildKit see the terminal on stderr. The launcher merges runtime logs after building.
export SPLATSLAM_VALIDATION_DIR="$root/$bundle"
echo 'Preparing Docker images and UniDepthV2 ...'
"${launcher[@]}" --check "${build[@]}" | tee "$bundle/check.log" | progress || stage_error "$bundle/check.log"
audit=()
if ((${#ros[@]})); then
    mkdir -p data
    ensure_replay_rgb "$root/data" "$folder"
    if [[ ${SPLATSLAM_DEMO:-0} == 1 ]]; then open_dashboard; fi
    read -r depth_image _ < "$bundle/images.txt"
    echo "Observing ROS 2 on domain $ROS_DOMAIN_ID"
    setsid docker run --rm --init --network host --ipc host --user "$host_uid:$host_gid" \
        --cap-drop=ALL --security-opt=no-new-privileges -e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" \
        -e "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}" \
        -v "$root/tests/observe-splatslam-ros.py:/observer.py:ro" \
        --entrypoint bash "$depth_image" ros_entry.sh /observer.py \
        > "$bundle/ros-receipts.csv" &
    observer=$!
    audit=(--ros-receipts "$bundle/ros-receipts.csv")
fi
# Catch (don't ignore) INT so the predictor can handle it and close the stream.
trap ':' INT
echo "Starting $sequence. Initializing the map from the first RGB frames ..."
"${launcher[@]}" --sequence "$sequence" --output "$bundle" "${ros[@]}" "${prior[@]}" | tee -i "$bundle/replay.log" | progress || stage_error "$bundle/replay.log"
trap - INT
if [[ -n $observer ]]; then
    wait "$observer"
    observer=
fi
runs=("$bundle"/*-online-*)
[[ ${#runs[@]} == 1 && -s ${runs[0]}/metrics.json ]] || fail "Missing completed replay in $bundle"
run=${runs[0]}
python3 tests/verify-splatslam-replay.py "$run" "data/$folder/rgb.txt" "${audit[@]}" > "$bundle/audit.json"
echo 'Scoring saved frames and exporting the map. Ctrl+C saves available scores.'
trap ':' INT
./scripts/evaluate-splatslam.sh all "$run" --gpu "$gpu" 2>&1 > "$bundle/evaluation.log" | tee -i "$bundle/scoring.log" | progress || stage_error "$bundle/scoring.log"
trap - INT
kill -0 "$sampler" || fail 'GPU memory sampling stopped early'
awk -F, 'NR > 1 && $2+0 > peak {peak=$2+0} END {if (!peak) exit 1; print peak}' "$bundle/samples.csv" > "$bundle/peak-device-mib.txt"
status=0
python3 scripts/summarize-splatslam.py "$run" || status=$?
if $viewer_ready && ((status == 0 || status == 130)) && kill -0 "$viewer" 2>/dev/null; then
    # The separate viewer session owns Docker and Xauthority until the window closes.
    viewer=
    echo 'PlotJuggler is still open. Close the window when you finish inspecting the run.'
fi
exit "$status"
