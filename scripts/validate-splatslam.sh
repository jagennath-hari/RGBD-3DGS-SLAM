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
Press Ctrl+C once during mapping to save a partial report.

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
cleanup() {
    if [[ -n $observer ]]; then
        kill "$observer" 2>/dev/null || true
        wait "$observer" || true
    fi
    kill "$sampler" 2>/dev/null || true
    wait "$sampler" || true
}
trap cleanup EXIT
launcher=(./scripts/start-splatslam.sh --profile splatslam-rgbd --gpu "$gpu")
# Let BuildKit see the terminal on stderr. The launcher merges runtime logs after building.
export SPLATSLAM_VALIDATION_DIR="$root/$bundle"
"${launcher[@]}" --check "${build[@]}" | tee "$bundle/check.log"
audit=()
if ((${#ros[@]})); then
    mkdir -p data
    ensure_replay_rgb "$root/data" "$folder"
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
"${launcher[@]}" --sequence "$sequence" --output "$bundle" "${ros[@]}" "${prior[@]}" | tee -i "$bundle/replay.log"
trap - INT
if [[ -n $observer ]]; then
    wait "$observer"
    observer=
fi
runs=("$bundle"/*-online-*)
[[ ${#runs[@]} == 1 && -s ${runs[0]}/metrics.json ]] || fail "Missing completed replay in $bundle"
run=${runs[0]}
python3 tests/verify-splatslam-replay.py "$run" "data/$folder/rgb.txt" "${audit[@]}" > "$bundle/audit.json"
echo "Scoring saved frames and exporting map ..."
./scripts/evaluate-splatslam.sh all "$run" --gpu "$gpu" > "$bundle/evaluation.log"
kill -0 "$sampler" || fail 'GPU memory sampling stopped early'
awk -F, 'NR > 1 && $2+0 > peak {peak=$2+0} END {if (!peak) exit 1; print peak}' "$bundle/samples.csv" > "$bundle/peak-device-mib.txt"
python3 scripts/summarize-splatslam.py "$run"
