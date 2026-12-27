#!/usr/bin/env bash
# Mount tracking inputs read-only. Only offline "all" and "export" get a writable destination.
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/config/docker.env"
source "$ROOT_DIR/scripts/docker-common.sh"

usage() {
    cat <<'HELP'
Usage: scripts/evaluate-splatslam.sh export|all|images|geometry|raster RUN [options]
  export              Write Gaussian PLY and both TUM trajectories without a dataset or GPU
  all                 Export, plot, and evaluate RGB plus available offline references
  --output DIR        Destination for export or all (default RUN/evaluation)
  --sequence-dir DIR  Exact dataset folder (required for custom RGB, except export)
  --data DIR          Parent of named dataset folders
  --gpu N             GPU index for rendering (default 0)
  --stride N          Score every Nth view (default 1)
  --cache DIR         Mapper cache for learned image metrics
Images and geometry also accept MonoGS replays. Images allows --keyframes MANIFEST [--monogs-ply FILE].
HELP
}
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (($# < 2)); then usage >&2; exit 1; fi
action=$1
extras=()
case "$action" in
    images) evaluator=evaluate-splatslam-images.py ;;
    geometry) evaluator=evaluate-splatslam-geometry.py ;;
    raster) evaluator=compare-splatslam-raster.py ;;
    all|export) evaluator=export-splatslam.py; extras+=("--$action") ;;
    *) fail "Select export, all, images, geometry or raster" ;;
esac
run=$(realpath -- "$2")
shift 2
gpu=0
stride=1
files=()
data_dir="$ROOT_DIR/data"
dataset=
out=
cache="$ROOT_DIR/.cache/splatslam"
while (($#)); do
    [[ -n ${2:-} ]] || fail "$1 requires a value"
    case "$1" in
        --gpu) gpu="$2" ;;
        --stride) stride="$2" ;;
        --data) data_dir="$2" ;;
        --sequence-dir) dataset="$2" ;;
        --output) out="$2" ;;
        --cache) cache="$2" ;;
        --keyframes|--monogs-ply)
            [[ $action == images && -f "$2" ]] || fail "Expected an image evaluation input file"
            files+=(-v "$(realpath -- "$2"):/inputs/${1#--}:ro")
            extras+=("$1" "/inputs/${1#--}") ;;
        *) fail "Unknown option: $1" ;;
    esac
    shift 2
done
[[ $gpu =~ ^[0-9]+$ && $stride =~ ^[1-9][0-9]*$ ]] || fail "Invalid GPU index or stride"
if [[ ( $action == images || $action == geometry ) && -s "$run/estimates.json" ]]; then
    [[ -s "$run/timestamps.json" && -s "$run/point_cloud/final/point_cloud.ply" ]] || fail "Incomplete MonoGS replay"
    metadata="$run/estimates.json"
else
    [[ -s "$run/metrics.json" && -s "$run/map.pt" && -s "$run/trajectory.jsonl" ]] || fail "Expected a completed run"
    metadata="$run/metrics.json"
fi
sequence=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("sequence","fr3-office"))' "$metadata")
check_docker
image="$IMAGE_PREFIX/splatslam:$IMAGE_TAG"
if [[ -n ${SPLATSLAM_VALIDATION_DIR:-} ]]; then
    read -r _ image < "$SPLATSLAM_VALIDATION_DIR/images.txt"
fi
docker image inspect "$image" >/dev/null || fail "Run scripts/start-splatslam.sh --check to build the mapper image"
mounts=(-v "$run:/results/$(basename -- "$run"):ro" -v "$ROOT_DIR/tests/$evaluator:/opt/experiment/evaluate.py:ro")
if [[ $action != raster ]]; then
    for helper in verify-splatslam-replay.py evaluate-splatslam-{images,geometry,trajectory}.py; do
        mounts+=(-v "$ROOT_DIR/tests/$helper:/opt/experiment/$helper:ro")
    done
fi
if [[ $action != raster && $action != export ]]; then
    if [[ -z $dataset ]]; then
        folder=$(sequence_folder "$sequence") || fail 'Provide --sequence-dir DIR for RGB evaluation or use export without a dataset'
        dataset="$data_dir/$folder"
    fi
    dataset=$(realpath -- "$dataset")
    [[ -s "$dataset/rgb.txt" ]] || fail "Expected rgb.txt"
    mounts+=(-v "$dataset/rgb.txt:/data/rgb.txt:ro")
    if [[ $action != geometry ]]; then
        [[ -d "$dataset/rgb" ]] || fail "Expected rgb/"
        mounts+=(-v "$dataset/rgb:/data/rgb:ro")
    fi
    if [[ $action == all || $action == geometry ]]; then
        if [[ -s "$dataset/groundtruth.txt" ]]; then
            mounts+=(-v "$dataset/groundtruth.txt:/data/groundtruth.txt:ro")
            if [[ -d "$dataset/depth" && -s "$dataset/depth.txt" ]] && sequence_folder "$sequence" >/dev/null; then
                mounts+=(-v "$dataset/depth:/data/depth:ro" -v "$dataset/depth.txt:/data/depth.txt:ro")
            elif [[ $action == geometry ]]; then
                fail "Geometry requires reference depth and a supported reference camera"
            fi
        elif [[ $action == geometry ]]; then
            fail "Geometry requires groundtruth.txt"
        fi
    fi
fi
if [[ $action == all || $action == export ]]; then
    out=${out:-"$run/evaluation"}
    out=$(realpath -m -- "$out")
    [[ $out != / && $out != "$run" && $run != "$out/"* ]] || fail 'Use a separate evaluation directory'
    if [[ $action == all ]]; then
        [[ $dataset != "$out" && $dataset != "$out/"* && $out != "$dataset/"* ]] || fail 'Keep exports outside the input dataset'
    fi
    mkdir -p -- "$out"
    mounts+=(-v "$out:/evaluation")
    echo "Writing $out" >&2
elif [[ -n $out ]]; then
    fail "--output requires export or all"
fi
if [[ $action != export ]]; then
    [[ -d "$cache" ]] || fail "Expected the mapper cache from a completed run"
    mounts+=(--gpus "device=$gpu" -v "$(realpath -- "$cache"):/cache:ro")
fi
# shellcheck disable=SC2154  # check_docker sets the invoking UID and GID.
exec docker run --rm --init --network none -e MPLCONFIGDIR=/tmp/matplotlib --user "$host_uid:$host_gid" \
    --cap-drop=ALL --security-opt=no-new-privileges \
    "${mounts[@]}" "${files[@]}" "$image" python -u evaluate.py "/results/$(basename -- "$run")" --stride "$stride" "${extras[@]}"
