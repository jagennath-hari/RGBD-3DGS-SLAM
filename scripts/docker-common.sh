#!/usr/bin/env bash
# Shared by the MonoGS and SplatSLAM launchers.
fail() { echo "Error: $*" >&2; exit 1; }
# Return the exact dataset directory name shared by replay, audit and offline evaluation.
sequence_folder() {
    case "$1" in
        fr3-office) echo rgbd_dataset_freiburg3_long_office_household ;;
        fr1-desk) echo rgbd_dataset_freiburg1_desk ;;
        fr2-xyz) echo rgbd_dataset_freiburg2_xyz ;;
        ta-house-p003) echo tartanair_house_p003 ;;
        ta-house-p006) echo tartanair_house_p006 ;;
        *) return 1 ;;
    esac
}

ensure_replay_rgb() {
    local parent=$1 folder=$2 family
    if [[ $folder == tartanair_* ]]; then
        tum_ready "$parent/$folder" rgb || fail "Prepare $folder with scripts/prepare-tartanair.py first"
    else
        family=${folder#rgbd_dataset_}
        ensure_tum_dataset "$parent" "$folder" "${family%%_*}" rgb
    fi
}

# Download the sequence selected by a bundled TUM config. Extract into a temporary
# directory so interrupted downloads never appear to be a ready dataset.
tum_ready() {
    local dataset="$1"
    [[ -s "$dataset/rgb.txt" && -d "$dataset/rgb" ]] || return 1
    [[ ${2:-all} == rgb ]] || [[ -s "$dataset/depth.txt" && -s "$dataset/groundtruth.txt" && -d "$dataset/depth" ]]
}
ensure_tum_dataset() (
    local data_dir="$1" sequence="$2"
    local family="$3"
    local dataset="$data_dir/$sequence"
    local url="https://vision.in.tum.de/rgbd/dataset/$family/$sequence.tgz"
    if tum_ready "$dataset" "${4:-all}"; then
        echo "Using existing TUM dataset: $dataset"
        return
    fi
    [[ ! -e "$dataset" ]] || fail "TUM dataset is incomplete: $dataset. Move it aside and relaunch to download a fresh copy."
    command -v tar >/dev/null || fail 'tar is required to extract the TUM dataset'
    local download_dir
    download_dir=$(mktemp -d "$data_dir/.tum-download.XXXXXX")
    trap 'rm -rf -- "$download_dir"' EXIT
    echo "Downloading $sequence into $data_dir ..."
    if command -v curl >/dev/null; then
        curl --fail --location --retry 3 --connect-timeout 30 \
            --output "$download_dir/dataset.tgz" "$url"
    elif command -v wget >/dev/null; then
        wget --tries=3 --timeout=30 --output-document="$download_dir/dataset.tgz" "$url"
    else
        fail 'Install curl or wget on the host to download the TUM dataset'
    fi
    tar --extract --gzip --no-same-owner --file "$download_dir/dataset.tgz" --directory "$download_dir"
    tum_ready "$download_dir/$sequence" "${4:-all}" || fail 'Downloaded TUM archive is missing required dataset files'
    mv -T -- "$download_dir/$sequence" "$dataset"
    echo "TUM dataset ready: $dataset"
)

check_docker() {
    [[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Linux x86_64 is required'
    host_uid=$(id -u)
    host_gid=$(id -g)
    [[ $host_uid -gt 0 && $host_gid -gt 0 ]] || fail 'Run as your regular host user, without sudo'
    command -v docker >/dev/null || fail 'Docker is not installed'
    docker info >/dev/null 2>&1 || fail 'Cannot access Docker; check that the daemon is running and your user has access'
    docker buildx version >/dev/null 2>&1 || fail "Docker Buildx is required"
    export DOCKER_BUILDKIT=1
}

# Keep the build log visible while returning the exact image ID to the caller.
# Concurrent builds may move the same tag between docker build and docker run.
build_image() (
    local tag="$1" iid_file
    shift
    iid_file=$(mktemp)
    trap 'rm -f -- "$iid_file"' EXIT
    docker build --iidfile "$iid_file" --platform linux/amd64 -t "$tag" "$@" >&2 || exit 1
    [[ -s "$iid_file" ]] || fail "No local image produced for $tag"
    cat "$iid_file"
)
