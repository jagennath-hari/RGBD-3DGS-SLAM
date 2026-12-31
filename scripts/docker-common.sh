#!/usr/bin/env bash
# Docker and TUM dataset helpers for the SplatSLAM launchers.
fail() { echo "Error: $*" >&2; exit 1; }

# Use one allowlist for both launchers and their help output.
tum_sequences=(
    fr1-desk fr1-desk2 fr1-room fr1-plant fr1-360 fr1-teddy
    fr2-desk fr2-xyz fr2-coke fr2-flowerbouquet
    fr2-pioneer-360 fr2-pioneer-slam fr2-pioneer-slam2 fr2-pioneer-slam3
    fr3-office fr3-teddy fr3-walking-xyz fr3-large-cabinet
)

sequence_help() {
    printf '\nTUM sequences\n'
    printf '  %s\n' "${tum_sequences[*]}"
}

sequence_folder() {
    local name suffix
    for name in "${tum_sequences[@]}"; do
        [[ $1 == "$name" ]] || continue
        suffix=${name#*-}
        if [[ $name == fr3-office ]]; then suffix=long_office_household; fi
        echo "rgbd_dataset_freiburg${name:2:1}_${suffix//-/_}"
        return
    done
    return 1
}

check_intrinsics() {
    local number='([0-9]+[.]?[0-9]*|[.][0-9]+)'
    [[ $1 =~ ^$number,$number,$number,$number$ ]] || fail 'Use --intrinsics FX,FY,CX,CY in pixels'
}

check_wheels() {
    local number='-?([0-9]+[.]?[0-9]*|[.][0-9]+)'
    [[ -s $1 && -f $1 ]] || fail 'Use --wheels with rows of timestamp_s x_m y_m yaw_rad'
    [[ $2 =~ ^$number,$number$ ]] || fail 'Use --wheel-offset X,Y in metres'
}

tum_ready() {
    [[ -s "$1/rgb.txt" && -d "$1/rgb" ]]
}

# Extract to a temporary directory so interrupted downloads stay out of the dataset.
ensure_replay_rgb() (
    local data_dir=$1 sequence=$2 family
    family=${sequence#rgbd_dataset_}
    family=${family%%_*}
    local dataset="$data_dir/$sequence"
    local url="https://vision.in.tum.de/rgbd/dataset/$family/$sequence.tgz"
    if tum_ready "$dataset"; then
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
        local meter=(--silent --show-error)
        if [[ -t 2 ]]; then meter=(--progress-bar); fi
        curl "${meter[@]}" --fail --location --retry 3 --connect-timeout 30 \
            --output "$download_dir/dataset.tgz" "$url"
    elif command -v wget >/dev/null; then
        wget --tries=3 --timeout=30 --output-document="$download_dir/dataset.tgz" "$url"
    else
        fail 'Install curl or wget on the host to download the TUM dataset'
    fi
    tar --extract --gzip --no-same-owner --file "$download_dir/dataset.tgz" --directory "$download_dir"
    tum_ready "$download_dir/$sequence" || fail 'Downloaded TUM archive is missing required dataset files'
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
