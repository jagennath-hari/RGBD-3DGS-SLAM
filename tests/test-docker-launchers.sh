#!/usr/bin/env bash
# Validate argument handling and mount isolation without downloading images or data.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PATH="$work:$PATH" DOCKER_LOG="$work/log"
cat > "$work/docker" <<'SH'
#!/usr/bin/env bash
set -eu
printf '%s\n' "$@" >> "$DOCKER_LOG"
if [[ $1 == build && $2 == --iidfile ]]; then
    [[ ${FAIL_BUILD:-0} == 0 ]] || exit 42
    echo sha256:test > "$3"
fi
SH
chmod +x "$work/docker"
cd "$work"
launcher="$root/scripts/start-splatslam.sh"
"$launcher" --help >/dev/null
for args in --unknown '--mode baseline' '--mode rgb' '--mode depth-init' '--frames 0' '--stride 0' '--start -1' '--steps 2 --frames 3' '--steps 0' '--steps 30' '--mapping-steps 0' '--tracking-steps 0' '--frames 3 --steps 6 --mapping-steps 2' '--gpu -1' --cache '--build-only --check'; do
    read -ra options <<< "$args"
    if "$launcher" "${options[@]}" 2>/dev/null; then
        echo "Unexpected success: $args" >&2
        exit 1
    fi
done
[[ ! -e $DOCKER_LOG ]]
if FAIL_BUILD=1 "$launcher" --check; then exit 1; fi
if grep -Fxq run "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
"$launcher" --build-only
grep -Fxq build "$DOCKER_LOG"
if grep -Fxq run "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
"$launcher" --check --cache "$work/cache"
grep -Fxq -- --check "$DOCKER_LOG"
if grep -qE ':/data|:/output' "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
scene="$work/my data/rgbd_dataset_freiburg3_long_office_household"
mkdir -p "$scene/rgb"
echo index > "$scene/rgb.txt"
paths=(--data "$work/my data" --output "$work/out" --cache "$work/cache")
"$launcher" "${paths[@]}" --depth-cache "$work/ud"
if grep -Fxq -- --frames "$DOCKER_LOG"; then exit 1; fi
for pair in "--start 0" "--stride 1" "--tracking-steps 12" "--mapping-steps 4"; do
    grep -Fxq -- "${pair% *}" "$DOCKER_LOG"
    grep -Fxq -- "${pair#* }" "$DOCKER_LOG"
done
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --steps 12 --frames 3 --gpu 1 --mode rgbd --depth-cache "$work/ud"
for arg in "$scene/rgb:/data/rgb:ro" "$scene/rgb.txt:/data/rgb.txt:ro" "$work/out:/output" device=1 sha256:test 12 --frames 3 unidepth; do
    grep -Fxq -- "$arg" "$DOCKER_LOG"
done
[[ $(grep -Fxc run "$DOCKER_LOG") == 2 ]]
if grep -Eq ':/data(:|$)|groundtruth|depth.txt|/depth:' "$DOCKER_LOG"; then exit 1; fi
if grep -qxE 'host|--privileged' "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
mkdir -p "$scene/depth"
for f in depth groundtruth; do echo index > "$scene/$f.txt"; done
"$root/scripts/start-tum-fr3-office.sh" --headless "${paths[@]}"
grep -Fxq -- /config/tum.yaml "$DOCKER_LOG"
grep -Fxq -- "$work/my data:/data" "$DOCKER_LOG"
if grep -Fxq -- --privileged "$DOCKER_LOG"; then exit 1; fi
[[ $(grep -Fxc build "$DOCKER_LOG") == 1 ]]
grep -Fxq runtime "$DOCKER_LOG"
: > "$DOCKER_LOG"
"$root/scripts/start.sh" --viewer plotjuggler --build-only
grep -Fxq plotjuggler "$DOCKER_LOG"
[[ $(grep -Fxc build "$DOCKER_LOG") == 1 ]]
if grep -Fxq run "$DOCKER_LOG"; then exit 1; fi
echo "Launcher checks passed"
