#!/usr/bin/env bash
# Validate argument handling and mount isolation without downloading images or data.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PATH="$work:$PATH" DOCKER_LOG="$work/log"
check_launcher_option() {
    awk -v key="$1" -v value="$2" 'prev == key && $0 == value {found=1} {prev=$0} END {exit !found}' "$DOCKER_LOG"
}
cat > "$work/docker" <<'SH'
#!/usr/bin/env bash
set -eu
# The predictor and mapper run concurrently. Keep each command's arguments together.
{
    flock 9
    printf '%s\n' "$@" >&9
} 9>> "$DOCKER_LOG"
if [[ $1 == build && $2 == --iidfile ]]; then
    [[ ${FAIL_BUILD:-0} == 0 ]] || exit 42
    echo sha256:test > "$3"
fi
SH
chmod +x "$work/docker"
cd "$work"
launcher="$root/scripts/start-splatslam.sh"
"$launcher" --help >/dev/null
for args in '--viewer invalid' '--sequence invalid' '--rgb-topic camera' '--rgb-topic /splatslam/rgb' \
    '--semantics --profile splatslam' '--semantics --depth-backend pytorch' \
    '--semantics --rgb-topic /rgb --depth-topic /depth' \
    '--depth-backend depthmaster --rgb-topic /rgb --depth-topic /depth' '--depth-backend unknown' \
    '--depth-topic /sensor' '--camera-info-topic /info' '--rgb-topic /rgb --depth-topic /rgb' \
    '--rgb-topic /rgb --camera-info-topic /splatslam/camera_info' '--depth-scale 0' '--depth-scale 1.2x' '--rgb-topic /rgb --depth-scale 0.001' \
    '--rgb-topic /rgb --depth-topic /depth --depth-scale 0' '--rgb-topic /rgb --depth-topic /splatslam/depth' \
    '--sequence fr2-xyz --rgb-topic /camera/rgb' '--rgb-topic /rgb --stride 2' '--ros --check' '--ros --motion-prior smooth' \
    '--sequence-dir /missing' '--ros --benchmark-depth' '--depth-backend unknown'  '--probe-depth --check' '--benchmark-depth --probe-depth' \
    '--probe-depth --depth-backend fp32' --unknown '--mode baseline' '--mode rgb' '--mode depth-init' \
    '--frames 0' '--stride 0' '--start -1' '--steps 2 --frames 3' '--steps 0' '--steps 30' \
    '--mapping-steps 0' '--tracking-steps 0' '--frames 3 --steps 6 --mapping-steps 2' \
    '--gpu -1' --cache '--build-only --check' '--profile bad' '--keyframe-steps 10' \
    '--profile splatslam-window --mapping-steps 11' '--profile splatslam-window --steps 9 --frames 4' \
    '--profile splatslam-keyframes --local-ba' '--exposure' '--profile splatslam-rgbd --near-plane 0.01' '--near-plane 0.2' '--profile splatslam-keyframes --near-plane -1' '--profile splatslam-keyframes --near-plane 0.5' \
    '--adaptive-seeds' '--densify' '--scheduled-pruning' '--raster-overlap' '--stable-projection' \
    '--seed-spacing 0' '--seed-spacing 1.5' '--seed-spacing -2' '--motion-prior' '--motion-prior last' '--rotation-keyframes' \
    '--profile splatslam-window --motion-prior invalid' '--profile splatslam-keyframes --steps 123 --frames 10' '--profile splatslam-keyframes --keyframe-steps 0' \
    '--profile splatslam-keyframes --mapping-steps 5 --keyframe-steps 3' '--profile splatslam-keyframes --probe-depth' \
    --intrinsics '--intrinsics 500,500,320' '--intrinsics 500,500,320,x' '--intrinsics 500,500,320,240 --fixed-camera' \
    '--intrinsics 500,500,320,240 --rgb-topic /rgb' '--intrinsics 500,500,320,240 --probe-depth' \
    '--depth-scale 1.2 --probe-depth' '--calibrate-depth --rgb-topic /rgb' '--calibrate-depth' \
    '--calibrate-depth --intrinsics 500,500,320,240 --depth-scale 1.2' \
    '--profile splatslam-rgbd --wheels /missing' '--profile splatslam-rgbd --wheel-offset 0.1,0'; do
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
env -u CUDA_RUNTIME_IMAGE "$launcher" --build-only
grep -Fxq 'CUDA_RUNTIME_IMAGE=nvidia/cuda:12.1.1-base-ubuntu22.04' "$DOCKER_LOG"
[[ $(grep -Fxc build "$DOCKER_LOG") == 2 ]]
if grep -Eq '^(run|runtime)$' "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
"$launcher" --check --cache "$work/cache"
grep -Fxq -- --check "$DOCKER_LOG"
grep -Fxq -- "type=bind,src=$root/tests/gpu,dst=/checks,readonly" "$DOCKER_LOG"
check_launcher_option --target foundationgeo-trt
check_launcher_option --backend foundationgeo-trt
if grep -qE ':/data|:/output' "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
scene="$work/my data/rgbd_dataset_freiburg3_long_office_household"
mkdir -p "$scene/rgb"
echo index > "$scene/rgb.txt"
paths=(--data "$work/my data" --output "$work/out" --cache "$work/cache")
SPLAT_SEED=41 SPLAT_EXPERIMENTS=landmarks,transmit "$launcher" "${paths[@]}" --semantics
[[ $(grep -Fxc 'SPLAT_SEED=41' "$DOCKER_LOG") == 1 ]]
[[ $(grep -Fxc 'SPLAT_EXPERIMENTS=landmarks,transmit' "$DOCKER_LOG") == 1 ]]
[[ $(grep -Fxc -- --semantics "$DOCKER_LOG") == 2 ]]
check_launcher_option --profile splatslam-rgbd
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --profile splatslam-rgbd --no-semantics
if grep -q '^SPLAT_EXPERIMENTS=' "$DOCKER_LOG"; then exit 1; fi
if grep -Eq '^--(no-)?semantics$' "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
for backend in foundationgeo foundationgeo-trt; do
    "$launcher" "${paths[@]}" --depth-backend "$backend" --profile splatslam-rgbd
    check_launcher_option --target "$backend"
    check_launcher_option --backend "$backend"
    grep -Fxq "DEPTH_BACKEND=$backend" "$DOCKER_LOG"
    grep -Fxq FIXED_CAMERA=1 "$DOCKER_LOG"
    [[ $(grep -Fxc -- --semantics "$DOCKER_LOG") == 2 ]]
    if grep -Eq 'groundtruth|/data/depth' "$DOCKER_LOG"; then exit 1; fi
    : > "$DOCKER_LOG"
done
"$launcher" "${paths[@]}" --depth-backend foundationgeo --depth-scale 1.261
check_launcher_option --depth-scale 1.261
grep -Fxq SPLATSLAM_DEPTH_SCALE=1.261 "$DOCKER_LOG"
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --rgb-topic /rgb --depth-scale 1.261
check_launcher_option --depth-scale 1.261
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --depth-cache "$work/camera"
if grep -Fxq -- --semantics "$DOCKER_LOG"; then exit 1; fi
if grep -Fxq -- --frames "$DOCKER_LOG"; then exit 1; fi
grep -Fxq -- DEPTH_BACKEND=foundationgeo-trt "$DOCKER_LOG"
if grep -Eq '^(--fixed-camera|FIXED_CAMERA=1)$' "$DOCKER_LOG"; then exit 1; fi
for pair in "--start 0" "--stride 1" "--tracking-steps 12" "--mapping-steps 4"; do
    grep -Fxq -- "${pair% *}" "$DOCKER_LOG"
    grep -Fxq -- "${pair#* }" "$DOCKER_LOG"
done
: > "$DOCKER_LOG"
# ROS input must not mount any dataset, even if --data is supplied.
ROS_DOMAIN_ID=57 "$launcher" "${paths[@]}" --rgb-topic /camera/color --frames 12 --motion-prior smooth
check_launcher_option --motion-prior smooth
[[ $(grep -Fxc -- --semantics "$DOCKER_LOG") == 2 ]]
for arg in SPLATSLAM_SEQUENCE=live SPLATSLAM_RGB_TOPIC=/camera/color splatslam-rgbd ros_output.py; do
    grep -Fxq -- "$arg" "$DOCKER_LOG"
done
[[ $(grep -Fxc run "$DOCKER_LOG") == 3 && $(grep -Fxc ROS_DOMAIN_ID=57 "$DOCKER_LOG") == 2 ]]
sync_mount=$(grep -E ':/run/splatslam$' "$DOCKER_LOG")
grep -Fxq -- "$sync_mount:ro" "$DOCKER_LOG"
[[ ! -e ${sync_mount%:/run/splatslam} ]]
if grep -Eqi ':/data|monogs|--privileged|groundtruth' "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
for topic in --depth-topic --camera-info-topic; do
    "$launcher" "${paths[@]}" --rgb-topic /rgb "$topic" /sensor
    if [[ $topic == --depth-topic ]]; then
        if grep -Fxq -- --semantics "$DOCKER_LOG"; then exit 1; fi
    else
        [[ $(grep -Fxc -- --semantics "$DOCKER_LOG") == 2 ]]
    fi
    grep -Fxq foundationgeo-trt "$DOCKER_LOG"
    grep -Eq '^SPLATSLAM_(DEPTH|INFO)_TOPIC=/sensor$' "$DOCKER_LOG"
    : > "$DOCKER_LOG"
done
"$launcher" "${paths[@]}" --rgb-topic /rgb --camera-info-topic /info --depth-topic /depth --depth-scale 0.001
for arg in sensor SPLATSLAM_INFO_TOPIC=/info SPLATSLAM_DEPTH_TOPIC=/depth SPLATSLAM_DEPTH_SCALE=0.001; do
    grep -Fxq -- "$arg" "$DOCKER_LOG"
done
[[ $(grep -Fxc -- --gpus "$DOCKER_LOG") == 1 ]]
if grep -Eq ':/data|groundtruth|foundationgeo|--depth-scale|--semantics' "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --ros --sequence-dir "$scene"
grep -Fxq SPLATSLAM_SEQUENCE=custom "$DOCKER_LOG"
grep -Fxq "$scene/rgb:/data/rgb:ro" "$DOCKER_LOG"
grep -Fxq -- ros_output.py "$DOCKER_LOG"
if grep -q groundtruth "$DOCKER_LOG"; then exit 1; fi
for spec in 'fr1-desk freiburg1_desk' 'fr1-desk2 freiburg1_desk2' 'fr1-room freiburg1_room' 'fr2-desk freiburg2_desk' 'fr2-xyz freiburg2_xyz' 'fr3-office freiburg3_long_office_household' \
    'fr1-plant freiburg1_plant' 'fr1-360 freiburg1_360' 'fr1-teddy freiburg1_teddy' \
    'fr2-coke freiburg2_coke' 'fr2-flowerbouquet freiburg2_flowerbouquet' \
    'fr2-pioneer-360 freiburg2_pioneer_360' 'fr2-pioneer-slam3 freiburg2_pioneer_slam3' \
    'fr3-walking-xyz freiburg3_walking_xyz' 'fr3-large-cabinet freiburg3_large_cabinet' 'fr3-teddy freiburg3_teddy'; do
    : > "$DOCKER_LOG"
    seq="$work/my data/rgbd_dataset_${spec#* }"
    mkdir -p "$seq/rgb" "$seq/depth"
    echo index > "$seq/rgb.txt"
    echo index > "$seq/groundtruth.txt"
    "$launcher" "${paths[@]}" --sequence "${spec% *}" --profile splatslam-rgbd
    grep -Fxq "SPLATSLAM_SEQUENCE=${spec% *}" "$DOCKER_LOG"
    grep -Fxq "$seq/rgb:/data/rgb:ro" "$DOCKER_LOG"
    if grep -Eqi ':/data(:|$)|depth.txt|/depth:|groundtruth|monogs|^--frames$' "$DOCKER_LOG"; then exit 1; fi
done
for prior in none raster orb-pnp orb-xfeat; do
    : > "$DOCKER_LOG"
    "$launcher" "${paths[@]}" --profile splatslam-rgbd --motion-prior "$prior"
    expected=100
    if [[ $prior == orb-* ]]; then expected=60; fi
    check_launcher_option --tracking-steps "$expected"
    check_launcher_option --stride 1
    : > "$DOCKER_LOG"
    "$launcher" "${paths[@]}" --profile splatslam-rgbd --motion-prior "$prior" --stride 8 --tracking-steps 35
    check_launcher_option --motion-prior "$prior"
    check_launcher_option --tracking-steps 35
    check_launcher_option --stride 8
done
"$launcher" "${paths[@]}" --profile splatslam-rgbd --revisit
grep -Fxq -- --revisit "$DOCKER_LOG"
if "$launcher" "${paths[@]}" --profile splatslam-rgbd --motion-prior orb-pnp --revisit 2>/dev/null; then exit 1; fi
: > "$DOCKER_LOG"
echo '0 0 0 0' > "$work/my wheels.txt"
"$launcher" "${paths[@]}" --profile splatslam-rgbd --wheels "$work/my wheels.txt" --wheel-offset 0.1,-0.04
check_launcher_option -v "$work/my wheels.txt:/wheels.txt:ro"
check_launcher_option --wheels /wheels.txt
check_launcher_option --wheel-fusion graph
grep -Fxq -- --wheel-offset=0.1,-0.04 "$DOCKER_LOG"
[[ $(grep -Fc wheels.txt:ro "$DOCKER_LOG") == 1 ]]
"$launcher" "${paths[@]}" --profile splatslam-rgbd --wheels "$work/my wheels.txt" --wheel-fusion filter
check_launcher_option --wheel-fusion filter
if grep -Fxq -- --wheel-depth "$DOCKER_LOG"; then exit 1; fi
"$launcher" "${paths[@]}" --profile splatslam-rgbd --wheels "$work/my wheels.txt" --wheel-depth
grep -Fxq -- --wheel-depth "$DOCKER_LOG"
if "$launcher" "${paths[@]}" --profile splatslam-rgbd --wheel-depth 2>/dev/null; then exit 1; fi
joint=(--profile splatslam-rgbd --wheels "$work/my wheels.txt" --wheel-fusion joint)
for flag in '' --wheel-depth; do
    : > "$DOCKER_LOG"
    "$launcher" "${paths[@]}" "${joint[@]}" ${flag:+"$flag"}
    check_launcher_option --wheel-fusion joint
    check_launcher_option --motion-prior orb-xfeat
    [[ $(grep -Fxc -- --wheel-depth "$DOCKER_LOG") == 1 ]]
    if grep -Eq -- 'accelerometer|--wheel-tilt' "$DOCKER_LOG"; then exit 1; fi
done
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" "${joint[@]}" --wheel-tilt auto
check_launcher_option --wheel-tilt auto
if grep -Fq -- accelerometer "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
if "$launcher" "${paths[@]}" "${joint[@]}" --wheel-tilt invalid 2>/dev/null; then exit 1; fi
if "$launcher" "${paths[@]}" "${joint[@]}" --wheel-fusion graph --wheel-tilt auto 2>/dev/null; then exit 1; fi
accel="$work/my accelerometer.txt"
printf '0 0 9.8 0\n' > "$accel"
"$launcher" "${paths[@]}" "${joint[@]}" --accelerometer "$accel" --wheel-tilt auto
check_launcher_option --wheel-tilt auto
check_launcher_option -v "$accel:/accelerometer.txt:ro"
check_launcher_option --accelerometer /accelerometer.txt
[[ $(grep -Fc accelerometer.txt:ro "$DOCKER_LOG") == 1 ]]
: > "$DOCKER_LOG"
if "$launcher" "${paths[@]}" "${joint[@]}" --accelerometer /missing 2>/dev/null; then exit 1; fi
if "$launcher" "${paths[@]}" "${joint[@]}" --wheel-fusion graph --accelerometer "$accel" 2>/dev/null; then exit 1; fi
if "$launcher" "${paths[@]}" --profile splatslam-rgbd --wheel-fusion joint 2>/dev/null; then exit 1; fi
for flag in --revisit --splat-graph; do
    "$launcher" "${paths[@]}" "${joint[@]}" "$flag"
    grep -Fxq -- "$flag" "$DOCKER_LOG"
    : > "$DOCKER_LOG"
done
if "$launcher" "${paths[@]}" "${joint[@]}" --wheel-fusion graph --splat-graph 2>/dev/null; then exit 1; fi
for args in '--motion-prior orb-pnp' '--profile splatslam-window --motion-prior orb-xfeat'; do
    read -ra options <<< "$args"
    if "$launcher" "${paths[@]}" "${joint[@]}" "${options[@]}" 2>/dev/null; then exit 1; fi
done
for experiment in multiview spatial jointdepth; do
    if SPLAT_EXPERIMENTS="landmarks,$experiment,transmit" "$launcher" "${paths[@]}" "${joint[@]}" 2>/dev/null; then exit 1; fi
done
[[ ! -s $DOCKER_LOG ]]
for args in '--motion-prior raster' '--wheel-fusion invalid' '--wheel-offset 0.1' '--rgb-topic /rgb' '--motion-prior orb-pnp --wheel-depth'; do
    read -ra options <<< "$args"
    if "$launcher" "${paths[@]}" --profile splatslam-rgbd --wheels "$work/my wheels.txt" "${options[@]}" 2>/dev/null; then exit 1; fi
done
: > "$DOCKER_LOG"
options=(--near-plane 0.2 --stable-projection --adaptive-seeds --densify --raster-overlap --scheduled-pruning --exposure --local-ba)
"$launcher" "${paths[@]}" --profile splatslam-rgbd
for arg in "${options[@]}" --fixed-camera FIXED_CAMERA=1 splatslam-rgbd; do grep -Fxq -- "$arg" "$DOCKER_LOG"; done
if grep -Eqi 'monogs|groundtruth|depth.txt|/depth:|^--frames$' "$DOCKER_LOG"; then exit 1; fi
for pair in "--profile splatslam-rgbd" "--motion-prior orb-xfeat" "--tracking-steps 60" "--mapping-steps 1" "--keyframe-steps 10"; do
    check_launcher_option "${pair% *}" "${pair#* }"
done
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --profile splatslam-window "${options[@]}"
for arg in "${options[@]}"; do grep -Fxq -- "$arg" "$DOCKER_LOG"; done
if grep -Fxq -- --frames "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --fixed-camera
grep -Fxq -- --fixed-camera "$DOCKER_LOG"
grep -Fxq -- FIXED_CAMERA=1 "$DOCKER_LOG"
if grep -Fxq -- --frames "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
for profile in splatslam splatslam-rgbd; do
    "$launcher" "${paths[@]}" --profile "$profile" --intrinsics 517.3,516.5,318.6,255.3
    check_launcher_option --intrinsics 517.3,516.5,318.6,255.3
    for arg in FIXED_CAMERA=1 SPLATSLAM_INTRINSICS=517.3,516.5,318.6,255.3; do grep -Fxq -- "$arg" "$DOCKER_LOG"; done
    if grep -Fxq -- --fixed-camera "$DOCKER_LOG"; then exit 1; fi
    : > "$DOCKER_LOG"
done
"$launcher" "${paths[@]}" --tracking-steps 22 --profile splatslam-keyframes --keyframe-steps 6
check_launcher_option --tracking-steps 22
check_launcher_option --keyframe-steps 6
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --profile splatslam-window
grep -Fxq -- --fixed-camera "$DOCKER_LOG"
grep -Fxq -- FIXED_CAMERA=1 "$DOCKER_LOG"
check_launcher_option --profile splatslam-window
check_launcher_option --keyframe-steps 10
check_launcher_option --seed-spacing 8
if grep -Fxq -- --motion-prior "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --motion-prior regularized --profile splatslam-window --rotation-keyframes --seed-spacing 6
grep -Fxq -- --rotation-keyframes "$DOCKER_LOG"
check_launcher_option --seed-spacing 6
check_launcher_option --motion-prior regularized
[[ $(grep -Fxc -- --motion-prior "$DOCKER_LOG") == 1 ]]
[[ $(grep -Fxc -- --stride "$DOCKER_LOG") == 2 ]]
if grep -Fxq -- --frames "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
"$launcher" "${paths[@]}" --steps 12 --frames 3 --gpu 1 --mode rgbd --depth-backend foundationgeo --depth-cache "$work/camera"
for arg in "$scene/rgb:/data/rgb:ro" "$scene/rgb.txt:/data/rgb.txt:ro" "$work/out:/output" device=1 sha256:test 12 --frames 3 foundationgeo; do
    grep -Fxq -- "$arg" "$DOCKER_LOG"
done
[[ $(grep -Fxc run "$DOCKER_LOG") == 2 ]]
if grep -Eq ':/data(:|$)|groundtruth|depth.txt|/depth:' "$DOCKER_LOG"; then exit 1; fi
if grep -qxE 'host|--privileged' "$DOCKER_LOG"; then exit 1; fi
: > "$DOCKER_LOG"
mkdir -p "$scene/depth"
calibrate=(--profile splatslam-rgbd --calibrate-depth --intrinsics "500,500,320,240")
if "$launcher" "${paths[@]}" "${calibrate[@]}" 2>/dev/null; then exit 1; fi
: > "$DOCKER_LOG"
echo index > "$scene/depth.txt"
"$launcher" "${paths[@]}" "${calibrate[@]}" --depth-backend foundationgeo --stride 16
check_launcher_option --intrinsics 500,500,320,240
for arg in --calibrate-depth "$scene/depth:/data/depth:ro" "$scene/depth.txt:/data/depth.txt:ro"; do
    grep -Fxq -- "$arg" "$DOCKER_LOG"
done
check_launcher_option --frames 10
check_launcher_option --stride 16
[[ $(grep -Fxc run "$DOCKER_LOG") == 1 && $(grep -Fxc build "$DOCKER_LOG") == 1 ]]
if grep -Eq 'experiment.py|groundtruth|--semantics' "$DOCKER_LOG"; then exit 1; fi
rm -- "$scene/depth.txt"
: > "$DOCKER_LOG"
run="$work/out/saved"
mkdir -p "$run"
echo '{}' > "$run/metrics.json"
for f in map.pt trajectory.jsonl; do echo test > "$run/$f"; done
evaluate="$root/scripts/evaluate-splatslam.sh"
if "$evaluate" geometry "$run" --data "$work/my data" --cache "$work/cache" 2>/dev/null; then exit 1; fi
for f in depth groundtruth; do echo index > "$scene/$f.txt"; done
for mode in geometry images; do
    : > "$DOCKER_LOG"
    "$evaluate" "$mode" "$run" --data "$work/my data" --cache "$work/cache"
    grep -Fxq -- "$run:/results/saved:ro" "$DOCKER_LOG"
    if [[ $mode == geometry ]]; then
        for path in depth depth.txt groundtruth.txt; do
            grep -Fxq -- "$scene/$path:/data/$path:ro" "$DOCKER_LOG"
        done
    elif grep -Eq '/data/(depth|groundtruth)' "$DOCKER_LOG"; then exit 1; fi
done
# Kaggle shares the dataset catalogue and isolates RGB from reference files.
scratch="$work/notebook"
folder=rgbd_dataset_freiburg2_pioneer_slam
drive="$scratch/data/$folder"
mkdir -p "$drive"/{rgb,depth} "$scratch"/{mapper,camera}/bin
printf '# RGB\n1 a\n2 b\n' > "$drive/rgb.txt"
for f in depth groundtruth; do echo index > "$drive/$f.txt"; done
printf '1 0 0 0\n2 1 0 0\n' > "$drive-wheels.txt"
cat > "$scratch/mapper/bin/python" <<'SH'
#!/usr/bin/env bash
set -eu
case "$*" in
    *predict.py*)
        [[ -s $SPLATSLAM_RGB_DIR/rgb.txt && ! -e $SPLATSLAM_RGB_DIR/groundtruth.txt && ! -e $SPLATSLAM_RGB_DIR/depth ]] ;;
    *experiment.py*)
        [[ $SPLATSLAM_TOTAL_FRAMES == 2 && $SPLATSLAM_SEQUENCE == fr2-pioneer-slam ]]
        mkdir "$SPLATSLAM_OUTPUT_DIR/mock-online-run"
        echo '{}' > "$SPLATSLAM_OUTPUT_DIR/mock-online-run/metrics.json"
        printf '%s\n' "$@" > "$DOCKER_LOG" ;;
    *splatslam-progress.py*) cat ;;
esac
SH
chmod +x "$scratch/mapper/bin/python"
ln -s "$scratch/mapper/bin/python" "$scratch/camera/bin/python"
for mode in wheels rgb; do
    mkdir "$scratch/$mode"
    bash "$root/notebooks/replay.sh" "$scratch" "$scratch/$mode" fr2-pioneer-slam "$mode"
    if [[ $mode == wheels ]]; then
        check_launcher_option --wheels "$drive-wheels.txt"
        check_launcher_option --wheel-fusion graph
        check_launcher_option --wheel-offset "0.1,-0.04"
    elif grep -q -- '--wheel' "$DOCKER_LOG"; then exit 1; fi
done
if bash "$root/notebooks/replay.sh" "$scratch" "$scratch/rgb" fr1-desk wheels 2>/dev/null; then exit 1; fi
echo "Launcher checks passed"
