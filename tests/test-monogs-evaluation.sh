#!/usr/bin/env bash
# Validate dataset and mount selection for saved MonoGS maps without CUDA or Docker.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PATH="$work:$PATH" DOCKER_LOG="$work/args"
cat > "$work/docker" <<'STUB'
#!/usr/bin/env bash
if [[ $1 == run ]]; then printf '%s\n' "$@" > "$DOCKER_LOG"; fi
STUB
chmod +x "$work/docker"
run="$work/native-replay"
mkdir -p "$work/cache" "$run/point_cloud/final"
echo ply > "$run/point_cloud/final/point_cloud.ply"
echo '[1,2,3]' > "$run/timestamps.json"
for pair in 'fr1-desk freiburg1_desk' 'fr2-xyz freiburg2_xyz' 'legacy freiburg3_long_office_household' 'ta-house-p003 tartanair_house_p003' 'ta-house-p006 tartanair_house_p006'; do
    sequence=${pair% *}
    dataset="$work/data/rgbd_dataset_${pair#* }"
    if [[ $sequence == ta-* ]]; then dataset="$work/data/${pair#* }"; fi
    mkdir -p "$dataset/rgb" "$dataset/depth"
    for file in rgb depth groundtruth; do echo data > "$dataset/$file.txt"; done
    if [[ $sequence == legacy ]]; then
        echo '{}' > "$run/estimates.json"
    else
        printf '{"sequence":"%s"}\n' "$sequence" > "$run/estimates.json"
    fi
    for action in images geometry; do
        "$root/scripts/evaluate-splatslam.sh" "$action" "$run" --data "$work/data" --cache "$work/cache"
        grep -Fxq -- "$dataset/rgb.txt:/data/rgb.txt:ro" "$DOCKER_LOG"
        if [[ $action == geometry ]]; then
            for file in depth depth.txt groundtruth.txt; do
                grep -Fxq -- "$dataset/$file:/data/$file:ro" "$DOCKER_LOG"
            done
        else
            grep -Fxq -- "$dataset/rgb:/data/rgb:ro" "$DOCKER_LOG"
            if grep -Eq '/data/(depth|groundtruth)' "$DOCKER_LOG"; then exit 1; fi
        fi
    done
done
echo 'MonoGS sequence selection and offline mounts passed'
