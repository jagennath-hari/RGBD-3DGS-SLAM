#!/usr/bin/env bash
# Test actual launch arguments in a disposable checkout with mock Docker and GPU commands.
set -euo pipefail
root=$(cd "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
mkdir -p scripts config MonoGS bin
cp "$root"/scripts/{benchmark-monogs,docker-common}.sh scripts/
cp "$root/config/docker.env" config/
cat > scripts/start.sh <<'EOF'
#!/usr/bin/env bash
[[ $* == *--build-only ]]
EOF
cat > bin/docker <<'EOF'
#!/usr/bin/env bash
if [[ $1 == run ]]; then printf '%s\n' "$@" > "$LOG"; else echo fake; fi
EOF
for tool in nvidia-smi git; do
    printf '#!/usr/bin/env bash\necho fake\n' > "bin/$tool"
done
chmod +x scripts/start.sh bin/*
export PATH="$PWD/bin:$PATH" LOG="$PWD/log"
if ./scripts/benchmark-monogs.sh --sequence invalid 2>/dev/null; then exit 1; fi
for entry in 'fr3-office freiburg3_long_office_household' 'fr1-desk freiburg1_desk' 'fr2-xyz freiburg2_xyz' 'ta-house-p003 tartanair_house_p003' 'ta-house-p006 tartanair_house_p006'; do
    sequence=${entry% *}
    folder=rgbd_dataset_${entry#* }
    if [[ $sequence == ta-* ]]; then folder=${entry#* }; fi
    mkdir -p "data/$folder/rgb"
    echo mock > "data/$folder/rgb.txt"
    args=(--sequence "$sequence")
    if [[ $sequence == fr3-office ]]; then args=(); fi
    ./scripts/benchmark-monogs.sh 1 native "${args[@]}" > /dev/null
    for arg in "device=1" "BENCHMARK_SEQUENCE=$sequence" "TUM_SCENE=$folder" "FIXED_POSES=0" \
        "$PWD/data/$folder/rgb:/data/$folder/rgb:ro" "$PWD/data/$folder/rgb.txt:/data/$folder/rgb.txt:ro"; do
        grep -Fxq -- "$arg" "$LOG"
    done
    [[ $(grep -Fc "$PWD/data/" "$LOG") == 2 ]]
    if grep -Eq 'groundtruth|/depth:|depth.txt|--frames|--stride' "$LOG"; then exit 1; fi
done
echo 'MonoGS RGB-only launch checks passed'
