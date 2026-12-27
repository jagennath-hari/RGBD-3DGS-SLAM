#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# A test checkout can use an isolated builder without changing Docker's default.
if [[ -z ${BUILDX_BUILDER:-} ]] && builder=$(git -C "$root" config --local --get splatslam.builder); then
    export BUILDX_BUILDER="$builder"
fi
export SPLATSLAM_DEMO=1
exec "$root/scripts/validate-splatslam.sh" "$@"
