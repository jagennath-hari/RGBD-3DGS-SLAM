#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export SPLATSLAM_DEMO=1
exec "$root/scripts/validate-splatslam.sh" "$@"
