#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build=$(mktemp -d)
trap 'rm -f "$build/composite.spv" "$build/probe"; rmdir "$build"' EXIT
glslangValidator -V composite.comp -o "$build/composite.spv"
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Wno-missing-field-initializers \
    probe.cpp -l:libvulkan.so.1 -o "$build/probe"
"$build/probe" "$build/composite.spv"
