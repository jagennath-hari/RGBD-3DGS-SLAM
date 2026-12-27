#!/usr/bin/env bash
# Build the dashboard independently of the mapper, using the same ROS domain.
cleanup_viewer() {
    if [[ -n ${viewer_pid:-} ]]; then
        kill -TERM "$viewer_pid" 2>/dev/null || true
        wait "$viewer_pid" || true
    fi
    rm -f -- "$auth_dir/Xauthority"
    rmdir -- "$auth_dir"
}

prepare_viewer() {
    local build_only=$1 cache=$2 viewer_image
    [[ -f "$ROOT_DIR/PlotJuggler/versions.env" ]] || fail 'Run git submodule update --init -- PlotJuggler'
    if ! $build_only; then
        [[ -n ${DISPLAY:-} && -d /tmp/.X11-unix ]] || fail 'A local X11 or XWayland display is required'
        command -v xauth >/dev/null || fail 'Install xauth on the host to open the viewer'
    fi
    viewer_image=$(build_image "$IMAGE_PREFIX/splatslam-viewer:$IMAGE_TAG" \
        -f "$ROOT_DIR/docker/Dockerfile" --target splatslam-viewer \
        --build-arg "CUDA_RUNTIME_IMAGE=$SPLATSLAM_BASE_IMAGE" "$ROOT_DIR")
    if $build_only; then return; fi
    mkdir -p -- "$cache"
    auth_dir=$(mktemp -d)
    trap cleanup_viewer EXIT
    touch "$auth_dir/Xauthority"
    # Match the same local display cookie in the container's hostname namespace.
    xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$auth_dir/Xauthority" nmerge -
    [[ -s "$auth_dir/Xauthority" ]] || fail 'No X11 authentication cookie found for DISPLAY'
    viewer_cmd=(docker run --rm --init --gpus all --network host --ipc host \
        --user "$host_uid:$host_gid" --cap-drop=ALL --security-opt=no-new-privileges \
        -e "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" -e "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}" \
        -e "DISPLAY=$DISPLAY" -e QT_QPA_PLATFORM=xcb -e HOME=/viewer \
        -e "NVIDIA_DRIVER_CAPABILITIES=graphics,display,utility" \
        -e XDG_RUNTIME_DIR=/tmp/viewer-runtime \
        --tmpfs "/tmp/viewer-runtime:uid=$host_uid,gid=$host_gid,mode=0700" \
        -v "$(realpath -- "$cache"):/viewer" -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
        -e XAUTHORITY=/tmp/viewer.Xauthority -v "$auth_dir/Xauthority:/tmp/viewer.Xauthority:ro" \
        "$viewer_image")
}

launch_viewer() {
    "${viewer_cmd[@]}" &
    viewer_pid=$!
}

wait_for_viewer() {
    local status=0
    wait "$viewer_pid" || status=$?
    viewer_pid=
    return "$status"
}
