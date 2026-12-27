# syntax=docker/dockerfile:1
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.1.1-runtime-ubuntu22.04
ARG CUDA_DEVEL_IMAGE=nvidia/cuda:12.1.1-devel-ubuntu22.04

FROM ${CUDA_RUNTIME_IMAGE} AS ros-base
ARG DEBIAN_FRONTEND=noninteractive
ARG ROS_APT_SOURCE_VERSION=1.1.0
ENV TZ=America/Los_Angeles \
    VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl locales tzdata python3 python3-venv \
      libgl1 libegl1 libgl1-mesa-dri libglib2.0-0 libgomp1 libglfw3 \
      libx11-6 libxext6 libxrender1 libsm6 libxi6 libxrandr2 libxcursor1 \
    && locale-gen en_US.UTF-8 \
    && curl -fsSL "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.jammy_all.deb" -o /tmp/ros2-apt-source.deb \
    && dpkg -i /tmp/ros2-apt-source.deb && rm /tmp/ros2-apt-source.deb \
    && apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-ros-base \
    && python3 -m venv --system-site-packages /opt/venv
ENV LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8

# Share ROS with the dashboard without installing the inference stack there.
FROM ros-base AS base
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install pip==24.0 setuptools==69.5.1 wheel==0.43.0 \
    && pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
COPY config/requirements-unidepth.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements-unidepth.txt

# RGB-only input for SplatSLAM. Skip the MonoGS CUDA extension builder.
FROM base AS unidepth-base
COPY UniDepth /opt/UniDepth
ENV PYTHONPATH=/opt/UniDepth HOME=/tmp XDG_CACHE_HOME=/cache HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch OMP_NUM_THREADS=4 NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /opt/inference
ENTRYPOINT ["python", "-u", "predict.py"]

FROM unidepth-base AS unidepth
COPY docker/splatslam/ros_entry.sh docker/splatslam/ros_*.py docker/splatslam/predict.py docker/splatslam/stream.py \
     docker/splatslam/trt_encoder.py docker/splatslam/benchmark.py docker/splatslam/cuda_graph.py ./
USER 1000:1000

# Optional mixed-precision ViT engine. Keep TensorRT out of the PyTorch image.
FROM unidepth-base AS unidepth-trt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --only-binary=:all: onnx==1.17.0 \
    && pip install --extra-index-url https://pypi.nvidia.com --only-binary=:all: --no-deps \
        tensorrt-cu12-bindings==10.13.3.9 tensorrt-cu12-libs==10.13.3.9 \
    && python -c "import torch, tensorrt_libs, tensorrt_bindings as trt; print(trt.__version__)"
COPY --from=unidepth /opt/inference/ ./
USER 1000:1000

# SplatSLAM decodes ROS images directly. Only MonoGS needs cv_bridge and Open3D.
FROM base AS monogs-base
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-cv-bridge ros-humble-message-filters ros-humble-visualization-msgs
COPY config/requirements-docker.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements-docker.txt

FROM ${CUDA_DEVEL_IMAGE} AS builder
ARG DEBIAN_FRONTEND=noninteractive
ARG TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6;8.9;9.0+PTX"
ARG MAX_JOBS=2
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} MAX_JOBS=${MAX_JOBS}
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-dev python3-venv build-essential
COPY --from=monogs-base /opt/venv /opt/venv
WORKDIR /build
COPY MonoGS/submodules/diff-gaussian-rasterization rasterization
COPY MonoGS/submodules/simple-knn simple-knn
COPY UniDepth UniDepth
# Install selected inference dependencies from the base, rather than the full
# upstream training environment (including its incompatible NumPy 2.x pin).
RUN --mount=type=cache,target=/root/.cache/pip \
    pip wheel --no-deps --no-build-isolation -w /wheels ./rasterization ./simple-knn ./UniDepth

FROM monogs-base AS runtime
ARG USERNAME=appuser
ARG USER_UID=1000
ARG USER_GID=1000
LABEL org.rgbd-slam.uid=${USER_UID} org.rgbd-slam.gid=${USER_GID}
RUN test "${USER_UID}" -gt 0 && test "${USER_GID}" -gt 0 \
    && (getent group "${USER_GID}" || groupadd --gid "${USER_GID}" "${USERNAME}") \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" --create-home --shell /bin/bash "${USERNAME}" \
    && mkdir -p /data /output /home/${USERNAME}/.cache \
    && chown "${USER_UID}:${USER_GID}" /data /output /home/${USERNAME}/.cache
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    pip install --no-deps /wheels/*.whl
COPY MonoGS /opt/RGBD-3DGS-SLAM/MonoGS
# Torch Hub needs hubconf.py and the JSON configs, which are outside the wheel.
COPY UniDepth /opt/RGBD-3DGS-SLAM/UniDepth
COPY config /opt/RGBD-3DGS-SLAM/config
COPY docker/entrypoint.sh /usr/local/bin/slam-entrypoint
ENV HOME=/home/${USERNAME} XDG_CACHE_HOME=/home/${USERNAME}/.cache \
    HF_HOME=/home/${USERNAME}/.cache/huggingface \
    TORCH_HOME=/home/${USERNAME}/.cache/torch \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /opt/RGBD-3DGS-SLAM/MonoGS
USER ${USER_UID}:${USER_GID}
ENTRYPOINT ["/usr/local/bin/slam-entrypoint"]
CMD ["--headless", "--config", "/opt/RGBD-3DGS-SLAM/config/ros.yaml", "--output", "/output"]

FROM ubuntu:22.04 AS downloads
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends ca-certificates curl unzip
COPY PlotJuggler/versions.env /tmp/plotjuggler-versions.env
COPY config/plotjuggler/releases.env /tmp/releases.env
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
# Use the matching official binary distribution, with its isolated Qt runtime,
# rather than rebuilding the entire Qt/Conan stack in the CUDA builder.
RUN source /tmp/releases.env && source /tmp/plotjuggler-versions.env \
    && test "$PLOTJUGGLER_VERSION" = "$PJ_APP_VERSION" \
    && mkdir -p /downloads /plugins \
    && curl -fL --retry 3 "https://github.com/PlotJuggler/PlotJuggler/releases/download/${PLOTJUGGLER_VERSION}/plotjuggler4_${PLOTJUGGLER_VERSION}-1_amd64.deb" -o /downloads/plotjuggler.deb \
    && echo "$PLOTJUGGLER_SHA256  /downloads/plotjuggler.deb" | sha256sum -c - \
    && curl -fL --retry 3 "https://github.com/PlotJuggler/pj-official-plugins/releases/download/parser_ros/v${ROS_PARSER_VERSION}/ros-parser-${ROS_PARSER_VERSION}-linux-x86_64.zip" -o /downloads/parser.zip \
    && echo "$ROS_PARSER_SHA256  /downloads/parser.zip" | sha256sum -c - \
    && curl -fL --retry 3 "https://github.com/PlotJuggler/pj-official-plugins/releases/download/data_stream_ros2/v${ROS_STREAM_VERSION}/ros2-topic-subscriber-${ROS_STREAM_VERSION}-linux-x86_64.zip" -o /downloads/streamer.zip \
    && echo "$ROS_STREAM_SHA256  /downloads/streamer.zip" | sha256sum -c - \
    && unzip -q /downloads/parser.zip -d /plugins \
    && unzip -q /downloads/streamer.zip -d /plugins \
    && test -f /plugins/ros2-topic-subscriber/dist/humble/libros2_stream_plugin-humble.pjros2

# Standalone SplatSLAM viewer only needs ROS and the visualization plugins.
FROM ros-base AS splatslam-viewer
ARG DEBIAN_FRONTEND=noninteractive
RUN --mount=type=bind,from=downloads,source=/downloads,target=/downloads \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    --mount=type=bind,source=docker/install-viewer.sh,target=/tmp/install-viewer.sh \
    bash /tmp/install-viewer.sh
# The application seeds bundled extensions into the user's writable persistent
# store before discovery. PJ3/Qt5 ROS plugins are not compatible with PJ4.
COPY --from=downloads /plugins /opt/plotjuggler4/lib/plotjuggler/plugins
COPY config/plotjuggler/splatslam.pj4.xml /opt/splatslam/layout.xml
COPY docker/splatslam/viewer.sh /opt/splatslam/viewer.sh
ENTRYPOINT ["bash", "/opt/splatslam/viewer.sh"]
USER 1000:1000

FROM runtime AS plotjuggler
ARG DEBIAN_FRONTEND=noninteractive
ARG USER_UID=1000
ARG USER_GID=1000
USER root
RUN --mount=type=bind,from=downloads,source=/downloads,target=/downloads \
    --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    --mount=type=bind,source=docker/install-viewer.sh,target=/tmp/install-viewer.sh \
    bash /tmp/install-viewer.sh
# The application seeds bundled extensions into the user's writable persistent
# store before discovery. PJ3/Qt5 ROS plugins are not compatible with PJ4.
COPY --from=downloads /plugins /opt/plotjuggler4/lib/plotjuggler/plugins
USER ${USER_UID}:${USER_GID}
