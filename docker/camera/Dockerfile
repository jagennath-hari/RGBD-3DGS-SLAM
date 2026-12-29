# syntax=docker/dockerfile:1
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.1.1-runtime-ubuntu22.04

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

# Calibrated RGB-D needs only the ROS bridge, without Torch or TensorRT.
FROM ros-base AS sensor
RUN --mount=type=cache,target=/root/.cache/pip pip install numpy==1.26.4 scipy==1.13.1
ENV HOME=/tmp
WORKDIR /opt/inference
COPY docker/camera/ros_entry.sh src/camera/ros_*.py src/camera/predict.py src/shared/*.py ./
USER 1000:1000

FROM ros-base AS base
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install pip==24.0 setuptools==69.5.1 wheel==0.43.0 \
    && pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
COPY docker/camera/requirements-unidepth.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements-unidepth.txt

# UniDepthV2 input for SplatSLAM.
FROM base AS unidepth-base
COPY UniDepth /opt/UniDepth
ENV PYTHONPATH=/opt/UniDepth HOME=/tmp XDG_CACHE_HOME=/cache HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch OMP_NUM_THREADS=4 NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /opt/inference
ENTRYPOINT ["python", "-u", "predict.py"]

FROM unidepth-base AS unidepth
COPY docker/camera/ros_entry.sh src/camera/*.py src/shared/*.py ./
USER 1000:1000

# The experimental camera uses the same PyTorch environment without UniDepth or TRT.
FROM base AS foundationgeo
WORKDIR /opt/inference
ENV PYTHONPATH=/opt/geo:/opt/geometry HOME=/tmp XDG_CACHE_HOME=/cache HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch OMP_NUM_THREADS=4 NVIDIA_DRIVER_CAPABILITIES=compute,utility
RUN mkdir /opt/geo /opt/geometry \
    && curl -fsSL --retry 3 https://codeload.github.com/mx-liu6/FoundationGeo/tar.gz/66cf25886b34808405049a8b4579ed9c583a22e9 -o /tmp/geo.tgz \
    && echo 'a17366a75ac918ae6f95898844f1b73db204c406cfd64c7aadd369037f21933d  /tmp/geo.tgz' | sha256sum -c - \
    && tar -xzf /tmp/geo.tgz -C /opt/geo --strip-components=1 --wildcards '*/foundationgeo' '*/LICENSE' \
    && curl -fsSL --retry 3 https://codeload.github.com/EasternJournalist/utils3d/tar.gz/c5daf6f6c244d251f252102d09e9b7bcef791a38 -o /tmp/geometry.tgz \
    && echo '3ab4bad5f0e97d0534d2251f9958d0a76f698426c38026389c64bd01501e5bf8  /tmp/geometry.tgz' | sha256sum -c - \
    && tar -xzf /tmp/geometry.tgz -C /opt/geometry --strip-components=1 --wildcards '*/utils3d' '*/LICENSE' \
    && curl -fsSL --retry 3 https://raw.githubusercontent.com/facebookresearch/dinov3/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md -o /opt/geo/DINOV3-LICENSE.md \
    && echo '25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e  /opt/geo/DINOV3-LICENSE.md' | sha256sum -c - \
    && rm /tmp/geo.tgz /tmp/geometry.tgz \
    && python -c "from foundationgeo.model.v1 import FoundationGeo"
COPY docker/camera/ros_entry.sh src/camera/*.py src/shared/*.py ./
ENTRYPOINT ["python", "-u", "predict.py"]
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
