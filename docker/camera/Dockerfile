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
COPY docker/camera/requirements.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements.txt
WORKDIR /opt/inference
ENV PYTHONPATH=/opt/geo:/opt/geometry HOME=/tmp XDG_CACHE_HOME=/cache HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch OMP_NUM_THREADS=4 NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENTRYPOINT ["python", "-u", "predict.py"]

FROM base AS foundationgeo-base
RUN mkdir /opt/geo /opt/geometry \
    && curl -fsSL --retry 3 https://codeload.github.com/EasternJournalist/utils3d/tar.gz/c5daf6f6c244d251f252102d09e9b7bcef791a38 -o /tmp/geometry.tgz \
    && echo '3ab4bad5f0e97d0534d2251f9958d0a76f698426c38026389c64bd01501e5bf8  /tmp/geometry.tgz' | sha256sum -c - \
    && tar -xzf /tmp/geometry.tgz -C /opt/geometry --strip-components=1 --wildcards '*/utils3d' '*/LICENSE' \
    && curl -fsSL --retry 3 https://raw.githubusercontent.com/facebookresearch/dinov3/6876159a11b4df116f30f667f8c9888617df0751/LICENSE.md -o /opt/geo/DINOV3-LICENSE.md \
    && echo '25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e  /opt/geo/DINOV3-LICENSE.md' | sha256sum -c - \
    && rm /tmp/geometry.tgz
COPY FoundationGeo/LICENSE /opt/geo/
COPY FoundationGeo/foundationgeo/ /opt/geo/foundationgeo/
RUN python -c "from foundationgeo.model.v1 import FoundationGeo"

FROM foundationgeo-base AS foundationgeo
COPY docker/camera/ros_entry.sh src/camera/*.py src/shared/*.py ./
USER 1000:1000

# Mixed-precision encoder and decoder. Keep TensorRT out of the PyTorch image.
FROM base AS tensorrt-base
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --only-binary=:all: onnx==1.17.0 \
    && pip install --extra-index-url https://pypi.nvidia.com --only-binary=:all: --no-deps \
        tensorrt-cu12-bindings==10.13.3.9 tensorrt-cu12-libs==10.13.3.9 \
    && python -c "import torch, tensorrt_libs, tensorrt_bindings as trt; print(trt.__version__)"

FROM tensorrt-base AS foundationgeo-trt
COPY --from=foundationgeo-base /opt/geo /opt/geo
COPY --from=foundationgeo-base /opt/geometry /opt/geometry
COPY docker/camera/ros_entry.sh src/camera/*.py src/shared/*.py ./
USER 1000:1000
