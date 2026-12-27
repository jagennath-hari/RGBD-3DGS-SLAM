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
COPY docker/splatslam/ros_entry.sh docker/splatslam/ros_*.py docker/splatslam/predict.py docker/splatslam/stream.py ./
USER 1000:1000

FROM ros-base AS base
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install pip==24.0 setuptools==69.5.1 wheel==0.43.0 \
    && pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
COPY config/requirements-unidepth.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements-unidepth.txt

# UniDepthV2 input for SplatSLAM.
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
