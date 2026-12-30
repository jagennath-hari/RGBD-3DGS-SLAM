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

# Both geometry models require a different revision of utils3d.
FROM base AS geometry-base
WORKDIR /opt/inference
ENV PYTHONPATH=/opt/geo:/opt/geometry HOME=/tmp XDG_CACHE_HOME=/cache HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch OMP_NUM_THREADS=4 NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENTRYPOINT ["python", "-u", "predict.py"]

FROM geometry-base AS depthmaster
# Use upstream's PyTorch SDPA path for all dtypes. Avoid a separate flash-attn
# extension and skip the nested BF16 autocast on pre-Ampere cards.
RUN mkdir /opt/geo /opt/geometry \
    && curl -fsSL --retry 3 https://codeload.github.com/PolyU-VCLab/DepthMaster/tar.gz/b6a80836343438f63c1b55883a8e7da94e29e6bc -o /tmp/geo.tgz \
    && echo '0b0060d2d47544445d90f30f6ea6fd9d249373d55033ae0f0d981f358e2fd6e1  /tmp/geo.tgz' | sha256sum -c - \
    && tar -xzf /tmp/geo.tgz -C /opt/geo --strip-components=1 --wildcards '*/depthmaster' '*/LICENSE' \
    && curl -fsSL --retry 3 https://codeload.github.com/EasternJournalist/utils3d/tar.gz/3fab839f0be9931dac7c8488eb0e1600c236e183 -o /tmp/geometry.tgz \
    && echo 'f1f167b1f68809bea391a66dd0d2ad0e14f7382cbddf087b655181c31a285abb  /tmp/geometry.tgz' | sha256sum -c - \
    && tar -xzf /tmp/geometry.tgz -C /opt/geometry --strip-components=1 --wildcards '*/utils3d' '*/LICENSE' \
    && rm /tmp/geo.tgz /tmp/geometry.tgz \
    && cd /opt/geo/depthmaster/model/mirror_vgt \
    && curl -fsSL --retry 3 https://raw.githubusercontent.com/Tencent-Hunyuan/HunyuanWorld-Mirror/6e2833c76825d69afff6d728a277eb94be1da714/License.txt -o License.txt \
    && echo '5570ef846e6e560d8a57ed5aad5a6310e04b2f3f435bc9890d2b4f1eafb5ba72  License.txt' | sha256sum -c - \
    && sed -n 's/^.*following notice: “\(Tencent HunyuanWorld-Mirror.*\)”;.*$/\1/p' License.txt > Notice.txt && test -s Notice.txt \
    && sed -i '1i# Modified by RGBD-3DGS-SLAM to use native PyTorch SDPA and guard BF16 autocast.' layers/attention.py visual_transformer_lite.py \
    && sed -i -e '/^from flash_attn/d' -e '/^        if q.dtype == torch.bfloat16/,/^        else:$/d' \
        -e 's/^            x = F.scaled_dot_product_attention/        x = F.scaled_dot_product_attention/' layers/attention.py \
    && sed -i 's/enabled=(not enable_bf16)/enabled=(not enable_bf16 and torch.cuda.is_bf16_supported())/g' visual_transformer_lite.py \
    && python -c "from depthmaster.model import DepthMasterModel"
COPY docker/camera/ros_entry.sh src/camera/*.py src/shared/*.py ./
USER 1000:1000

FROM geometry-base AS foundationgeo-base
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

FROM foundationgeo-base AS foundationgeo
COPY docker/camera/ros_entry.sh src/camera/*.py src/shared/*.py ./
USER 1000:1000

# Optional mixed-precision ViT engine. Keep TensorRT out of the PyTorch image.
FROM geometry-base AS tensorrt-base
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

FROM tensorrt-base AS unidepth-trt
ENV PYTHONPATH=/opt/UniDepth
COPY --from=unidepth /opt/UniDepth /opt/UniDepth
COPY --from=unidepth /opt/inference/ ./
USER 1000:1000
