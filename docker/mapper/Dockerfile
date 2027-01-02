# syntax=docker/dockerfile:1
# Build the pinned Python environment and CUDA extension without a GPU.
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04@sha256:94fd755736cb58979173d491504f0b573247b1745250249415b07fefc738e41f AS builder
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3-venv python3-dev build-essential ca-certificates libgl1 libglib2.0-0 \
    libegl1 libgomp1 libxrender1 libsm6 libxext6 libx11-6 libusb-1.0-0 \
    && python3 -m venv /opt/venv
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install pip==24.0 setuptools==69.5.1 wheel==0.43.0 uv==0.6.17 \
    && pip install --no-deps torch==2.1.2+cu118 torchvision==0.16.2+cu118 \
        --index-url https://download.pytorch.org/whl/cu118

COPY docker/mapper/requirements.lock /tmp/requirements.lock
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --link-mode=copy --no-deps -r /tmp/requirements.lock && pip check
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"
ARG MAX_JOBS=2
COPY docker/mapper/build_gsplat.py /tmp/
RUN python /tmp/build_gsplat.py && nvcc --version > /opt/venv/nvcc-version \
    && pip uninstall -y uv

# Compile separate frozen-map and full RGB-D backward paths.
COPY SplatSLAM/gaussian_splatting_slam/cuda/tracking.cu \
    SplatSLAM/gaussian_splatting_slam/cuda/*.cuh docker/mapper/build_tracking.py /tmp/
RUN python /tmp/build_tracking.py

FROM scratch AS xfeat
ADD https://github.com/verlab/accelerated_features.git#e92685f57f8318b18725c5c8c0bd28c7fe188d9a /

FROM nvidia/cuda:11.8.0-base-ubuntu22.04@sha256:f895871972c1c91eb6a896eee68468f40289395a1e58c492e1be7929d0f8703b AS runtime
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3 ca-certificates libgl1 libglib2.0-0 libegl1 libgomp1 libxrender1 libsm6 libxext6 \
    libx11-6 libusb-1.0-0
COPY --from=builder /opt/venv /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
# cuDNN looks up NVRTC by its unversioned name. The cu118 wheel adds a hash to its filename.
ENV LD_LIBRARY_PATH=/opt/venv/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH}
RUN cd /opt/venv/lib/python3.10/site-packages/torch/lib \
    && ln -s libnvrtc-*.so.11.2 libnvrtc.so \
    && python -c "import ctypes; ctypes.CDLL('libnvrtc.so')"
WORKDIR /opt/splatslam
COPY SplatSLAM/pyproject.toml ./
COPY SplatSLAM/gaussian_splatting_slam/*.py gaussian_splatting_slam/
RUN pip install --no-deps --no-build-isolation . && pip check \
    && python -c "import torch, gsplat.csrc, _splatslam_rgbd"
RUN --mount=type=bind,source=docker/mapper/fix_sparse_bins.py,target=/tmp/fix_sparse_bins.py \
    python /tmp/fix_sparse_bins.py
# XFeat and LighterGlue code and weights (Apache-2.0), used by --motion-prior orb-xfeat.
COPY --from=xfeat /modules/__init__.py /modules/model.py /modules/interpolator.py \
    /modules/xfeat.py /modules/lighterglue.py /opt/xfeat/modules/
COPY --from=xfeat /weights /opt/xfeat/weights
COPY --from=xfeat /LICENSE /opt/xfeat/
WORKDIR /opt/experiment
COPY src/mapper/*.py src/shared/*.py ./
COPY src/mapper/semantics/*.py ./semantics/
ARG SPLATSLAM_REVISION=unknown
ENV SPLATSLAM_REVISION=${SPLATSLAM_REVISION} HOME=/tmp/home XDG_CACHE_HOME=/cache TORCH_HOME=/cache/torch \
    OMP_NUM_THREADS=4 NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 1000:1000
CMD ["python", "experiment.py"]
