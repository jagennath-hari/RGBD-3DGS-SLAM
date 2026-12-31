#!/usr/bin/env bash
# Private Python and compiler environments for the Kaggle notebook.
set -euo pipefail
base=$(realpath "${1:?Pass a writable scratch directory}")
cd "$(dirname "$0")/.."
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
export PYTHONDONTWRITEBYTECODE=1
export UV_PYTHON_INSTALL_DIR="$base/python" UV_CACHE_DIR="$base/uv" UV_HTTP_TIMEOUT=600
export CUDA_HOME="$base/cuda" TORCH_EXTENSIONS_DIR="$base/extensions" MAX_JOBS=2
export PATH="$base/bootstrap/bin:$CUDA_HOME/bin:$PATH"
nvidia-smi --query-gpu=name,driver_version --format=csv

download() {
    curl --retry 3 --fail --silent --show-error --location "$1" -o "$base/$2"
    echo "$3  $base/$2" | sha256sum -c -
}

# CUDA 11.8 supports GCC through 11. Never replace the notebook's system compiler.
if command -v g++-11 >/dev/null && command -v gcc-11 >/dev/null; then
    export CC=gcc-11 CXX=g++-11
else
    echo 'Preparing a private GCC 11 toolchain ...'
    if [[ ! -x $base/gcc/bin/x86_64-conda-linux-gnu-g++ ]]; then
        download https://micro.mamba.pm/api/micromamba/linux-64/2.3.2 mamba.tar.bz2 \
            5512233cdd8564a671626081026dc861537a963baa06706baab08fac6f3bb9d2
        tar -xjf "$base/mamba.tar.bz2" -C "$base" bin/micromamba
        MAMBA_ROOT_PREFIX="$base/mamba" "$base/bin/micromamba" create --no-rc -q -y \
            -p "$base/gcc" -c conda-forge gxx_linux-64=11
    fi
    export CC="$base/gcc/bin/x86_64-conda-linux-gnu-gcc" CXX="$base/gcc/bin/x86_64-conda-linux-gnu-g++"
fi

# CUDA redistributables pinned by NVIDIA's redistrib_11.8.0.json.
cuda_package() {
    local archive="$1-linux-x86_64-11.8.89-archive.tar.xz"
    download "https://developer.download.nvidia.com/compute/cuda/redist/$1/linux-x86_64/$archive" "$archive" "$2"
    tar -xJf "$base/$archive" -C "$CUDA_HOME" --strip-components=1
}
if [[ ! -e $CUDA_HOME/lib64/libcudart.so ]]; then
    mkdir -p "$CUDA_HOME"
    cuda_package cuda_nvcc 7ee8450dbcc16e9fe5d2a7b567d6dec220c5894a94ac6640459e06231e3b39a5
    cuda_package cuda_cudart 56129e0c42df03ecb50a7bb23fc3285fa39af1a818f8826b183cf793529098bb
    cuda_package cuda_cccl 99d77d9e4c75d5e4663e473577f1871e65bca4ea0b9023f544a3556f0c1776c7
    ln -s lib "$CUDA_HOME/lib64"
fi

if [[ ! -x $base/bootstrap/bin/uv ]]; then
    python3 -m pip install -q --no-deps --target "$base/bootstrap" uv==0.6.17
fi
uv="$base/bootstrap/bin/uv"
for env in camera mapper; do
    if [[ ! -x $base/$env/bin/python ]]; then
        "$uv" venv --python 3.10.17 "$base/$env"
    fi
    "$uv" pip install --python "$base/$env/bin/python" pip==24.0 setuptools==69.5.1 wheel==0.43.0
done

wheel=https://download.pytorch.org/whl
suffix=cp310-cp310-linux_x86_64.whl
echo 'Installing SplatSLAM and PyTorch for CUDA 11.8 ...'
mapper="$base/mapper/bin/python"
"$uv" pip install --python "$mapper" --no-deps -r docker/mapper/requirements.lock \
    "$wheel/cu118/torch-2.1.2%2Bcu118-$suffix" "$wheel/cu118/torchvision-0.16.2%2Bcu118-$suffix"
echo 'Installing FoundationGeo and PyTorch for CUDA 12.1 ...'
camera="$base/camera/bin/python"
"$uv" pip install --python "$camera" -r docker/camera/requirements.txt onnx==1.17.0 \
    "$wheel/cu121/torch-2.4.1%2Bcu121-$suffix" "$wheel/cu121/torchvision-0.19.1%2Bcu121-$suffix"
# Use the same geometry utilities and matching code as the two Docker images.
mkdir -p "$base/geometry"
download https://codeload.github.com/EasternJournalist/utils3d/tar.gz/c5daf6f6c244d251f252102d09e9b7bcef791a38 geometry.tgz \
    3ab4bad5f0e97d0534d2251f9958d0a76f698426c38026389c64bd01501e5bf8
tar -xzf "$base/geometry.tgz" -C "$base/geometry" --strip-components=1 --wildcards '*/utils3d' '*/LICENSE'
PYTHONPATH="$PWD/FoundationGeo:$base/geometry" "$camera" -c 'from foundationgeo.model.v1 import FoundationGeo'

echo 'Preparing XFeat and LighterGlue ...'
xfeat=e92685f57f8318b18725c5c8c0bd28c7fe188d9a
if [[ ! -d "$base/xfeat/.git" ]]; then git init -q "$base/xfeat"; fi
if [[ $(git -C "$base/xfeat" rev-parse --verify HEAD 2>/dev/null || true) != "$xfeat" ]]; then
    git -C "$base/xfeat" fetch -q --depth=1 https://github.com/verlab/accelerated_features.git "$xfeat"
    git -C "$base/xfeat" checkout -q --detach "$xfeat"
fi

echo 'Installing TensorRT ...'
"$uv" pip install --python "$camera" --only-binary=:all: --no-deps --extra-index-url https://pypi.nvidia.com \
    tensorrt-cu12-bindings==10.13.3.9 tensorrt-cu12-libs==10.13.3.9
"$camera" -c 'import torch, tensorrt_libs, tensorrt_bindings as trt; print(trt.__version__, torch.cuda.get_device_name())'

export PATH="$base/mapper/bin:$PATH"
lib="$base/mapper/lib/python3.10/site-packages/torch/lib"
export LD_LIBRARY_PATH="$lib:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
ln -sfn "$lib"/libnvrtc-*.so.11.2 "$lib/libnvrtc.so"
TORCH_CUDA_ARCH_LIST=$("$mapper" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')
export TORCH_CUDA_ARCH_LIST
echo "Building Gaussian CUDA extensions for compute capability $TORCH_CUDA_ARCH_LIST ..."
nvcc --version > "$base/mapper/nvcc-version"
"$mapper" docker/mapper/build_gsplat.py
"$mapper" docker/mapper/build_tracking.py "$PWD/SplatSLAM/gaussian_splatting_slam/cuda/tracking.cu"
"$mapper" docker/mapper/fix_sparse_bins.py
"$mapper" -c 'import torch, gsplat.csrc, _splatslam_rgbd'

# Keep Viser independent of Nerfstudio's older pin. The wheel includes WebGL.
install_viewer() {
    if [[ ! -x $base/viewer/bin/python ]]; then
        "$uv" venv --python 3.10.17 "$base/viewer" || return 1
    fi
    UV_HTTP_TIMEOUT=30 "$uv" pip install --python "$base/viewer/bin/python" \
        --only-binary=:all: viser==1.1.1 scipy==1.15.3
}
if [[ ${KAGGLE_KERNEL_RUN_TYPE:-} != Batch ]]; then
    echo 'Installing the optional interactive Gaussian viewer ...'
    install_viewer || echo 'Viewer installation failed. The inline preview is still available.'
fi
