"""Build the tracking-only RGB-D CUDA extension during the image build."""

import shutil
import sys
import sysconfig
from pathlib import Path

from torch.utils.cpp_extension import load

module = load(
    name="_splatslam_rgbd",
    sources=[sys.argv[1] if len(sys.argv) > 1 else "/tmp/tracking.cu"],
    extra_cuda_cflags=["-O3"],
    verbose=True,
)
shutil.copy2(module.__file__, Path(sysconfig.get_path("platlib")) / "_splatslam_rgbd.so")
