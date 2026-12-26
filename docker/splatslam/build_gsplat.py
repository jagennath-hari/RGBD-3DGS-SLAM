"""Compile the sources shipped in gsplat 0.1.3 under its native import name."""

import shutil
from importlib.metadata import distribution

from torch.utils.cpp_extension import load

package = distribution("gsplat").locate_file("gsplat")
source = package / "cuda" / "csrc"
extension = load(
    name="csrc",
    sources=sorted(str(p) for p in source.iterdir() if p.suffix in {".cu", ".cpp"}),
    extra_include_paths=[str(source / "third_party" / "glm")],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=True,
)
shutil.copy2(extension.__file__, package / "csrc.so")
