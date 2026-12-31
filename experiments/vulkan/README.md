# Vulkan RGB-D gradient probe

Run `./experiments/vulkan/run.sh` from the repository root on Linux with a
C++17 compiler, Vulkan headers, the Vulkan loader, a compute-capable ICD and
`glslangValidator` on PATH. The script compiles in a temporary directory,
uses the first Vulkan device with a compute queue and prints the device
name. A software driver such as llvmpipe is useful for correctness checks.
To restrict the run to an NVIDIA GPU on hosts with the corresponding ICD
manifest, use

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json ./experiments/vulkan/run.sh
```

The CPU renders double-precision targets for two synthetic 16 × 16 scenes.
The Vulkan shader renders RGB, unnormalized axial depth and alpha, computes
analytic gradients of the summed half-squared RGB-D residual, reduces them
in one workgroup, and applies 60 gradient descent updates. The host checks
the images and parameters after each dispatch, including a final evaluation
with the learning rates set to zero.

- **G, projected splats.** Three preprojected isotropic Gaussians overlap at
  fixed depth order. The middle splat moves in pixel X, pixel Y and axial Z.
  The shader differentiates its effect on the visibility of the back splat.
  The expected final parameters are 8 px, 7 px and 2 m. A 1/255 alpha cutoff
  makes the support discontinuous, so the finite-difference check uses the
  initial state away from cutoff transitions.
- **H, oriented disk.** A pinhole camera looks at one smooth Gaussian disk.
  The shader intersects each ray with the tilted plane before evaluating its
  footprint. It fits camera X translation, disk rotation about Y and disk
  center depth, starting at −0.07 m, 0.29 rad and 2.2 m. The target is 0.04 m,
  0.5 rad and 2 m. A separate CPU implementation uses normal and tangent
  vectors. Central differences test all three parameters at every evaluation.

| Device | Fixture | Max absolute channel error | Max absolute gradient error | Loss before and after |
|---|---|---:|---:|---:|
| NVIDIA RTX A6000 | G | 3.27e-7 | 6.46e-7 | 4.88811 → 1.44e-12 |
| NVIDIA RTX A6000 | H | 4.86e-7 | 3.25e-5 | 2.11430 → 1.31e-12 |
| llvmpipe LLVM 20.1.2 | G | 4.69e-7 | 2.22e-6 | 4.88811 → 1.59e-12 |
| llvmpipe LLVM 20.1.2 | H | 3.88e-7 | 1.30e-5 | 2.11431 → 8.25e-13 |

The channel tolerance is 2e-6. Central differences use a step of 1e-5.
The A6000 disk derivative exceeded G’s 2e-5 absolute tolerance on the sum
over 256 pixels. H uses a separate 1e-4 bound for the sum, equivalent to
3.91e-7 on the mean gradient. Both tests require a final loss below one
millionth of the initial loss and parameter errors below 1e-3.

The fixtures test different scenes and cannot rank the two representations.
They omit full six-axis camera tracking, grazing rays, changes in visibility
order, tile binning, semantic updates and CUDA interoperability. The small
single-workgroup dispatches, CPU synchronization and host-visible buffer
serve numerical inspection. Dataset quality, memory and speed comparisons
require a full mapper and tracker.
