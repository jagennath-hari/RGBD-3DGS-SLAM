# Optional MonoGS comparison

Use the [SplatSLAM demo](../../README.md) for the main system. This folder
keeps the earlier MonoGS setup, [figures](assets/) and references together.

## Docker

From the repository root, initialize the comparison backend and its CUDA
extensions. Choose one sequence per run.

```bash
git submodule update --init --recursive -- MonoGS UniDepth
./scripts/start-tum-fr1-desk.sh --output output/fr1-desk
```

Use `./scripts/start-tum-fr3-office.sh --output output/fr3-office` for the
office sequence. Both launchers download missing TUM data and open Open3D
on a local X11 or XWayland desktop with `xauth`. Pass `--headless` to skip
the viewer.

![MonoGS map in RViz](assets/monoGS_rviz.png)

- [Docker and ROS 2 camera setup](../../docker/README.md#monogs-build-and-run)
- [Benchmarks and reproduction commands](../../docs/tum-comparison.md)

## Historical Conda setup

The original [installer](install.sh) and [environment export](environment.yml)
are retained for older experiments. These files use different environment
names and package versions. The installer expects to be sourced from the
repository root with `source ./legacy/monogs/install.sh` after initializing
the submodules above. Docker runs use neither file.

## References

The comparison backend builds on [MonoGS](https://github.com/muskie82/MonoGS)
and [UniDepth](https://github.com/lpiccinelli-eth/UniDepth). See also
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[the differentiable rasterizer](https://github.com/graphdeco-inria/diff-gaussian-rasterization),
and [Open3D](https://github.com/isl-org/Open3D).

```bibtex
@inproceedings{Matsuki:Murai:etal:CVPR2024,
  title={{G}aussian {S}platting {SLAM}},
  author={Hidenobu Matsuki and Riku Murai and Paul H. J. Kelly and Andrew J. Davison},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2024}
}
```
```bibtex
@inproceedings{piccinelli2024unidepth,
    title={UniDepth: Universal Monocular Metric Depth Estimation},
    author = {Piccinelli, Luigi and Yang, Yung-Hsu and Sakaridis, Christos and Segu, Mattia and Li, Siyuan and Van Gool, Luc and Yu, Fisher},
    booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
    year={2024}
}
```
