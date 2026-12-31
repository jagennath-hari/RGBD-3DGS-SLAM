# FoundationGeo on TUM RGB-D

See the [full-frame benchmark](full-frame.md) for all 18 RGB-only sequences
and a comparison of Pioneer tracking with and without wheel odometry.

These replays use only RGB and timestamps for SLAM. FoundationGeo v1.1
estimates depth and a fixed camera from RGB. No scale correction was
applied. Reference poses and registered depth enter only during
[offline evaluation](splatslam-evaluation.md). ATE and ARE are final
trajectory RMSE after rigid alignment with scale preserved.

## Default tracking on FR1 Desk

Both runs used all 613 frames at [`92e52ee`](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/92e52ee6e69a9d5a456592c4efcea94156a59886),
seed 42, TensorRT, semantic regions, no revisit correction, no ROS and
no viewer. Each ran once on a separate RTX A6000 on the same host.

| Initialization | Max steps | ATE (cm) | ARE (°) | PSNR (dB) | SSIM | LPIPS | Surface F1 at 10 cm | FPS | Peak device MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ORB + XFeat | 60 | 16.52 | 1.43 | 18.70 | 0.7304 | 0.2879 | 60.2% | 3.57 | 2,663 |
| Previous pose | 100 | 16.40 | 1.55 | 18.75 | 0.7306 | 0.2909 | 58.8% | 3.08 | 2,188 |

PnP supplied an initial pose on all 612 pairs. Only one pair triggered
XFeat. The new default ran faster with a slightly higher ATE. The runs
also differed in tracking budget, so these numbers cannot isolate the
effect of learned matching. FPS covers the mapping loop. The device
memory sample includes other processes and can miss short peaks.

```bash
./run.sh --headless --no-ros
./run.sh --headless --no-ros --motion-prior none
```

To isolate the learned fallback, compare the first command with
`./run.sh --headless --no-ros --motion-prior orb-pnp` at the same 60-step
budget. See [tracking options](orb-pnp.md) and the separate
[calibrated experiments](depth-scale-lab.md#independent-replays).

## Recorded maps

The downloadable FR1 Desk replay and the older Plant and Office
[third-person recordings](splatslam-viewer.md#third-person-recordings) come from [`7e3b251`](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/commit/7e3b251de5f448974a8e844bb8a20a3c00dec90f).
All three used RTX A6000 GPUs, TensorRT, ORB with XFeat fallback, up to
60 pose updates, semantic mapping and live snapshots. ROS and revisit
correction were off. Each run reached the end of the sequence. Plant and
Office intentionally skipped input frames.

| Sequence | Stride | Frames used / available | XFeat calls / pairs | ATE (cm) | ARE (°) | PSNR (dB) | SSIM | LPIPS | Surface F1 at 10 cm | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FR1 Desk](https://github.com/jagennath-hari/RGBD-3DGS-SLAM/releases/download/fr1-desk-7e3b251/report.json) | 1 | 613 / 613 | 1 / 612 | 17.05 | 1.60 | 18.75 | 0.7336 | 0.2903 | 56.8% | 3.59 |
| FR1 Plant | 4 | 286 / 1,141 | 10 / 285 | 23.86 | 3.85 | 16.47 | 0.5473 | 0.4803 | 39.4% | 2.80 |
| FR3 Office | 8 | 324 / 2,585 | 0 / 323 | 29.22 | 2.34 | 18.31 | 0.6696 | 0.3926 | 74.0% | 2.31 |

| Sequence | Regions | Assigned Gaussians | Median fusion per keyframe | Peak sampled device memory |
| --- | ---: | ---: | ---: | ---: |
| FR1 Desk | 115 | 43,306 / 51,939 | 9.7 ms | 2,217 MiB |
| FR1 Plant | 277 | 48,539 / 60,000 | 9.2 ms | 2,716 MiB |
| FR3 Office | 192 | 51,658 / 60,000 | 9.8 ms | 2,528 MiB |

Region coverage measures how many Gaussians received an ID. It does
not establish object segmentation accuracy. Surface F1 measures
[reconstructed geometry](geometry-fr3.md). Image scores include mapped views.
