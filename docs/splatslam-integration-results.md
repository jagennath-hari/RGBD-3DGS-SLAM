# SplatSLAM integration checks

See the [ROS 2 and cross-dataset comparison](cross-dataset-results.md) for the current benchmark.

These earlier runs exercise the [RGB-D profile](monogs-native.md) on complete
sequences. Tracking and mapping received RGB and timestamps only.
UniDepthV2 supplied the depth and intrinsics. The first camera defined
the map frame. Reference poses, reference camera parameters and measured
depth were available exclusively to the offline scorer.

The [validation guide](splatslam-validation.md) covers a clean install.
Run these commands one at a time to reproduce the configurations.

```bash
./scripts/validate-splatslam.sh --sequence fr1-desk --no-ros
./scripts/validate-splatslam.sh --sequence fr2-xyz --ros
./scripts/validate-splatslam.sh --sequence fr3-office --no-ros
```

## Full sequences

| Sequence | RGB frames | ATE cm ↓ | ARE ° ↓ | Loop FPS ↑ | Sampled device peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| fr1-desk | 613 | 3.61 | 2.38 | 2.96 | 3066 |
| fr2-xyz | 3,669 | 2.12 | 1.38 | 5.44 | 2515 |
| fr3-office | 2,585 | 12.27 | 2.56 | 4.06 | 3129 |

| Sequence | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | Depth RMSE cm ↓ | Chamfer cm ↓ | F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fr1-desk | 17.89 | 0.6918 | 0.3256 | 31.36 | 8.11 | 73.2% |
| fr2-xyz | 15.88 | 0.7273 | 0.2571 | 67.22 | 5.84 | 83.0% |
| fr3-office | 17.82 | 0.6717 | 0.4089 | 56.31 | 8.59 | 80.3% |

| Run | Matched poses | Sensor views | Revised / total keyframes |
| --- | ---: | ---: | ---: |
| `fr1-desk-online-v48_v8r6` | 613 | 206 | 139 / 140 |
| `fr2-xyz-online-5txvhrr5` | 3,669 | 2,201 | 86 / 87 |
| `fr3-online-i52bekic` | 2,582 | 2,485 | 255 / 256 |

The table uses the original per-frame estimates. Local bundle adjustment
can still influence future tracking via the map and the last camera.
ATE and ARE are root mean squared errors after rigid alignment without
rescaling. Reconstruction uses final poses and raw map color on all input
images, including mapping keyframes. Depth RMSE uses sensor views rendered
at reference poses. Surface F1 uses a 10 cm tolerance. The
[scoring guide](splatslam-evaluation.md) details matching and exports.

All rows used TensorRT with a cached engine, the same 60,000 Gaussian
limit and one RTX A6000 per run. FR2 published ROS 2 messages throughout.
The other sequences used headless replay without ROS. Runs overlapped on
separate GPUs. The reported FPS includes the mapping loop and its input
wait, excluding image builds and offline scoring. Sampled memory covers
the whole device during mapping. It can include display memory, miss short
peaks and differ from the validation folder's longer measurement over all
stages. These results do not establish memory fit on an RTX 4070 laptop.

The earlier [office benchmark](monogs-native.md) is a separate run. Its
12.74 cm ATE, 17.66 dB PSNR and 82.3% surface F1 illustrate run-to-run
variation. A ranking on one sequence cannot establish a general advantage
over another tracker.

## Integration coverage

* A fresh HTTPS checkout built the predictor and mapper with only the
  SplatSLAM and UniDepth submodules. Adding PlotJuggler enabled the optional
  viewer target. BuildKit reused cached layers. Neither build required
  a MonoGS checkout. CUDA object inspection found SM 8.9 code in gsplat
  and the SplatSLAM RGB-D extension.
* A ROS 2 loopback used a repeated 640 × 480 BGR image with advancing
  timestamps. A separate subscriber received RGB, metric depth, predicted
  camera parameters, odometry, TF, path, colored points and metrics.
  A Ctrl-C test saved 171 poses and a final map. These tests cover
  transport and shutdown. They do not measure motion accuracy on a
  physical camera.
* The [dashboard](splatslam-viewer.md) displayed the map, images,
  trajectory and stage timings during FR2 replay. The display used Xvfb
  and software OpenGL. The depth predictor and mapper ran on the GPU.
* A custom index with 32 images and no reference data passed the replay
  audit, export and image scoring. Trajectory and geometry scores remained
  absent. Both TUM exports and the PLY were checked against run counts.
* The office launcher was modified during development while the mapper
  was running. The shell reported an error after the final files were
  saved. The complete saved run passed the independent audit, then
  export and evaluation ran separately. The first FR2 attempt was
  interrupted at 2,648 images and was excluded. The replacement started
  from frame zero using the published checkout.

The independent validation command ran end to end on FR1 from a clean
checkout of `42b0027` with cached data and models. The full validation
sampled a device high of 4,368 MiB. Another test used the same device
during startup. The mapping loop sampled 3,066 MiB. An earlier FR1
run produced 3.98 cm ATE at 2.83 FPS. The main table uses the final
validation run. All runs used the SplatSLAM fork at `b35a533`.
FR2 scoring handled eight duplicate timestamps in the reference poses,
keeping the last complete record per timestamp. All estimated timestamps
were retained.
