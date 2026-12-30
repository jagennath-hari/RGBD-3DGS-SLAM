# Export and score a completed SplatSLAM run

Set `run` to the host directory containing `map.pt`, `metrics.json` and
`trajectory.jsonl`. Use the mapper image built by the
[Docker launcher](../docker/README.md#online-splatslam). The evaluation
script needs Python 3 on the host to read the run's sequence name. It
runs the numerical tools in Docker with networking disabled, read-only
inputs and a separate writable output mount.

## Export without a dataset

```bash
./scripts/evaluate-splatslam.sh export "$run"
```

This works on completed live recordings, partial debug runs and full
replays. It runs on CPU and does not load the learned image metrics or
any reference data.

| File in `$run/evaluation/` | Contents |
| --- | --- |
| `gaussians.ply` | Binary little-endian 3DGS vertices in the map frame. Each record includes XYZ in metres, zero normals, spherical harmonics, opacity logit, log scales and a normalized WXYZ rotation. |
| `regions.npz` | [Semantic IDs, evidence and features](semantic-regions.md#outputs) in PLY row order, when regions were enabled. |
| `trajectory-online.txt` | Camera poses as first tracked, in the original map frame. |
| `trajectory-final.txt` | Same timestamps with the last saved correction for each adjusted keyframe. |

Both trajectories follow TUM order `timestamp tx ty tz qx qy qz qw`.
They give camera-to-world transforms with translations in metres and
the optical frame pointing right, down and forward. Alignment is only
applied to scoring and plots.

## Generate a complete report

```bash
./scripts/evaluate-splatslam.sh all "$run"
```

The `all` action includes export. It requires the original `rgb.txt`, the
corresponding `rgb/` images, GPU access and the mapper cache. A normal replay
must match every row selected at the recorded input stride. After Ctrl+C,
the scorer accepts a prefix of that selection starting at row zero when
`metrics.json` records `interrupted: true`. The report gives coverage of
the selection and lists scores skipped for insufficient data. A debug frame limit
alone does not qualify for partial scoring. The scorer reads sequence names from run metadata
for TUM (`fr3-office`, `fr1-desk`, `fr2-desk`, `fr2-xyz`). Archived runs
from before sequence selection default to `fr3-office`. Set `--data DIR`
for a different parent containing the sequence folders. For a custom RGB
sequence, point to its exact directory.

```bash
./scripts/evaluate-splatslam.sh all "$run" --sequence-dir /path/to/sequence
```

The directory also receives the following files.

| File | Contents |
| --- | --- |
| `report.json` | Run details, loop FPS, source Hz and real-time factor for multi-frame runs, memory sample, stage timings, PSNR, SSIM, LPIPS, coverage, and available trajectory and geometry scores. |
| `trajectory.png` | XY and XZ views of the online and revised trajectories, with the reference when supplied. |
| `errors.png` | Per-frame position and rotation errors when reference poses are supplied. |

Existing files with different contents are never overwritten. Use
`--output DIR` to select a fresh destination, separate from the dataset
and run inputs. For a quicker check, set `--stride 10 --output "$run/preview"`.
Here `--stride` subsamples image and geometry scoring only. It can change
surface support and scores. Keep the scoring stride at one for comparisons.
The replay stride in `metrics.json` determines which inputs were tracked.
`--gpu N` selects the rendering device. `--cache DIR` selects a custom mapper cache.

## Reference data and interpretation

- Offline evaluation never feeds back into SLAM. Without `groundtruth.txt`,
  the report records null trajectory and geometry scores and plots poses
  in the unaligned map frame. The image metrics still use every selected
  input image, including mapping keyframes. They measure reconstruction
  of observed views.
- If present, `groundtruth.txt` must contain timestamped TUM poses.
  TUM FR2 XYZ has eight repeated reference timestamps. For an exact tie,
  scoring keeps the last complete pose in file order and records the number
  removed as `duplicate_reference_rows`. Decreasing reference times remain
  invalid. Estimated poses and RGB timestamps must be strictly increasing.
  The evaluator fits one rigid transform per trajectory without changing
  scale, then scores absolute and relative pose errors. The 1- and
  30-frame relative errors use original source frame intervals. At input
  stride 8 there are no pairs at those lags. Use the [trajectory commands](orb-pnp.md)
  with `--lags 8 32` to score relative motion at available intervals.
- Geometry additionally requires registered TUM depth PNGs in `depth/`,
  an index `depth.txt`, and a supported reference camera. It is skipped
  for custom and live sequences. The standalone `geometry` action fails
  if these inputs are unavailable. The TUM scale is 5,000 units per metre.
  FR2 Desk and FR2 XYZ share the [Freiburg 2 RGB calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats).
  FR1 Desk uses the Freiburg 1 calibration.
  For those sequences, the evaluator undistorts each sensor ray before
  backprojection and samples reference-camera renders at the corresponding
  pinhole coordinates. FR3 office uses rectified pinhole rays. These
  calibrations are only used in the offline evaluator. For the matching,
  coverage and surface definitions, see the [geometry protocol](geometry-fr3.md).
- Missing sensor files, unmatched timestamps and a poorly constrained
  rigid alignment can prevent a requested metric from being computed.
  Use `export` for a standalone map and trajectories when the full
  replay or references cannot be scored.
