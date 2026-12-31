# Working in RGBD-3DGS-SLAM

See [Contributing](.github/CONTRIBUTING.md#local-checks) for setup and checks.
Start with `git status --short --branch` and `git submodule status` to identify
the current branch, local edits and dependency revisions.

## Preserve the input and evaluation boundaries

- The default demo takes timestamped RGB. Keep dataset depth and reference
  poses out of tracking, initialization, mapping and keyframe selection.
  Evaluation and visualization may read reference data separately.
- Live ROS 2 users can supply intrinsics, aligned depth or both. Preserve
  the inference bypass when both are available.
- Keep viewer coordinate conversions local to the viewer. Preserve metric
  scale in trajectories, saved maps and evaluation.

## Make changes verifiable

- Keep `./run.sh` usable without flags. Check corresponding Docker and
  Kaggle paths when changing shared arguments, dependencies or defaults.
- Treat `SplatSLAM/` and `FoundationGeo/` as pinned submodules. Verify new pins
  are available from the configured remotes so fresh clones work. Keep
  upstream credits and licenses intact.
- Keep datasets, model weights, TensorRT engines, run outputs and credentials
  out of commits. Use small synthetic fixtures for regression tests.
- Run checks relevant to the change and name any checks skipped. For
  performance claims, report the GPU, settings and frame coverage. Distinguish
  new measurements from historical results and partial runs.

## Trace a frame

| Stage | Where to start |
| --- | --- |
| Launch | [run.sh](run.sh) starts [validation](scripts/validate-splatslam.sh), which prepares the demo and coordinates the run. |
| Input | [Camera](src/camera/) handles ROS 2 input and FoundationGeo inference. [Stream](src/shared/stream.py) defines the frame format shared with the mapper. |
| Pose | [Scene](src/mapper/scene.py) selects the starting pose. The RGB-D default uses [ORB + PnP](src/mapper/orb_pnp.py) with [XFeat fallback](src/mapper/xfeat_match.py) before Gaussian refinement. |
| Map | [Experiment](src/mapper/experiment.py) drives incremental mapping with the [SplatSLAM submodule](SplatSLAM). |
| Regions | [Semantic mapping](src/mapper/semantics/) combines multiview evidence from the [camera features](src/camera/semantic_projection.py). |
| Display and scoring | [Viewer](src/viewer/) displays live results. [Evaluation](evaluation/) scores the saved run and exports the map. |

## Example task

> Trace how the tracker handles too few PnP inliers. Identify the fallback for
> short and long frame gaps, add a regression test for the boundary, and run
> the relevant CPU checks. Leave the tracking defaults unchanged.

For a GPU comparison, follow the [FR2 Desk stride-8 experiment](docs/orb-pnp.md).
The desktop demo and GPU notebook both use ORB with XFeat fallback and
up to 60 pose updates per frame. Use `--motion-prior none` for the previous
desktop settings (no prior, up to 100 updates). The [GPU notebook](notebooks/kaggle.ipynb) runs
SLAM, while the [CPU notebook](notebooks/kaggle-results.ipynb) displays
recorded results. Check the revision pinned in each notebook before comparing runs.
