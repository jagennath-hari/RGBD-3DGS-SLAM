# Starting a Codex task

Read [AGENTS.md](AGENTS.md) and set up the [developer checks](CONTRIBUTING.md).
Start with `git status --short --branch` and `git submodule status` to identify
the current branch, local edits and dependency revisions.

## Trace a frame

| Stage | Where to start |
| --- | --- |
| Launch | [run.sh](run.sh) starts [validation](scripts/validate-splatslam.sh), which prepares the demo and coordinates the run. |
| Input | [Camera](src/camera/) handles ROS 2 input and FoundationGeo inference. [Stream](src/shared/stream.py) defines the frame format shared with the mapper. |
| Pose | [Scene](src/mapper/scene.py) selects the starting pose. Optional [ORB + PnP](src/mapper/orb_pnp.py) uses consecutive observations before Gaussian refinement. |
| Map | [Experiment](src/mapper/experiment.py) drives incremental mapping with the [SplatSLAM submodule](SplatSLAM). |
| Regions | [Semantic mapping](src/mapper/semantics/) combines multiview evidence from the [camera features](src/camera/semantic_projection.py). |
| Display and scoring | [Viewer](src/viewer/) displays live results. [Evaluation](evaluation/) scores the saved run and exports the map. |

## Example task

> Trace how the tracker handles too few PnP inliers. Identify the fallback for
> short and long frame gaps, add a regression test for the boundary, and run
> the relevant CPU checks. Leave the tracking defaults unchanged.

For a GPU comparison, follow the [FR2 Desk stride-8 experiment](docs/orb-pnp.md).
The default desktop demo uses up to 100 pose updates per tracked frame.
ORB + PnP defaults to 60. The [GPU notebook](notebooks/kaggle.ipynb) runs
SLAM, while the [CPU notebook](notebooks/kaggle-results.ipynb) displays
recorded results. Check the revision pinned in each notebook before comparing runs.
