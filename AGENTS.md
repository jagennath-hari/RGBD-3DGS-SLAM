# Working in RGBD-3DGS-SLAM

See [CODEX_STARTER.md](CODEX_STARTER.md) for the code map and
[CONTRIBUTING.md](CONTRIBUTING.md) for setup and checks.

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
