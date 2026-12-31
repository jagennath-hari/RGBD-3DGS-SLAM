# Differentiable RGB-D camera tracking

The [demo](../README.md#run-the-demo) uses ORB with XFeat fallback to
[initialize the camera pose](orb-pnp.md). The RGB-D tracker then compares
the current observation with the Gaussian map. It can update pose and
exposure up to 60 times before handing the pose to the
[mapper](splatslam.md#incremental-rgb-d-mapping).

## Standalone tracker

The following pose-only update describes the standalone `splatslam` profile.
It uses a damped motion prediction and a budget of 12 updates.

## What one pose update does

1. Keep the map fixed. Transform Gaussian positions and orientations by
   the inverse of the proposed camera motion. Project with the predicted
   intrinsics and render RGB, axial depth and opacity at 320 × 240.
2. Compare rendered color to the current image and rendered depth to
   the current prediction.
   Valid depth pixels contribute in proportion to squared opacity. The
   depth penalty is 0.2 times absolute error clipped at 0.5 m.
3. Backpropagate through the render and take an Adam step on three
   translation parameters and three rotation parameters. The map stays
   frozen throughout this solve.

With the default `--tracking-steps 12` the tracker can make 12 corrections.
It also scores the last correction without backpropagation, for up to 13
renders per tracked image. It keeps the estimate with the lowest supported
loss, including the initial estimate. If weighted coverage falls below
2.5%, tracking stops refining that frame. Insufficient coverage at the
initial estimate aborts the run. The [mapper](splatslam.md#incremental-rgb-d-mapping)
then uses the accepted pose for updates and pruning. Changing the tracking
budget changes optimization work per image and leaves frame selection alone.

## CUDA implementation

The [Docker builder](../docker/mapper/Dockerfile) compiles the tracker
separately from gsplat 0.1.3. Projection still uses gsplat. The tracker
transforms the map because the pinned projection kernel does not return
a view-matrix gradient. The [CUDA backward pass](https://github.com/jagennath-hari/SplatSLAM/blob/2e49bea4ead97384463187fc8ceab42922ae4b7c/gaussian_splatting_slam/cuda/tracking.cu) combines gradients from
both transformed positions and orientations into six camera derivatives.

The [projection adapter](https://github.com/jagennath-hari/SplatSLAM/blob/2e49bea4ead97384463187fc8ceab42922ae4b7c/gaussian_splatting_slam/raster_tracking.py)
accounts for the depth derivative of perspective division. In the pinned
gsplat version, `project_pix_vjp` omits this term. A horizontal displacement
of `u` pixels from the principal point contributes `-u / (Z + 1e-6)` to
the derivative of horizontal pixel position with respect to axial depth.
The same applies vertically. The adapter also splits the packed off-diagonal
conic derivative equally between the two symmetric matrix entries.

The tracking compositor sorts by tile and depth, preserves initial depth
ties and loads splats cooperatively into shared memory for 16 × 16 pixel
tiles. Each pixel accumulates color, axial depth and transmittance together.
The depth channel carries the actual differentiable camera-axis coordinate.
Sorting is discrete. Normalizing RGB and depth by accumulated opacity
keeps them in image units and metres.

The backward pass includes the last accepted splat and uses the same
opacity cap as the forward pass. It computes derivatives for projected
centres, conics and axial depth, reducing contributions within each warp.
Map color and opacity stay fixed. The mapping renderer and its optimizer
are unchanged.

The [GPU checks](../tests/gpu/raster_checks.py) compare the compositor
and its derivatives with PyTorch, including empty tiles, the last intersection,
a tile containing 260 splats and the transmittance cutoff. The
[camera checks](../tests/gpu/mapping_checks.py) compare the pose transform
with autograd and the complete render with six central differences. A
black planar scene isolates depth-driven forward motion. Textured scenes
exercise RGB gradients and joint pose recovery.
