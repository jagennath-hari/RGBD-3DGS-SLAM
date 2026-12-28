"""Publish one complete, replaceable snapshot. The mapper never waits for a viewer."""

from pathlib import Path

import numpy as np
import torch

from gaussian_splatting_slam.raster_tracking import FrozenMap


@torch.no_grad()
def publish(model, pose, entry, rgb, depth, total, fps, near_plane, *, preview=None):
    # Use the tracking renderer for the two sensor-view previews. No optimizer,
    # exposure fitting or changes to the model's projection buffers.
    scene = FrozenMap(
        model,
        pose,
        entry["intrinsics"],
        *rgb.shape[:2],
        downsample=2,
        near_plane=near_plane,
        stable_projection=True,
    )
    color, z, alpha = scene.render(pose.new_zeros(6), normalize=False)
    z = torch.where(alpha > 0.05, z / alpha.clamp_min(0.05), 0)
    target = Path(preview) if preview else Path("/live/current.npz")
    tmp = target.with_suffix(".tmp.npz")
    data = dict(
        pose=pose.cpu().numpy(),
        intrinsics=entry["intrinsics"],
        stamp=entry["timestamp"],
        frame=entry["index"] + 1,
        total=total,
        fps=fps,
        loss=entry.get("tracking_loss", 0),
        depth_loss=entry["weighted_depth_loss"],
        rgb=rgb[::2, ::2],
        depth=depth[::2, ::2],
        rendered=(255 * color.clamp(0, 1)).byte().cpu().numpy(),
        rendered_depth=z.cpu().numpy(),
    )
    if preview:
        # The inline dashboard only needs the sensor views and pose. Avoid
        # transferring the entire Gaussian map from the GPU for each update.
        data["gaussians"] = entry["gaussians"]
    else:
        # SplatSLAM's RGB-D preset uses degree-zero color and scalar-first quaternions.
        splats = torch.cat(
            (
                model.means,
                scene.scales,
                scene.quats,
                (model.features_dc * 0.28209479177387814 + 0.5).clamp(0, 1),
                scene.opacity,
            ),
            dim=1,
        )
        data["splats"] = splats.cpu().numpy()
    np.savez(tmp, **data)
    tmp.replace(target)
