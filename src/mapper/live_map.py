"""Publish one complete, replaceable snapshot. The mapper never waits for a viewer."""

import json
from pathlib import Path

import numpy as np
import torch

from gaussian_splatting_slam.raster_tracking import FrozenMap
from gaussian_splatting_slam.tracking_loss import apply_exposure


class DisplayExposure:
    """Use the tracked camera for its preview and a robust reference for free orbit."""

    def __init__(self):
        self.keyframes = {}
        self.orbit = self.current = [0.0, 0.0]

    def update(self, entry):
        index = entry["index"]
        if entry.get("keyframe"):
            self.keyframes[index] = entry["exposure"]
            if len(self.keyframes) > 128:
                del self.keyframes[next(iter(self.keyframes))]
        for change in entry.get("keyframe_updates", ()):
            if change["index"] in self.keyframes and "exposure" in change:
                self.keyframes[change["index"]] = change["exposure"]
        if self.keyframes:
            self.orbit = np.median(list(self.keyframes.values()), axis=0).tolist()
        self.current = self.keyframes.get(index, entry["exposure"])


def deferred_path(trajectory, corrections):
    """Recover every final camera, including frames skipped by a slow viewer."""
    stamps, poses, owners = [], [], []
    owner = -1
    with trajectory.open() as stream:
        for line in stream:
            row = json.loads(line)
            owner += int(row["keyframe"])
            owners.append(owner)
            stamps.append(row["timestamp"])
            poses.append(row["world_from_cv"])
            # Local BA may still update earlier keyframes before finalization.
            for update in row.get("keyframe_updates", ()):
                if "world_from_cv" in update:
                    poses[update["index"]] = update["world_from_cv"]
    return np.asarray(stamps), np.asarray(corrections)[owners] @ np.asarray(poses)


@torch.no_grad()
def publish(
    model,
    pose,
    entry,
    rgb,
    depth,
    total,
    fps,
    near_plane,
    *,
    display=None,
    preview=None,
    preview_splats=False,
    region_ids=None,
    final=None,
):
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
    if display is not None:
        color = apply_exposure(color, display.current)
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
        data["gaussians"] = entry["gaussians"]
    if final is not None:
        data["final_stamps"], data["final_poses"] = deferred_path(*final)
    # Inline and Viser share one atomic snapshot. Only transfer the map to
    # the CPU when a 3D viewer needs it.
    if not preview or preview_splats:
        # SplatSLAM's RGB-D preset uses degree-zero color and scalar-first quaternions.
        colors = model.features_dc * 0.28209479177387814 + 0.5
        if display is not None:
            colors = apply_exposure(colors, display.orbit)
        splats = torch.cat(
            (
                model.means,
                scene.scales,
                scene.quats,
                colors.clamp(0, 1),
                scene.opacity,
            ),
            dim=1,
        )
        data["splats"] = splats.cpu().numpy()
        if region_ids is not None:
            data["region_id"] = region_ids
    np.savez(tmp, **data)
    tmp.replace(target)
