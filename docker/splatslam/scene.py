"""Camera conventions and causal tracking against the last completed Gaussian map."""

import torch
import torch.nn.functional as F
from nerfstudio.cameras.cameras import Cameras

from gaussian_splatting_slam.raster_tracking import track, track_monogs


def make_view(pose, intrinsics, batch):
    ns_pose = pose[:3] * pose.new_tensor([1, -1, -1, 1])
    h, w = batch["image"].shape[:2]
    fx, fy, cx, cy = intrinsics
    return Cameras(
        camera_to_worlds=ns_pose[None].cpu(),
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=w,
        height=h,
        metadata={"cam_idx": 0},
    ).to(pose.device)


class MapTracker:
    def __init__(self, iterations, *, monogs=False):
        self.monogs = monogs
        self.iterations = iterations
        self.pose = None
        self.previous = None
        self.stamp = float("-inf")

    def update(self, model, stamp, intrinsics, batch):
        if stamp <= self.stamp:
            raise ValueError("RGB timestamps must increase")
        if self.pose is None:
            pose = torch.eye(4, device=batch["image"].device)
            stats = {}
        elif self.monogs:
            pose, stats = track_monogs(model, self.pose, intrinsics, batch, self.iterations)
        else:
            initial = self.pose
            if self.previous is not None:
                # Dampen the motion guess and re-orthogonalize to avoid accumulated
                # scale/shear over long replays. Only raster residuals refine this guess.
                # Compose T_now @ inverse(T_prev) @ T_now using the rigid
                # inverse. A general 4x4 inverse drifts in the homogeneous row.
                relative = self.pose[:3, :3] @ self.previous[:3, :3].T
                initial = self.pose.clone()
                initial[:3, :3] = torch.lerp(self.pose[:3, :3], relative @ self.pose[:3, :3], 0.8)
                initial[:3, 3] += 0.8 * (relative @ (self.pose[:3, 3] - self.previous[:3, 3]))
                x = F.normalize(initial[:3, 0], dim=0)
                z = F.normalize(torch.cross(x, initial[:3, 1], dim=0), dim=0)
                initial[:3, :3] = torch.stack((x, torch.cross(z, x, dim=0), z), dim=1)
            pose, stats = track(model, initial, intrinsics, batch, self.iterations)
        self.previous, self.pose, self.stamp = self.pose, pose, stamp
        return make_view(pose, intrinsics, batch), stats
