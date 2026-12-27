"""Camera conventions and causal tracking against the last completed Gaussian map."""

from collections import deque

import torch
import torch.nn.functional as F
from nerfstudio.cameras.cameras import Cameras
from scipy.spatial.transform import Rotation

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


def predict_motion(history, stamp):
    """Extrapolate average translation and rotation from accepted raster poses."""
    first_time, first = history[0]
    last_time, last = history[-1]
    # Limit extrapolation to two typical frame intervals after a gap.
    fraction = 0.8 * min((stamp - last_time) / (last_time - first_time), 2 / (len(history) - 1))
    relative = last[:3, :3] @ first[:3, :3].T
    rotvec = Rotation.from_matrix(relative.cpu().double().numpy()).as_rotvec()
    increment = Rotation.from_rotvec(fraction * rotvec).as_matrix()
    initial = last.clone()
    initial[:3, :3] = last.new_tensor(increment) @ last[:3, :3]
    initial[:3, 3] += fraction * (last[:3, 3] - first[:3, 3])
    return initial


class MapTracker:
    def __init__(
        self,
        iterations,
        *,
        monogs=False,
        motion_prior=None,
        near_plane=0.01,
        stable_projection=False,
        exposure=False,
        monogs_native=False,
    ):
        if (exposure or monogs_native) and not monogs:
            raise ValueError("Camera adjustments require a keyframe profile")
        self.exposure = exposure
        self.monogs_native = monogs_native
        self.monogs = monogs
        self.near_plane = near_plane
        self.stable_projection = stable_projection
        if motion_prior not in (None, "last", "smooth", "regularized"):
            raise ValueError("Unknown motion prior")
        if motion_prior and not monogs:
            raise ValueError("The original tracker has a built-in motion prior")
        self.motion_prior = motion_prior if monogs else "last"
        self.motion_weight = 10.0 if motion_prior == "regularized" else 0.0
        self.history = deque(maxlen=6)
        self.iterations = iterations
        self.pose = None
        self.previous = None
        self.stamp = float("-inf")

    def update(self, model, stamp, intrinsics, batch):
        if stamp <= self.stamp:
            raise ValueError("RGB timestamps must increase")
        if self.pose is None:
            pose = torch.eye(4, device=batch["image"].device)
            stats = {"exposure": [0.0, 0.0]} if self.exposure else {}
        else:
            initial = self.pose
            if self.motion_prior in ("smooth", "regularized") and len(self.history) >= 2:
                initial = predict_motion(self.history, stamp)
            elif self.motion_prior == "last" and self.previous is not None:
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
            if self.monogs:
                weight = self.motion_weight if len(self.history) >= 2 else 0.0
                pose, stats = track_monogs(
                    model,
                    initial,
                    intrinsics,
                    batch,
                    self.iterations,
                    motion_weight=weight,
                    near_plane=self.near_plane,
                    stable_projection=self.stable_projection,
                    exposure=self.exposure,
                    monogs_native=self.monogs_native,
                )
            else:
                pose, stats = track(model, initial, intrinsics, batch, self.iterations)
        if self.motion_prior in ("smooth", "regularized"):
            self.history.append((stamp, pose))
        self.previous, self.pose, self.stamp = self.pose, pose, stamp
        return make_view(pose, intrinsics, batch), stats
