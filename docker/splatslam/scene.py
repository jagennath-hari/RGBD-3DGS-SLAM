"""Causal RGB-D visual odometry in the first camera's OpenCV coordinate frame."""

import cv2
import numpy as np
import torch
from nerfstudio.cameras.cameras import Cameras

from stream import HEIGHT, K, WIDTH


def estimate_motion(previous, current, depth):
    """Track RGB corners and estimate current_from_previous using previous z in metres."""
    p = cv2.goodFeaturesToTrack(previous, 1600, 0.005, 8)
    if p is None or len(p) < 30:
        raise ValueError("Too few corners for visual odometry")
    q, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, p, None)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, q, None)
    x, y = np.rint(p[:, 0]).astype(int).T
    z = depth[y, x]
    valid = (forward & reverse).ravel().astype(bool)
    valid &= np.linalg.norm((back - p)[:, 0], axis=1) < 1.0
    valid &= np.isfinite(z) & (z > 0)
    if valid.sum() < 30:
        raise ValueError("Too few consistent feature tracks with predicted depth")
    uv = p[valid, 0]
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T
    xyz = rays * z[valid, None]
    target = q[valid, 0].astype(np.float64)
    ok, r, t, inliers = cv2.solvePnPRansac(
        xyz, target, K, None, iterationsCount=200, reprojectionError=2.0, confidence=0.999
    )
    if not ok or len(inliers) < max(25, 0.4 * len(xyz)):
        raise ValueError("Visual odometry lost tracking. Try a smaller RGB stride.")
    ids = inliers.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[ids], target[ids], K, None, r, t)
    transform = np.eye(4)
    transform[:3, :3] = cv2.Rodrigues(r)[0]
    transform[:3, 3] = t.ravel()
    if not np.isfinite(transform).all():
        raise ValueError("Invalid motion estimate")
    return transform, len(ids)


class Odometry:
    def __init__(self):
        self.pose = np.eye(4)
        self.previous = None
        self.stamp = -np.inf

    def update(self, stamp, rgb, depth):
        if stamp <= self.stamp:
            raise ValueError("RGB timestamps must increase")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        inliers = None
        if self.previous is not None:
            transform, inliers = estimate_motion(self.previous, gray, self.depth)
            self.pose = self.pose @ np.linalg.inv(transform)
        self.previous, self.depth, self.stamp = gray, depth, stamp
        return self.pose.copy(), inliers


def make_view(pose, rgb, depth):
    ns_pose = pose @ np.diag([1, -1, -1, 1])
    camera = Cameras(
        camera_to_worlds=torch.tensor(ns_pose[None, :3], dtype=torch.float32),
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2] + 0.5),
        cy=float(K[1, 2] + 0.5),
        width=WIDTH,
        height=HEIGHT,
        metadata={"cam_idx": 0},
    ).to("cuda")
    batch = {
        "image": torch.from_numpy(rgb).cuda(),
        "depth_image": torch.from_numpy(depth).cuda()[..., None],
    }
    return camera, batch
