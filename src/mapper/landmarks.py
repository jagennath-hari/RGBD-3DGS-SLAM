"""Carry ORB/XFeat PnP inliers from a keyframe to later keyframe candidates."""

import numpy as np


def pnp_weight(matches, delta, depth, intrinsics):
    """Trust spatially distributed inliers consistent with the new RGB-D frame."""
    if matches is None:
        return 0.0
    _, uv, points = matches
    h, w = depth.shape
    # PnP returns previous_from_current. Check the inverse against both
    # observations before penalizing motion away from the initial pose.
    xyz = (points - delta[:3, 3]) @ delta[:3, :3]
    valid = (xyz[:, 2] > 0) & np.isfinite(xyz).all(axis=1)
    valid &= ((uv >= 0) & (uv < [w - 0.5, h - 0.5])).all(axis=1)
    xyz, uv = xyz[valid], uv[valid]
    x, y = np.rint(uv).astype(int).T
    projected = xyz[:, :2] / xyz[:, 2:] * intrinsics[:2] + intrinsics[2:]
    agree = np.linalg.norm(projected - uv, axis=1) <= 2.0
    agree &= np.abs(depth[y, x] - xyz[:, 2]) <= 0.1 * xyz[:, 2]
    # Cap each grid cell's vote so a single moving object cannot dominate.
    cells = (y[agree] * 3 // h) * 4 + x[agree] * 4 // w
    support = np.minimum(np.bincount(cells), 20).sum()
    return 100.0 * float(np.clip((support - 80) / 120, 0, 1))


class LandmarkTracks:
    def __init__(self, joint_depth):
        self.joint_depth = joint_depth
        self.previous = None

    def update(self, matches, relative, depth, intrinsics, keyframe=None, scale=None):
        """Chain one-to-one pixel matches, always retaining the original camera-space ray."""
        prior, self.previous = self.previous, None
        if matches is None or relative is None or (prior is None and keyframe is None):
            return None
        source, target, points = matches
        h, w = depth.shape
        a, b = np.rint(source).astype(int), np.rint(target).astype(int)
        inside = ((a >= 0) & (a < [w, h]) & (b >= 0) & (b < [w, h])).all(1)
        a, b, target, points = a[inside], b[inside], target[inside], points[inside]
        ids = a[:, 1] * w + a[:, 0]
        _, rows = np.unique(ids, return_index=True)
        if keyframe is not None:
            xyz = points[rows].copy()
            if scale is not None:
                x, y = a[rows].T
                xyz *= np.broadcast_to(scale, depth.shape)[y, x, None]
            previous = xyz
        else:
            keyframe, pixels, xyz, previous = prior
            _, child, parent = np.intersect1d(ids[rows], pixels, return_indices=True)
            rows = rows[child]
            xyz, previous = xyz[parent], previous[parent]
        if len(rows) < 12:
            return None

        # Check the complete track, not just the last pair used in PnP.
        current = (previous - relative[:3, 3]) @ relative[:3, :3]
        measured = target[rows]
        uv = current[:, :2] / current[:, 2:].clip(min=1e-6) * intrinsics[:2] + intrinsics[2:]
        x, y = b[rows].T
        z = depth[y, x]
        good = (current[:, 2] > 0.2) & (z > 0.2) & np.isfinite(z)
        good &= abs(z - current[:, 2]) <= 0.03 + 0.1 * z
        good &= np.linalg.norm(measured - uv, axis=1) <= 4.0
        accepted = np.flatnonzero(good)
        keys, index = np.unique(y[accepted] * w + x[accepted], return_index=True)
        keep = accepted[index]
        if len(keep) < 12:
            return None
        self.previous = keyframe, keys, xyz[keep], current[keep]

        # Preserve spatial support and cap the cost of each bundle adjustment.
        if len(keep) > 256:
            keep = keep[np.linspace(0, len(keep) - 1, 256, dtype=int)]
        if np.any(np.ptp(measured[keep], axis=0) < 0.15 * np.array([w, h])):
            return None
        data = np.column_stack((xyz[keep], measured[keep])).astype(np.float32)
        return keyframe, data, self.joint_depth
