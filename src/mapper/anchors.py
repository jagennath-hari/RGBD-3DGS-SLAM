"""Short, causal 3D feature tracks for experimental keyframe seeding."""

import numpy as np


class AnchorTracks:
    """Carry validated PnP inliers between cameras. Expire unmatched rows immediately."""

    def __init__(self):
        self.previous = None

    def update(self, matches, previous_from_current, depth, intrinsics):
        prior, self.previous = self.previous, None
        empty = np.empty((0, 2), dtype=np.int64)
        if matches is None or previous_from_current is None:
            return empty
        source, target, points = matches
        # ORB and XFeat may revisit the same pixels across different feature
        # scales. Propagate at most one track per rounded source and destination.
        h, w = depth.shape
        a = np.rint(source).astype(np.int64)
        b = np.rint(target).astype(np.int64)
        valid = ((b >= 0) & (b < [w, h])).all(1)
        a, b, points, target = a[valid], b[valid], points[valid], target[valid]
        ids = a[:, 1] * w + a[:, 0]
        _, start = np.unique(ids, return_index=True)
        ids, b, points, target = ids[start], b[start], points[start], target[start]
        age = np.full(len(ids), 2, dtype=np.int32)
        if prior is not None:
            keys, xyz, seen = prior
            _, rows, old = np.intersect1d(ids, keys, assume_unique=True, return_indices=True)
            agree = np.linalg.norm(points[rows] - xyz[old], axis=1) < 0.02 + 0.03 * points[rows, 2]
            rows, old = rows[agree], old[agree]
            points[rows] = xyz[old]
            age[rows] = seen[old] + 1
        # Check against the final camera pose after Gaussian tracking. The depth
        # and sparse motion prior are correlated, so neither is an extra pose factor.
        mapped = (points - previous_from_current[:3, 3]) @ previous_from_current[:3, :3]
        focal, center = np.array(intrinsics[:2]), np.array(intrinsics[2:])
        uv = mapped[:, :2] / mapped[:, 2:].clip(min=1e-6) * focal + center
        z = depth[b[:, 1], b[:, 0]]
        ok = (mapped[:, 2] > 0) & np.isfinite(z) & (z > 0)
        ok &= np.abs(mapped[:, 2] - z) < 0.03 + 0.05 * z
        ok &= np.linalg.norm(uv - target, axis=1) <= 2.0
        rows = np.flatnonzero(ok)
        keys, first = np.unique(b[rows, 1] * w + b[rows, 0], return_index=True)
        rows = rows[first]
        fused = mapped[rows] + (
            np.column_stack(((target[rows] - center) / focal * z[rows, None], z[rows]))
            - mapped[rows]
        ) / age[rows, None].clip(max=8)
        self.previous = keys, fused, age[rows]
        return b[rows[age[rows] >= 3]]
