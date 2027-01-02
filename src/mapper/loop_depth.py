"""Check loop corrections against depth samples independent of feature matches."""

import numpy as np

from pose_graph import inverse

CLIP = 0.15


def depth_view(depth, intrinsics, near_plane):
    """Store one robust axial depth per 8 × 8 cell, with its grid intrinsics."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    height, width = depth.shape
    y, x = np.mgrid[4 : height - 1 : 8, 4 : width - 1 : 8]
    patch = np.stack(
        (depth[y, x], depth[y - 1, x], depth[y + 1, x], depth[y, x - 1], depth[y, x + 1])
    )
    # Discard mixed foreground/background samples and sensor holes.
    low, high = patch.min(axis=0), patch.max(axis=0)
    valid = np.isfinite(high) & (low > near_plane) & (high <= 1.1 * low)
    grid = np.median(np.where(valid, patch, 0.0), axis=0)
    k = (np.asarray(intrinsics) - [0, 0, 4, 4]) / 8
    return grid, k


def _project(points, transform, target):
    """Return indices and relative z residuals on continuous target surfaces."""
    grid, k = target
    xyz = points @ transform[:3, :3].T + transform[:3, 3]
    z = xyz[:, 2]
    uv = xyz[:, :2] / np.maximum(z[:, None], 1e-6) * k[:2] + k[2:]
    inside = (z > 0) & np.all((uv >= 0) & (uv < np.array(grid.shape[::-1]) - 1), axis=1)
    ids = np.flatnonzero(inside)
    x, y = uv[ids].astype(int).T
    a, b = grid[y, x], grid[y, x + 1]
    c, d = grid[y + 1, x], grid[y + 1, x + 1]
    low = np.minimum.reduce((a, b, c, d))
    valid = (low > 0) & (np.maximum.reduce((a, b, c, d)) <= 1.1 * low)
    u, v = uv[ids].T - (x, y)
    measured = ((1 - v) * (a + u * (b - a)) + v * (c + u * (d - c)))[valid]
    ids = ids[valid]
    error = np.abs(measured - z[ids]) / np.maximum(measured, z[ids])
    return ids, error


def _compare(source, target, transforms):
    grid, k = source
    y, x = np.nonzero(grid)
    pixels = np.column_stack((x, y))
    z = grid[y, x]
    points = np.column_stack(((pixels - k[2:]) / k[:2] * z[:, None], z))
    errors = np.full((2, len(points)), np.nan)
    for row, transform in zip(errors, transforms):
        indices, values = _project(points, transform, target)
        row[indices] = values
    # Score exactly the same source pixels. A correction cannot earn a lower
    # error just by throwing difficult observations out of the field of view.
    before, after = np.isfinite(errors)
    common = before & after
    count = int(common.sum())
    if count < 64 or after.sum() < 0.6 * before.sum():
        return None
    cells = (y[common] * 3 // grid.shape[0]) * 4 + x[common] * 4 // grid.shape[1]
    if np.unique(cells).size < 3:
        return None
    # Bound the influence of occlusions and isolated depth prediction errors.
    return np.minimum(errors[:, common], CLIP).mean(axis=1), count


def check_depth(views, poses, motion, candidate, loops, *, strong=False):
    """Compare motion-only and loop-adjusted poses in both projection directions."""
    hypotheses = motion @ poses, candidate @ poses
    scores = []
    samples = 0
    for i, j, *_ in loops:
        for source, target in ((i, j), (j, i)):
            if views[source] is None or views[target] is None:
                return dict(accepted=False, reason="support")
            transforms = [inverse(p[target]) @ p[source] for p in hypotheses]
            result = _compare(views[source], views[target], transforms)
            if result is None:
                return dict(accepted=False, reason="support")
            errors, count = result
            scores.append(errors)
            samples += count
    if not scores:
        return dict(accepted=False, reason="support")
    before, after = np.asarray(scores).T
    # A highly inconsistent baseline is a poor reference for a depth veto.
    # Strong pixel evidence can tolerate interpolation and predicted-scale
    # noise, but a substantial new depth disagreement still blocks a loop.
    if before.mean() > CLIP / 2:
        accepted = True
        reason = "uncertain"
    else:
        tolerance = 0.02 if strong else 0.002
        accepted = after.mean() <= before.mean() + tolerance and np.all(
            after <= before + max(0.01, tolerance)
        )
        reason = "pass" if accepted else "residual"
    return dict(
        accepted=bool(accepted),
        reason=reason,
        views=len(scores),
        samples=samples,
        before=float(before.mean()),
        after=float(after.mean()),
    )
