"""Causal depth consistency from accepted ORB or XFeat frame pairs."""

import numpy as np


def _basis(x, width, nodes):
    t = x[:, None] * ((nodes - 1) / (width - 1))
    return np.maximum(1.0 - abs(t - np.arange(nodes)), 0.0)


def _field(uv, shape, residual, weight, spatial):
    """Fit a bounded log-scale with a prior toward the original prediction."""
    h, w = shape
    xy = uv / [w - 1, h - 1]
    if len(uv) < 24 or np.any(np.ptp(xy, axis=0) < 0.25):
        return None
    # Limit the influence of textured patches that attract many matches.
    cells = (xy * [7, 5]).round().astype(int) @ [1, 8]
    counts = np.bincount(cells)
    if np.count_nonzero(counts) < 6:
        return None
    weight = weight / counts[cells]
    center = np.median(residual)
    weight *= 1.0 / np.hypot(1.0, (residual - center) / 0.04)
    if weight.sum() < 2:
        return None
    # Previous depths already include prior corrections. Anchor each new fit
    # to the independent prediction to avoid propagating a global scale drift.
    weight /= weight.sum()
    if not spatial:
        return np.array([[0.6 * np.dot(weight, residual)]])
    # Bilinear interpolation on a 4 x 3 grid. Penalize both absolute
    # corrections and adjacent differences, including in unsupported cells.
    u, v = uv.T
    design = (_basis(v, h, 3)[:, :, None] * _basis(u, w, 4)[:, None, :]).reshape(-1, 12)
    eye = np.eye(12)
    grid = eye.reshape(3, 4, 12)
    regularizer = eye * (2 / 3) / 12
    for axis in (0, 1):
        diff = np.diff(grid, axis=axis).reshape(-1, 12)
        regularizer += 0.025 * diff.T @ diff
    lhs = design.T * weight
    coeff = np.linalg.solve(lhs @ design + regularizer, lhs @ residual)
    # Separable expansion avoids allocating one dense tensor per grid node.
    row = _basis(np.arange(h), h, 3) @ coeff.reshape(3, 4)
    col = _basis(np.arange(w), w, 4)
    return np.einsum("ik,jk->ij", row.astype(np.float32), col.astype(np.float32))


def refine_depth(matches, previous_from_current, depth, intrinsics, *, spatial=False, split=False):
    """Return corrected current depth and optional previous multiplier, or two Nones.

    A single pair constrains relative depth only. The pose already depends
    on previous depth, so reprojection is a consistency check and the update
    stays close to FoundationGeo. No external metric reference enters the fit.
    """
    if matches is None or previous_from_current is None:
        return None, None
    source, target, points = matches
    h, w = depth.shape
    inside = ((target >= 0) & (target <= [w - 1, h - 1])).all(1)
    inside &= ((source >= 0) & (source <= [w - 1, h - 1])).all(1)
    inside &= np.isfinite(points).all(1) & (points[:, 2] > 0)
    source, target, points = source[inside], target[inside], points[inside]
    if len(points) < 24:
        return None, None
    x, y = np.rint(target).astype(int).T
    _, first = np.unique(y * w + x, return_index=True)
    source, target, points = source[first], target[first], points[first]
    z = depth[y[first], x[first]]
    rotation, offset = previous_from_current[:3, :3], previous_from_current[:3, 3]
    warped = (points - offset) @ rotation
    focal, center = np.asarray(intrinsics[:2]), np.asarray(intrinsics[2:])
    projected = warped[:, :2] / warped[:, 2:].clip(min=1e-6) * focal + center
    err = np.linalg.norm(projected - target, axis=1)
    # Rotation alone cannot triangulate. Solve for current depth along the
    # matched ray by minimizing its distance to the old ray in the old camera.
    ray = np.column_stack(((target - center) / focal, np.ones(len(z)))) @ rotation.T
    prev = points / np.linalg.norm(points, axis=1, keepdims=True).clip(min=1e-6)
    perp = ray - (ray * prev).sum(1, keepdims=True) * prev
    angle2 = np.square(perp).sum(1)
    triangulated = -(perp @ offset) / angle2.clip(min=1e-12)
    disparity = np.sqrt(angle2) * focal.min()
    valid = (err <= 2.5) & (disparity >= 2) & np.isfinite(z) & (z > 0)
    valid &= (triangulated > 0) & (warped[:, 2] > 0)
    valid &= abs(triangulated - warped[:, 2]) <= 0.25 * warped[:, 2]
    valid &= abs(warped[:, 2] - z) <= 0.2 * z
    if valid.sum() < max(24, len(z) // 2):
        return None, None
    confidence = np.minimum(1.0, disparity[valid] / 12) / (1 + err[valid] ** 2)
    depths = warped[valid, 2] + 0.5 * confidence * (triangulated[valid] - warped[valid, 2])
    residual = np.log(depths / z[valid])
    current = _field(target[valid], depth.shape, residual, confidence, spatial)
    if current is None:
        return None, None
    previous = None
    if split:
        previous = _field(source[valid], depth.shape, -residual, confidence, spatial)
        if previous is None:
            return None, None
    limit = 0.06
    if previous is not None:
        previous = np.exp(0.5 * previous.clip(-limit, limit)).astype(np.float32)
    scale = np.exp((0.5 if split else 1.0) * current.clip(-limit, limit)).astype(np.float32)
    return depth * scale, previous
