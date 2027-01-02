"""Test loop corrections with XFeat matches withheld from both PnP solves."""

import numpy as np

from pose_graph import inverse


def split_matches(first, second, old_valid, new_valid, pixels, shape, minimum):
    """Deterministically sample across image cells without consuming the PnP budget."""
    train = np.ones(len(first), dtype=bool)
    left, right = old_valid[first], new_valid[second]
    pool = np.flatnonzero(left & right)
    count = min(128, len(pool) // 5, min(left.sum(), right.sum()) - minimum)
    if count < 12:
        return train, pool[:0]
    # Interleave a systematic sample from a spatially sorted list of matches.
    h, w = shape[:2]
    x, y = pixels[second[pool]].T
    cell = (y * 3 // h) * 4 + x * 4 // w
    order = np.lexsort((x, y, cell))
    selection = order[((np.arange(count) + 0.5) * len(pool) / count).astype(int)]
    if np.unique(cell[selection]).size < 3:
        return train, pool[:0]
    held = pool[selection]
    train[held] = False
    return train, held


def _error(transform, xyz, pixels, intrinsics):
    """Median pixel distance. Count invalid projections as outliers in both hypotheses."""
    points = xyz @ transform[:3, :3].T + transform[:3, 3]
    z = points[:, 2:]
    k = np.asarray(intrinsics)
    projected = points[:, :2] / np.maximum(z, 1e-6) * k[:2] + k[2:]
    error = np.linalg.norm(projected - pixels, axis=1)
    return np.median(np.where((z[:, 0] > 0) & np.isfinite(error), error, np.inf))


def validate_xfeat(poses, held, motion, candidate, loops):
    """Compare both directions against the solution without the new loop factors."""
    hypotheses = (motion @ poses, candidate @ poses)
    errors = []
    matches = 0
    for i, j, *_ in loops:
        if i not in held:
            return dict(accepted=False, reason="support")
        old_xyz, old_xy, old_k, new_xyz, new_xy, new_k = held[i]
        if len(old_xyz) < 12:
            return dict(accepted=False, reason="support")
        matches += len(old_xyz)
        transforms = [inverse(p[i]) @ p[j] for p in hypotheses]
        errors.append([_error(t, new_xyz, old_xy, old_k) for t in transforms])
        errors.append([_error(inverse(t), old_xyz, new_xy, new_k) for t in transforms])
    before, after = np.asarray(errors).T
    # The median rejects isolated bad matches. Clipping it would erase the
    # difference between two poses when a revisit has accumulated large drift.
    if not np.isfinite(errors).all():
        return dict(accepted=False, reason="support")
    accepted = after.mean() <= before.mean() + 0.25 and np.all(after <= before + 1.0)
    return dict(
        accepted=bool(accepted),
        reason="pass" if accepted else "residual",
        matches=matches,
        views=len(errors),
        before=float(before.mean()),
        after=float(after.mean()),
    )


def validate_fusion(poses, held, views, wheels, motion, candidate, loops):
    """Check the same proposed correction with all three sources before committing it."""
    from loop_depth import check_depth
    from loop_wheel import check_wheels

    xfeat = validate_xfeat(poses, held, motion, candidate, loops)
    strong = xfeat["accepted"] and xfeat["after"] < 0.5 * xfeat["before"]
    trial = poses, motion, candidate, loops
    depth = check_depth(views, *trial, strong=strong)
    corroborated = strong and depth["accepted"] and depth["after"] < depth["before"]
    wheel = check_wheels(wheels, *trial, corroborated=corroborated)
    checks = dict(xfeat=xfeat, depth=depth, wheel=wheel)
    veto = next((name for name, result in checks.items() if not result["accepted"]), None)
    return dict(accepted=veto is None, reason=veto or "pass", **checks)
