"""Check local planar motion around a revisit against unfused encoder steps."""

import numpy as np

from pose_graph import inverse


def _yaw(poses):
    """Nearest rotation about camera down, including across the ±pi wrap."""
    return np.arctan2(poses[..., 0, 2] - poses[..., 2, 0], poses[..., 0, 0] + poses[..., 2, 2])


def check_wheels(wheels, poses, motion, candidate, loops, *, corroborated=False):
    """Veto new disagreement with wheel motion on short approaches to the loop.

    Each measurement at k is previous_from_current in camera axes, with the
    lever arm and any mount correction applied. All new loops end at the same
    keyframe. Check each suffix once so a batch cannot count wheel data twice.
    """
    if wheels is None or not loops:
        return dict(accepted=True, reason="unavailable", segments=0)
    end = loops[0][1]
    measured = np.eye(4)
    distance = turn = 0.0
    segments = []
    for k in range(end, min(edge[0] for edge in loops), -1):
        step = wheels[k] if k < len(wheels) else None
        if step is None or not np.isfinite(step).all():
            break
        measured = step @ measured
        distance += np.linalg.norm(step[:3, 3])
        turn += abs(_yaw(step))
        # Drift depends on travel, even when the endpoints coincide. Never
        # trust a long integrated wheel trajectory as an absolute reference.
        if distance > 1.0 or turn > np.pi / 3:
            break
        # Allow a small noise floor plus encoder slip and mount uncertainty
        # proportional to metres travelled and absolute radians turned.
        tolerance = (
            0.012 + 0.025 * distance + 0.01 * turn,
            np.deg2rad(3) + 0.03 * distance + 0.04 * turn,
        )
        segments.append((k - 1, measured, tolerance))

    if not segments:
        return dict(accepted=True, reason="unavailable", segments=0)

    starts, steps, limits = zip(*segments)
    predicted = np.asarray(steps)
    indices = [*starts, end]
    local = np.asarray(poses)[indices]

    def residual(delta):
        path = np.asarray(delta)[indices] @ local
        relative = inverse(path[:-1]) @ path[-1]
        # Encoders cannot measure camera height, pitch or roll.
        shift = np.linalg.norm(relative[:, [0, 2], 3] - predicted[:, [0, 2], 3], axis=1)
        yaw = abs(_yaw(inverse(predicted) @ relative))
        return np.column_stack((shift, yaw)) / limits

    before, after = residual(motion), residual(candidate)
    if not np.isfinite((before, after)).all():
        return dict(accepted=False, reason="invalid", segments=len(segments))
    # Report the segment and component with the largest normalized increase.
    # Existing disagreement is not itself a reason to reject a correction.
    worst = np.unravel_index(np.argmax(after - before), before.shape)
    # Allow modest slip only when both the pixel and depth scores improve.
    accepted = bool(after[worst] <= before[worst] + (2.0 if corroborated else 1.0))
    return dict(
        accepted=accepted,
        reason="pass" if accepted else "residual",
        segments=len(segments),
        before=float(before[worst]),
        after=float(after[worst]),
        component=("translation", "yaw")[worst[1]],
    )
