"""Estimate camera-frame down from independent turns of a planar wheel base."""

import numpy as np


def _rotation(uv, targets, depth, intrinsics):
    from orb_pnp import solve_motion

    x, y = np.rint(uv).astype(int).T
    z = depth[y, x]
    good = np.isfinite(z) & (z > 0.2)
    if good.sum() < 40:
        return None
    rays = (uv[good] - intrinsics[2:]) / intrinsics[:2]
    points = np.column_stack((rays * z[good, None], z[good]))
    pose, _ = solve_motion(points, targets[good], intrinsics, fewest=40, ratio=0.1)
    return pose[:3, :3] if pose is not None else None


def _turn_axis(old, new, turn, yaw):
    import cv2

    a, za, ka = old
    b, zb, kb = new
    p = cv2.goodFeaturesToTrack(a, 700, 0.01, 8)
    if p is None or len(p) < 40:
        return None
    p = p[:, 0]
    # Use planar yaw only as an initial flow guess. Refit both rotations
    # independently from unscaled camera depths and matched image locations.
    rays = np.column_stack(((p - ka[2:]) / ka[:2], np.ones(len(p)))) @ turn
    guess = (rays[:, :2] / rays[:, 2:] * kb[:2] + kb[2:]).astype(np.float32)
    flags = cv2.OPTFLOW_USE_INITIAL_FLOW
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, guess, flags=flags)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(b, a, q, p.copy(), flags=flags)
    mask = (ok.ravel() > 0) & (valid.ravel() > 0) & (np.linalg.norm(back - p, axis=1) < 1)
    mask &= ((q >= 0) & (q < np.array(b.shape[::-1]) - 1)).all(axis=1)
    p, q = p[mask], q[mask]
    forward = _rotation(p, q, za, ka)
    reverse = _rotation(q, p, zb, kb)
    if forward is None or reverse is None:
        return None
    # solve_motion returns source_from_target. Compare in the earlier frame.
    r = cv2.Rodrigues(forward)[0].ravel()
    s = cv2.Rodrigues(reverse.T)[0].ravel()
    axis = (r + s) / 2
    if np.linalg.norm(r - s) > 0.03 or abs(axis[1] - yaw) > 0.05 or abs(axis[1]) < 0.055:
        return None
    return axis * np.sign(yaw) / np.linalg.norm(axis)


class TurnSampler:
    """Retain one RGB-D anchor and emit at most one axis per disjoint turn."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = None

    def update(self, stamp, wheel, rgb, depth, intrinsics):
        import cv2

        old = self.anchor
        if old is not None:
            start, previous, image = old
            turn = previous.T @ wheel[:3, :3]
            yaw = np.arctan2(turn[0, 2], turn[0, 0])
            if stamp - start < 0.7 and abs(yaw) < 0.13:
                return None
        current = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), depth, intrinsics
        self.anchor = stamp, wheel[:3, :3], current
        if old is None or stamp - start > 0.8 or not 0.08 <= abs(yaw) <= 0.35:
            return None
        return _turn_axis(image, current, turn, yaw)
