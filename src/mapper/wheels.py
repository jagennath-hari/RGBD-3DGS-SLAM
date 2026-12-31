"""Metric camera motion from planar wheel odometry."""

import numpy as np

# OpenCV camera axes (right, down, forward) in a base with x forward and y left.
LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


class WheelOdometry:
    """Give matched camera motion the length the wheels measured.

    Matched points turn accurately, but their translation inherits the scale of
    predicted depth, which changes along a sequence. Wheels measure distance and
    drift in heading. Keep rotation and direction from the points and length from
    the wheels. Where the two clearly disagree, as after a camera stall, use the
    wheels alone. The camera is taken as level.
    """

    def __init__(self, path, offset=(0.0, 0.0), *, max_shift=0.2, max_turn=10.0):
        rows = np.loadtxt(path, ndmin=2)
        if rows.shape[1] != 4 or len(rows) < 2 or not np.isfinite(rows).all():
            raise ValueError("Expected wheel timestamps, x, y and yaw")
        if not (np.diff(rows[:, 0]) > 0).all():
            raise ValueError("Wheel timestamps must increase")
        self.rows = rows
        self.offset = offset
        self.max_shift, self.max_turn = max_shift, max_turn
        self.pose = None
        self.source = None

    def camera(self, stamp):
        """Return world_from_camera on the floor, or None where odometry is missing."""
        stamps = self.rows[:, 0]
        i = np.searchsorted(stamps, stamp)
        if i == 0 or i == len(stamps) or stamps[i] - stamps[i - 1] > 0.25:
            return None
        weight = (stamp - stamps[i - 1]) / (stamps[i] - stamps[i - 1])
        x, y, yaw = self.rows[i - 1, 1:] + weight * (self.rows[i, 1:] - self.rows[i - 1, 1:])
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pose = np.eye(4)
        pose[:3, :3] = turn @ LEVEL
        pose[:3, 3] = turn @ [*self.offset, 0.0] + [x, y, 0.0]
        return pose

    def update(self, stamp, delta):
        """Return previous_from_current in metres, given the motion of the points."""
        before, self.pose = self.pose, self.camera(stamp)
        self.source = None
        if before is None or self.pose is None:
            return delta
        wheels = np.linalg.solve(before, self.pose)
        if delta is not None:
            scaled = delta.copy()
            length = np.linalg.norm(delta[:3, 3])
            scaled[:3, 3] *= np.linalg.norm(wheels[:3, 3]) / max(length, 1e-6)
            shift = np.linalg.norm(scaled[:3, 3] - wheels[:3, 3])
            cosine = (np.trace(delta[:3, :3].T @ wheels[:3, :3]) - 1) / 2
            turn = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            if shift <= self.max_shift and turn <= self.max_turn:
                self.source = "points"
                return scaled
        self.source = "wheels"
        return wheels
