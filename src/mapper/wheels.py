"""Fuse metric planar wheel odometry with camera-frame PnP measurements."""

import numpy as np

from pose_graph import optimize, wheel_edges

# OpenCV camera axes (right, down, forward) in a base with x forward and y left.
LEVEL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
MAX_GAP = 0.25  # seconds between wheel samples


class VisualScale:
    """Scalar Kalman filter on log(metres per visual unit), with random-walk drift."""

    def __init__(self):
        self.mean = 0.0
        self.variance = 0.5**2

    def predict(self, dt):
        self.variance = min(0.5**2, self.variance + 0.05**2 * dt)
        return np.exp(self.mean)

    def observe(self, distance, length, support):
        # Small displacements are dominated by quantization and PnP noise.
        if min(distance, length) < 0.02:
            return
        noise = (0.1**2 + (0.005 / distance) ** 2) / support
        residual = np.log(distance / length) - self.mean
        if abs(residual) > 3 * np.sqrt(self.variance + noise):
            return
        gain = self.variance / (self.variance + noise)
        self.mean += gain * residual
        self.variance *= 1 - gain


class WheelOdometry:
    """Camera motion from a level, forward-facing camera on a wheeled base."""

    def __init__(self, path, offset=(0.0, 0.0), *, mode="graph", max_shift=0.2, max_turn=10.0):
        rows = np.loadtxt(path, ndmin=2)
        if rows.shape[1] != 4 or len(rows) < 2 or not np.isfinite(rows).all():
            raise ValueError("Expected wheel timestamps, x, y and yaw")
        dt = np.diff(rows[:, 0])
        if not (dt > 0).all():
            raise ValueError("Wheel timestamps must increase")
        if mode not in ("graph", "filter", "scale"):
            raise ValueError("Unknown wheel fusion mode")
        rows[:, 3] = np.unwrap(rows[:, 3])
        self.rows = rows
        self.gaps = rows[1:, 0][dt > MAX_GAP]
        self.mode = mode
        self.offset = offset
        self.max_shift, self.max_turn = max_shift, max_turn
        self.pose = self.stamp = self.source = None
        self.scale = VisualScale()
        self.wheel_chain = self.visual_chain = None

    def camera(self, stamp):
        """Return world_from_camera on the floor, or None where odometry is missing."""
        stamps = self.rows[:, 0]
        i = np.searchsorted(stamps, stamp)
        if i == len(stamps):
            return None
        if stamps[i] == stamp:
            x, y, yaw = self.rows[i, 1:]
        else:
            if i == 0 or stamps[i] - stamps[i - 1] > MAX_GAP:
                return None
            weight = (stamp - stamps[i - 1]) / (stamps[i] - stamps[i - 1])
            x, y, yaw = self.rows[i - 1, 1:] + weight * (self.rows[i, 1:] - self.rows[i - 1, 1:])
        c, s = np.cos(yaw), np.sin(yaw)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pose = np.eye(4)
        pose[:3, :3] = turn @ LEVEL
        pose[:3, 3] = turn @ [*self.offset, 0.0] + [x, y, 0.0]
        return pose

    def keyframe_measurements(self):
        """Consume independent sensor chains. Never use a fused step as a second observation."""
        wheel, visual = self.wheel_chain, self.visual_chain
        self.wheel_chain, self.visual_chain = np.eye(4), np.eye(4)
        if wheel is None or self.mode != "graph":
            return None
        return wheel, visual

    def update(self, stamp, delta, *, inliers=100):
        """Return previous_from_current. A gap invalidates the entire keyframe wheel edge."""
        before, previous = self.pose, self.stamp
        self.pose, self.stamp = self.camera(stamp), stamp
        self.source = None
        if (
            before is None
            or self.pose is None
            or np.any((previous < self.gaps) & (self.gaps <= stamp))
        ):
            self.wheel_chain = self.visual_chain = None
            self.scale = VisualScale()
            return delta
        wheel = np.linalg.solve(before, self.pose)
        result = self._fuse(wheel, delta, inliers, stamp - previous)
        if self.source == "visual":
            self.wheel_chain = None
        if self.wheel_chain is not None:
            self.wheel_chain = self.wheel_chain @ wheel
        if self.source == "wheels":
            self.visual_chain = None
        elif self.visual_chain is not None:
            self.visual_chain = self.visual_chain @ delta
        return result

    def _fuse(self, wheel, delta, inliers, dt):
        self.source = "wheels"
        scale = self.scale.predict(dt)
        if delta is None:
            return wheel
        length = np.linalg.norm(delta[:3, 3])
        distance = np.linalg.norm(wheel[:3, 3])
        if length < 1e-6 and distance > 1e-6:
            return wheel
        matched = delta.copy()
        matched[:3, 3] *= distance / max(length, 1e-6)
        shift = np.linalg.norm(matched[:3, 3] - wheel[:3, 3])
        cosine = (np.trace(delta[:3, :3].T @ wheel[:3, :3]) - 1) / 2
        turn = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        if shift > self.max_shift or turn > self.max_turn:
            return wheel
        self.source = "points"
        if self.mode == "scale":
            return matched

        visual = delta.copy()
        visual[:3, 3] *= scale
        support = np.clip(inliers / 100, 0.15, 1.0)
        # Reject an isolated encoder jump only with a stable scale and strong image evidence.
        predicted = length * scale
        if inliers >= 100 and self.scale.variance < 0.02 and distance > 2 * predicted + 0.1:
            self.source = "visual"
            return visual
        prior_variance = self.scale.variance
        self.scale.observe(distance, length, support)
        if distance < 1e-6:
            visual[:3, 3] = 0.0
        if self.mode == "filter":
            # Fuse translation using the scale predicted *before* this wheel reading.
            # Keep the visual orientation, which is insensitive to depth scale.
            variance = (0.01**2 + (0.1 * predicted) ** 2) / support
            variance += predicted**2 * prior_variance
            wheel_variance = 0.003**2 + (0.03 * distance) ** 2
            gain = variance / (variance + wheel_variance)
            visual[:3, 3] += gain * (wheel[:3, 3] - visual[:3, 3])
            return visual

        # Anchor the previous camera. Reuse the same robust factors as loop closure.
        edges = wheel_edges(0, 1, wheel, visual, support=support)
        return optimize([np.eye(4), wheel], edges, iterations=4)[1]
