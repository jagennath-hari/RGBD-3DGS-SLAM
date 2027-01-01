"""Fuse metric planar wheel odometry with camera-frame PnP measurements."""

from collections import deque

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

    def gap(self, before, after):
        """Whether odometry is missing somewhere between two timestamps."""
        return bool(np.any((before < self.gaps) & (self.gaps <= after)))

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
        if before is None or self.pose is None or self.gap(previous, stamp):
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


class WheelDepth:
    """Metres per predicted unit for each image, measured on that image.

    PnP from the current depth back to an earlier view gives their distance in the
    units of the current depth. The wheels give it in metres. The ratio is the scale
    of this image, so the correction does not lag behind the network.
    """

    BASELINE = 0.15  # metres. Shorter steps measure PnP noise rather than scale.
    SPREAD, MEMORY = 0.2, 2.5  # size (log) and duration (s) of the deviations
    DRIFT = 0.0005  # variance (log) the scene level gains per second

    def __init__(self, wheels, matcher, near_plane):
        self.wheels, self.matcher, self.near_plane = wheels, matcher, near_plane
        # Log scale: a constant level for this scene plus a deviation that fades.
        self.state, self.covariance = np.zeros(2), np.diag([0.3**2, self.SPREAD**2])
        self.stamp = None
        # Short back-and-forth motion can exceed the sample spacing forever
        # without reaching a PnP baseline. Bound retained 640x480 RGB to 14 MiB.
        self.views = deque(maxlen=16)

    def update(self, stamp, rgb, depth, intrinsics):
        if self.stamp is not None:
            keep = np.exp((self.stamp - stamp) / self.MEMORY)
            self.state[1] *= keep
            self.covariance *= np.outer([1, keep], [1, keep])
            self.covariance[1, 1] += self.SPREAD**2 * (1 - keep**2)
            # Keep the scene level open to a lasting change after a long stable stretch.
            self.covariance[0, 0] += self.DRIFT * (stamp - self.stamp)
            if self.wheels.gap(self.stamp, stamp):
                self.views.clear()
        self.stamp = stamp
        camera = self.wheels.camera(stamp)
        if camera is None:
            self.views.clear()
            return np.exp(self.state.sum())
        # Keep the latest view at least one baseline away, and everything after it.
        distances = [np.linalg.norm(camera[:3, 3] - view[:3, 3]) for view, _ in self.views]
        far = [i for i, distance in enumerate(distances) if distance >= self.BASELINE]
        for _ in range(far[-1] if far else 0):
            self.views.popleft()
        if far:
            length = self._length(self.views[0][1], rgb, depth, intrinsics)
            self._observe(distances[far[-1]], length)
        # A robot at rest would otherwise fill the memory with the same view.
        if not distances or distances[-1] >= 0.03:
            self.views.append((camera, rgb))
        return np.exp(self.state.sum())

    def _length(self, old_rgb, rgb, depth, intrinsics):
        # OpenCV is a runtime dependency. Wheel fusion alone does not need it.
        from orb_pnp import solve_motion

        old, new = self.matcher(old_rgb, rgb)
        x, y = np.rint(new).astype(int).T
        z = depth[y, x]
        valid = np.isfinite(z) & (z > self.near_plane)
        fx, fy, cx, cy = intrinsics
        rays = (new[valid] - [cx, cy]) / [fx, fy]
        points = np.column_stack((rays * z[valid, None], z[valid]))
        motion, _ = solve_motion(points, old[valid], intrinsics, fewest=40, ratio=0.1, trials=300)
        return 0.0 if motion is None else np.linalg.norm(motion[:3, 3])

    def _observe(self, distance, length):
        if not np.isfinite(length) or length < 0.02:
            return
        measurement = np.log(distance / length)
        residual = measurement - self.state.sum()
        # A succession of short PnP estimates can each pass the innovation
        # test while driving the scale far from the long-term scene estimate.
        scene_sigma = np.sqrt(self.covariance[0, 0] + self.SPREAD**2)
        if abs(residual) > 0.7 or abs(measurement - self.state[0]) > 3 * scene_sigma:
            return
        # Split the baseline noise budget equally between the two lengths
        # and propagate through log(distance) - log(length). Short PnP
        # translations now receive less weight even with a long wheel baseline.
        noise = 0.05**2 + 0.5 * 0.016**2 * (distance**-2 + length**-2)
        gain = self.covariance.sum(1) / (self.covariance.sum() + noise)
        self.state += gain * residual
        self.covariance -= np.outer(gain, self.covariance.sum(0))
