"""Causal metric pose and depth-scale estimation for a wheeled RGB camera."""

from collections import deque
from dataclasses import dataclass
from math import cos, sin

import gtsam as g
import numpy as np
from gtsam.symbol_shorthand import B, E, S, X
from scipy.spatial.transform import Rotation

from pose_graph import inverse, skew
from wheels import MAX_GAP


def visual_error(a, b, s, measured):
    """Residual for anchor_from_current, with translation in current depth units.

    GTSAM retracts Pose3 on the right, with tangent coordinates (rotation, translation).
    The scale variable is the log of metres per raw predicted depth unit.
    """
    relative = a.between(b)
    r, t = relative.rotation().matrix(), relative.translation()
    turn = Rotation.from_matrix(measured[:3, :3].T @ r).as_rotvec()
    angle = np.linalg.norm(turn)
    w = skew(turn)
    # Inverse right Jacobian of the SO(3) logarithm.
    coeff = (1 - 0.5 * angle / np.tan(0.5 * angle)) / angle**2 if angle > 1e-4 else 1 / 12
    jr = np.eye(3) + 0.5 * w + coeff * (w @ w)
    scaled = np.exp(s) * measured[:3, 3]
    ja, jb = np.zeros((6, 6)), np.zeros((6, 6))
    ja[:3, :3], jb[:3, :3] = -jr @ r.T, jr
    ja[3:, :3], ja[3:, 3:], jb[3:, 3:] = skew(t), -np.eye(3), r
    js = np.zeros((6, 1))
    js[3:, 0] = -scaled
    return np.concatenate((turn, t - scaled)), ja, jb, js


def _visual_factor(i, j, measured, support):
    def error(_, values, jacobians):
        residual, ja, jb, js = visual_error(
            values.atPose3(X(i)), values.atPose3(X(j)), values.atDouble(S(j)), measured
        )
        if jacobians is not None:
            jacobians[0], jacobians[1], jacobians[2] = ja, jb, js
        return residual

    sigma = np.array([0.012] * 3 + [0.025] * 3) / np.sqrt(max(0.1, support))
    noise = g.noiseModel.Robust.Create(
        g.noiseModel.mEstimator.Cauchy.Create(3.0), g.noiseModel.Diagonal.Sigmas(sigma)
    )
    return g.CustomFactor(noise, [X(i), X(j), S(j)], error)


def depth_change(measured, points, pixels, anchor_depth, near_plane):
    """Estimate log(s_current / s_anchor) on PnP inliers in the anchor's camera."""
    x, y = np.rint(pixels).astype(int).T
    z = anchor_depth[y, x]
    projected = points @ measured[2, :3] + measured[2, 3]
    valid = np.isfinite(z) & (z > near_plane) & (projected > near_plane)
    if valid.sum() < 30:
        return None
    ratios = np.log(z[valid] / projected[valid])
    center = np.median(ratios)
    spread = 1.4826 * np.median(abs(ratios - center))
    if spread > 0.2:
        return None
    return float(center), max(0.05, float(spread))


# The map starts in the first optical frame. A level camera sees down along +Y.
DOWN = np.array([0.0, 9.81, 0.0])


def mounting(angles):
    """Camera from level camera, Rz(roll) Rx(pitch), and its left angular derivatives."""
    pitch, roll = angles
    c, s, a, b = cos(pitch), sin(pitch), cos(roll), sin(roll)
    rotation = np.array([[a, -b * c, b * s], [b, a * c, -a * s], [0, s, c]])
    return rotation, np.array([[a, 0], [b, 0], [0, 1]])


def camera_step(step, rotation):
    """Change the basis of a wheel step after applying the camera lever arm."""
    corrected = np.eye(4)
    corrected[:3, :3] = rotation @ step[:3, :3] @ rotation.T
    corrected[:3, 3] = rotation @ step[:3, 3]
    return corrected


class MountFit:
    """Keep a bounded set of measured turn axes independent of the fitted bias."""

    def __init__(self):
        self.axes = deque(maxlen=96)
        self.angles = np.zeros(2)
        self.prior = None

    def observe(self, axis):
        if axis is None or not np.isfinite(axis).all() or axis[1] < cos(np.deg2rad(30)):
            return
        self.axes.append(axis)
        if len(self.axes) < 5:
            return
        center = np.median(self.axes, axis=0)
        center /= np.linalg.norm(center)
        # Require agreement across distinct turns before abandoning the level model.
        deviations = np.linalg.norm(self.axes - center, axis=1)
        spread = np.median(deviations)
        # A bare majority (three of the first five) can have zero median
        # deviation while the other measurements point elsewhere.
        if spread > 0.08 or np.count_nonzero(deviations <= 0.16) < 5:
            return
        x, y, z = center
        mean = np.array([np.arctan2(z, np.hypot(x, y)), np.arctan2(-x, y)])
        self.prior = mean, max(0.008, spread / np.sqrt(len(self.axes)))
        self.angles = mean


def wheel_error(a, b, step, angles):
    rotation, axes = mounting(angles)
    measured = camera_step(step, rotation)
    residual, ja, jb, _ = visual_error(a, b, 0.0, measured)
    # A left perturbation of the mount changes both sides of C R C^T.
    relative = a.rotation().matrix().T @ b.rotation().matrix()
    jr = jb[:3, :3] @ relative.T @ (measured[:3, :3] - np.eye(3))
    je = np.vstack((jr, skew(measured[:3, 3]))) @ axes
    return residual, ja, jb, je


def _wheel_factor(k, step, sigma, mean):
    def error(_, values, jacobians):
        residual, ja, jb, je = wheel_error(
            values.atPose3(X(k - 1)), values.atPose3(X(k)), step, values.atPoint2(E(0))
        )
        if jacobians is not None:
            jacobians[0], jacobians[1], jacobians[2] = ja, jb, je
        return residual

    # Wheel uncertainty is specified in the level frame.
    rotation, _ = mounting(mean)
    basis = np.kron(np.eye(2), rotation)
    noise = g.noiseModel.Gaussian.Covariance((basis * sigma**2) @ basis.T)
    return g.CustomFactor(noise, [X(k - 1), X(k), E(0)], error)


def gravity_error(pose, bias, measured, down=DOWN):
    predicted = pose.rotation().unrotate(down)
    # Right perturbation of world_from_camera, with no constraint on translation.
    jacobian = np.column_stack((skew(predicted), np.zeros((3, 3))))
    return predicted + bias - measured, jacobian, np.eye(3)


def _gravity_factor(k, measured, sigma, calibrate, world_rotation=None):
    world = np.eye(3) if world_rotation is None else world_rotation

    def error(_, values, jacobians):
        pose = values.atPose3(X(k))
        down = world @ DOWN
        if calibrate:
            rotation, axes = mounting(values.atPoint2(E(0)))
            down = world @ rotation @ DOWN
        residual, jp, jb = gravity_error(pose, values.atPoint3(B(0)), measured, down)
        if jacobians is not None:
            jacobians[0], jacobians[1] = jp, jb
            if calibrate:
                jacobians[2] = -pose.rotation().matrix().T @ skew(down) @ world @ axes
        return residual

    noise = g.noiseModel.Robust.Create(
        g.noiseModel.mEstimator.Huber.Create(1.5), g.noiseModel.Isotropic.Sigma(3, sigma)
    )
    return g.CustomFactor(noise, [X(k), B(0)] + ([E(0)] if calibrate else []), error)


def solve_window(poses, scales, wheels, links, *, gravity=(), mount=None, world_rotation=None):
    """Jointly refine a short pose chain and log scales. Fix its oldest camera."""
    graph, initial = g.NonlinearFactorGraph(), g.Values()
    iso = g.noiseModel.Isotropic.Sigma
    graph.add(g.PriorFactorPose3(X(0), g.Pose3(poses[0]), iso(6, 1e-5)))
    graph.add(g.PriorFactorDouble(S(0), float(scales[0]), iso(1, 0.25)))
    calibrate = mount is not None and mount.prior is not None
    if calibrate:
        mean, uncertainty = mount.prior
        initial.insert(E(0), mount.angles)
        graph.add(g.PriorFactorPoint2(E(0), mean, iso(2, uncertainty)))
    for k, (pose, scale) in enumerate(zip(poses, scales)):
        initial.insert(X(k), g.Pose3(pose))
        initial.insert(S(k), float(scale))
        if k:
            step = inverse(wheels[k - 1]) @ wheels[k]
            # Wheel yaw and horizontal displacement in OpenCV camera axes.
            # Pitch, roll and vertical translation get soft level-ground priors.
            distance = np.linalg.norm(step[:3, 3])
            sigma = np.array([0.004, 0.009, 0.004, 0.004, 0.009, 0.004])
            sigma *= np.sqrt(max(0.2, distance / 0.1))
            if calibrate:
                graph.add(_wheel_factor(k, step, sigma, mean))
            else:
                graph.add(
                    g.BetweenFactorPose3(
                        X(k - 1), X(k), g.Pose3(step), g.noiseModel.Diagonal.Sigmas(sigma)
                    )
                )
            graph.add(g.BetweenFactorDouble(S(k - 1), S(k), 0.0, iso(1, 0.16)))
    for i, j, measured, support, change in links:
        graph.add(_visual_factor(i, j, measured, support))
        if change is not None:
            offset, sigma = change
            noise = g.noiseModel.Robust.Create(
                g.noiseModel.mEstimator.Huber.Create(1.5), iso(1, sigma)
            )
            graph.add(g.BetweenFactorDouble(S(i), S(j), offset, noise))
    if gravity:
        # The fixed first pose and wheel chain already anchor the shared
        # offset. A repeated zero-bias prior trades sensor offset for tilt
        # each time the window advances, even on a perfectly flat drive.
        down = mounting(mount.angles)[0] @ DOWN if calibrate else DOWN
        if world_rotation is not None:
            down = world_rotation @ down
        offsets = [a - poses[k][:3, :3].T @ down for k, a, _ in gravity]
        initial.insert(B(0), np.median(offsets, axis=0))
        for k, measured, sigma in gravity:
            graph.add(_gravity_factor(k, measured, sigma, calibrate, world_rotation))
    params = g.LevenbergMarquardtParams()
    params.setMaxIterations(6)
    answer = g.LevenbergMarquardtOptimizer(graph, initial, params).optimize()
    if calibrate:
        mount.angles = answer.atPoint2(E(0))
    return (
        [answer.atPose3(X(i)).matrix() for i in range(len(poses))],
        [answer.atDouble(S(i)) for i in range(len(poses))],
        answer.atPoint3(B(0)) if gravity else None,
    )


@dataclass
class View:
    wheel: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: tuple
    pose: np.ndarray
    log_scale: float
    gravity: tuple | None = None


class JointGraph:
    """Keep motion-spaced anchors and solve against the incoming frame before raster tracking."""

    def __init__(self, wheels, matcher, near_plane, *, accelerometer=None, wheel_tilt=None):
        self.wheels, self.matcher, self.near_plane = wheels, matcher, near_plane
        self.accelerometer = accelerometer
        self.mount = None
        if wheel_tilt == "auto":
            from wheel_tilt import TurnSampler

            self.turns = TurnSampler()
            self.mount = MountFit()
        self.bias = np.zeros(3)
        self.gravity_count = 0
        self.gravity_sigma = None
        self.views = []
        self.links = []
        self.stamp = self.last_wheel = self.keyframe_wheel = None
        self.world_rotation = np.eye(3)
        self.scale = 1.0

    def keyframe_measurement(self):
        """Consume raw wheel motion between keyframes, without local pose estimates."""
        previous, self.keyframe_wheel = self.keyframe_wheel, self.last_wheel
        if previous is None or self.last_wheel is None:
            return None
        step = inverse(previous) @ self.last_wheel
        if self.mount is not None:
            step = camera_step(step, mounting(self.mount.angles)[0])
        return step

    def tilt_stats(self):
        return dict(
            wheel_down=mounting(self.mount.angles)[0][:, 1].tolist(),
            wheel_tilt_samples=len(self.mount.axes),
            wheel_tilt_active=self.mount.prior is not None,
        )

    def gravity_stats(self):
        return dict(
            gravity_used=self.gravity_sigma is not None,
            gravity_sigma=self.gravity_sigma,
            gravity_factors=self.gravity_count,
            accelerometer_bias=self.bias.tolist(),
        )

    def _gravity(self, stamp, wheel):
        if self.accelerometer is None or wheel is None:
            return None
        sample = self.accelerometer.sample(stamp)
        if sample is None:
            return None
        # A horizontal acceleration can look like tilt even at a plausible
        # total magnitude. Estimate it from wheel positions in the same frame.
        dt = 0.2
        mid, start = self.wheels.camera(stamp - dt), self.wheels.camera(stamp - 2 * dt)
        if mid is None or start is None or self.wheels.gap(stamp - 2 * dt, stamp):
            return sample
        acceleration = np.linalg.norm(wheel[:3, 3] - 2 * mid[:3, 3] + start[:3, 3]) / dt**2
        if acceleration > 1.0:
            return None
        measured, sigma = sample
        return measured, float(np.hypot(sigma, acceleration))

    def _measure(self, anchor, rgb, depth, intrinsics):
        from orb_pnp import solve_motion

        old, new = self.matcher(anchor.rgb, rgb)
        x, y = np.rint(new).astype(int).T
        z = depth[y, x]
        valid = np.isfinite(z) & (z > self.near_plane)
        rays = (new[valid] - intrinsics[2:]) / intrinsics[:2]
        points = np.column_stack((rays * z[valid, None], z[valid]))
        # The 3D points are in the incoming camera. PnP returns current_from_anchor.
        rows = []
        motion, count = solve_motion(
            points,
            old[valid],
            anchor.intrinsics,
            fewest=40,
            ratio=0.1,
            trials=300,
            inlier_rows=rows,
        )
        if motion is None:
            return None, 0, None
        measured = inverse(motion)
        change = depth_change(
            measured, points[rows], old[valid][rows], anchor.depth, self.near_plane
        )
        return measured, count, change

    def update(self, stamp, rgb, depth, intrinsics, previous, delta, inliers):
        """Return world_from_camera prior, motion source and reverse PnP support."""
        wheel = self.wheels.camera(stamp)
        reading = self._gravity(stamp, wheel)
        self.gravity_count = 0
        self.gravity_sigma = None
        gap = self.stamp is not None and self.wheels.gap(self.stamp, stamp)
        last = self.last_wheel
        short_interval = self.stamp is not None and stamp - self.stamp <= MAX_GAP
        self.last_wheel, self.stamp = wheel, stamp
        if (
            last is not None
            and wheel is not None
            and short_interval
            and not gap
            and delta is not None
            and inliers >= 100
        ):
            # Only test for isolated jumps over short intervals. With continuous
            # odometry a long RGB gap can contain substantial real motion.
            distance = np.linalg.norm(wheel[:3, 3] - last[:3, 3])
            if distance > 2 * np.linalg.norm(delta[:3, 3]) + 0.1:
                gap = True
        if gap or wheel is None:
            self.keyframe_wheel = None
            self.views.clear()
            self.links.clear()
            self.bias = np.zeros(3)
            if self.mount is not None:
                self.turns.reset()
        if self.mount is not None and wheel is not None:
            self.mount.observe(self.turns.update(stamp, wheel, rgb, depth, intrinsics))
        if not self.views:
            if previous is None:
                previous = np.eye(4)
            seed = previous @ delta if delta is not None else previous
            if wheel is not None:
                self.views.append(
                    View(wheel, rgb, depth, intrinsics, seed, np.log(self.scale), reading)
                )
            return None, "visual" if delta is not None else None, 0

        # Prefer a 25 cm baseline over adjacent frames with ill-conditioned translation.
        shifts = np.array([np.linalg.norm(v.wheel[:3, 3] - wheel[:3, 3]) for v in self.views])
        prev = self.views[-1]
        step = inverse(prev.wheel) @ wheel
        if self.mount is not None:
            rotation, _ = mounting(self.mount.angles)
            step = camera_step(step, rotation)
        pose = prev.pose @ step
        current = View(wheel, rgb, depth, intrinsics, pose, np.log(self.scale), reading)
        nodes = self.views + [current]
        links = self.links.copy()
        support = 0
        if shifts.max() >= 0.15:
            i = int(np.argmin(np.where(shifts >= 0.15, abs(shifts - 0.25), np.inf)))
            anchor = self.views[i]
            measured, count, change = self._measure(anchor, rgb, depth, intrinsics)
            if measured is not None:
                expected = inverse(anchor.wheel) @ wheel
                if self.mount is not None:
                    expected = camera_step(expected, rotation)
                length = np.linalg.norm(measured[:3, 3])
                turn = Rotation.from_matrix(expected[:3, :3].T @ measured[:3, :3]).magnitude()
                # Check direction independently of the scale being estimated.
                if length >= 0.02 and shifts[i] >= 0.15 and turn < np.deg2rad(10):
                    cosine = expected[:3, 3] @ measured[:3, 3] / (length * shifts[i])
                    if cosine > 0.8 and 0.4 < shifts[i] / length < 3:
                        links.append((i, len(self.views), measured, min(1.0, count / 150), change))
                        support = count

        retain = shifts[-1] >= 0.08 or Rotation.from_matrix(step[:3, :3]).magnitude() >= 0.12
        gravity = [(i, *v.gravity) for i, v in enumerate(nodes) if v.gravity is not None]
        if len(gravity) < 2:
            gravity = []
        # A pure turn can calibrate the mount before any translation is
        # available for depth scale. Refit retained poses in that case too.
        fit_turn = retain and self.mount is not None and self.mount.prior is not None
        if support or (gravity and reading is not None) or fit_turn:
            poses, logs, bias = solve_window(
                [v.pose for v in nodes],
                [v.log_scale for v in nodes],
                [v.wheel for v in nodes],
                links,
                gravity=gravity,
                mount=self.mount,
                world_rotation=self.world_rotation,
            )
            if bias is not None:
                self.bias = bias
                self.gravity_count = len(gravity)
                self.gravity_sigma = reading[1] if reading is not None else None
            # Keep the oldest prior fixed. A transient solve must never become a
            # second observation of the same image in the next frame.
            if retain:
                for node, corrected, scale in zip(nodes[1:], poses[1:], logs[1:]):
                    node.pose = corrected
                    if support:
                        node.log_scale = scale
            current.pose = poses[-1]
            if support:
                current.log_scale = logs[-1]
                self.scale = float(np.exp(current.log_scale))
        # Only keep independent baselines. A stationary camera cannot measure scale.
        if retain:
            self.views, self.links = nodes, links
            if len(self.views) > 10:
                self.views.pop(0)
                self.links = [(i - 1, j - 1, *data) for i, j, *data in links if i > 0]
        return current.pose, "points" if support else "wheels", support
