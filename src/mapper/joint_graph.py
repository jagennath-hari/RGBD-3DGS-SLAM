"""Causal metric pose and depth-scale estimation for a wheeled RGB camera."""

from dataclasses import dataclass

import gtsam as g
import numpy as np
from gtsam.symbol_shorthand import S, X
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


def solve_window(poses, scales, wheels, links):
    """Jointly refine a short pose chain and log scales. Fix its oldest camera."""
    graph, initial = g.NonlinearFactorGraph(), g.Values()
    iso = g.noiseModel.Isotropic.Sigma
    graph.add(g.PriorFactorPose3(X(0), g.Pose3(poses[0]), iso(6, 1e-5)))
    graph.add(g.PriorFactorDouble(S(0), float(scales[0]), iso(1, 0.25)))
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
    params = g.LevenbergMarquardtParams()
    params.setMaxIterations(6)
    answer = g.LevenbergMarquardtOptimizer(graph, initial, params).optimize()
    return (
        [answer.atPose3(X(i)).matrix() for i in range(len(poses))],
        [answer.atDouble(S(i)) for i in range(len(poses))],
    )


@dataclass
class View:
    wheel: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: tuple
    pose: np.ndarray
    log_scale: float


class JointGraph:
    """Keep motion-spaced anchors and solve against the incoming frame before raster tracking."""

    def __init__(self, wheels, matcher, near_plane):
        self.wheels, self.matcher, self.near_plane = wheels, matcher, near_plane
        self.views = []
        self.links = []
        self.stamp = self.last_wheel = None
        self.scale = 1.0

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
            self.views.clear()
            self.links.clear()
        if not self.views:
            if previous is None:
                previous = np.eye(4)
            seed = previous @ delta if delta is not None else previous
            if wheel is not None:
                self.views.append(View(wheel, rgb, depth, intrinsics, seed, np.log(self.scale)))
            return None, "visual" if delta is not None else None, 0

        # Prefer a 25 cm baseline over adjacent frames with ill-conditioned translation.
        shifts = np.array([np.linalg.norm(v.wheel[:3, 3] - wheel[:3, 3]) for v in self.views])
        prev = self.views[-1]
        step = inverse(prev.wheel) @ wheel
        pose = prev.pose @ step
        current = View(wheel, rgb, depth, intrinsics, pose, np.log(self.scale))
        nodes = self.views + [current]
        links = self.links.copy()
        support = 0
        if shifts.max() >= 0.15:
            i = int(np.argmin(np.where(shifts >= 0.15, abs(shifts - 0.25), np.inf)))
            anchor = self.views[i]
            measured, count, change = self._measure(anchor, rgb, depth, intrinsics)
            if measured is not None:
                expected = inverse(anchor.wheel) @ wheel
                length = np.linalg.norm(measured[:3, 3])
                turn = Rotation.from_matrix(expected[:3, :3].T @ measured[:3, :3]).magnitude()
                # Check direction independently of the scale being estimated.
                if length >= 0.02 and shifts[i] >= 0.15 and turn < np.deg2rad(10):
                    cosine = expected[:3, 3] @ measured[:3, 3] / (length * shifts[i])
                    if cosine > 0.8 and 0.4 < shifts[i] / length < 3:
                        links.append((i, len(self.views), measured, min(1.0, count / 150), change))
                        support = count

        retain = shifts[-1] >= 0.08 or Rotation.from_matrix(step[:3, :3]).magnitude() >= 0.12
        if support:
            poses, logs = solve_window(
                [v.pose for v in nodes],
                [v.log_scale for v in nodes],
                [v.wheel for v in nodes],
                links,
            )
            # Keep the oldest prior fixed. A transient solve must never become a
            # second observation of the same image in the next frame.
            if retain:
                for node, corrected, scale in zip(nodes[1:], poses[1:], logs[1:]):
                    node.pose, node.log_scale = corrected, scale
            current.pose, current.log_scale = poses[-1], logs[-1]
            self.scale = float(np.exp(current.log_scale))
        # Only keep independent baselines. A stationary camera cannot measure scale.
        if retain:
            self.views, self.links = nodes, links
            if len(self.views) > 10:
                self.views.pop(0)
                self.links = [(i - 1, j - 1, *data) for i, j, *data in links if i > 0]
        return current.pose, "points" if support else "wheels", support
