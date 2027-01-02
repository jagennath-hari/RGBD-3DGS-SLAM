"""Incremental Pose3 graph for raw odometry, frozen RGB-D measurements and revisits."""

import gtsam as g
import numpy as np
from gtsam.symbol_shorthand import X
from scipy.spatial.transform import Rotation

from pose_graph import inverse, skew

# Pose3 right increments are [rotation in radians, translation in metres].
_RENDER_SIGMA = np.repeat([0.01, 0.02], 3)
_LOOP_SIGMA = np.repeat([0.02, 0.04], 3)


def _render_system(h, gradient):
    """Compress the render normal equations in dimensionless pose coordinates."""
    h, gradient = np.asarray(h), np.asarray(gradient)
    if h.shape != (6, 6) or gradient.shape != (6,):
        return None
    if not np.isfinite(h).all() or not np.isfinite(gradient).all():
        return None
    scaled = _RENDER_SIGMA[:, None] * ((h + h.T) * 0.5) * _RENDER_SIGMA
    info, axes = np.linalg.eigh(scaled)
    # Degenerate images should provide no information in the null space.
    threshold = max(1e-5, info[-1] * 1e-6)
    if info[0] < -threshold or info[-1] <= threshold:
        return None
    keep = info > threshold
    projections = axes[:, keep].T
    displacement = -(projections @ (_RENDER_SIGMA * gradient)) / info[keep]
    # The map and the tracker see correlated pixels. Cap confidence and
    # restrict the step to the neighbourhood of the frozen rasterization.
    displacement *= min(1.0, 2.0 / max(1e-12, np.linalg.norm(displacement)))
    root = np.sqrt(np.minimum(info[keep], 1.0))
    return root[:, None] * projections / _RENDER_SIGMA, root * displacement


def _render_factor(i, j, reference, a, b):
    """Anchor frozen image evidence to its map frame so it can move with a loop."""

    def error(_, values, jacobians):
        step = values.atPose3(X(i)).between(values.atPose3(X(j)))
        residual = reference.between(step)
        if jacobians is not None:
            right = a @ g.Pose3.LogmapDerivative(residual)
            jacobians[0] = -right @ step.inverse().AdjointMap()
            jacobians[1] = right
        return a @ g.Pose3.Logmap(residual) - b

    noise = g.noiseModel.Robust.Create(
        g.noiseModel.mEstimator.Huber.Create(2.5), g.noiseModel.Unit.Create(len(b))
    )
    return g.CustomFactor(noise, [X(i), X(j)], error)


def _valid(step):
    return (
        step is not None
        and np.shape(step) == (4, 4)
        and np.isfinite(step).all()
        and np.allclose(step[3], [0, 0, 0, 1])
        and np.allclose(step[:3, :3].T @ step[:3, :3], np.eye(3), atol=1e-4)
        and np.linalg.det(step[:3, :3]) > 0
    )


def _odometry(step, *, wheel, uncertain):
    """Approximate sensor standard deviations over the actual keyframe interval."""
    distance = np.linalg.norm(step[:3, 3])
    angle = np.linalg.norm(g.Rot3.Logmap(g.Rot3(step[:3, :3])))
    if wheel:
        # Encoders constrain yaw and translation on the floor. Camera
        # pitch, roll and height are only weakly constrained by this model.
        travel = np.sqrt(1 + distance / 0.25 + angle / 0.35)
        return np.array([0.05, 0.015, 0.05, 0.012, 0.06, 0.012]) * travel
    sigma = np.repeat([0.01 + 0.02 * angle, 0.02 + 0.12 * distance], 3)
    return sigma * (3.0 if uncertain else 1.0)


def _between(i, j, step, sigma, *, loop=False):
    estimator = g.noiseModel.mEstimator
    kernel = estimator.Cauchy.Create(4.0) if loop else estimator.Huber.Create(2.5)
    noise = g.noiseModel.Robust.Create(kernel, g.noiseModel.Diagonal.Sigmas(sigma))
    return g.BetweenFactorPose3(X(i), X(j), g.Pose3(step), noise)


def _track_factor(i, k, offset, xyz, target, focal):
    """Anchor landmarks to the newest camera with one log-depth per ray."""
    n = len(xyz)
    key = g.symbol("d", k)

    def error(_, values, jacobians):
        step = values.atPose3(X(i)).between(values.atPose3(X(k))).matrix()
        q = xyz * np.exp(values.atVector(key)[:, None])
        p = q @ step[:3, :3].T + step[:3, 3]
        # Convert the iSAM anchor to the camera after local bundle adjustment.
        camera = p @ offset[:3, :3].T + offset[:3, 3]
        valid = camera[:, 2] > 0.1
        z = camera[:, 2:].clip(min=0.1)
        uv = camera[:, :2] / z
        if jacobians is not None:
            proj = np.broadcast_to(np.eye(2, 3), (n, 2, 3)).copy()
            proj[:, :, 2] = -uv
            proj *= focal[None, :, None] / z[:, :, None]
            proj[~valid] = 0
            left = proj @ offset[:3, :3]
            right = left @ step[:3, :3]
            jacobians[0] = np.concatenate((left @ skew(p), -left), axis=2).reshape(-1, 6)
            jacobians[1] = np.concatenate((-right @ skew(q), right), axis=2).reshape(-1, 6)
            jacobians[2] = (
                np.einsum("nij,nj->ni", right, q)[:, :, None] * np.eye(n)[:, None]
            ).reshape(-1, n)
        return np.where(valid[:, None], (uv - target) * focal, 0).ravel()

    # The same XFeat tracks inform odometry. Downweight these correlated
    # constraints, with a robust loss on the whole track group.
    noise = g.noiseModel.Robust.Create(
        g.noiseModel.mEstimator.Huber.Create(2.5), g.noiseModel.Isotropic.Sigma(2 * n, 6.0)
    )
    return g.CustomFactor(noise, [X(i), X(k), key], error)


def _add_tracks(graph, initial, k, poses, previous, tracks):
    from depth_refine import triangulate_tracks

    points, cameras = tracks
    ids, _, confidence = triangulate_tracks(points, cameras, poses[-3:])
    if len(ids) < 12:
        return 0
    # Take the most reliable ray per normalized-image cell.
    normalized = points[2, ids, :2] / points[2, ids, 2:]
    order = np.argsort(-confidence)
    _, first = np.unique(np.floor(normalized[order] * 6), axis=0, return_index=True)
    if len(first) < 6:
        return 0
    rows = ids[order[np.sort(first)[:12]]]
    n = len(rows)
    key = g.symbol("d", k)
    anchor = np.zeros(n)
    initial.insert(key, anchor)
    graph.add(g.PriorFactorVector(key, anchor, g.noiseModel.Isotropic.Sigma(n, 0.08)))
    for j, i in enumerate((k - 2, k - 1)):
        offset = inverse(poses[i]) @ previous[i]
        target = points[j, rows, :2] / points[j, rows, 2:]
        graph.add(_track_factor(i, k, offset, points[2, rows], target, cameras[j, :2]))
    return n


class KeyframeGraph:
    """Add each keyframe and its factors once. Only return *new* world corrections."""

    def __init__(self):
        params = g.ISAM2Params()
        params.relinearizeSkip = 1
        params.setRelinearizeThreshold(0.01)
        self.isam = g.ISAM2(params)
        self.previous = np.empty((0, 4, 4))
        self.accepted_loops = []

    def update(
        self,
        poses,
        measurements,
        loops,
        render,
        uncertain,
        *,
        validate=None,
        loop_validator=None,
        tracks=None,
    ):
        self.accepted_loops = []
        poses = np.asarray(poses, dtype=float)
        k = len(self.previous)
        if poses.shape != (k + 1, 4, 4) or not _valid(poses[-1]):
            raise ValueError("Expected one new keyframe with a valid world_from_camera pose")
        # The mapper writes float32 poses. Reproject before using R.T as
        # an inverse, or repeated world corrections amplify roundoff.
        poses = poses.copy()
        poses[:, :3, :3] = Rotation.from_matrix(poses[:, :3, :3]).as_matrix()
        stats = dict(isam_loops=0, isam_render_rank=0, isam_wheel=False, isam_visual=False)
        graph, initial = g.NonlinearFactorGraph(), g.Values()
        initial.insert(X(k), g.Pose3(poses[k]))
        # A local bundle adjustment may have moved previous map cameras. Use
        # their current frames to express the new relative measurements,
        # without pulling the old cameras back to stale iSAM estimates.
        before = np.concatenate((self.previous, poses[k:]))
        if k == 0:
            graph.add(
                g.PriorFactorPose3(X(k), g.Pose3(poses[k]), g.noiseModel.Isotropic.Sigma(6, 1e-5))
            )
        else:
            offset = inverse(self.previous[k - 1]) @ poses[k - 1]
            tracked = inverse(poses[k - 1]) @ poses[k]
            for kind, step in zip(("wheel", "visual"), measurements or (None, None)):
                if not _valid(step):
                    continue
                sigma = _odometry(step, wheel=kind == "wheel", uncertain=uncertain)
                error = g.Pose3.Logmap(g.Pose3(inverse(tracked) @ step))
                if np.linalg.norm(error[:3]) > 0.35 or np.linalg.norm(error[3:]) > 0.25:
                    continue
                graph.add(_between(k - 1, k, offset @ step, sigma))
                stats["isam_" + kind] = True
            if graph.size() == 0:
                # Keep the chain connected across sensor outages, even if
                # the raster is empty or has unobservable directions.
                sigma = _RENDER_SIGMA * (5 if uncertain else 2)
                graph.add(_between(k - 1, k, offset @ tracked, sigma))
            if render is not None:
                pose, h, gradient, count = render
                system = _render_system(h, gradient) if count > 0 and _valid(pose) else None
                if system is not None:
                    reference = g.Pose3(inverse(self.previous[k - 1]) @ pose)
                    graph.add(_render_factor(k - 1, k, reference, *system))
                    stats.update(isam_render_rank=len(system[1]), isam_render_count=int(count))

        if tracks is not None and k >= 2:
            stats["isam_landmarks"] = _add_tracks(graph, initial, k, poses, self.previous, tracks)

        # Trial the new factors on a copy of the Bayes tree. A rejected
        # correction must not return on the next iSAM2 relinearization.
        trial = g.ISAM2(self.isam)
        trial.update(graph, initial)
        stats["isam_factors"] = graph.size()
        motion_only = None
        if loops:
            if validate is not None or loop_validator is not None:
                motion_only = g.ISAM2(trial)
            self._loops(trial, k, poses, loops, stats)

        solved, delta, rejected = self._proposal(trial, before, stats, validate)
        if loop_validator is not None and self.accepted_loops and not rejected:
            # Isolate the loop's effect by comparing with this same sensor update.
            estimate = motion_only.calculateEstimate()
            reference = np.array([estimate.atPose3(X(i)).matrix() for i in range(k + 1)])
            check = loop_validator(
                reference @ inverse(before), solved @ inverse(before), self.accepted_loops
            )
            stats["isam_validation"] = [dict(check, loops=stats["isam_loops"])]
            rejected = not check["accepted"]
        if rejected and motion_only is not None and self.accepted_loops:
            # Retest the original sensor update without any of the trial loop factors.
            trial = motion_only
            self.accepted_loops = []
            stats.update(isam_rejected_loops=len(loops), isam_loops=0, isam_factors=graph.size())
            solved, delta, rejected = self._proposal(trial, before, stats, validate)
        if rejected:
            self.accepted_loops = []
            fallback = g.NonlinearFactorGraph()
            fallback.add(_between(k - 1, k, offset @ tracked, _RENDER_SIGMA * 5))
            if stats.pop("isam_landmarks", 0):
                initial.erase(g.symbol("d", k))
            self.isam.update(fallback, initial)
            estimate = self.isam.calculateEstimate()
            solved = np.array([estimate.atPose3(X(i)).matrix() for i in range(k + 1)])
            stats.update(
                isam_rejected_step=True,
                isam_rejected_loops=len(loops),
                isam_loops=0,
                isam_wheel=False,
                isam_visual=False,
                isam_factors=1,
                isam_render_rank=0,
            )
            stats.pop("isam_render_count", None)
        else:
            self.isam = trial
        covariance = self.isam.marginalCovariance(X(k))
        stats["isam_pose_sigma"] = np.sqrt(np.maximum(0.0, np.diag(covariance))).tolist()
        self.previous = solved
        if rejected:
            return None, stats
        return delta, stats

    def _proposal(self, trial, before, stats, validate):
        estimate = trial.calculateEstimate()
        solved = np.array([estimate.atPose3(X(i)).matrix() for i in range(len(before))])
        delta = solved @ inverse(before)
        # Test displacement at camera centres, independent of the choice of origin.
        shift = np.max(np.linalg.norm(solved[:, :3, 3] - before[:, :3, 3], axis=1))
        angle = np.arccos(
            np.clip((np.trace(delta[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)
        ).max()
        if shift < 1e-5 and angle < 1e-5:
            return solved, None, False
        limit_m, limit_rad = (1.5, 0.45) if stats["isam_loops"] else (0.06, 0.06)
        if not (shift <= limit_m and angle <= limit_rad):
            return solved, None, True
        if validate is not None:
            check = validate(delta, self.accepted_loops)
            stats.setdefault("isam_validation", []).append(dict(check, loops=stats["isam_loops"]))
            if not check["accepted"]:
                return solved, None, True
        return solved, delta, False

    def _loops(self, trial, k, poses, loops, stats):
        """Check only new, geometrically verified links against pose uncertainty."""
        factors = g.NonlinearFactorGraph()
        current_cov = trial.marginalCovariance(X(k))
        for edge in loops:
            i, j, step, weight = edge
            if j != k or not 0 <= i < k or not _valid(step):
                continue
            confidence = np.broadcast_to(np.asarray(weight), (6,))
            if not np.isfinite(confidence).all() or (confidence <= 0).any():
                continue
            sigma = _LOOP_SIGMA / np.clip(confidence, 0.05, 1.0)
            expected = inverse(poses[i]) @ poses[k]
            residual = g.Pose3.Logmap(g.Pose3(inverse(expected) @ step))
            # Approximate the relative covariance using endpoint marginals.
            # Unknown cross-correlation and accumulated drift require slack.
            adj = g.Pose3(expected).inverse().AdjointMap()
            cov = current_cov + adj @ trial.marginalCovariance(X(i)) @ adj.T
            variance = np.diag(cov) + sigma**2 + np.repeat([0.05**2, 0.1**2], 3)
            if np.sum(residual**2 / variance) > 36:
                continue
            offset = inverse(self.previous[i]) @ poses[i]
            factors.add(_between(i, k, offset @ step, sigma, loop=True))
            self.accepted_loops.append(edge)
        stats["isam_loops"] = factors.size()
        stats["isam_rejected_loops"] = len(loops) - factors.size()
        if factors.size():
            trial.update(factors, g.Values())
            trial.update()
            stats["isam_factors"] += factors.size()
