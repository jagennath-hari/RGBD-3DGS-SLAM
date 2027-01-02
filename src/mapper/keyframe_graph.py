"""Incremental Pose3 graph for raw odometry, frozen RGB-D measurements and revisits."""

import gtsam as g
import numpy as np
from gtsam.symbol_shorthand import S, X
from scipy.spatial.transform import Rotation

from pose_graph import inverse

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


def _noise(sigma, *, loop=False, switch=False):
    estimator = g.noiseModel.mEstimator
    kernel = estimator.Cauchy.Create(4.0) if loop else estimator.Huber.Create(2.5)
    if switch:
        # Eliminating s in s² ||r||² + 16 (1-s)² gives Geman-McClure
        # with s=16/(16+||r||²). GTSAM recomputes s² on relinearization.
        kernel = estimator.GemanMcClure.Create(4.0)
    return g.noiseModel.Robust.Create(kernel, g.noiseModel.Diagonal.Sigmas(sigma))


def _between(i, j, step, sigma):
    return g.BetweenFactorPose3(X(i), X(j), g.Pose3(step), _noise(sigma))


def _scaled_visual(i, j, offset, step, noise):
    """PnP used points at keyframe i. Scale its translation, never the BA offset."""
    from joint_graph import visual_error

    anchor = g.Pose3(offset)
    transport = anchor.inverse().AdjointMap()

    def error(_, values, jacobians):
        residual, left, right, scale = visual_error(
            values.atPose3(X(i)).compose(anchor), values.atPose3(X(j)), values.atDouble(S(i)), step
        )
        if jacobians is not None:
            jacobians[0], jacobians[1], jacobians[2] = left @ transport, right, scale
        return residual

    return g.CustomFactor(noise, [X(i), X(j), S(i)], error)


def _scale_factors(graph, k, evidence, stats):
    """Weak metric anchor, temporal continuity and independent matched-depth ratios."""
    iso = g.noiseModel.Isotropic.Sigma
    graph.add(g.PriorFactorDouble(S(k), 0.0, iso(1, 0.28 if k else 0.12)))
    stats.update(isam_scale_factors=1, isam_depth_ratio_used=False)
    if not k:
        return
    graph.add(g.BetweenFactorDouble(S(k - 1), S(k), 0.0, iso(1, 0.045)))
    stats["isam_scale_factors"] += 1
    ratio = evidence.get("depth_ratio")
    mad, count = evidence.get("depth_mad"), evidence.get("depth_count")
    if not all(v is not None and np.isfinite(v) for v in (ratio, mad, count)):
        return
    if count < 20 or not (0.75 <= ratio <= 4 / 3 and 0 <= mad <= 0.12):
        return
    # Neighbouring matches are correlated. Cap effective support at 16.
    sigma = np.hypot(0.015, 1.4826 * mad / np.sqrt(min(count / 5, 16)))
    noise = g.noiseModel.Robust.Create(g.noiseModel.mEstimator.Huber.Create(2.5), iso(1, sigma))
    graph.add(g.BetweenFactorDouble(S(k - 1), S(k), np.log(ratio), noise))
    stats.update(isam_scale_factors=3, isam_depth_ratio_used=True)


def _adaptive_sigmas(steps, sigmas, render, evidence):
    """Inflate only. Compare sensor motion along directions observable in the render."""
    if "visual" in steps:
        confidence = np.broadcast_to(
            np.asarray(evidence.get("visual_confidence", 1.0), dtype=float), (6,)
        )
        sigmas["visual"] /= np.clip(np.nan_to_num(confidence), 0.1, 1.0)
    if len(steps) == 2:
        relative = inverse(steps["wheel"]) @ steps["visual"]
        innovation = np.abs(g.Pose3.Logmap(g.Pose3(relative)))
        expected = np.hypot(sigmas["wheel"], sigmas["visual"])
        # Both could be wrong. Neither may gain precision from disagreement.
        for sigma in sigmas.values():
            sigma *= np.clip(innovation / (2.5 * expected), 1, 4)
    if render is not None:
        reference, a, b = render
        for kind, step in steps.items():
            tangent = g.Pose3.Logmap(reference.between(g.Pose3(step)))
            residual = a @ tangent - b
            # Account for motion uncertainty projected into the image, and
            # back-project excess normalized residuals into pose coordinates.
            projected = a * sigmas[kind]
            error = residual**2 / (1 + np.sum(projected**2, axis=1))
            leverage = projected**2
            variance = (leverage.T @ error) / (1 + leverage.sum(axis=0))
            sigmas[kind] *= np.sqrt(1 + np.minimum(variance / 4, 15))


class KeyframeGraph:
    """Add each keyframe and its factors once. Only return *new* world corrections."""

    def __init__(self, experiments=()):
        self.experiments = frozenset(experiments)
        self.scales = np.empty(0)
        params = g.ISAM2Params()
        params.relinearizeSkip = 1
        params.setRelinearizeThreshold(0.01)
        if "graph-scale" in self.experiments:
            # The joint scale/pose system can be weakly constrained during
            # pure rotation. QR avoids squaring its condition number.
            params.setFactorization("QR")
        self.isam = g.ISAM2(params)
        self.previous = np.empty((0, 4, 4))
        self.deferred_loops = []
        self.accepted_loops = []

    def update(
        self, poses, measurements, loops, render, uncertain, *, evidence=None, deferred=False
    ):
        """Return cumulative corrections for an untouched local map in deferred mode.

        Depth evidence gives the current/previous correction ratio as a median
        predicted/observed depth on PnP matches, MAD in log space and match count.
        """
        evidence = evidence or {}
        scale_enabled = "graph-scale" in self.experiments
        switched = "switches" in self.experiments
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
        if switched:
            stats["isam_switches"] = []
        # With deferred feedback the local trajectory can differ from the
        # graph by a large transform. Predict from the latest global frame
        # using local relative motion, never using that transform twice.
        predicted = poses[k]
        if k == 0:
            graph.add(
                g.PriorFactorPose3(X(k), g.Pose3(poses[k]), g.noiseModel.Isotropic.Sigma(6, 1e-5))
            )
        else:
            tracked = inverse(poses[k - 1]) @ poses[k]
            if deferred:
                offset = np.eye(4)
                predicted = self.previous[k - 1] @ tracked
            else:
                # Preserve prior local BA edits when applying incremental corrections.
                offset = inverse(self.previous[k - 1]) @ poses[k - 1]
            self._motion(
                graph,
                k,
                tracked,
                offset,
                poses[k - 1],
                measurements,
                render,
                uncertain,
                evidence,
                stats,
            )
        initial.insert(X(k), g.Pose3(predicted))
        before = np.concatenate((self.previous, predicted[None]))
        if scale_enabled:
            initial.insert(S(k), float(np.log(self.scales[-1])) if k else 0.0)
            _scale_factors(graph, k, evidence if stats["isam_visual"] else {}, stats)

        # Trial the new factors on a copy of the Bayes tree. A rejected
        # correction must not return on the next iSAM2 relinearization.
        stats["isam_factors"] = graph.size()
        trial = g.ISAM2(self.isam)
        switches = []
        try:
            trial.update(graph, initial)
            if loops:
                try:
                    switches = self._loops(trial, k, before if deferred else poses, loops, stats)
                except RuntimeError as error:
                    if "Indeterminant linear system" not in str(error):
                        raise
                    # Discard the failed loop trial. The local factors already
                    # solved successfully, so replay them on a fresh tree.
                    trial = g.ISAM2(self.isam)
                    trial.update(graph, initial)
                    self.accepted_loops = []
                    stats.update(
                        isam_singular=True,
                        isam_rejected_loops=len(loops),
                        isam_loops=0,
                        isam_factors=graph.size(),
                    )
            estimate = trial.calculateEstimate()
            solved = np.array([estimate.atPose3(X(i)).matrix() for i in range(k + 1)])
            delta = solved @ inverse(before)
            # Check the displacement of each camera centre rather than the
            # translation component of a rotation about a distant point.
            shift = np.max(np.linalg.norm(solved[:, :3, 3] - before[:, :3, 3], axis=1))
            angle = np.arccos(
                np.clip((np.trace(delta[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)
            ).max()
            limit_m, limit_rad = (1.5, 0.45) if stats["isam_loops"] else (0.06, 0.06)
            rejected = k > 0 and not (shift <= limit_m and angle <= limit_rad)
            if scale_enabled:
                logs = np.array([estimate.atDouble(S(i)) for i in range(k + 1)])
                rejected |= not np.all(np.abs(logs) <= np.log(1.5))
        except RuntimeError as error:
            # A failed update can leave the trial Bayes tree unusable. Keep
            # the committed graph and insert only the local tracking step.
            if not k or "Indeterminant linear system" not in str(error):
                raise
            rejected = True
            stats["isam_singular"] = True
        if rejected:
            self.accepted_loops = []
            fallback = g.NonlinearFactorGraph()
            fallback.add(_between(k - 1, k, offset @ tracked, _RENDER_SIGMA * 5))
            if scale_enabled:
                _scale_factors(fallback, k, {}, stats)
            self.isam.update(fallback, initial)
            estimate = self.isam.calculateEstimate()
            solved = np.array([estimate.atPose3(X(i)).matrix() for i in range(k + 1)])
            stats.update(
                isam_rejected_step=True,
                isam_rejected_loops=len(loops),
                isam_loops=0,
                isam_wheel=False,
                isam_visual=False,
                isam_factors=fallback.size(),
                isam_render_rank=0,
            )
            stats.pop("isam_render_count", None)
        else:
            self.isam = trial
            for factor, sigma in switches:
                stats["isam_switches"].append(self._switch(estimate, factor, sigma))
            if deferred:
                self.deferred_loops.extend(
                    zip(
                        self.accepted_loops,
                        switches if switched else [None] * len(self.accepted_loops),
                    )
                )
        if scale_enabled:
            # A fallback still relinearizes old constraints. Keep the map
            # within the trusted range even if those old estimates drift.
            self.scales = np.clip(
                np.exp([estimate.atDouble(S(i)) for i in range(k + 1)]), 2 / 3, 1.5
            )
            stats.update(
                isam_scale=float(self.scales[-1]),
                isam_scale_sigma=float(np.sqrt(self.isam.marginalCovariance(S(k))[0, 0])),
            )
        else:
            self.scales = np.ones(k + 1)
        covariance = self.isam.marginalCovariance(X(k))
        stats["isam_pose_sigma"] = np.sqrt(np.maximum(0.0, np.diag(covariance))).tolist()
        self.previous = solved
        if deferred:
            return solved @ inverse(poses), stats
        if rejected or (shift < 1e-5 and angle < 1e-5):
            return None, stats
        return delta, stats

    @staticmethod
    def _switch(estimate, factor, sigma):
        r = factor.unwhitenedError(estimate) / sigma
        return float(16 / (16 + r @ r))

    def final_loops(self):
        """Recheck old switches after the last relinearization before warping the map."""
        estimate = self.isam.calculateEstimate()
        return [
            edge
            for edge, pair in self.deferred_loops
            if pair is None or self._switch(estimate, *pair) >= 0.5
        ]

    def _motion(
        self,
        graph,
        k,
        tracked,
        offset,
        previous_pose,
        measurements,
        render,
        uncertain,
        evidence,
        stats,
    ):
        image = None
        if render is not None:
            pose, h, gradient, count = render
            system = _render_system(h, gradient) if count > 0 and _valid(pose) else None
            if system is not None:
                image = (g.Pose3(inverse(previous_pose) @ pose), *system)
                stats.update(isam_render_rank=len(system[1]), isam_render_count=int(count))
        steps, sigmas = {}, {}
        for kind, raw in zip(("wheel", "visual"), measurements or (None, None)):
            if not _valid(raw):
                continue
            step = np.array(raw, dtype=float, copy=True)
            if kind == "visual" and "graph-scale" in self.experiments:
                step[:3, 3] *= self.scales[k - 1]
            error = g.Pose3.Logmap(g.Pose3(inverse(tracked) @ step))
            if np.linalg.norm(error[:3]) > 0.35 or np.linalg.norm(error[3:]) > 0.25:
                continue
            steps[kind] = step
            sigmas[kind] = _odometry(step, wheel=kind == "wheel", uncertain=uncertain)
        if "adaptive-cov" in self.experiments:
            _adaptive_sigmas(steps, sigmas, image, evidence)
        for kind, step in steps.items():
            if kind == "visual" and "graph-scale" in self.experiments:
                graph.add(
                    _scaled_visual(k - 1, k, offset, measurements[1].copy(), _noise(sigmas[kind]))
                )
            else:
                graph.add(_between(k - 1, k, offset @ step, sigmas[kind]))
            stats["isam_" + kind] = True
        if not steps:
            # Retain a connected chain across empty renders and sensor outages.
            sigma = _RENDER_SIGMA * (5 if uncertain else 2)
            graph.add(_between(k - 1, k, offset @ tracked, sigma))
        if image is not None:
            reference = g.Pose3(offset).compose(image[0])
            graph.add(_render_factor(k - 1, k, reference, *image[1:]))

    def _loops(self, trial, k, poses, loops, stats):
        """Check only new, geometrically verified links against pose uncertainty."""
        factors = g.NonlinearFactorGraph()
        switches = []
        current_cov = trial.marginalCovariance(X(k))
        for edge in loops:
            if len(edge) != 4:
                continue
            i, j, step, weight = edge
            if j != k or not 0 <= i < k or not _valid(step):
                continue
            if np.shape(weight) not in ((), (6,)):
                continue
            confidence = np.broadcast_to(np.asarray(weight, dtype=float), (6,))
            if not np.isfinite(confidence).all() or (confidence <= 0).any():
                continue
            sigma = _LOOP_SIGMA / np.clip(confidence, 0.05, 1.0)
            expected = inverse(poses[i]) @ poses[k]
            scaled = np.array(step, dtype=float, copy=True)
            scaled[:3, 3] *= self.scales[i]
            residual = g.Pose3.Logmap(g.Pose3(inverse(expected) @ scaled))
            # Approximate the relative covariance using endpoint marginals.
            # Unknown cross-correlation and accumulated drift require slack.
            adj = g.Pose3(expected).inverse().AdjointMap()
            cov = current_cov + adj @ trial.marginalCovariance(X(i)) @ adj.T
            variance = np.diag(cov) + sigma**2 + np.repeat([0.05**2, 0.1**2], 3)
            if np.sum(residual**2 / variance) > 36:
                continue
            offset = inverse(self.previous[i]) @ poses[i]
            switched = "switches" in self.experiments
            noise = _noise(sigma, loop=True, switch=switched)
            if "graph-scale" in self.experiments:
                factor = _scaled_visual(i, k, offset, step.copy(), noise)
            else:
                factor = g.BetweenFactorPose3(X(i), X(k), g.Pose3(offset @ step), noise)
            factors.add(factor)
            if switched:
                switches.append((factor, sigma))
            self.accepted_loops.append(edge)
        stats["isam_loops"] = factors.size()
        stats["isam_rejected_loops"] = len(loops) - factors.size()
        if factors.size():
            trial.update(factors, g.Values())
            trial.update()
            stats["isam_factors"] += factors.size()
        return switches
