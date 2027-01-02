"""CPU checks for joint camera motion and monocular depth-scale factors."""

import io
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
HAS_GTSAM = find_spec("gtsam") is not None
if HAS_GTSAM:
    import gtsam
    from gtsam.symbol_shorthand import B, E, X

    from joint_graph import (
        DOWN,
        JointGraph,
        MountFit,
        _gravity_factor,
        depth_change,
        gravity_error,
        mounting,
        solve_window,
        visual_error,
        wheel_error,
    )
    from wheels import WheelOdometry


@unittest.skipUnless(HAS_GTSAM, "GTSAM required for calibration tests")
class MountTests(unittest.TestCase):
    def test_wheel_and_gravity_mount_jacobians(self):
        a = gtsam.Pose3.Expmap(np.array([0.12, -0.23, 0.15, 0.4, -0.3, 0.8]))
        b = gtsam.Pose3.Expmap(np.array([0.09, -0.14, 0.18, 0.6, -0.2, 1.3]))
        wheel = gtsam.Pose3.Expmap(np.array([0.0, 0.19, 0.0, 0.1, 0.0, 0.3])).matrix()
        angles = np.array([0.12, -0.04])
        _, ja, jb, je = wheel_error(a, b, wheel, angles)

        def evaluate(step):
            return wheel_error(
                a.retract(step[:6]), b.retract(step[6:12]), wheel, angles + step[12:]
            )[0]

        eps = 1e-6
        numerical = np.column_stack(
            [(evaluate(d) - evaluate(-d)) / (2 * eps) for d in eps * np.eye(14)]
        )
        np.testing.assert_allclose(np.hstack((ja, jb, je)), numerical, atol=1e-7)

        bias = np.array([0.2, -0.4, 0.9])
        world = gtsam.Rot3.Expmap(np.array([0.32, 0.12, -0.15])).matrix()
        measured = a.rotation().unrotate(world @ mounting(angles)[0] @ DOWN) + bias
        factor = _gravity_factor(1, measured, 1.0, True, world)

        def values(step):
            v = gtsam.Values()
            v.insert(X(1), a)
            v.insert(B(0), bias)
            v.insert(E(0), angles + step)
            return v

        def residual(d):
            return factor.unwhitenedError(values(d))

        np.testing.assert_allclose(residual(np.zeros(2)), 0, atol=1e-9)
        linear = factor.linearize(values(np.zeros(2)))
        numeric = np.column_stack(
            [(residual(d) - residual(-d)) / (2 * eps) for d in eps * np.eye(2)]
        )
        np.testing.assert_allclose(linear.getA()[:, -2:], numeric, atol=1e-7)

    def test_turns_reject_disagreement_and_outliers(self):
        fit = MountFit()
        for sign in [1, -1, 1, -1, 1, -1]:
            fit.observe(mounting([0.24 * sign, 0.0])[0][:, 1])
        self.assertIsNone(fit.prior)
        for invalid in (None, -DOWN, np.full(3, np.nan)):
            fit.observe(invalid)
        self.assertEqual(len(fit.axes), 6)
        angles = [0.12, -0.06]
        for _ in range(10):
            fit.observe(mounting(angles)[0][:, 1])
        np.testing.assert_allclose(fit.angles, angles)

    def test_pure_turns_calibrate_without_changing_scale_or_crossing_gaps(self):
        rows = "".join(f"{i / 10} 0 0 {i * 0.15}\n" for i in range(7))
        wheels = WheelOdometry(io.StringIO(rows + "2.0 0 0 1.2\n"), mode="joint")
        graph = JointGraph(wheels, None, 0.2, wheel_tilt="auto")
        graph.scale = 1.3
        down = mounting([0.12, -0.04])[0][:, 1]
        graph.turns = Mock()
        graph.turns.update.side_effect = [None, *([down] * 6), None]
        for i in range(7):
            pose, _, support = graph.update(i / 10, None, None, None, None, None, 0)
            if i == 0:
                self.assertIsNone(graph.keyframe_measurement())
            self.assertEqual(support, 0)
            self.assertEqual(graph.tilt_stats()["wheel_tilt_active"], i >= 5)
        expected = gtsam.Rot3.Expmap(-0.9 * down).matrix()
        np.testing.assert_allclose(pose[:3, :3], expected, atol=1e-6)
        np.testing.assert_allclose(graph.keyframe_measurement()[:3, :3], expected, atol=1e-6)
        self.assertEqual(graph.scale, 1.3)
        graph.update(2.0, None, None, None, pose, None, 0)
        self.assertIsNone(graph.keyframe_measurement())
        graph.turns.reset.assert_called_once()
        self.assertEqual(len(graph.views), 1)
        np.testing.assert_allclose(graph.tilt_stats()["wheel_down"], down)

    def test_shared_tilt_corrects_pose_and_separates_bias_with_metric_scale(self):
        # Simulate an independent camera with known pitch, roll and lever arm.
        angles = np.array([0.14, -0.07])
        c = gtsam.Rot3.Rz(angles[1]).compose(gtsam.Rot3.Rx(angles[0])).matrix()
        mount = np.eye(4)
        mount[:3, :3] = c
        step = gtsam.Pose3.Expmap(np.array([0.0, 0.19, 0.0, 0.1, 0.0, 0.3])).matrix()
        wheels = [np.linalg.matrix_power(step, i) for i in range(9)]
        truth = [mount @ w @ mount.T for w in wheels]
        raw = truth[1].copy()
        raw[:3, 3] /= 1.4
        links = [(k, k + 1, raw, 1.0, None) for k in range(8)]
        bias = np.array([0.4, 0.2, -0.2])
        gravity = [(k, c @ DOWN + bias, 0.1) for k in range(9)]
        for observations in ([], gravity):
            fit = MountFit()
            fit.angles = angles + 0.03
            fit.prior = (fit.angles.copy(), 0.05)
            solved, scales, offset = solve_window(
                wheels, [0.0] * 9, wheels, links, gravity=observations, mount=fit
            )
            np.testing.assert_allclose(fit.angles, angles, atol=0.01)
            np.testing.assert_allclose(solved[-1], truth[-1], atol=0.02)
            self.assertAlmostEqual(np.exp(scales[-1]), 1.4, delta=0.01)
            if observations:
                np.testing.assert_allclose(offset, bias, atol=0.07)
            else:
                self.assertIsNone(offset)


@unittest.skipUnless(HAS_GTSAM, "GTSAM required for joint graph tests")
class JointGraphTests(unittest.TestCase):
    def test_gravity_jacobians_and_yaw_gauge(self):
        pose = gtsam.Pose3.Expmap(np.array([0.12, -0.23, 0.15, 0.4, -0.3, 0.8]))
        bias = np.array([0.2, -0.4, 0.9])
        measured = np.array([-0.8, 9.3, 0.1])
        residual, jp, jb = gravity_error(pose, bias, measured)

        def evaluate(step):
            return gravity_error(pose.retract(step[:6]), bias + step[6:], measured)[0]

        eps = 1e-6
        numerical = np.column_stack(
            [(evaluate(d) - evaluate(-d)) / (2 * eps) for d in eps * np.eye(9)]
        )
        np.testing.assert_allclose(np.hstack((jp, jb)), numerical, atol=1e-7)
        yaw = gtsam.Pose3.Expmap(np.array([0.0, 1.5, 0.0, 2.0, 3.0, -0.2]))
        moved = gravity_error(yaw.compose(pose), bias, measured)[0]
        np.testing.assert_allclose(moved, residual, atol=1e-10)

    def test_gravity_reduces_tilt_drift_while_solving_bias_and_scale(self):
        wheels = [forward(i * 0.2) for i in range(10)]
        raw = forward(0.2 / 1.4)
        raw[:3, :3] = gtsam.Rot3.Expmap(np.array([0.02, 0.0, -0.02])).matrix()
        links = [(i - 1, i, raw, 1.0, None) for i in range(1, 10)]
        bias = np.array([0.2, -0.4, 0.9])

        def solve(sigma):
            gravity = [(i, DOWN + bias, sigma) for i in range(10)] if sigma else []
            poses, scales, offset = solve_window(wheels, [0.0] * 10, wheels, links, gravity=gravity)
            self.assertAlmostEqual(np.exp(scales[-1]), 1.4, delta=0.01)
            return np.linalg.norm(poses[-1][:3, :3].T @ DOWN - DOWN), offset

        plain, absent = solve(None)
        weak, _ = solve(0.5)
        strong, estimated = solve(0.1)
        self.assertIsNone(absent)
        self.assertLess(strong, 0.5 * plain)
        self.assertLess(strong, weak)
        np.testing.assert_allclose(estimated, bias, atol=0.05)

    def test_depth_agreement_reprojects_inliers_into_anchor_camera(self):
        x = np.arange(60)
        pixels = np.column_stack((x, x * 0))
        points = np.column_stack((x * 0, x * 0, np.linspace(1, 2, len(x))))
        depth = (points[:, 2] + 0.25)[None] * 1.3
        depth[0, :10] = np.nan
        depth[0, 10:16] *= 3
        shift, sigma = depth_change(forward(0.25), points, pixels, depth, 0.2)
        self.assertAlmostEqual(np.exp(shift), 1.3)
        self.assertGreater(sigma, 0)
        depth[0, :40] = 0
        self.assertIsNone(depth_change(forward(0.25), points, pixels, depth, 0.2))

    def test_visual_jacobians_match_gtsam_retractions(self):
        a = gtsam.Pose3.Expmap(np.array([0.12, -0.23, 0.15, 0.4, -0.3, 0.8]))
        b = gtsam.Pose3.Expmap(np.array([0.09, -0.14, 0.18, 0.6, -0.2, 1.3]))
        measured = gtsam.Pose3.Expmap(np.array([0.04, 0.06, -0.01, 0.2, 0.05, 0.35])).matrix()
        s = np.log(1.4)
        residual, ja, jb, js = visual_error(a, b, s, measured)
        self.assertEqual(residual.shape, (6,))
        self.assertEqual(js.shape, (6, 1))

        def evaluate(step):
            moved = a.retract(step[:6]), b.retract(step[6:12])
            return visual_error(*moved, s + step[12], measured)[0]

        eps = 1e-6
        numerical = np.column_stack(
            [(evaluate(d) - evaluate(-d)) / (2 * eps) for d in eps * np.eye(13)]
        )
        np.testing.assert_allclose(np.hstack((ja, jb, js)), numerical, atol=1e-7)

    def test_visual_translation_uses_log_scale_and_anchor_frame(self):
        a = gtsam.Pose3.Expmap(np.array([0.2, 0.7, -0.1, 1.0, -0.3, 0.4]))
        step = gtsam.Pose3.Expmap(np.array([0.01, -0.2, 0.05, 0.0, 0.0, 0.4]))
        b = a.compose(step)
        measured = step.matrix()
        measured[:3, 3] /= 1.4
        residual, *_ = visual_error(a, b, np.log(1.4), measured)
        np.testing.assert_allclose(residual, 0, atol=1e-10)
        wrong, *_ = visual_error(a, b, 0.0, measured)
        self.assertGreater(np.linalg.norm(wrong), 0.1)

    def test_rotation_alone_is_uninformative_about_scale(self):
        a = gtsam.Pose3()
        b = gtsam.Pose3.Expmap(np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0]))
        residual, _, _, js = visual_error(a, b, np.log(1.7), b.matrix())
        np.testing.assert_allclose(residual, 0, atol=1e-10)
        np.testing.assert_allclose(js, 0, atol=1e-10)

    def test_metric_wheels_recover_scale_and_correct_pose_drift(self):
        # Wheel and map coordinate systems have different origins and headings.
        step = np.array([0, 0.08, 0, 0, 0, 0.25])
        origin = gtsam.Pose3.Expmap(np.array([0, -0.6, 0, 1.2, 0, 0.5])).matrix()
        wheels = [gtsam.Pose3.Expmap(i * step).matrix() for i in range(8)]
        truth = [origin @ pose for pose in wheels]
        poses = [origin @ gtsam.Pose3.Expmap(i * step * 0.95).matrix() for i in range(8)]
        links = []
        for j in range(1, len(poses)):
            i = max(0, j - 2)
            raw = np.linalg.solve(truth[i], truth[j])
            raw[:3, 3] /= 1.4
            links.append((i, j, raw, 1.0, None))
        solved, scales, _ = solve_window(poses, [0.0] * len(poses), wheels, links)
        np.testing.assert_allclose(solved[0], origin, atol=1e-6)
        np.testing.assert_allclose(solved[-1], truth[-1], atol=0.02)
        np.testing.assert_allclose(np.exp(scales[-3:]), 1.4, atol=0.05)

    def test_missing_visual_links_keep_motion_and_scale(self):
        wheels = [np.eye(4) for _ in range(3)]
        for i, pose in enumerate(wheels):
            pose[2, 3] = i * 0.1
        prior = np.log(1.3)
        solved, scales, _ = solve_window(wheels, [prior] * len(wheels), wheels, [])
        np.testing.assert_allclose(solved, wheels, atol=1e-7)
        np.testing.assert_allclose(scales, prior, atol=1e-7)


def forward(distance):
    step = np.eye(4)
    step[2, 3] = distance
    return step


@unittest.skipUnless(HAS_GTSAM, "GTSAM required for joint graph tests")
class RollingWindowTests(unittest.TestCase):
    def graph(self, samples):
        wheel_file = io.StringIO("".join(f"{t} {x} 0 0\n" for t, x in samples))
        graph = JointGraph(WheelOdometry(wheel_file, mode="joint"), None, 0.2)
        # Stand in for image matching with the position encoded in each RGB packet.
        graph._measure = Mock(
            side_effect=lambda anchor, x, *_: (forward((x - anchor.rgb) / 1.4), 150, None)
        )
        return graph

    def test_keyframe_wheels_ignore_pose_corrections_and_drop_discontinuous_edges(self):
        graph = self.graph(
            [(0, 0), (0.1, 0.04), (0.2, 2.1), (0.3, 2.15), (0.4, 2.18), (1.0, 0.0), (1.1, 0.06)]
        )
        graph.update(0, 0, None, None, None, None, 0)
        self.assertIsNone(graph.keyframe_measurement())
        graph.update(0.1, 0.04, None, None, None, None, 0)
        graph.views[0].pose = forward(3.2)
        np.testing.assert_allclose(graph.keyframe_measurement(), forward(0.04))
        # A jump invalidates the entire interval, even if the keyframe comes later.
        graph.update(0.2, 2.1, None, None, None, forward(0.04), 150)
        graph.update(0.3, 2.15, None, None, None, None, 0)
        self.assertIsNone(graph.keyframe_measurement())
        graph.update(0.4, 2.18, None, None, None, None, 0)
        np.testing.assert_allclose(graph.keyframe_measurement(), forward(0.03))
        graph.update(0.6, 0, None, None, None, None, 0)
        graph.update(1.0, 0, None, None, None, None, 0)
        self.assertIsNone(graph.keyframe_measurement())
        graph.update(1.1, 0.06, None, None, None, None, 0)
        np.testing.assert_allclose(graph.keyframe_measurement(), forward(0.06))

    def test_world_rebase_preserves_accelerometer_bias(self):
        graph = self.graph([(0, 0), (0.1, 0.1)])
        graph.accelerometer = Mock()
        bias = np.array([0.15, 0.2, -0.3])
        graph.accelerometer.sample.return_value = (DOWN + bias, 0.1)
        graph.update(0, 0, None, None, None, None, 0)
        correction = gtsam.Pose3.Expmap(np.array([0.27, -0.1, 0.3, 1, 2, 3])).matrix()
        graph.views[0].pose = correction
        graph.world_rotation = correction[:3, :3]
        pose, _, _ = graph.update(0.1, 0.1, None, None, correction, None, 0)
        np.testing.assert_allclose(pose, correction @ forward(0.1), atol=1e-8)
        np.testing.assert_allclose(graph.bias, bias, atol=1e-8)

    def test_wheel_acceleration_weakens_or_rejects_apparent_gravity(self):
        for acceleration in (0.0, 0.6, 1.5):
            graph = self.graph([(i / 10, acceleration * (i / 10) ** 2 / 2) for i in range(6)])
            graph.accelerometer = Mock()
            graph.accelerometer.sample.return_value = (DOWN, 0.1)
            sample = graph._gravity(0.5, graph.wheels.camera(0.5))
            if acceleration > 1:
                self.assertIsNone(sample)
            else:
                self.assertAlmostEqual(sample[1], np.hypot(acceleration, 0.1))

    def test_constant_bias_does_not_become_tilt_after_anchor_eviction(self):
        samples = [(i / 10, i / 10) for i in range(80)]
        graph = self.graph(samples)
        graph._measure = Mock(return_value=(None, 0, None))
        graph.accelerometer = Mock()
        bias = np.array([0.25, -0.45, 0.9])
        graph.accelerometer.sample.return_value = (DOWN + bias, 0.1)
        pose = None
        for t, x in samples:
            pose, _, _ = graph.update(t, x, None, None, pose, None, 0)
        np.testing.assert_allclose(graph.bias, bias, atol=1e-7)
        np.testing.assert_allclose(pose, forward(samples[-1][1]), atol=1e-7)

    def test_gravity_without_matches_keeps_scale_and_resets_on_wheel_gap(self):
        graph = self.graph([(0, 0), (0.1, 0.1), (0.2, 0.2), (0.7, 0.7)])
        graph.accelerometer = Mock()
        graph.accelerometer.sample.return_value = (DOWN + [0.2, -0.3, 0.9], 0.1)
        graph._measure.return_value = (None, 0, None)
        graph._measure.side_effect = None
        graph.scale = 1.3
        graph.update(0, 0, None, None, None, None, 0)
        self.assertFalse(graph.gravity_stats()["gravity_used"])
        pose, source, count = graph.update(0.1, 0.1, None, None, np.eye(4), None, 0)
        self.assertEqual((source, count, graph.scale), ("wheels", 0, 1.3))
        self.assertEqual(graph.gravity_stats()["gravity_factors"], 2)
        self.assertTrue(graph.gravity_stats()["gravity_used"])
        self.assertGreater(np.linalg.norm(graph.bias), 0.5)
        graph.accelerometer.sample.return_value = None
        graph.update(0.2, 0.2, None, None, pose, None, 0)
        self.assertFalse(graph.gravity_stats()["gravity_used"])
        graph.update(0.7, 0.7, None, None, pose, None, 0)
        self.assertEqual(graph.gravity_stats()["gravity_factors"], 0)
        np.testing.assert_array_equal(graph.bias, np.zeros(3))

    def test_scale_change_recovers_after_window_has_been_stable(self):
        samples = [(i / 20, i * 0.04) for i in range(110)]
        graph = self.graph(samples)
        estimates = []
        for i, (t, x) in enumerate(samples):
            scale = 1.2 if i < 70 else 2.3
            graph._measure.side_effect = lambda anchor, x, *_: (
                forward((x - anchor.rgb) / scale),
                150,
                None,
            )
            graph.update(t, x, None, None, np.eye(4), None, 0)
            estimates.append(graph.scale)
        self.assertAlmostEqual(estimates[69], 1.2, delta=0.02)
        self.assertAlmostEqual(estimates[-1], 2.3, delta=0.05)

    def test_repeated_transient_observation_does_not_move_anchor_prior(self):
        samples = [(0, 0), (0.1, 0.2), (0.2, 0.24), (0.3, 0.24)]
        graph = self.graph(samples)
        for t, x in samples[:2]:
            graph.update(t, x, None, None, np.eye(4), None, 0)
        before = [(v.log_scale, v.pose.copy()) for v in graph.views]
        for t, x in samples[2:]:
            graph.update(t, x, None, None, np.eye(4), None, 0)
        self.assertEqual(len(graph.views), len(before))
        for view, (log_scale, pose) in zip(graph.views, before):
            self.assertEqual(view.log_scale, log_scale)
            np.testing.assert_array_equal(view.pose, pose)

    def test_gap_resets_anchor_and_does_not_replay_wheel_jump(self):
        samples = [(0, 0), (0.1, 0.2), (0.6, 8.0), (0.7, 8.1)]
        graph = self.graph(samples)
        graph.update(0, 0, None, None, np.eye(4), None, 0)
        graph.update(0.1, 0.2, None, None, forward(0), None, 0)
        self.assertTrue(graph.links)
        pose, source, count = graph.update(0.6, 8.0, None, None, forward(0.2), forward(0.3), 80)
        self.assertIsNone(pose)
        self.assertEqual((source, count), ("visual", 0))
        self.assertFalse(graph.links)
        self.assertEqual(len(graph.views), 1)
        pose, source, _ = graph.update(0.7, 8.1, None, None, forward(0.5), None, 0)
        np.testing.assert_allclose(pose, forward(0.6), atol=1e-8)
        self.assertEqual(source, "wheels")
        self.assertEqual(graph._measure.call_count, 1)

    def test_missing_odometry_breaks_the_window_until_a_new_anchor(self):
        graph = self.graph([(0, 0), (0.1, 0.2), (0.6, 8.0), (0.7, 8.1)])
        graph.update(0, 0, None, None, None, None, 0)
        graph.update(0.1, 0.2, None, None, np.eye(4), None, 0)
        self.assertTrue(graph.links)
        pose, source, count = graph.update(0.3, 0.3, None, None, forward(0.2), None, 0)
        self.assertEqual((pose, source, count), (None, None, 0))
        self.assertFalse(graph.views)
        self.assertFalse(graph.links)
        graph.update(0.6, 8.0, None, None, forward(0.5), None, 0)
        pose, source, _ = graph.update(0.7, 8.1, None, None, forward(0.5), None, 0)
        np.testing.assert_allclose(pose, forward(0.6), atol=1e-8)
        self.assertEqual(source, "wheels")

    def test_strong_visual_evidence_rejects_discontinuous_encoder_motion(self):
        graph = self.graph([(0, 0), (0.1, 2.0), (0.2, 2.1)])
        graph.update(0, 0, None, None, np.eye(4), None, 0)
        _, source, _ = graph.update(0.1, 2, None, None, np.eye(4), forward(0.06), 150)
        self.assertEqual(source, "visual")
        pose, _, _ = graph.update(0.2, 2.1, None, None, forward(0.06), None, 0)
        np.testing.assert_allclose(pose, forward(0.16), atol=1e-8)
        graph._measure.assert_not_called()

    def test_continuous_wheels_survive_a_long_camera_outage(self):
        graph = self.graph([(i / 10, i * 0.03) for i in range(31)])
        graph._measure = Mock(return_value=(None, 0, None))
        graph.update(0, 0, None, None, None, None, 0)
        pose, source, _ = graph.update(3, 0.9, None, None, np.eye(4), forward(0.06), 1100)
        self.assertEqual(source, "wheels")
        np.testing.assert_allclose(pose, forward(0.9), atol=1e-8)

    def test_invalid_reverse_motion_uses_wheels_and_keeps_prior_scale(self):
        for bad in (None, forward(0), forward(-0.2), forward(0.03), forward(2)):
            with self.subTest(measured=bad):
                graph = self.graph([(0, 0), (0.1, 0.2)])
                graph._measure = Mock(return_value=(bad, 0 if bad is None else 150, None))
                graph.update(0, 0, None, None, np.eye(4), None, 0)
                pose, source, count = graph.update(0.1, 0.2, None, None, np.eye(4), None, 0)
                graph._measure.assert_called_once()
                np.testing.assert_allclose(pose, forward(0.2), atol=1e-8)
                self.assertEqual((source, count, graph.scale), ("wheels", 0, 1.0))
                self.assertFalse(graph.links)

    def test_anchor_eviction_preserves_link_endpoints_and_metric_scale(self):
        samples = [(i * 0.1, i * 0.12) for i in range(25)]
        graph = self.graph(samples)
        previous = np.eye(4)
        for t, x in samples:
            pose, source, _ = graph.update(t, x, None, None, previous, None, 0)
            if pose is not None:
                previous = pose
            self.assertLessEqual(len(graph.views), 10)
            for i, j, measured, _, _ in graph.links:
                self.assertTrue(0 <= i < j < len(graph.views))
                baseline = graph.views[j].rgb - graph.views[i].rgb
                self.assertAlmostEqual(measured[2, 3] * 1.4, baseline)
        self.assertTrue(graph.links)
        self.assertEqual(source, "points")
        self.assertAlmostEqual(graph.scale, 1.4, delta=0.05)
        np.testing.assert_allclose(pose, forward(samples[-1][1]), atol=0.02)


if __name__ == "__main__":
    unittest.main()
