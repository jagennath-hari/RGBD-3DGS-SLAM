"""Incremental keyframe solver, RGB-D factor and covariance checks."""

import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
HAS_GTSAM = find_spec("gtsam") is not None
if HAS_GTSAM:
    import gtsam as g
    from gtsam.symbol_shorthand import S, X

    from keyframe_graph import KeyframeGraph, _render_factor, _render_system, _scaled_visual


def pose(x=0.0):
    t = np.eye(4)
    t[0, 3] = x
    return t


@unittest.skipUnless(HAS_GTSAM, "GTSAM required for incremental graph")
class RenderTests(unittest.TestCase):
    def test_rank_deficient_normal_equations_preserve_sign_and_nullspace(self):
        h = np.diag([0.0, 0.0, 0.0, 100.0, 0.0, 0.0])
        gradient = np.array([0, 0, 0, -0.4, 0, 0])
        a, b = _render_system(h, gradient)
        self.assertEqual(a.shape, (1, 6))
        np.testing.assert_allclose(a.T @ a, h)
        np.testing.assert_allclose(-a.T @ b, gradient)
        self.assertIsNone(_render_system(-h, gradient))
        self.assertIsNone(_render_system(h * 0, gradient))
        self.assertIsNone(_render_system(h, np.full(6, np.nan)))

    def test_cap_information_and_untrusted_steps(self):
        a, b = _render_system(np.eye(6) * 1e8, np.ones(6) * 1e10)
        self.assertLessEqual(np.linalg.norm(a, 2), 100.0)
        self.assertLessEqual(np.linalg.norm(np.linalg.solve(a, b)), 0.04)

    def test_render_jacobians_match_pose3_right_retract_and_world_gauge(self):
        first = g.Pose3.Expmap(np.array([0.16, 0.2, -0.12, 1, -0.3, 0.2]))
        second = g.Pose3.Expmap(np.array([-0.3, 0.1, 0.12, -0.2, 0.1, 0.6]))
        reference = first.between(second).retract(np.linspace(-0.06, 0.04, 6))
        a = np.arange(24).reshape(4, 6) / 20
        factor = _render_factor(0, 1, reference, a, np.arange(4) / 20)

        def values(step, world=g.Pose3()):
            v = g.Values()
            v.insert(X(0), world.compose(first.retract(step[:6])))
            v.insert(X(1), world.compose(second.retract(step[6:])))
            return v

        zero = np.zeros(12)
        linear = factor.linearize(values(zero))
        residual = factor.unwhitenedError
        np.testing.assert_allclose(residual(values(zero)), residual(values(zero, first)))
        numeric = np.column_stack(
            [(residual(values(d)) - residual(values(-d))) / 2e-6 for d in np.eye(12) * 1e-6]
        )
        np.testing.assert_allclose(linear.getA(), numeric, atol=1e-7)


@unittest.skipUnless(HAS_GTSAM, "GTSAM required for incremental graph")
class KeyframeTests(unittest.TestCase):
    def setUp(self):
        self.backend = KeyframeGraph()
        delta, stats = self.backend.update([pose()], None, [], None, False)
        self.assertIsNone(delta)
        self.assertEqual(stats["isam_factors"], 1)

    def test_nullspace_and_previous_ba_edits(self):
        h = np.diag([0, 0, 0, 2500, 0, 0])
        render = (pose(0.1), h, np.array([0, 0, 0, -25, 0, 0]), 300)
        delta, stats = self.backend.update([pose(), pose(0.1)], None, [], render, False)
        self.assertEqual(stats["isam_render_rank"], 1)
        self.assertGreater(delta[1, 0, 3], 0)
        self.assertLess(delta[1, 0, 3], 0.01)
        np.testing.assert_allclose(delta[1, 1:3, 3], 0, atol=1e-8)
        # Local BA edits the second camera independently of the last estimate.
        # The graph must neither undo the edit nor apply its old correction twice.
        delta, stats = self.backend.update(
            [pose(), pose(0.113), pose(0.213)], (pose(0.1), None), [], None, False
        )
        self.assertIsNone(delta)
        self.assertTrue(stats["isam_wheel"])
        self.assertFalse(stats["isam_visual"])

    def test_wheel_and_visual_covariance_without_fused_odometry(self):
        def solve(uncertain):
            backend = KeyframeGraph()
            backend.update([pose()], None, [], None, False)
            correction, stats = backend.update(
                [pose(), pose(0.1)], (pose(0.1), pose(0.14)), [], None, uncertain
            )
            self.assertEqual(stats["isam_factors"], 2)
            self.assertTrue(stats["isam_wheel"] and stats["isam_visual"])
            json.dumps(stats, allow_nan=False)
            return correction[-1, 0, 3], stats["isam_pose_sigma"]

        normal, sigma = solve(False)
        weak, inflated = solve(True)
        self.assertTrue(0 < weak < normal < 0.02)
        self.assertGreater(inflated[3], sigma[3])

    def test_closure_propagates_and_outlier_never_enters_graph(self):
        poses = [pose()]
        for i in range(1, 6):
            poses.append(pose(i * 0.1))
            self.backend.update(poses, None, [], None, False)
        poses.append(pose(0.6))
        loops = [[0, 6, pose(0.48), np.ones(6)], [1, 6, pose(5), 1.0]]
        delta, stats = self.backend.update(poses, None, loops, None, False)
        self.assertEqual(stats["isam_loops"], 1)
        self.assertEqual(self.backend.accepted_loops, [loops[0]])
        self.assertEqual(stats["isam_rejected_loops"], 1)
        np.testing.assert_allclose(delta[0], pose(), atol=1e-6)
        self.assertTrue(-0.12 < delta[-1, 0, 3] < delta[3, 0, 3] < 0)
        self.assertEqual(self.backend.isam.getFactorsUnsafe().size(), 8)
        poses = list(delta @ poses)
        poses.append(poses[-1] @ pose(0.1))
        self.backend.update(poses, None, [], None, False)
        self.assertEqual(self.backend.accepted_loops, [])

    def test_float32_pose_roundoff_does_not_accumulate(self):
        poses = [pose()]
        rng = np.random.default_rng(17)
        step = pose(0.08)
        for _ in range(60):
            poses.append((poses[-1] @ step).astype(np.float32))
            render = (poses[-1], np.eye(6) * 1e4, rng.normal(0, 10, 6), 700)
            delta, _ = self.backend.update(poses, (step, step), [], render, False)
            if delta is not None:
                poses = list(delta @ poses)
        np.testing.assert_allclose(np.linalg.det(self.backend.previous[:, :3, :3]), 1, atol=1e-8)

    def test_large_update_rolls_back_to_a_connected_chain(self):
        delta, stats = self.backend.update([pose(), pose(0.1)], (pose(0.3), None), [], None, False)
        self.assertIsNone(delta)
        self.assertTrue(stats["isam_rejected_step"])
        self.assertFalse(stats["isam_wheel"])
        delta, _ = self.backend.update([pose(), pose(0.1), pose(0.2)], None, [], None, False)
        self.assertIsNone(delta)
        np.testing.assert_allclose(self.backend.previous[-1], pose(0.2), atol=1e-8)

    def test_bad_depth_and_missing_odometry_remain_connected(self):
        render = (pose(0.1), np.eye(6), np.full(6, np.nan), 200)
        delta, stats = self.backend.update([pose(), pose(0.1)], (None, None), [], render, True)
        self.assertIsNone(delta)
        self.assertEqual(stats["isam_render_rank"], 0)
        self.assertEqual(stats["isam_factors"], 1)
        with self.assertRaises(ValueError):
            self.backend.update([pose(), pose(0.1)], None, [], None, False)


@unittest.skipUnless(HAS_GTSAM, "GTSAM required for incremental graph")
class GraphExperimentTests(unittest.TestCase):
    def test_scaled_visual_jacobians_include_ba_offset(self):
        offset, first, second, step = [
            g.Pose3.Expmap(x) for x in np.random.default_rng(1).normal(0, 0.12, (4, 6))
        ]
        factor = _scaled_visual(0, 1, offset.matrix(), step.matrix(), g.noiseModel.Unit.Create(6))

        def values(d):
            v = g.Values()
            v.insert(X(0), first.retract(d[:6]))
            v.insert(X(1), second.retract(d[6:12]))
            v.insert(S(0), float(0.2 + d[12]))
            return v

        residual = factor.unwhitenedError
        linear = factor.linearize(values(np.zeros(13)))
        numeric = np.column_stack(
            [(residual(values(d)) - residual(values(-d))) / 2e-6 for d in np.eye(13) * 1e-6]
        )
        np.testing.assert_allclose(linear.getA(), numeric, atol=1e-7)

    def test_wheel_baseline_and_matched_depth_drive_persistent_scale(self):
        backend = KeyframeGraph({"graph-scale", "adaptive-cov"})
        poses = [pose()]
        backend.update(poses, None, [], None, False, deferred=True)
        for i in range(1, 12):
            poses.append(pose(0.22 * i))
            delta, stats = backend.update(
                poses,
                (pose(0.22), pose(0.2)),
                [],
                None,
                False,
                deferred=True,
                evidence=dict(depth_count=60, depth_ratio=1.07 if i == 11 else 1.0, depth_mad=0.01),
            )
            self.assertEqual(stats["isam_scale_factors"], 3)
            self.assertTrue(stats["isam_depth_ratio_used"])
            np.testing.assert_allclose(delta @ poses, backend.previous, atol=1e-8)
            json.dumps(stats, allow_nan=False)
        self.assertGreater(backend.scales[0], 1.02)
        self.assertGreater(backend.scales[-1] / backend.scales[-2], 1.04)
        self.assertLess(stats["isam_scale_sigma"], 0.12)

    def test_fallback_and_invalid_evidence_preserve_connected_graph(self):
        backend = KeyframeGraph({"graph-scale", "switches", "adaptive-cov"})
        poses = [pose(), pose(0.1), pose(0.2), pose(0.3)]
        backend.update(poses[:1], None, [], None, False)
        delta, stats = backend.update(poses[:2], (pose(0.3), None), [], None, False)
        self.assertIsNone(delta)
        self.assertTrue(stats["isam_rejected_step"])
        self.assertEqual(stats["isam_factors"], 3)
        invalid = [0, 2, pose(), np.nan]
        _, stats = backend.update(poses[:3], (pose(np.nan), None), [invalid], None, True)
        self.assertEqual(stats["isam_rejected_loops"], 1)
        self.assertFalse(stats["isam_wheel"])
        _, stats = backend.update(
            poses,
            (None, pose(0.1)),
            [],
            None,
            False,
            evidence=dict(depth_count=200, depth_ratio=np.nan, depth_mad=0.1),
        )
        self.assertFalse(stats["isam_depth_ratio_used"])
        np.testing.assert_allclose(backend.scales, 1.0, atol=1e-8)

    def test_switch_suppresses_bad_loop_and_preserves_good_loop(self):
        backend = KeyframeGraph({"switches"})
        poses = [pose(i * 0.1) for i in range(7)]
        for k in range(6):
            backend.update(poses[: k + 1], None, [], None, False)
        loops = [[0, 6, pose(0.6), 1.0], [1, 6, pose(0.1), 1.0]]
        _, stats = backend.update(poses, None, loops, None, False)
        first, second = stats["isam_switches"]
        self.assertGreater(first, 0.95)
        self.assertLess(second, 0.25)
        self.assertLess(abs(backend.previous[-1, 0, 3] - 0.6), 0.02)

    def test_deferred_gates_against_global_chain_without_local_feedback(self):
        backend = KeyframeGraph({"switches"})
        poses = [pose(0.14 * i) for i in range(24)]
        for i in range(23):
            delta, _ = backend.update(
                poses[: i + 1], (pose(0.1), None), [], None, False, deferred=True
            )
            np.testing.assert_allclose(delta @ poses[: i + 1], backend.previous, atol=1e-8)
        delta, stats = backend.update(
            poses, (pose(0.1), None), [[0, 23, pose(2.3), 1.0]], None, False, deferred=True
        )
        self.assertEqual(stats["isam_loops"], 1)
        np.testing.assert_allclose(delta[-1] @ poses[-1], pose(2.3), atol=1e-6)

    def test_singular_loop_keeps_the_valid_motion_factors(self):
        graph = KeyframeGraph({"graph-scale", "switches"})
        graph.update([pose()], None, [], None, False, deferred=True)
        self.assertEqual(graph.isam.params().getFactorization(), "QR")
        loop = [0, 1, pose(0.1), 1.0]

        def singular(*_):
            graph.accepted_loops.append(loop)
            raise RuntimeError(
                "Indeterminant linear system detected while working near variable x61"
            )

        with patch.object(graph, "_loops", side_effect=singular):
            delta, stats = graph.update(
                [pose(), pose(0.1)], (pose(0.1), pose(0.1)), [loop], None, False, deferred=True
            )
        self.assertTrue(stats["isam_singular"])
        self.assertTrue(stats["isam_wheel"] and stats["isam_visual"])
        self.assertEqual(stats["isam_rejected_loops"], 1)
        self.assertEqual(stats["isam_factors"], 4)
        self.assertEqual(graph.final_loops(), [])
        np.testing.assert_allclose(delta[-1], pose(), atol=1e-8)
        graph.update([pose(), pose(0.1), pose(0.2)], None, [], None, False, deferred=True)
        with patch.object(graph, "_loops", side_effect=RuntimeError("unrelated")):
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                graph.update(
                    [pose(), pose(0.1), pose(0.2), pose(0.3)],
                    None,
                    [[0, 3, pose(0.3), 1]],
                    None,
                    False,
                    deferred=True,
                )

    def test_final_loop_selection_uses_latest_estimate(self):
        backend = KeyframeGraph({"switches"})
        backend.update([pose()], None, [], None, False, deferred=True)
        _, stats = backend.update(
            [pose(), pose(0.1)], None, [[0, 1, pose(0.1), 1.0]], None, False, deferred=True
        )
        self.assertGreater(stats["isam_switches"][0], 0.99)
        self.assertEqual(len(backend.final_loops()), 1)
        # Later evidence moves the endpoint, suppressing this initially good edge.
        graph = g.NonlinearFactorGraph()
        graph.add(
            g.PriorFactorPose3(X(1), g.Pose3(pose(0.6)), g.noiseModel.Isotropic.Sigma(6, 1e-4))
        )
        backend.isam.update(graph, g.Values())
        self.assertEqual(backend.final_loops(), [])

    def test_adaptive_visual_covariance_respects_render_and_cycle_confidence(self):
        def estimate(experiments, confidence):
            backend = KeyframeGraph(experiments)
            backend.update([pose()], None, [], None, False)
            render = (pose(0.1), np.eye(6) * 1e4, np.zeros(6), 600)
            _, stats = backend.update(
                [pose(), pose(0.1)],
                (pose(0.1), pose(0.18)),
                [],
                render,
                False,
                evidence=dict(visual_confidence=confidence),
            )
            self.assertTrue(stats["isam_visual"])
            return backend.previous[-1, 0, 3]

        baseline = estimate((), 1.0)
        adaptive = estimate({"adaptive-cov"}, 1.0)
        weak = estimate({"adaptive-cov"}, 0.25)
        self.assertTrue(0.1 < weak < adaptive < baseline)


if __name__ == "__main__":
    unittest.main()
