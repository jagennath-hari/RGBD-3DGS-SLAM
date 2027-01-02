"""Incremental keyframe solver, RGB-D factor and covariance checks."""

import json
import sys
import unittest
from functools import partial
from importlib.util import find_spec
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
HAS_GTSAM = find_spec("gtsam") is not None
if HAS_GTSAM:
    import gtsam as g
    from gtsam.symbol_shorthand import X

    from keyframe_graph import KeyframeGraph, _render_factor, _render_system
    from xfeat_validation import validate_xfeat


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

    def test_xfeat_checks_the_solved_loop_against_independent_observations(self):
        # The tracker overestimates travel by 12 cm. Both candidate closures
        # differ from the tracked endpoint by the same amount.
        poses = np.stack([pose(i * 0.1) for i in range(7)])
        truth = 0.48
        intrinsics = (480.0, 480.0, 320.0, 240.0)
        xy = np.mgrid[-0.5:0.5:6j, -0.4:0.4:5j].reshape(2, -1).T
        old = np.column_stack((xy, 2.0 + xy[:, 0] ** 2))
        new = old - [truth, 0, 0]

        def project(points):
            return points[:, :2] / points[:, 2:] * intrinsics[:2] + intrinsics[2:]

        held = {0: (old, project(old), intrinsics, new, project(new), intrinsics)}
        validate = partial(validate_xfeat, poses, held)

        def solve(measured, validator):
            graph = KeyframeGraph()
            for k in range(6):
                graph.update(poses[: k + 1], None, [], None, False)
            delta, stats = graph.update(
                poses, None, [[0, 6, pose(measured), 1.0]], None, False, loop_validator=validator
            )
            return graph, delta, stats

        _, harmful, baseline = solve(0.72, None)
        self.assertEqual(baseline["isam_loops"], 1)
        self.assertGreater(harmful[-1, 0, 3], 0)

        graph, delta, rejected = solve(0.72, validate)
        self.assertEqual(rejected["isam_validation"][0]["reason"], "residual")
        self.assertEqual(rejected["isam_rejected_loops"], 1)
        self.assertIsNone(delta)
        self.assertEqual(graph.accepted_loops, [])
        self.assertEqual(graph.isam.getFactorsUnsafe().size(), 7)
        graph.update([*poses, pose(0.7)], None, [], None, False)
        np.testing.assert_allclose(graph.previous[-1], pose(0.7), atol=1e-7)

        graph, delta, accepted = solve(truth, validate)
        check = accepted["isam_validation"][0]
        self.assertEqual(check["reason"], "pass")
        self.assertLess(check["after"], check["before"])
        self.assertEqual(accepted["isam_loops"], 1)
        self.assertEqual(graph.isam.getFactorsUnsafe().size(), 8)
        endpoint = (delta @ poses)[-1, 0, 3]
        self.assertLess(abs(endpoint - truth), abs(poses[-1, 0, 3] - truth))

    def test_vetoed_loop_retries_motion_and_never_reappears(self):
        poses = [pose()]
        for i in range(1, 5):
            poses.append(pose(i * 0.1))
            self.backend.update(poses, None, [], None, False)
        poses.append(pose(0.5))
        loop = [0, 5, pose(0.39), 1.0]
        delta, stats = self.backend.update(
            poses,
            (pose(0.11), None),
            [loop],
            None,
            False,
            validate=lambda d, edges: dict(accepted=not edges),
        )
        self.assertEqual([c["loops"] for c in stats["isam_validation"]], [1, 0])
        self.assertEqual(stats["isam_loops"], 0)
        self.assertTrue(stats["isam_wheel"])
        self.assertEqual(self.backend.accepted_loops, [])
        self.assertEqual(self.backend.isam.getFactorsUnsafe().size(), 6)
        self.assertAlmostEqual(delta[-1, 0, 3], 0.01, places=5)
        poses = list(delta @ poses)
        self.backend.update(poses + [pose(0.61)], None, [], None, False)
        np.testing.assert_allclose(self.backend.previous[-1], pose(0.61), atol=1e-6)

    def test_validation_failure_keeps_only_the_tracked_step(self):
        delta, stats = self.backend.update(
            [pose(), pose(0.1)],
            (pose(0.12), None),
            [],
            None,
            False,
            validate=lambda d, edges: dict(accepted=False),
        )
        self.assertIsNone(delta)
        self.assertTrue(stats["isam_rejected_step"])
        self.assertFalse(stats["isam_wheel"])
        self.assertEqual(len(stats["isam_validation"]), 1)
        np.testing.assert_allclose(self.backend.previous[-1], pose(0.1), atol=1e-7)

    def test_loop_check_compares_with_sensor_solution_and_preserves_it_on_veto(self):
        poses = [pose()]
        calls = []

        def reject(motion, candidate, loops):
            calls.append((motion, candidate, len(loops)))
            return dict(accepted=False, reason="support")

        for i in range(1, 5):
            poses.append(pose(i * 0.1))
            self.backend.update(poses, None, [], None, False, loop_validator=reject)
        self.assertFalse(calls)
        poses.append(pose(0.5))
        delta, stats = self.backend.update(
            poses,
            (pose(0.11), None),
            [[0, 5, pose(0.39), 1.0]],
            None,
            False,
            loop_validator=reject,
        )
        ((motion, candidate, count),) = calls
        self.assertEqual(count, 1)
        self.assertAlmostEqual(motion[-1, 0, 3], 0.01, places=5)
        self.assertLess(candidate[-1, 0, 3], 0)
        np.testing.assert_allclose(delta, motion, atol=1e-7)
        self.assertTrue(stats["isam_wheel"])
        self.assertEqual(stats["isam_rejected_loops"], 1)
        self.assertEqual(stats["isam_loops"], 0)
        self.assertEqual(self.backend.isam.getFactorsUnsafe().size(), 6)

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


if __name__ == "__main__":
    unittest.main()
