import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
from pose_graph import ROTATION_SIGMA, TRANSLATION_SIGMA, inverse, optimize, wheel_edges


def random_poses(rng, count, turn, shift):
    out = np.tile(np.eye(4), (count, 1, 1))
    out[:, :3, :3] = Rotation.from_rotvec(rng.normal(size=(count, 3)) * turn).as_matrix()
    out[:, :3, 3] = rng.normal(size=(count, 3)) * shift
    return out


class PoseGraphTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n = 40
        angle = np.linspace(0, 2 * np.pi, n)
        self.truth = np.tile(np.eye(4), (n, 1, 1))
        self.truth[:, :3, :3] = Rotation.from_euler("y", angle[:, None]).as_matrix()
        self.truth[:, :3, 3] = np.column_stack((np.cos(angle) - 1, 0.1 * angle, np.sin(angle)))
        steps = inverse(self.truth[:-1]) @ self.truth[1:]
        noisy = steps @ random_poses(rng, n - 1, 0.02, 0.02)
        self.drifted = self.truth.copy()
        for k, step in enumerate(noisy):
            self.drifted[k + 1] = self.drifted[k] @ step
        self.steps = [[k, k + 1, step, 1.0] for k, step in enumerate(noisy)]

    def revisit(self, a, b):
        return [a, b, inverse(self.truth[a]) @ self.truth[b], 1.0]

    def error(self, poses):
        return np.linalg.norm(poses[:, :3, 3] - self.truth[:, :3, 3], axis=1)

    def test_exact_edges_recover_the_trajectory(self):
        edges = [self.revisit(k, k + 1) for k in range(39)] + [self.revisit(0, 39)]
        np.testing.assert_allclose(optimize(self.drifted, edges), self.truth, atol=1e-8)

    def test_a_revisit_removes_drift_and_keeps_the_first_pose(self):
        edges = self.steps + [self.revisit(0, 39), self.revisit(1, 39)]
        solved = optimize(self.drifted, edges)
        np.testing.assert_array_equal(solved[0], self.drifted[0])
        self.assertGreater(self.error(self.drifted)[-1], 0.1)
        self.assertLess(self.error(solved)[-1], 0.03)
        self.assertLess(self.error(solved).mean(), self.error(self.drifted).mean())

    def test_solution_is_stationary_with_mixed_weights(self):
        rng = np.random.default_rng(3)
        noise = random_poses(rng, 6, 0.03, 0.04)
        pairs = [(0, 11), (2, 9), (1, 6), (3, 10), (0, 7), (4, 11)]
        edges = [[k, k + 1, step, 0.05 if k == 5 else 1.0] for k, _, step, _ in self.steps[:11]]
        for (a, b), n in zip(pairs, noise):
            edges.append([a, b, inverse(self.truth[a]) @ self.truth[b] @ n, 1.0])
        solved = optimize(self.drifted[:12], edges, iterations=100)

        def cost(poses):
            total = 0
            for a, b, measured, weight in edges:
                error = np.linalg.inv(measured) @ np.linalg.inv(poses[a]) @ poses[b]
                turn = Rotation.from_matrix(error[:3, :3]).as_rotvec() / ROTATION_SIGMA
                square = turn @ turn + error[:3, 3] @ error[:3, 3] / TRANSLATION_SIGMA**2
                total += np.sqrt(1 + weight**2 * square)
            return total

        def slope(poses, k, axis, h=1e-5):
            values = []
            for sign in (h, -h):
                step = np.zeros(6)
                step[axis] = sign
                moved = poses.copy()
                moved[k] = poses[k] @ np.block(
                    [
                        [Rotation.from_rotvec(step[:3]).as_matrix(), step[3:, None]],
                        [np.zeros(3), 1],
                    ]
                )
                values.append(cost(moved))
            return (values[0] - values[1]) / (2 * h)

        before, after = (
            max(abs(slope(poses, k, axis)) for k in range(1, 12) for axis in range(6))
            for poses in (self.drifted[:12], solved)
        )
        self.assertGreater(before, 10)
        self.assertLess(after, before / 200)

    def test_a_wrong_revisit_has_a_bounded_pull(self):
        good = self.steps + [self.revisit(k, 39 - k) for k in range(5)]
        wrong = [5, 30, random_poses(np.random.default_rng(1), 1, 1, 3)[0], 1.0]
        moved = optimize(self.drifted, good + [wrong]) - optimize(self.drifted, good)
        self.assertLess(np.linalg.norm(moved[:, :3, 3], axis=1).max(), 0.15)

    def test_wheels_constrain_the_floor_and_pnp_recovers_tilt(self):
        wheel = np.eye(4)
        wheel[:3, 3] = [0.1, 0, 0.2]
        wheel[:3, :3] = Rotation.from_rotvec([0, 0.04, 0]).as_matrix()
        visual = np.eye(4)
        visual[:3, 3] = [0.05, 0.01, 0.4]
        visual[:3, :3] = Rotation.from_rotvec([0.01, 0.01, 0]).as_matrix()
        poses = [np.eye(4), wheel]
        fused = optimize(poses, wheel_edges(0, 1, wheel, visual))[1]
        np.testing.assert_allclose(fused[:3, 3], [0.1, 0.01, 0.2], atol=0.005)
        turn = Rotation.from_matrix(fused[:3, :3]).as_rotvec()
        self.assertAlmostEqual(turn[0], 0.01, places=3)
        self.assertTrue(0.01 < turn[1] < 0.025)
        weak = optimize(poses, wheel_edges(0, 1, wheel, visual, support=0.15))[1]
        self.assertLess(np.linalg.norm(weak - wheel), np.linalg.norm(fused - wheel))

    def test_wheel_only_interval_and_scalar_loop_constraint(self):
        wheel = np.eye(4)
        wheel[2, 3] = 0.1
        poses = np.tile(np.eye(4), (3, 1, 1))
        edges = wheel_edges(0, 1, wheel, None) + wheel_edges(1, 2, wheel, wheel)
        loop = wheel @ wheel
        edges.append([0, 2, loop, 1.0])
        np.testing.assert_allclose(optimize(poses, edges), [np.eye(4), wheel, loop], atol=1e-8)
        # A contradictory measurement gets limited influence in normalized units.
        slip = wheel.copy()
        slip[2, 3] = 3.0
        recovered = optimize(poses, edges + wheel_edges(0, 1, slip, None))
        self.assertLess(abs(recovered[1, 2, 3] - 0.1), 0.03)


if __name__ == "__main__":
    unittest.main()
