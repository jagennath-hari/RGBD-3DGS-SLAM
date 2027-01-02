"""Independent checks of wheel consistency during loop validation."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
from loop_wheel import check_wheels


def pose(z=0, *, yaw=0):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
    result[2, 3] = z
    return result


class WheelConsistencyTests(unittest.TestCase):
    def setUp(self):
        self.wheels = [None, pose(0.2, yaw=20), pose(0.25)]
        # Relative yaw crosses 180 degrees in world coordinates.
        start = pose(yaw=175)
        middle = start @ self.wheels[1]
        self.path = np.stack([start, middle, middle @ self.wheels[2]])
        self.same = np.stack([pose()] * 3)

    def check(self, candidate, motion=None):
        loops = [(0, 2, None, None), (1, 2, None, None)]
        return check_wheels(
            self.wheels, self.path, self.same if motion is None else motion, candidate, loops
        )

    def test_reject_new_disagreement_but_keep_correction_toward_wheels(self):
        for change, component in [(pose(0.08), "translation"), (pose(yaw=10), "yaw")]:
            wrong = self.same.copy()
            # Apply the yaw around the camera centre, away from the world origin.
            wrong[-1] = self.path[-1] @ change @ np.linalg.inv(self.path[-1])
            result = self.check(wrong)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["component"], component)
            self.assertEqual(result["segments"], 2)
            self.assertAlmostEqual(result["before"], 0)
            self.assertTrue(self.check(self.same, wrong)["accepted"])

    def test_ignore_world_transform_and_height_change(self):
        common = pose(1.8, yaw=15) @ self.same
        common[-1, 1, 3] += 0.2
        result = self.check(common)
        self.assertTrue(result["accepted"])
        self.assertAlmostEqual(result["after"], 0)

    def test_earlier_motion_is_checked_but_never_across_gaps(self):
        wrong = self.same.copy()
        wrong[0] = pose(0.1)
        self.assertFalse(self.check(wrong)["accepted"])
        self.wheels[1] = None
        result = self.check(wrong)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["segments"], 1)

    def test_missing_or_unreliable_latest_step_abstains(self):
        for step in [None, pose(np.nan), pose(1.2), pose(yaw=75)]:
            self.wheels[-1] = step
            result = self.check(self.same)
            self.assertTrue(result["accepted"])
            self.assertEqual(result["reason"], "unavailable")
        self.wheels = []
        self.assertEqual(self.check(self.same)["segments"], 0)

    def test_nonfinite_correction_fails_closed(self):
        bad = self.same.copy()
        bad[-1, 2, 3] = np.nan
        result = self.check(bad)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "invalid")

    def test_corroboration_allows_modest_slip_only(self):
        steps = [None, pose(0.2)]
        path = np.stack([pose(), steps[1]])
        before = self.same[:2]
        after = np.stack([pose(), pose(0.025)])
        edges = [(0, 1, None, None)]
        self.assertFalse(check_wheels(steps, path, before, after, edges)["accepted"])
        for shift, expected in [(0.025, True), (0.05, False)]:
            after[1] = pose(shift)
            result = check_wheels(steps, path, before, after, edges, corroborated=True)
            self.assertEqual(result["accepted"], expected)

    def test_bound_cumulative_travel_even_when_wheels_return_to_start(self):
        for outward, inward in [(pose(0.6), pose(-0.6)), (pose(yaw=-40), pose(yaw=40))]:
            self.wheels = [None, outward, inward]
            self.assertEqual(self.check(self.same)["segments"], 1)
