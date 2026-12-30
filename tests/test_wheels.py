"""Scale from wheel odometry on synthetic drives."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/mapper"))

from wheels import WheelOdometry  # noqa: E402

OFFSET = (0.5, 0.1)


def drive(times):
    """A robot on a circle, with its camera away from the wheel base."""
    yaw = 0.3 * times
    base = np.column_stack((np.sin(yaw), 1 - np.cos(yaw)))
    dx, dy = OFFSET
    camera = base + np.column_stack(
        (dx * np.cos(yaw) - dy * np.sin(yaw), dx * np.sin(yaw) + dy * np.cos(yaw))
    )
    return np.column_stack((times, base, yaw)), camera


def step(camera, yaw, i, scale):
    """previous_from_current in OpenCV axes, as PnP sees it with depth off by 1 / scale."""
    turn = yaw[i] - yaw[i - 1]
    c, s = np.cos(yaw[i - 1]), np.sin(yaw[i - 1])
    forward, left = np.array([[c, s], [-s, c]]) @ (camera[i] - camera[i - 1]) / scale
    delta = np.eye(4)
    delta[:3, :3] = [[np.cos(turn), 0, -np.sin(turn)], [0, 1, 0], [np.sin(turn), 0, np.cos(turn)]]
    delta[:3, 3] = -left, 0, forward
    return delta


def odometry(rows):
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
        np.savetxt(file.name, rows)
        return WheelOdometry(file.name, OFFSET)


class WheelOdometryTests(unittest.TestCase):
    def test_length_comes_from_the_wheels_whatever_the_depth_scale(self):
        times = np.arange(0.1, 19.9, 0.1)
        wheels = odometry(drive(np.arange(0, 20, 0.05))[0])
        camera, yaw = drive(times)[1], 0.3 * times
        self.assertIsNone(wheels.update(times[0], None))
        for i in range(1, len(times)):
            scale = 1.3 if times[i] < 10 else 1.7
            motion = wheels.update(times[i], step(camera, yaw, i, scale))
            self.assertEqual(wheels.source, "points")
            np.testing.assert_allclose(motion, step(camera, yaw, i, 1.0), atol=1e-4)

    def test_rotation_and_direction_come_from_the_points(self):
        times = np.array([0.5, 1.0])
        rows, camera = drive(np.arange(0, 2, 0.05))[0], drive(times)[1]
        slipped = rows.copy()
        slipped[:, 3] *= 1.3
        wheels = odometry(slipped)
        wheels.update(times[0], None)
        seen = step(camera, 0.3 * times, 1, 2.0)
        motion = wheels.update(times[1], seen)
        self.assertEqual(wheels.source, "points")
        np.testing.assert_array_equal(motion[:3, :3], seen[:3, :3])
        across = np.cross(motion[:3, 3], seen[:3, 3])
        np.testing.assert_allclose(across, 0, atol=1e-9)

    def test_a_parked_robot_does_not_move(self):
        rows = np.column_stack((np.arange(0, 5.1, 0.05), np.zeros((102, 3))))
        wheels = odometry(rows)
        noise = np.eye(4)
        noise[0, 3] = 0.01
        wheels.update(0.1, None)
        for stamp in np.arange(0.2, 5, 0.1):
            np.testing.assert_allclose(wheels.update(stamp, noise), np.eye(4), atol=1e-12)

    def test_wheels_replace_a_motion_the_robot_did_not_make(self):
        times = np.arange(0.5, 10, 0.5)
        wheels = odometry(drive(np.arange(0, 10, 0.05))[0])
        camera, yaw = drive(times)[1], 0.3 * times
        wheels.update(times[0], None)
        for i in range(1, len(times)):
            truth = step(camera, yaw, i, 1.0)
            seen = {8: None, 12: truth.copy()}.get(i, truth)
            if i == 12:
                seen[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
            motion = wheels.update(times[i], seen)
            self.assertEqual(wheels.source, "wheels" if i in (8, 12) else "points")
            np.testing.assert_allclose(motion, truth, atol=2e-3)

    def test_missing_odometry_leaves_the_points_alone(self):
        rows = drive(np.arange(0, 20, 0.05))[0]
        wheels = odometry(rows[(rows[:, 0] < 8) | (rows[:, 0] > 12)])
        seen = np.eye(4)
        seen[2, 3] = 0.2
        for stamp in (7.9, 8.5, 9.0, 12.5):
            self.assertIs(wheels.update(stamp, seen), seen)
            self.assertIsNone(wheels.source)

    def test_invalid_odometry(self):
        rows, _ = drive(np.arange(0, 5, 0.05))
        for bad in (rows[:1], rows[:, :3], rows[::-1], rows * np.nan):
            with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
                np.savetxt(file.name, bad)
                self.assertRaises(ValueError, WheelOdometry, file.name)


if __name__ == "__main__":
    unittest.main()
