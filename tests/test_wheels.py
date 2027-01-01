"""Scale from wheel odometry on synthetic drives."""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/mapper"))

from wheels import WheelDepth, WheelOdometry  # noqa: E402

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
        return WheelOdometry(file.name, OFFSET, mode="scale")


class WheelOdometryTests(unittest.TestCase):
    def test_exact_first_stamp_and_wrapped_heading(self):
        wheels = WheelOdometry(io.StringIO("0 0 0 3.12\n0.1 0 0 -3.12\n"))
        self.assertIsNotNone(wheels.camera(0))
        self.assertIsNotNone(wheels.camera(0.1))
        np.testing.assert_allclose(wheels.camera(0.05)[:3, 2], [-1, 0, 0], atol=1e-8)
        self.assertIsNone(wheels.camera(-0.001))
        self.assertIsNone(wheels.camera(0.101))

    def test_no_visual_direction_and_missing_matches_keep_wheel_displacement(self):
        for mode in ("graph", "filter", "scale"):
            wheels = WheelOdometry(io.StringIO("0 0 0 0\n.1 .05 0 0\n.2 .1 0 0"), mode=mode)
            wheels.update(0, None)
            for stamp, delta in ((0.1, np.eye(4)), (0.2, None)):
                with self.subTest(mode=mode, stamp=stamp):
                    result = wheels.update(stamp, delta)
                    self.assertEqual(wheels.source, "wheels")
                    np.testing.assert_allclose(result[:3, 3], [0, 0, 0.05])

    def test_keyframe_chains_keep_independent_scales_and_break_at_wheel_gaps(self):
        rows = "0 0 0 0\n.1 .05 0 0\n.2 .1 0 0\n.6 .3 0 0\n.7 .35 0 0"
        wheels = WheelOdometry(io.StringIO(rows))
        wheels.update(0, None)
        self.assertIsNone(wheels.keyframe_measurements())
        delta = np.eye(4)
        delta[2, 3] = 0.1
        for stamp in (0.1, 0.2):
            motion = wheels.update(stamp, delta)
            self.assertAlmostEqual(motion[2, 3], 0.05, delta=0.002)
        wheel, visual = wheels.keyframe_measurements()
        self.assertAlmostEqual(wheel[2, 3], 0.1)
        self.assertAlmostEqual(visual[2, 3], 0.2)
        self.assertIs(wheels.update(0.6, delta), delta)
        self.assertIsNone(wheels.keyframe_measurements())
        wheels.update(0.7, None)
        wheel, visual = wheels.keyframe_measurements()
        self.assertIsNone(visual)
        self.assertAlmostEqual(wheel[2, 3], 0.05)

    def test_scale_converges_then_rejects_an_encoder_jump(self):
        rows = np.column_stack((np.arange(21) / 10, np.arange(21) / 10, np.zeros((21, 2))))
        rows[-1, 1] += 0.8
        for mode in ("graph", "filter"):
            file = io.StringIO()
            np.savetxt(file, rows)
            file.seek(0)
            wheels = WheelOdometry(file, mode=mode)
            delta = np.eye(4)
            delta[2, 3] = 0.15
            wheels.update(0, None)
            for t in rows[1:-1, 0]:
                wheels.update(t, delta)
            wheels.keyframe_measurements()
            motion = wheels.update(2, delta)
            self.assertAlmostEqual(motion[2, 3], 0.1, delta=0.002)
            self.assertEqual(wheels.source, "visual")
            self.assertIsNone(wheels.keyframe_measurements())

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


def solve_translation(points, pixels, intrinsics, **_):
    """Least-squares PnP for a camera that does not turn, so the test needs no OpenCV."""
    if len(points) < 40:
        return None, 0
    fx, fy, cx, cy = intrinsics
    rays = (pixels - [cx, cy]) / [fx, fy]
    rows = np.zeros((len(points), 2, 3))
    rows[:, 0, 0] = rows[:, 1, 1] = 1
    rows[:, :, 2] = -rays
    target = rays * points[:, 2:] - points[:, :2]
    motion = np.eye(4)
    motion[:3, 3] = -np.linalg.lstsq(rows.reshape(-1, 3), target.ravel(), rcond=None)[0]
    return motion, len(points)


@patch.dict(sys.modules, orb_pnp=SimpleNamespace(solve_motion=solve_translation))
class WheelDepthTests(unittest.TestCase):
    """A camera driving at a wall, with predicted depth off by a factor that changes."""

    K = (500.0, 500.0, 320.0, 240.0)

    def drive(self, scales, *, missing=(), step=0.1):
        wall = np.random.default_rng(0).uniform([-1, -1, 4], [1, 1, 6], (200, 3))
        stamps = np.arange(0, len(scales), 0.1)
        rows = np.column_stack((stamps, stamps * step, 0 * stamps, 0 * stamps))
        file = io.StringIO()
        np.savetxt(file, rows)
        file.seek(0)
        wheels = WheelOdometry(file)

        def pixels(i):
            points = wall - [0, 0, i * step]
            return np.rint(points[:, :2] / points[:, 2:] * 500 + self.K[2:]), points[:, 2]

        def matcher(old, new):
            return (np.empty((0, 2)),) * 2 if new in missing else (pixels(old)[0], pixels(new)[0])

        estimate = WheelDepth(wheels, matcher, 0.2)
        result = []
        for i, scale in enumerate(scales):
            depth = np.zeros((480, 640), np.float32)
            uv, z = pixels(i)
            x, y = uv.astype(int).T
            depth[y, x] = z / scale
            # The fake images are only their index.
            result.append(estimate.update(float(i), i, depth, self.K))
        return np.array(result)

    def test_scale_belongs_to_the_current_image(self):
        scales = np.array([1.2] * 8 + [1.5] * 8)
        result = self.drive(scales)
        self.assertEqual(result[0], 1.0)
        np.testing.assert_allclose(result[5:8], 1.2, rtol=0.05)
        # The first image after the change already moves most of the way.
        self.assertGreater(result[8], 1.38)
        np.testing.assert_allclose(result[10:], 1.5, rtol=0.05)

    def test_keeps_the_scale_without_matches_or_motion(self):
        result = self.drive(np.full(9, 1.2), missing=(6,))
        # Without a measurement the estimate fades slowly toward the level of the scene.
        self.assertAlmostEqual(result[6], result[5], delta=0.03)
        still = self.drive(np.full(9, 1.2), step=0.001)
        np.testing.assert_array_equal(still, 1.0)

    def test_short_pnp_translations_cannot_ratchet_up_scale(self):
        # The wheel baseline spans four 4 cm steps. A burst of increasingly
        # underestimated PnP translations passes a frame-to-frame gate alone.
        scales = np.r_[np.full(100, 1.2), np.linspace(1.3, 4, 20), np.full(10, 1.2)]
        stamps = np.arange(len(scales)) * 0.05
        rows = np.column_stack((stamps, stamps * 0.8, 0 * stamps, 0 * stamps))
        estimate = WheelDepth(odometry(rows), None, 0.2)
        with patch.object(estimate, "_length", side_effect=0.16 / scales[4:]):
            result = [estimate.update(t, i, None, self.K) for i, t in enumerate(stamps)]
        self.assertLess(max(result), 2.0)
        self.assertAlmostEqual(result[-1], 1.2, delta=0.05)

    def test_recovers_from_a_lasting_jump_after_a_stable_stretch(self):
        scales = np.r_[np.full(1000, 1.2), np.full(200, 2.3)]
        stamps = np.arange(len(scales)) * 0.05
        rows = np.column_stack((stamps, stamps * 0.8, 0 * stamps, 0 * stamps))
        estimate = WheelDepth(odometry(rows), None, 0.2)
        with patch.object(estimate, "_length", side_effect=0.16 / scales[4:]):
            result = [estimate.update(t, i, None, self.K) for i, t in enumerate(stamps)]
        self.assertAlmostEqual(result[999], 1.2, delta=0.05)
        self.assertAlmostEqual(result[-1], 2.3, delta=0.1)

    def test_oscillation_below_baseline_bounds_retained_images(self):
        stamps = np.arange(100) * 0.05
        x = np.arange(100) % 2 * 0.04
        rows = np.column_stack((stamps, x, 0 * stamps, 0 * stamps))
        estimate = WheelDepth(odometry(rows), None, 0.2)
        for i, stamp in enumerate(stamps):
            self.assertEqual(estimate.update(stamp, i, None, self.K), 1.0)
        self.assertLessEqual(len(estimate.views), 16)
        self.assertEqual(estimate.views[-1][1], 99)


if __name__ == "__main__":
    unittest.main()
