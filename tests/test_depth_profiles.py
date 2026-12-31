"""Camera scale isolation and synthetic wheel-odometry calibration."""

import tempfile
import unittest

import numpy as np

from src.shared.depth_profiles import identity, load, save
from scripts.wheel_scale import estimate


class ProfileTests(unittest.TestCase):
    def test_profile_identity(self):
        k = (517, 516, 318, 255)
        key = identity("front", "foundationgeo", k)
        with tempfile.TemporaryDirectory() as folder:
            save(folder, key, 1.261, dict(images=8))
            self.assertEqual(load(folder, key), 1.261)
            for other in (
                identity("rear", "foundationgeo", k),
                identity("front", "foundationgeo-trt", k),
                identity("front", "foundationgeo", (518, *k[1:])),
                dict(key, model_spec="different"),
            ):
                with self.assertRaises(ValueError):
                    load(folder, other)
            for invalid in (float("nan"), 0.0, float("inf"), True):
                with self.assertRaises(ValueError):
                    save(folder, key, invalid, {})
            self.assertEqual(load(folder, key), 1.261)

    def test_turning_wheel_base_with_sensor_offset_and_slip(self):
        times = np.arange(161) / 20
        yaw = times / 2
        wheel = np.column_stack((times, np.sin(yaw), 1 - np.cos(yaw), yaw))
        xy = wheel[:, 1:3] + 0.5 * np.column_stack((np.cos(yaw), np.sin(yaw)))
        rows = []
        for stamp, position in zip(times, xy):
            pose = np.eye(4)
            pose[:2, 3] = position / 1.261
            rows.append(dict(timestamp=stamp, world_from_cv=pose))
        wheel[80, 1] += 1
        self.assertAlmostEqual(estimate(rows, wheel, (0.5, 0))["multiplier"], 1.261)
        for invalid in (wheel[:3], wheel[::-1], wheel[::20], wheel * [1, 0, 0, 1]):
            with self.assertRaises(ValueError):
                estimate(rows, invalid)
