"""TUM gravity sampling, including gaps, motion and isolated sensor spikes."""

import io
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))

from accelerometer import Accelerometer  # noqa: E402


def sensor(rows):
    data = io.StringIO()
    np.savetxt(data, rows)
    data.seek(0)
    return Accelerometer(data)


class AccelerometerTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.column_stack((np.arange(20) * 0.01, np.tile([0.2, 9.4, -1.5], (20, 1))))

    def test_apparent_down_and_causal_median(self):
        baseline = sensor(self.rows).sample(0.14)
        self.rows[8, 1:] = 20.0
        self.rows[15:, 1:] = -15.0
        down, sigma = sensor(self.rows).sample(0.14)
        np.testing.assert_allclose(down, [0.2, 9.4, 1.5])
        self.assertGreater(sigma, 0.0)
        self.assertEqual(sigma, baseline[1])

    def test_no_observation_at_startup_or_during_gaps(self):
        stream = sensor(self.rows)
        for stamp in (-0.01, 0.02, 0.25):
            self.assertIsNone(stream.sample(stamp))
        self.assertIsNone(sensor(np.delete(self.rows, range(8, 15), axis=0)).sample(0.19))

    def test_motion_weighting_and_rejection(self):
        quiet = sensor(self.rows).sample(0.19)[1]
        self.rows[13:, 1] += 0.6
        self.assertGreater(sensor(self.rows).sample(0.19)[1], quiet)
        self.rows[13:, 1] += 1.2
        self.assertIsNone(sensor(self.rows).sample(0.19))
        self.rows[:, 1:] = [0.0, 13.0, 0.0]
        self.assertIsNone(sensor(self.rows).sample(0.19))
        self.rows[:, 1:] = [0.0, 0.0, 0.0]
        self.assertIsNone(sensor(self.rows).sample(0.19))

    def test_format_and_time_order(self):
        for rows in (self.rows[:, :3], self.rows[::-1], self.rows[[0, 0]], self.rows * np.nan):
            with self.assertRaises(ValueError):
                sensor(rows)
