"""CPU checks for prediction comparisons and mixed-precision failure cases."""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docker" / "splatslam"))
from benchmark import difference, measure
from stream import HEIGHT, WIDTH, finish, write_frame


class DepthComparisonTest(unittest.TestCase):
    camera = (500.0, 510.0, 320.0, 240.0)

    def test_depth_and_camera_errors_use_reference_units(self):
        result = difference(
            np.array([1.0, 3.0]), (505, 510, 320, 241.5), np.array([1.0, 2.0]), self.camera
        )
        self.assertAlmostEqual(result["mae_m"], 0.5)
        self.assertAlmostEqual(result["abs_rel"], 0.25)
        self.assertAlmostEqual(result["p95_rel"], 0.475)
        self.assertAlmostEqual(result["focal_rel"], 0.01)
        self.assertAlmostEqual(result["principal_px"], 1.5)

    def test_invalid_prediction_fails_instead_of_masking(self):
        for value in (np.inf, np.nan, 0.0, -1.0):
            with self.assertRaises(ValueError):
                difference(np.array([1.0, value]), self.camera, np.ones(2), self.camera)

    def run_packets(self, cache, name, stamp=1, pixel=0):
        pipe = io.BytesIO()
        image = np.full((HEIGHT, WIDTH, 3), pixel, np.uint8)
        depth = np.ones((HEIGHT, WIDTH), dtype=np.float32)
        for i, ms in enumerate([999, 888, 777, 10, 20]):
            write_frame(pipe, stamp + i, image, depth, 100, 3 * 2**20, self.camera, ms)
        finish(pipe)
        pipe.seek(0)
        with patch("benchmark.subprocess.Popen") as launch:
            child = launch.return_value.__enter__.return_value
            child.stdout = pipe
            child.returncode = 0
            return measure(name, [], cache)

    def test_same_frames_and_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            self.run_packets(cache, "fp32")
            result = self.run_packets(cache, "trt-balanced")
            self.assertEqual(result["abs_rel"]["mean"], 0.0)
            self.assertEqual(result["median_ms"], 15.0)
            self.assertEqual(result["sampled_device_peak_mib"], 3.0)
            self.assertEqual(result["frames"], 5)
            for changed in (dict(stamp=2), dict(pixel=1)):
                with self.assertRaisesRegex(ValueError, "Different RGB input"):
                    self.run_packets(cache, "trt-balanced", **changed)


if __name__ == "__main__":
    unittest.main()
