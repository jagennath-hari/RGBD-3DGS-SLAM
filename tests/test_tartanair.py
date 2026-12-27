"""Dataset-free tests for the left-front TartanAir V2 adapter."""

import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

adapter = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/prepare-tartanair.py"))


def packed(depth):
    bgra = np.asarray(depth, dtype="<f4").view(np.uint8)
    return bgra.reshape(*depth.shape, 4)[..., [2, 1, 0, 3]]


class TartanAirTest(unittest.TestCase):
    def test_metric_depth_rejects_invalid_and_overflow_without_saturation(self):
        z = np.array([[1, 1.25, 13.1068, 14, 0, -1, np.nan, np.inf]])
        depth, bad, overflow = adapter["encode_depth"](packed(z))
        self.assertEqual(depth.dtype, np.uint16)
        self.assertEqual((bad, overflow), (4, 1))
        np.testing.assert_array_equal(depth, [[5000, 6250, 65534, 0, 0, 0, 0, 0]])

    def test_world_from_optical(self):
        pose = adapter["world_from_optical"](np.array([[1, 2, 3, 0, 0, 0, 1.0]]))[0]
        np.testing.assert_array_equal(pose[:3, 3], [2, 1, -3])
        np.testing.assert_array_equal(pose[:3, :3], [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        with self.assertRaises(ValueError):
            adapter["world_from_optical"](np.zeros((1, 7)))

    def test_cropped_reprojection(self):
        source = np.zeros((480, 640), np.uint16)
        target = np.zeros_like(source)
        source[240, 320] = 5000
        target[240, 400] = 10000
        transform = np.eye(4)
        transform[:3, 3] = [0.5, 0, 1]
        np.testing.assert_array_equal(
            adapter["reprojection_errors"](source, target, transform), [0]
        )

    def test_cropped_rgb_and_offline_reference_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "P003"
            target = Path(tmp) / "out"
            target.mkdir()
            for name in ("image_lcam_front", "depth_lcam_front", "imu"):
                (folder / name).mkdir(parents=True)
            times = np.array([0, 0.1], dtype=np.float32)
            np.save(folder / "imu/cam_time.npy", times)
            np.savetxt(folder / "pose_lcam_front.txt", [[0, 0, 0, 0, 0, 0, 1]] * 2)
            rgb = np.zeros((640, 640, 3), dtype=np.uint8)
            rgb[[80, 559]] = [13, 44, 92]
            for i in range(2):
                stem = f"{i:06d}_lcam_front"
                Image.fromarray(rgb).save(folder / "image_lcam_front" / f"{stem}.png")
                Image.fromarray(packed(np.ones((640, 640)))).save(
                    folder / "depth_lcam_front" / f"{stem}_depth.png"
                )
            with patch.dict(adapter["TRAJECTORIES"], P003=2):
                stats = adapter["prepare"](folder, target)
            self.assertEqual(stats["frames"], 2)
            self.assertEqual(stats["within_5cm"], 1)
            for name in ("rgb", "depth", "groundtruth"):
                np.testing.assert_allclose(np.loadtxt(target / f"{name}.txt", usecols=0), times)
            self.assertEqual(
                (target / "rgb.txt").read_text().splitlines()[0], "0.000000000 rgb/000000.png"
            )
            with Image.open(target / "rgb/000001.png") as image:
                np.testing.assert_array_equal(np.asarray(image), rgb[80:560])
            with Image.open(target / "depth/000000.png") as image:
                np.testing.assert_array_equal(np.asarray(image), np.full((480, 640), 5000))
