"""Independent RGB-D turn sampling with known camera mounting angles."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
from wheel_tilt import TurnSampler  # noqa: E402

try:
    import cv2
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None, "OpenCV required for wheel turn sampling")
class TurnSamplerTests(unittest.TestCase):
    def setUp(self):
        self.k = (420.0, 410.0, 240.0, 160.0)
        self.rgb = np.random.default_rng(42).integers(256, size=(320, 480, 3), dtype=np.uint8)
        self.rgb = cv2.GaussianBlur(self.rgb, (5, 5), 1)
        self.z = np.full(self.rgb.shape[:2], 3.0, dtype=np.float32)

    def wheel(self, angle):
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(np.array([0.0, angle, 0.0]))[0]
        return pose

    def test_recovers_camera_down_on_left_and_right_turns(self):
        down = np.array([0.04, 1.0, 0.12])
        down /= np.linalg.norm(down)
        fx, fy, cx, cy = self.k
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        for angle in (0.15, -0.15):
            with self.subTest(angle=angle):
                sampler = TurnSampler()
                sampler.update(0.0, np.eye(4), self.rgb, self.z, self.k)
                # Pure rotation changes the projected texture even without a
                # translation baseline. Each view may have a distinct depth scale.
                rotation = cv2.Rodrigues(-angle * down)[0]
                homography = k @ rotation @ np.linalg.inv(k)
                rgb = cv2.warpPerspective(self.rgb, homography, (480, 320))
                axis = sampler.update(0.4, self.wheel(angle), rgb, self.z * 1.25, self.k)
                self.assertIsNotNone(axis)
                np.testing.assert_allclose(axis, down, atol=0.02)
                sampler.reset()
                self.assertIsNone(sampler.update(0.6, np.eye(4), self.rgb, self.z, self.k))

    def test_straight_motion_gaps_and_large_jumps_produce_no_samples(self):
        sampler = TurnSampler()
        for t, yaw in [(0, 0.0), (0.3, 0.01), (1.4, 0.15), (1.5, 1.5)]:
            self.assertIsNone(sampler.update(t, self.wheel(yaw), self.rgb, self.z, self.k))

    def test_wrong_wheel_motion_and_unusable_images_are_rejected(self):
        for rgb, z in [(self.rgb, self.z), (self.rgb, self.z * 0), (self.rgb * 0, self.z)]:
            sampler = TurnSampler()
            sampler.update(0.0, np.eye(4), rgb, z, self.k)
            self.assertIsNone(sampler.update(0.4, self.wheel(0.15), rgb, z, self.k))
