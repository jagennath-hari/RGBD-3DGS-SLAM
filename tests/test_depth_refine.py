"""Synthetic metric plane observed with translation and noisy scale."""

import unittest

import numpy as np

from src.mapper.depth_refine import refine_depth


class DepthRefinementTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((240, 320), 1.85, np.float32)
        self.intrinsics = (250, 250, 160, 120)
        self.pose = np.eye(4)
        self.pose[0, 3] = 0.1
        v, u = np.mgrid[20:220:20, 20:300:20]
        pixels = np.column_stack((u.ravel(), v.ravel()))
        points = np.column_stack(((pixels - [160, 120]) * 2 / 250, np.full(len(pixels), 2)))
        self.matches = pixels + [12.5, 0], pixels, points + self.pose[:3, 3]

    def refine(self, **kwargs):
        return refine_depth(self.matches, self.pose, self.depth, self.intrinsics, **kwargs)

    def test_correction_is_damped_and_conservative_when_split(self):
        corrected, previous = self.refine()
        self.assertIsNone(previous)
        self.assertEqual(corrected.dtype, np.float32)
        self.assertTrue(np.all((1.85 < corrected) & (corrected < 2)))
        half, previous = self.refine(split=True)
        self.assertEqual(previous.shape, (1, 1))
        self.assertLess(previous.item(), 1)
        np.testing.assert_allclose(half / previous, corrected, rtol=1e-6)
        np.testing.assert_array_equal(self.depth, np.float32(1.85))

    def test_spatial_correction_is_local_and_inverse_in_previous_view(self):
        self.depth[:, 160:] = 2.15
        adjusted, previous = self.refine(spatial=True, split=True)
        self.assertEqual(previous.shape, self.depth.shape)
        self.assertGreater(adjusted[120, 50], 1.85)
        self.assertLess(adjusted[120, 250], 2.15)
        self.assertLess(previous[120, 63], 1)
        self.assertGreater(previous[120, 263], 1)
        self.assertLess(np.abs(np.diff(adjusted / self.depth, axis=1)).max(), 0.001)

    def test_rejection_of_unreliable_pairs(self):
        self.pose[0, 3] = 0
        self.assertEqual(self.refine(), (None, None))
        self.pose[0, 3] = 0.1
        self.depth.fill(np.nan)
        self.assertEqual(self.refine(), (None, None))
        self.depth.fill(3.0)
        self.assertEqual(self.refine(), (None, None))
        self.depth.fill(1.85)
        self.matches = tuple(a[:24] for a in self.matches)
        self.assertEqual(self.refine(split=True), (None, None))
        self.matches = None
        self.assertEqual(self.refine(), (None, None))

    def test_translation_with_camera_rotation_and_bad_correspondences(self):
        c, s = np.cos(0.03), np.sin(0.03)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        self.pose[:3, :3] = rotation
        _, target, points = self.matches
        offset = self.pose[:3, 3]
        old = (points - offset) @ rotation.T + offset
        source = old[:, :2] * 250 / old[:, 2:] + [160, 120]
        target[::5] += 20
        self.matches = source, target, old
        adjusted, _ = self.refine()
        expected = 1.85 * (2.0 / 1.85) ** 0.6
        np.testing.assert_allclose(adjusted, expected, rtol=1e-6)
