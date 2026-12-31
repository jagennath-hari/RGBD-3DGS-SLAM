"""Track continuity and rejection at the mapper boundary."""

import unittest

import numpy as np

from src.mapper.landmarks import LandmarkTracks


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.tracks = LandmarkTracks(joint_depth=True)
        self.depth = np.full((120, 160), 2.0, dtype=np.float32)
        self.k = (100, 100, 80, 60)
        self.motion = np.eye(4)
        self.motion[0, 3] = 0.02

    def matches(self, shift):
        v, u = np.mgrid[10:110:5, 10:150:5]
        source = np.column_stack([u.ravel() - shift, v.ravel()])
        points = np.column_stack([(source - [80, 60]) * 0.02, np.full(len(source), 2.0)])
        return source, source - [1, 0], points

    def update(self, shift, keyframe=None, scale=None):
        return self.tracks.update(
            self.matches(shift), self.motion, self.depth, self.k, keyframe, scale
        )

    def test_chain_retains_original_landmark_and_bounds_budget(self):
        self.update(0, keyframe=0)
        self.update(1)
        index, data, refine = self.update(2)
        self.assertEqual(index, 0)
        self.assertTrue(refine)
        self.assertEqual(len(data), 256)
        projected = data[:, :2] * 50 + [80, 60]
        np.testing.assert_allclose(projected, data[:, 3:] + [3, 0], atol=1e-5)
        self.assertEqual(self.update(3, keyframe=3)[0], 3)

    def test_rejected_pair_or_occlusion_resets_chain(self):
        self.assertIsNone(self.update(0))
        self.assertIsNotNone(self.update(0, keyframe=0))
        self.assertIsNone(self.tracks.update(None, None, self.depth, self.k))
        self.assertIsNone(self.update(1))
        self.depth.fill(3.0)
        self.assertIsNone(self.update(0, keyframe=2))

    def test_deformation_follows_owner_depth(self):
        _, data, _ = self.update(0, keyframe=0, scale=np.array([[1.02]]))
        np.testing.assert_allclose(data[:, 2], 2.04)
