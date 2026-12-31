"""Track continuity and rejection at the mapper boundary."""

import unittest

import numpy as np

from src.mapper.landmarks import LandmarkTracks, pnp_weight


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.tracks = LandmarkTracks(joint_depth=True)
        self.depth = np.full((120, 160), 2.0, dtype=np.float32)
        self.k = (100, 100, 80, 60)
        self.motion = np.eye(4)
        self.motion[0, 3] = 0.02

    def test_guard_checks_inverse_pose_and_depth_agreement(self):
        y, x = np.mgrid[10:110:4, 10:150:4]
        uv = np.column_stack([x.ravel(), y.ravel()])
        points = np.column_stack([(uv - self.k[2:]) * 0.02, self.depth[y, x].ravel()])
        delta = np.eye(4)
        delta[0, 3] = 0.08
        points[:, 0] += delta[0, 3]
        matches = (uv + [4, 0], uv, points)
        self.assertEqual(pnp_weight(matches, delta, self.depth, self.k), 100)
        self.assertEqual(pnp_weight(matches, np.linalg.inv(delta), self.depth, self.k), 0)
        self.assertEqual(pnp_weight(matches, delta, self.depth * 2, self.k), 0)
        self.assertEqual(pnp_weight(None, delta, self.depth, self.k), 0)
        cluster = tuple(np.repeat(a[:1], 300, axis=0) for a in matches)
        self.assertEqual(pnp_weight(cluster, delta, self.depth, self.k), 0)
        self.depth[:, :80] = np.nan
        self.assertAlmostEqual(pnp_weight(matches, delta, self.depth, self.k), 100 / 3)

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
