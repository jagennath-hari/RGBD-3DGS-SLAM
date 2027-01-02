"""Synthetic planar scenes for the feature-independent loop check."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
from loop_depth import check_depth, depth_view


def plane(camera, k):
    """Intersect optical rays with a tilted plane in the world frame."""
    y, x = np.mgrid[:240, :320]
    fx, fy, cx, cy = k
    rays = np.stack(((x - cx) / fx, (y - cy) / fy, np.ones_like(x)), axis=-1)
    normal = np.array([0.3, -0.2, 1.0])
    return (2.5 - camera[:3, 3] @ normal) / (rays @ (camera[:3, :3].T @ normal))


class LoopDepthTests(unittest.TestCase):
    def setUp(self):
        self.poses = np.stack([np.eye(4), np.eye(4)])
        self.poses[1, :3, :3] = Rotation.from_rotvec([0.02, 0.04, -0.03]).as_matrix()
        self.poses[1, :3, 3] = [0.16, 0.01, 0.22]
        self.ks = [(240, 250, 159, 120), (270, 260, 150, 125)]
        self.views = [depth_view(plane(pose, k), k, 0.2) for pose, k in zip(self.poses, self.ks)]
        self.correct = np.stack([np.eye(4), np.eye(4)])
        self.drift = self.correct.copy()
        self.drift[1, 2, 3] = 0.08

    def check(self, baseline, trial):
        result = check_depth(self.views, self.poses, baseline, trial, [(0, 1, None, None)])
        json.dumps(result, allow_nan=False)
        return result

    def test_optical_axis_drift_and_its_inverse(self):
        good = self.check(self.drift, self.correct)
        self.assertTrue(good["accepted"])
        self.assertEqual(good["views"], 2)
        self.assertGreater(good["samples"], 1000)
        self.assertLess(good["after"], 0.0001)
        bad = self.check(self.correct, self.drift)
        self.assertEqual(bad["reason"], "residual")
        self.assertFalse(bad["accepted"])
        self.assertAlmostEqual(bad["after"], good["before"])

    def test_occlusion_patch_and_invalid_pixels(self):
        k = self.ks[1]
        depth = plane(self.poses[1], k)
        depth[:60, :60] = 0.6
        depth[80:120, :50] = np.nan
        depth[110:155, 200:] = np.inf
        self.views[1] = depth_view(depth, k, 0.2)
        self.assertTrue(self.check(self.drift, self.correct)["accepted"])
        self.assertFalse(self.check(self.correct, self.drift)["accepted"])

    def test_large_initial_disagreement_is_marked_uncertain(self):
        self.drift[1, 2, 3] = 0.4
        result = self.check(self.drift, self.correct)
        self.assertGreater(result["before"], 0.075)
        self.assertEqual(result["reason"], "uncertain")
        self.assertTrue(result["accepted"])

    def test_strong_pixel_evidence_only_relaxes_small_depth_disagreements(self):
        def trial(drift):
            self.drift[1, 2, 3] = drift
            return check_depth(
                self.views, self.poses, self.correct, self.drift, [(0, 1, None, None)], strong=True
            )

        self.assertTrue(trial(0.02)["accepted"])
        self.assertFalse(self.check(self.correct, self.drift)["accepted"])
        self.assertFalse(trial(0.15)["accepted"])

    def test_lost_overlap_or_missing_depth_cannot_confirm_a_loop(self):
        self.drift[1, 0, 3] = 5.0
        self.assertEqual(self.check(self.correct, self.drift)["reason"], "support")
        self.views[0] = depth_view(np.zeros((240, 320)), self.ks[0], 0.2)
        self.assertFalse(self.check(self.correct, self.correct)["accepted"])
        self.views[0] = None
        self.assertFalse(self.check(self.correct, self.correct)["accepted"])

    def test_one_small_patch_is_not_enough(self):
        z = np.zeros((480, 640, 1), np.float32)
        z[:120, :120] = 2
        self.views = [depth_view(z, k, 0.2) for k in self.ks]
        self.poses = self.correct
        self.assertEqual(self.check(self.correct, self.correct)["reason"], "support")
