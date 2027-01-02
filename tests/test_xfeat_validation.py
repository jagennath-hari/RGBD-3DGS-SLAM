"""CPU checks for independent XFeat evidence on proposed loop corrections."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
from xfeat_validation import split_matches, validate_xfeat


class MatchSplitTests(unittest.TestCase):
    def setUp(self):
        self.xy = np.mgrid[10:640:20, 10:480:20].reshape(2, -1).T
        rng = np.random.default_rng(52)
        self.first, self.second = (rng.permutation(len(self.xy)) for _ in range(2))
        self.old = self.first % 7 != 0
        self.new = self.second % 5 != 0

    def split(self):
        return split_matches(
            self.first, self.second, self.old, self.new, self.xy, (480, 640, 3), 100
        )

    def test_held_indices_are_disjoint_valid_and_spatially_distributed(self):
        train, held = self.split()
        self.assertEqual(train.dtype, np.bool_)
        self.assertEqual(train.shape, self.first.shape)
        self.assertEqual(held.ndim, 1)
        self.assertTrue(12 <= len(held) <= 128)
        self.assertEqual(len(held), len(np.unique(held)))
        self.assertFalse(train[held].any())
        for valid in (self.old[self.first], self.new[self.second]):
            self.assertTrue(valid[held].all())
            self.assertGreaterEqual(valid[train].sum(), 100)
        pixels = self.xy[self.second[held]]
        self.assertTrue((np.ptp(pixels, axis=0) > [320, 240]).all())

    def test_keep_training_matches_when_one_direction_has_no_reserve(self):
        self.new[:] = False
        self.new[self.second[:111]] = True
        train, held = self.split()
        self.assertEqual(len(held), 0)
        self.assertTrue(train.all())

    def test_one_small_patch_is_insufficient_for_validation(self):
        self.xy = self.xy / 100 + 20
        _, held = self.split()
        self.assertEqual(len(held), 0)

    def test_dense_holdout_is_bounded_and_repeatable(self):
        self.old[:] = self.new[:] = True
        train, held = self.split()
        self.assertEqual(len(held), 128)
        self.assertEqual(train.sum() + len(held), len(self.first))
        np.testing.assert_array_equal(held, self.split()[1])


def pose(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def project(xyz, intrinsics):
    fx, fy, cx, cy = intrinsics
    return xyz[:, :2] / xyz[:, 2:] * [fx, fy] + [cx, cy]


class CrossViewTests(unittest.TestCase):
    def setUp(self):
        old_k, new_k = (480, 510, 310, 250), (550, 530, 320, 240)
        xy = np.mgrid[-1.0:1.0:8j, -0.7:0.7:8j].reshape(2, -1).T
        old_xyz = np.column_stack((xy, 2.5 + xy[:, 0] ** 2))
        step = pose([0.02, -0.03, 0.01], [0.12, -0.03, 0.04])
        new_xyz = (old_xyz - step[:3, 3]) @ step[:3, :3]
        old_uv = project(old_xyz, old_k)
        new_uv = project(new_xyz, new_k)
        self.held = {0: (old_xyz, old_uv, old_k, new_xyz, new_uv, new_k)}
        self.loops = [(0, 1, step, 1.0)]
        old = pose([0.1, -0.3, 0.05], [1.5, -0.5, 0.75])
        true = np.stack([old, old @ step])
        self.poses = true.copy()
        self.poses[1, :3, 3] += [0.03, -0.01, 0.0]
        self.motion = np.stack([np.eye(4), np.eye(4)])
        self.corrected = true @ np.linalg.inv(self.poses)

    def check(self, motion, candidate):
        return validate_xfeat(self.poses, self.held, motion, candidate, self.loops)

    def test_bidirectional_reprojection_with_different_intrinsics(self):
        result = self.check(self.motion, self.corrected)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["reason"], "pass")
        self.assertEqual(result["views"], 2)
        self.assertGreater(result["before"], 1)
        self.assertAlmostEqual(result["after"], 0, places=6)
        bad = self.check(self.corrected, self.motion)
        self.assertFalse(bad["accepted"])
        self.assertEqual(bad["reason"], "residual")
        self.assertGreater(bad["after"], bad["before"])

    def test_common_world_transform_does_not_change_the_score(self):
        world = pose([-0.25, 0.4, 0.2], [3.0, -2.0, 1.0])
        expected = self.check(self.motion, self.corrected)
        actual = self.check(world @ self.motion, world @ self.corrected)
        self.assertEqual(actual["accepted"], expected["accepted"])
        for key in ("before", "after"):
            self.assertAlmostEqual(actual[key], expected[key], places=6)

    def test_sparse_outliers_do_not_override_the_consensus(self):
        self.held[0][4][::10] += [120, -50]
        result = self.check(self.motion, self.corrected)
        self.assertTrue(result["accepted"])
        self.assertLess(result["after"], result["before"])

    def test_missing_correspondences_fail_closed(self):
        self.held.clear()
        result = self.check(self.motion, self.corrected)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "support")

    def test_large_drift_does_not_hide_a_partial_improvement(self):
        motion, candidate = self.motion.copy(), self.motion.copy()
        motion[1, 0, 3] = 0.5
        candidate[1, 0, 3] = 0.3
        result = self.check(motion, candidate)
        self.assertGreater(result["after"], 32)
        self.assertTrue(result["accepted"])
        self.assertFalse(self.check(candidate, motion)["accepted"])

    def test_insufficient_matches_fail_closed(self):
        self.held[0] = tuple(v[:11] if isinstance(v, np.ndarray) else v for v in self.held[0])
        self.assertEqual(self.check(self.motion, self.corrected)["reason"], "support")

    def test_behind_camera_points_cannot_confirm_even_an_unchanged_pose(self):
        self.held[0][0][:, 2] *= -1
        result = self.check(self.corrected, self.corrected)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["reason"], "support")


class FusionTests(unittest.TestCase):
    def compare(self, actual, measured, *, odometry=True):
        from loop_depth import depth_view
        from xfeat_validation import validate_fusion

        k = (250, 250, 160, 120)
        observed = pose([0, 0, 0], actual)
        loop = pose([0, 0, 0], measured)
        poses = np.stack((np.eye(4), observed))
        motion = np.stack((np.eye(4), np.eye(4)))
        trial = np.stack((np.eye(4), loop @ np.linalg.inv(observed)))
        # Simulate a repeated pattern. Every held match supports the same
        # incorrect loop, even when the independent surface or wheels disagree.
        xy = np.mgrid[-0.6:0.6:8j, -0.5:0.5:8j].reshape(2, -1).T
        a = np.column_stack((xy, np.full(len(xy), 2.0)))
        b = a - measured
        held = {0: (a, project(a, k), k, b, project(b, k), k)}
        views = [depth_view(np.full((240, 320), z), k, 0.2) for z in (2.0, 2.0 - actual[2])]
        wheels = [None, observed if odometry else None]
        return validate_fusion(poses, held, views, wheels, motion, trial, [(0, 1, loop, 1.0)])

    def test_depth_disproves_an_optically_consistent_loop_without_wheels(self):
        check = self.compare([0, 0, 0.2], [0, 0, 0.38], odometry=False)
        self.assertTrue(check["xfeat"]["accepted"])
        self.assertEqual(check["wheel"]["reason"], "unavailable")
        self.assertEqual(check["reason"], "depth")
        self.assertFalse(check["accepted"])

    def test_wheels_detect_lateral_motion_along_a_featureless_plane(self):
        check = self.compare([0.1, 0, 0], [0.2, 0, 0])
        self.assertTrue(check["xfeat"]["accepted"])
        self.assertTrue(check["depth"]["accepted"])
        self.assertEqual(check["reason"], "wheel")
        self.assertFalse(check["accepted"])
        missing = self.compare([0.1, 0, 0], [0.2, 0, 0], odometry=False)
        self.assertTrue(missing["accepted"])
