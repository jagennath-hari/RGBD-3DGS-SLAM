"""Exercise feature transport and multi-view fusion without CUDA or model weights."""

import io
import unittest

import numpy as np

from src.mapper.semantics.regions import RegionMap, components, project_visible
from src.shared.stream import FEATURE_SHAPE, HEIGHT, WIDTH, finish, read_frame, write_frame


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((4, 6, 3), np.uint8)
        self.depth = np.ones((4, 6), np.float32)
        self.grid = np.zeros((4, 6, 2), np.float32)
        self.grid[:, :3, 0] = 1
        self.grid[:, 3:, 1] = 1
        y, x = np.indices(self.depth.shape)
        self.means = np.column_stack([x.ravel(), y.ravel(), self.depth.ravel()])
        self.visible = np.ones(len(self.means), bool)
        self.pose = np.eye(4)
        self.camera = (1, 1, 0, 0)
        self.regions = RegionMap(len(self.means))

    def observe(self):
        labels, features = components(self.rgb, self.depth, self.grid)
        rows, groups = project_visible(
            self.means, self.visible, self.pose, self.camera, self.depth, labels
        )
        self.regions.associate(rows, groups, features)

    def test_split_and_clone_keep_parent_identity_and_discount_split_votes(self):
        for _ in range(3):
            self.observe()
        left, right = self.regions.ids[[0, -1]]
        self.regions.resize(self.means[:, 0] < 3, 3, np.array([23, 23, 0]), split_count=1)
        np.testing.assert_array_equal(self.regions.ids[-3:], [right, right, left])
        np.testing.assert_array_equal(self.regions.support[-3:], [2, 2, 3])
        self.assertEqual(set(self.regions.prototypes), {left, right})

    def test_depth_and_descriptor_boundaries(self):
        self.observe()
        left, right = self.regions.ids[[0, -1]]
        self.assertNotEqual(left, right)
        self.assertEqual(self.regions.summary()["assigned"], 24)
        self.grid[:, 3:] = self.grid[:, :3]
        self.depth[:, 3:] = 3
        labels, _ = components(self.rgb, self.depth, self.grid)
        self.assertNotEqual(labels[0, 0], labels[0, -1])

    def test_persistent_ids_on_reprojection_and_ambiguous_merge(self):
        # Both sides are similar to the new feature, but separated initially.
        self.grid[:, :3] = (0.8, 0.6)
        self.grid[:, 3:] = (0.8, -0.6)
        self.observe()
        initial = self.regions.ids.copy()
        self.means[:, 0] += 2
        self.pose[0, 3] += 2
        self.observe()
        np.testing.assert_array_equal(self.regions.ids, initial)
        self.assertEqual(self.regions.summary()["confirmed"], 24)
        self.assertEqual(self.regions.summary()["agreement"], 1.0)
        self.grid[:] = (1, 0)
        self.observe()
        np.testing.assert_array_equal(self.regions.ids, initial)
        np.testing.assert_array_equal(self.regions.support, 2)

    def test_incompatible_majority_cannot_overrule_a_matching_region(self):
        self.observe()
        # One coarse observation previously flooded the right surface with
        # the left ID. Confirmed rows require two contradictions to retire.
        self.observe()
        left, right = self.regions.ids[[0, -1]]
        wrong = np.flatnonzero(self.regions.ids == right)[:8]
        self.regions.ids[wrong] = left
        self.observe()
        np.testing.assert_array_equal(self.regions.support[wrong], 1)
        self.observe()
        np.testing.assert_array_equal(self.regions.ids[wrong], 0)
        self.observe()
        np.testing.assert_array_equal(self.regions.ids[wrong], right)
        self.assertEqual(self.regions.summary()["regions"], 2)

    def test_disconnected_identical_appearance_stays_separate(self):
        self.grid[:] = (1, 0)
        self.depth[:, 3:] = 2
        self.means[self.means[:, 0] >= 3] *= 2
        self.observe()
        self.observe()
        self.assertEqual(self.regions.summary()["regions"], 2)
        self.assertEqual(self.regions.summary()["confirmed"], 24)

    def test_occluded_invalid_and_offscreen_centers_are_excluded(self):
        self.means[:4] = [[0, 0, 2], [0, 0, -1], [-1, 0, 1], [99, 0, 1]]
        self.visible[4] = False
        self.depth[0, 5] = 0
        rows, _ = project_visible(
            self.means, self.visible, self.pose, self.camera, self.depth, self.grid[:, :, 0]
        )
        np.testing.assert_array_equal(rows, np.arange(6, 24))

    def test_pruning_and_insertion_at_constant_size(self):
        self.observe()
        keep = self.means[:, 0] < 3
        old = self.regions.ids[keep]
        self.regions.resize(keep, 12)
        np.testing.assert_array_equal(self.regions.ids[:12], old)
        np.testing.assert_array_equal(self.regions.ids[12:], 0)
        np.testing.assert_array_equal(self.regions.support[12:], 0)
        self.assertEqual(set(self.regions.prototypes), set(old))
        self.means = np.concatenate((self.means[keep], self.means[~keep]))
        self.observe()
        self.assertTrue(np.all(self.regions.ids > 0))
        np.testing.assert_array_equal(self.regions.ids[:12], old)
        self.assertTrue(np.all(self.regions.ids[12:] > old.max()))

    def test_competing_ids_must_repeat_to_erase_strong_evidence(self):
        rows = np.arange(4)
        memory = RegionMap(4)
        groups = np.zeros(4, int)
        for _ in range(4):
            memory.associate(rows, groups, np.array([[1.0, 0.0, 0.0]]))
        for feature in ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]):
            memory.associate(rows, groups, np.array([feature]))
        np.testing.assert_array_equal(memory.support, 4)
        challenger = memory.alternative[0]
        for _ in range(5):
            memory.associate(rows, groups, np.array([[0.0, 1.0, 0.0]]))
        np.testing.assert_array_equal(memory.ids, challenger)
        np.testing.assert_array_equal(memory.alternative, 0)
        self.assertGreater(memory.support.min(), 1)

    def test_challenger_survives_resize_and_is_cleared_by_confirmation(self):
        for _ in range(4):
            self.observe()
        left, right = self.regions.ids[[0, -1]]
        self.regions._vote(np.array([0]), right)
        self.regions.resize(self.means[:, 0] < 3, 2, np.array([0, 0]), split_count=1)
        self.assertIn(right, self.regions.prototypes)
        np.testing.assert_array_equal(self.regions.alternative[-2:], right)
        np.testing.assert_array_equal(self.regions.evidence[-2:], 1)
        self.regions._vote(np.array([0, -1, -2]), left)
        self.assertFalse(self.regions.alternative.any())
        self.assertFalse(self.regions.evidence.any())

    def test_no_visible_points(self):
        self.visible[:] = False
        self.observe()
        self.assertFalse(self.regions.prototypes)
        self.assertIsNone(self.regions.summary()["agreement"])

    def test_wire_roundtrip_and_mismatched_or_short_packets(self):
        rgb = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        depth = np.ones((HEIGHT, WIDTH), np.float32)
        grid = np.ones(FEATURE_SHAPE, np.float16)
        pipe = io.BytesIO()
        write_frame(pipe, 1.0, rgb, depth, 10, 20, (500, 500, 320, 240), 12, grid)
        wire = pipe.getvalue()
        finish(pipe)
        pipe.seek(0)
        np.testing.assert_array_equal(read_frame(pipe, semantics=True)[-1], grid)
        self.assertIsNone(read_frame(pipe, semantics=True))
        with self.assertRaises(ValueError):
            read_frame(io.BytesIO(wire))
        with self.assertRaises(EOFError):
            read_frame(io.BytesIO(wire[:-1]), semantics=True)
        with self.assertRaises(ValueError):
            read_frame(io.BytesIO(wire[:-2] + b"\x00\x7e"), semantics=True)
