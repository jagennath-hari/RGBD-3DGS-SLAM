"""Semantic grouping must not weld across feature, RGB or depth edges."""

import unittest

import numpy as np

from src.mapper.semantics.regions import region_targets
from src.mapper.semantics.surface_regions import SurfaceTracks, consolidate


class SurfaceTrackChecks(unittest.TestCase):
    def test_relabel_split_and_merge_do_not_change_membership(self):
        raw = np.array([0] + [23] * 7 + [99] * 4, np.int32)
        tracks = SurfaceTracks(len(raw))
        first = tracks.update(raw, np.zeros_like(raw))
        renamed = np.array([0] + [99] * 7 + [23] * 4, np.int32)
        second = tracks.update(renamed, first)
        np.testing.assert_array_equal(second, first)
        self.assertEqual(tracks.raw_changes, 11)
        split = renamed.copy()
        split[1:4] = 5000
        third = tracks.update(split, second)
        self.assertEqual(third[4], first[4])
        self.assertNotIn(third[1], first)
        self.assertEqual(third[0], 0)
        np.testing.assert_array_equal(third[:, None] == third, split[:, None] == split)
        np.testing.assert_array_equal(tracks.update(renamed, third), first)

    def test_parent_rows_and_expired_ids(self):
        tracks = SurfaceTracks(4)
        initial = np.full(4, 70, np.int32)
        first = tracks.update(initial, np.zeros_like(initial))
        tracks.resize(np.array([True, False, False, False]), 2, np.array([1, 1]))
        np.testing.assert_array_equal(tracks.raw, initial[:3])
        tracks.resize(np.ones(3, bool), 1, None)
        np.testing.assert_array_equal(tracks.raw, [70, 70, 70, 0])
        current = tracks.update(initial, np.r_[first[:3], 0])
        np.testing.assert_array_equal(current, first)
        empty = tracks.update(np.zeros_like(initial), current)
        self.assertFalse(empty.any())
        self.assertGreater(tracks.update(initial, empty)[0], first[0])


class SurfaceRegionChecks(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((6, 8))
        self.xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) * 0.01
        self.colors = np.full_like(self.xyz, 0.5)
        self.features = np.tile(np.array([1, 0], np.float32), (x.size, 1))
        self.ids = np.where(x.ravel() < 4, 17, 81).astype(np.int32)
        self.support = np.full(x.size, 2, np.uint8)

    def grouped(self, previous=None):
        return consolidate(self.xyz, self.colors, self.features, self.ids, self.support, previous)

    def test_anchor_stability_and_reversible_merge(self):
        original = self.ids.copy()
        np.testing.assert_array_equal(self.grouped(), 17)
        prior = np.full_like(self.ids, 81)
        np.testing.assert_array_equal(self.grouped(prior), 81)
        self.features[self.ids == 81] = [0, 1]
        np.testing.assert_array_equal(self.grouped(prior), original)
        np.testing.assert_array_equal(self.ids, original)

    def test_no_join_across_gap_rgb_edge_or_single_point(self):
        right = self.ids == 81
        self.colors[right] = 0
        np.testing.assert_array_equal(self.grouped(), self.ids)
        self.colors[:] = 0.5
        self.xyz[right, 2] += 0.25
        np.testing.assert_array_equal(self.grouped(), self.ids)
        self.xyz[4, 2] = 0
        np.testing.assert_array_equal(self.grouped(), self.ids)

    def test_unassigned_compatible_hole_and_incompatible_center(self):
        self.ids[:] = 17
        self.ids[20] = self.support[20] = 0
        self.assertEqual(self.grouped()[20], 17)
        self.assertEqual(self.support[20], 0)
        self.features[20] = [0, 1]
        self.assertEqual(self.grouped()[20], 0)
        self.features[20] = [0, 0]
        self.assertEqual(self.grouped()[20], 0)

    def test_small_confirmed_object_survives(self):
        self.ids[:] = 17
        self.ids[[18, 19, 26, 27]] = 81
        self.features[self.ids == 81] = [0, 1]
        np.testing.assert_array_equal(self.grouped(), self.ids)

    def test_empty_map_and_new_rows(self):
        self.ids[:] = 0
        np.testing.assert_array_equal(self.grouped(), self.ids)
        for n in (0, 1, 2):
            self.assertEqual(
                len(
                    consolidate(
                        *[
                            a[:n]
                            for a in (self.xyz, self.colors, self.features, self.ids, self.support)
                        ]
                    )
                ),
                n,
            )

    def test_two_scale_pool_respects_depth_step(self):
        grid = self.features.reshape(6, 8, 2)
        grid[:, 4:] = [0.96, 0.28]
        grid[1, 1] = [0.96, -0.28]
        rgb = np.zeros((6, 8, 3), np.uint8)
        depth = np.ones((6, 8), np.float32)
        depth[:, 4:] = 2
        labels, _, targets = region_targets(rgb, depth, grid)
        self.assertNotEqual(labels[0, 0], labels[0, -1])
        self.assertLess(abs(targets[1, 1, 1]), abs(grid[1, 1, 1]))
        np.testing.assert_allclose(targets[:, 4:], grid[:, 4:], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(targets, axis=2), 1.0, atol=1e-6)

    def test_two_plausible_neighbors_leave_boundary_unknown(self):
        # Equally close feature prototypes, with a slight majority on one side.
        self.features[self.ids == 81] = [0.5, np.sqrt(0.75)]
        self.features[19] = [np.sqrt(0.75), 0.5]
        self.ids[19] = self.support[19] = 0
        self.xyz[19, 0] = 0.0345
        self.assertEqual(self.grouped()[19], 0)

    def test_local_similarity_cannot_override_incompatible_prototype(self):
        self.ids[:] = 17
        self.ids[19] = self.support[19] = 0
        local = np.linalg.norm(self.xyz - self.xyz[19], axis=1) < 0.016
        self.features[local] = [0, 1]
        self.assertEqual(self.grouped()[19], 0)
