"""Checks for per-Gaussian memory and multi-view association."""

import unittest

import numpy as np
import torch

from semantics.region_mapper import FeatureMemory, RegionMapper
from semantics.regions import RegionMap


class FeatureMemoryChecks(unittest.TestCase):
    def setUp(self):
        self.memory = FeatureMemory(3, "cuda")
        self.unit = torch.eye(64, device="cuda")[:3]
        self.mass = torch.ones(3, device="cuda")

    def test_outlier_and_occlusion_preserve_established_features(self):
        for _ in range(10):
            self.memory.fuse(100 * self.unit, 100 * self.mass)
        torch.testing.assert_close(self.memory.weight, self.mass * 8)
        # An unseen row, a footprint crossing a boundary and a contradictory view.
        proposals = torch.stack((0 * self.unit[0], 0.4 * self.unit[1], self.unit[0]))
        accepted = self.memory.fuse(proposals, torch.tensor([0.0, 1.0, 1.0], device="cuda"))
        self.assertFalse(accepted.any())
        torch.testing.assert_close(self.memory.embedding, self.unit)
        torch.testing.assert_close(
            self.memory.weight, torch.tensor([8.0, 8.0, 7.75], device="cuda")
        )

    def test_repeated_conflict_allows_recovery(self):
        self.memory.fuse(self.unit, self.mass)
        other = self.unit.roll(1, 0)
        for _ in range(4):
            self.assertFalse(self.memory.fuse(other, self.mass).any())
        self.assertFalse(self.memory.embedding.any())
        self.assertTrue(self.memory.fuse(other, self.mass).all())
        torch.testing.assert_close(self.memory.embedding, other)

    def test_component_uses_history_and_excludes_inconsistent_centers(self):
        self.memory.fuse(self.unit, self.mass)
        proposal = 0.8 * self.unit[0] + 0.6 * self.unit[1]
        self.memory.fuse(proposal.expand_as(self.unit), self.mass)
        compatible, pooled = self.memory.pool(
            np.array([0, 2]), np.array([0, 0]), proposal[None].cpu().numpy()
        )
        np.testing.assert_array_equal(compatible, [True, False])
        np.testing.assert_allclose(pooled[0], self.memory.embedding[0].cpu().numpy(), atol=1e-6)
        self.assertGreater(pooled[0, 0], 0.8)
        self.assertGreater(pooled[0, 1], 0)

    def test_parent_rows_before_compaction_and_new_insertions(self):
        self.memory.fuse(self.unit, self.mass)
        self.memory.resize(
            torch.tensor([False, True, False], device="cuda"),
            3,
            torch.tensor([2, 2, 1], device="cuda"),
            1,
        )
        torch.testing.assert_close(self.memory.embedding, self.unit[[1, 2, 2, 1]])
        torch.testing.assert_close(
            self.memory.weight, torch.tensor([1.0, 0.5, 0.5, 1.0], device="cuda")
        )
        self.memory.resize(torch.tensor([True, False, True, False], device="cuda"), 2)
        torch.testing.assert_close(self.memory.embedding[:2], self.unit[[1, 2]])
        self.assertFalse(self.memory.embedding[2:].any())
        self.assertFalse(self.memory.weight[2:].any())

    def test_surface_export_keeps_direct_evidence_separate(self):
        mapper = RegionMapper.__new__(RegionMapper)
        mapper.memory = self.memory
        self.memory.fuse(self.unit, self.mass)
        mapper.regions = RegionMap(3)
        mapper.regions.ids[:] = [12, 0, 23]
        mapper.regions.support[:] = [2, 0, 1]
        mapper.regions.prototypes = {12: self.unit[0].cpu().numpy(), 23: self.unit[2].cpu().numpy()}
        mapper.surface_ids = np.array([12, 12, 0], np.int32)
        state = mapper.region_state()
        np.testing.assert_array_equal(state["code_id"], [12, 23])
        torch.testing.assert_close(state["code_descriptor"], self.unit[[0, 2]].half().cpu())
        np.testing.assert_array_equal(state["region_id"], [12, 12, 0])
        np.testing.assert_array_equal(state["direct_region_id"], [12, 0, 23])
        np.testing.assert_array_equal(state["support"], [2, 0, 1])
        np.testing.assert_array_equal(state["prototype_id"], [12])
        expected = (self.unit[0] + self.unit[1]).cpu() / (2**0.5)
        torch.testing.assert_close(state["descriptors"], expected[None])

    def test_patch_graph_two_scales_and_long_chain(self):
        from semantics.patch_groups import connected

        a = torch.arange(1609, device="cuda")
        join = torch.ones((2, len(a)), dtype=torch.bool, device="cuda")
        join[1, 800] = False
        roots = connected(1610, a, a + 1, join)
        self.assertTrue((roots[0] == 0).all())
        self.assertTrue((roots[1, :801] == 0).all())
        self.assertTrue((roots[1, 801:] == 801).all())

    def test_guided_subcells_respect_depth_and_color_edges(self):
        from semantics.patch_groups import group_patches

        rgb = torch.zeros(16, 24, 3, device="cuda", dtype=torch.uint8)
        grid = torch.zeros(4, 6, 64, device="cuda")
        grid[..., 0] = 1
        for color_edge in (False, True):
            depth = torch.ones(16, 24, device="cuda")
            if color_edge:
                rgb[:, 11:] = 255
            else:
                depth[:, 11:] = 2
            labels, _, target = group_patches(rgb, depth, grid)
            self.assertEqual(target.shape, (8, 12, 64))
            self.assertTrue((labels >= 0).all())
            self.assertTrue((labels[:, 5] == labels[:, 6]).all())
            self.assertTrue((labels[:, 4] != labels[:, 5]).all())
        labels, _, target = group_patches(rgb, depth.zero_(), grid)
        self.assertFalse(target.any())
        self.assertTrue((labels == -1).all())
