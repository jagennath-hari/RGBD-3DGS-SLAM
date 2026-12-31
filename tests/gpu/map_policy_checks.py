"""Synthetic checks for opt-in RGB-D map policies inside the mapper image."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from gaussian_splatting_slam import map_policy
from gaussian_splatting_slam.online import OnlineMapper
from gaussian_splatting_slam.refinement import DensityControl


class MapPolicyTests(unittest.TestCase):
    def test_coverage_and_anchor_budget(self):
        depth = torch.ones(64, 64)
        mask = depth.bool()
        alpha = torch.ones_like(depth)
        rendered = depth.clone()
        alpha[:16] = 0
        rendered[16:32] = 2
        rendered[32:48] = 0.5
        anchors = torch.tensor([[x, 17] for x in range(10)] + [[0, 17], [2, 64], [-1, 0]])
        v, u = map_policy.sample_pixels(mask, depth, (alpha, rendered, None), anchors)
        self.assertEqual(len(v), 32)
        self.assertTrue((v[:20] < 32).all())
        self.assertFalse(((v >= 32) & (v < 48)).any())
        self.assertEqual(len(torch.unique(v * 64 + u)), len(v))
        self.assertTrue(((v[:8] == 17) & (u[:8] < 10)).all())
        v, _ = map_policy.sample_pixels(mask, depth, (torch.ones_like(depth), depth, None))
        self.assertEqual(len(v), 32)

    def test_duplicate_cells_keep_first_candidate(self):
        existing = torch.tensor([[-0.005, 0, 1]])
        new = torch.tensor([[-0.007, 0, 1], [0.003, 0, 1], [0.008, 0, 1], [0.08, 0, 1]])
        self.assertEqual(map_policy.new_voxels(existing, new).tolist(), [False, True, False, True])

    def test_occlusion_and_conflicts(self):
        support = torch.zeros(3, dtype=torch.int32)
        conflicts = torch.zeros_like(support)
        impact = torch.zeros(3)
        consistent = torch.tensor([True, False, False])
        for _ in range(5):
            map_policy.observe_keyframe(
                support, conflicts, impact, torch.tensor([4.0, 0, 1.0]), consistent, ~consistent
            )
        self.assertEqual(support.tolist(), [5, 0, 0])
        self.assertEqual(conflicts.tolist(), [0, 0, 5])
        score = map_policy.retention_score(torch.full((3,), 0.5), support, conflicts, impact)
        self.assertGreater(score[0], score[1])
        self.assertGreater(score[1], score[2])

    def test_frozen_geometry_stops_existing_momentum_and_can_thaw(self):
        means = torch.nn.Parameter(torch.ones(2, 3))
        optimizer = torch.optim.Adam([dict(params=[means], name="means")], lr=0.1)
        means.grad = torch.ones_like(means)
        optimizer.step()
        before = means.detach().clone()
        map_policy.freeze_geometry(optimizer, torch.tensor([True, False]))
        optimizer.step()
        self.assertTrue(torch.equal(before[0], means[0]))
        self.assertFalse(torch.equal(before[1], means[1]))
        means.grad = torch.ones_like(means)
        optimizer.step()
        self.assertFalse(torch.equal(before[0], means[0]))

    def test_conservative_prune_preserves_supported_and_new_rows(self):
        n = 300
        model = SimpleNamespace(
            means=torch.zeros(n, 3),
            opacities=torch.full((n, 1), -0.5),
            quats=torch.zeros(n, 4),
            scales=torch.full((n, 3), -4.0),
            features_dc=torch.zeros(n, 3),
            features_rest=torch.zeros(n, 0, 3),
        )
        control = DensityControl(model.means, False, True, native=True, conservative=True)
        support = torch.zeros(n, dtype=torch.int32)
        support[:100] = 3
        control.stats[200:, 3] = 95
        keep, *_ = control.plan(model, 100, False, n, support, torch.zeros_like(support))
        self.assertTrue(keep[:100].all())
        self.assertTrue(keep[200:].all())
        self.assertEqual(int((~keep).sum()), 30)
        model.opacities[:10] = -4
        keep, *_ = control.plan(
            model, 100, False, n, support, torch.zeros_like(support), contribution=torch.ones(n)
        )
        self.assertFalse(keep[:10].any())
        self.assertTrue(keep[10:100].all())

    def test_policies_are_opt_in_and_limited_to_rgbd(self):
        with patch.dict(os.environ, SPLAT_EXPERIMENTS="coverage,prune,stable"):
            self.assertFalse(OnlineMapper().experiments)
            mapper = OnlineMapper(
                keyframe_mode=True,
                joint_window=True,
                adaptive_seeds=True,
                densify=True,
                scheduled_pruning=True,
                raster_overlap=True,
                exposure=True,
                local_ba=True,
                rgbd_preset=True,
            )
            self.assertEqual(mapper.experiments, {"coverage", "prune", "stable"})

    @patch.dict(os.environ, SPLAT_EXPERIMENTS="coverage,prune,stable,surface,anchors")
    def test_joint_policies_preserve_semantic_rows_and_capacity(self):
        from places import OwnedMapper
        from scene import make_view
        from semantics.region_mapper import RegionMapper

        class OwnedRegionMapper(RegionMapper, OwnedMapper):
            pass

        mapper = OwnedRegionMapper(
            keyframe_mode=True,
            joint_window=True,
            adaptive_seeds=True,
            densify=True,
            scheduled_pruning=True,
            raster_overlap=True,
            exposure=True,
            local_ba=True,
            rgbd_preset=True,
            max_points=600,
            near_plane=0.2,
        )
        pose = torch.eye(4, device="cuda")
        sample = dict(
            frame_index=0,
            image=torch.full((96, 128, 3), 100, device="cuda", dtype=torch.uint8),
            depth_image=pose.new_full((96, 128, 1), 2.0),
            anchor_pixels=torch.tensor([[1, 2], [10, 30]], device="cuda"),
        )
        calibration = (125.0, 125.0, 64.0, 48.0)
        first = mapper.update(make_view(pose, calibration, sample), sample, 1)
        self.assertEqual(first["added"] - first["cloned"] - 2 * first["split"], 384)
        mapper.frames_since_keyframe = 4
        moved = pose.clone()
        moved[0, 3] = 0.8
        sample.update(frame_index=5, rendered_median_m=2.0)
        result = mapper.update(make_view(moved, calibration, sample), sample, 1)
        self.assertTrue(result["keyframe"])
        self.assertLessEqual(result["gaussians"], mapper.max_points)
        self.assertGreater(result["added"], 0)
        self.assertGreater(mapper.contribution.sum().item(), 0.0)
        for state in (
            mapper.owner,
            mapper.memory.weight,
            mapper.surface_ids,
            mapper.regions.ids,
            mapper.support,
            mapper.conflicts,
            mapper.contribution,
            mapper.density.stats,
        ):
            self.assertEqual(len(state), result["gaussians"])
