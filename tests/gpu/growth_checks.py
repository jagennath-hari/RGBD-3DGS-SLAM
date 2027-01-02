"""CPU-compatible mapper checks for opt-in online density control."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from gaussian_splatting_slam.refinement import DensityControl


def scene(count):
    return SimpleNamespace(
        means=torch.zeros(count, 3),
        scales=torch.full((count, 3), -4.0),
        opacities=torch.full((count, 1), 2.0),
        quats=torch.tensor([[1.0, 0, 0, 0]]).repeat(count, 1),
        features_dc=torch.zeros(count, 3),
        features_rest=torch.zeros(count, 8, 3),
    )


class GrowthChecks(unittest.TestCase):
    def test_retention_spares_one_supported_row_per_cell_during_maintenance(self):
        model = scene(106)
        model.means[-2:, 0] = torch.tensor([0.03, 0.06])
        model.opacities[-4:] = 0
        support = torch.zeros(106, dtype=torch.int32)
        support[-4:] = 4
        conflicts = torch.zeros_like(support)
        conflicts[-1] = 1
        contribution = torch.zeros(106)
        contribution[-4:] = torch.tensor([0.5, 0.3, 0.2, 0.9])
        for retain in (False, True):
            control = DensityControl(model.means, False, True, native=True, retain_surfaces=retain)
            stats = {}
            keep, *_ = control.plan(
                model,
                200,
                False,
                106,
                support,
                conflicts,
                contribution=contribution,
                stats=stats,
            )
            self.assertEqual(keep[-4:].tolist(), [retain, False, retain, False])
            self.assertEqual(stats.get("surfaces_preserved", 0), 2 if retain else 0)

    def test_tangent_split_preserves_brush_opacity_and_parent_lineage(self):
        model = scene(2)
        model.means[:, 2] = -2
        camera = SimpleNamespace(
            camera_to_worlds=torch.eye(4)[None, :3],
            fx=torch.tensor(100.0),
            fy=torch.tensor(100.0),
            cx=torch.tensor(5.0),
            cy=torch.tensor(5.0),
        )
        depth = torch.full((11, 11, 1), 2.0)
        window = [(camera, dict(depth_image=depth, frame_index=i)) for i in range(2)]
        results = []
        for tangent in (False, True):
            control = DensityControl(
                model.means, True, False, native=True, brush=True, tangent=tangent
            )
            control.stats[1, :2] = 1
            stats = {}
            _, extra, _, _, _, parents = control.plan(
                model, 200, False, 3, None, None, window=window, stats=stats, return_parents=True
            )
            self.assertEqual(parents.tolist(), [1, 1])
            self.assertEqual(stats.get("tangent_pairs", 0), int(tangent))
            results.append(extra)
        torch.testing.assert_close(results[0]["opacities"], results[1]["opacities"])
        self.assertFalse((results[0]["means"][:, 2] == -2).any())
        self.assertTrue((results[1]["means"][:, 2] == -2).all())

    def test_persistent_evidence_survives_insertion_until_maintenance(self):
        model = scene(3)
        for persistent in (False, True):
            density = DensityControl(model.means, True, False, native=True, persistent=persistent)
            density.stats[:, :3] = 9
            density.keyframe()
            self.assertFalse(density.stats[:, :3].any())
            density.stats[2, :3] = torch.tensor([3.0, 2.0, 1.0])
            density.resize(torch.tensor([True, False, True]), 1, 20)
            density.keyframe()
            self.assertEqual(density.stats[-1, 3].item(), 20)
            self.assertFalse(density.stats[-1, :3].any())
            *_, parents = density.plan(model, 30, False, 4, None, None, return_parents=True)
            self.assertEqual(parents.tolist(), [1] if persistent else [])
            self.assertFalse(density.stats[:, :3].any())

    def test_single_view_reserve_never_evicts_seeds_or_limits_later_growth(self):
        model = scene(10)
        density = DensityControl(model.means, True, False, native=True, brush=True, reserve=True)
        for initial, capacity, expected in ((True, 20, 0), (True, 36, 2), (False, 16, 6)):
            density.stats[:, :2] = 1
            keep, extra, clones, splits, pruned = density.plan(
                model, 1, initial, capacity, None, None
            )
            self.assertEqual((clones, splits, pruned), (0, expected, 0))
            self.assertEqual(int(keep.sum()) + len(extra["means"]), 10 + expected)

    def test_low_opacity_children_need_independent_depth_support(self):
        model = scene(107)
        density = DensityControl(model.means[:100], False, True, native=True, protect=True)
        density.resize(torch.ones(100, dtype=torch.bool), 7, 100, split_count=3)
        model.opacities[-7:] = 0.0
        model.opacities[-3] = -8.0
        model.scales[-2] = 0.0
        support = torch.zeros(107, dtype=torch.int32)
        support[-7:] = torch.tensor([1, 2, 0, 2, 2, 2, 2])
        conflicts = torch.zeros_like(support)
        conflicts[-4] = 1
        for step in (250, 251):
            density.stats[:, 1] = 100  # repeated replays cannot replace input measurements
            keep, *_ = density.plan(model, step, False, 107, support, conflicts)
            self.assertEqual(
                keep[-7:].tolist(), [step == 250, True, False, False, False, False, False]
            )
        density.resize(keep, 1, 251)
        self.assertEqual(density.split_child.nonzero().flatten().tolist(), [100])

    def test_detail_policy_ranks_before_selection_and_colors_displaced_children(self):
        model = scene(2)
        policy = Mock()
        policy.adjust.side_effect = lambda score, initial: score.flip(0)
        density = DensityControl(
            model.means, True, False, native=True, brush=True, detail_policy=policy
        )
        density.stats[:, :2] = torch.tensor([[0, 1], [1, 1]])
        _, extra, *_ = density.plan(model, 1, False, 3, None, None)
        policy.adjust.assert_called_once()
        policy.color_children.assert_called_once()
        children, split, source = policy.color_children.call_args.args
        self.assertIs(extra, children)
        self.assertIs(source, model)
        self.assertEqual(split.tolist(), [0])
        self.assertGreater(float(children["means"][1, 0]), 0.0)
