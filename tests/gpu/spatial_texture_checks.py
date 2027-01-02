"""Synthetic multiview tests of spatial texture baking on an RGB-D plane."""

import math
import unittest
from types import SimpleNamespace

import torch
from gaussian_splatting_slam.spatial_texture import bake_texture


class SpatialTextureChecks(unittest.TestCase):
    def setUp(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        xyz = torch.tensor([[0.0, 0.0, -2.0]], device=device)
        self.model = SimpleNamespace(means=xyz, features_dc=torch.zeros_like(xyz))
        self.split = torch.zeros(1, dtype=torch.long, device=device)
        self.extra = {
            "means": xyz + xyz.new_tensor([[-0.02, 0.02, 0], [0.02, -0.02, 0], [0, 0, 0]]),
            "features_dc": xyz.new_full((3, 3), 0.01),
        }
        focal = xyz.new_tensor([100.0])
        center = xyz.new_tensor([5.0])
        self.camera = SimpleNamespace(
            fx=focal,
            fy=focal,
            cx=center,
            cy=center,
            camera_to_worlds=torch.eye(4, device=device)[None, :3],
        )
        x = torch.arange(11, device=device) - 5
        v, u = torch.meshgrid(x, x, indexing="ij")
        rgb = 90 + torch.stack((4 * u, -6 * v, 2 * (u + v)), dim=-1)
        self.views = []
        for i in range(2):
            sample = {
                "image": ((1 + i) * rgb + 4 * i).byte(),
                "depth_image": xyz.new_full((11, 11, 1), 2.0),
                "exposure": xyz.new_tensor([math.log(1 + i), 4 * i / 255]),
                "frame_index": i,
            }
            self.views.append((self.camera, sample))

    def bake(self):
        return bake_texture(self.extra, self.split, self.model, self.views)

    def test_exposure_corrected_two_axis_fit_preserves_parent_and_clone(self):
        before = self.extra["features_dc"].clone()
        self.assertEqual(self.bake(), 1)
        dc = self.extra["features_dc"]
        expected = dc.new_tensor([4, -6, 4]) / (255 * 0.28209479177387814)
        torch.testing.assert_close(dc[1], expected)
        torch.testing.assert_close(dc[0], -expected)
        torch.testing.assert_close(dc[2], before[2])
        torch.testing.assert_close(dc[:2].mean(0), self.model.features_dc[0])

    def test_contrast_only_compares_depth_supported_centers(self):
        self.assertEqual(
            bake_texture(self.extra, self.split, self.model, self.views, direct=True), 1
        )
        expected = self.model.means.new_tensor([4, -6, 4]) / (255 * 0.28209479177387814)
        torch.testing.assert_close(self.extra["features_dc"][1], expected)
        self.views[1][1]["depth_image"][4, 4] = 3
        self.assertEqual(
            bake_texture(self.extra, self.split, self.model, self.views, direct=True), 0
        )

    def test_depth_discontinuity_or_missing_pixels_veto_patch(self):
        depth = self.views[1][1]["depth_image"]
        for value in (0.0, 1.0, float("nan")):
            depth[5, 5] = value
            self.assertEqual(self.bake(), 0)
        depth.fill_(2)
        # Each sample passes the center tolerance of 15 cm, but the
        # 13 cm spread across the patch exceeds the 10 cm continuity cap.
        depth[3:5, 5] = 1.87
        self.assertEqual(self.bake(), 0)

    def test_selective_baking_uses_split_indices_and_keeps_unsupported_pair(self):
        child = self.extra["means"]
        offscreen = child.new_tensor([3.0, 0.0, 0.0])
        self.model.means = torch.stack((child[2] + offscreen, child[2]))
        self.model.features_dc = torch.zeros_like(self.model.means)
        self.split = self.split.new_tensor([1, 0])
        self.extra["means"] = torch.stack(
            (child[0], child[0] + offscreen, child[1], child[1] + offscreen)
        )
        dc = self.extra["features_dc"] = child.new_full((4, 3), 0.01)
        original = dc.clone()
        self.assertEqual(self.bake(), 1)
        torch.testing.assert_close(dc[::2].sum(0), child.new_zeros(3))
        torch.testing.assert_close(dc[1::2], original[1::2])

    def test_replay_is_not_independent_support(self):
        self.views[1] = self.views[0]
        self.assertEqual(self.bake(), 0)

    def test_reject_opposite_contrast_flat_color_and_offscreen(self):
        before = self.extra["features_dc"].clone()
        self.views[1][1]["image"] = self.views[1][1]["image"].flip((0, 1))
        self.assertEqual(self.bake(), 0)
        self.camera.cx.fill_(0)
        self.views[1][1]["image"] = self.views[1][1]["image"].flip((0, 1))
        self.assertEqual(self.bake(), 0)
        self.camera.cx.fill_(5)
        for _, sample in self.views:
            sample["image"].fill_(120)
        self.assertEqual(self.bake(), 0)
        torch.testing.assert_close(self.extra["features_dc"], before)
