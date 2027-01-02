"""Visibility, depth, holdout and view-direction checks for map-only fitting."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import _splatslam_rgbd as cuda
from gaussian_splatting_slam import color_solve
from gsplat.sh import spherical_harmonics


def projection(depth):
    n = len(depth)
    z = torch.tensor(depth, dtype=torch.float32, device="cuda")
    return (
        1,
        1,
        torch.arange(n, device="cuda", dtype=torch.int32),
        torch.tensor([[0, n]], device="cuda", dtype=torch.int32),
        z.new_zeros(n, 2),
        z,
        z.new_tensor([[1.0, 0.0, 1.0]]).repeat(n, 1),
    )


class ColorSolveChecks(unittest.TestCase):
    def test_normal_equation_respects_occlusion_and_individual_depth(self):
        proj = projection([1.0, 2.0, 2.0])
        z = proj[5]
        args, _, alpha = color_solve._render(proj, z.new_full((3,), 0.5), z.new_zeros(3, 3))
        obs = z.new_tensor([[[0.1, 0.2, -0.1, 2.0]]])
        result = cuda.color_equations(*args, obs, alpha)
        # The front surface contributes to coverage and consumes light,
        # but its incorrect depth removes it from the color solve.
        expected = z.new_tensor([0.0, 0.25, 0.125])[:, None] * z.new_tensor([0.1, 0.2, -0.1, 0.875])
        torch.testing.assert_close(result, expected)
        for invalid in (0, float("nan"), float("inf")):
            obs[0, 0, 3] = invalid
            self.assertFalse(cuda.color_equations(*args, obs, alpha).any())
        with self.assertRaises(RuntimeError):
            cuda.color_equations(*args, obs, alpha.flatten())

    def setUp(self):
        xyz = torch.tensor([[0.0, 0.0, 2.0]], device="cuda")
        self.model = SimpleNamespace(
            means=xyz,
            features_dc=torch.nn.Parameter(xyz.new_zeros(1, 3)),
            features_rest=xyz.new_zeros(1, 15, 3),
            opacities=xyz.new_tensor([0.8]).logit(),
        )
        self.window = []
        for x in (-0.6, 0.0, 0.3, 0.6):
            view = SimpleNamespace(camera_to_worlds=xyz.new_zeros(1, 3, 4))
            view.camera_to_worlds[0, 0, 3] = x
            sample = dict(
                image=xyz.new_full((1, 1, 3), 128, dtype=torch.uint8),
                depth_image=xyz.new_full((1, 1, 1), 2.0),
            )
            self.window.append((view, sample))

    def solve(self, directional=False):
        with patch.object(color_solve, "_project_tiles", return_value=projection([2.0])):
            return color_solve.refine(self.model, self.window, 0.2, directional=directional)

    def test_dc_only_and_parameter_identity(self):
        dc = self.model.features_dc
        result = self.solve()
        self.assertEqual(result["color_ls_accepted"], 1)
        self.assertIs(self.model.features_dc, dc)
        self.assertIsNone(dc.grad)
        torch.testing.assert_close(dc * color_solve.DC, torch.full_like(dc, 0.025))
        self.assertFalse(self.model.features_rest.any())

    def test_validation_veto_and_missing_depth(self):
        held_out = self.window[-2][1]
        held_out["image"].fill_(80)
        self.assertEqual(self.solve()["color_ls_accepted"], 0)
        held_out["image"].fill_(128)
        for i in (0, 1):
            self.window[i][1]["depth_image"].fill_(3.0)
        self.assertEqual(self.solve()["color_ls_accepted"], 0)
        self.assertFalse(self.model.features_dc.any())

    def test_directional_update_agrees_with_gsplat(self):
        for (_, sample), color in zip(self.window, (95, 102, 105, 109)):
            sample["image"].fill_(color)
        self.assertEqual(self.solve(True)["sh_updated"], 1)
        self.assertFalse(self.model.features_rest[:, 3:].any())
        center = self.window[-1][0].camera_to_worlds[0, :, 3]
        basis = F.normalize(self.model.means - center)
        coeffs = torch.cat([self.model.features_dc[:, None], self.model.features_rest], 1)
        reference = (spherical_harmonics(1, basis, coeffs) + 0.5).clamp_min(0)
        torch.testing.assert_close(color_solve.directional_rgb(self.model, center), reference)

    @patch.dict(os.environ, SPLAT_EXPERIMENTS="selective-sh")
    def test_graph_rotation_preserves_directional_rgb_and_rejected_trial(self):
        from graph_correction import validate_correction
        from places import move_map

        model = self.model
        model.quats = model.means.new_tensor([[1, 0, 0, 0]])
        model.scales = model.means.new_zeros(1, 3)
        model.features_rest[0, :3] = torch.eye(3, device="cuda") * 0.1
        original = model.features_rest.clone()
        center = self.window[0][0].camera_to_worlds[0, :, 3]
        rgb = color_solve.directional_rgb(model, center)
        owner = model.means.new_zeros(1, dtype=torch.long)
        deltas = np.repeat(np.eye(4)[None], 2, axis=0)
        deltas[0, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        mapper = SimpleNamespace(model=model, owner=owner, window=[], history=[])
        places = SimpleNamespace(views=[v for v, _ in self.window[:2]])
        self.assertFalse(validate_correction(places, mapper, deltas, [])["accepted"])
        torch.testing.assert_close(model.features_rest, original)
        move_map(model, owner, deltas)
        moved = center.new_tensor(deltas[0, :3, :3]) @ center
        torch.testing.assert_close(color_solve.directional_rgb(model, moved), rgb)

    def test_coincident_cameras_cannot_fit_sh(self):
        for view, _ in self.window:
            view.camera_to_worlds.zero_()
        result = self.solve(True)
        self.assertEqual(result["color_ls_accepted"], 1)
        self.assertEqual(result["sh_updated"], 0)

    @patch.dict(os.environ, SPLAT_EXPERIMENTS="quadratic-sh")
    def test_second_order_fitting_and_rigid_graph_correction(self):
        from gaussian_splatting_slam.tracking_raster import mapping_rgb
        from places import move_map

        for (_, sample), value in zip(self.window, (95, 102, 105, 109)):
            sample["image"].fill_(value)
        model = self.model
        model.quats = model.means.new_tensor([[1, 0, 0, 0]])
        with patch.object(color_solve, "_project_tiles", return_value=projection([2.0])):
            result = color_solve.refine(model, self.window, 0.2, quadratic=True)
        self.assertEqual(result["sh2_updated"], 1)
        self.assertTrue(model.features_rest[:, 3:8].any())
        self.assertFalse(model.features_rest[:, 8:].any())
        center = self.window[-1][0].camera_to_worlds[0, :, 3]
        direction = F.normalize(model.means - center)
        coeffs = torch.cat([model.features_dc[:, None], model.features_rest], 1)
        reference = (spherical_harmonics(2, direction, coeffs) + 0.5).clamp_min(0)
        torch.testing.assert_close(mapping_rgb(model, center), reference)
        delta = np.eye(4)[None]
        delta[0, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        move_map(model, model.means.new_zeros(1, dtype=torch.long), delta)
        moved = center.new_tensor(delta[0, :3, :3]) @ center
        torch.testing.assert_close(mapping_rgb(model, moved), reference)
