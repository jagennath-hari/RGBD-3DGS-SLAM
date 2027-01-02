"""Depth-supported angular fitting and transport of learned SH3 coefficients."""

import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from gaussian_splatting_slam.adaptive_sh import angular_step, fit_views
from gaussian_splatting_slam.sh2 import basis2
from gaussian_splatting_slam.sh3 import basis3, rotate3_


class AdaptiveSHChecks(unittest.TestCase):
    def test_fit_views_exclude_holdout_and_span_window(self):
        for n in range(3, 9):
            fit = fit_views(range(n))
            self.assertEqual((fit[0], fit[-1]), (0, n - 1))
            self.assertNotIn(n - 2, fit)
            self.assertEqual(len(set(fit)), min(n - 1, 5))

    def test_physical_angle_and_depth_support_gate_each_band(self):
        # Final two rows have a wide baseline but inadequate visibility.
        spans = torch.deg2rad(torch.tensor([2.9, 3.1, 6.1, 12.1, 30, 30]))
        rows, bases = [], []
        for i in range(5):
            angle = spans * (1 - i / 4)
            x, z, y = angle.sin(), angle.cos(), torch.zeros_like(angle)
            ray = torch.stack((x, y, z), 1)
            first = torch.stack((-y, z, -x), 1) * math.sqrt(3 / (4 * math.pi))
            bases.append(torch.cat((first, basis2(ray), basis3(ray)), 1))
            row = spans.new_full((6, 4), 0.25 * (i - 2))
            row[:, 3] = 1
            if i == 4:
                row[-1] = 0
            if i in (1, 2):
                row[-2] = 0
            rows.append(row)
        rest = spans.new_zeros(6, 15, 3)
        rest[-2:, 9, :] = 0.02
        dc, result = angular_step(rows, bases, rest)
        changes = (result != rest).any(-1)
        self.assertEqual(changes[:, :3].any(1).tolist(), [False, True, True, True, True, False])
        self.assertEqual(changes[:, 3:8].any(1).tolist(), [False, False, True, True, False, False])
        self.assertEqual(changes[:, 8:].any(1).tolist(), [False, False, False, True, False, False])
        self.assertLessEqual(
            float(result.norm(dim=1).max()) * math.sqrt(15 / (4 * math.pi)), 0.06001
        )
        weight = torch.stack(rows)[..., 3:]
        shift = (torch.stack(bases)[..., None] * (result - rest)).sum(2)
        torch.testing.assert_close(dc, (weight * shift).sum(0) / weight.sum(0))

    def test_cubic_rotation_on_noncontiguous_slice(self):
        rng = torch.Generator().manual_seed(39)
        rotations, _ = torch.linalg.qr(torch.randn(5, 3, 3, dtype=torch.float64, generator=rng))
        rotations[:, :, 0] *= rotations.det()[:, None]
        owner = torch.randint(5, (37,), generator=rng)
        d = F.normalize(torch.randn(37, 3, dtype=torch.float64, generator=rng))
        coeff = torch.randn(37, 15, 3, dtype=torch.float64, generator=rng)
        before = coeff.clone()
        rotate3_(coeff[:, 8:], rotations, owner)
        rotated = torch.bmm(rotations[owner], d[..., None]).squeeze(-1)
        torch.testing.assert_close(
            (basis3(rotated)[..., None] * coeff[:, 8:]).sum(1),
            (basis3(d)[..., None] * before[:, 8:]).sum(1),
            atol=1e-12,
            rtol=1e-12,
        )
        rotate3_(coeff[:, 8:], rotations.transpose(1, 2), owner)
        torch.testing.assert_close(coeff, before, atol=1e-12, rtol=1e-12)

    @unittest.skipUnless(torch.cuda.is_available(), "gsplat requires CUDA")
    @patch.dict(os.environ, SPLAT_EXPERIMENTS="adaptive-sh")
    def test_gsplat_and_graph_correction(self):
        from gaussian_splatting_slam.tracking_raster import mapping_rgb
        from gsplat.sh import spherical_harmonics
        from places import move_map

        rng = torch.Generator(device="cuda").manual_seed(257)
        means = torch.randn(64, 3, device="cuda", generator=rng)
        coeff = 0.1 * torch.randn(64, 16, 3, device="cuda", generator=rng)
        model = SimpleNamespace(
            means=means,
            quats=means.new_tensor([[1, 0, 0, 0]]).repeat(len(means), 1),
            features_dc=coeff[:, 0],
            features_rest=coeff[:, 1:],
        )
        center = means.new_tensor([0.2, -0.1, 0.3])
        expected = (spherical_harmonics(3, F.normalize(means - center), coeff) + 0.5).clamp_min(0)
        torch.testing.assert_close(mapping_rgb(model, center), expected)
        delta = np.eye(4)[None]
        delta[0, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        move_map(model, means.new_zeros(len(means), dtype=torch.long), delta)
        torch.testing.assert_close(
            mapping_rgb(model, center.new_tensor(delta[0, :3, :3]) @ center), expected
        )
