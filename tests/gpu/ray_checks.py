"""Independent geometry and gradient checks for ray-dependent RGB-D rendering."""

import unittest
from types import SimpleNamespace

import torch
from gaussian_splatting_slam.ray_distortion import distortion_loss
from gaussian_splatting_slam.ray_surface import ray_slopes, surface_loss
from gaussian_splatting_slam.tracking_raster import render_channels


class RayChecks(unittest.TestCase):
    def test_distortion_matches_pairwise_depth_and_gradients(self):
        # Three composited contributions. The reference explicitly enumerates pairs,
        # without using the rasterizer's moment identity or its CUDA adjoint.
        n, m = 13, 21
        target = torch.full((n, m, 1), 2.0, device="cuda")
        weight = target.new_tensor([0.51, 0.34, 0.12]).repeat(n, m, 1).requires_grad_()
        z = target.new_tensor([1.8, 2.05, 2.4]).repeat(n, m, 1).requires_grad_()
        alpha = weight.sum(-1)
        rgb = torch.rand_like(z, requires_grad=True)
        image = torch.cat((rgb, (weight * z).sum(-1, keepdim=True)), dim=-1)
        actual = distortion_loss(image, alpha, (weight * z.square()).sum(-1), target)
        pairs = sum(
            weight[..., i] * weight[..., j] * (z[..., i] - z[..., j]).square()
            for i, j in ((0, 1), (0, 2), (1, 2))
        )
        scale = 0.05
        spread = pairs / alpha.square()
        ref = torch.log1p(spread[1:-1, 1:-1] / scale**2).sum() * (0.015 * scale / (n * m))
        torch.testing.assert_close(actual, ref, atol=1e-8, rtol=1e-5)
        gw, gz, gc = torch.autograd.grad(3 * actual, (weight, z, rgb), retain_graph=True)
        expected = torch.autograd.grad(3 * ref, (weight, z))
        torch.testing.assert_close((gw, gz), expected, atol=1e-9, rtol=1e-4)
        self.assertEqual(gc.abs().max().item(), 0)

    def test_distortion_skips_edges_holes_and_single_layers(self):
        # Only the center ray of this 3x3 image has four in-bounds neighbors.
        for neighbor, opacity, variance in (
            (float("nan"), 0.95, 0.1),
            (0.0, 0.95, 0.1),
            (1.7, 0.95, 0.1),
            (2.0, 0.8, 0.1),
            (2.0, 0.95, 0.0),
        ):
            depth = torch.full((3, 3, 1), 2.0, device="cuda")
            depth[0, 1, 0] = neighbor
            alpha = depth.new_full((3, 3), opacity)
            image = depth.new_full((3, 3, 4), 2 * opacity)
            second = (4 + variance) * alpha
            inputs = [value.requires_grad_() for value in (image, alpha, second)]
            loss = distortion_loss(*inputs, depth)
            self.assertEqual(loss.item(), 0)
            for g in torch.autograd.grad(loss, inputs):
                self.assertEqual(g.abs().max().item(), 0)

    def test_plane_tangent_matches_ellipsoid_peak(self):
        # A tilted, thin ellipsoid, with an off-center mean.
        k = (80.0, 90.0, 10.5, 8.5)
        eye = torch.eye(3, device="cuda")
        q = eye.new_tensor([[0.8, 0, 0.6, 0]])
        axes = eye.new_tensor([[0.28, 0, 0.96], [0, 1, 0], [-0.96, 0, 0.28]])
        scales = eye.new_tensor([[0.12, 0.09, 0.02]])
        slope = ray_slopes(eye.new_tensor([[18, 17]]), q, scales, eye, k)
        precision = axes @ torch.diag(scales[0] ** -2) @ axes.T
        ray = eye.new_tensor([0.1, 0.1, 1.0])
        d = ray.clone().requires_grad_()
        peak = (d @ precision @ ray) / (d @ precision @ d)
        grad = torch.autograd.grad(1 / peak, d)[0]
        torch.testing.assert_close(slope[0], grad[:2] / eye.new_tensor(k[:2]))

    def test_rgbz_and_second_moment_gradients(self):
        def value(rows):
            return torch.tensor(rows, device="cuda", dtype=torch.float32, requires_grad=True)

        xy = value([[5.7, 6.4], [7.1, 5.6]])
        conic = value([[0.3, 0.09, 0.6], [0.5, -0.05, 0.3]])
        features = value([[0.2, 0.8, 0.4, 1.3], [0.7, 0.1, 0.9, 2.6]])
        opacity = value([[0.7], [0.8]])
        # Second slope intentionally crosses the grazing-angle clamp.
        slopes = value([[0.08, 0.03], [0.32, -0.26]])
        hits = torch.ones(2, dtype=torch.int32, device="cuda")
        args = xy, features[:, 3].detach().contiguous(), hits * 6, conic, hits, features, opacity
        image, alpha, second, _ = render_channels(
            *args, 12, 14, mapping=True, slopes=slopes, moments=True
        )
        pixels = xy.new_tensor([[6, 7], [7, 6], [5, 6]])
        x, y = pixels.long().T
        actual = torch.cat((image[y, x], alpha[y, x, None], second[y, x, None]), dim=-1)
        diff = xy[:, None] - pixels
        dx, dy = diff.unbind(2)
        a, b, c = conic[:, None].unbind(-1)
        weight = opacity * torch.exp(-0.5 * (a * dx**2 + c * dy**2) - b * dx * dy)
        weight = torch.stack((weight[0], (1 - weight[0]) * weight[1]))
        tilt = (diff * slopes[:, None]).sum(-1)
        depth = features[:, 3:4] / (1 - tilt).clamp(0.75, 1.25)
        expected = torch.cat(
            (
                weight.T @ features[:, :3],
                (weight * depth).sum(0)[:, None],
                weight.sum(0)[:, None],
                (weight * depth.square()).sum(0)[:, None],
            ),
            dim=1,
        )
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        params = xy, conic, features, opacity, slopes
        upstream = xy.new_tensor([0.23, -0.31, 0.45, 0.8, -0.2, 0.37]).expand_as(actual)
        for gpu, ref in zip(
            torch.autograd.grad(actual, params, upstream),
            torch.autograd.grad(expected, params, upstream),
        ):
            torch.testing.assert_close(gpu, ref, atol=2e-6, rtol=1e-4)

    def test_normals_and_distortion(self):
        view = SimpleNamespace(
            **{
                k: torch.tensor(v, device="cuda")
                for k, v in dict(fx=32.0, fy=32.0, cx=16.0, cy=16.0, height=32, width=32).items()
            }
        )
        coverage = torch.ones(32, 32, device="cuda")
        depth = coverage * 2
        sample = dict(depth_image=depth[..., None])

        def loss(z, variance):
            img = z[..., None].expand(-1, -1, 4)
            return surface_loss(img, coverage, z.square() + variance, sample, view)

        self.assertLess(loss(depth, 0).item(), 1e-7)
        self.assertGreater(loss(depth, 0.01).item(), 1e-4)
        tilted = (depth + torch.linspace(0, 0.5, 32, device="cuda")).requires_grad_()
        self.assertGreater(loss(tilted, 0).item(), 1e-5)
        sample["depth_image"][::2, 2] = float("nan")
        grad = torch.autograd.grad(loss(tilted, 0.01), tilted)[0]
        self.assertTrue(torch.isfinite(grad).all())
