"""Independent geometry and gradient checks for ray-dependent RGB-D rendering."""

import unittest
from types import SimpleNamespace

import torch
from gaussian_splatting_slam.ray_surface import ray_slopes, surface_loss
from gaussian_splatting_slam.tracking_raster import render_channels


class RayChecks(unittest.TestCase):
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
