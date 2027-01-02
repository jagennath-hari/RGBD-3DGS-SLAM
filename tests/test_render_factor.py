"""Check the image warp against SE(3) perturbations and the production CUDA renderer."""

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import expm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
if find_spec("torch") is not None:
    import torch

    from render_factor import normal_equations, raster_jacobian, render_measurement, warp_jacobian
else:
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch required for render factors")
class RenderTests(unittest.TestCase):
    def test_right_retraction_all_axes_and_channels(self):
        intrinsics = (515.0, 490.0, 323.0, 241.0)
        fx, fy, cx, cy = intrinsics
        u, v, z = 123.5, 366.5, 2.8
        dx = np.array([0.08, -0.03, 0.04, 0.005])
        dy = np.array([-0.01, 0.02, 0.06, -0.009])
        point = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z, 1])

        def residual(twist):
            x, y, w, a, b, c = twist
            tangent = [[0, -w, y, a], [w, 0, -x, b], [-y, x, 0, c], [0, 0, 0, 0]]
            px, py, pz, _ = expm(-np.array(tangent)) @ point
            r = (u - cx - fx * px / pz) * dx + (v - cy - fy * py / pz) * dy
            r[3] += pz - z
            return r

        eps = 1e-6
        numeric = np.column_stack(
            [(residual(d) - residual(-d)) / (2 * eps) for d in np.eye(6) * eps]
        )
        inputs = [torch.as_tensor(x, dtype=torch.float64)[None] for x in (u, v, z, dx, dy)]
        analytical = warp_jacobian(*inputs, intrinsics)[0]
        np.testing.assert_allclose(analytical.numpy(), numeric, atol=1e-7)

    def test_planar_depth_step_and_missing_support(self):
        image = torch.full((96, 128, 3), 127, dtype=torch.uint8)
        z = torch.full((96, 128, 1), 2.0)
        rgbd = torch.cat((image / 255.0, z), dim=2)
        batch = {"image": image, "depth_image": z - 0.02}
        alpha = torch.ones_like(z[..., 0])
        k = (128.0, 130.0, 64.0, 48.0)
        h, g, count = normal_equations(rgbd, alpha, batch, k, 0.2)
        self.assertEqual(count, 12 * 16)
        self.assertTrue(np.isfinite(h).all())
        np.testing.assert_allclose(h, h.T, atol=1e-9)
        np.testing.assert_allclose(-np.linalg.pinv(h) @ g, [0, 0, 0, 0, 0, 0.02], atol=1e-6)
        self.assertIsNone(normal_equations(rgbd, alpha * 0.1, batch, k, 0.2))
        batch["depth_image"].fill_(float("nan"))
        self.assertIsNone(normal_equations(rgbd, alpha, batch, k, 0.2))


@unittest.skipUnless(
    torch is not None and torch.cuda.is_available() and find_spec("gaussian_splatting_slam"),
    "SplatSLAM CUDA mapper required",
)
class RasterTests(unittest.TestCase):
    def setUp(self):
        self.size = (192, 256)
        self.k = (220.0, 225.0, 128.0, 96.0)
        pose = self.pose = torch.eye(4, device="cuda")
        self.rng = torch.Generator(device="cuda").manual_seed(42)
        xy = torch.cartesian_prod(torch.arange(-14, 15), torch.arange(-10, 11)).to(pose) / 10
        n = len(xy)
        self.model = SimpleNamespace(
            means=torch.cat((xy, 2.0 + 0.1 * xy[:, :1]), dim=1).requires_grad_(),
            quats=pose[0].repeat(n, 1),
            scales=pose.new_full((n, 3), -2.5),
            features_dc=torch.rand((n, 3), generator=self.rng, device="cuda") * 2 - 1,
            features_rest=pose.new_zeros(n, 0, 3),
            opacities=pose.new_full((n, 1), 4.0),
            step=0,
            config=SimpleNamespace(sh_degree=0, sh_degree_interval=1),
        )

    def test_frozen_render_with_affine_exposure(self):
        from gaussian_splatting_slam.raster_tracking import FrozenMap

        h, w = self.size
        model, pose, k = self.model, self.pose, self.k
        with torch.no_grad():
            scene = FrozenMap(model, pose, k, h, w, downsample=1, stable_projection=True)
            rgb, z, _ = scene.render(pose.new_zeros(6))
        observed = dict(
            image=((0.75 * rgb + 0.03).clamp(0, 1) * 255).round().byte(),
            depth_image=z[..., None],
        )
        exposure = pose.new_tensor([np.log(0.75), 0.03])
        info, grad, count = render_measurement(model, pose, k, observed, 0.2, exposure)
        self.assertGreater(count, 100)
        self.assertGreater(np.linalg.eigvalsh(info).min(), 0)
        self.assertLess(np.linalg.norm(np.linalg.solve(info, grad)), 0.002)
        # A small lateral error must move the synthetic camera back toward
        # the observation under the graph's right-retraction convention.
        pose[0, 3] = 0.01
        for direct in (False, True):
            with self.subTest(direct=direct):
                info, grad, _ = render_measurement(
                    model, pose, k, observed, 0.2, exposure, direct=direct
                )
                step = -np.linalg.solve(info, grad)
                self.assertLess(abs(0.01 + step[3]), 0.005)
        self.assertIsNone(model.means.grad)

    def test_direct_differences_follow_cuda_adjoint_for_anisotropic_splats(self):
        from gaussian_splatting_slam.raster_tracking import FrozenMap

        # Overlapping tilted anisotropic splats with two depth layers.
        pose, model = self.pose, self.model
        pose[:3, :3] = pose.new_tensor(expm([[0, -0.24, 0.03], [0.24, 0, 0.09], [-0.03, -0.09, 0]]))
        pose[:3, 3] = pose.new_tensor([0.03, 0.02, -0.04])
        model.means.detach()[::5, 2] -= 0.35
        model.scales[:, 0] = -2.0
        model.scales[:, 2] = -3.0
        model.quats[:, 2] = 0.4
        scene = FrozenMap(model, pose, self.k, *self.size, downsample=1, stable_projection=True)
        delta = pose.new_zeros(6, requires_grad=True)
        rgb, z, alpha = scene.render(delta)
        v = torch.arange(20, 172, 8, device="cuda")
        u = torch.arange(20, 236, 8, device="cuda")
        v, u = torch.cartesian_prod(v, u).T
        predicted = torch.cat((rgb[v, u], z[v, u, None]), 1)
        jac, stable = raster_jacobian(scene, predicted, v, u, None)
        stable &= alpha[v, u] > 0.8
        self.assertGreater(int(stable.sum()), 100)
        # Check the derivative of squared RGB-D values against the independent
        # reverse-mode pose adjoint, converting world to right-camera axes.
        weights = predicted.detach() * stable[:, None]
        adjoint = torch.autograd.grad(predicted, delta, weights)[0]
        reference = -(adjoint.reshape(2, 3) @ pose[:3, :3]).flatten()
        actual = (jac * weights[..., None]).sum((0, 1))
        full = torch.cat((rgb, z[..., None]), -1)
        warp = warp_jacobian(
            u,
            v,
            z[v, u],
            (full[v, u + 1] - full[v, u - 1]) / 2,
            (full[v + 1, u] - full[v - 1, u]) / 2,
            self.k,
        )
        approximate = (warp * weights[..., None]).sum((0, 1))
        for axes in (slice(0, 3), slice(3, 6)):
            error = (actual - reference)[axes].norm()
            self.assertLess(error, 0.05 * reference[axes].norm())
            self.assertLess(error, (approximate - reference)[axes].norm())
