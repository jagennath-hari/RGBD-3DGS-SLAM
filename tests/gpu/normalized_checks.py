"""GPU parity and coverage checks for opacity-normalized joint mapping."""

import unittest

import torch
from gaussian_splatting_slam.window_adjustment import normalized_losses


class NormalizedLossChecks(unittest.TestCase):
    def test_coverage_gradient(self):
        # An isolated surface's expected depth is independent of its opacity.
        for fused in (False, True):
            with self.subTest(fused=fused):
                alpha = torch.tensor([[0, 0.49, 0.5, 0.8]], device="cuda", requires_grad=True)
                z = torch.full_like(alpha, 2, requires_grad=True)
                image = torch.stack((alpha, alpha, alpha, alpha * z), -1)
                sample = {
                    "image": torch.zeros_like(image[..., :3], dtype=torch.uint8),
                    "depth_image": torch.ones_like(alpha[..., None]),
                }
                loss = normalized_losses(image, alpha, sample, fused=fused)["depth_loss"]
                self.assertAlmostEqual(loss.item(), 0.05)
                da, dz = torch.autograd.grad(loss, (alpha, z))
                torch.testing.assert_close(da, torch.zeros_like(da), atol=1e-7, rtol=0)
                torch.testing.assert_close(dz, dz.new_tensor([[0, 0, 0.025, 0.025]]))

    def test_fused_values_and_gradients(self):
        rng = torch.Generator(device="cuda").manual_seed(17)
        image = torch.rand(31, 47, 4, device="cuda", generator=rng, requires_grad=True)
        alpha = torch.rand(31, 47, device="cuda", generator=rng, requires_grad=True)
        rgb = torch.randint(256, (31, 47, 3), device="cuda", generator=rng, dtype=torch.uint8)
        rgb[0] = 0
        depth = torch.rand(31, 47, 1, device="cuda", generator=rng)
        depth[::9] = float("nan")
        depth[1::9] = 0
        for exposure in (None, image.new_tensor([0.1, -0.2], requires_grad=True)):
            with self.subTest(exposure=exposure is not None):
                inputs = (image, alpha) if exposure is None else (image, alpha, exposure)
                sample = dict(image=rgb, depth_image=depth, exposure=exposure)

                def evaluate(fused):
                    terms = normalized_losses(image, alpha, sample, fused=fused)
                    loss = 0.75 * terms["main_loss"] + 1.25 * terms["depth_loss"]
                    return terms, torch.autograd.grad(loss, inputs)

                torch.testing.assert_close(evaluate(True), evaluate(False), rtol=1e-5, atol=1e-7)
