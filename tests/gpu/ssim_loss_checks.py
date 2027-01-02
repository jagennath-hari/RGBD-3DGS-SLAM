"""Compare CUDA mapping loss against a double-precision masked SSIM reference."""

import unittest

import torch
import torch.nn.functional as F
from gaussian_splatting_slam.ssim_loss import image_loss
from gaussian_splatting_slam.tracking_loss import apply_exposure
from gaussian_splatting_slam.uncertainty import mapping_losses
from gaussian_splatting_slam.window_adjustment import normalized_losses, rgbd_losses


def reference(rgb, target, lit, weights):
    rgb, target = rgb.double(), target.double()
    kernel = torch.arange(-5, 6, dtype=rgb.dtype, device=rgb.device)
    kernel = torch.softmax(-0.5 * (kernel / 1.5).square(), dim=0)
    window = torch.outer(kernel, kernel)[None, None]
    samples = (rgb, target, rgb.square(), target.square(), rgb * target, torch.ones_like(rgb))
    packed = (torch.cat(samples, dim=-1) * lit).permute(2, 0, 1)
    means = F.conv2d(packed[:, None], window, padding=5)[:, 0].permute(1, 2, 0)
    u, v, xx, yy, xy, support = means.chunk(6, dim=-1)
    u, v, xx, yy, xy = (value / support.clamp_min(1e-12) for value in (u, v, xx, yy, xy))
    luminance = (2 * u * v + 1e-4) / (u.square() + v.square() + 1e-4)
    variance = xx - u.square() + yy - v.square()
    contrast = (2 * (xy - u * v) + 9e-4) / (variance + 9e-4)
    loss = (0.8 * (rgb - target).abs() + 0.2 * (1 - luminance * contrast)) * lit
    return (loss if weights is None else loss * weights[..., None]).mean()


class SSIMLossChecks(unittest.TestCase):
    def test_partial_tiles_masks_weights_and_exposure(self):
        rng = torch.Generator(device="cuda").manual_seed(834)
        for h, w in ((1, 1), (5, 9), (31, 47)):
            rgb = torch.rand(h, w, 4, device="cuda", generator=rng, requires_grad=True)
            target = torch.rand(h, w, 3, device="cuda", generator=rng)
            lit = torch.rand(h, w, 1, device="cuda", generator=rng) > 0.2
            lit[0, 0] = True
            exposure = rgb.new_tensor([0.1, -0.02], requires_grad=True)
            for weight in (None, torch.rand(h, w, device="cuda", generator=rng)):
                with self.subTest(height=h, width=w, weighted=weight is not None):

                    def evaluate(loss):
                        adjusted = apply_exposure(rgb[..., :3], exposure)
                        value = loss(adjusted, target, lit, weight)
                        grads = torch.autograd.grad(0.45 * value, (rgb, exposure))
                        return value.float(), grads

                    actual = evaluate(image_loss)
                    expected = evaluate(reference)
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-4)
                    self.assertTrue((actual[1][0][~lit[..., 0]] == 0).all())

    def test_blank_and_constant_windows(self):
        rgb = torch.full((13, 19, 3), 0.5, device="cuda", requires_grad=True)
        for visible in (False, True):
            lit = torch.full_like(rgb[..., :1], visible, dtype=torch.bool)
            target = rgb.detach() if visible else torch.zeros_like(rgb)
            loss = image_loss(rgb, target, lit)
            (grad,) = torch.autograd.grad(loss, rgb)
            self.assertAlmostEqual(loss.item(), 0, places=5)
            torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-6, rtol=0)

    def test_preserve_metric_depth_values_and_derivatives(self):
        rng = torch.Generator(device="cuda").manual_seed(981)
        image = torch.rand(19, 23, 4, generator=rng, device="cuda", requires_grad=True)
        alpha = torch.rand(19, 23, generator=rng, device="cuda", requires_grad=True)
        depth = torch.rand(19, 23, 1, generator=rng, device="cuda")
        depth[::7] = float("nan")
        depth[1::7] = 0
        target = torch.randint(256, (19, 23, 3), generator=rng, device="cuda", dtype=torch.uint8)
        sample = dict(image=target, depth_image=depth, exposure=[0.2, 0.01])
        for loss in (
            lambda enabled: rgbd_losses(image[..., :3], image[..., 3:], sample, ssim=enabled),
            lambda enabled: normalized_losses(image, alpha, sample, ssim=enabled, fused=True),
            lambda enabled: mapping_losses(image, alpha, sample, normalized=True, ssim=enabled),
        ):
            base = loss(False)["depth_loss"]
            terms = loss(True)
            self.assertGreater(base.item(), 0)
            self.assertTrue(torch.isfinite(terms["main_loss"]))
            inputs = (image, alpha)
            before = torch.autograd.grad(base, inputs, allow_unused=True)
            after = torch.autograd.grad(terms["depth_loss"], inputs, allow_unused=True)
            torch.testing.assert_close((base, before), (terms["depth_loss"], after))
