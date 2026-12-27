"""CUDA checks against a differentiable, single-pixel RGB-D compositor."""

import unittest

import torch
from gaussian_splatting_slam.tracking_raster import rasterize


class RasterChecks(unittest.TestCase):
    height, width = 19, 35

    def scene(self, count, visible=True, planar=False):
        # Both footprints lie in the middle 16x16 tile. This leaves empty bins
        # on both sides and a partial bottom row of tiles.
        def values(rows):
            return torch.tensor(rows, device="cuda", dtype=torch.float32)[:count]

        xy = values([[22.25, 6.5], [23.5, 7.75]]).requires_grad_()
        conic = values([[0.41, -0.07, 0.31], [0.32, 0.08, 0.44]]).requires_grad_()
        features = values([[0.9, 0.1, 0.2, 2.0], [0.2, 0.3, 0.8, 2.0 if planar else 1.0]])
        opacity = values([[0.65], [0.7]])
        # Input order is back to front. The sort key is separate from the
        # differentiable depth feature, as in the tracker's tie groups.
        order = values([2.0, 1.0])
        hits = torch.full((count,), int(visible), device="cuda", dtype=torch.int32)
        return xy, order, hits * 6, conic, hits, features.requires_grad_(), opacity

    def test_empty_scene(self):
        for count in (0, 2):
            with self.subTest(count=count):
                args = self.scene(count, visible=False)
                image, alpha = rasterize(*args, self.height, self.width)
                self.assertEqual(image.shape, (self.height, self.width, 4))
                self.assertEqual(alpha.shape, (self.height, self.width))
                self.assertFalse(image.any() or alpha.any())
                inputs = args[0], args[3], args[5]
                grads = torch.autograd.grad(image.sum() + alpha.sum(), inputs)
                for grad in grads:
                    self.assertFalse(grad.any())

    def test_planar_depth_and_empty_tiles(self):
        image, alpha = rasterize(*self.scene(2, planar=True), self.height, self.width)
        self.assertTrue((alpha > 0.1).any())
        torch.testing.assert_close(image[..., 3], 2 * alpha)
        for tensor in (image, alpha):
            self.assertFalse(tensor[:, :16].any() or tensor[:, 32:].any() or tensor[16:].any())

    def test_last_partial_tile_singleton(self):
        xy, order, _, conic, hits, features, opacity = self.scene(2)
        xy = xy.new_tensor([[7, 7], [34, 18]])
        image, alpha = rasterize(
            xy, order, hits * 2, conic, hits, features, opacity, self.height, self.width
        )
        torch.testing.assert_close(alpha[18, 34], opacity[1, 0])
        torch.testing.assert_close(image[18, 34], features[1] * opacity[1])
        (grad,) = torch.autograd.grad(image[18, 34, 3], features)
        torch.testing.assert_close(grad[:, 3], opacity.new_tensor([0.0, 0.7]))

    def test_second_batch_cutoff_and_cap(self):
        # Descending input depths put IDs 3, 2, 1, 0 in the second 256-lane load.
        n = 260
        order = torch.linspace(3.0, 1.0, n, device="cuda")
        xy = order.new_tensor([22.5, 6.75]).repeat(n, 1)
        xy[2] = order.new_tensor([23.025, 7.025])
        xy.requires_grad_()
        conic = order.new_tensor([0.4, 0.07, 0.3]).repeat(n, 1).requires_grad_()
        features = torch.stack((order / 4, order % 1, order / 3, order), 1).requires_grad_()
        opacity = order.new_full((n, 1), 0.005)
        opacity[:4, 0] = order.new_tensor([0.4, 0.95, 1.0, 0.2])
        hits = torch.ones(n, dtype=torch.int32, device="cuda")
        image, alpha = rasterize(xy, order, hits * 6, conic, hits, features, opacity, 16, 32)

        # Independent front-to-back prefix products. ID 2 saturates the opacity
        # cap but still contributes depth. ID 1 would cross the stop threshold,
        # so neither it nor ID 0 should contribute.
        dx, dy = (xy - xy.new_tensor([23, 7])).unbind(1)
        a, b, c = conic.unbind(1)
        sigma = 0.5 * (a * dx.square() + c * dy.square()) + b * dx * dy
        raw = opacity[:, 0] * (-sigma).exp()
        accepted = raw[2:].flip(0).clamp_max(0.999)
        trans = torch.cat((raw.new_ones(1), (1 - accepted).cumprod(0)))
        self.assertGreater(trans[-1].item(), 1e-4)
        self.assertLess((trans[-1] * (1 - raw[1])).item(), 1e-4)
        rgbd = torch.cat((features[:, :3].detach(), features[:, 3:]), 1)
        expected = ((trans[:-1] * accepted)[:, None] * rgbd[2:].flip(0)).sum(0)
        reference = torch.cat((expected, 1 - trans[-1:]))
        actual = torch.cat((image[7, 23], alpha[7, 23:24]))
        torch.testing.assert_close(actual, reference, rtol=5e-5, atol=2e-6)
        inputs = xy, conic, features
        cotangent = xy.new_tensor([0.3, -0.4, 0.7, 0.9, -0.5])
        gradients = torch.autograd.grad(actual, inputs, cotangent)
        target = torch.autograd.grad(reference, inputs, cotangent)
        for grad, ref in zip(gradients, target):
            torch.testing.assert_close(grad, ref, rtol=3e-4, atol=2e-6)
            self.assertFalse(grad[:2].any())
        self.assertFalse(gradients[0][2].any() or gradients[1][2].any())
        self.assertGreater(gradients[2][2, 3].item(), 0)

    def test_pixel_and_raster_derivatives(self):
        for count in (1, 2):
            with self.subTest(count=count):
                args = self.scene(count)
                xy, _, _, conic, _, features, opacity = args
                image, alpha = rasterize(*args, self.height, self.width)
                # Analytic splat contributions away from cutoff and clamping.
                # Autograd through this scalar reference includes the full
                # independent xy coefficient, not a symmetric half-gradient.
                dx, dy = (xy - xy.new_tensor([23, 7])).unbind(1)
                a, b, c = conic.unbind(1)
                sigma = 0.5 * (a * dx.square() + c * dy.square()) + b * dx * dy
                weights = opacity[:, 0] * torch.exp(-sigma)
                transmittance = xy.new_ones(())
                expected = xy.new_zeros(4)
                for i in reversed(range(count)):
                    rgbd = torch.cat((features[i, :3].detach(), features[i, 3:]))
                    expected = expected + transmittance * weights[i] * rgbd
                    transmittance = transmittance * (1 - weights[i])
                actual = torch.cat((image[7, 23], alpha[7, 23:24]))
                reference = torch.cat((expected, (1 - transmittance).view(1)))
                torch.testing.assert_close(actual, reference)
                cotangent = xy.new_tensor([0.3, -0.4, 0.7, 0.9, -0.5])
                inputs = xy, conic, features
                gradients = torch.autograd.grad(actual, inputs, cotangent)
                target = torch.autograd.grad(reference, inputs, cotangent)
                for grad, ref in zip(gradients, target):
                    torch.testing.assert_close(grad, ref, rtol=2e-4, atol=2e-6)

    def test_half_transmittance_visibility(self):
        import _splatslam_rgbd as cuda
        from gaussian_splatting_slam.tracking_raster import _bins

        # Two subpixel footprints with only one contributing pixel. Front
        # opacity .4 leaves .6 transmittance. The rear sample leaves .36.
        xy, order, radii, conic, hits, features, opacity = self.scene(2)
        xy = xy.new_tensor([[23.0, 7.0], [23.0, 7.0]])
        conic = conic.new_tensor([[100.0, 0.0, 100.0]]).repeat(2, 1)
        ids, bins = _bins(xy, order, radii, hits, self.height, self.width)
        mask = cuda.visibility(
            self.height, self.width, ids, bins, xy, conic, features, opacity.fill_(0.4)
        )
        self.assertEqual(mask.tolist(), [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
