"""GPU checks of the trainable RGB-D compositor against ordinary PyTorch autograd."""

import unittest

import torch
from gaussian_splatting_slam.tracking_raster import rasterize_map


def reference(args, pixels):
    """Independent front-to-back prefix products at pixels in a single occupied tile."""
    xy, depth, _, conic, _, features, opacity = args
    order = depth.argsort(stable=True)
    dx, dy = (xy[:, None, :] - pixels).unbind(-1)
    a, b, c = conic[:, None, :].unbind(-1)
    sigma = 0.5 * (a * dx.square() + c * dy.square()) + b * dx * dy
    raw = opacity * torch.exp(-sigma)
    accepted = torch.where((sigma >= 0) & (raw >= 1 / 255), raw.clamp_max(0.999), 0)[order]
    # The sample crossing the stopping threshold is excluded along with all later samples.
    accepted = torch.where((1 - accepted).cumprod(0) > 1e-4, accepted, 0)
    trans = torch.cat((accepted.new_ones(1, len(pixels)), (1 - accepted).cumprod(0)))
    weights = (trans[:-1] * accepted).T
    image = (weights[..., None] * features[order]).sum(1)
    return image, 1 - trans[-1]


class JointRasterChecks(unittest.TestCase):
    height, width = 13, 15

    def scene(self, count=2, visible=True):
        def values(rows):
            return torch.tensor(rows, device="cuda", dtype=torch.float32)[:count].requires_grad_()

        xy = values([[6.25, 6.5], [7.5, 7.75]])
        conic = values([[0.41, -0.07, 0.31], [0.32, 0.08, 0.44]])
        features = values([[0.9, 0.1, 0.2, 2.1], [0.2, 0.3, 0.8, 1.3]])
        opacity = values([[0.65], [0.7]])
        hits = torch.full((count,), int(visible), device="cuda", dtype=torch.int32)
        # Sorting is discrete. The independent Z feature remains differentiable.
        return xy, xy.new_tensor([2, 1])[:count], 5 * hits, conic, hits, features, opacity

    def test_no_hits(self):
        for count in (0, 2):
            with self.subTest(count=count):
                args = self.scene(count, visible=False)
                image, alpha = rasterize_map(*args, self.height, self.width)
                self.assertEqual(image.shape, (self.height, self.width, 4))
                self.assertEqual(alpha.shape, (self.height, self.width))
                self.assertFalse(image.any() or alpha.any())
                inputs = args[0], args[3], args[5], args[6]
                grads = torch.autograd.grad(image.sum() + alpha.sum(), inputs)
                for param, grad in zip(inputs, grads):
                    torch.testing.assert_close(grad, torch.zeros_like(param))

    def test_image_and_alpha_gradients(self):
        # Include empty pixels, overlapping splats and a partial tile. Mixed
        # cotangents test the summation of contributions from multiple warps.
        for output in ("image", "alpha", "both"):
            with self.subTest(output=output):
                args = self.scene()
                xy, _, _, conic, _, features, opacity = args
                image, alpha = rasterize_map(*args, self.height, self.width)
                pixels = xy.new_tensor([[7, 7], [6, 6], [8, 9], [9, 4], [0, 0], [14, 12]])
                x, y = pixels.long().unbind(1)
                actual = image[y, x], alpha[y, x]
                expected = reference(args, pixels)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                rgbz_grad = xy.new_tensor([0.3, -0.4, 0.7, 0.9])
                alpha_grad = xy.new_tensor([-0.6, 0.4, 0.9, 0.15, 0.2, -1.0])

                def loss(rgbz, mask):
                    color_depth = (rgbz * rgbz_grad).sum()
                    coverage = (mask * alpha_grad).sum()
                    if output == "image":
                        return color_depth
                    if output == "alpha":
                        return coverage
                    return color_depth + coverage

                inputs = xy, conic, features, opacity
                gradients = torch.autograd.grad(loss(*actual), inputs)
                # Only the reference's alpha-only graph omits the RGBZ features.
                target = torch.autograd.grad(loss(*expected), inputs, allow_unused=True)
                for param, grad, ref in zip(inputs, gradients, target):
                    if ref is None:
                        self.assertTrue(param is features and output == "alpha")
                        ref = torch.zeros_like(param)
                    torch.testing.assert_close(grad, ref, rtol=2e-4, atol=2e-6)

    def test_clipping_and_early_termination_across_batches(self):
        n = 260
        depth = torch.linspace(3.0, 1.0, n, device="cuda")
        xy = depth.new_tensor([6.5, 6.75]).repeat(n, 1)
        xy[2] = depth.new_tensor([7.025, 7.025])
        conic = depth.new_tensor([0.4, 0.07, 0.3]).repeat(n, 1)
        features = torch.stack((depth / 4, depth % 1, depth / 3, depth), 1)
        opacity = depth.new_full((n, 1), 0.005)
        opacity[:4, 0] = depth.new_tensor([0.4, 0.95, 1.0, 0.2])
        opacity[-1] = 0.001
        hits = torch.ones(n, dtype=torch.int32, device="cuda")
        inputs = xy, conic, features, opacity
        for param in inputs:
            param.requires_grad_()
        args = xy, depth, hits * 5, conic, hits, features, opacity
        image, alpha = rasterize_map(*args, self.height, self.width)
        rgbz, mask = reference(args, xy.new_tensor([[7, 7]]))
        actual = torch.cat((image[7, 7], alpha[7, 7:8]))
        expected = torch.cat((rgbz[0], mask))
        torch.testing.assert_close(actual, expected, rtol=5e-5, atol=2e-6)
        cotangent = xy.new_tensor([0.3, -0.4, 0.7, 0.9, -0.5])
        gradients = torch.autograd.grad(actual, inputs, cotangent)
        target = torch.autograd.grad(expected, inputs, cotangent)
        for grad, ref in zip(gradients, target):
            torch.testing.assert_close(grad, ref, rtol=3e-4, atol=3e-6)
            # IDs 0 and 1 are beyond the stopping point. The nearest ID is too faint.
            self.assertFalse(grad[:2].any() or grad[-1].any())
        # The capped sample still contributes all four features.
        for grad in (gradients[0], gradients[1], gradients[3]):
            self.assertFalse(grad[2].any())
        self.assertTrue(gradients[2][2].ne(0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
