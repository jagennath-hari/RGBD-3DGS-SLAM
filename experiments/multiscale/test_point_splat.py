"""CPU checks for the projected point renderer. No scene data required."""

import math
import unittest

import torch

from point_splat import render


class PointSplatTests(unittest.TestCase):
    def test_bilinear_taps_and_uncovered_pixels(self):
        point = torch.tensor([[1.25, 2.75]])
        rgb, depth, alpha = render(
            point, torch.tensor([2.0]), torch.ones(1, 3), torch.ones(1), torch.ones(1), 5, 7
        )
        torch.testing.assert_close(alpha[2:4, 1:3], torch.tensor([[3, 1], [9, 3]]) / 16)
        self.assertEqual(alpha.sum().item(), 1)
        torch.testing.assert_close(rgb[..., 0], alpha)
        torch.testing.assert_close(depth, (alpha > 0).float() * 2)

    def test_nearer_coarse_point_occludes_fine_point_and_ties_are_stable(self):
        xy = torch.tensor([[2.0, 2.0], [2.5, 2.5]])
        colors = torch.eye(3)[:2]
        for front_z, expected, expected_depth in (
            (1.0, [0.0, 1.0, 0.0], 1.0),
            (3.0, [1.0, 0.0, 0.0], 3.0),
        ):
            rgb, depth, alpha = render(
                xy,
                torch.tensor([3.0, front_z]),
                colors,
                torch.ones(2),
                torch.tensor([1.0, 2.0]),
                5,
                5,
            )
            torch.testing.assert_close(rgb[2, 2], torch.tensor(expected))
            self.assertEqual(alpha[2, 2].item(), 1)
            self.assertEqual(depth[2, 2].item(), expected_depth)

    def test_partial_occlusion_across_scales(self):
        z = torch.tensor([3.0, 1.0], requires_grad=True)
        rgb, depth, alpha = render(
            torch.tensor([[2.0, 2.0], [2.5, 2.5]]),
            z,
            torch.eye(3)[:2],
            torch.tensor([0.75, 0.5]),
            torch.tensor([1.0, 2.0]),
            5,
            5,
        )
        self.assertEqual(alpha[2, 2].item(), 0.875)
        torch.testing.assert_close(rgb[2, 2], torch.tensor([0.375, 0.5, 0.0]))
        torch.testing.assert_close(depth[2, 2], torch.tensor(13 / 7))
        depth[2, 2].backward()
        torch.testing.assert_close(z.grad, torch.tensor([3 / 7, 4 / 7]))

    def test_log_scale_blend_and_boundaries(self):
        def alpha(r):
            return render(
                torch.tensor([[2.2, 2.3]]),
                torch.ones(1),
                torch.ones(1, 3),
                torch.tensor([0.8]),
                torch.tensor([r]),
                7,
                9,
            )[2]

        torch.testing.assert_close(alpha(math.sqrt(2)), (alpha(1.0) + alpha(2.0)) / 2)
        for r in (1.0, 2.0, 4.0):
            torch.testing.assert_close(alpha(r - 1e-5), alpha(r + 1e-5), atol=2e-5, rtol=0)
        torch.testing.assert_close(alpha(16.0), alpha(4.0))

    def test_clipping_and_empty_input(self):
        for count in (0, 1):
            outputs = render(
                torch.zeros(count, 2),
                -torch.ones(count),
                torch.ones(count, 3),
                torch.ones(count),
                torch.ones(count),
                3,
                5,
            )
            self.assertTrue(all((t == 0).all() for t in outputs))
        alpha = render(
            torch.tensor([[-0.5, 0.0]]),
            torch.ones(1),
            torch.ones(1, 3),
            torch.ones(1),
            torch.ones(1),
            3,
            5,
        )[2]
        self.assertEqual(alpha.sum().item(), 0.5)

    def test_gradients_inside_cells(self):
        inputs = (
            [[2.1, 2.3], [2.8, 2.4]],
            [1.8, 2.3],
            [[0.4, 0.8, 0.2], [0.8, 0.1, 0.3]],
            [0.75, 0.6],
            [1.3, 2.3],
        )
        tensors = tuple(torch.tensor(t, dtype=torch.double, requires_grad=True) for t in inputs)
        self.assertTrue(torch.autograd.gradcheck(lambda *a: render(*a, 5, 6), tensors))
