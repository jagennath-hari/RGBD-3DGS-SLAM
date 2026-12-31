import math
import unittest
from types import SimpleNamespace

import torch

from gaussian_splatting_slam.surface import orient_seeds, shape_penalty


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.depth = torch.full((11, 11, 1), 2.0, device="cuda")
        self.camera = SimpleNamespace(
            camera_to_worlds=self.depth.new_tensor([[[0, 0, -1, 1], [0, -1, 0, 0], [-1, 0, 0, 0]]]),
            fx=torch.tensor(100.0),
            fy=torch.tensor(100.0),
            cx=torch.tensor(5.0),
            cy=torch.tensor(5.0),
        )

    def orient(self):
        return orient_seeds(
            self.camera,
            {"depth_image": self.depth},
            self.depth.new_tensor([[3.0, 0.0, 0.0]]),
            self.depth.new_zeros(1, 3),
        )

    def test_flat_plane_under_rotated_camera(self):
        scales, quat = self.orient()
        torch.testing.assert_close(scales, self.depth.new_tensor([[0.0, 0.0, -math.log(3)]]))
        torch.testing.assert_close(quat, self.depth.new_tensor([[1, 0, 1, 0]]) / math.sqrt(2))
        self.assertEqual(shape_penalty(scales.exp()).item(), 0)

    def test_discontinuity_no_flattening(self):
        for z in (float("nan"), 1.0, 0.0):
            self.depth[5, 8] = z
            scales, quat = self.orient()
            self.assertEqual(scales.abs().sum().item(), 0)
            torch.testing.assert_close(quat, self.depth.new_tensor([[1, 0, 0, 0]]))

    def test_regularizer_finite(self):
        scales = self.depth.new_tensor([[1, 1, 0.05], [1, 1, 1]]).requires_grad_()
        shape_penalty(scales).backward()
        self.assertTrue(scales.grad.isfinite().all())
        self.assertLess(scales.grad[0, 2].item(), 0)
