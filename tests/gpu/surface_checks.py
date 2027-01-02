import math
import unittest
from types import SimpleNamespace

import torch

from gaussian_splatting_slam.map_policy import geometry_step, surface_representatives
from gaussian_splatting_slam.surface import orient_seeds, shape_penalty, tangent_children


class GeometryPolicyTests(unittest.TestCase):
    def test_tangent_pair_needs_independent_views_on_same_surface(self):
        pose = torch.eye(4)[None, :3]
        camera = SimpleNamespace(
            camera_to_worlds=pose,
            fx=torch.tensor(100.0),
            fy=torch.tensor(100.0),
            cx=torch.tensor(5.0),
            cy=torch.tensor(5.0),
        )
        depth = torch.full((11, 11, 1), 2.0)
        first = camera, {"frame_index": 0, "depth_image": depth}
        other = camera, {"frame_index": 1, "depth_image": depth.clone()}
        parent = torch.tensor([[0.0, 0.0, -2]])
        children = torch.tensor([[0.01, 0, -2.01], [-0.01, 0, -1.99], [1.0, 1, 1]])
        original = children.clone()
        self.assertEqual(tangent_children(children, parent, [first, first]), 0)
        other[1]["depth_image"].fill_(1.0)
        self.assertEqual(tangent_children(children, parent, [first, other]), 0)
        other[1]["depth_image"].fill_(2.0)
        other[1]["depth_image"][5, 2] = float("nan")
        self.assertEqual(tangent_children(children, parent, [first, other]), 0)
        torch.testing.assert_close(children, original)
        other[1]["depth_image"][5, 2] = 2.0
        self.assertEqual(tangent_children(children, parent, [first, other]), 1)
        torch.testing.assert_close(children[:2, 2], torch.full((2,), -2.0))
        torch.testing.assert_close(children[:2].mean(0), parent[0])
        torch.testing.assert_close(children[:, :2], original[:, :2])
        torch.testing.assert_close(children[-1], original[-1])
        children[:2, 0] = 0
        children[:2, 2] = original[:2, 2]
        tangent_children(children, parent, [first, other])
        self.assertGreater(float((children[0] - children[1]).norm()), 0)
        torch.testing.assert_close(children[:2, 2], torch.full((2,), -2.0))

    def test_cell_representative_requires_support_and_strong_contribution(self):
        points = torch.tensor([[0.0, 0, 0], [0.015, 0, 0], [-0.003, 0, 0], [1.0, 0, 0]])
        model = SimpleNamespace(
            means=points, scales=torch.full_like(points, -4), opacities=torch.zeros(4, 1)
        )
        support = torch.tensor([4, 4, 4, 1])
        conflicts = torch.zeros_like(support)
        contribution = torch.tensor([0.2, 0.5, 0.3, 0.8])

        def keep():
            return surface_representatives(model, support, conflicts, contribution).tolist()

        self.assertEqual(keep(), [False, True, True, False])
        conflicts[1] = 1
        self.assertEqual(keep(), [True, False, True, False])
        model.opacities[0] = -9
        contribution[2] = 0.01
        self.assertFalse(any(keep()))

    def test_confidence_scales_adam_motion_only_for_geometry(self):
        params = [
            dict(name=name, params=[torch.nn.Parameter(torch.ones(4, 3))])
            for name in ("means", "scales", "quats", "features_dc", "opacities")
        ]
        optimizer = torch.optim.Adam(params, lr=0.1)
        for group in params:
            group["params"][0].grad = torch.ones(4, 3)
        optimizer.step()
        for group in params:
            group["params"][0].grad.zero_()
        strength = geometry_step(
            optimizer,
            torch.tensor([6, 4, 1, 8]),
            torch.tensor([0, 0, 0, 1]),
            torch.full((4,), 0.3),
        )
        torch.testing.assert_close(strength.flatten(), torch.tensor([0.9, 0.45, 0.0, 0.0]))
        color = params[3]["params"][0].detach()
        self.assertTrue((color < 0.9).all())
        torch.testing.assert_close(params[4]["params"][0], color)
        for group in params[:3]:
            torch.testing.assert_close(
                group["params"][0], color.lerp(torch.full_like(color, 0.9), strength)
            )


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
