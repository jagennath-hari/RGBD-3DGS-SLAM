"""Opt-in opacity policies on synthetic Gaussian rows."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from gaussian_splatting_slam import opacity
from gaussian_splatting_slam.online import OnlineMapper, resize_map
from gaussian_splatting_slam.refinement import DensityControl


class OpacityChecks(unittest.TestCase):
    def test_split_and_clone_preserve_center_transmittance(self):
        # Row 0 is too large and splits along the local y axis. Row 1 is
        # cloned. Row 2 is unchanged. The two channels have different logits.
        model = SimpleNamespace(
            means=torch.zeros(3, 3),
            scales=torch.tensor([[0.02, 0.1, 0.03], [0.02] * 3, [0.01] * 3]).log(),
            quats=torch.tensor([[1.0, 0, 0, 0]]).repeat(3, 1),
            features_dc=torch.ones(3, 3),
            features_rest=torch.zeros(3, 0, 3),
            opacities=torch.nn.Parameter(torch.tensor([[2.0], [-0.5], [0.25]])),
        )
        groups = [dict(name="opacities", params=[model.opacities])]
        opacity.enable_geometry(model, groups)
        optimizer = torch.optim.Adam(groups, lr=0.01)
        with torch.no_grad():
            model.geometry_logits.copy_(torch.tensor([[5.0], [1.0], [-0.1]]))
        (model.opacities + model.geometry_logits).sum().backward()
        optimizer.step()
        old = {g["name"]: g["params"][0].detach().clone() for g in groups}
        density = DensityControl(model.means, True, False, native=True, transmit=True)
        density.stats[:2, :2] = 1
        keep, extra, nc, ns, _, parents = density.plan(
            model, 50, False, 10, None, None, return_parents=True
        )
        self.assertEqual((nc, ns), (1, 1))
        self.assertEqual(parents.tolist(), [0, 0, 1])
        opacity.prepare_resize(model, optimizer, extra, parents, ns, True)
        offset = extra["means"][0]
        torch.testing.assert_close(offset, -extra["means"][1])
        width = extra["scales"][0].exp()
        torch.testing.assert_close(offset.square() + width.square(), model.scales[0].exp().square())
        weight = torch.exp(-0.5 * (offset / width).square().sum())
        resize_map(model, optimizer, keep, extra)
        for key, before in old.items():
            param = getattr(model, key)
            # Retained clone, unchanged survivor, two children and clone copy.
            p = param.sigmoid()
            torch.testing.assert_close((1 - p[0]) * (1 - p[4]), 1 - before[1].sigmoid())
            torch.testing.assert_close(
                (1 - p[2] * weight) * (1 - p[3] * weight), 1 - before[0].sigmoid()
            )
            self.assertTrue(torch.isfinite(param).all())
            for moment in ("exp_avg", "exp_avg_sq"):
                self.assertFalse(optimizer.state[param][moment][[0, 2, 3, 4]].any())
                self.assertTrue(optimizer.state[param][moment][1].any())

    def test_independent_rgb_and_depth_gradients(self):
        from gaussian_splatting_slam.tracking_raster import render_channels

        xy = torch.tensor([[4.0, 4.0]], device="cuda")
        hits = torch.ones(1, dtype=torch.int32, device="cuda")
        color = xy.new_tensor([[0.25]], requires_grad=True)
        depth = xy.new_tensor([[0.75]], requires_grad=True)
        image, alpha, _, color_alpha = render_channels(
            xy,
            xy.new_tensor([2.0]),
            4 * hits,
            xy.new_tensor([[1.0, 0.0, 1.0]]),
            hits,
            xy.new_tensor([[0.5, 0.6, 0.7, 2.0]]),
            color,
            8,
            8,
            mapping=True,
            geometry=depth,
        )
        torch.testing.assert_close(image[..., 3], alpha * 2)
        torch.testing.assert_close(image[..., 0], color_alpha * 0.5)
        dc, dz = torch.autograd.grad(image[..., :3].sum(), (color, depth), retain_graph=True)
        self.assertGreater(dc.item(), 0)
        self.assertEqual(dz.item(), 0)
        dc, dz = torch.autograd.grad(image[..., 3].sum(), (color, depth))
        self.assertEqual(dc.item(), 0)
        self.assertGreater(dz.item(), 0)

    def test_geometry_prior_has_no_appearance_gradient(self):
        model = SimpleNamespace(
            opacities=torch.tensor([[1.0]], requires_grad=True),
            geometry_logits=torch.tensor([[-1.0]], requires_grad=True),
        )
        opacity.consistency(model).backward()
        self.assertIsNone(model.opacities.grad)
        self.assertLess(model.geometry_logits.grad.item(), 0)

    @patch.dict(os.environ, SPLAT_EXPERIMENTS="transmit,dual")
    def test_dual_channel_survives_insertion_and_joint_adjustment(self):
        from scene import make_view

        mapper = OnlineMapper(
            keyframe_mode=True,
            joint_window=True,
            adaptive_seeds=True,
            densify=True,
            scheduled_pruning=True,
            raster_overlap=True,
            exposure=True,
            local_ba=True,
            rgbd_preset=True,
            max_points=600,
            near_plane=0.2,
        )
        pose = torch.eye(4, device="cuda")
        calibration = (125.0, 125.0, 64.0, 48.0)
        sample = dict(
            frame_index=0,
            image=torch.full((96, 128, 3), 100, device="cuda", dtype=torch.uint8),
            depth_image=pose.new_full((96, 128, 1), 2.0),
        )
        mapper.update(make_view(pose, calibration, sample), sample, 3)
        mapper.frames_since_keyframe = 4
        moved = pose.clone()
        moved[0, 3] = 0.8
        sample.update(frame_index=5, rendered_median_m=2.0)
        result = mapper.update(make_view(moved, calibration, sample), sample, 2)
        self.assertTrue(result["keyframe"])
        model = mapper.model
        self.assertEqual(model.geometry_logits.shape, model.opacities.shape)
        self.assertIn("geometry_logits", model.state_dict())
        self.assertTrue(torch.isfinite(model.geometry_logits).all())
        self.assertFalse(torch.equal(model.geometry_logits, model.opacities))
        self.assertIn(model.geometry_logits, mapper.optimizer.state)
