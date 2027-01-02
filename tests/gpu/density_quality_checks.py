"""RGB-D checks for per-pixel detail, insertion and structured splitting."""

import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from gaussian_splatting_slam import map_policy
from gaussian_splatting_slam.refinement import DensityControl, axis_detail
from gaussian_splatting_slam.tracking_raster import render_channels


class DensityQualityChecks(unittest.TestCase):
    def test_brush_splits_small_high_gradient_rows_within_capacity(self):
        # The highest-gradient parent has a 90-degree rotation about Z.
        scales = torch.tensor([0.01, 0.02, 0.04])
        model = SimpleNamespace(
            means=torch.eye(3),
            quats=torch.tensor([[1.0, 0, 0, 1]]).repeat(3, 1),
            scales=scales.log().repeat(3, 1),
            opacities=torch.logit(torch.full((3, 1), 0.75)),
            geometry_logits=torch.logit(torch.full((3, 1), 0.4)),
            features_dc=torch.eye(3),
            features_rest=torch.ones(3, 3, 3),
        )

        def plan(capacity, brush, transmit=False):
            control = DensityControl(
                model.means, True, False, native=True, brush=brush, transmit=transmit
            )
            control.stats[:, :2] = torch.tensor([[1, 1], [3, 1], [4, 2]])
            return control.plan(model, 1, False, capacity, None, None, return_parents=True)

        self.assertEqual(plan(4, False)[2:4], (1, 0))
        self.assertEqual(plan(3, True)[2:4], (0, 0))
        for transmit in (False, True):
            keep, extra, clones, splits, pruned, source = plan(4, True, transmit)
            self.assertEqual((clones, splits, pruned), (0, 1, 0))
            self.assertEqual(keep.tolist(), [True, False, True])
            self.assertEqual(source.tolist(), [1, 1])
            self.assertEqual(int(keep.sum()) + len(source), 4)
            for name in ("quats", "features_dc", "features_rest"):
                torch.testing.assert_close(extra[name], getattr(model, name)[source])
            p = 1 / math.sqrt(2)
            widths = 1 - (1 - p) * torch.tensor([1 / 16, 1 / 4, 1])
            x, y, z = scales * (1 - widths.square()).sqrt()
            delta = torch.stack((-y, x, z))
            torch.testing.assert_close(extra["means"][0], model.means[1] - delta)
            torch.testing.assert_close(extra["means"][1], model.means[1] + delta)
            torch.testing.assert_close(extra["scales"].exp(), (scales * widths).expand(2, -1))
            for name, alpha in (("opacities", 0.75), ("geometry_logits", 0.4)):
                expected = torch.full((2, 1), 1 - (1 - alpha) ** p)
                torch.testing.assert_close(extra[name].sigmoid(), expected)

    def test_opposing_gradients_are_retained_only_for_density(self):
        def render(modes, surface):
            xy = torch.tensor([[1.0, 0.0]], device="cuda", requires_grad=True)
            conic = xy.new_tensor([[1, 0, 1]], requires_grad=True)
            feature = xy.new_tensor([[1, 0, 0, 2]], requires_grad=True)
            opacity = xy.new_tensor([[0.8]], requires_grad=True)
            hits = torch.ones(1, device="cuda", dtype=torch.int32)
            with patch.dict(os.environ, SPLAT_EXPERIMENTS=modes):
                image, *_ = render_channels(
                    xy,
                    feature[:, 3],
                    4 * hits,
                    conic,
                    hits,
                    feature,
                    opacity,
                    1,
                    3,
                    mapping=True,
                    slopes=torch.zeros_like(xy) if surface else None,
                )
            (image[..., 0] + image[..., 3]).sum().backward()
            return xy, [p.grad for p in (xy, conic, feature, opacity)]

        for surface in (False, True):
            control, baseline = render("", surface)
            self.assertFalse(hasattr(control, "_absgrad"))
            for mode in ("absgrad", "absgrad,subtiles"):
                xy, grads = render(mode, surface)
                torch.testing.assert_close(grads, baseline)
                torch.testing.assert_close(xy.grad, torch.zeros_like(xy))
                # Two symmetric pixels, normalized by alpha. Their combined
                # RGB + depth slope is 3 each, with a half-width factor 1.5.
                torch.testing.assert_close(xy._absgrad, xy.new_tensor([9]))
                model = SimpleNamespace(xys=xy, radii=xy.new_tensor([4]))
                control = DensityControl(xy, True, False)
                control.observe(model, 1, 1, 3, None)
                self.assertAlmostEqual(control.stats[0, 0].item(), 2.25, places=5)

    def test_residuals_respect_exposure_occlusion_and_replacement_budget(self):
        depth = torch.ones(128, 128)
        image = torch.full((128, 128, 3), 64, dtype=torch.uint8)
        image[:32] = 200
        rendered = depth.clone()
        rendered[:16] = 0.5  # Occluding foreground.
        batch = dict(image=image, depth_image=depth[..., None], exposure=[0.0, 64 / 255])
        evidence = map_policy.residual_evidence(
            (
                torch.ones_like(depth),
                rendered,
                torch.tensor([0.5, 0.5, 12.0, 0.5]),
                torch.zeros_like(image, dtype=torch.float32),
                torch.tensor([[5, 5], [10, 20], [15, 20], [10, 20]]),
                torch.tensor([0.5, 1, 1, 3]),
            ),
            batch,
        )
        self.assertFalse(evidence[3][:16].any())
        self.assertFalse(evidence[3][32:].any())
        scores = map_policy.residual_retention(evidence, torch.ones(4))
        self.assertEqual(scores[0].item(), 1)
        self.assertEqual(scores[3].item(), 1)
        self.assertLess(scores[1], scores[2])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            v, u = map_policy.sample_pixels(depth.bool(), depth, evidence)
        self.assertEqual(len(v), 128)
        self.assertEqual(torch.unique(v * 128 + u).numel(), len(v))
        self.assertFalse((v < 16).any())
        self.assertGreater((v < 32).sum().item(), 32)
        self.assertTrue((v >= 32).any())

    def test_structure_splits_across_a_texture_edge_and_rejects_depth_edges(self):
        view = SimpleNamespace(
            camera_to_worlds=torch.eye(4)[None],
            fx=torch.tensor(100),
            fy=torch.tensor(100),
            cx=torch.tensor(3),
            cy=torch.tensor(3),
        )
        image = torch.zeros(7, 7, 3, dtype=torch.uint8)
        image[:, 4:] = 255
        depth = torch.ones(7, 7, 1)
        batch = dict(image=image, depth_image=depth)
        model = SimpleNamespace(
            means=torch.tensor([[0.0, 0.0, -1.0]]),
            quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            scales=torch.tensor([[0.012, 0.025, 0.005]]).log(),
            xys=torch.tensor([[3.0, 3.0]], requires_grad=True),
            radii=torch.tensor([6.0]),
            opacities=torch.zeros(1, 1),
            features_dc=torch.zeros(1, 3),
            features_rest=torch.zeros(1, 0, 3),
        )
        model.xys.grad = torch.ones_like(model.xys)
        control = DensityControl(
            model.means, True, False, native=True, structure=True, transmit=True
        )
        control.observe(model, 1, 7, 7, None, view=view, sample=batch)
        keep, extra, clones, splits, _ = control.plan(model, 1, False, 2, None, None)
        self.assertEqual((clones, splits), (0, 1))
        self.assertFalse(keep.any())
        self.assertTrue((extra["scales"][:, 0] < model.scales[0, 0]).all())
        torch.testing.assert_close(extra["scales"][:, 1:], model.scales[:, 1:].expand(2, -1))
        torch.testing.assert_close(extra["means"].mean(0), model.means[0])
        control.resize(keep, 2, 1)
        self.assertEqual(control.detail.shape, (2, 3))
        self.assertFalse(control.detail.any())
        depth[:, 4:] = 2
        self.assertFalse(axis_detail(model, view, batch).any())
