"""Dataset-free GPU tests for MonoGS-style affine exposure tracking."""

import math
import unittest
from types import SimpleNamespace

import torch
from gaussian_splatting_slam.online import OnlineMapper, keyframe_seeds
from gaussian_splatting_slam.raster_tracking import FrozenMap
from gaussian_splatting_slam.tracking_loss import TrackingLoss, apply_exposure

from scene import MapTracker


class ExposureChecks(unittest.TestCase):
    def test_new_keyframe_colors_invert_camera_exposure(self):
        pose = torch.eye(4, device="cuda")
        camera = SimpleNamespace(
            camera_to_worlds=pose[None], fx=pose[0, 0], fy=pose[1, 1], cx=pose[0, 1], cy=pose[1, 0]
        )
        # Every pixel has the same color so random seed selection is immaterial.
        batch = dict(
            image=torch.full((16, 16, 3), 60, device="cuda", dtype=torch.uint8),
            depth_image=pose.new_ones(16, 16, 1),
            exposure=pose.new_tensor([math.log(0.5), 10 / 255]),
        )
        _, colors, _ = keyframe_seeds(camera, batch, initial=False, inverse_exposure=True)
        self.assertEqual(colors.shape, (2, 3))
        torch.testing.assert_close(colors, torch.full_like(colors, 100))
        _, legacy, _ = keyframe_seeds(camera, batch, initial=False)
        torch.testing.assert_close(legacy, torch.full_like(colors, 40))

    def test_affine_gradient_and_unclipped_values(self):
        rgb = torch.tensor([0.1, 0.2, 0.9], device="cuda", requires_grad=True)
        coefficients = rgb.new_tensor([math.log(2.0), -0.3], requires_grad=True)
        image = apply_exposure(rgb, coefficients)
        torch.testing.assert_close(image, rgb.new_tensor([-0.1, 0.1, 1.5]))
        torch.testing.assert_close(apply_exposure(rgb, coefficients.tolist()), image)
        torch.testing.assert_close(apply_exposure(rgb, None), rgb)
        pixels, affine = torch.autograd.grad(image.sum(), (rgb, coefficients))
        torch.testing.assert_close(pixels, torch.full_like(rgb, 2))
        torch.testing.assert_close(affine, rgb.new_tensor([2.4, 3.0]))

    def test_affine_rgbd_tracking(self):
        h, w = 192, 256
        k = (220.0, 225.0, 128.0, 96.0)
        pose = torch.eye(4, device="cuda")
        generator = torch.Generator(device="cuda").manual_seed(42)
        batch = dict(
            image=torch.randint(
                256, (h, w, 3), generator=generator, dtype=torch.uint8, device="cuda"
            ),
            depth_image=pose.new_full((h, w, 1), 2.0),
        )
        # Avoid ambiguous order among every pixel of a constant-Z texture
        # when building a fresh frozen map at the recovered pose.
        batch["depth_image"] += torch.linspace(-0.2, 0.2, w, device="cuda")[None, :, None]
        batch["depth_image"] += torch.linspace(-0.05, 0.05, h, device="cuda")[:, None, None]
        tracker = MapTracker(60, keyframe_mode=True, stable_projection=True, exposure=True)
        camera, initial = tracker.update(None, 0, k, batch)
        self.assertEqual(initial["exposure"], [0.0, 0.0])
        mapper = OnlineMapper()
        mapper.extend(camera, batch)
        model = mapper.model
        with torch.no_grad():
            model.opacities.fill_(5)
        scene = FrozenMap(model, pose, k, h, w, downsample=1, stable_projection=True)
        rgb, depth, alpha = scene.render(pose.new_zeros(6), normalize=False)
        observed = dict(
            image=((0.75 * rgb + 0.03).clamp(0, 1) * 255).round().byte(),
            depth_image=depth[..., None],
        )
        _, stats = tracker.update(model, 1, k, observed)
        self.assertLess(stats["tracking_loss"], stats["tracking_initial"] * 0.5)
        self.assertLess(stats["exposure"][0], 0.0)
        self.assertTrue(all(math.isfinite(x) for x in stats["exposure"]))
        # The stored correction and pose must reproduce the same low loss together.
        solved = FrozenMap(model, tracker.pose, k, h, w, downsample=1, stable_projection=True)
        rendered = solved.render(pose.new_zeros(6), normalize=False)
        objective = TrackingLoss(observed)
        corrected, support = objective(*rendered, stats["exposure"])
        uncorrected, original_support = objective(*rendered)
        self.assertLess(corrected.item(), uncorrected.item() * 0.5)
        torch.testing.assert_close(support, original_support)
        self.assertFalse(any(p.grad is not None for p in model.parameters()))

        # A brighter observation has negative gain and bias gradients, so
        # the first Adam step should increase both by the configured 0.01.
        native = MapTracker(
            1, keyframe_mode=True, stable_projection=True, exposure=True, rgbd_preset=True
        )
        native.update(None, 0, k, batch)
        observed["image"] = ((rgb + 0.15).clamp(0, 1) * 255).round().byte()
        _, stats = native.update(model, 1, k, observed)
        self.assertEqual(stats["tracking_iterations"], 1)
        for value in stats["exposure"]:
            self.assertAlmostEqual(value, 0.01, places=5)
        self.assertGreater(stats["rendered_median_m"], 1.8)
        self.assertLess(stats["rendered_median_m"], 2.1)
