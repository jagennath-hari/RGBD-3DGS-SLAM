"""Synthetic CPU checks for optional keyframe appearance experiments."""

import math
import unittest
from importlib.util import find_spec
from types import SimpleNamespace

if find_spec("torch") is not None:
    import torch

    from SplatSLAM.gaussian_splatting_slam.appearance import inverse_seed_colors, refine_colors
    from SplatSLAM.gaussian_splatting_slam.tracking_loss import apply_exposure
else:
    torch = None


def _render(model, view, pose, near_plane, *, packed):
    """One pixel per Gaussian with known opacity and a surface at two metres."""
    model.xys = None  # Mirror the production renderer's scratch write.
    color = 0.5 + model.features_dc * 0.28209479177387814
    depth = model.means[:, 2:3]
    image = torch.cat((color, depth), dim=-1)[None] * view.alpha[..., None]
    return image, view.alpha


@unittest.skipUnless(torch is not None, "PyTorch required for appearance refinement")
class AppearanceChecks(unittest.TestCase):
    def test_seed_round_trip(self):
        codes = torch.arange(256, dtype=torch.uint8)
        for exposure in (None, [0.0, 0.0]):
            torch.testing.assert_close(inverse_seed_colors(codes.float() / 255, exposure), codes)
        exposure = [math.log(0.7), 0.11]
        camera = apply_exposure(codes.float() / 255, exposure)
        torch.testing.assert_close(inverse_seed_colors(camera, exposure), codes)

    def test_unreliable_seed_channels(self):
        rgb = torch.tensor([0.0, 0.25, 1.0])
        for exposure in ([math.inf, 0.0], [0.0, math.nan]):
            torch.testing.assert_close(
                inverse_seed_colors(rgb, exposure), (255 * rgb).round().byte()
            )
        # Ignore clipped input channels and clamp out-of-gamut inverse colors.
        clipped = inverse_seed_colors(rgb, [math.log(0.25), -0.1])
        torch.testing.assert_close(clipped, torch.tensor([0, 255, 255], dtype=torch.uint8))

    def setUp(self):
        self.model = SimpleNamespace(
            means=torch.nn.Parameter(torch.full((2, 3), 2.0)),
            quats=torch.nn.Parameter(torch.zeros(2, 4)),
            scales=torch.nn.Parameter(torch.zeros(2, 3)),
            opacities=torch.nn.Parameter(torch.ones(2, 1)),
            features_dc=torch.nn.Parameter(torch.zeros(2, 3)),
            xys="keep",
        )
        self.window = [
            (
                SimpleNamespace(alpha=torch.ones(1, 2)),
                dict(
                    image=torch.full((1, 2, 3), 150, dtype=torch.uint8),
                    depth_image=torch.full((1, 2, 1), 2.0),
                    exposure=torch.tensor([0.0, 0.2], requires_grad=True),
                ),
            )
            for _ in range(3)
        ]

    def test_bounded_color_only_step_respects_exposure(self):
        colors = self.model.features_dc
        colors.grad = torch.ones_like(colors)
        # Only the first channel has consistent support in both fitting views.
        self.window[0][1]["image"][0, 0, 1:] = torch.tensor([225, 255])
        self.window[-1][0].alpha[0, 1] = 0.2
        self.assertTrue(refine_colors(self.model, self.window, 0.2, _render))
        self.assertIs(colors, self.model.features_dc)
        self.assertEqual(torch.count_nonzero(colors).item(), 1)
        # Raw RGB would favor an increase, the fixed exposure calls for a decrease.
        self.assertLess(colors[0, 0].item(), 0)
        self.assertGreaterEqual(colors[0, 0].item(), -0.01)
        torch.testing.assert_close(colors.grad, torch.ones_like(colors))
        self.assertEqual(self.model.xys, "keep")
        self.assertIsNone(self.model.means.grad)
        for _, sample in self.window:
            self.assertIsNone(sample["exposure"].grad)

    def test_held_out_view_veto(self):
        self.window[1][1]["image"].fill_(220)
        self.assertFalse(refine_colors(self.model, self.window, 0.2, _render))
        self.assertFalse(self.model.features_dc.any())

    def test_both_fitting_views_must_see_the_surface(self):
        for depth in (0.0, 3.0, math.nan):
            self.window[0][1]["depth_image"].fill_(depth)
            self.assertFalse(refine_colors(self.model, self.window, 0.2, _render))
            self.assertFalse(self.model.features_dc.any())
