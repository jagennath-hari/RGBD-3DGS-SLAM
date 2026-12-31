"""Run in the FoundationGeo camera image without a GPU, downloads or weights."""

import unittest
from unittest.mock import patch

import torch

from foundationgeo.model.v1 import apply_delta_to_ray, safe_norm
from geometry_camera import GeometryCamera
from foundation_graph import solve
from foundation_inference import _correct_rays, finalize, finish, supplied_focal


class InferenceChecks(unittest.TestCase):
    def test_ray_offsets_match_forward_and_vertical_directions(self):
        points = torch.tensor(
            [[[[0.0, 0.0, 1.0], [0.0, 2.0, 0.0], [0.0, -3.0, 0.0], [1.0, 2.0, 4.0]]]]
        )
        angles = torch.tensor([[[[0.0, 0.0], [1.0, -1.0], [-3.0, 4.0], [0.1, 0.2]]]])
        distance = safe_norm(points)
        ref = distance * apply_delta_to_ray(points / distance, *angles.split(1, -1))
        torch.testing.assert_close(_correct_rays(points, angles), ref, atol=0, rtol=0)

    def test_scale_after_z_shift_and_invalid_depth(self):
        frame = dict(
            points=torch.zeros(1, 1, 5, 3),
            mask=torch.tensor([[[True, True, True, True, False]]]),
            scale=torch.tensor([[[2.0, 3.0, float("nan"), float("inf"), 2.0]]]),
            features=torch.ones(1),
        )
        frame["points"][..., 2] = torch.tensor([2.0, 0.25, 1.0, 1.0, 1.0])
        result = finalize(frame, torch.tensor([1.25]), torch.tensor([-0.5]))
        torch.testing.assert_close(result["depth"], torch.tensor([[[[3.0, 0.0, 0.0, 0.0, 0.0]]]]))
        self.assertIs(frame["features"], result["features"])

    def test_only_corrected_points_are_fitted_once(self):
        frame = dict(
            points=torch.zeros(1, 4, 5, 3),
            mask=torch.ones(1, 4, 5, dtype=torch.bool),
            scale=torch.ones(1, 4, 5),
        )
        camera = torch.tensor([[[500.0, 0.0, 315.0], [0.0, 501.0, 242.0], [0.0, 0.0, 1.0]]])
        torch.testing.assert_close(supplied_focal(camera), torch.tensor([1.25]))
        self.assertIsNone(supplied_focal(None))
        for calibration in (camera, None):
            with patch("foundationgeo.model.v1.recover_focal_shift") as solve:
                solve.return_value = torch.tensor([1.25]), torch.zeros(1)
                result = finish(frame, calibration)
                solve.assert_called_once()
                self.assertIs(solve.call_args.args[0], frame["points"])
                torch.testing.assert_close(
                    solve.call_args.kwargs["focal"], supplied_focal(calibration)
                )
                expected = torch.tensor(
                    [[[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]]
                )
                torch.testing.assert_close(result["intrinsics"], expected)
                self.assertEqual(set(result), {"intrinsics", "depth"})


class DecoderSelectionChecks(unittest.TestCase):
    def test_automatic_fallback_and_strict_benchmark(self):
        camera = GeometryCamera.__new__(GeometryCamera)
        with (
            patch("trt_decoder.install_decoder", side_effect=RuntimeError("failed to build")),
            patch("fused_decoder.install_decoder") as fused,
        ):
            camera._install_decoder("auto")
            self.assertEqual(camera.decoder, "cuda")
            with self.assertRaisesRegex(RuntimeError, "failed to build"):
                camera._install_decoder("trt")
            fused.assert_called_once_with(camera)

    def test_memory_error_is_visible(self):
        camera = GeometryCamera.__new__(GeometryCamera)
        with (
            patch("trt_decoder.install_decoder", side_effect=torch.cuda.OutOfMemoryError()),
            self.assertRaises(torch.cuda.OutOfMemoryError),
        ):
            camera._install_decoder("auto")


class CameraFitChecks(unittest.TestCase):
    def test_known_and_unknown_intrinsics_recover_offset(self):
        # Non-planar points give a unique solution for both shift and focal.
        y, x = torch.meshgrid(
            torch.linspace(-0.6, 0.6, 64), torch.linspace(-0.8, 0.8, 64), indexing="ij"
        )
        uv = torch.stack((x, y), dim=-1)[None]
        depth = 2 + x + 0.5 * y
        points = torch.cat((uv * depth[..., None] / 1.25, (depth - 0.1)[None, ..., None]), dim=-1)
        points = points.repeat(2, 1, 1, 1)
        mask = torch.ones_like(points[..., 0], dtype=torch.bool)
        mask[:, :6] = False
        points[:, :6] = float("nan")
        f, shift, ok = solve(points, mask, uv, torch.tensor([1.25, 0.0]))
        self.assertTrue(ok.all())
        torch.testing.assert_close(f, torch.full_like(f, 1.25))
        torch.testing.assert_close(shift, torch.full_like(shift, 0.1))

    def test_empty_mask_preserves_supplied_focal(self):
        pts = torch.zeros(2, 2, 3, 3)
        mask = torch.zeros(2, 2, 3, dtype=torch.bool)
        f, shift, ok = solve(pts, mask, pts[..., :2], torch.tensor([0.0, 1.25]))
        self.assertTrue(ok.all())
        torch.testing.assert_close(f, torch.tensor([1.0, 1.25]))
        torch.testing.assert_close(shift, torch.zeros_like(f))

    def test_invalid_fit_requests_reference_solver(self):
        pts = torch.zeros(1, 2, 3, 3)
        mask = torch.ones(1, 2, 3, dtype=torch.bool)
        _, _, ok = solve(pts, mask, pts[..., :2], torch.tensor([0.0]))
        self.assertFalse(ok.any())


if __name__ == "__main__":
    unittest.main()
