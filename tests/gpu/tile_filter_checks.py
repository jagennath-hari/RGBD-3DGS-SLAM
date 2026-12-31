"""Conservative tile filtering and keyframe evidence on the tracking GPU."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from gaussian_splatting_slam import tracking_raster as raster


class TileFilterChecks(unittest.TestCase):
    def test_ties_ellipses_partial_tiles_and_gradients(self):
        # Deliberately broad bins for all splats. The first two share a depth
        # and overlap. The third barely reaches the last pixel of the last tile.
        xy = torch.tensor([[16.0, 15.5], [17, 14], [34, 18], [1, 0]], device="cuda")
        conics = xy.new_tensor([[0.28, -0.24, 0.25], [0.31, 0.25, 0.29], [4, 0, 4], [1, 0, 1]])
        depth = xy.new_tensor([1, 1, 2, 3])
        features = torch.eye(4, device="cuda")
        opacity = xy.new_tensor([0.4, 0.7, 1 / 255, 0.001])[:, None]
        hits = torch.full((4,), 6, dtype=torch.int32, device="cuda")
        radii = torch.full_like(hits, 64)
        inputs = xy, conics, features, opacity
        for x in inputs:
            x.requires_grad_()

        def evaluate(experiments):
            with patch.dict(os.environ, SPLAT_EXPERIMENTS=experiments):
                ids, _ = raster._bins(xy, depth, radii, hits, 19, 35, conics, opacity)
                rgbz, alpha = raster.rasterize_map(
                    xy, depth, radii, conics, hits, features, opacity, 19, 35
                )
                grads = torch.autograd.grad(rgbz.square().sum() + alpha.sum(), inputs)
            return ids, rgbz, alpha, grads

        base, rgbz, alpha, grads = evaluate("")
        compact, filtered, coverage, other = evaluate("tiles,other")
        self.assertLess(len(compact), len(base))
        self.assertNotIn(3, compact.tolist())
        self.assertGreater(coverage[-1, -1].item(), 0)
        torch.testing.assert_close(filtered, rgbz, rtol=0, atol=0)
        torch.testing.assert_close(coverage, alpha, rtol=0, atol=0)
        for actual, expected in zip(other, grads):
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=1e-5)

    def test_all_transparent(self):
        xy = torch.zeros((1, 2), device="cuda")
        hits = torch.ones(1, dtype=torch.int32, device="cuda")
        with patch.dict(os.environ, SPLAT_EXPERIMENTS="tiles"):
            ids, bins = raster._bins(
                xy, xy.new_ones(1), hits, hits, 4, 4, xy.new_tensor([[1, 0, 1]]), xy.new_zeros(1)
            )
        self.assertIsNone(ids)
        self.assertIsNone(bins)

    def test_evidence_uses_occluded_mass(self):
        xy = torch.zeros((2, 2), device="cuda")
        ids = torch.arange(2, dtype=torch.int32, device="cuda")
        bins = ids.new_tensor([[0, 2]])
        conics = xy.new_tensor([[1, 0, 1], [1, 0, 1]])
        tiles = (1, 1, ids, bins, xy, xy.new_tensor([1, 2]), conics)
        model = SimpleNamespace(opacities=xy.new_zeros(2, 1))
        with patch.object(raster, "_project_tiles", return_value=tiles):
            alpha, depth, mass = raster.raster_evidence(model, None, 0.2)
        torch.testing.assert_close(mass, xy.new_tensor([0.5, 0.25]))
        torch.testing.assert_close(alpha, xy.new_tensor([[0.75]]))
        torch.testing.assert_close(depth, xy.new_tensor([[4 / 3]]))
