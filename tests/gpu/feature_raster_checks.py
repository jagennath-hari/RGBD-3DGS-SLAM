"""Reference checks for depth-gated feature accumulation over Gaussian footprints."""

import unittest

import torch


class FeatureRasterChecks(unittest.TestCase):
    def accumulate(
        self,
        depth,
        grid,
        z,
        opacity,
        *,
        order=None,
        xy=None,
        conics=None,
        labels=None,
        confidence=False,
    ):
        import _splatslam_rgbd as cuda

        # Supply the same front-to-back list in every tile, independent of gsplat.
        h, w = depth.shape
        tiles = ((h + 15) // 16) * ((w + 15) // 16)
        n = len(z)
        if order is None:
            order = list(range(n))
        ids = torch.tensor(order, dtype=torch.int32).repeat(tiles)
        offsets = torch.arange(tiles + 1, dtype=torch.int32) * len(order)
        bins = torch.stack((offsets[:-1], offsets[1:]), dim=1)
        if xy is None:
            xy = torch.zeros(n, 2)
        if conics is None:
            conics = torch.tensor([[1.0, 0.0, 1.0]]).repeat(n, 1)
        z = torch.tensor(z, dtype=torch.float32)
        opacity = torch.tensor(opacity, dtype=torch.float32).view(n, 1)
        inputs = ids, bins, xy, z, conics, opacity, depth, grid
        args = (h, w, *(v.contiguous().cuda() for v in inputs))
        if labels is not None or confidence:
            groups = labels if labels is not None else torch.empty(0, dtype=torch.int32)
            return tuple(v.cpu() for v in cuda.feature_evidence(*args, groups.cuda(), confidence))
        sums, weights = cuda.features(*args)
        self.assertEqual(sums.shape, (n, 64))
        self.assertEqual(weights.shape, (n,))
        self.assertTrue(sums.is_cuda and weights.is_cuda)
        return sums.cpu(), weights.cpu()

    def test_cross_tile_vote_overrules_center(self):
        from semantics.patch_groups import footprint_winners

        args = torch.ones(1, 32), torch.ones(1, 4, 64) / 8, [1.0], [0.8]
        shape = dict(xy=torch.tensor([[15.0, 0.0]]), conics=torch.tensor([[0.001, 0.0, 0.001]]))
        labels = torch.tensor([[3, 1, 3, 3]], dtype=torch.int32)
        baseline, weight = self.accumulate(*args, **shape)
        for confidence in (False, True):
            sums, mass, groups, votes = self.accumulate(
                *args, **shape, labels=labels, confidence=confidence
            )
            torch.testing.assert_close(sums, baseline)
            torch.testing.assert_close(mass, weight)
            torch.testing.assert_close(votes.sum(1), mass)
            self.assertEqual((groups == 3).sum().item(), 1)
            _, winners = footprint_winners(mass > 0, mass, groups, votes)
            self.assertEqual(winners.tolist(), [3])

    def test_inconsistent_foreground_still_occludes(self):
        args = torch.tensor([[2.0]]), torch.ones(1, 1, 64) / 8, [1.0, 2.0], [0.5, 0.5]
        # The background receives half the remaining transmittance. Only a
        # third of the ray's total mass agrees with the observed surface.
        for confidence, weight in ((False, 0.25), (True, 0.25 / 3)):
            sums, mass = self.accumulate(*args, confidence=confidence)
            torch.testing.assert_close(mass, torch.tensor([0.0, weight]))
            torch.testing.assert_close(sums.norm(dim=1), mass)
            labels = torch.tensor([[0]], dtype=torch.int32)
            _, _, groups, votes = self.accumulate(*args, labels=labels, confidence=confidence)
            self.assertEqual(groups[:, 0].tolist(), [-1, 0])
            torch.testing.assert_close(votes.sum(1), mass)

    def test_front_to_back_weights_in_original_id_order(self):
        grid = torch.linspace(-1, 1, 64).view(1, 1, 64)
        sums, weights = self.accumulate(torch.ones(1, 1), grid, [1, 1], [0.8, 0.75], order=[1, 0])
        expected = torch.tensor([0.25 * 0.8, 0.75])
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(sums, expected[:, None] * grid[0, 0])

    def test_depth_rejection_preserves_occlusion(self):
        # The foreground is inconsistent with the observation but still absorbs
        # 75% of the light. The last splat is too far behind the observed depth.
        sums, weights = self.accumulate(
            torch.full((1, 1), 2.0), torch.ones(1, 1, 64), [1, 2, 3], [0.75, 0.8, 1]
        )
        expected = torch.tensor([0, 0.2, 0])
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(sums, expected[:, None].expand_as(sums))

    def test_invalid_pixels_and_patches(self):
        depth = torch.tensor([[0, -1, float("nan"), float("inf"), 1, 1]])
        grid = torch.ones(1, 6, 64)
        grid[0, 4] = 0
        grid[0, 5, -1] = float("nan")
        sums, weights = self.accumulate(
            depth, grid, [1], [0.9], conics=torch.tensor([[0.01, 0.0, 0.01]])
        )
        self.assertFalse(sums.any() or weights.any())

    def test_partial_tiles_and_feature_grid_boundaries(self):
        # A broad, anisotropic footprint intersects all six tiles. Each patch
        # has its own channel so that a shifted patch boundary changes the sum.
        h, w = 19, 35
        grid = torch.eye(64)[: 5 * 8].reshape(5, 8, 64)
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        depth = 2.0 + 0.005 * (x - 17)
        xy = torch.tensor([[23.25, 12.5]])
        conics = torch.tensor([[0.012, -0.003, 0.02]])
        dx, dy = x - xy[0, 0], y - xy[0, 1]
        a, b, c = conics[0]
        alpha = 0.6 * torch.exp(-0.5 * (a * dx.square() + 2 * b * dx * dy + c * dy.square()))
        alpha[alpha < 1 / 255] = 0
        r = (depth - 2) / (0.03 + 0.06 * depth)
        mass = alpha * (1 - r.square()).clamp_min(0).square()
        pixels = grid[(2 * y + 1) * 5 // (2 * h), (2 * x + 1) * 8 // (2 * w)]
        for confidence in (False, True):
            sums, weights = self.accumulate(
                depth, grid, [2], [0.6], xy=xy, conics=conics, confidence=confidence
            )
            expected_mass = mass * (1 - 0.25 * r.square()) if confidence else mass
            expected = (pixels * expected_mass[..., None]).sum((0, 1))
            torch.testing.assert_close(weights[0], expected_mass.sum(), rtol=2e-5, atol=1e-6)
            torch.testing.assert_close(sums[0], expected, rtol=2e-5, atol=1e-6)

    def test_cutoff_cap_and_early_termination(self):
        # The first 256 coincident splats span a full batch. The next is below
        # cutoff, the opaque one is capped, and the final pair must be excluded.
        opacity = [0.005] * 256 + [0.001, 1.0, 0.95, 0.1]
        sums, weights = self.accumulate(
            torch.ones(1, 1), torch.ones(1, 1, 64), [1] * len(opacity), opacity
        )
        expected = torch.tensor(
            [0.005 * 0.995**i for i in range(256)] + [0, 0.999 * 0.995**256, 0, 0]
        )
        torch.testing.assert_close(weights, expected, rtol=2e-5, atol=1e-7)
        torch.testing.assert_close(sums, expected[:, None].expand_as(sums), rtol=2e-5, atol=1e-7)

    def test_empty_tile_lists(self):
        for n in (0, 2):
            with self.subTest(n=n):
                sums, weights = self.accumulate(
                    torch.ones(17, 17), torch.ones(1, 1, 64), [1] * n, [0.75] * n, order=[]
                )
                self.assertFalse(sums.any() or weights.any())

    def test_sampled_views_match_cuda_weights_and_feature_gradients(self):
        from semantics.feature_views import sample_view

        # Two rays share a tile. An inconsistent first surface still occludes
        # the others, and the second ray starts with full transmittance.
        depth = torch.ones(1, 2)
        grid = torch.eye(64)[:2].reshape(1, 2, 64)
        opacity = [0.4, 0.7, 0.8]
        z = [0.7, 1.0, 1.01]
        xy = torch.tensor([[0.0, 0.0], [0.3, 0.0], [1.0, 0.0]])
        sums, _ = self.accumulate(depth, grid, z, opacity, xy=xy)
        projection = (
            1,
            2,
            torch.arange(3, device="cuda"),
            torch.tensor([[0, 3]], device="cuda"),
            xy.cuda(),
            torch.tensor(z, device="cuda"),
            torch.tensor([[1.0, 0.0, 1.0]] * 3, device="cuda"),
        )
        view = sample_view(
            projection,
            torch.tensor(opacity, device="cuda", requires_grad=True),
            depth.cuda(),
            grid.cuda(),
            torch.ones(3, device="cuda", dtype=torch.bool),
        )
        features = torch.eye(64, device="cuda")[:3].requires_grad_()
        image = view.render(features)
        torch.testing.assert_close(image[:, :3].cpu(), sums[:, :2].T)
        image.backward(grid.flatten(0, 1).cuda())
        torch.testing.assert_close(features.grad.cpu(), sums)
        self.assertFalse(view.weight.requires_grad)

    def test_third_view_veto_and_single_view_protection(self):
        from semantics.feature_views import FeatureView, refine

        ids = torch.arange(40, device="cuda")
        weight = torch.ones(40, device="cuda")
        initial = torch.tensor([[1.0, 0.0]], device="cuda").repeat(40, 1)
        target = torch.tensor([[0.8, 0.6]], device="cuda").repeat(40, 1)
        first = FeatureView(ids, ids, weight, target)
        last = FeatureView(ids[:-1], ids[:-1], weight[:-1], target[:-1])
        veto = FeatureView(ids, ids, weight, initial.clone())
        features = initial.clone()
        self.assertFalse(refine(features, [first, veto, last])["accepted"])
        torch.testing.assert_close(features, initial)
        check = FeatureView(ids, ids, weight, target.clone())
        self.assertTrue(refine(features, [first, check, last])["accepted"])
        torch.testing.assert_close(features[-1], initial[-1])
        torch.testing.assert_close(features.norm(dim=1), weight)
        self.assertLess(check.loss(features), check.loss(initial))
        self.assertIsNone(refine(features, [first, None, last]))

    def test_adaptive_rays_index_only_selected_patches(self):
        from semantics.feature_views import sample_view

        grid = torch.zeros(4, 4, 64, device="cuda")
        grid[..., 0] = 1
        proj = (
            4,
            4,
            torch.tensor([0], device="cuda"),
            torch.tensor([[0, 1]], device="cuda"),
            torch.tensor([[1.0, 1.0]], device="cuda"),
            torch.ones(1, device="cuda"),
            torch.tensor([[0.01, 0.0, 0.01]], device="cuda"),
        )
        view = sample_view(
            proj,
            torch.tensor([0.8], device="cuda"),
            torch.ones((4, 4), device="cuda"),
            grid,
            torch.tensor([True], device="cuda"),
            adaptive=True,
        )
        self.assertEqual(len(view.target), 4)
        torch.testing.assert_close(view.patch, torch.arange(4, device="cuda"))
        self.assertTrue((view.target[:, 0] == 1).all())
