"""Degree-two appearance should follow each keyframe's world rotation."""

import unittest

import torch
import torch.nn.functional as F
from gaussian_splatting_slam.sh2 import basis2, rotate2_


def evaluate(direction, coeffs):
    return (basis2(direction)[..., None] * coeffs).sum(dim=1)


class SH2Checks(unittest.TestCase):
    def test_invariance_on_noncontiguous_slice_and_round_trip(self):
        rng = torch.Generator().manual_seed(39)
        # Generate proper rotations, including an unchanged keyframe.
        rotations, _ = torch.linalg.qr(torch.randn(7, 3, 3, dtype=torch.float64, generator=rng))
        rotations[:, :, 0] *= rotations.det()[:, None]
        rotations[0] = torch.eye(3)
        n = 16385
        owner = torch.randint(len(rotations), (n,), generator=rng)
        directions = F.normalize(torch.randn(n, 3, dtype=torch.float64, generator=rng))
        rest = torch.randn(n, 15, 3, dtype=torch.float64, generator=rng)
        original = rest.clone()
        second = rest[:, 3:8]
        before = evaluate(directions, second)
        rotate2_(second, rotations, owner)
        moved = torch.bmm(rotations[owner], directions[..., None]).squeeze(-1)
        torch.testing.assert_close(evaluate(moved, second), before, atol=1e-12, rtol=1e-12)
        self.assertTrue(torch.equal(rest[:, :3], original[:, :3]))
        self.assertTrue(torch.equal(rest[:, 8:], original[:, 8:]))
        rotate2_(second, rotations.transpose(1, 2), owner)
        torch.testing.assert_close(rest, original, atol=1e-12, rtol=1e-12)

    def test_empty_map(self):
        self.assertEqual(basis2(torch.empty(0, 3)).shape, (0, 5))
        coeffs = torch.empty(0, 5, 3)
        rotate2_(coeffs, torch.empty(0, 3, 3), torch.empty(0, dtype=torch.long))
        self.assertEqual(coeffs.shape, (0, 5, 3))

    @unittest.skipUnless(torch.cuda.is_available(), "gsplat requires CUDA")
    def test_gsplat_degree_two_before_and_after_rotation(self):
        from gsplat.sh import spherical_harmonics

        rng = torch.Generator(device="cuda").manual_seed(107)
        directions = F.normalize(torch.randn(128, 3, device="cuda", generator=rng))
        coeffs = directions.new_zeros(128, 9, 3)
        coeffs[:, 4:].normal_(generator=rng)
        expected = spherical_harmonics(2, directions, coeffs)
        torch.testing.assert_close(evaluate(directions, coeffs[:, 4:]), expected)

        rotations = directions.new_tensor(
            [[[0, 0, 1], [0, 1, 0], [-1, 0, 0]], [[0, -1, 0], [1, 0, 0], [0, 0, 1]]]
        )
        owner = torch.arange(len(directions), device="cuda") % 2
        rotate2_(coeffs[:, 4:], rotations, owner)
        moved = torch.bmm(rotations[owner], directions[..., None]).squeeze(-1)
        torch.testing.assert_close(spherical_harmonics(2, moved, coeffs), expected)
