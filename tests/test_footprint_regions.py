"""Local patch voting and visibility-weighted semantic evidence."""

import unittest
from importlib.util import find_spec

if find_spec("torch") is not None:
    import torch

    from src.mapper.semantics.patch_groups import footprint_winners
else:
    torch = None


@unittest.skipUnless(torch is not None, "PyTorch required for semantic grouping")
class FootprintChecks(unittest.TestCase):
    def test_accept_only_supported_unambiguous_majorities(self):
        labels = torch.tensor([[2, 0, -1]] * 4 + [[2, 0, 1]], dtype=torch.int32)
        # Group 0 is valid. Reject ties, mostly unknown mass, multiview
        # contradictions, and saturated histograms with possible overflow.
        votes = torch.tensor([[2, 7, 0], [4, 4, 0], [0, 2, 0], [7, 0, 0], [9, 1, 1]]).float()
        accepted = torch.tensor([True, True, True, False, True])
        rows, groups = footprint_winners(accepted, torch.full((5,), 11.0), labels, votes)
        self.assertEqual(rows.tolist(), [0])
        self.assertEqual(groups.tolist(), [0])

    def test_empty_projection(self):
        rows, groups = footprint_winners(
            torch.zeros(2, dtype=torch.bool),
            torch.zeros(2),
            torch.empty(2, 0, dtype=torch.int32),
            torch.empty(2, 0),
        )
        self.assertEqual((rows.numel(), groups.numel()), (0, 0))
