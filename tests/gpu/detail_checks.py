"""Validate multiview detail decisions and depth boundaries against tiny images."""

import unittest
from unittest.mock import patch

import torch
import _splatslam_rgbd as cuda
from gaussian_splatting_slam.split_detail import SplitDetail


class DetailChecks(unittest.TestCase):
    def test_detail_stencil_masks_empty_occluded_and_resolved_edges(self):
        target = torch.zeros((9, 11, 4), device="cuda")
        target[..., 3] = 2
        target[:, 6:, :3] = 0.32
        pred = target.clone()
        alpha = torch.ones_like(target[..., 3]).contiguous()
        obs = cuda.detail_pixels(target, pred, alpha)
        self.assertFalse(obs[..., :3].any())
        pred[..., :3] = 0.10
        obs = cuda.detail_pixels(target, pred, alpha)
        torch.testing.assert_close(obs[4, 5], obs.new_tensor([0.30, 0.1, 0, 2]))
        torch.testing.assert_close(obs[4, 4, 0], obs.new_tensor(0.204))
        self.assertEqual(float(obs[4, 3, 0]), 0)
        self.assertFalse(obs[:2].any())
        # Strong color change on another surface must not vote.
        target[:, 6:, 3] = pred[:, 6:, 3] = 3
        self.assertFalse(cuda.detail_pixels(target, pred, alpha)[..., 0].any())
        alpha[4, 5] = 0
        target[5, 4, 3] = float("nan")
        pred[4, 4, 3] = 0
        obs = cuda.detail_pixels(target, pred, alpha)
        for i, j in [(4, 5), (5, 4), (4, 4)]:
            self.assertFalse(obs[i, j].any())
        with self.assertRaises(RuntimeError):
            cuda.detail_pixels(target, pred, alpha[:-1])

    def test_frequency_votes_require_different_frames_and_expire(self):
        policy = SplitDetail({"frequency-split"}, 0.2)

        def frame(i):
            return (None, {"frame_index": i})

        score = torch.tensor([0.001, 0.001])
        with patch(
            "gaussian_splatting_slam.split_detail._detail_vote",
            side_effect=[torch.tensor([0.04, 0.08]), torch.tensor([0.02, 0.0])],
        ) as votes:
            counts = {}
            policy.prepare(None, [frame(2), frame(2)], counts)
            votes.assert_not_called()
            policy.prepare(None, [frame(2), frame(2), frame(4)], counts)
            self.assertEqual(counts["frequency_candidates"], 1)
            torch.testing.assert_close(policy.adjust(score, False), torch.tensor([0.0014, 0.001]))
            torch.testing.assert_close(policy.adjust(score, False), score)
