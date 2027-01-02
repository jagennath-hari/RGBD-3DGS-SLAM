"""Check metric sampling limits and bounded replay independently of data."""

import unittest
from types import SimpleNamespace

import torch
from gaussian_splatting_slam.view_quality import ReplayPolicy, SamplingFloor


class ViewQualityChecks(unittest.TestCase):
    def test_floor_compensates_opacity_and_skips_unsupported_rows(self):
        xyz = torch.tensor([[0.0, 0.0, -2.0]] * 3, device="cuda")
        scales = xyz.new_tensor([[0.0005, 0.002, 0.005]] * 3).log()
        model = SimpleNamespace(means=xyz, scales=scales.clone(), opacities=xyz.new_zeros(3, 1))
        camera = SimpleNamespace(
            fx=xyz.new_tensor([500]),
            fy=xyz.new_tensor([500]),
            camera_to_worlds=torch.eye(4, device=xyz.device)[None, :3],
        )
        limits = SamplingFloor(xyz)
        supported = torch.tensor([True, False, True], device=xyz.device)
        self.assertEqual(limits.apply(model, camera, supported), 2)
        torch.testing.assert_close(model.scales[1], scales[1])
        torch.testing.assert_close(
            model.opacities.sigmoid().log()[:, 0] + model.scales.sum(1),
            scales.sum(1) - 0.69314718,
        )
        camera.fx.mul_(0.5)
        camera.fy.mul_(0.5)
        self.assertEqual(limits.apply(model, camera, supported), 0)
        limits.resize(supported, 2, torch.tensor([0, 0], device=xyz.device))
        self.assertEqual(limits.minimum.shape, (4, 1))
        self.assertTrue(limits.minimum.isfinite().all())
        limits.resize(torch.tensor([True, False, False, True], device=xyz.device), 1, None)
        self.assertTrue(limits.minimum[-1].isinf().all())

    def test_replay_preserves_budget_and_revisits_stale_views(self):
        policy = ReplayPolicy()
        history = [(object(), {"frame_index": i}) for i in range(4)]
        self.assertEqual(policy.select([], 0), [])
        self.assertEqual(policy.select(history[:1], 1), history[:1])
        policy.record([0, 1, 2, 3], torch.tensor([0.14, 0.08, 0.01, 0.02]).unbind(), 0)
        chosen = policy.select(history, 50)
        self.assertIs(chosen[0], history[0])
        self.assertIsNot(chosen[0], chosen[1])
        policy.record([0], [torch.tensor(0.14)], 50)
        self.assertIs(policy.select(history, 51)[0], history[1])
        self.assertEqual(policy.pairs, 2)
