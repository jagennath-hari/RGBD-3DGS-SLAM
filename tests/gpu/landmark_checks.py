"""Sparse bundle adjustment, metric anchoring and visibility checks."""

import unittest

import numpy as np
import torch
from gaussian_splatting_slam.window_adjustment import WindowAdjustment

from scene import make_view


class LandmarkChecks(unittest.TestCase):
    def window(self, refine=True, source=0):
        views = []
        obs = np.array([[0, 0, 2.0, 49, 32], [0.1, 0, 2.0, 53, 32]], dtype=np.float32)
        for i in range(3):
            batch = dict(image=torch.zeros(64, 96, 3, device="cuda"), frame_index=i)
            if i == 2:
                batch["landmarks"] = (source, obs, refine)
            view = make_view(torch.eye(4, device="cuda"), (80.0, 80.0, 48.0, 32.0), batch)
            views.append((view, batch))
        return WindowAdjustment(views, local_ba=True, exposure=False)

    def test_relative_reprojection_moves_both_poses(self):
        window = self.window(False, source=1)
        new = window.poses[2]
        old = window.poses[1]
        error = new.landmark_loss(torch.zeros(1, device="cuda"))
        error.backward()
        self.assertLess(new.translation.grad[0], 0)
        torch.testing.assert_close(old.translation.grad, -new.translation.grad)
        torch.testing.assert_close(old.rotation.grad, -new.rotation.grad)
        window.step(None, 0.2, joint_render=True)
        self.assertLess(new.landmark_loss(torch.zeros(1, device="cuda")), error)

    def test_joint_depth_optimizer_and_map_gradients(self):
        window = self.window()
        pose = window.poses[2]
        depth = torch.full((64, 96), 2.06, device="cuda", requires_grad=True)
        coverage = torch.ones_like(depth, requires_grad=True)
        loss = pose.landmark_loss(depth, coverage)
        loss.backward()
        self.assertTrue((pose.log_depth.grad < 0).all())
        self.assertEqual((depth.grad > 0).sum().item(), 2)
        self.assertEqual((coverage.grad < 0).sum().item(), 2)
        window.step(None, 0.2, joint_render=True)
        self.assertTrue((pose.log_depth > 0).all())
        self.assertTrue(0 not in window.poses)
        self.assertLess(pose.landmark_loss(depth, coverage), loss)

    def test_invalid_coverage_and_missing_anchor(self):
        depth = torch.ones((64, 96), device="cuda", requires_grad=True)
        alpha = torch.zeros_like(depth)
        pose = self.window().poses[2]
        pose.landmark_loss(depth, alpha).backward()
        self.assertFalse(depth.grad.any())
        self.assertEqual(self.window(source=99).poses[2].landmark_loss(depth, alpha), 0)
