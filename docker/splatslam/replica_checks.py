"""Dataset-free GPU checks for the MonoGS-style tracking and mapping profile."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from gaussian_splatting_slam.online import OnlineMapper
from gaussian_splatting_slam.raster_tracking import (
    FrozenMap,
    camera_increment,
    motion_penalty,
    track_monogs,
)
from gaussian_splatting_slam.tracking_loss import TrackingLoss
from scipy.spatial.transform import Rotation

from scene import MapTracker, make_view, predict_motion


class ReplicaChecks(unittest.TestCase):
    def setUp(self):
        self.pose = torch.eye(4, device="cuda")
        self.height, self.width = 192, 256
        self.intrinsics = (220.0, 225.0, 128.0, 96.0)
        generator = torch.Generator(device="cuda").manual_seed(42)
        self.batch = dict(
            image=torch.randint(
                256,
                (self.height, self.width, 3),
                device="cuda",
                generator=generator,
                dtype=torch.uint8,
            ),
            depth_image=self.pose.new_full((self.height, self.width, 1), 2.0),
        )

    def test_camera_increment(self):
        for angle in (0.0, 1e-7, 0.3):
            x, y, z = angle, -0.5 * angle, 0.25 * angle
            twist = torch.tensor([x, y, z, 0.1, -0.04, 0.02], dtype=torch.float64)
            generator = twist.new_zeros(4, 4)
            generator[:3, :3] = twist.new_tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            generator[:3, 3] = twist[3:]
            expected = torch.linalg.matrix_exp(generator)
            rotation, translation = camera_increment(twist.numpy())
            torch.testing.assert_close(torch.from_numpy(rotation.as_matrix()), expected[:3, :3])
            torch.testing.assert_close(torch.from_numpy(translation), expected[:3, 3])

    def test_penalty_gradient_in_camera_frame(self):
        rotation = Rotation.from_rotvec([0.05, -0.02, 0.04])
        offset = np.array([-0.05, 0.01, 0.1])
        _, gradient = motion_penalty(rotation, offset, 10)

        def cost(delta):
            dr, dt = camera_increment(delta)
            return motion_penalty(dr * rotation, dr.apply(offset) + dt, 10)[0]

        delta = np.eye(6) * 1e-6
        numeric = np.array([(cost(d) - cost(-d)) / 2e-6 for d in delta])
        np.testing.assert_allclose(gradient, numeric, atol=1e-9)

    def test_motion_window(self):
        for mode in ("smooth", "regularized"):
            tracker = MapTracker(5, monogs=True, motion_prior=mode)
            weights = []

            def solve(model, initial, intrinsics, batch, iterations, *, motion_weight):
                weights.append(motion_weight)
                result = self.pose.clone()
                result[0, 3] = len(weights) * 0.1
                return result, {}

            with patch("scene.track_monogs", side_effect=solve):
                for stamp in range(10):
                    tracker.update(None, stamp, self.intrinsics, self.batch)
            self.assertEqual(len(tracker.history), 6)
            self.assertEqual(weights, [0.0] + [10.0 if mode == "regularized" else 0.0] * 8)
            for stamp, x in [(9.5, 0.94), (10, 0.98), (50, 1.06)]:
                initial = predict_motion(tracker.history, stamp)
                self.assertAlmostEqual(initial[0, 3].item(), x, places=5)
            self.assertAlmostEqual(tracker.pose[0, 3].item(), 0.9, places=5)

    def test_average_rotation(self):
        def turn(angle):
            p = self.pose.clone()
            p[:3, :3] = p.new_tensor(Rotation.from_rotvec([0.0, angle, 0.0]).as_matrix())
            return p

        history = [(i, turn(0.1 * i)) for i in range(6)]
        torch.testing.assert_close(predict_motion(history, 6), turn(0.58))

    def test_loss_and_gradients(self):
        # Compare against the channel-first Scharr masks and full-image
        # reductions used by the MonoGS TUM frontend.
        # Quantize the texture so rounding around the Scharr threshold cannot
        # flip individual mask entries across convolution algorithms.
        self.batch["image"].div_(32, rounding_mode="floor").mul_(32)
        self.batch["image"][:, :16] = 0
        depth = self.batch["depth_image"][..., 0]
        depth[0, :5] = depth.new_tensor([0, -1, 0.01, float("nan"), float("inf")])
        target = self.batch["image"].float().permute(2, 0, 1) / 255
        gray = F.pad(target.mean(0, keepdim=True)[None], (1, 1, 1, 1), mode="reflect")
        kernel = gray.new_tensor([[3, 0, -3], [10, 0, -10], [3, 0, -3]])
        dx = F.conv2d(gray, kernel[None, None])[0, 0]
        dy = F.conv2d(gray, kernel.T[None, None])[0, 0]
        neighborhood = F.avg_pool2d((gray.abs() > 0.01).float(), 3, 1)[0, 0] == 1
        magnitude = (dx.square() + dy.square()).sqrt() * neighborhood
        edges = (magnitude > magnitude.median() * 1.1) & (target.sum(0) > 0.01)
        self.assertTrue(edges.any())
        self.assertFalse(edges[:, :17].any())

        rgb = self.pose.new_full(self.batch["image"].shape, 0.25, requires_grad=True)
        z = torch.full_like(depth, 1.25, requires_grad=True)
        alpha = torch.full_like(depth, 0.97)
        alpha[1::3] = 0.95
        alpha[2::3] = 0.4
        alpha.requires_grad_()
        valid = torch.isfinite(depth) & (depth > 0.01) & (alpha > 0.95)
        photo = (alpha.detach() * edges * (rgb.permute(2, 0, 1) - target).abs()).mean()
        distance = (z[valid] - depth[valid]).abs().sum() / depth.numel()
        reference = 0.9 * photo + 0.1 * distance
        loss, support = TrackingLoss(self.batch)(rgb, z, alpha)
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(support, valid.float().mean())
        expected = torch.autograd.grad(reference, (rgb, z))
        loss.backward()
        self.assertIsNone(alpha.grad)
        for actual, wanted in zip((rgb.grad, z.grad), expected):
            self.assertTrue(torch.isfinite(actual).all())
            self.assertGreater(actual.norm().item(), 0)
            torch.testing.assert_close(actual, wanted, rtol=1e-5, atol=1e-10)

    def test_pose_recovery_on_frozen_map(self):
        # A tilted foreground and a farther background constrain the six pose axes.
        depth = self.batch["depth_image"]
        depth[:, self.width // 2 :] += 1.5
        depth += torch.linspace(0, 0.4, self.width, device="cuda")[None, :, None]
        depth += torch.linspace(0, 0.1, self.height, device="cuda")[:, None, None]
        mapper = OnlineMapper()
        mapper.extend(make_view(self.pose, self.intrinsics, self.batch), self.batch)
        model = mapper.model
        with torch.no_grad():
            model.opacities.fill_(5)
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        known = self.pose.clone()
        angle = self.pose.new_tensor(0.012)
        known[0, 0] = known[1, 1] = angle.cos()
        known[0, 1], known[1, 0] = -angle.sin(), angle.sin()
        known[:3, 3] = self.pose.new_tensor([0.009, -0.005, 0.008])
        target = FrozenMap(model, known, self.intrinsics, self.height, self.width, downsample=1)
        delta = self.pose.new_zeros(6)
        rgb, z, alpha = target.render(delta, normalize=False)
        self.assertGreater((alpha > 0.95).float().mean().item(), 0.5)
        normalized, distance, _ = target.render(delta)
        torch.testing.assert_close(rgb, normalized * alpha[..., None])
        torch.testing.assert_close(z, distance * alpha)
        sample = dict(image=(rgb.clamp(0, 1) * 255).round().byte(), depth_image=z[..., None])
        pose, stats = track_monogs(model, self.pose, self.intrinsics, sample, 100)
        self.assertIsInstance(stats["tracking_iterations"], int)
        self.assertTrue(1 <= stats["tracking_iterations"] <= 100)
        self.assertGreater(stats["tracking_support"], 0.5)
        self.assertLess(stats["tracking_loss"], stats["tracking_initial"] * 0.5)
        for axis in (slice(0, 3), 3):
            self.assertLess(
                (pose[:3, axis] - known[:3, axis]).norm().item(),
                (self.pose[:3, axis] - known[:3, axis]).norm().item(),
            )
        # Flat RGB and an exact depth match give a zero twist on the first step.
        sample["image"].zero_()
        still, stats = track_monogs(model, known, self.intrinsics, sample, 10)
        self.assertTrue(stats["tracking_converged"])
        self.assertEqual(stats["tracking_iterations"], 1)
        torch.testing.assert_close(still, known)
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            track_monogs(
                model, known, self.intrinsics, dict(sample, depth_image=z[..., None] * 0), 1
            )
        for name, param in model.named_parameters():
            self.assertIsNone(param.grad)
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)

    def test_keyframe_profile(self):
        mapper = OnlineMapper(monogs=True, keyframe_steps=3)
        self.assertEqual(mapper.window.maxlen, 8)
        for index in range(6):
            pose = self.pose.clone()
            if index == 5:
                pose[0, 3] = 0.6
            camera = make_view(pose, self.intrinsics, self.batch)
            stats = mapper.update(camera, self.batch, 2)
            self.assertIs(stats["keyframe"], index in (0, 5))
            self.assertEqual(stats["keyframes"], 2 if index == 5 else 1)
            self.assertEqual(stats["window"], stats["keyframes"])
            extra = 3 if index == 5 else 0
            self.assertEqual(stats["mapping_iterations"], 2 + extra)
            self.assertEqual(stats["step"], 2 * (index + 1) + extra)
            self.assertGreater(stats["gaussians"], 0)

    def test_joint_update_matches_sum_of_view_gradients(self):
        mapper = OnlineMapper(monogs=True, keyframe_steps=2, joint_window=True)
        first = make_view(self.pose, self.intrinsics, self.batch)
        stats = mapper.update(first, self.batch, 1)
        self.assertEqual(stats["mapping_views"], 1)
        pose = self.pose.clone()
        pose[0, 3] = 0.6
        second = make_view(pose, self.intrinsics, self.batch)
        mapper.frames_since_keyframe = 4
        stats = mapper.update(second, self.batch, 1)
        self.assertEqual((stats["mapping_views"], stats["mapping_iterations"]), (6, 3))
        self.assertEqual(stats["step"], 4)
        model = mapper.model
        with torch.no_grad():
            model.scales[:, 0] += 0.05
        mapper.optimizer.zero_grad(set_to_none=True)
        params = [
            p for group in mapper.optimizer.param_groups for p in group["params"] if p.requires_grad
        ]
        views = list(mapper._window_views())
        cameras = [view.camera_to_worlds.clone() for view, _ in views]
        losses = [mapper._rgbd_losses(model(view), batch) for view, batch in views]
        scales = model.scales.exp()
        penalty = 10 * (scales - scales.mean(dim=1, keepdim=True)).abs().mean()
        expected = torch.autograd.grad(sum(sum(loss.values()) for loss in losses) + penalty, params)
        _, count = mapper._backward_views(views)
        self.assertEqual(count, 2)
        for p, grad in zip(params, expected):
            torch.testing.assert_close(p.grad, grad, rtol=1e-4, atol=1e-6)
        for (view, _), before in zip(views, cameras):
            torch.testing.assert_close(view.camera_to_worlds, before, rtol=0, atol=0)

    def test_rotation_keyframes(self):
        mapper = OnlineMapper(monogs=True, rotation_keyframes=True)
        first = make_view(self.pose, self.intrinsics, self.batch)
        mapper.extend(first, self.batch)
        mapper.window.extend([(first, self.batch)] * mapper.window.maxlen)
        mapper.keyframes = len(mapper.window)

        def select(angle):
            pose = self.pose.clone()
            pose[:3, :3] = pose.new_tensor(Rotation.from_rotvec([0, angle, 0]).as_matrix())
            return mapper._select_keyframe(make_view(pose, self.intrinsics, self.batch), self.batch)

        self.assertFalse(select(0.12))  # Wait at least five frames.
        mapper.frames_since_keyframe = 4
        self.assertFalse(select(0.09))
        mapper.rotation_keyframes = False
        self.assertFalse(select(0.12))
        mapper.rotation_keyframes = True
        self.assertTrue(select(0.12))
        self.assertEqual(mapper.keyframes, 9)
        self.assertEqual(len(mapper.window), 8)
        self.assertEqual(mapper.frames_since_keyframe, 0)
        mapper.frames_since_keyframe = 4
        self.assertFalse(select(0.12))  # Compare with the newly accepted pose.

    def test_replay_retains_bounded_history(self):
        mapper = OnlineMapper(monogs=True)
        cameras = []
        # Alternate the viewpoints enough to pass the translation and overlap tests.
        for i in range(32):
            pose = self.pose.clone()
            pose[0, 3] = 0.6 * (i % 2)
            camera = make_view(pose, self.intrinsics, self.batch)
            cameras.append(camera)
            if not i:
                mapper.extend(camera, self.batch)
            mapper.frames_since_keyframe = 4
            self.assertTrue(mapper._select_keyframe(camera, self.batch))
            self.assertIs(mapper.window[-1][0], camera)
            if i:
                self.assertIs(mapper.window[-2][0], cameras[-2])
        self.assertEqual(len(mapper.window), 8)
        self.assertEqual(len(mapper.history), 16)
        history = {id(view) for view, _ in mapper.history}
        active = {id(view) for view, _ in mapper.window}
        self.assertTrue(active.isdisjoint(history))
        sampled = [id(view) for view, _ in mapper._mapping_views(camera, self.batch, True, 12)]
        self.assertEqual(sampled[0], id(camera))
        self.assertEqual([i for i, view in enumerate(sampled) if view in history], [3, 7, 11])
        self.assertEqual(set(sampled) - history, active)
        joint = [id(view) for view, _ in mapper._window_views()]
        self.assertEqual(set(joint[:8]), active)
        self.assertEqual(len(set(joint[8:]) & history), 2)
        self.assertEqual(len(joint), 10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
