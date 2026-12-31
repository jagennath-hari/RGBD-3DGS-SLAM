"""Dataset-free GPU checks for the RGB-D tracking and keyframe mapping."""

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
    track_keyframe_rgbd,
)
from gaussian_splatting_slam.tracking_loss import TrackingLoss
from scipy.spatial.transform import Rotation

from orb_pnp import OrbPnP, OrbXFeat, solve_motion
from scene import WHEEL_WEIGHT, MapTracker, make_view, predict_motion, raster_seed


class TrackingChecks(unittest.TestCase):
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

    def test_projection_adjoint(self):
        from gaussian_splatting_slam.raster_tracking import _PoseProjection
        from nerfstudio.models.splatfacto import projection_matrix
        import math

        fx, fy = 110.0, 112.0
        view = self.pose[:3].clone()
        view[:3, :3] = self.pose.new_tensor(Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix())
        proj = projection_matrix(
            0.001, 1000, 2 * math.atan(64 / fx), 2 * math.atan(48 / fy), "cuda"
        )
        params = (
            view,
            proj @ torch.cat([view, self.pose[3:]]),
            fx,
            fy,
            67.0,
            51.0,
            96,
            128,
            (8, 6, 1),
        )
        q = F.normalize(self.pose.new_tensor([[1.0, 0.1, 0.4, -0.1]]))
        scales = self.pose.new_tensor([[0.29, 0.19, 0.38]])
        for point in ([0.25, 0.1, 1.5], [1.38, 0.15, 1.5], [0.1, -1.1, 1.5]):
            xyz = self.pose.new_tensor([point]) @ view[:, :3]

            def objective(d):
                xy, z, r, q2, _ = _PoseProjection.apply(d, xyz, q, scales, params, 0.2)
                self.assertGreater(r.item(), 0)
                # Exercise both center and covariance components at similar scale.
                return (
                    (xy * xy.new_tensor([0.003, -0.005])).sum()
                    + 0.2 * z.sum()
                    + (q2 * q2.new_tensor([140.0, -53.0, 32.0])).sum()
                )

            d = self.pose.new_tensor([0.01, -0.015, 0.012, 0.01, 0.005, -0.02], requires_grad=True)
            grad = torch.autograd.grad(objective(d), d)[0]
            diff = torch.stack(
                [
                    (objective(d + e) - objective(d - e)) / 0.002
                    for e in torch.eye(6, device="cuda") * 0.001
                ]
            )
            torch.testing.assert_close(grad, diff, atol=0.00035, rtol=0.005)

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
            tracker = MapTracker(5, keyframe_mode=True, motion_prior=mode)
            weights = []

            def solve(
                model,
                initial,
                intrinsics,
                batch,
                iterations,
                *,
                motion_weight,
                near_plane,
                stable_projection,
                exposure,
                rgbd_preset,
            ):
                weights.append(motion_weight)
                result = self.pose.clone()
                result[0, 3] = len(weights) * 0.1
                return result, {}

            with patch("scene.track_keyframe_rgbd", side_effect=solve):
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
        pose, stats = track_keyframe_rgbd(model, self.pose, self.intrinsics, sample, 100)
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
        still, stats = track_keyframe_rgbd(model, known, self.intrinsics, sample, 10)
        self.assertTrue(stats["tracking_converged"])
        self.assertEqual(stats["tracking_iterations"], 1)
        torch.testing.assert_close(still, known)
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            track_keyframe_rgbd(
                model, known, self.intrinsics, dict(sample, depth_image=z[..., None] * 0), 1
            )
        for name, param in model.named_parameters():
            self.assertIsNone(param.grad)
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)

    def test_wide_interval_seed(self):
        mapper = OnlineMapper(keyframe_mode=True)
        first = make_view(self.pose, self.intrinsics, self.batch)
        mapper.extend(first, self.batch)
        with torch.no_grad():
            mapper.model.opacities.fill_(5)
        target = self.pose.clone()
        target[0, 3] = 0.48
        scene = FrozenMap(
            mapper.model, target, self.intrinsics, self.height, self.width, downsample=4
        )
        color, z, _ = scene.render(self.pose.new_zeros(6))
        batch = dict(
            image=(color.clamp(0, 1) * 255)
            .round()
            .byte()
            .repeat_interleave(4, 0)
            .repeat_interleave(4, 1),
            depth_image=z[..., None].repeat_interleave(4, 0).repeat_interleave(4, 1),
        )
        initial = raster_seed(mapper.model, self.pose, None, 0.1, self.intrinsics, batch, 0.2)
        torch.testing.assert_close(initial, target, atol=0.01, rtol=0)
        self.assertTrue(mapper._select_keyframe(first, self.batch))
        second = make_view(target, self.intrinsics, self.batch)
        self.assertFalse(mapper._select_keyframe(second, self.batch))
        self.assertFalse(mapper._select_keyframe(first, dict(self.batch, early_keyframe=True)))
        self.assertTrue(mapper._select_keyframe(second, dict(self.batch, early_keyframe=True)))

    def test_raster_prior_uses_observed_interval(self):
        tracker = MapTracker(5, keyframe_mode=True, rgbd_preset=True, motion_prior="raster")
        with (
            patch("scene.raster_seed", return_value=self.pose) as seed,
            patch("scene.track_keyframe_rgbd", return_value=(self.pose, {})),
        ):
            for stamp, expected in ((0, False), (0.1, True), (0.2, True), (0.23, False)):
                tracker.update(None, stamp, self.intrinsics, self.batch)
                self.assertEqual(self.batch["early_keyframe"], expected)
            self.assertEqual(seed.call_count, 2)
            self.assertIsNone(seed.call_args_list[0].args[2])
            self.assertAlmostEqual(seed.call_args_list[1].args[2][1], 0.1)

    def test_pnp_inverts_relative_motion_with_outliers(self):
        rng = np.random.default_rng(42)
        points = rng.uniform([-0.5, -0.4, 1.5], [0.5, 0.4, 3.0], (100, 3))
        rotation = Rotation.from_rotvec([0.05, -0.08, 0.03]).as_matrix()
        translation = np.array([0.1, -0.02, 0.05])
        current = points @ rotation.T + translation
        pixels = current[:, :2] / current[:, 2:] * self.intrinsics[:2] + self.intrinsics[2:]
        pixels[:20] += 50
        inliers = []
        delta, count = solve_motion(points, pixels, self.intrinsics, inlier_rows=inliers)
        self.assertGreaterEqual(count, 75)
        self.assertEqual(len(inliers), count)
        self.assertGreaterEqual(min(inliers), 20)
        np.testing.assert_allclose(delta[:3, :3], rotation.T, atol=1e-5)
        np.testing.assert_allclose(delta[:3, 3], -rotation.T @ translation, atol=1e-5)

    def test_orb_uses_previous_depth_and_clears_stale_features(self):
        prior = OrbPnP(0.2, retain_matches=True)
        rgb = self.batch["image"].cpu().numpy()
        depth = self.batch["depth_image"][..., 0].cpu().numpy()
        self.assertEqual(prior.update(rgb, depth, self.intrinsics), (None, 0))
        shifted = np.roll(rgb, 8, axis=1)
        delta, count = prior.update(shifted, np.zeros_like(depth), self.intrinsics)
        self.assertGreater(count, 20)
        self.assertEqual(tuple(map(len, prior.matches)), (count, count, count))
        self.assertAlmostEqual(delta[0, 3], -8 * 2 / self.intrinsics[0], delta=0.02)
        for frame in (rgb, np.zeros_like(rgb), rgb):
            self.assertEqual(prior.update(frame, depth, self.intrinsics), (None, 0))
            self.assertIsNone(prior.matches)

    @patch.dict("os.environ", SPLAT_EXPERIMENTS="pnp-guard")
    def test_visual_guard_preserves_refinement_and_wheel_policy(self):
        wheels = unittest.mock.Mock(source="points")
        wheels.update.return_value = np.eye(4)
        for odometry, expected in ((None, 25.0), (wheels, WHEEL_WEIGHT)):
            tracker = MapTracker(
                60, keyframe_mode=True, rgbd_preset=True, motion_prior="orb-pnp", wheels=odometry
            )
            self.assertTrue(tracker.orb.retain_matches)
            with (
                patch.object(tracker.orb, "update", side_effect=[(None, 0), (np.eye(4), 120)]),
                patch("landmarks.pnp_weight", return_value=25.0) as weight,
                patch("scene.track_keyframe_rgbd", return_value=(self.pose, {})) as refine,
            ):
                tracker.update(None, 10, self.intrinsics, self.batch)
                _, stats = tracker.update(None, 10.125, self.intrinsics, self.batch)
                if odometry is None:
                    weight.assert_called_once()
                    self.assertAlmostEqual(weight.call_args.args[4], 0.125)
                else:
                    weight.assert_not_called()
                self.assertEqual(refine.call_count, 1)
                self.assertEqual(refine.call_args.kwargs["motion_weight"], expected)
                self.assertEqual("pnp_weight" in stats, odometry is None)

    def test_orb_prior_always_refines_and_falls_back_by_interval(self):
        delta = np.eye(4)
        delta[0, 3] = 0.1
        fallback = self.pose.clone()
        fallback[1, 3] = 0.2
        guesses = [(None, 0), (delta, 50), (None, 0), (None, 0)]
        for prior in ("orb-pnp", "orb-xfeat"):
            tracker = MapTracker(60, keyframe_mode=True, motion_prior=prior)
            tracker.orb.used_xfeat = True
            with (
                self.subTest(prior=prior),
                patch.object(tracker.orb, "update", side_effect=guesses),
                patch("scene.raster_seed", return_value=fallback) as seed,
                patch(
                    "scene.track_keyframe_rgbd", side_effect=lambda *a, **kw: (self.pose, {})
                ) as refine,
            ):
                for stamp, used in ((0, None), (0.03, True), (0.06, False), (0.3, False)):
                    _, stats = tracker.update(None, stamp, self.intrinsics, self.batch)
                    self.assertIs(stats.get("pnp_used"), used)
                    learned = None if used is None or prior == "orb-pnp" else True
                    self.assertIs(stats.get("xfeat_used"), learned)
                self.assertEqual(seed.call_count, 1)
                self.assertEqual(refine.call_count, 3)
                seeds = (self.pose.new_tensor(delta), self.pose, fallback)
                for call, expected in zip(refine.call_args_list, seeds):
                    torch.testing.assert_close(call.args[1], expected)
                    self.assertEqual(call.args[4], 60)

    def test_pnp_pose_is_kept_where_the_map_is_empty(self):
        delta = np.eye(4)
        delta[0, 3] = 0.1
        lost = RuntimeError("Insufficient map coverage for RGB-D tracking")
        for inliers, error in ((40, lost), (39, lost), (40, RuntimeError("Non-finite objective"))):
            tracker = MapTracker(60, keyframe_mode=True, motion_prior="orb-pnp", exposure=True)
            guesses = [(None, 0), (delta, inliers)]
            with (
                patch.object(tracker.orb, "update", side_effect=guesses),
                patch("scene.track_keyframe_rgbd", side_effect=error),
            ):
                tracker.update(None, 0, self.intrinsics, self.batch)
                if inliers < 40 or error is not lost:
                    with self.assertRaises(RuntimeError):
                        tracker.update(None, 0.1, self.intrinsics, self.batch)
                    continue
                _, stats = tracker.update(None, 0.1, self.intrinsics, self.batch)
            torch.testing.assert_close(tracker.pose, self.pose.new_tensor(delta))
            self.assertTrue(stats["tracking_skipped"])
            self.assertEqual(stats["exposure"], [0.0, 0.0])
            depth = self.batch["depth_image"]
            self.assertEqual(stats["rendered_median_m"], depth.median().item())

    def test_coverage_error_without_pnp_is_preserved(self):
        tracker = MapTracker(60, keyframe_mode=True)
        tracker.update(None, 0, self.intrinsics, self.batch)
        lost = RuntimeError("Insufficient map coverage for RGB-D tracking")
        with (
            patch("scene.track_keyframe_rgbd", side_effect=lost),
            self.assertRaises(RuntimeError) as exc,
        ):
            tracker.update(None, 0.1, self.intrinsics, self.batch)
        self.assertIs(exc.exception, lost)

    def test_wheels_hold_the_pose_and_replace_lost_motion(self):
        class Wheels:
            source = None

            def update(self, stamp, delta, *, inliers):
                self.source = "wheels" if stamp else None
                moved = np.eye(4)
                moved[2, 3] = 0.3
                return moved if stamp else None

        tracker = MapTracker(
            60, keyframe_mode=True, motion_prior="orb-pnp", exposure=True, wheels=Wheels()
        )
        lost = RuntimeError("Insufficient map coverage for RGB-D tracking")
        with (
            patch.object(tracker.orb, "update", return_value=(None, 0)),
            patch("scene.track_keyframe_rgbd", side_effect=lost) as refine,
        ):
            tracker.update(None, 0, self.intrinsics, dict(self.batch))
            _, stats = tracker.update(None, 0.1, self.intrinsics, dict(self.batch))
        self.assertEqual(refine.call_args.kwargs["motion_weight"], WHEEL_WEIGHT)
        self.assertAlmostEqual(tracker.pose[2, 3].item(), 0.3, places=6)
        self.assertTrue(stats["tracking_skipped"])
        self.assertEqual(stats["motion_source"], "wheels")
        self.assertFalse(stats["pnp_used"])
        self.assertEqual(stats["pnp_inliers"], 0)

    def test_only_accepted_pnp_can_override_refinement(self):
        for source, used, weight in (
            ("wheels", False, WHEEL_WEIGHT),
            ("points", True, WHEEL_WEIGHT),
            ("visual", True, 0.0),
        ):
            wheels = unittest.mock.Mock(source=source)
            moved = np.eye(4)
            moved[2, 3] = 0.3
            wheels.update.return_value = moved
            tracker = MapTracker(
                60, keyframe_mode=True, motion_prior="orb-pnp", hold_pnp=True, wheels=wheels
            )
            with (
                self.subTest(source=source),
                patch.object(tracker.orb, "update", return_value=(moved, 120)),
                patch("scene.track_keyframe_rgbd", return_value=(self.pose, {})) as refine,
            ):
                tracker.update(None, 0, self.intrinsics, self.batch)
                _, stats = tracker.update(None, 0.1, self.intrinsics, self.batch)
                self.assertEqual(wheels.update.call_args.kwargs["inliers"], 120)
                self.assertEqual(refine.call_args.kwargs["motion_weight"], weight)
                self.assertEqual(stats["pnp_inliers"], 120)
                self.assertIs(stats["pnp_used"], used)
                self.assertIs(stats.get("tracking_rejected", False), used)

    def test_xfeat_runs_only_on_weak_pairs(self):
        prior = OrbXFeat(0.2, retain_matches=True)
        height, width = 192, 256
        slope = np.linspace(0, 1, width, dtype=np.float32) + np.ones((height, 1), np.float32)
        # Every frame has its own image, depth and intrinsics.
        frames = [
            (np.full((height, width, 3), i, np.uint8), slope + i / 4, (200 + 5 * i, 210, 128, 96))
            for i in range(5)
        ]
        for _, depth, _ in frames:
            depth[:60, :60] = 0
        motion = np.eye(4)
        motion[:3, :3] = Rotation.from_rotvec([0.02, -0.04, 0.01]).as_matrix()
        motion[:3, 3] = 0.05, -0.02, 0.03
        old = np.stack(np.meshgrid(np.arange(10, 250, 10), np.arange(10, 190, 10)), -1)
        old = old.reshape(-1, 2)
        measured = (old >= 60).any(axis=1)

        def matches(index, count=None):
            """Project frame index into the next one, with a third of the matches wrong."""
            _, depth, (fx, fy, cx, cy) = frames[index]
            z = depth[old[:, 1], old[:, 0]]
            points = np.column_stack(((old - [cx, cy]) / [fx, fy] * z[:, None], z))
            points = (points - motion[:3, 3]) @ motion[:3, :3]
            fx, fy, cx, cy = frames[index + 1][2]
            new = points[:, :2] / points[:, 2:] * [fx, fy] + [cx, cy]
            new[::3] += 40
            keep = np.arange(len(old)) if count is None else np.flatnonzero(measured)[:count]
            return old[keep].astype(float), new[keep]

        strong, weak = (np.eye(4), 150), (np.eye(4), 40)
        with (
            patch.object(
                prior.orb, "update", side_effect=[(None, 0), strong, weak, (None, 0), weak]
            ),
            patch.object(
                prior, "matcher", side_effect=[matches(1), matches(2), matches(3, 50)]
            ) as matcher,
            patch("orb_pnp.solve_motion", wraps=solve_motion) as solve,
        ):
            self.assertEqual(prior.update(*frames[0]), (None, 0))
            self.assertIs(prior.update(*frames[1])[0], strong[0])
            self.assertFalse(prior.used_xfeat)
            matcher.assert_not_called()
            for i in (2, 3):
                delta, count = prior.update(*frames[i])
                self.assertTrue(prior.used_xfeat)
                self.assertIs(matcher.call_args.args[0], frames[i - 1][0])
                self.assertIs(matcher.call_args.args[1], frames[i][0])
                self.assertEqual(len(solve.call_args.args[0]), measured.sum())
                self.assertAlmostEqual(count / measured.sum(), 2 / 3, delta=0.03)
                self.assertEqual(tuple(map(len, prior.matches)), (count, count, count))
                np.testing.assert_allclose(delta, motion, atol=1e-3)
            # Fewer than 40 correct matches keep the ORB estimate.
            self.assertIs(prior.update(*frames[4])[0], weak[0])
            self.assertIsNone(prior.matches)

    def test_xfeat_matches_a_shifted_image(self):
        import cv2
        from xfeat_match import XFeatMatcher

        rng = np.random.default_rng(42)
        image = cv2.resize(rng.integers(0, 256, (30, 40, 3), np.uint8), (640, 480))
        matcher = XFeatMatcher()
        old, new = matcher(image, np.roll(image, 16, axis=1))
        self.assertGreater(len(old), 100)
        np.testing.assert_allclose(np.median(new - old, axis=0), [16, 0], atol=1)
        # Kornia can prune every keypoint of a nearly black frame and then fail.
        for _ in range(20):
            dark = rng.integers(0, 2, image.shape, np.uint8)
            old, new = matcher(image, dark)
            self.assertEqual(old.shape, new.shape)

    def test_joint_update_matches_sum_of_view_gradients(self):
        mapper = OnlineMapper(keyframe_mode=True, keyframe_steps=2, joint_window=True)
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
        mapper = OnlineMapper(keyframe_mode=True, rotation_keyframes=True)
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
        mapper = OnlineMapper(keyframe_mode=True)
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

    def test_neighbor_scales(self):
        from gaussian_splatting_slam.refinement import adaptive_scales

        points = self.pose.new_tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
        )
        grid = torch.zeros_like(points)
        depth = self.pose.new_tensor([0.0, 2.0, 2.0, float("nan")])
        result = adaptive_scales(points, depth, grid)
        torch.testing.assert_close(result[0].exp(), grid[0].new_full((3,), (14 / 3 * 0.02) ** 0.5))
        torch.testing.assert_close(adaptive_scales(points[:2], depth, grid[:2]), grid[:2])
        torch.testing.assert_close(adaptive_scales(points, depth, grid - 6), grid - 6)

    def test_density_resize_and_reset(self):
        mapper = OnlineMapper(
            keyframe_mode=True, densify=True, scheduled_pruning=True, adaptive_seeds=True
        )
        view = make_view(self.pose, self.intrinsics, self.batch)
        mapper.update(view, self.batch, 2)
        model, control = mapper.model, mapper.density
        self.assertTrue((control.stats[:, 0] > 0).any())
        self.assertTrue(torch.isfinite(control.stats).all())
        n = model.num_points
        with torch.no_grad():
            model.scales.fill_(-5.0)
            model.scales[[1, 6], 0] = -3.0
            model.opacities.fill_(3.0)
            model.opacities[[2, 7]] = -1.0
            control.stats.zero_()
            control.stats[[0, 1, 6], 0] = 1.0
            control.stats[:, 1] = 3
            control.stats[3, 2] = 30
            control.stats[4, 3] = 170
            model.opacities[4] = -1.0
            control.stats[5, 2] = 30
            mapper.support[5] = 3
            mapper.support[3], mapper.conflicts[3] = 3, 4
        original = model.means.detach().clone()
        colors = model.features_dc.detach().clone()
        moment = mapper.optimizer.state[model.means]["exp_avg"].clone()
        keep, extra, clones, splits, pruned, parents = control.plan(
            model, 200, False, n, mapper.support, mapper.conflicts, return_parents=True
        )
        self.assertEqual((clones, splits, pruned), (1, 2, 3))
        self.assertTrue(keep[4] and keep[5])
        self.assertEqual(torch.where(~keep)[0].tolist(), [1, 2, 3, 6, 7])
        # A full map can replace rows while its total size stays constant.
        torch.testing.assert_close(parents, keep.new_tensor([1, 6, 1, 6, 0], dtype=torch.long))
        torch.testing.assert_close(extra["means"][:4].view(2, 2, 3).mean(0), original[[1, 6]])
        torch.testing.assert_close(extra["means"][4], original[0])
        mapper._resize(keep, extra, parents=parents, split_count=splits)
        torch.testing.assert_close(model.features_dc, torch.cat((colors[keep], colors[parents])))
        self.assertEqual(model.num_points, n)
        self.assertFalse(model.features_rest.requires_grad)
        self.assertEqual(len(mapper.support), n)
        self.assertEqual(len(control.stats), n)
        updated = mapper.optimizer.state[model.means]["exp_avg"]
        torch.testing.assert_close(updated[:-5], moment[keep])
        self.assertFalse(updated[-5:].any())
        control.stats[0, 4] = 1950
        before = model.opacities.detach().clone()
        self.assertEqual(
            control.reset(model, mapper.optimizer, 2000, False, mapper.support, mapper.conflicts), 0
        )
        self.assertGreater(
            control.reset(model, mapper.optimizer, 2001, False, mapper.support, mapper.conflicts), 0
        )
        torch.testing.assert_close(model.opacities[0], before[0])
        torch.testing.assert_close(model.opacities[1:3], before[1:3])
        self.assertTrue((model.opacities[3:].sigmoid() <= 0.40001).all())
        self.assertFalse(mapper.optimizer.state[model.opacities]["exp_avg"][-1].any())
        control.stats[:, 0:2] = 1
        _, _, clones, splits, _ = control.plan(
            model, 2010, False, n, mapper.support, mapper.conflicts
        )
        self.assertEqual(clones + splits, 0)

    def test_pruning_without_densification(self):
        mapper = OnlineMapper(keyframe_mode=True, scheduled_pruning=True)
        view = make_view(self.pose, self.intrinsics, self.batch)
        mapper.update(view, self.batch, 3)
        control, model = mapper.density, mapper.model
        n = model.num_points
        observed = control.stats[:, 1] >= 3
        self.assertGreater(int(observed.sum()), n // 50)
        with torch.no_grad():
            model.opacities.zero_()
            # Repeated depth agreement protects even low-opacity surfaces.
            mapper.support.fill_(3)
            keep, _, _, _, count = control.plan(
                model, 200, False, n, mapper.support, mapper.conflicts
            )
            self.assertTrue(keep.all())
            self.assertEqual(count, 0)
            # Repeated contradictions remove that protection, within budget.
            control.stats[observed, 1] = 3
            mapper.conflicts.fill_(4)
            keep, _, clones, splits, count = control.plan(
                model, 350, False, n, mapper.support, mapper.conflicts
            )
            self.assertEqual((clones, splits, count), (0, 0, n // 50))
            self.assertTrue(keep[~observed].all())

    def test_all_refinements(self):
        mapper = OnlineMapper(
            keyframe_mode=True,
            joint_window=True,
            adaptive_seeds=True,
            densify=True,
            raster_overlap=True,
            scheduled_pruning=True,
            near_plane=0.2,
            max_points=900,
        )
        view = make_view(self.pose, self.intrinsics, self.batch)
        with patch.object(mapper, "_resize", wraps=mapper._resize) as resize:
            stats = mapper.update(view, self.batch, 101)
        resize.assert_called_once()
        lineage = resize.call_args.kwargs
        self.assertEqual(lineage["split_count"], stats["split"])
        self.assertEqual(len(lineage["parents"]), 2 * stats["split"] + stats["cloned"])
        self.assertGreater(stats["cloned"], 0)
        self.assertLessEqual(stats["gaussians"], 900)
        self.assertEqual(stats["gaussians"], stats["added"] - stats["removed"])
        mask = mapper._visibility(view, self.batch)
        self.assertTrue(mask.any())
        mapper.frames_since_keyframe = 4
        other = self.pose.clone()
        other[0, 3] = 0.6
        stats = mapper.update(make_view(other, self.intrinsics, self.batch), self.batch, 2)
        self.assertTrue(stats["keyframe"])
        self.assertLessEqual(stats["gaussians"], 900)
        self.assertEqual(len(mapper.density.stats), stats["gaussians"])
