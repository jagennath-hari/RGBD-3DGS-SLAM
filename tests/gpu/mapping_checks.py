"""Dataset-free regression checks for incremental RGB-D mapping."""

import io
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from gaussian_splatting_slam.metric import depth_loss, render_depth
from gaussian_splatting_slam.online import OnlineMapper, candidates, observation_masks, resize_map
from gaussian_splatting_slam.raster_tracking import FrozenMap, _PoseTransform, track
from gsplat._torch_impl import quat_to_rotmat
from nerfstudio.cameras.cameras import Cameras

from scene import MapTracker, make_view
from stream import HEIGHT, WIDTH, finish, read_frame, write_frame


class MetricChecks(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(42).integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
        self.depth = np.full((HEIGHT, WIDTH), 2, dtype=np.float32)

        self.intrinsics = (500.0, 510.0, 320.0, 240.0)
        self.pose = torch.eye(4, device="cuda")
        self.batch = dict(
            image=torch.from_numpy(self.rgb).cuda(),
            depth_image=torch.from_numpy(self.depth).cuda()[..., None],
        )

    def test_sparse_reference_view(self):
        # Only one Gaussian hits the last tile. All other pixels must stay empty.
        camera = make_view(self.pose, self.intrinsics, self.batch)
        xyz = self.pose.new_tensor([[(632 - 320) * 2 / 500, (472 - 240) * 2 / 510, 2]])
        depth, alpha = render_depth(
            camera,
            xyz,
            torch.full_like(xyz, 0.004),
            xyz.new_tensor([[1, 0, 0, 0]]),
            xyz.new_tensor([[0.9]]),
        )
        self.assertGreater(alpha[472, 632].item(), 0.5)
        self.assertAlmostEqual(depth[472, 632].item(), 2.0, places=4)
        self.assertEqual(alpha[:464].count_nonzero().item(), 0)
        self.assertEqual(alpha[:, :624].count_nonzero().item(), 0)

    def test_stream(self):
        pipe = io.BytesIO()
        self.depth[0, 0] = np.nan
        write_frame(pipe, 1.0, self.rgb, self.depth, 100, 200, self.intrinsics, 50)
        finish(pipe)
        pipe.seek(0)
        stamp, rgb, depth, peak, used, intrinsics, elapsed = read_frame(pipe)
        self.assertEqual(intrinsics, self.intrinsics)
        self.assertEqual(elapsed, 50)
        self.assertIsNone(read_frame(pipe))
        self.assertEqual((stamp, peak, used), (1, 100, 200))
        np.testing.assert_array_equal(rgb, self.rgb)
        self.assertEqual(depth[0, 0], 0)
        self.assertEqual(depth[1, 1], 2)
        with self.assertRaises(EOFError):
            read_frame(pipe)

    def test_observation_masks(self):
        camera = make_view(self.pose, self.intrinsics, self.batch)
        xyz = self.pose.new_tensor([[0, 0, 2], [0, 0, 1], [0, 0, 3], [5, 0, 1], [0, 0, -1]])
        support, conflict = observation_masks(xyz, camera, self.batch)
        self.assertEqual(support.tolist(), [True, False, False, False, False])
        self.assertEqual(conflict.tolist(), [False, True, False, False, False])

    def test_backprojection_and_visibility(self):
        camera, batch = make_view(self.pose, self.intrinsics, self.batch), self.batch.copy()
        points, colors, _ = candidates(camera, batch)
        np.testing.assert_allclose(
            np.array([[500, 0, 320], [0, 510, 240], [0, 0, 1]]) @ points[0].cpu().numpy(),
            [9, 9, 2],
            atol=1e-4,
        )
        np.testing.assert_array_equal(colors[0].cpu().numpy(), self.rgb[4, 4])
        rendered = dict(
            depth=batch["depth_image"], accumulation=torch.ones_like(batch["depth_image"])
        )
        self.assertEqual(len(candidates(camera, batch, rendered)[0]), 0)
        rendered["accumulation"][4, 4] = 0
        self.assertEqual(len(candidates(camera, batch, rendered)[0]), 1)

    def test_seed_spacing(self):
        camera = make_view(self.pose, self.intrinsics, self.batch)
        with self.assertRaisesRegex(ValueError, "spacing"):
            OnlineMapper(seed_spacing=0)
        for spacing in (6, 8):
            mapper = OnlineMapper(keyframe_mode=True, joint_window=True, seed_spacing=spacing)
            added, removed = mapper.extend(camera, self.batch)
            expected = self.batch["image"][spacing // 2 :: spacing, spacing // 2 :: spacing]
            self.assertEqual(added, expected.numel() // 3)
            self.assertEqual(removed, 0)
            self.assertEqual(mapper.model.num_points, added)

    def test_keyframe_motion_prior(self):
        for prior in ("last", None):
            tracker = MapTracker(10, keyframe_mode=True, motion_prior=prior)
            poses = []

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
                self.assertEqual(near_plane, 0.01)
                self.assertFalse(stable_projection)
                poses.append(initial.clone())
                result = initial.clone()
                result[0, 3] += 0.1
                return result, {}

            with patch("scene.track_keyframe_rgbd", side_effect=solve):
                for stamp in range(3):
                    tracker.update(None, stamp, self.intrinsics, self.batch)
            self.assertEqual(len(poses), 2)
            torch.testing.assert_close(poses[0], self.pose)
            self.assertAlmostEqual(poses[1][0, 3].item(), 0.18 if prior else 0.1)
            self.assertAlmostEqual(tracker.previous[0, 3].item(), 0.1)
            self.assertAlmostEqual(tracker.pose[0, 3].item(), 0.28 if prior else 0.2)

    def test_rigid_prediction(self):
        tracker = MapTracker(1)
        tracker.previous = self.pose.clone()
        tracker.pose = self.pose.clone()
        tracker.pose[:3, 3] = self.pose.new_tensor([0.9, -1.7, 2.8])
        tracker.pose[:2, :2] = self.pose.new_tensor([[0.8, -0.6], [0.6, 0.8]])
        expected_translation = tracker.pose[:3, 3] + 0.8 * (
            tracker.pose[:3, :3] @ tracker.pose[:3, 3]
        )
        # Isolate the motion predictor by returning the initial estimate unchanged.
        with patch("scene.track", side_effect=lambda model, pose, k, batch, n: (pose, {})):
            tracker.update(None, 1.0, self.intrinsics, self.batch)
            torch.testing.assert_close(tracker.pose[:3, 3], expected_translation)
            for stamp in range(2, 32):
                tracker.update(None, stamp, self.intrinsics, self.batch)
                self.assertTrue(torch.equal(tracker.pose[3], self.pose[3]))
                rotation = tracker.pose[:3, :3]
                torch.testing.assert_close(rotation.T @ rotation, self.pose[:3, :3])

    def test_raster_tracking(self):
        self.check_pose(tilted=True)

    def test_pose_transform_against_autograd(self):
        # A nonzero update exercises the rotation parameterization away from identity.
        generator = torch.Generator(device="cuda").manual_seed(37)

        def sample(cols):
            return torch.randn((513, cols), generator=generator, device="cuda")

        means = sample(3)
        quats = torch.nn.functional.normalize(sample(4))
        delta = self.pose.new_tensor([0.12, -0.08, 0.05, -0.07, 0.02, 0.13], requires_grad=True)
        xyz, rotated = _PoseTransform.apply(means, quats, delta)
        q = torch.nn.functional.normalize(torch.cat((delta.new_ones(1), delta[:3] / 2)), dim=0)
        expected_xyz = means @ quat_to_rotmat(q[None])[0].T + delta[3:]
        a, b = q[:1], q[1:].expand_as(quats[:, 1:])
        c, d = quats[:, :1], quats[:, 1:]
        expected_rotated = torch.cat(
            (a * c - (b * d).sum(1, keepdim=True), a * d + c * b + torch.cross(b, d, dim=1)), 1
        )
        torch.testing.assert_close(xyz, expected_xyz)
        torch.testing.assert_close(rotated, expected_rotated)
        grads = sample(3), sample(4)
        actual = torch.autograd.grad((xyz, rotated), delta, grads)[0]
        reference = torch.autograd.grad((expected_xyz, expected_rotated), delta, grads)[0]
        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-5)

    def test_coplanar_tracking(self):
        self.check_pose(tilted=False)

    def test_six_axis_raster_gradient(self):
        # Two overlapping, anisotropic splats at distinct depths. Sample an
        # interior patch so neither sort order nor visibility changes under
        # the small central-difference perturbations.
        model = SimpleNamespace(
            means=self.pose.new_tensor([[0.08, 0.05, 2.0], [-0.05, -0.03, 2.5]]),
            scales=self.pose.new_tensor([[0.18, 0.12, 0.10], [0.19, 0.15, 0.11]]).log(),
            quats=self.pose.new_tensor([[0.96, 0, 0, 0.28], [1, 0, 0, 0]]),
            opacities=self.pose.new_zeros(2, 1),
            features_dc=self.pose.new_tensor([[1.4, -1, -1], [-1.4, -1, 1]]),
            features_rest=self.pose.new_zeros(2, 15, 3),
            config=SimpleNamespace(sh_degree_interval=1, sh_degree=0),
            step=0,
        )
        scene = FrozenMap(model, self.pose, (48, 48, 16, 16), 32, 32, downsample=1)

        def objective(delta):
            rgb, z, alpha = scene.render(delta)
            patch = (slice(15, 19), slice(16, 20))
            return (0.7 * rgb[patch][..., 0] + 0.2 * z[patch] + 0.13 * alpha[patch]).mean()

        delta = self.pose.new_zeros(6, requires_grad=True)
        gradient = torch.autograd.grad(objective(delta), delta)[0]
        h = 5e-4
        with torch.no_grad():
            offsets = torch.eye(6, device=delta.device) * h
            numeric = torch.stack([(objective(d) - objective(-d)) / (2 * h) for d in offsets])
        torch.testing.assert_close(gradient, numeric, rtol=0.02, atol=0.002)

    def test_depth_drives_forward_motion(self):
        # A black, frontoparallel plane provides no RGB cue for forward motion.
        self.batch["image"].zero_()
        mapper = OnlineMapper()
        mapper.extend(make_view(self.pose, self.intrinsics, self.batch), self.batch)
        model = mapper.model
        with torch.no_grad():
            model.opacities.zero_()
            # Clamp the rendered color to exact zero, avoiding exposure updates
            # from roundoff in the RGB to spherical harmonics conversion.
            model.features_dc.fill_(-2)
        scene = FrozenMap(model, self.pose, self.intrinsics, HEIGHT, WIDTH)
        delta = self.pose.new_zeros(6, requires_grad=True)
        _, depth, alpha = scene.render(delta)
        distance = 0.012
        self.batch["depth_image"].sub_(distance)
        valid = alpha.detach() > 0.5
        self.assertTrue(valid.any())
        residual = depth[valid] - (2.0 - distance)
        gradient = torch.autograd.grad(residual.abs().mean(), delta)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        # The optimizer moves the splats toward the camera. The recovered
        # camera-to-world transform must move in the opposite direction.
        self.assertGreater(gradient[5].item(), 0)
        pose, stats = track(model, self.pose, self.intrinsics, self.batch, 12)
        self.assertLess(stats["tracking_loss"], stats["tracking_initial"])
        self.assertAlmostEqual(pose[2, 3].item(), distance, delta=distance / 2)

    def check_pose(self, tilted):
        tracker = MapTracker(40)
        camera, _ = tracker.update(None, 1.0, self.intrinsics, self.batch)
        torch.testing.assert_close(tracker.pose, self.pose)
        with self.assertRaisesRegex(ValueError, "timestamps"):
            tracker.update(None, 1.0, self.intrinsics, self.batch)

        # Two textured depth layers constrain both rotation and translation.
        self.batch["depth_image"][:, WIDTH // 2 :] = 3.5
        # Tilt both surfaces. Exact depth ties change front-to-back compositing
        # order discontinuously under infinitesimal camera rotation.
        if tilted:
            self.batch["depth_image"] += torch.linspace(0, 0.4, WIDTH, device="cuda")[None, :, None]
            self.batch["depth_image"] += torch.linspace(0, 0.1, HEIGHT, device="cuda")[
                :, None, None
            ]
        mapper = OnlineMapper()
        mapper.extend(camera, self.batch)
        model = mapper.model
        with torch.no_grad():
            model.opacities.fill_(0)
            model.scales[:, 1] -= 0.3
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        # Construct an independent camera pose, then render its RGB-D observation.
        known = self.pose.clone()
        angle = 0.006
        known[:2, :2] = self.pose.new_tensor(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        known[:3, 3] = self.pose.new_tensor([0.009, -0.005, 0.006])
        target = FrozenMap(model, known, self.intrinsics, HEIGHT, WIDTH)
        rgb, depth, _ = target.render(self.pose.new_zeros(6))

        def full_size(tensor):
            return tensor.repeat_interleave(2, 0).repeat_interleave(2, 1)

        sample = dict(
            image=full_size(rgb.clamp(0, 1) * 255).byte(), depth_image=full_size(depth)[..., None]
        )
        scene = FrozenMap(model, self.pose, self.intrinsics, HEIGHT, WIDTH)
        delta = self.pose.new_zeros(6, requires_grad=True)
        rendered, z, _ = scene.render(delta)
        # The combined objective could hide a disconnected RGB branch.
        photo = (rendered - rgb).abs().mean()
        photo_grad = torch.autograd.grad(photo, delta, retain_graph=True)[0]
        self.assertTrue(torch.isfinite(photo_grad).all())
        self.assertGreater(photo_grad[:3].norm().item(), 0)
        self.assertGreater(photo_grad[3:].norm().item(), 0)
        (photo + 0.2 * (z - depth).abs().mean()).backward()
        self.assertTrue(torch.isfinite(delta.grad).all())
        self.assertGreater(delta.grad[:3].norm().item(), 0)
        self.assertGreater(delta.grad[3:].norm().item(), 0)
        pose, stats = track(model, self.pose, self.intrinsics, sample, 40)
        self.assertLess(stats["tracking_loss"], stats["tracking_initial"] * 0.5)
        for axis in (slice(0, 3), 3):
            self.assertLess(
                (pose[:3, axis] - known[:3, axis]).norm().item(),
                (self.pose[:3, axis] - known[:3, axis]).norm().item(),
            )
        for name, p in model.named_parameters():
            self.assertIsNone(p.grad)
            torch.testing.assert_close(p, before[name])

    def test_prune_only_after_repeated_contradictions(self):
        mapper = OnlineMapper()
        camera = make_view(self.pose, self.intrinsics, self.batch)
        mapper.extend(camera, self.batch)
        with torch.no_grad():
            mapper.model.opacities.fill_(1)
        # Farther predictions contradict only the left half of this plane.
        self.batch["depth_image"][:, : WIDTH // 2] = 4
        for expected in [0, 0, 2400]:
            mapper.extend(camera, self.batch)
            self.assertEqual(mapper.unsupported_pruned, expected)
            self.assertEqual(len(mapper.support), mapper.model.num_points)
            self.assertEqual(len(mapper.conflicts), mapper.model.num_points)

    def test_adam_preserves_survivors(self):
        model = torch.nn.Module()
        old = model.means = torch.nn.Parameter(torch.arange(9.0).reshape(3, 3))
        optimizer = torch.optim.Adam([dict(params=[old], name="means")])
        old.square().sum().backward()
        optimizer.step()
        previous = optimizer.state[old].copy()
        resize_map(model, optimizer, torch.tensor([True, False, True]), {"means": torch.ones(1, 3)})
        self.assertIs(optimizer.param_groups[0]["params"][0], model.means)
        self.assertNotIn(old, optimizer.state)
        for key in ("exp_avg", "exp_avg_sq"):
            current = optimizer.state[model.means][key]
            torch.testing.assert_close(current[:2], previous[key][[0, 2]])
            self.assertFalse(current[2].any())

    def test_incremental_mapping(self):
        mapper = OnlineMapper(window=2, max_points=5000)
        for i in range(3):
            camera, batch = make_view(self.pose, self.intrinsics, self.batch), self.batch.copy()
            if i == 2:
                # Simulate a newly visible surface at half the distance.
                batch["depth_image"] = batch["depth_image"] * 0.5
            stats = mapper.update(camera, batch, 2)
            if i == 2:
                self.assertGreater(stats["added"], 0)
                self.assertGreater(stats["removed"], 0)
            if i == 0:
                first = camera
                model = mapper.model
            self.assertIs(mapper.model, model)
            self.assertLessEqual(stats["gaussians"], 5000)
            self.assertEqual(stats["step"], 2 * (i + 1))
            self.assertGreater(stats["weighted_depth_loss"], 0)
        self.assertEqual(len(mapper.window), 2)
        self.assertIsNot(mapper.window[0][0], first)
        mapper.model.config.depth_loss_weight = 0
        with self.assertRaisesRegex(ValueError, "positive depth"):
            mapper.update(camera, batch, 1)

    def test_mask(self):
        z = torch.ones(6, 1, 1, requires_grad=True)
        target = torch.tensor([2, 0, -1, float("nan"), float("inf"), 3]).view_as(z)
        alpha = torch.ones_like(z)
        alpha[-1] = 0.09
        loss = depth_loss(z, target, alpha)
        self.assertEqual(loss.item(), 1)
        loss.backward()
        self.assertEqual(z.grad.flatten().tolist(), [-1, 0, 0, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "No valid depth"):
            depth_loss(z, target, alpha * 0)

    def test_depth_only_gradient(self):
        pose = torch.tensor(np.diag([1, -1, -1, 1])[None, :3], dtype=torch.float32)
        pose[0, 2, 3] = 1
        camera = Cameras(
            camera_to_worlds=pose, fx=16.0, fy=16.0, cx=16.0, cy=16.0, width=32, height=32
        ).to("cuda")
        means = torch.tensor([[-0.1, 0.0, 3.0], [0.1, 0.0, 3.0]], device="cuda", requires_grad=True)

        def render(points):
            return render_depth(
                camera,
                points,
                torch.full_like(points, 0.2),
                points.new_tensor([[1, 0, 0, 0]]).repeat(len(points), 1),
                points.new_full((len(points), 1), 0.8),
            )

        depth, alpha = render(means)
        visible = alpha >= 0.1
        self.assertTrue(visible.any())
        torch.testing.assert_close(depth[visible], torch.full_like(depth[visible], 2))
        loss = depth_loss(depth, torch.full_like(depth, 1.5), alpha)
        loss.backward()
        self.assertTrue(torch.isfinite(means.grad).all())
        self.assertGreater(means.grad[:, 2].sum().item(), 0)
        for points in (means[:0], -means):
            depth, alpha = render(points)
            self.assertFalse(depth.any() or alpha.any())


class RendererTests(unittest.TestCase):
    def test_renderer(self):
        from gsplat.project_gaussians import project_gaussians
        from gsplat.rasterize import rasterize_gaussians
        from nerfstudio.models.splatfacto import projection_matrix

        means = torch.tensor([[0.1, 0.2, 2.0]], device="cuda", requires_grad=True)
        projected = project_gaussians(
            means,
            torch.full_like(means, 0.1),
            1,
            means.new_tensor([[1, 0, 0, 0]]),
            torch.eye(4, device="cuda")[:3],
            projection_matrix(0.001, 1000, math.pi / 2, math.pi / 2, "cuda"),
            16.0,
            16.0,
            16.0,
            16.0,
            32,
            32,
            (2, 2, 1),
        )
        rgb = rasterize_gaussians(
            *projected[:5],
            torch.ones_like(means),
            means.new_tensor([[0.8]]),
            32,
            32,
            background=means.new_zeros(3),
        )
        rgb.sum().backward()
        if not torch.isfinite(rgb).all() or rgb.max() <= 0:
            raise RuntimeError("gsplat produced an invalid image")
        if means.grad is None or not torch.isfinite(means.grad).all() or means.grad.norm() == 0:
            raise RuntimeError("Expected finite, nonzero gradients for Gaussian positions")
