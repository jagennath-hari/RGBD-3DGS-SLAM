"""Dataset-free regression checks for incremental RGB-D mapping."""

import io
import unittest

import numpy as np
import torch
from gaussian_splatting_slam.metric import depth_loss, render_depth
from gaussian_splatting_slam.online import OnlineMapper, candidates, resize_map
from nerfstudio.cameras.cameras import Cameras

from scene import Odometry, make_view
from stream import HEIGHT, K, WIDTH, read_frame, write_frame


class MetricChecks(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(42).integers(0, 256, (HEIGHT, WIDTH, 3), np.uint8)
        self.depth = np.full((HEIGHT, WIDTH), 2, dtype=np.float32)

    def test_stream(self):
        pipe = io.BytesIO()
        self.depth[0, 0] = np.nan
        write_frame(pipe, 1.0, self.rgb, self.depth, 100, 200)
        pipe.seek(0)
        stamp, rgb, depth, peak, used = read_frame(pipe)
        self.assertEqual((stamp, peak, used), (1, 100, 200))
        np.testing.assert_array_equal(rgb, self.rgb)
        self.assertEqual(depth[0, 0], 0)
        self.assertEqual(depth[1, 1], 2)
        with self.assertRaises(EOFError):
            read_frame(pipe)

    def test_odometry(self):
        odom = Odometry()
        pose, _ = odom.update(1, self.rgb, self.depth)
        np.testing.assert_array_equal(pose, np.eye(4))
        shifted = np.roll(self.rgb, 6, axis=1)
        pose, count = odom.update(2, shifted, self.depth)
        self.assertGreater(count, 25)
        # A 6-pixel shift to the right at 2 m implies leftward camera translation.
        np.testing.assert_allclose(pose[:3, 3], [-12 / K[0, 0], 0, 0], atol=0.002)
        with self.assertRaisesRegex(ValueError, "timestamps"):
            odom.update(2, shifted, self.depth)
        with self.assertRaisesRegex(ValueError, "corners"):
            blank = np.zeros_like(self.rgb)
            odom = Odometry()
            odom.update(1, blank, self.depth)
            odom.update(2, blank, self.depth)

    def test_backprojection_and_visibility(self):
        camera, batch = make_view(np.eye(4), self.rgb, self.depth)
        points, colors, _ = candidates(camera, batch)
        np.testing.assert_allclose(K @ points[0].cpu().numpy(), [8, 8, 2], atol=1e-4)
        np.testing.assert_array_equal(colors[0].cpu().numpy(), self.rgb[4, 4])
        rendered = dict(
            depth=batch["depth_image"], accumulation=torch.ones_like(batch["depth_image"])
        )
        self.assertEqual(len(candidates(camera, batch, rendered)[0]), 0)
        rendered["accumulation"][4, 4] = 0
        self.assertEqual(len(candidates(camera, batch, rendered)[0]), 1)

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
            camera, batch = make_view(np.eye(4), self.rgb, self.depth)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
