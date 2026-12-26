"""Dataset-free regression checks for the fixed-pose RGB-D mapper."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from gaussian_splatting_slam.metric import MetricDataset, depth_loss, render_depth
from nerfstudio.cameras.cameras import Cameras

from scene import CV_TO_GL, K, associate_depth, backproject, prepare, sensor_depth


class MetricChecks(unittest.TestCase):
    def test_held_out_surface_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory)
            indices = range(60, 160, 6)
            (dataset / "rgb.txt").write_text("".join(f"{i} rgb.png\n" for i in range(160)))
            (dataset / "depth.txt").write_text("".join(f"{i} {i}.png\n" for i in indices))
            (dataset / "groundtruth.txt").write_text(
                "".join(f"{i} 0 0 0 0 0 0 1\n" for i in indices)
            )
            self.assertTrue(
                cv2.imwrite(str(dataset / "rgb.png"), np.zeros((480, 640, 3), np.uint8))
            )
            for i in indices:
                # Only the held-out image contains a surface at two metres.
                raw = np.full((480, 640), 10000 if i == 108 else 5000, np.uint16)
                self.assertTrue(cv2.imwrite(str(dataset / f"{i}.png"), raw))
            scene = dataset / "scene"
            prepare(dataset, scene, "rgbd")
            meta = json.loads((scene / "transforms.json").read_text())
            self.assertEqual(meta["test_filenames"], ["images/108.png"])
            self.assertNotIn("images/108.png", meta["train_filenames"])
            np.testing.assert_array_equal(np.load(scene / "depth/108.npy"), 2)
            points = np.loadtxt(scene / "sparse.ply", skiprows=10)
            np.testing.assert_array_equal(points[:, 2], 1)

    def test_association(self):
        rgb = np.array([["1.0", "a"], ["1.01", "b"]])
        depth = np.array([["1.009", "second"], ["0.999", "first"]])
        self.assertEqual([p for _, p in associate_depth(rgb, depth)], ["first", "second"])
        with self.assertRaisesRegex(ValueError, "Repeated depth"):
            associate_depth(rgb, depth[:1])
        with self.assertRaisesRegex(ValueError, "20 ms"):
            associate_depth(rgb, np.array([["1.021", "late"]]))

    def test_registered_metres(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.png"
            raw = np.zeros((480, 640), dtype=np.uint16)
            raw[4, 12] = 5000
            self.assertTrue(cv2.imwrite(str(path), raw))
            depth = sensor_depth(path)
            self.assertEqual(depth[4, 12], 1)
            image = np.zeros((480, 640, 3), np.uint8)
            image[4, 12] = [10, 20, 30]
            pose = np.eye(4)
            pose[:3, 3] = [1, 2, 3]
            points = backproject(depth, image, pose)
            self.assertEqual(points.shape, (1, 6))
            np.testing.assert_allclose(K @ (points[0, :3] - pose[:3, 3]), [12, 4, 1])
            np.testing.assert_array_equal(points[0, 3:], [30, 20, 10])
            array = path.with_suffix(".npy")
            dataset = SimpleNamespace(metadata={"depth_filenames": [array]})
            frame = {"image_idx": 0, "image": image}
            np.save(array, depth.T)
            with self.assertRaisesRegex(ValueError, "registered"):
                MetricDataset.get_metadata(dataset, frame)
            np.save(array, depth)
            loaded = MetricDataset.get_metadata(dataset, frame)["depth_image"]
            self.assertEqual(loaded[4, 12, 0].item(), 1)

    def test_mask(self):
        z = torch.ones(6, 1, 1, requires_grad=True)
        target = torch.tensor([2, 0, -1, float("nan"), float("inf"), 3]).view_as(z)
        alpha = torch.ones_like(z)
        alpha[-1] = 0.09
        loss = depth_loss(z, target, alpha)
        self.assertEqual(loss.item(), 1)
        loss.backward()
        self.assertEqual(z.grad.flatten().tolist(), [-1, 0, 0, 0, 0, 0])
        self.assertEqual(depth_loss(z, target, alpha * 0).item(), 0)

    def test_depth_only_gradient(self):
        pose = torch.tensor(CV_TO_GL[None, :3], dtype=torch.float32)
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
