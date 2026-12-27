"""Check geometry and live scene updates without a GPU or open browser."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/viewer"))
from gaussian_viewer import Dashboard, depth_colors, gaussians


class ViewerTests(unittest.TestCase):
    def setUp(self):
        # Local variances (1, 4, 9) with a 90 degree rotation about optical Z.
        q = np.sqrt(0.5)
        self.rows = np.array([[1, 2, 3, 1, 2, 3, q, 0, 0, q, 0.2, 0.4, 0.6, 0.8]], np.float32)

    def test_display_covariance(self):
        original = self.rows.copy()
        result = gaussians(self.rows)
        np.testing.assert_array_equal(result["centers"], [[1, 3, -2]])
        np.testing.assert_allclose(result["covariances"][0], np.diag([4, 9, 1]), atol=1e-6)
        np.testing.assert_array_equal(result["rgbs"], self.rows[:, 10:13])
        np.testing.assert_array_equal(result["opacities"], self.rows[:, 13:])
        np.testing.assert_array_equal(self.rows, original)

    def test_depth_scale(self):
        colors = depth_colors(np.array([[0, -1, np.nan, 1, 5, 6]]))[0]
        self.assertFalse(colors[:3].any())
        self.assertTrue(colors[3].any())
        np.testing.assert_array_equal(colors[4], colors[5])

    def test_growing_map_and_free_orbit(self):
        server = MagicMock()
        client = MagicMock()
        server.get_clients.return_value = {1: client}
        view = Dashboard(server, None)
        view.follow.value = False
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        depth = np.ones(rgb.shape[:2])
        frame = dict(
            splats=self.rows,
            pose=np.eye(4),
            intrinsics=[600, 600, 320, 240],
            rgb=rgb,
            depth=depth,
            rendered=rgb,
            rendered_depth=depth,
            frame=1,
            total=3,
            fps=3,
            loss=0,
            depth_loss=0,
        )
        view.update(frame)
        client.camera.position = [4, 5, 6]
        frame.update(splats=np.repeat(self.rows, 3, axis=0), frame=2)
        frame["pose"][:3, 3] = [1, 2, 3]
        view.update(frame)
        self.assertEqual(client.camera.position, [4, 5, 6])
        server.scene.add_gaussian_splats.assert_called_once()
        self.assertEqual(view.map.set_gaussians.call_args.kwargs["centers"].shape, (3, 3))
        view.follow.value = True
        frame.update(splats=self.rows, frame=3)
        view.update(frame)
        np.testing.assert_allclose(client.camera.position, [1, 3, -2])
        np.testing.assert_allclose(client.camera.look_at, [1, 4, -2])
        self.assertEqual(view.map.set_gaussians.call_args.kwargs["centers"].shape, (1, 3))
        self.assertEqual(len(view.paths[0]), 3)
        self.assertEqual(len(view.paths[1]), 0)
