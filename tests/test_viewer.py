"""Check geometry and live scene updates without a GPU or open browser."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/viewer"))
from gaussian_viewer import Dashboard, NotebookViewer, depth_colors, gaussians, region_colors
from notebook_preview import NotebookPreview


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

    def test_region_colors_are_stable_and_do_not_replace_rgb(self):
        ids = np.array([12, 0, 12, 13], dtype=np.int32)
        palette = region_colors(ids)
        np.testing.assert_array_equal(palette[0], palette[2])
        np.testing.assert_allclose(palette[1], 0.32)
        self.assertFalse(np.allclose(palette[0], palette[3]))
        view = Dashboard(MagicMock(), None)
        splats = gaussians(self.rows)
        view.regions.value = True
        view.render_map(splats, ids[:1])
        args = view.server.scene.add_gaussian_splats.call_args.kwargs
        np.testing.assert_array_equal(args["rgbs"], palette[:1])
        view.regions.value = False
        view.render_map(splats, ids[:1])
        np.testing.assert_array_equal(
            view.map.set_gaussians.call_args.kwargs["rgbs"], self.rows[:, 10:13]
        )

    def test_depth_scale(self):
        colors = depth_colors(np.array([[0, -1, np.nan, 1, 5, 6]]))[0]
        self.assertFalse(colors[:3].any())
        self.assertTrue(colors[3].any())
        np.testing.assert_array_equal(colors[4], colors[5])

    def test_inline_preview_uses_latest_camera_views_once(self):
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        depth = np.ones(rgb.shape[:2])
        pose = np.eye(4)
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp) / "preview.npz"
            preview = NotebookPreview(snapshot)
            for frame in (1, 10, 613):
                pose[0, 3] = frame / 1000
                np.savez(
                    snapshot,
                    frame=frame,
                    total=613,
                    pose=pose,
                    gaussians=100,
                    rgb=rgb,
                    rendered=rgb + 80,
                    depth=depth,
                    rendered_depth=2 * depth,
                    loss=0.01,
                    depth_loss=0.002,
                    fps=3.1,
                )
                panel = preview.read()
                self.assertIsNone(preview.read())
                self.assertEqual(panel.getpixel((100, 100)), (0, 0, 0))
                self.assertEqual(panel.getpixel((400, 100)), (80, 80, 80))
                self.assertNotEqual(panel.getpixel((100, 400)), panel.getpixel((400, 400)))
            np.testing.assert_allclose(np.array(preview.path)[:, 0], [0.001, 0.01, 0.613])
            with np.load(snapshot) as data:
                final = dict(data)
            poses = np.tile(np.eye(4), (613, 1, 1))
            poses[:, 0, 3] = np.linspace(0, 1, 613)
            np.savez(snapshot, **final, final_poses=poses)
            self.assertIsNotNone(preview.read())
            self.assertIsNone(preview.read())
            np.testing.assert_allclose(preview.path, poses[:, :3, 3])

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
        view.update(frame)
        self.assertEqual(len(view.paths[0]), 3)
        # A deferred solve replaces all sampled positions at the same final frame.
        corrected = np.tile(np.eye(4), (3, 1, 1))
        corrected[:, 0, 3] = [0, 0.3, 0.8]
        view.reference = MagicMock()
        view.reference.position.side_effect = lambda t, pose: np.array([t, 0, 0])
        frame.update(pose=corrected[-1], final_poses=corrected, final_stamps=[0.0, 0.1, 0.2])
        view.update(frame)
        np.testing.assert_allclose(view.paths[0], corrected[:, :3, 3])
        np.testing.assert_allclose(np.array(view.paths[1])[:, 0], frame["final_stamps"])
        np.testing.assert_allclose(client.camera.position, [0.8, 0, 0])

    def test_notebook_finishes_on_last_snapshot_and_downloads_only_to_requester(self):
        server = MagicMock()
        buttons = {}
        server.gui.add_markdown.side_effect = lambda content: MagicMock(content=content)
        server.gui.add_button.side_effect = lambda label, **kw: buttons.setdefault(
            label, MagicMock()
        )
        rgb = np.zeros((12, 16, 3), dtype=np.uint8)
        depth = np.ones(rgb.shape[:2])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            snapshot = directory / "current.npz"
            viewer = NotebookViewer(server, snapshot)
            self.addCleanup(viewer.stop)
            for frame in (1, 613):
                np.savez(
                    directory / "next.npz",
                    frame=frame,
                    total=613,
                    pose=np.eye(4),
                    splats=self.rows,
                    intrinsics=[30, 30, 16, 12],
                    rgb=rgb,
                    rendered=rgb,
                    depth=depth,
                    rendered_depth=depth,
                    loss=0,
                    depth_loss=0,
                    fps=1,
                )
                (directory / "next.npz").replace(snapshot)
            for name in ("report.json", "gaussians.ply", "regions.npz", "other.txt"):
                (directory / name).write_text(name)
            viewer.finish(directory)
            self.assertFalse(viewer.reader.is_alive())
            self.assertIn("613 / 613", viewer.dashboard.status.content)
            self.assertIsNone(viewer.dashboard.reference)
            server.stop.assert_not_called()
            for name in ("report.json", "gaussians.ply", "regions.npz"):
                event = MagicMock()
                callback = buttons[f"Download {name}"].on_click.call_args.args[0]
                callback(event)
                event.client.send_file_download.assert_called_once_with(
                    name, name.encode(), save_immediately=True
                )
            self.assertNotIn("Download other.txt", buttons)
            server.send_file_download.assert_not_called()

    def test_notebook_stops_before_first_frame(self):
        server = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            viewer = NotebookViewer(server, Path(tmp) / "current.npz")
            viewer.finish(tmp)
            self.assertIn("No 3D snapshot", viewer.dashboard.status.content)
            server.gui.add_button.assert_called_once_with("Reset orbit")
            viewer.stop()
            server.stop.assert_called_once()
