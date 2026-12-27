"""CPU tests of exact interrupted-replay coverage and unavailable offline scores."""

from contextlib import contextmanager
import io
import json
import signal
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

export = runpy.run_path(str(Path(__file__).with_name("export-splatslam.py")))
trajectory = export["trajectory"]
geometry = export["module"]("evaluate-splatslam-geometry")


# No renderer is needed to validate RGB timestamps or exercise report generation.
@contextmanager
def no_grad():
    yield


torch = SimpleNamespace(no_grad=no_grad)
with patch.dict(
    sys.modules,
    {
        "torch": torch,
        "gaussian_splatting_slam.online": SimpleNamespace(OnlineMapper=None),
        "scene": SimpleNamespace(make_view=None),
    },
):
    images = export["module"]("evaluate-splatslam-images")


class InterruptedEvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.index = self.folder / "rgb.txt"
        self.index.write_text("# first frame\n0 rgb/a.png\n1 rgb/b.png\n2 rgb/c.png\n3 rgb/d.png\n")
        self.gt = self.folder / "groundtruth.txt"
        self.gt.write_text("0 0 0 0 0 0 0 1\n1 1 0 0 0 0 0 1\n2 0 1 0 0 0 0 1\n")
        self.report = dict(interrupted=True, start=0, stride=1, frames=1, mapping_seconds=1.0)
        self.rows = [dict(index=0, timestamp=0.0, world_from_cv=np.eye(4).tolist())]

    def test_rgb_index_only_accepts_an_exact_prefix_after_interruption(self):
        read = images["rgb_index"]
        self.assertEqual(len(read(self.folder, self.rows, self.report)), 4)
        for change in ({"start": 1}, {"stride": 2}, {"interrupted": False}, {"interrupted": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                read(self.folder, self.rows, self.report | change)
        with self.assertRaises(ValueError):
            read(self.folder, self.rows, dict(frames=1))
        with self.assertRaises(ValueError):
            read(self.folder, [{"timestamp": 1}], self.report)
        with self.assertRaises(ValueError):
            read(self.folder, self.rows + [{"timestamp": 2}], self.report | {"frames": 2})
        self.index.write_text("0 rgb/a.png\n0 rgb/b.png\n")
        with self.assertRaises(ValueError):
            read(self.folder, self.rows, self.report)

    def test_depth_does_not_pair_outside_processed_interval(self):
        rgb = np.array([0.1, 0.2, 0.3])
        depth = np.array([0.095, 0.2, 0.305])
        i, d = geometry["match_depth"](rgb, depth, interrupted=True)
        np.testing.assert_equal(i, [1])
        np.testing.assert_equal(d, [1])
        i, _ = geometry["match_depth"](rgb, depth)
        np.testing.assert_equal(i, [0, 1, 2])

    def test_single_pose_trajectory_action(self):
        (self.folder / "trajectory.jsonl").write_text(json.dumps(self.rows[0]))
        (self.folder / "metrics.json").write_text(json.dumps(self.report))
        scores, arrays = trajectory["evaluate"](self.folder, self.gt)
        self.assertEqual(scores["total_frames"], 4)
        self.assertFalse(arrays)
        self.assertIn("three matched", scores["skipped"]["trajectory"])
        self.index.write_text("1 rgb/a.png\n")
        with self.assertRaisesRegex(ValueError, "RGB mismatch"):
            trajectory["evaluate"](self.folder, self.gt)

    def test_geometry_only_skips_insufficient_support_on_interruption(self):
        def load(*_):
            return None, self.rows, range(4), None, self.report, None

        api = dict(load_map=load, audit=images["audit"])
        score = geometry["evaluate"]
        error = geometry["InsufficientSupport"]("No covered sensor pixels")
        with (
            patch.object(runpy, "run_path", return_value=api),
            patch.dict(
                score.__globals__, {"score_geometry": unittest.mock.Mock(side_effect=error)}
            ),
        ):
            result = score(self.folder, self.folder, 1)
            self.assertEqual(result["skipped"]["geometry"], str(error))
            self.assertEqual(result["frame_coverage"], 0.25)
            self.report["interrupted"] = False
            with self.assertRaisesRegex(ValueError, "No covered sensor pixels"):
                score(self.folder, self.folder, 1)

    def score(self, centers, *, interrupted=True, geometry_result=None):
        n = len(centers)
        poses = np.array([np.eye(4)] * n)
        poses[:, :3, 3] = centers
        paths = dict.fromkeys(("online", "final"), (np.arange(n), np.arange(n, dtype=float), poses))
        report = self.report | {"frames": n, "interrupted": interrupted}
        real_module = export["module"]

        def get_module(name):
            if name == "evaluate-splatslam-images":
                return {
                    "evaluate": lambda *_, **kw: {
                        "frames": n,
                        "total_frames": 4,
                        "mean": {"psnr_db": 19.0},
                    }
                }
            if name == "evaluate-splatslam-geometry":
                return {"evaluate": lambda *_, **kw: geometry_result}
            return real_module(name)

        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch.dict(
                export["evaluate"].__globals__, {"module": get_module, "plot": lambda *_: None}
            ),
        ):
            text = export["evaluate"](self.folder, self.folder, self.folder, report, paths, 1)
        return json.loads(text)

    def test_short_and_collinear_tracks_keep_images(self):
        for centers in ([[0, 0, 0]], [[0, 0, 0], [1, 0, 0], [2, 0, 0]]):
            result = self.score(centers)
            self.assertTrue(result["interrupted"] and result["partial"])
            self.assertEqual(result["frame_coverage"], len(centers) / 4)
            self.assertEqual(result["images"]["mean"]["psnr_db"], 19.0)
            self.assertIsNone(result["trajectory"])
            self.assertIsNone(result["geometry"])
            self.assertEqual(set(result["skipped"]), {"trajectory", "geometry"})
        with self.assertRaisesRegex(ValueError, "non-collinear"):
            self.score([[0, 0, 0], [1, 0, 0], [2, 0, 0]], interrupted=False)

    def test_aligned_prefix_retains_pose_scores_when_geometry_is_unavailable(self):
        centers = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        result = self.score(centers)
        self.assertAlmostEqual(result["trajectory"]["final"]["ate_m"]["rmse"], 0)
        self.assertEqual(result["skipped"], {"geometry": "No reference depth"})
        (self.folder / "depth.txt").touch()
        reason = {"geometry": "No multi-view surface support"}
        result = self.score(centers, geometry_result={"skipped": reason})
        self.assertEqual(result["skipped"], reason)
        self.assertIsNone(result["geometry"])
        result = self.score(centers, geometry_result={"evaluated": 3})
        self.assertEqual(result["geometry"]["evaluated"], 3)
        self.assertNotIn("skipped", result)

    def test_malformed_reference_is_not_silenced(self):
        self.gt.write_text("0 1 2\n")
        with self.assertRaisesRegex(ValueError, "eight columns"):
            self.score([[0, 0, 0]])
        self.gt.unlink()
        result = self.score([[0, 0, 0]])
        self.assertEqual(result["skipped"]["trajectory"], "No reference trajectory")

    def test_signal_before_first_view_keeps_export_and_distinguishes_mapping(self):
        (self.folder / "metrics.json").write_text(
            json.dumps(dict(frames=4, start=0, stride=1, mapping_seconds=2.0))
        )
        entry = export["main"]
        target = self.folder / "out"
        target.mkdir()
        old_handler = signal.getsignal(signal.SIGINT)
        self.addCleanup(signal.signal, signal.SIGINT, old_handler)

        def fake_export(run, dest, report):
            (dest / "gaussians.ply").write_text("saved")
            signal.raise_signal(signal.SIGINT)
            return {"online": (None, np.arange(4, dtype=float), None)}

        def redirect(path):
            if path == "/evaluation":
                return target
            if path == "/data":
                return self.folder
            return Path(path)

        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch.dict(entry.__globals__, {"export": fake_export, "Path": redirect}),
            patch.object(sys, "argv", ["evaluate.py", str(self.folder), "--all"]),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()),
        ):
            entry()
        self.assertEqual((target / "gaussians.ply").read_text(), "saved")
        report = json.loads((target / "report.json").read_text())
        self.assertTrue(
            report["interrupted"] and report["partial"] and report["evaluation_interrupted"]
        )
        self.assertFalse(report["mapping_interrupted"])
        self.assertEqual(report["frame_coverage"], 1)
        self.assertEqual(report["mapped_frames"], 4)
        self.assertIsNone(report["images"])
        self.assertIn("geometry", report["skipped"])

    def test_stop_finishes_current_image_and_preserves_completed_scores(self):
        score = images["evaluate"]
        model = MagicMock()
        model.return_value = {}
        model.get_image_metrics_and_images.return_value = (
            {"psnr": 18, "ssim": 0.6, "lpips": 0.3},
            None,
        )
        row = dict(timestamp=0, world_from_cv=np.eye(4), intrinsics=[1, 1, 0, 0])
        Image.new("RGB", (2, 2)).save(self.folder / "frame.png")
        data = (model, [row] * 100, {0: "frame.png"}, range(100), dict(splatslam="test"), None)
        with (
            patch.dict(
                score.__wrapped__.__globals__,
                {"load_map": lambda *_: data, "torch": MagicMock(), "make_view": MagicMock()},
            ),
            patch.object(sys, "stderr", io.StringIO()) as progress,
        ):

            def stop():
                return model.call_count >= 51

            result = score(self.folder, self.folder, 1, stop=stop)
            empty = score(self.folder, self.folder, 1, stop=lambda: True)
        self.assertEqual(result["mean"]["psnr_db"], 18)
        self.assertEqual(result["evaluated"], 51)
        self.assertEqual(result["target"], 100)
        self.assertTrue(result["evaluation_interrupted"])
        self.assertIn("50/100", progress.getvalue())
        self.assertIn("51/100", progress.getvalue())
        self.assertEqual(empty["evaluated"], 0)
        self.assertIsNone(empty["mean"])

    def test_stop_finishes_depth_pair_without_surface_reduction(self):
        (self.folder / "depth").mkdir()
        (self.folder / "depth.txt").write_text("0 depth/a.png\n1 depth/b.png\n2 depth/c.png\n")
        Image.fromarray(np.full((480, 640), 5000, np.uint16)).save(self.folder / "depth/a.png")
        rows = []
        for i, (x, y) in enumerate([(0, 0), (1, 0), (0, 1)]):
            pose = np.eye(4)
            pose[:2, 3] = [x, y]
            rows.append(dict(timestamp=i, world_from_cv=pose, intrinsics=[500, 500, 320, 240]))
        render = MagicMock(return_value=(1, 1))
        fake_torch = MagicMock()
        fake_torch.where.return_value.__getitem__.return_value.cpu.return_value.numpy.return_value = np.ones(
            (480, 640)
        )
        modules = {
            "torch": fake_torch,
            "scene": SimpleNamespace(make_view=MagicMock()),
            "gaussian_splatting_slam.metric": SimpleNamespace(render_depth=render),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(sys, "stderr", io.StringIO()) as progress,
        ):
            result = geometry["score_geometry"](
                self.folder,
                self.folder,
                1,
                MagicMock(),
                rows,
                "fr3-office",
                stop=lambda: render.called,
            )
        self.assertEqual(render.call_count, 2)
        self.assertEqual(result["evaluated"], 1)
        self.assertEqual(result["target"], 3)
        self.assertEqual(result["reference_camera"]["rmse_m"], 0)
        self.assertIsNone(result["surface"])
        self.assertTrue(result["evaluation_interrupted"])
        self.assertIn("1/3", progress.getvalue())
