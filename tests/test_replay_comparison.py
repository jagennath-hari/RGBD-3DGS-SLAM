"""CPU tests for the RGB-only replay comparison."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

script = runpy.run_path(str(Path(__file__).with_name("compare-splatslam-replays.py")))
compare = script["compare"]
local_motion = script["local_motion"]


class ReplayComparisonTest(unittest.TestCase):
    def test_windows_use_starting_camera_coordinates(self):
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        poses[:, 0, 3] = [0, 1, 3, 6]
        offset = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 0], [0, 0, 0, 1]])
        result = local_motion(poses, offset @ poses, 2)
        self.assertEqual(result["windows"], 2)
        self.assertEqual(result["translation_m"]["maximum"], 0)
        self.assertEqual(result["rotation_deg"]["maximum"], 0)

    def test_known_relative_rotations(self):
        a = np.repeat(np.eye(4)[None], 3, axis=0)
        b = a.copy()
        b[1, :2, :2] = [[0, -1], [1, 0]]
        b[2, :2, :2] = [[0, 1], [-1, 0]]
        angles = local_motion(a, b, 1)["rotation_deg"]
        self.assertAlmostEqual(angles["median"], 135)
        self.assertAlmostEqual(angles["p95"], 175.5)
        self.assertEqual(angles["worst_index"], 1)

    def test_lag_bounds(self):
        poses = np.repeat(np.eye(4)[None], 2, axis=0)
        with self.assertRaisesRegex(ValueError, "positive"):
            local_motion(poses, poses, 0)
        result = local_motion(poses, poses, 2)
        self.assertEqual(result["windows"], 0)
        self.assertIsNone(result["translation_m"])
        self.assertIsNone(result["rotation_deg"])

    def test_matched_replay_files(self):
        report = dict(
            frames=32,
            splatslam="a",
            unidepth="b",
            weights="c",
            seed=42,
            tracking_steps=12,
            mapping_steps=4,
            steps=188,
            window=5,
            max_points=60000,
            depth_loss_weight=0.2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "reference", Path(tmp) / "candidate"
            for directory in (a, b):
                directory.mkdir()
                if directory == b:
                    report["depth_backend"] = "trt-mixed"
                (directory / "metrics.json").write_text(json.dumps(report))
                with (directory / "trajectory.jsonl").open("w") as stream:
                    for i in range(report["frames"]):
                        pose = np.eye(4)
                        if directory == b:
                            pose[0, 3] = i * 0.1
                        print(
                            json.dumps(dict(timestamp=i, world_from_cv=pose.tolist())), file=stream
                        )
            result = compare(a, b)
            self.assertEqual(result["reference"], "pytorch")
            self.assertEqual(result["candidate"], "trt-mixed")
            self.assertAlmostEqual(result["translation_m"]["final"], 3.1)
            self.assertEqual(result["local_motion"]["lag_frames"], 30)
            self.assertEqual(result["local_motion"]["windows"], 2)
            self.assertAlmostEqual(result["local_motion"]["translation_m"]["median"], 3)
            report["seed"] += 1
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different seed"):
                compare(a, b)
            report["seed"] -= 1
            report["splatslam"] = "new"
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different splatslam"):
                compare(a, b)
            with self.assertRaisesRegex(ValueError, "Different depth_backend"):
                compare(a, b, allow_tracker_change=True)
            report["depth_backend"] = "pytorch"
            (b / "metrics.json").write_text(json.dumps(report))
            result = compare(a, b, allow_tracker_change=True)
            self.assertEqual(result["reference_splatslam"], "a")
            self.assertEqual(result["candidate_splatslam"], "new")
            report["tracking_steps"] -= 1
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different tracking_steps"):
                compare(a, b, allow_tracker_change=True)
            report.update(tracking_steps=12, splatslam="a", intrinsics_source="fixed")
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different intrinsics_source"):
                compare(a, b, allow_tracker_change=True)
            result = compare(a, b, allow_camera_change=True)
            self.assertEqual(result["candidate_camera"], "fixed")
            report.update(profile="monogs", init_steps=1050, keyframe_steps=150)
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different profile"):
                compare(a, b, allow_camera_change=True)
            (a / "metrics.json").write_text(json.dumps(report))
            report["steps"] += 149
            (b / "metrics.json").write_text(json.dumps(report))
            self.assertEqual(compare(a, b)["frames"], 32)
            report["keyframe_steps"] -= 1
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different keyframe_steps"):
                compare(a, b)
            report.update(keyframe_steps=150, seed_spacing=8, motion_prior=True)
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different motion_prior"):
                compare(a, b)
            self.assertEqual(compare(a, b, allow_tracker_change=True)["frames"], 32)
            (a / "metrics.json").write_text(json.dumps(report))
            report.update(motion_mode="smooth")
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different motion_prior"):
                compare(a, b)
            report["seed_spacing"] = 6
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different seed_spacing"):
                compare(a, b, allow_tracker_change=True)
            report.update(seed_spacing=8, rotation_keyframes=True)
            (b / "metrics.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "Different rotation_keyframes"):
                compare(a, b, allow_tracker_change=True)


if __name__ == "__main__":
    unittest.main()
