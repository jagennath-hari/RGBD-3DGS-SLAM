"""CPU checks for offline metric trajectory evaluation."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

script = runpy.run_path(str(Path(__file__).with_name("evaluate-splatslam-trajectory.py")))
evaluate = script["evaluate"]


class TrajectoryEvaluationTest(unittest.TestCase):
    def setUp(self):
        # A centered tetrahedron has unique correspondences, radius sqrt(3)
        # and equal step lengths sqrt(8), independent of the coordinate frame.
        self.poses = np.repeat(np.eye(4)[None], 4, axis=0)
        self.poses[:, :3, 3] = [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
        self.times = [0.02, 0.06, 0.32, 0.34]

    def evaluate_run(self, poses, times=None, yaw=None):
        times = self.times if times is None else times
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            metrics = dict(frames=len(poses), start=0, stride=1)
            (run / "metrics.json").write_text(json.dumps(metrics))
            with (run / "trajectory.jsonl").open("w") as stream:
                for i, (stamp, pose) in enumerate(zip(times, poses)):
                    row = dict(index=i, timestamp=stamp, world_from_cv=pose.tolist())
                    print(json.dumps(row), file=stream)
            truth = run / "groundtruth.txt"
            half = np.deg2rad([0] * 4 if yaw is None else yaw) / 2
            with truth.open("w") as stream:
                print("# TUM timestamp tx ty tz qx qy qz qw", file=stream)
                for t, pose, angle in zip(self.times, self.poses, half):
                    print(t, *pose[:3, 3], 0, 0, np.sin(angle), np.cos(angle), file=stream)
            return evaluate(run, truth)

    def test_alignment_removes_rigid_transform_but_preserves_scale_error(self):
        offset = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, -4], [0, 0, 0, 1]])
        for scale in (1, 1.5):
            with self.subTest(scale=scale):
                estimate = self.poses.copy()
                estimate[:, :3, 3] *= scale
                report, _ = self.evaluate_run(offset @ estimate)
                self.assertAlmostEqual(report["ate_m"]["rmse"], (scale - 1) * np.sqrt(3))
                self.assertAlmostEqual(report["are_deg"]["rmse"], 0, places=5)
                relative = report["rpe"]["1"]
                self.assertAlmostEqual(relative["translation_m"]["rmse"], (scale - 1) * np.sqrt(8))
                self.assertAlmostEqual(relative["rotation_deg"]["rmse"], 0, places=5)

    def test_known_absolute_and_relative_rotation(self):
        estimate = self.poses.copy()
        estimate[::2, :2, :2] = [[0, -1], [1, 0]]
        estimate[1::2, :2, :2] = [[0, 1], [-1, 0]]
        report, _ = self.evaluate_run(estimate)
        self.assertAlmostEqual(report["are_deg"]["rmse"], 90)
        self.assertAlmostEqual(report["rpe"]["1"]["rotation_deg"]["rmse"], 180, places=5)

    def test_stationary_estimate_has_no_unique_alignment(self):
        with self.assertRaises(ValueError):
            self.evaluate_run(np.repeat(np.eye(4)[None], 4, axis=0))

    def test_rounded_reference_timestamps_keep_last_complete_pose(self):
        rows = np.column_stack([self.times, self.poses[:, :3, 3], np.tile([0, 0, 0, 1], (4, 1))])
        duplicate = rows[1].copy()
        duplicate[1:] = [5, 6, 7, 0, 1, 0, 0]
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp) / "groundtruth.txt"
            np.savetxt(gt, np.insert(rows, 1, duplicate, axis=0))
            result, arrays = script["score_trajectory"](
                np.arange(4), np.asarray(self.times), self.poses, gt
            )
            self.assertEqual(result["matched"], 4)
            self.assertEqual(result["duplicate_reference_rows"], 1)
            np.testing.assert_allclose(arrays["reference"], self.poses)
            for invalid in (rows[::-1], np.stack([duplicate, duplicate])):
                np.savetxt(gt, invalid)
                with self.assertRaises(ValueError):
                    script["match_reference"](gt, np.asarray(self.times), 0.1)

    def test_interpolation_and_missing_samples_preserve_frame_lags(self):
        times = [0, 0.02, 0.03, 0.06, 0.2, 0.32, 0.34, 0.4]
        estimate = self.poses[[0, 0, 0, 1, 1, 2, 3, 3]]
        # -270 degrees represents +90 with the opposite quaternion sign.
        report, arrays = self.evaluate_run(estimate, times, yaw=[0, -270, 0, 0])
        self.assertEqual(report["frames"], 8)
        self.assertEqual(report["matched"], 5)
        self.assertEqual(report["outside_range"], 2)
        self.assertEqual(report["gap_rejected"], 1)
        np.testing.assert_array_equal(arrays["indices"], [1, 2, 3, 5, 6])
        quarter = arrays["reference"][1]
        np.testing.assert_allclose(quarter[:3, 3], [1, 0.5, 0.5])
        self.assertAlmostEqual(np.rad2deg(np.arctan2(quarter[1, 0], quarter[0, 0])), 22.5)
        self.assertEqual(report["rpe"]["1"]["pairs"], 3)
        self.assertEqual(report["rpe"]["30"]["pairs"], 0)
        self.assertIsNone(report["rpe"]["30"]["translation_m"])


if __name__ == "__main__":
    unittest.main()
