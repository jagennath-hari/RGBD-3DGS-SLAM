"""Offline checks for full, RGB-only MonoGS replays."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

api = runpy.run_path(str(Path(__file__).with_name("evaluate-monogs-replay.py")))


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = root = Path(temp.name)
        times = [0.0, 0.03, 0.06, 0.09, 0.12]
        poses = np.repeat(np.eye(4)[None], len(times), axis=0)
        poses[1:, :3, 3] = [[1, 0, 0], [1, 1, 0], [2, 1, 0], [2, 1, 1]]
        (root / "rgb.txt").write_text("".join(f"{t} rgb/{i}.png\n" for i, t in enumerate(times)))
        (root / "timestamps.json").write_text(json.dumps(times))
        with (root / "groundtruth.txt").open("w") as f:
            for t, p in zip(times, poses):
                print(t, *p[:3, 3], 0, 0, 0, 1, file=f)
        (root / "neural_depth").mkdir()
        with (root / "metrics.csv").open("w") as f:
            print("frame_idx,data_ms,tracking_ms", file=f)
            for i in range(len(times)):
                np.save(root / "neural_depth" / f"depth_data_{i}.npy", np.ones((2, 2)))
                print(i, "nan", "nan", sep=",", file=f)
                print(i, i * 10, i * 100, sep=",", file=f)
        (root / "gpu.csv").write_text("start, 42, 0\nmiddle, 314, 90\nend, 66, 0\n")
        (root / "views.json").write_text(json.dumps(dict(rgb_indices=[0, 2, 4])))
        self.data = dict(
            frames=len(times),
            keyframes=[0, 2, 4],
            fixed_poses=False,
            intrinsics=np.eye(3).tolist(),
            gpu="test",
            gaussians=10,
            elapsed_seconds=3,
            frontend_seconds=2,
            online=poses.tolist(),
            final=poses.tolist(),
        )

    def score(self):
        (self.run / "estimates.json").write_text(json.dumps(self.data))
        return api["evaluate"](self.run, self.run, self.run / "views.json")

    def test_online_and_final_are_distinct(self):
        self.data["online"][2][0][3] += 0.5
        report = self.score()
        self.assertEqual(report["sequence"], "fr3-office")
        self.assertEqual(report["revised_keyframes"], 1)
        self.assertEqual(report["median_tracking_ms"], 250)
        self.assertEqual(report["peak_device_mib"], 314)
        self.assertEqual(report["frontend_fps"], 2.5)
        self.assertEqual(report["online"]["rpe"]["1"]["pairs"], 4)
        self.assertGreater(report["online"]["ate_m"]["rmse"], 0.1)
        self.assertAlmostEqual(report["final"]["ate_m"]["rmse"], 0)
        self.assertAlmostEqual(report["comparison_views"]["ate_m"]["rmse"], 0)
        self.data["fixed_poses"] = True
        with self.assertRaisesRegex(ValueError, "backend pose"):
            self.score()

    def test_missing_depth_and_timestamps(self):
        (self.run / "neural_depth/depth_data_3.npy").unlink()
        with self.assertRaisesRegex(ValueError, "depth prediction"):
            self.score()
        (self.run / "timestamps.json").write_text("[0,0.03,0.06,0.1,0.12]")
        with self.assertRaisesRegex(ValueError, "RGB timestamp"):
            self.score()

    def test_fr2_duplicate_time_keeps_last_pose(self):
        self.data["sequence"] = "fr2-xyz"
        gt = self.run / "groundtruth.txt"
        rows = gt.read_text().splitlines()
        rows.insert(2, "0.06 2000 1000 3000 0 0 1 0")
        gt.write_text("\n".join(rows) + "\n")
        result = self.score()
        self.assertEqual(result["sequence"], "fr2-xyz")
        for key in ("online", "final"):
            self.assertEqual(result[key]["duplicate_reference_rows"], 1)
            self.assertAlmostEqual(result[key]["ate_m"]["rmse"], 0)
            self.assertAlmostEqual(result[key]["are_deg"]["rmse"], 0)

    def test_pose_integrity(self):
        self.data["online"][0][0][3] = 1
        with self.assertRaisesRegex(ValueError, "identity"):
            self.score()
        self.data["online"][0][0][3] = 0
        self.data["online"][3][2][2] = -1
        with self.assertRaisesRegex(ValueError, "rotation"):
            self.score()


if __name__ == "__main__":
    unittest.main()
