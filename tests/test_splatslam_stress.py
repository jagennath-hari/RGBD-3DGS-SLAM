"""Audit live receipt times with a synthetic motion window and delayed odometry."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

api = runpy.run_path(str(Path(__file__).with_name("stress-splatslam-ros.py")))


class StressTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        events = [["source", i * 10**9, i, i - 1, 0.001] for i in range(api["FRAMES"] + 1)]
        for topic in ("rgb", "camera_info", "odom"):
            # The first response comes from the warmup. The last arrives after motion.
            for i in (0, 4, api["FRAMES"]):
                events.append([topic, i * 10**9 + 100, i + (2 if i == 0 else 0.125)])
        self.events = self.run / "events.jsonl"
        self.events.write_text("".join(json.dumps(row) + "\n" for row in events))
        log = self.run / "live-online-test"
        log.mkdir()
        (log / "metrics.json").write_text(json.dumps(dict(ros2=True, frames=3)))
        (log / "trajectory.jsonl").write_text(
            "".join(json.dumps(dict(timestamp=i)) + "\n" for i in (0, 4, api["FRAMES"]))
        )

    def test_sensor_window_excludes_warmup_and_includes_drain(self):
        result = api["summarize"](self.run)
        self.assertEqual(result["odom"]["warmup_during_motion"], 1)
        self.assertEqual(result["odom"]["after_stop"], 1)
        self.assertEqual(result["odom"]["dropped"], api["FRAMES"] - 2)
        self.assertEqual(result["odom"]["latency_ms"]["p95"], 125)
        self.assertEqual(result["log"]["matched_odom"], 2)

    def test_original_camera_times_for_selected_poses(self):
        # Live stamps are deliberately outside the recorded reference clock.
        logs = next(self.run.glob("live-online-*/trajectory.jsonl"))
        logs.with_name("metrics.json").write_text(json.dumps(dict(ros2=True, frames=4)))
        rows = []
        for index, (x, y) in enumerate(((9, 9), (0, 0), (1, 0), (1, 1))):
            pose = np.eye(4)
            pose[:2, 3] = [x, y]
            rows.append(dict(index=index, timestamp=1e5 + index, world_from_cv=pose.tolist()))
        logs.write_text("".join(json.dumps(row) + "\n" for row in rows))
        (self.run / "rgb.txt").write_text(
            "".join(f"{i} rgb/{i}.png\n" for i in range(api["FRAMES"]))
        )
        (self.run / "groundtruth.txt").write_text(
            "0 0 0 0 0 0 0 1\n10 1 0 0 0 0 0 1\n20 1 1 0 0 0 0 1\n"
        )
        result = api["score_motion"](logs, [-1, 0, 10, 20], self.run)
        self.assertEqual(result["observed_span_s"], 20)
        self.assertEqual(result["selected"], 3)
        for key in ("online", "emitted", "final"):
            self.assertEqual(result[key]["matched"], 3)
            self.assertAlmostEqual(result[key]["ate_m"]["rmse"], 0)
            self.assertAlmostEqual(result[key]["are_deg"]["rmse"], 0)

    def test_reject_ambiguous_measurements(self):
        original = self.events.read_text()
        for row in (["odom", 4 * 10**9, 5], ["odom", 55555, 1], ["odom", 6 * 10**9, 0]):
            self.events.write_text(original + json.dumps(row))
            with self.assertRaises(ValueError):
                api["summarize"](self.run)
