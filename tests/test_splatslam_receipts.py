"""Check replay timing independently of the ROS and GPU runtimes."""

import runpy
import tempfile
import unittest
from pathlib import Path

api = runpy.run_path(str(Path(__file__).with_name("verify-splatslam-replay.py")))


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "receipts.csv"
        self.rows = [{"timestamp": i / 30, "keyframe": i == 2} for i in range(6)]
        lines = ["topic,stamp_ns_or_index,received_s"]
        for i, row in enumerate(self.rows):
            stamp = round(row["timestamp"] * 1e9)
            for topic in ("odom", "path", "/tf", "depth", "camera_info"):
                lines.append(f"{topic},{stamp},{i / 4}")
            if i != 3:
                lines.append(f"rgb,{stamp},{i / 4 - 0.002}")
            if i in (0, 2, 5):
                lines.append(f"points,{stamp},{i / 4}")
            lines.append(f"metrics/frame,{i},{i / 4}")
        self.path.write_text("\n".join(lines) + "\n")

    def test_source_rate_and_processing_time(self):
        timing = api["replay_timing"]([0, 0.05, 0.1], 0.5)
        self.assertEqual(timing["source_hz"], 20)
        self.assertEqual(timing["real_time_factor"], 0.2)
        with self.assertRaises(ValueError):
            api["replay_timing"]([0, 0], 1)

    def test_match_by_stamp_and_account_for_drops(self):
        result = api["audit_receipts"](self.path, self.rows)
        self.assertEqual(result["missing"]["rgb"], 1)
        self.assertEqual(result["missing"]["points"], 0)
        self.assertEqual(result["received"]["points"], 3)
        self.assertEqual(result["odom_hz"], 4)
        self.assertAlmostEqual(result["delivery_skew_ms"]["rgb"]["p95"], 2)
        self.assertEqual(result["odom_gap_ms"]["p50"], 250)

    def test_foreign_and_duplicate(self):
        original = self.path.read_text()
        for entry in ("odom,888,3", "metrics/frame,0,1"):
            self.path.write_text(original + entry + "\n")
            with self.assertRaises(ValueError):
                api["audit_receipts"](self.path, self.rows)
