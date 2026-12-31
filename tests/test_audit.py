"""Audit synthetic RGB replays without datasets, ROS, or a GPU."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from evaluation import audit


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "rgb.txt"
        self.stamps = [1.0, 1.25, 1.5]
        self.index.write_text("".join(f"{t} rgb/{i}.png\n" for i, t in enumerate(self.stamps)))
        for name in ("map.pt", "last-frame.png", "last-frame-depth.png", "last-frame-depth-m.npy"):
            (self.root / name).write_bytes(b"test")
        self.rows = [
            dict(
                index=i,
                timestamp=t,
                world_from_cv=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                intrinsics=[500, 500, 320, 240],
                window=i + 1,
                step=61 + i,
                rgb_loss=0.03,
                weighted_depth_loss=0.02,
                added=100 if i == 0 else 0,
                removed=0,
                unsupported_pruned=0,
                gaussians=100,
            )
            for i, t in enumerate(self.stamps)
        ]
        for row in self.rows[1:]:
            row.update(
                ms=[1, 2, 3, 4], tracking_initial=0.5, tracking_loss=0.2, tracking_support=0.8
            )

    def audit(self, n, receipts=None, *, expected_stride=1, **settings):
        report = dict(
            start=0,
            stride=1,
            frames=n,
            mapping_steps=1,
            tracking_steps=12,
            window=8,
            max_points=60000,
            gaussians=100,
            steps=60 + n,
            mapping_seconds=2.0,
            sampled_device_peak_mib=900,
            ros2=receipts is not None,
        )
        if n > 1:
            report["median_ms"] = {"tracking": 3}
        (self.root / "metrics.json").write_text(json.dumps(report | settings))
        (self.root / "trajectory.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows[:n])
        )
        with redirect_stdout(io.StringIO()) as output:
            audit.verify(self.root, self.index, receipts, stride=expected_stride)
        return json.loads(output.getvalue())

    def test_complete_and_interrupted_coverage(self):
        full = self.audit(3)
        self.assertFalse(full["partial"] or full["interrupted"])
        self.assertEqual(full["frame_coverage"], 1)
        final = self.audit(3, interrupted=True)
        self.assertTrue(final["interrupted"])
        self.assertFalse(final["partial"])
        partial = self.audit(2, interrupted=True)
        self.assertTrue(partial["partial"] and partial["interrupted"])
        self.assertEqual((partial["frames"], partial["total_frames"]), (2, 3))
        self.assertEqual(partial["frame_coverage"], 2 / 3)
        self.assertEqual(partial["source_duration_s"], 0.25)
        self.assertEqual(partial["source_hz"], 4)
        self.assertEqual(partial["real_time_factor"], 0.125)
        self.assertEqual(partial["tracking_p95_ms"], 3)

    def test_first_frame_no_tracking_or_delivery_rate(self):
        receipts = self.root / "receipts.csv"
        topics = ("odom", "path", "/tf", "rgb", "depth", "camera_info", "points")
        receipts.write_text(
            "topic,stamp_ns_or_index,received_s\nmetrics/frame,0,1\n"
            + "".join(f"{topic},1000000000,1\n" for topic in topics)
        )
        first = self.audit(1, receipts, interrupted=True)
        self.assertEqual(first["tracked"], 0)
        self.assertEqual(first["source_duration_s"], 0)
        self.assertIsNone(first["median_ms"]["tracking"])
        for key in (
            "median_pose_updates",
            "median_tracking_loss",
            "worst_tracking_loss",
            "tracking_p95_ms",
            "source_hz",
            "real_time_factor",
        ):
            self.assertIsNone(first[key])
        delivery = first["ros_delivery"]
        self.assertIsNone(delivery["odom_hz"])
        self.assertIsNone(delivery["odom_gap_ms"])
        self.assertEqual(delivery["delivery_skew_ms"]["rgb"]["max"], 0)

    def test_truncation_requires_explicit_flag_and_exact_selection(self):
        for settings in ({}, {"interrupted": False}, {"interrupted": 1}, {"interrupted": "true"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.audit(2, **settings)
        for settings in (dict(start=1), dict(stride=2), dict(frames=1), dict(steps=60)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.audit(2, interrupted=True, **settings)
        with self.assertRaises(ValueError):
            self.audit(0, interrupted=True)
        with self.assertRaises(ValueError):
            self.audit(2, interrupted=True, median_ms=None)

    def test_strided_replay_requires_exact_selected_timestamps(self):
        self.rows[1]["timestamp"] = self.stamps[2]
        result = self.audit(2, stride=2, expected_stride=2)
        self.assertEqual(result["source_duration_s"], 0.5)
        self.assertEqual(result["total_frames"], 2)
        partial = self.audit(1, stride=2, expected_stride=2, interrupted=True)
        self.assertEqual(partial["frame_coverage"], 0.5)
        with self.assertRaisesRegex(ValueError, "requested stride"):
            self.audit(2, stride=2)
        with self.assertRaisesRegex(ValueError, "Incomplete RGB"):
            self.audit(1, stride=2, expected_stride=2)
        self.rows[1]["timestamp"] = self.stamps[1]
        with self.assertRaisesRegex(ValueError, "RGB mismatch"):
            self.audit(2, stride=2, expected_stride=2)

    def test_reject_non_contiguous_rows(self):
        second = self.rows[1]
        for changes in (dict(index=0), dict(index=2), dict(timestamp=1), dict(timestamp=1.5)):
            self.rows[1] = second | changes
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "RGB mismatch"):
                self.audit(2, interrupted=True)

    def test_fixed_calibration_must_not_change(self):
        self.audit(3, intrinsics_source="Supplied fixed calibration")
        self.rows[1]["intrinsics"] = [517, 516, 318, 255]
        with self.assertRaisesRegex(ValueError, "Fixed camera"):
            self.audit(3, intrinsics_source="Supplied fixed calibration")

    def test_wheel_fallback_requires_a_consistent_source(self):
        settings = dict(
            profile="splatslam-keyframes",
            motion_mode="orb-pnp",
            motion_prior=True,
            wheel_odometry=True,
            intrinsics_source="Supplied fixed calibration",
            init_steps=1050,
            keyframe_steps=1,
            keyframes=3,
            steps=1052,
        )
        for i, row in enumerate(self.rows):
            row.update(
                keyframe=True,
                keyframes=i + 1,
                step=1050 + i,
                mapping_iterations=1 if i else 1050,
                tracking_iterations=1,
            )
        self.rows[1].update(
            tracking_skipped=True, motion_source="wheels", pnp_used=False, pnp_inliers=0
        )
        result = self.audit(3, **settings)
        self.assertEqual(result["tracked"], 1)
        self.assertTrue(result["wheel_odometry"])
        for change in (dict(wheel_odometry=False), dict(motion_mode="raster")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.audit(3, **(settings | change))
        fallback = self.rows[1]
        for change in (
            dict(motion_source=None),
            dict(motion_source="unknown"),
            dict(pnp_used=True, pnp_inliers=100),
            dict(motion_source="points", pnp_used=True, pnp_inliers=39),
            dict(pnp_inliers=-1),
        ):
            self.rows[1] = fallback | change
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.audit(3, **settings)
        self.rows[1] = fallback | dict(motion_source="points", pnp_used=True, pnp_inliers=40)
        self.audit(3, **settings)

    def test_pioneer_sequences_use_the_freiburg2_reference_camera(self):
        from evaluation.geometry import CAMERAS

        for name in ("360", "slam", "slam2", "slam3"):
            self.assertEqual(CAMERAS[f"fr2-pioneer-{name}"], CAMERAS["fr2-xyz"])

    def test_legacy_full_archive_without_indices(self):
        rows = [dict(timestamp=t) for t in self.stamps]
        match = audit.validated_stamps
        self.assertEqual(match(rows, {"frames": 3}, self.stamps), self.stamps)
        with self.assertRaises(ValueError):
            match(rows[:2], {"frames": 2, "interrupted": True}, self.stamps)
        with self.assertRaises(ValueError):
            match(rows, {"frames": 3}, self.stamps[:2])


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
        timing = audit.replay_timing([0, 0.05, 0.1], 0.5)
        self.assertEqual(timing["source_hz"], 20)
        self.assertEqual(timing["real_time_factor"], 0.2)
        with self.assertRaises(ValueError):
            audit.replay_timing([0, 0], 1)

    def test_match_by_stamp_and_account_for_drops(self):
        result = audit.audit_receipts(self.path, self.rows)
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
                audit.audit_receipts(self.path, self.rows)
