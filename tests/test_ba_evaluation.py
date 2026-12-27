"""Offline replay of pose and exposure updates, without a GPU or dataset."""

import json
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np

final_rows = runpy.run_path(str(Path(__file__).with_name("verify-splatslam-replay.py")))[
    "final_rows"
]
load_run = runpy.run_path(str(Path(__file__).with_name("evaluate-splatslam-trajectory.py")))[
    "load_run"
]


def pose(x):
    p = np.eye(4)
    p[0, 3] = x
    return p.tolist()


class AdjustmentTest(unittest.TestCase):
    def setUp(self):
        self.report = dict(
            profile="splatslam-rgbd",
            exposure_adjustment=True,
            bundle_adjustment=True,
            frames=3,
        )
        self.rows = []
        for i in range(3):
            row = dict(
                index=i,
                timestamp=i,
                world_from_cv=pose(i),
                exposure=[0, 0],
                keyframe=i < 2,
                active_keyframes=[1, 0] if i else [0],
                window=2 if i else 1,
            )
            if i:
                row["keyframe_updates"] = [
                    dict(index=1, world_from_cv=pose(i / 4), exposure=[0.1, -i / 20])
                ]
            self.rows.append(row)

    def test_latest_keyframe_changes_leave_online_rows_intact(self):
        final, counts = final_rows(self.rows, self.report)
        self.assertEqual(final[1]["world_from_cv"], pose(0.5))
        self.assertEqual(final[1]["exposure"], [0.1, -0.1])
        self.assertEqual(self.rows[1]["exposure"], [0, 0])
        self.assertEqual(counts["pose_updates"], 2)
        self.assertEqual(counts["revised_poses"], 1)
        self.assertEqual(counts["revised_exposures"], 1)
        with tempfile.TemporaryDirectory() as name:
            run = Path(name)
            (run / "metrics.json").write_text(json.dumps(self.report))
            (run / "trajectory.jsonl").write_text("\n".join(map(json.dumps, self.rows)))
            np.testing.assert_array_equal(load_run(run)[2][:, 0, 3], [0, 1, 2])
            np.testing.assert_array_equal(load_run(run, final=True)[2][:, 0, 3], [0, 0.5, 2])

    def test_legacy_profiles_match_current_replay(self):
        legacy = self.report | dict(profile="monogs-window", monogs_native=True)
        self.assertEqual(final_rows(self.rows, legacy), final_rows(self.rows, self.report))
        for old, current in (
            ("monogs-window", "splatslam-window"),
            ("monogs", "splatslam-keyframes"),
        ):
            with self.subTest(profile=old):
                _, counts = final_rows([], dict(profile=old))
                self.assertEqual(counts["profile"], current)
                self.assertEqual(counts, final_rows([], dict(profile=current))[1])

    def test_rgbd_requires_both_adjustments(self):
        for flag in ("bundle_adjustment", "exposure_adjustment"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                final_rows([], self.report | {flag: False})
        with self.assertRaises(ValueError):
            final_rows([], dict(profile="monogs", monogs_native=True))

    def test_invalid_targets_and_values(self):
        for changes in (
            dict(index=0),
            dict(index=2),
            dict(index=-1),
            dict(index=True),
            dict(world_from_cv=pose(float("nan"))),
            dict(exposure=[0, float("inf")]),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                update = self.rows[1]["keyframe_updates"][0] | changes
                final_rows(
                    [self.rows[0], self.rows[1] | dict(keyframe_updates=[update])], self.report
                )
        self.rows[2]["keyframe_updates"] = []
        with self.assertRaises(ValueError):
            final_rows(self.rows, self.report)

    def test_pose_and_exposure_are_independent(self):
        self.report["profile"] = "splatslam-window"
        self.report["bundle_adjustment"] = False
        del self.rows[2]["keyframe_updates"]
        del self.rows[1]["keyframe_updates"][0]["world_from_cv"]
        _, counts = final_rows(self.rows, self.report)
        self.assertEqual((counts["pose_updates"], counts["exposure_updates"]), (0, 1))
        self.report.update(bundle_adjustment=True, exposure_adjustment=False)
        for row in self.rows:
            del row["exposure"]
        self.rows[1]["keyframe_updates"] = [dict(index=1, world_from_cv=pose(0.5))]
        _, counts = final_rows(self.rows, self.report)
        self.assertEqual((counts["pose_updates"], counts["exposure_updates"]), (1, 0))
