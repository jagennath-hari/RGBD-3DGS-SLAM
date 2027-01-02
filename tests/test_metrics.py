"""CPU checks for trajectory, pose revision and surface metrics."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation import geometry, trajectory
from evaluation.audit import final_rows
from evaluation.trajectory import evaluate, load_run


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
            result, arrays = trajectory.score_trajectory(
                np.arange(4), np.asarray(self.times), self.poses, gt
            )
            self.assertEqual(result["matched"], 4)
            self.assertEqual(result["duplicate_reference_rows"], 1)
            np.testing.assert_allclose(arrays["reference"], self.poses)
            for invalid in (rows[::-1], np.stack([duplicate, duplicate])):
                np.savetxt(gt, invalid)
                with self.assertRaises(ValueError):
                    trajectory.match_reference(gt, np.asarray(self.times), 0.1)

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

    def test_corrections_move_every_earlier_frame_with_its_keyframe(self):
        self.report.update(revisit=True, motion_mode="orb-xfeat")
        turn = [[0, -1, 0, 2], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        self.rows[0]["revisits"] = []
        self.rows[1]["revisits"] = [dict(keyframe=0, shift_m=0.5, turn_deg=90)]
        self.rows[1]["corrections"] = [pose(0), turn]
        # The next frame reads the corrected keyframe. Its own update comes later.
        self.rows[2]["keyframe_updates"] = [dict(index=1, world_from_cv=turn, exposure=[0.1, -0.1])]
        final, counts = final_rows(self.rows[:2], self.report | dict(frames=2))
        self.assertEqual(final[0]["world_from_cv"], pose(0))
        self.assertEqual(final[1]["world_from_cv"], [[0, -1, 0, 2], [1, 0, 0, 0.25], *turn[2:]])
        self.assertEqual(counts["map_corrections"], 1)
        final, _ = final_rows(self.rows, self.report)
        self.assertEqual([r["world_from_cv"] for r in final], [pose(0), turn, pose(2)])
        for change in (
            dict(corrections=[turn]),
            dict(corrections=[pose(0), pose(float("nan"))]),
            dict(revisits=[]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                final_rows([self.rows[0], self.rows[1] | change, self.rows[2]], self.report)
        with self.assertRaises(ValueError):
            final_rows(self.rows, self.report | dict(revisit=False))

    def _setup_graph(self):
        counts = dict(
            keyframes=2, rendered=1, factors=3, loops=0, corrections=1, refinement_steps=1
        )
        self.report.update(
            revisit=True, motion_mode="orb-xfeat", splat_graph=True, graph_counts=counts
        )
        for row in self.rows[:2]:
            row.update(
                revisits=[],
                isam_wheel=False,
                isam_visual=False,
                isam_loops=0,
                isam_render_rank=0,
                isam_factors=1,
                isam_pose_sigma=[0.01] * 6,
            )
        self.rows[1].update(
            isam_render_rank=5,
            isam_render_count=100,
            isam_factors=2,
            corrections=[pose(0), pose(0.02)],
            graph_refinement_steps=1,
            graph_refinement_views=2,
        )

    def test_landmark_batch_requires_two_earlier_keyframes_and_three_factors(self):
        self._setup_graph()
        self.report["experiments"] = ["landmark-graph"]
        self.report["graph_counts"].update(keyframes=3, factors=7)
        third = self.rows[0] | dict(
            index=2,
            timestamp=2,
            active_keyframes=[2],
            isam_factors=4,
            isam_landmarks=8,
            keyframe_updates=[dict(index=2, world_from_cv=pose(2), exposure=[0, 0])],
        )
        rows = self.rows[:2] + [third]
        final_rows(rows, self.report)
        for change in (dict(isam_factors=1), dict(isam_landmarks=13), dict(isam_landmarks=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                final_rows(rows[:2] + [third | change], self.report)
        with self.assertRaises(ValueError):
            final_rows(rows, self.report | dict(experiments=[]))
        with self.assertRaises(ValueError):
            final_rows([rows[0] | dict(isam_landmarks=0), *rows[1:]], self.report)

    def test_graph_corrections_without_revisits_require_consistent_keyframe_stats(self):
        self._setup_graph()
        counts = self.report["graph_counts"]
        final, revisions = final_rows(self.rows[:2], self.report | dict(frames=2))
        self.assertEqual(final[1]["world_from_cv"], pose(0.27))
        self.assertEqual(revisions["map_corrections"], 1)
        self.assertEqual(self.rows[1]["world_from_cv"], pose(1))
        final, _ = final_rows(self.rows, self.report)
        self.assertEqual(final[1]["world_from_cv"], pose(0.5))  # subsequent BA supersedes delta
        for change in (
            dict(splat_graph=1),
            dict(splat_graph=False),
            dict(revisit=False),
            dict(graph_counts=None),
            dict(graph_counts=counts | dict(rendered=True)),
            dict(graph_counts=counts | dict(corrections=0)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                final_rows(self.rows, self.report | change)
        for change in (
            dict(isam_rejected_step=True),
            dict(isam_wheel=True),
            dict(isam_rejected_loops=1),
            dict(isam_factors=1),
            dict(isam_loops=1),
            dict(isam_render_count=0),
            dict(isam_pose_sigma=[float("nan")] * 6),
            dict(graph_refinement_views=0),
            dict(graph_refinement_steps=True),
            dict(corrections=[pose(0)]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                final_rows([self.rows[0], self.rows[1] | change, self.rows[2]], self.report)
        with self.assertRaises(ValueError):
            final_rows(
                self.rows[:2] + [self.rows[2] | dict(corrections=[pose(0), pose(0)])], self.report
            )

        # A vetoed closure may be followed by an accepted, sensor-only solve.
        retry = dict(accepted=True, reason="pass", views=2, before=1.0, after=0.9, loops=0)
        veto = dict(accepted=False, reason="support", loops=1)
        self.rows[1].update(
            revisits=[dict(keyframe=0)], isam_rejected_loops=1, isam_validation=[veto, retry]
        )
        self.report.update(
            experiments=["validate-graph"], experiment_counts=dict(graph_checks=2, graph_vetoes=1)
        )
        final_rows(self.rows, self.report)
        for invalid in (
            [],
            [veto],
            [retry, veto],
            [veto, retry | dict(after=float("nan"))],
            [veto, retry | dict(before=0.10, after=0.45)],
            [veto, retry | dict(before=7.0)],
        ):
            rows = [self.rows[0], self.rows[1] | dict(isam_validation=invalid), self.rows[2]]
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                final_rows(rows, self.report)
        self.report["experiment_counts"]["graph_vetoes"] = 0
        with self.assertRaises(ValueError):
            final_rows(self.rows, self.report)
        self.report.update(
            experiments=["validate-loops"], experiment_counts=dict(graph_checks=1, graph_vetoes=1)
        )
        self.rows[1]["isam_validation"] = [veto]
        # A loop veto can still result in a correction from odometry alone.
        final_rows(self.rows, self.report)
        self.rows[1]["isam_validation"] = [retry]
        with self.assertRaises(ValueError):
            final_rows(self.rows, self.report)

    def test_xfeat_loop_validation_scores_and_support(self):
        self._setup_graph()
        self.report.update(
            experiments=["validate-xfeat"], experiment_counts=dict(graph_checks=1, graph_vetoes=0)
        )
        self.report["graph_counts"].update(loops=1, factors=4)
        row = self.rows[1]
        row.update(revisits=[dict(keyframe=0)], isam_loops=1, isam_factors=3)
        check = dict(
            accepted=True, reason="pass", loops=1, views=2, before=2.0, after=2.25, matches=12
        )
        for valid in (check, check | dict(before=70.0, after=50.0, matches=128)):
            row["isam_validation"] = [valid]
            final_rows(self.rows, self.report)
        for other in ("validate-loops", "validate-graph"):
            with self.assertRaisesRegex(ValueError, "Conflicting graph checks"):
                final_rows(self.rows, self.report | dict(experiments=["validate-xfeat", other]))
        for change in (
            dict(matches=None),
            dict(matches=11),
            dict(matches=129),
            dict(matches=12.0),
            dict(views=1),
            dict(before=float("inf")),
            dict(after=-1),
            dict(after=2.251),
            dict(after=float("nan")),
        ):
            row["isam_validation"] = [check | change]
            with self.subTest(change=change), self.assertRaises(ValueError):
                final_rows(self.rows, self.report)

        self.report["graph_counts"].update(loops=0, factors=3)
        self.report["experiment_counts"]["graph_vetoes"] = 1
        row.update(isam_loops=0, isam_rejected_loops=1, isam_factors=2)
        # A directional failure can veto a loop even if the mean improves.
        for veto in (
            dict(accepted=False, reason="support", loops=1),
            check | dict(accepted=False, reason="residual", after=1.9),
        ):
            row["isam_validation"] = [veto]
            final_rows(self.rows, self.report)

    def test_fusion_audit_requires_all_sources_and_consistent_decisions(self):
        self._setup_graph()
        self.report.update(
            experiments=["validate-fusion"], experiment_counts=dict(graph_checks=1, graph_vetoes=0)
        )
        self.report["graph_counts"].update(loops=1, factors=4)
        row = self.rows[1]
        row.update(revisits=[dict(keyframe=0)], isam_loops=1, isam_factors=3)
        xfeat = dict(accepted=True, reason="pass", views=2, before=8, after=3, matches=32)
        depth = dict(accepted=True, reason="pass", views=2, before=0.05, after=0.03, samples=240)
        missing = dict(accepted=True, reason="unavailable", segments=0)
        check = dict(accepted=True, reason="pass", loops=1, xfeat=xfeat, depth=depth, wheel=missing)
        row["isam_validation"] = [check]
        final_rows(self.rows, self.report)
        for invalid in (
            dict(wheel=None),
            dict(wheel=missing | dict(accepted=False)),
            dict(depth=depth | dict(samples=127)),
            dict(depth=depth | dict(after=float("nan"))),
            dict(depth=depth | dict(accepted=False, reason="residual")),
            dict(xfeat=xfeat | dict(after=9)),
            dict(reason="wheel"),
        ):
            row["isam_validation"] = [check | invalid]
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                final_rows(self.rows, self.report)

        self.report["graph_counts"].update(loops=0, factors=3)
        self.report["experiment_counts"]["graph_vetoes"] = 1
        self.report.update(wheel_odometry=True, wheel_fusion="joint")
        row.update(isam_loops=0, isam_rejected_loops=1, isam_factors=2)
        wheel = dict(
            accepted=False, reason="residual", component="yaw", segments=1, before=0, after=2.1
        )
        veto = check | dict(accepted=False, reason="wheel", wheel=wheel)
        row["isam_validation"] = [veto]
        final_rows(self.rows, self.report)
        row["isam_validation"] = [veto | dict(wheel=wheel | dict(after=1.2))]
        with self.assertRaises(ValueError):
            final_rows(self.rows, self.report)

    def test_rgbd_requires_both_adjustments(self):
        for flag in ("bundle_adjustment", "exposure_adjustment"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                final_rows([], self.report | {flag: False})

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


class GeometryEvaluationTest(unittest.TestCase):
    def test_pairing_rejects_reuse_and_time_gaps(self):
        match = geometry.match_depth
        rgb = np.array([0, 0.005, 1, 2])
        depth = np.array([0.004, 0.98, 1.998, 2.003])
        i, j = match(rgb, depth)
        np.testing.assert_array_equal(i, [1, 3])
        np.testing.assert_array_equal(j, [0, 2])
        with self.assertRaises(ValueError):
            match(rgb, np.array([0, 0]))

    def test_depth_scores_weight_pixels_and_report_missing_predictions(self):
        errors = geometry.DepthErrors()
        errors.add(np.array([1, 1, 0, 1]), np.array([1, 2, 5, np.nan]))
        errors.add(np.array([2, 1]), np.array([1, 0]))
        result = errors.result()
        self.assertEqual(result["valid_sensor_pixels"], 5)
        self.assertEqual(result["coverage"], 3 / 5)
        self.assertEqual(result["within_10cm_of_all_valid"], 1 / 5)
        self.assertAlmostEqual(result["rmse_m"], np.sqrt(2 / 3))
        self.assertAlmostEqual(result["mae_m"], 2 / 3)
        self.assertEqual(result["bias_m"], 0)

    def test_camera_world_convention(self):
        pose = np.array([[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]])
        z = np.array([[0, 2], [4, np.nan]])
        points = geometry.backproject(z, (4, 8, 2, 0), pose)
        np.testing.assert_allclose(points, [[1, 3, 5], [-1, 0, 7]])

    def test_reference_projection_and_unknown_calibration(self):
        select = geometry.reference_camera
        self.assertEqual(select("fr3-office"), ((535.4, 539.2, 320.1, 247.6), None))
        with self.assertRaises(ValueError):
            select("custom")
        lookup = np.array([[[0.5, 1.5]]])
        points = geometry.backproject(np.array([[2.0]]), (1, 1, 0, 0), np.eye(4), lookup)
        np.testing.assert_allclose(points, [[1, 3, 2]])

    def test_voxel_support_counts_distinct_frames(self):
        surface = geometry.Surface()
        point = [-0.019, 0.011, 1.023]
        surface.add(np.array([point] + [[0, 0, 2]] * 5))
        surface.add(np.array([point]))
        surface.add(np.array([point]))
        np.testing.assert_allclose(surface.points(), [[-0.01, 0.01, 1.03]])

    def test_asymmetric_surface_and_thresholds(self):
        ref = np.array([[0, 0, 1], [0.1, 0, 1]])
        result = geometry.surface_scores(ref[:1], ref)
        self.assertEqual(result["accuracy_m"], 0)
        self.assertAlmostEqual(result["completeness_m"], 0.05)
        self.assertAlmostEqual(result["chamfer_l1_m"], 0.025)
        self.assertEqual(result["at_5cm"]["precision"], 1)
        self.assertEqual(result["at_5cm"]["completeness"], 0.5)
        self.assertAlmostEqual(result["at_5cm"]["f_score"], 2 / 3)
        self.assertEqual(result["at_10cm"]["f_score"], 1)
