"""CPU checks for the offline RGB-D map evaluator."""

import runpy
import unittest
from pathlib import Path

import numpy as np

geometry = runpy.run_path(str(Path(__file__).with_name("evaluate-splatslam-geometry.py")))


class GeometryEvaluationTest(unittest.TestCase):
    def test_pairing_rejects_reuse_and_time_gaps(self):
        match = geometry["match_depth"]
        rgb = np.array([0, 0.005, 1, 2])
        depth = np.array([0.004, 0.98, 1.998, 2.003])
        i, j = match(rgb, depth)
        np.testing.assert_array_equal(i, [1, 3])
        np.testing.assert_array_equal(j, [0, 2])
        with self.assertRaises(ValueError):
            match(rgb, np.array([0, 0]))

    def test_depth_scores_weight_pixels_and_report_missing_predictions(self):
        errors = geometry["DepthErrors"]()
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
        points = geometry["backproject"](z, (4, 8, 2, 0), pose)
        np.testing.assert_allclose(points, [[1, 3, 5], [-1, 0, 7]])

    def test_reference_projection_and_unknown_calibration(self):
        select = geometry["reference_camera"]
        self.assertEqual(select("fr3-office"), ((535.4, 539.2, 320.1, 247.6), None))
        with self.assertRaises(ValueError):
            select("custom")
        lookup = np.array([[[0.5, 1.5]]])
        points = geometry["backproject"](np.array([[2.0]]), (1, 1, 0, 0), np.eye(4), lookup)
        np.testing.assert_allclose(points, [[1, 3, 2]])

    def test_voxel_support_counts_distinct_frames(self):
        surface = geometry["Surface"]()
        point = [-0.019, 0.011, 1.023]
        surface.add(np.array([point] + [[0, 0, 2]] * 5))
        surface.add(np.array([point]))
        surface.add(np.array([point]))
        np.testing.assert_allclose(surface.points(), [[-0.01, 0.01, 1.03]])

    def test_asymmetric_surface_and_thresholds(self):
        ref = np.array([[0, 0, 1], [0.1, 0, 1]])
        result = geometry["surface_scores"](ref[:1], ref)
        self.assertEqual(result["accuracy_m"], 0)
        self.assertAlmostEqual(result["completeness_m"], 0.05)
        self.assertAlmostEqual(result["chamfer_l1_m"], 0.025)
        self.assertEqual(result["at_5cm"]["precision"], 1)
        self.assertEqual(result["at_5cm"]["completeness"], 0.5)
        self.assertAlmostEqual(result["at_5cm"]["f_score"], 2 / 3)
        self.assertEqual(result["at_10cm"]["f_score"], 1)
