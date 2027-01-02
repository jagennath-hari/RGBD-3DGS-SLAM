"""Synthetic three-view depth recovery and incremental landmark factors."""

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
from depth_refine import track_scale, triangulate_tracks

if find_spec("gtsam"):
    import gtsam as g
    from gtsam.symbol_shorthand import X

    from keyframe_graph import KeyframeGraph, _track_factor


def scene():
    y, x = np.mgrid[-0.6:0.7:0.1, -0.9:1:0.1]
    p = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 2)))
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = [-0.2, -0.1, 0]
    cameras = np.tile([250.0, 250.0, 160.0, 120.0], (3, 1))
    return p[None] - poses[:, None, :3, 3], cameras, poses


class TriangulationTests(unittest.TestCase):
    def test_spatial_error_in_mixed_scale_frame(self):
        points, cameras, poses = scene()
        points[2] *= np.where(points[2, :, :1] < 0, 0.91, 1.09)
        field, n = track_scale(points, cameras, poses, (240, 320))
        self.assertEqual(n, points.shape[1])
        self.assertLess(np.max(abs(np.log(field))), 0.03501)
        self.assertAlmostEqual(np.log(field).mean(), 0.0, places=6)
        self.assertLess(field[120, 260], 1)
        self.assertGreater(field[120, 60], 1)
        points[2] = points[2] / points[2, :, 2:] * 1.85
        self.assertIsNone(track_scale(points, cameras, poses, (240, 320))[0])

    def test_current_camera_rotated_and_intrinsics_vary(self):
        points, cameras, poses = scene()
        world = points[2].copy()
        for i, angle in enumerate((-0.2, 0.1, 0.05)):
            c, s = np.cos(angle), np.sin(angle)
            poses[i, :3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
            points[i] = (world - poses[i, :3, 3]) @ poses[i, :3, :3]
            cameras[i, :2] += 8 * i
        ids, z, _ = triangulate_tracks(points, cameras, poses)
        self.assertGreater(len(ids), 200)
        np.testing.assert_allclose(z, points[2, ids, 2], atol=1e-9)
        poses[:, :3, 3] = 0
        self.assertEqual(track_scale(points, cameras, poses, (240, 320)), (None, 0))

    def test_outliers_and_pure_turn_are_rejected(self):
        points, cameras, poses = scene()
        points[1, 0, 1] += 0.5
        points[2, 1, 2] = 0
        ids, z, _ = triangulate_tracks(points, cameras, poses)
        self.assertEqual(ids[0], 2)
        np.testing.assert_allclose(z, 2, atol=1e-9)
        poses[:, 0, 3] = 0
        self.assertEqual(track_scale(points, cameras, poses, (240, 320)), (None, 0))


@unittest.skipUnless(find_spec("gtsam"), "GTSAM required for incremental graph")
class LandmarkGraphTests(unittest.TestCase):
    def test_log_depth_and_rotated_camera_jacobians(self):
        a = g.Pose3.Expmap(np.array([0.1, 0.2, -0.2, 0.03, 0.2, 0.1]))
        b = g.Pose3.Expmap(np.array([0.0, 0.1, -0.1, -0.1, 0.0, 0.1]))
        offset = g.Pose3.Expmap(np.arange(6) * 0.015)
        points = scene()[0][2, ::45]
        n = len(points)
        camera = offset.compose(a.between(b))
        mapped = points @ camera.rotation().matrix().T + camera.translation()
        factor = _track_factor(
            1, 2, offset.matrix(), points, mapped[:, :2] / mapped[:, 2:], np.array([250.0, 260.0])
        )

        def values(delta):
            v = g.Values()
            v.insert(X(1), a.retract(delta[:6]))
            v.insert(X(2), b.retract(delta[6:12]))
            v.insert(g.symbol("d", 2), delta[12:])
            return v

        residual = factor.unwhitenedError
        linear = factor.linearize(values(np.zeros(12 + n)))
        numeric = np.column_stack(
            [(residual(values(d)) - residual(values(-d))) / 2e-6 for d in np.eye(12 + n) * 1e-6]
        )
        np.testing.assert_allclose(linear.getA() * 6, numeric, atol=1e-6)

    def test_landmark_uncertainty_and_rejected_key_rollback(self):
        points, cameras, poses = scene()
        poses[2, 0, 3] = 0.003
        for reject in (False, True):
            backend = KeyframeGraph()
            for k in (1, 2):
                backend.update(poses[:k], None, [], None, False)
            delta, stats = backend.update(
                poses,
                None,
                [],
                None,
                False,
                tracks=(points, cameras),
                validate=lambda *_: dict(accepted=not reject),
            )
            key = g.symbol("d", 2)
            self.assertEqual(backend.isam.calculateEstimate().exists(key), not reject)
            if reject:
                self.assertIsNone(delta)
                self.assertEqual(stats["isam_factors"], 1)
            else:
                self.assertLess(delta[2, 0, 3], 0)
                self.assertEqual(stats["isam_factors"], 4)
                self.assertEqual(stats["isam_landmarks"], 12)
                self.assertTrue(np.isfinite(backend.isam.marginalCovariance(key)).all())
            backend.update(np.concatenate([poses, poses[2:]]), None, [], None, False)
