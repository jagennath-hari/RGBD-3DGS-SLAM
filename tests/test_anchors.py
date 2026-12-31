import unittest

import numpy as np

from src.mapper.anchors import AnchorTracks


class AnchorTests(unittest.TestCase):
    def setUp(self):
        self.track = AnchorTracks()
        self.depth = np.full((11, 11), 2.0)
        self.camera = (100, 100, 5, 5)
        self.motion = np.eye(4)
        self.motion[0, 3] = 0.02

    def pair(self, x):
        return (
            np.array([[x, 5.0]]),
            np.array([[x - 1, 5.0]]),
            np.array([[(x - 5) * 0.02, 0, 2.0]]),
        )

    def update(self, pair):
        return self.track.update(pair, self.motion, self.depth, self.camera)

    def test_repeated_inlier_under_camera_translation(self):
        self.assertEqual(self.update(self.pair(5)).shape, (0, 2))
        repeated = tuple(np.repeat(rows, 2, axis=0) for rows in self.pair(4))
        self.assertEqual(self.update(repeated).tolist(), [[3, 5]])
        self.update(None)
        self.assertEqual(self.update(self.pair(3)).shape, (0, 2))

    def test_depth_jump_and_reprojection_reject_stale_tracks(self):
        self.update(self.pair(5))
        self.depth[5, 3] = 1
        self.assertFalse(len(self.update(self.pair(4))))
        self.assertFalse(len(self.update(self.pair(3))))
        self.motion[0, 3] = 0.1
        self.assertFalse(len(self.update(self.pair(2))))
