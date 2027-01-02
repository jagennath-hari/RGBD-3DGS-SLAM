"""Synthetic loop registration, PnP uncertainty and joint replay checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from gaussian_splatting_slam.raster_tracking import FrozenMap
from scipy.spatial.transform import Rotation

from loop_registration import _increments, register, validate_loops
from places import MIN_INLIERS, OwnedMapper, PlaceMemory, cycle_weight
from pose_graph import inverse
from scene import make_view


class LoopChecks(unittest.TestCase):
    def test_reciprocal_pose_updates(self):
        rng = np.random.default_rng(5)
        a, b, edge = np.tile(np.eye(4), (3, 1, 1))
        for pose in (a, b, edge):
            pose[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            pose[:3, 3] = rng.normal(size=3)
        first, second = torch.tensor(a @ edge), torch.tensor(b @ inverse(edge))
        inc, dec = _increments(
            torch.arange(6, dtype=first.dtype) / 50,
            first[:3, :3],
            torch.tensor(b[:3, :3]),
            torch.tensor(inverse(edge)[:3, 3]),
        )

        def apply(matrix, delta):
            scene = SimpleNamespace(pose=matrix, center=matrix[:3, 3])
            return FrozenMap.camera_pose(scene, delta).numpy()

        np.testing.assert_allclose(
            inverse(a) @ apply(first, inc), inverse(apply(second, dec)) @ b, atol=1e-6
        )

    def test_bidirectional_registration_requires_both_submaps(self):
        eye = torch.eye(4, device="cuda")
        intrinsics = (80.0, 80.0, 48.0, 32.0)
        batch = dict(
            image=eye.new_full((64, 96, 3), 128, dtype=torch.uint8),
            depth_image=eye.new_full((64, 96, 1), 2.0),
        )
        old, new = (make_view(eye, intrinsics, batch) for _ in range(2))
        xy = torch.cartesian_prod(torch.arange(-14, 15), torch.arange(-10, 11)).to(eye) / 10
        means = torch.cat((xy, xy.new_full((len(xy), 1), 2.0)), 1).repeat(2, 1)
        n = len(means)
        model = SimpleNamespace(
            means=means,
            quats=eye[0].repeat(n, 1),
            scales=eye.new_full((n, 3), -2.5),
            features_dc=eye.new_zeros(n, 3),
            features_rest=eye.new_zeros(n, 0, 3),
            opacities=eye.new_full((n, 1), 4.0),
            step=0,
            config=SimpleNamespace(sh_degree=0, sh_degree_interval=1),
        )
        views = [old] + [None] * 9 + [new]
        poses = np.tile(np.eye(4), (11, 1, 1))
        mapper = SimpleNamespace(
            model=model,
            history=[(old, batch)],
            window=[(new, batch)],
            owner=torch.tensor([0, 10], device="cuda").repeat_interleave(len(xy)),
        )
        seed = np.eye(4)
        seed[2, 3] = 0.02
        result = register(mapper, views, poses, 0, seed, 0.2)
        self.assertIsNotNone(result)
        self.assertLess(abs(result[2, 3]), 0.02)
        places = SimpleNamespace(views=views, graph_poses=poses, near_plane=0.2)
        bad = poses.copy()
        bad[-1, 2, 3] = 0.3
        edges = [(0, 10, seed, 1)]
        self.assertTrue(validate_loops(places, mapper, bad, poses, edges)["accepted"])
        self.assertFalse(validate_loops(places, mapper, poses, bad, edges)["accepted"])
        mapper.owner.zero_()
        self.assertEqual(validate_loops(places, mapper, bad, poses, edges)["reason"], "support")
        self.assertIsNone(register(mapper, views, poses, 0, seed, 0.2))

    def test_cycle_uncertainty_and_minority_exclusion(self):
        moved = np.eye(4)
        moved[0, 3] = 0.3
        np.testing.assert_allclose(cycle_weight(moved, inverse(moved)), 1)
        weight = cycle_weight(moved, np.eye(4))
        np.testing.assert_allclose(weight[:3], 1)
        self.assertLess(weight[-1], 0.2)
        memory = PlaceMemory(MagicMock(), 0.2)
        memory.experiments = {"confidence"}
        memory.matcher.extract.side_effect = lambda _: dict(keypoints=torch.empty(0, 2))
        view = SimpleNamespace(camera_to_worlds=torch.eye(4)[None, :3])
        with (
            patch.object(memory, "similar", side_effect=[[], [], [0, 1]]),
            patch.object(memory, "match", side_effect=[moved, np.eye(4)]),
        ):
            for _ in range(3):
                changes, _ = memory.observe(
                    view, np.zeros((1, 1, 3)), np.ones((1, 1)), (1, 1, 0, 0), []
                )
        self.assertIsNone(changes)
        self.assertEqual(len(memory.revisits), 1)
        self.assertEqual(memory.revisits[0][:2], [1, 2])

    def test_reverse_measurement_uses_old_camera_and_current_depth(self):
        memory = PlaceMemory(MagicMock(), 0.2)
        memory.experiments = {"confidence"}
        valid = np.ones(MIN_INLIERS, bool)
        points = np.ones((MIN_INLIERS, 3))
        pixels = torch.ones(MIN_INLIERS, 2)
        old_intrinsics = (100, 100, 40, 40)
        memory.features = [
            dict(points=points, valid=valid, keypoints=pixels, intrinsics=old_intrinsics)
        ]
        new = dict(points=points * 2, valid=valid)
        memory.matcher.match.return_value = np.arange(MIN_INLIERS), np.arange(MIN_INLIERS)
        with patch(
            "places.solve_motion", side_effect=[(np.eye(4), MIN_INLIERS), (None, 0)]
        ) as solve:
            memory.match(0, new, pixels.numpy(), (110, 120, 40, 40), (80, 80))
        np.testing.assert_array_equal(solve.call_args.args[0], new["points"])
        self.assertEqual(solve.call_args.args[2], old_intrinsics)
        np.testing.assert_allclose(memory.weight, np.repeat([0.25, 0.1], 3))

    def test_held_matches_are_removed_from_both_loop_solves_only(self):
        memory = PlaceMemory(MagicMock(), 0.2)
        memory.experiments = {"confidence", "validate-xfeat"}
        pixels = np.mgrid[5:320:16, 5:240:16].reshape(2, -1).T
        n = len(pixels)
        points = np.column_stack((pixels, np.ones(n)))
        intrinsics = (200, 200, 160, 120)
        old = dict(
            points=points,
            valid=np.ones(n, bool),
            keypoints=torch.tensor(pixels),
            intrinsics=intrinsics,
        )
        memory.views = [None] * 4
        memory.features = [old] * 4
        memory.matcher.match.return_value = np.arange(n), np.arange(n)
        with patch("places.solve_motion", return_value=(np.eye(4), n)) as solve:
            memory.match(0, old, pixels, intrinsics, (240, 320))
            reserved = set(map(tuple, memory.held_matches[0][0]))
            self.assertGreaterEqual(len(reserved), 12)
            self.assertEqual(solve.call_count, 2)
            for call in solve.call_args_list:
                fitted = set(map(tuple, call.args[0]))
                self.assertTrue(reserved.isdisjoint(fitted))
                self.assertEqual(len(fitted | reserved), n)
            memory.match(2, old, pixels, intrinsics, (240, 320))
            self.assertNotIn(2, memory.held_matches)
            self.assertEqual(len(solve.call_args.args[0]), n)

    def test_joint_replay_preserves_view_budget(self):
        mapper = object.__new__(OwnedMapper)
        mapper.replay = None
        sample = dict(image=torch.ones(1), depth_image=torch.ones(1))
        mapper.model = SimpleNamespace(means=torch.zeros(1))
        mapper.window = [(0, sample)]
        mapper.history = [(i, sample) for i in (1, 2, 3)]
        mapper.step = 1
        mapper.replay_until = 2
        mapper.replay_targets = mapper.history[-1:]
        mapper.rgbd_preset = True
        with patch("random.sample", side_effect=lambda entries, n: entries[:n]):
            self.assertEqual([v for v, _ in mapper._window_views()], [0, 1, 3])
            mapper.step = 2
            self.assertEqual([v for v, _ in mapper._window_views()], [0, 1, 2])
