"""Dataset-free GPU checks for drift correction at places seen before."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from places import MIN_INLIERS, OwnedMapper, PlaceMemory, move_map
from pose_graph import inverse
from scene import MapTracker, make_view


def rigid(rotation, translation):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_rotvec(rotation).as_matrix()
    out[:3, 3] = translation
    return out


class RevisitChecks(unittest.TestCase):
    def setUp(self):
        self.pose = torch.eye(4, device="cuda")
        self.intrinsics = (220.0, 225.0, 128.0, 96.0)
        generator = torch.Generator(device="cuda").manual_seed(42)
        self.batch = dict(
            image=torch.randint(
                256, (192, 256, 3), dtype=torch.uint8, device="cuda", generator=generator
            ),
            depth_image=self.pose.new_full((192, 256, 1), 2.0),
        )

    def test_well_matched_pose_survives_a_bad_refinement(self):
        delta = rigid([0, 0, 0], [0.1, 0, 0])
        near, far = self.pose.new_tensor(delta), self.pose.new_tensor(delta)
        near[1, 3], far[1, 3] = 0.04, 0.06
        turned = self.pose.new_tensor(rigid([0, np.radians(4), 0], [0.1, 0, 0]))
        for hold, inliers, refined, rejected in (
            (True, 100, near, False),
            (True, 100, far, True),
            (True, 100, turned, True),
            (True, 99, far, False),
            (False, 100, far, False),
        ):
            tracker = MapTracker(
                60, keyframe_mode=True, motion_prior="orb-pnp", exposure=True, hold_pnp=hold
            )
            with (
                self.subTest(hold=hold, inliers=inliers),
                patch.object(tracker.orb, "update", side_effect=[(None, 0), (delta, inliers)]),
                patch(
                    "scene.track_keyframe_rgbd",
                    return_value=(refined, dict(exposure=[0.4, -0.2], rendered_median_m=9.0)),
                ),
            ):
                tracker.update(None, 0, self.intrinsics, self.batch)
                _, stats = tracker.update(None, 0.1, self.intrinsics, self.batch)
                self.assertEqual(stats.get("tracking_rejected", False), rejected)
                expected = self.pose.new_tensor(delta) if rejected else refined
                torch.testing.assert_close(tracker.pose, expected)
                # The exposure and depth fitted at a rejected pose are wrong too.
                self.assertEqual(stats["exposure"], [0.0, 0.0] if rejected else [0.4, -0.2])
                self.assertEqual(stats["rendered_median_m"], 2.0 if rejected else 9.0)

    def test_owners_follow_every_resize(self):
        mapper = OwnedMapper(
            keyframe_mode=True, densify=True, scheduled_pruning=True, adaptive_seeds=True
        )
        view = make_view(self.pose, self.intrinsics, self.batch)
        mapper.update(view, self.batch, 2)
        n = mapper.model.num_points
        keep = torch.ones(n, dtype=torch.bool, device="cuda")
        keep[1] = False
        names = [group["name"] for group in mapper.optimizer.param_groups]

        def rows(index):
            return {name: getattr(mapper.model, name).detach()[index] for name in names}

        mapper.keyframes = 5
        mapper._resize(keep, rows([2, 3]))
        self.assertEqual(mapper.owner.tolist(), [0] * (n - 1) + [4, 4])
        # Split the last point into two and clone the first.
        parents = torch.tensor([n, n, 0], device="cuda")
        keep = torch.ones(n + 1, dtype=torch.bool, device="cuda")
        keep[n] = False
        mapper._resize(keep, rows(parents), parents=parents, split_count=1)
        self.assertEqual(mapper.owner.tolist(), [0] * (n - 1) + [4, 4, 4, 0])
        self.assertEqual(len(mapper.owner), mapper.model.num_points)

    def test_map_and_camera_move_together(self):
        mapper = OwnedMapper(keyframe_mode=True)
        view = make_view(self.pose, self.intrinsics, self.batch)
        mapper.update(view, self.batch, 2)
        model = mapper.model
        half = model.num_points // 2
        owner = torch.zeros(model.num_points, dtype=torch.long, device="cuda")
        owner[half:] = 1
        delta = rigid([0.1, -0.7, 0.2], [0.3, -0.1, 0.5])
        means = model.means.detach().clone()
        turns = Rotation.from_quat(model.quats.detach().cpu().numpy()[:, [1, 2, 3, 0]])
        move_map(model, owner, np.stack((np.eye(4), delta)))
        torch.testing.assert_close(model.means[:half], means[:half])
        moved = self.pose.new_tensor(delta)
        axes = moved[:3, :3]
        torch.testing.assert_close(model.means[half:], means[half:] @ axes.T + moved[:3, 3])
        after = Rotation.from_quat(model.quats.detach().cpu().numpy()[:, [1, 2, 3, 0]])
        expected = Rotation.from_matrix(delta[:3, :3]) * turns[half:]
        self.assertLess((after[half:] * expected.inv()).magnitude().max(), 1e-3)

    def memory(self, poses, count=1):
        """A memory of keyframes whose images need no network."""
        places = PlaceMemory(MagicMock(), 0.2)
        rgb, depth = np.zeros((192, 256, 3), np.uint8), np.full((192, 256), 2.0, np.float32)
        places.matcher.extract.side_effect = lambda _: dict(
            keypoints=self.pose.new_tensor([[10.0, 20.0]] * count).reshape(-1, 2),
            descriptors=self.pose.new_tensor([[1.0, 0.0]] * count).reshape(-1, 2),
        )
        views = [make_view(self.pose.new_tensor(p), self.intrinsics, self.batch) for p in poses]
        return places, views, (rgb, depth)

    def test_only_drift_moves_the_map_and_every_camera(self):
        truth = np.stack([rigid([0, 0.1 * k, 0], [0.1 * k, 0, 0]) for k in range(10)])
        measured = inverse(truth[0]) @ truth[-1]
        # The ends are 0.9 m apart, so up to 0.18 m is the noise of a match.
        entry = dict(keyframe=True, pnp_used=True, intrinsics=self.intrinsics)
        for drift, corrects in ((0.15, False), (0.3, True)):
            poses = truth.copy()
            poses[:, 2, 3] += np.linspace(0, drift, len(poses))
            places, views, frame = self.memory(poses)
            tracker = SimpleNamespace(
                pose=self.pose.new_tensor(poses[-1]), previous=self.pose.new_tensor(poses[-2])
            )
            local = SimpleNamespace(view=views[-1], pose=self.pose.new_tensor(poses[-1]))
            quats = self.pose.new_tensor([[1.0, 0, 0, 0]] * 10)
            mapper = SimpleNamespace(
                window=[],
                owner=torch.arange(10, device="cuda"),
                model=SimpleNamespace(means=self.pose.new_tensor(poses[:, :3, 3]), quats=quats),
                adjustment=SimpleNamespace(poses={9: local}),
            )
            with (
                self.subTest(drift=drift),
                patch.object(places, "similar", side_effect=[[]] * 9 + [[0]]),
                patch.object(places, "match", return_value=measured),
            ):
                for view in views[:-1]:
                    added = places.update(mapper, tracker, view, *frame, entry)
                    self.assertEqual(added, dict(revisits=[]))
                before = tracker.pose.clone(), tracker.previous.clone()
                added = places.update(mapper, tracker, views[-1], *frame, entry)
                self.assertAlmostEqual(added["revisits"][0]["shift_m"], drift, places=4)
                self.assertEqual("corrections" in added, corrects)
                if not corrects:
                    torch.testing.assert_close(tracker.pose, before[0])
                    continue
                deltas = np.array(added["corrections"])
                np.testing.assert_allclose(deltas[0], np.eye(4), atol=1e-9)
                now = deltas @ poses
                self.assertLess(np.linalg.norm(now[-1, :3, 3] - truth[-1, :3, 3]), drift / 3)
                for k in range(10):
                    np.testing.assert_allclose(places.pose(k), now[k], atol=1e-5)
                # A point at the centre of a camera stays there.
                np.testing.assert_allclose(mapper.model.means.cpu(), now[:, :3, 3], atol=1e-5)
                np.testing.assert_allclose(tracker.pose.cpu(), now[-1], atol=1e-5)
                np.testing.assert_allclose(local.pose.cpu(), now[-1], atol=1e-5)
                torch.testing.assert_close(
                    tracker.previous, tracker.pose @ torch.linalg.inv(before[0]) @ before[1]
                )

    def test_one_disagreeing_match_corrects_nothing(self):
        poses = [np.eye(4)] * 5
        moved = rigid([0, 0, 0], [0.3, 0, 0])
        for matches, corrects in (
            ([moved], True),
            ([moved, np.eye(4)], False),
            ([moved, np.eye(4), moved], True),
            ([None, None], False),
        ):
            places, views, frame = self.memory(poses)
            found = list(range(len(matches)))
            with (
                self.subTest(matches=len(matches), corrects=corrects),
                patch.object(places, "similar", side_effect=[[]] * 4 + [found]),
                patch.object(places, "match", side_effect=matches),
            ):
                for view in views:
                    deltas, _ = places.observe(view, *frame, self.intrinsics, [])
            self.assertEqual(deltas is not None, corrects)

    def test_pnp_measures_the_old_view_from_the_current_one(self):
        rng = np.random.default_rng(42)
        motion = rigid([0.02, -0.04, 0.01], [0.05, -0.02, 0.03])
        fx, fy, cx, cy = self.intrinsics
        places, *_ = self.memory([])
        count = MIN_INLIERS + 60
        points = np.column_stack((rng.uniform(-0.8, 0.8, (count, 2)), rng.uniform(1.5, 3, count)))
        valid = np.ones(count, dtype=bool)
        valid[:30] = False
        seen = (points - motion[:3, 3]) @ motion[:3, :3]
        pixels = seen[:, :2] / seen[:, 2:] * [fx, fy] + [cx, cy]
        points[:30] = np.nan
        order = rng.permutation(count)
        places.features = [dict(points=points, valid=valid)]
        places.matcher.match.return_value = order, np.arange(count)
        measured = places.match(0, {}, pixels[order], self.intrinsics, (192, 256))
        np.testing.assert_allclose(measured, motion, atol=1e-4)
        # Too few points with depth are not a revisit.
        valid[: count - MIN_INLIERS + 1] = False
        self.assertIsNone(places.match(0, {}, pixels[order], self.intrinsics, (192, 256)))

    def test_candidates_are_similar_and_outside_the_window(self):
        places, views, frame = self.memory([np.eye(4)] * 7)
        window = [(views[1], None), (views[6], None)]
        with patch.object(places, "similar", return_value=[]) as similar:
            for view in views:
                places.observe(view, *frame, self.intrinsics, window)
        # View 5 left the window but is recent. View 1 is old but still active.
        self.assertEqual(similar.call_args.args[1], [0, 2, 3, 4])

        axes = torch.eye(8, device="cuda")
        places.features = [dict(descriptors=axes[:n]) for n in (1, 5, 0, 3, 4)]
        self.assertEqual(places.similar(dict(descriptors=axes), [0, 1, 2, 3, 4]), [1, 4, 3])
        self.assertEqual(places.similar(dict(descriptors=axes[:0]), [0, 1]), [])
        self.assertEqual(places.similar(dict(descriptors=axes), [2]), [])

    def test_views_without_features(self):
        places, views, frame = self.memory([np.eye(4)] * 3, count=0)
        for view in views:
            added = places.observe(view, *frame, self.intrinsics, [])
            self.assertEqual(added, (None, []))

    def test_steps_follow_adjusted_poses_and_uncertain_ones_weigh_less(self):
        places, views, frame = self.memory([np.eye(4)] * 3)
        entries = (
            dict(keyframe=True),
            dict(keyframe=False, pnp_used=False),
            dict(keyframe=True, pnp_used=True),
            dict(keyframe=True, pnp_used=True),
        )
        mapper = SimpleNamespace(window=[(view, None) for view in views])
        for entry, view in zip(entries, (views[0], None, views[1], views[2])):
            added = places.update(
                mapper, None, view, *frame, entry | dict(intrinsics=self.intrinsics)
            )
            self.assertEqual(added, dict(revisits=[]) if entry["keyframe"] else {})
            if view is views[1]:
                view.camera_to_worlds[0, 0, 3] += 0.5
        self.assertEqual([step[3] for step in places.steps], [0.05, 1.0])
        self.assertEqual([step[2][0, 3] for step in places.steps], [0.5, -0.5])

    def test_raw_motion_replaces_fused_steps_only_on_covered_intervals(self):
        places, views, frame = self.memory([np.eye(4)] * 4)
        mapper = SimpleNamespace(window=[(view, None) for view in views])
        wheel = rigid([0, 0.01, 0], [0, 0, 0.1])
        visual = rigid([0, 0.012, 0], [0, 0, 0.13])
        read = MagicMock(side_effect=[None, (wheel, visual), None, (wheel, None)])
        tracker = SimpleNamespace(wheels=SimpleNamespace(keyframe_measurements=read))
        entry = dict(keyframe=True, intrinsics=self.intrinsics)
        for view in views:
            places.update(mapper, tracker, None, *frame, dict(keyframe=False))
            places.update(mapper, tracker, view, *frame, entry)
            # A later bundle adjustment must only change the uncovered edge.
            if view is views[1]:
                view.camera_to_worlds[0, 0, 3] += 0.5
        self.assertEqual(read.call_count, 4)
        self.assertEqual([step[:2] for step in places.steps], [[1, 2]])
        self.assertAlmostEqual(places.steps[0][2][0, 3], -0.5)
        self.assertEqual([edge[:2] for edge in places.odometry], [(0, 1), (0, 1), (2, 3)])
        np.testing.assert_allclose([edge[2] for edge in places.odometry], [wheel, visual, wheel])


if __name__ == "__main__":
    unittest.main()
