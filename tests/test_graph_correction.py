"""Exercise graph-to-map transport and fixed-camera CUDA refinement."""

import json
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mapper"))
HAS_MAPPER = find_spec("gaussian_splatting_slam") is not None
if HAS_MAPPER:
    import torch

    from graph_correction import apply_correction
    from places import PlaceMemory


@unittest.skipUnless(HAS_MAPPER, "Requires the SplatSLAM mapper")
class GraphCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.places = PlaceMemory(None, 0.2)
        for _ in range(2):
            self.places.views.append(
                SimpleNamespace(
                    camera_to_worlds=torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))[None, :3]
                )
            )
        self.model = SimpleNamespace(
            means=torch.nn.Parameter(torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])),
            quats=torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2)),
            features_dc=torch.nn.Parameter(torch.zeros(2, 3)),
        )
        self.mapper = SimpleNamespace(
            model=self.model,
            owner=torch.arange(2),
            adjustment=None,
            optimizer=torch.optim.Adam(vars(self.model).values()),
            window=[],
            history=[],
        )
        self.tracker = SimpleNamespace(
            pose=torch.eye(4),
            previous=torch.eye(4),
            joint=SimpleNamespace(
                views=[SimpleNamespace(pose=np.eye(4))], world_rotation=np.eye(3)
            ),
        )
        self.deltas = np.repeat(np.eye(4)[None], 2, axis=0)
        self.deltas[1, :2, :2] = [[0, -1], [1, 0]]
        self.deltas[1, 0, 3] = 2

    def apply(self, loops=()):
        return apply_correction(self.places, self.mapper, self.tracker, self.deltas, loops)

    def test_owned_map_cameras_moments_and_local_frame(self):
        state = self.mapper.optimizer.state
        for p in (self.model.means, self.model.quats):
            state[p].update(exp_avg=p.detach().clone(), exp_avg_sq=p.detach().square(), step=5)
        report = self.apply()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["graph_refinement_steps"], 0)
        torch.testing.assert_close(
            self.model.means, torch.tensor([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
        )
        torch.testing.assert_close(self.mapper.owner, torch.arange(2))
        torch.testing.assert_close(
            state[self.model.means]["exp_avg"][1], torch.tensor([0.0, 1.0, 0.0])
        )
        torch.testing.assert_close(state[self.model.quats]["exp_avg"], self.model.quats)
        torch.testing.assert_close(state[self.model.quats]["exp_avg_sq"], self.model.quats.square())
        self.assertEqual(state[self.model.means]["step"], 5)
        np.testing.assert_allclose(self.tracker.pose.numpy(), self.deltas[1])
        np.testing.assert_allclose(self.tracker.previous.numpy(), self.deltas[1])
        np.testing.assert_allclose(self.tracker.joint.views[0].pose, self.deltas[1])
        np.testing.assert_allclose(self.tracker.joint.world_rotation, self.deltas[1, :3, :3])
        np.testing.assert_allclose(self.places.views[1].camera_to_worlds[0, :, 3], [2, 0, 0])

    def test_loop_refinement_keeps_offscreen_points_and_poses_fixed(self):
        sample = dict(image=torch.ones(1), depth_image=torch.ones(1))
        old, current = self.places.views
        self.mapper.window.append((current, sample))
        self.mapper.history.append((old, sample))
        visits = []

        def losses(view, sample, pose):
            self.assertIsNone(pose)
            visits.append(view is old)
            return dict(
                main_loss=(self.model.features_dc[1] - sample["image"]).square().sum(),
                depth_loss=(self.model.means[1, 0] - sample["depth_image"]).square().sum(),
            )

        self.mapper._joint_losses = losses
        report = self.apply([(0, 1, np.eye(4), 1)])
        self.assertEqual(report["graph_refinement_steps"], 2)
        self.assertEqual(report["graph_refinement_views"], 2)
        self.assertTrue(any(visits) and not all(visits))
        self.assertAlmostEqual(self.model.means[1, 0].item(), 1.9995, places=6)
        self.assertGreater(self.model.features_dc[1].sum().item(), 0)
        torch.testing.assert_close(self.model.features_dc[0], torch.zeros(3))
        self.assertIsNone(self.model.means.grad)
        np.testing.assert_allclose(self.places.views[1].camera_to_worlds[0, :, 3], [2, 0, 0])

    def test_loss_increase_reverts_refinement(self):
        self.mapper.window.append((self.places.views[1], {}))
        self.mapper._joint_losses = lambda *_: dict(
            loss=(self.model.means[1, 0] - 1.99999).square() + self.model.features_dc.square().sum()
        )
        self.assertEqual(self.apply()["graph_refinement_steps"], 0)
        self.assertEqual(self.model.means[1, 0].item(), 2)

    def test_invalid_correction_rejected_before_mutation(self):
        self.deltas[1, 1, 3] = np.nan
        with self.assertRaises(ValueError):
            self.apply()
        self.assertEqual(self.model.means[1, 0].item(), 1)

    @unittest.skipUnless(HAS_MAPPER and torch.cuda.is_available(), "Requires CUDA")
    def test_cuda_refines_with_real_joint_renderer(self):
        from gaussian_splatting_slam.online import OnlineMapper

        device = "cuda"
        h, w = 96, 128
        view = self.places.views[1]
        for camera in self.places.views:
            camera.camera_to_worlds = camera.camera_to_worlds.to(device)
        self.tracker.pose = self.tracker.pose.to(device)
        self.tracker.previous = self.tracker.previous.to(device)
        view.fx = view.fy = torch.tensor(120.0)
        view.cx, view.cy = torch.tensor(w / 2), torch.tensor(h / 2)
        view.height, view.width = torch.tensor(h), torch.tensor(w)
        xy = (
            torch.cartesian_prod(torch.arange(-12, 13), torch.arange(-10, 11)).to(device).float()
            / 10
        )
        n = len(xy)
        self.model.means = torch.cat([xy, xy.new_full((n, 1), 2.0)], 1).requires_grad_()
        self.model.quats = torch.eye(4, device=device)[0].repeat(n, 1)
        self.model.features_dc = xy.new_zeros((n, 3), requires_grad=True)
        self.model.opacities = xy.new_full((n, 1), 4.0)
        self.model.scales = xy.new_full((n, 3), -2.5)
        sample = dict(
            image=torch.full((h, w, 3), 200, device=device, dtype=torch.uint8),
            depth_image=xy.new_full((h, w, 1), 2.0),
        )
        self.mapper.owner = torch.zeros(n, device=device, dtype=torch.long)
        self.mapper.window.append((view, sample))
        self.mapper.near_plane = 0.2
        self.mapper.experiments = set()
        self.mapper.normalize_depth = True
        self.mapper._joint_losses = OnlineMapper._joint_losses.__get__(self.mapper)
        self.deltas[1] = np.eye(4)
        self.deltas[1, 0, 3] = 0.001
        self.assertEqual(self.apply()["graph_refinement_steps"], 1)
        self.assertGreater(self.model.features_dc.mean().item(), 0)
        self.assertIsNone(self.model.means.grad)

        # Both loop endpoints may be CPU history entries in a deferred solve.
        self.places.experiments.add("loop-ba")
        for camera in self.places.views:
            camera.fx, camera.fy = view.fx, view.fy
            camera.cx, camera.cy = view.cx, view.cy
            camera.height, camera.width = view.height, view.width
            historical = {k: v.cpu() for k, v in sample.items() if k in ("image", "depth_image")}
            historical.update(exposure=torch.zeros(2), landmarks=object())
            self.mapper.history.append((camera, historical))
        self.mapper.window.clear()
        self.deltas[1] = np.eye(4)
        original = self.mapper._joint_losses

        def checked(view, sample, pose):
            self.assertNotIn("landmarks", sample)
            self.assertTrue(all(sample[k].is_cuda for k in ("image", "depth_image", "exposure")))
            return original(view, sample, pose)

        self.mapper._joint_losses = checked
        self.places.features = [dict(intrinsics=(120.0, 120.0, 64.0, 48.0))] * 2
        self.places.experiments.add("multiview-warp")
        result = self.apply([(0, 1, np.eye(4), 1)])
        self.assertGreater(result["graph_ba_steps"], 0)
        self.assertGreater(result["graph_warp_blended"], 0)
        self.assertIn("landmarks", self.mapper.history[0][1])

    def _loop(self):
        self.places.experiments.add("loop-ba")
        self.deltas[1] = np.eye(4)
        for index, camera in enumerate(self.places.views):
            camera.fx = camera.fy = torch.tensor(60.0)
            camera.cx = camera.cy = torch.tensor(48.0)
            camera.height = camera.width = torch.tensor(96)
            sample = dict(image=torch.zeros(96, 96, 3), depth_image=torch.full((96, 96, 1), 2.0))
            self.mapper.history.append((camera, sample))
        self.mapper.window = [self.mapper.history.pop()]
        self.tracker.pose[2, 3] = 0.3
        return [(0, 1, np.eye(4), 1)]

    def _loop_loss(self, goal):
        def losses(view, sample, pose):
            z = view.camera_to_worlds[0, 2, 3]
            if pose is not None:
                z = z - pose.translation[2] + pose.rotation.sum() * 0
            return dict(
                loss=(z - goal).square()
                + (self.model.means[1, 0] - 1 - goal).square()
                + self.model.features_dc.square().sum()
            )

        return losses

    def test_loop_ba_propagates_only_endpoint_and_its_followers(self):
        loops = self._loop()
        self.mapper._joint_losses = self._loop_loss(0.1)
        report = self.apply(loops)
        self.assertEqual(report["graph_ba_steps"], 2)
        self.assertEqual(report["graph_ba_keyframe"], 1)
        self.assertAlmostEqual(report["corrections"][1][2][3], 0.001)
        np.testing.assert_allclose(self.places.pose(0), np.eye(4))
        np.testing.assert_allclose(self.places.pose(1), report["corrections"][1])
        self.assertAlmostEqual(self.tracker.pose[2, 3].item(), 0.301)
        self.assertAlmostEqual(self.model.means[1, 0].item(), 1.0005, places=6)

    def test_loop_ba_rolls_back_pose_and_map_when_loss_rises(self):
        loops = self._loop()
        self.mapper._joint_losses = self._loop_loss(1e-5)
        report = self.apply(loops)
        self.assertEqual(report["graph_ba_steps"], 0)
        self.assertNotIn("graph_ba_keyframe", report)
        np.testing.assert_allclose(self.places.pose(1), np.eye(4))
        self.assertEqual(self.model.means[1, 0].item(), 1)

    def test_deferred_loop_before_latest_keeps_tracker_pose(self):
        loops = self._loop()
        self.mapper._joint_losses = self._loop_loss(0.1)
        self.mapper.history.extend(self.mapper.window)
        self.mapper.window.clear()
        last = self.places.views[-1]
        self.places.views.append(SimpleNamespace(camera_to_worlds=last.camera_to_worlds.clone()))
        self.deltas = np.repeat(np.eye(4)[None], 3, axis=0)
        report = self.apply(loops)
        self.assertEqual(report["graph_ba_keyframe"], 1)
        self.assertAlmostEqual(report["corrections"][1][2][3], 0.001)
        np.testing.assert_allclose(report["corrections"][2], np.eye(4))
        self.assertAlmostEqual(self.tracker.pose[2, 3].item(), 0.3)

    def test_loop_ba_disallows_mismatched_geometry(self):
        loops = self._loop()
        self.mapper.history[0][1]["depth_image"].fill_(4)
        self.mapper._joint_losses = self._loop_loss(0.1)
        report = self.apply(loops)
        self.assertEqual(report["graph_ba_steps"], 0)
        np.testing.assert_allclose(self.places.pose(1), np.eye(4))

    def test_depth_scale_is_applied_once_about_camera_centres(self):
        self.places.graph = SimpleNamespace(scales=np.array([1.0, 1.2]))
        self.deltas[1] = np.eye(4)
        self.model.scales = torch.zeros_like(self.model.means)
        self.places.views[1].camera_to_worlds[0, 0, 3] = 0.5
        self.mapper.history.append((self.places.views[1], dict(depth_image=torch.ones(1))))
        state = self.mapper.optimizer.state[self.model.means]
        state.update(exp_avg=torch.ones(2, 3), exp_avg_sq=torch.ones(2, 3))
        for factor in (1.2, 1.2, 0.9):
            self.places.graph.scales[1] = factor
            self.apply()
            self.assertAlmostEqual(self.model.means[1, 0].item(), 0.5 * (1 + factor), places=6)
            self.assertAlmostEqual(self.model.scales[1, 0].exp().item(), factor, places=6)
            self.assertAlmostEqual(
                self.mapper.history[0][1]["depth_image"].item(), factor, places=6
            )
            self.assertAlmostEqual(state["exp_avg"][1, 0].item(), 1 / factor, places=6)
            self.assertAlmostEqual(state["exp_avg_sq"][1, 0].item(), 1 / factor**2, places=6)

    def test_warp_blends_only_visible_depth_consistent_points(self):
        self.places.experiments.add("multiview-warp")
        self.places.features = [dict(intrinsics=(64.0, 64.0, 48.0, 48.0))] * 2
        self.mapper.owner.zero_()
        self.model.means.data.copy_(torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]]))
        self.mapper.history.append(
            (self.places.views[1], dict(depth_image=torch.full((96, 96, 1), 2.0)))
        )
        report = self.apply()
        self.assertEqual(report["graph_warp_blended"], 1)
        torch.testing.assert_close(
            self.model.means, torch.tensor([[0.7, 0.0, 2.0], [0.0, 0.0, 4.0]])
        )
        torch.testing.assert_close(self.model.quats.norm(dim=1), torch.ones(2))
        self.assertGreater(self.model.quats[0, 3].item(), 0.0)
        self.assertEqual(self.model.quats[1, 3].item(), 0.0)
