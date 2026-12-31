"""Dataset-free GPU tests for the joint keyframe optimizer."""

import unittest
from unittest.mock import patch

import torch
from gaussian_splatting_slam.online import OnlineMapper
from gaussian_splatting_slam.raster_tracking import FrozenMap
from gaussian_splatting_slam.window_adjustment import WindowAdjustment, rgbd_losses

from scene import make_view


class WindowChecks(unittest.TestCase):
    def setUp(self):
        self.eye = torch.eye(4, device="cuda")
        self.camera = (220.0, 225.0, 128.0, 96.0)
        generator = torch.Generator(device="cuda").manual_seed(42)
        self.sample = dict(
            frame_index=0,
            image=torch.randint(
                256, (192, 256, 3), dtype=torch.uint8, device="cuda", generator=generator
            ),
            depth_image=self.eye.new_full((192, 256, 1), 2.0),
        )

    def view(self, pose):
        return make_view(pose, self.camera, self.sample)

    def test_pose_step_reduces_rgbd_residual(self):
        # Render a known, slightly shifted observation with a depth discontinuity.
        # A sloping surface keeps splat order defined when the camera rotates.
        # A perfectly frontoparallel textured plane has thousands of depth ties.
        self.sample["depth_image"] += torch.linspace(0, 0.4, 256, device="cuda")[None, :, None]
        self.sample["depth_image"] += torch.linspace(0, 0.1, 192, device="cuda")[:, None, None]
        self.sample["depth_image"][:, 128:] += 1
        mapper = OnlineMapper(keyframe_mode=True)
        mapper.extend(self.view(self.eye), self.sample)
        with torch.no_grad():
            mapper.model.opacities.fill_(5)
        target = self.eye.clone()
        target[0, 3] = 0.012

        def render(pose):
            scene = FrozenMap(
                mapper.model,
                pose,
                self.camera,
                192,
                256,
                downsample=1,
                near_plane=0.2,
                stable_projection=True,
            )
            rgb, z, _ = scene.render(self.eye.new_zeros(6), normalize=False)
            return rgb, z[..., None]

        rgb, depth = render(target)
        frame = dict(frame_index=1, image=(rgb.clamp(0, 1) * 255).round().byte(), depth_image=depth)
        view = self.view(self.eye)
        optimizer = WindowAdjustment([(view, frame)], local_ba=True, exposure=False)
        before = sum(rgbd_losses(*render(self.eye), frame).values())
        optimizer.begin()
        optimizer.step(mapper.model, 0.2)
        result = self.eye.new_tensor(optimizer.finish()[0]["world_from_cv"])
        self.assertGreater(result[0, 3], 0)
        self.assertLess(sum(rgbd_losses(*render(result), frame).values()), before)
        torch.testing.assert_close(view.camera_to_worlds, self.view(result).camera_to_worlds)
        self.assertTrue(all(p.grad is None for p in mapper.model.parameters()))

    def test_active_window_limits(self):
        window = [
            (self.view(self.eye), dict(frame_index=i, exposure=self.eye.new_zeros(2)))
            for i in range(6)
        ]
        adjustment = WindowAdjustment(window, local_ba=True, exposure=True)
        self.assertEqual(list(adjustment.poses), [5, 4, 3])
        self.assertEqual(list(adjustment.exposures), [5, 4, 3, 2, 1])

    def test_optimizer_persists_across_replays(self):
        # Replaying an unchanged window must not reset the camera Adam state.
        sample = dict(self.sample, frame_index=1, exposure=self.eye.new_zeros(2))
        adjustment = WindowAdjustment(
            [(self.view(self.eye), sample)], local_ba=False, exposure=True
        )
        rgb = torch.zeros_like(sample["image"], dtype=torch.float32)
        for step in (1, 2):
            adjustment.begin()
            sum(rgbd_losses(rgb, sample["depth_image"], sample).values()).backward()
            adjustment.step(None, 0.2)
            update = adjustment.finish()[0]
            self.assertGreater(update["exposure"][1], 0)
            self.assertFalse(sample["exposure"].requires_grad)
            state = adjustment.optimizer.state[sample["exposure"]]
            self.assertEqual(state["step"].item(), step)

    def test_mapper_joint_updates(self):
        for local_ba, exposure in ((True, False), (False, True), (True, True)):
            with self.subTest(local_ba=local_ba, exposure=exposure):
                mapper = OnlineMapper(
                    keyframe_mode=True,
                    joint_window=True,
                    local_ba=local_ba,
                    exposure=exposure,
                    keyframe_steps=1,
                    near_plane=0.2,
                )
                anchor = self.view(self.eye)
                first = mapper.update(anchor, self.sample, 2)
                self.assertFalse(first.get("keyframe_updates"))
                mapper.frames_since_keyframe = 4
                pose = self.eye.clone()
                pose[0, 3] = 0.6
                view = self.view(pose)
                batch = dict(self.sample, frame_index=5, exposure=[0.15, 0.1])
                stats = mapper.update(view, batch, 1)
                self.assertEqual(stats["active_keyframes"], [5, 0])
                self.assertEqual(len(stats["keyframe_updates"]), 1)
                update = stats["keyframe_updates"][0]
                self.assertEqual(update["index"], 5)
                self.assertEqual("world_from_cv" in update, local_ba)
                self.assertEqual("exposure" in update, exposure)
                torch.testing.assert_close(
                    anchor.camera_to_worlds, self.view(self.eye).camera_to_worlds
                )
                self.assertEqual(batch["exposure"], [0.15, 0.1])
                if exposure:
                    current = mapper.window[-1][1]["exposure"]
                    self.assertFalse(current.requires_grad)
                    self.assertFalse(
                        torch.allclose(current, self.eye.new_tensor(batch["exposure"]))
                    )
                    self.assertEqual(update["exposure"], current.tolist())
                if local_ba:
                    revised = self.eye.new_tensor(update["world_from_cv"])
                    self.assertFalse(torch.allclose(revised, pose))
                    torch.testing.assert_close(
                        view.camera_to_worlds, self.view(revised).camera_to_worlds
                    )
                states = mapper.adjustment.optimizer.state
                self.assertTrue(states)
                self.assertTrue(all(state["step"].item() == 2 for state in states.values()))
                ordinary = mapper.update(self.view(pose), dict(batch, frame_index=6), 1)
                self.assertFalse(ordinary.get("keyframe_updates"))

    def test_native_inserts_only_keyframes_and_keeps_camera_moments(self):
        self.check_joint_updates()

    @patch.dict("os.environ", SPLAT_EXPERIMENTS="fused,fused-adam")
    def test_fused_joint_optimizer_preserves_state_after_resize(self):
        mapper = self.check_joint_updates()
        for optimizer in (mapper.optimizer, mapper.adjustment.optimizer):
            self.assertTrue(optimizer.defaults["fused"])
            for state in optimizer.state.values():
                self.assertTrue(state["step"].is_cuda)
                self.assertTrue(torch.isfinite(state["exp_avg"]).all())

    def check_joint_updates(self):
        mapper = OnlineMapper(
            keyframe_mode=True,
            joint_window=True,
            rgbd_preset=True,
            adaptive_seeds=True,
            densify=True,
            raster_overlap=True,
            scheduled_pruning=True,
            exposure=True,
            local_ba=True,
            near_plane=0.2,
        )
        self.sample["image"].fill_(120)
        first = mapper.update(self.view(self.eye), self.sample, 1)
        self.assertEqual(first["added"] - first["cloned"] - 2 * first["split"], 192 * 256 // 32)
        self.assertNotIn("keyframe_updates", first)
        mapper.frames_since_keyframe = 4
        shifted = self.eye.clone()
        shifted[0, 3] = 0.8
        sample = dict(self.sample, frame_index=5, rendered_median_m=2.0, exposure=[0.02, 0.01])
        kf = mapper.update(self.view(shifted), sample, 1)
        self.assertTrue(kf["keyframe"])
        self.assertEqual(kf["added"], 192 * 256 // 128)
        self.assertEqual(kf["active_keyframes"], [5, 0])
        self.assertEqual(len(kf["keyframe_updates"]), 1)
        self.assertIn("exposure", kf["keyframe_updates"][0])
        self.assertIn("world_from_cv", kf["keyframe_updates"][0])
        optimizer = mapper.adjustment.optimizer
        ordinary = mapper.update(self.view(shifted), dict(sample, frame_index=6), 1)
        self.assertFalse(ordinary["keyframe"])
        self.assertEqual(ordinary["added"], 0)
        self.assertEqual(ordinary["mapping_views"], 2)
        self.assertEqual(ordinary["keyframe_updates"][0]["index"], 5)
        self.assertIs(optimizer, mapper.adjustment.optimizer)
        self.assertEqual(optimizer.state[mapper.adjustment.poses[5].rotation]["step"].item(), 2)
        return mapper

    def test_shared_projection_matches_pose_adjoint(self):
        from gaussian_splatting_slam.joint_raster import render_joint
        from gaussian_splatting_slam.window_adjustment import LocalPose

        mapper = OnlineMapper(keyframe_mode=True)
        mapper.extend(self.view(self.eye), self.sample)
        model = mapper.model
        pose = self.eye.clone()
        angle = pose.new_tensor(0.07)
        pose[0, 0] = pose[2, 2] = angle.cos()
        pose[2, 0], pose[0, 2] = -angle.sin(), angle.sin()
        pose[0, 3] = 0.04
        view = self.view(pose)
        local = LocalPose(view, self.sample)
        rgb, z = render_joint(model, view, local, 0.2)
        sum(rgbd_losses(rgb, z, self.sample).values()).backward()
        grads = [x.grad.clone() for x in (local.rotation, local.translation)]
        for param in (model.means, model.features_dc, model.opacities, model.scales):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.norm().item(), 0)
        local.backward(model, 0.2)
        for actual, expected in zip(grads, (local.rotation.grad, local.translation.grad)):
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.isfinite(model.xys.grad).all())

    def test_reference_opacity_reset(self):
        from gaussian_splatting_slam.refinement import DensityControl

        mapper = OnlineMapper(keyframe_mode=True)
        mapper.extend(self.view(self.eye), self.sample)
        model = mapper.model
        control = DensityControl(model.means, True, True, native=True)
        control.stats[0, 4] = 2001
        visible = model.opacities[0].detach().sigmoid()
        count = control.reset(
            model, mapper.optimizer, 2001, False, mapper.support, mapper.conflicts
        )
        self.assertEqual(count, model.num_points)
        torch.testing.assert_close(model.opacities[0], visible)
        torch.testing.assert_close(model.opacities[1].sigmoid(), visible.new_full((1,), 0.4))
