"""Exposure-corrected live snapshots and bounded RGB-D confidence."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from gaussian_splatting_slam.tracking_loss import TrackingLoss
from gaussian_splatting_slam.uncertainty import mapping_losses, reliability

from live_map import DisplayExposure, deferred_path, publish


class ConfidenceChecks(unittest.TestCase):
    def test_deferred_path_keeps_local_updates_and_nonkeyframe_offsets(self):
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[:, 0, 3] = [0, 0.2, 0.4]
        rows = [
            dict(timestamp=i, keyframe=i < 2, world_from_cv=pose.tolist())
            for i, pose in enumerate(poses)
        ]
        poses[1, 0, 3] = 0.3
        rows[-1]["keyframe_updates"] = [dict(index=1, world_from_cv=poses[1].tolist())]
        deltas = np.tile(np.eye(4), (2, 1, 1))
        deltas[1, 0, 3] = 0.1
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "trajectory.jsonl"
            log.write_text("\n".join(map(json.dumps, rows)))
            stamps, corrected = deferred_path(log, deltas.tolist())
        np.testing.assert_array_equal(stamps, [0, 1, 2])
        np.testing.assert_allclose(corrected[:, 0, 3], [0, 0.4, 0.5])

    def test_detached_shared_weights(self):
        x = torch.tensor([0.0, 0.2, 1.0], device="cuda", requires_grad=True)
        w = reliability(x, x, torch.ones_like(x), torch.ones_like(x), x >= 0)
        self.assertFalse(w.requires_grad)
        self.assertGreater(w[0], w[1])
        self.assertGreater(w[1], w[2])
        self.assertGreater(w[2], 0.3)
        self.assertEqual(float(w[0]), 1.0)

    @patch.dict("os.environ", SPLAT_EXPERIMENTS="uncertain")
    def test_pose_and_map_outliers(self):
        z = torch.full((16, 16), 2.0, device="cuda")
        z[:, 8:] = 5.0
        z.requires_grad_()
        alpha = torch.ones_like(z)
        rgb = torch.ones_like(z[..., None]).expand(-1, -1, 3)
        sample = dict(image=(rgb * 255).byte(), depth_image=torch.full_like(z[..., None], 1.9))
        objective = TrackingLoss(sample)
        loss, support = objective(rgb, z, alpha)
        self.assertEqual(float(support), 1.0)
        pose_grad = torch.autograd.grad(loss, z)[0]
        image = torch.cat((rgb, z[..., None]), -1)
        geom = mapping_losses(image, alpha, sample, normalized=True)["depth_loss"]
        map_grad = torch.autograd.grad(geom, z)[0]
        torch.testing.assert_close(pose_grad, map_grad)
        self.assertGreater(map_grad[0, 0], map_grad[0, 8])
        self.assertGreater(map_grad[0, 8], 0.0)

    def test_live_exposure_does_not_mutate_the_model(self):
        display = DisplayExposure()
        entry = dict(
            index=0,
            keyframe=True,
            exposure=[0, 0],
            timestamp=0.0,
            intrinsics=(1, 1, 1, 1),
            weighted_depth_loss=0.0,
            gaussians=1,
        )
        display.update(entry)
        entry.update(
            index=1, keyframe=True, keyframe_updates=[dict(index=1, exposure=[math.log(0.25), 0])]
        )
        display.update(entry)
        self.assertAlmostEqual(math.exp(display.orbit[0]), 0.5)
        model = SimpleNamespace(means=torch.zeros(1, 3), features_dc=torch.zeros(1, 3))
        with tempfile.TemporaryDirectory() as folder, patch("live_map.FrozenMap") as frozen:
            scene = frozen.return_value
            scene.render.return_value = (torch.ones(1, 1, 3), torch.ones(1, 1), torch.ones(1, 1))
            scene.scales, scene.quats, scene.opacity = (
                torch.ones(1, 3),
                torch.ones(1, 4),
                torch.ones(1, 1),
            )
            name = Path(folder) / "preview.npz"
            publish(
                model,
                torch.eye(4),
                entry,
                np.zeros((2, 2, 3)),
                np.ones((2, 2)),
                2,
                1.0,
                0.2,
                display=display,
                preview=name,
                preview_splats=True,
            )
            with np.load(name) as data:
                np.testing.assert_allclose(data["splats"][:, 10:13], 0.25)
                np.testing.assert_equal(data["rendered"], 63)
            self.assertFalse(model.features_dc.any())
