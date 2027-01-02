import unittest
from types import SimpleNamespace

import numpy as np
import torch

from deformation import deform_keyframe


class DeformationTests(unittest.TestCase):
    def setUp(self):
        # The camera looks along world +X. Rows 1-3 are foreign, occluded or behind it.
        view = SimpleNamespace(
            camera_to_worlds=torch.tensor([[[0.0, 0, -1, 1], [1, 0, 0, 2], [0, -1, 0, 3]]]),
            fx=torch.tensor([1]),
            fy=torch.tensor([1]),
            cx=torch.tensor([1]),
            cy=torch.tensor([1]),
        )
        model = SimpleNamespace(
            means=torch.tensor([[3.0, 2, 3], [3, 2, 3], [6, 2, 3], [0, 2, 3]]),
            scales=torch.zeros(4, 3),
        )
        self.sample = dict(depth_image=torch.full((3, 3, 1), 2.0), observed=object())
        state = {
            p: dict(exp_avg=torch.ones_like(p), exp_avg_sq=torch.ones_like(p))
            for p in (model.means, model.scales)
        }
        self.mapper = SimpleNamespace(
            model=model,
            window=[(view, self.sample)],
            keyframes=2,
            owner=torch.tensor([1, 0, 1, 1]),
            density=SimpleNamespace(stats=torch.ones(4, 4)),
            optimizer=SimpleNamespace(state=state),
        )
        self.features = dict(
            keypoints=torch.tensor([[1, 1], [2, 2]]), points=np.array([[0.0, 0, 2], [2, 2, 2]])
        )
        self.places = SimpleNamespace(views=[view], features=[self.features], near_plane=0.2)

    def test_visible_owned_rows_only(self):
        field = np.ones((3, 3))
        field[1, 1] = 1.02
        field[2, 2] = np.nan
        self.assertEqual(deform_keyframe(self.mapper, self.places, field), 1)
        model = self.mapper.model
        torch.testing.assert_close(
            model.means, torch.tensor([[3.04, 2, 3], [3, 2, 3], [6, 2, 3], [0, 2, 3]])
        )
        self.assertTrue(torch.allclose(model.scales.exp()[0], torch.full((3,), 1.02)))
        self.assertFalse(model.scales[1:].any())
        for state in self.mapper.optimizer.state.values():
            for value in state.values():
                self.assertFalse(value[0].any())
                self.assertTrue(value[1:].all())
        self.assertTrue(self.mapper.density.stats[:, 3].all())
        self.assertNotIn("observed", self.sample)
        self.assertAlmostEqual(float(self.sample["depth_image"][1, 1, 0]), 2.04, places=6)
        np.testing.assert_allclose(self.features["points"], [[0, 0, 2.04], [2, 2, 2]])

    def test_scalar_first_keyframe(self):
        self.mapper.owner = None
        self.mapper.keyframes = 1
        self.assertEqual(deform_keyframe(self.mapper, self.places, np.array([[0.98]])), 2)
        np.testing.assert_allclose(self.features["points"][:, 2], 1.96)

    def test_deform_rescales_pixel_pitch_and_invalidates_split_evidence(self):
        self.mapper.owner = None
        self.mapper.keyframes = 1
        minimum = torch.tensor([[-5.0], [torch.inf], [-6.0], [-7.0]])
        self.mapper.sampling_floor = SimpleNamespace(minimum=minimum)
        self.mapper.density.detail = torch.ones(4, 3)
        expected = minimum.clone()
        expected[0] += np.log(0.98)
        self.assertEqual(deform_keyframe(self.mapper, self.places, np.array([[0.98]])), 2)
        torch.testing.assert_close(minimum, expected)
        self.assertFalse(self.mapper.density.detail[:2].any())
        self.assertTrue(self.mapper.density.detail[2:].all())
