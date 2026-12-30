"""Run in the FoundationGeo TensorRT image with weights, /data/rgb.txt and /data/rgb."""

from itertools import islice
from types import SimpleNamespace
import unittest

import torch

from foundation_inference import infer
from geometry_camera import GeometryCamera
from predict import images
from semantic_projection import PatchProjection


class GraphChecks(unittest.TestCase):
    @torch.inference_mode()
    def test_projection_uses_all_taps_and_pca_basis_stays_fixed(self):
        layers = [4, 11, 17, 23]
        generator = torch.Generator().manual_seed(23)
        taps = [(torch.randn(1, 200, 80, generator=generator).cuda(), None) for _ in layers]
        projection = PatchProjection(layers, 80, "cuda")
        expected = projection(taps)
        for i in range(4):
            changed = taps.copy()
            changed[i] = (-taps[i][0], None)
            self.assertFalse(torch.equal(projection(changed), expected))
        pca = PatchProjection(layers, 80, "cuda", "pca")
        initial = pca(taps)
        basis = pca.basis.clone()
        pca(changed)
        torch.testing.assert_close(pca.basis, basis)
        torch.testing.assert_close(pca(taps), initial)
        torch.testing.assert_close(initial.float().norm(dim=-1), torch.ones(1, 200, device="cuda"),
                                   rtol=0, atol=.001)

    @torch.inference_mode()
    def test_features_preserve_depth_and_replay(self):
        selection = SimpleNamespace(check=False, start=0, stride=17)
        frames = [torch.from_numpy(rgb).permute(2, 0, 1)
                  for _, rgb in islice(images(selection), 2)]
        plain = GeometryCamera("foundationgeo-trt", semantics=False, decoder="trt")
        reference = [plain.infer(frame) for frame in frames]
        camera = GeometryCamera("foundationgeo-trt", semantics=True, decoder="trt")
        grids = []
        for frame, previous in zip(frames, reference):
            out = camera.infer(frame)
            for key in ("depth", "intrinsics"):
                torch.testing.assert_close(out[key], previous[key], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(out["features"], infer(camera, frame, None)["features"])
            grids.append(out["features"])
        self.assertFalse(torch.equal(*grids))

    @torch.inference_mode()
    def test_calibration_changes_and_output_lifetime(self):
        camera = GeometryCamera("foundationgeo-trt", semantics=False, decoder="trt")
        selection = SimpleNamespace(check=False, start=0, stride=17)
        frames = [torch.from_numpy(rgb).permute(2, 0, 1)
                  for _, rgb in islice(images(selection), 3)]
        self.assertEqual(len(frames), 3)
        first = camera.infer(frames[0])
        self.assertEqual(set(first), {"depth", "intrinsics"})
        saved = first["depth"].clone()
        graph = camera.graph
        for frame, k in ((frames[1], first["intrinsics"]), (frames[2], None)):
            actual = camera.infer(frame, camera=k)
            expected = infer(camera, frame, camera=k)
            self.assertIs(graph, camera.graph)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], atol=1e-5, rtol=1e-4)
        self.assertEqual(graph.fallbacks, 0)
        torch.testing.assert_close(saved, first["depth"], atol=0, rtol=0)


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    unittest.main()
