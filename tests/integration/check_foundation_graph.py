"""Run in the FoundationGeo TensorRT image with weights, /data/rgb.txt and /data/rgb."""

from itertools import islice
from types import SimpleNamespace
import unittest

import torch

from foundation_inference import infer
from geometry_camera import GeometryCamera
from predict import images


class GraphChecks(unittest.TestCase):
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
