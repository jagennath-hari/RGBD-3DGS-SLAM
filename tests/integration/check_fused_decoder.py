"""Run in the FoundationGeo TensorRT camera image on a CUDA GPU, without weights."""

import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from foundationgeo.model.v1 import Head
from fused_decoder import _launch, install_decoder


class DecoderChecks(unittest.TestCase):
    @torch.inference_mode()
    def test_residual_activation_and_layout_guard(self):
        x = torch.randn((1, 64, 70, 92), device="cuda")
        expected = F.pad(x.relu().half(), (1, 1, 1, 1), mode="replicate")
        torch.testing.assert_close(_launch(x), expected, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            _launch(x.transpose(2, 3))
        with self.assertRaises(ValueError):
            _launch(x.half())

    @torch.inference_mode()
    def test_border_and_view_channels(self):
        x = torch.randn((1, 64, 280, 368), device="cuda", dtype=torch.float16)
        uv = torch.randn((1, 2, 561, 748), device="cuda")
        up = F.interpolate(x.float(), (561, 748), mode="bilinear", align_corners=False)
        expected = F.pad(torch.cat((up, uv), dim=1).half(), (1, 1, 1, 1), mode="replicate")
        torch.testing.assert_close(_launch(x, uv), expected, atol=0, rtol=0)
        with self.assertRaises(ValueError):
            _launch(x, uv.half())

    @torch.inference_mode()
    def test_capture_and_feature_hook(self):
        torch.manual_seed(42)
        head = Head(
            num_features=4,
            dim_in=1024,
            dim_out=[3, 1, 1, 2],
            dim_upsample=[256, 128, 64],
            dim_times_res_block_hidden=2,
            num_res_blocks=2,
        )
        head.eval().cuda()
        image = torch.zeros((1, 3, 561, 748), device="cuda")
        taps = [(torch.randn(1, 1610, 1024, device="cuda"), None) for _ in range(4)]
        observed = []
        head.register_forward_pre_hook(lambda mod, inputs: observed.append(inputs[0][2][0]))
        camera = SimpleNamespace(model=SimpleNamespace(head=head))
        original = head.forward
        with torch.autocast("cuda"):
            expected = head(taps, image)
            install_decoder(camera)
            actual = head(taps, image)
            self.assertIs(observed[-1], taps[2][0])
            self.assertEqual(len(observed), 2)
            torch.testing.assert_close(actual, expected)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                captured = head(taps, image)
            taps[0][0].neg_()
            graph.replay()
            torch.testing.assert_close(captured, original(taps, image))


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    unittest.main()
